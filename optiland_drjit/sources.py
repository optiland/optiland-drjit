"""Emitter ray generation from ``EmitterIR`` for Dr.Jit.

Supports the P2a emitter kinds: ``collimated`` (tophat and truncated Gaussian),
``point``, and ``extended`` (rectangular and circular, Lambertian and cone),
with PCG32-keyed spectral sampling.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import drjit as dr
import numpy as np
from optiland.nonsequential.rng import EventSlot

from optiland_drjit.interactions import eval_spectral_table
from optiland_drjit.primitives import (
    extract_transform,
    local_to_world_dir,
    local_to_world_pt,
)
from optiland_drjit.rng import pcg32_uniform

if TYPE_CHECKING:
    from optiland.nonsequential.ir.medium_ir import MediumIR
    from optiland.nonsequential.ir.scene_ir import EmitterIR

_MAX_GAUSSIAN_ATTEMPTS = 32
_GAUSSIAN_RNG_BITS = 6  # covers offset 0..32 (< 2**6)


def sample_spectrum(
    spectrum: dict[str, Any], seed: int, ray_id: Any, num_rays: int, mod: Any
) -> tuple[Any, bool]:
    """Sample per-ray wavelengths from an IR spectrum dictionary.

    Args:
        spectrum: Dict with ``"wavelengths"`` and ``"weights"`` arrays [um].
        seed: Trace-level PCG32 RNG seed.
        ray_id: Per-ray integer identifiers (``mod.UInt32``).
        num_rays: Number of rays in the launch.
        mod: Active Dr.Jit backend module.

    Returns:
        ``(wavelength, is_monochromatic)`` where ``wavelength`` is a
        ``mod.Float`` array of length ``num_rays`` (or scalar when
        monochromatic).
    """
    Float = mod.Float
    UInt32 = mod.UInt32
    wls = np.asarray(spectrum["wavelengths"], dtype=np.float64).reshape(-1)
    weights = np.asarray(spectrum["weights"], dtype=np.float64).reshape(-1)
    if wls.size == 1:
        return dr.full(Float, float(wls[0]), num_rays), True

    cdf = np.cumsum(weights)
    cdf /= cdf[-1]
    u = pcg32_uniform(
        seed, ray_id, UInt32(0), int(EventSlot.SOURCE_WAVELENGTH), mod, max_bits=0
    )

    # Binary search CDF via unrolled Dr.Jit ops (matches np.searchsorted left).
    n = int(wls.size)
    cdf_dr = Float(cdf.astype(np.float32))
    wl_dr = Float(wls.astype(np.float32))
    lo = dr.zeros(UInt32, num_rays)
    hi = dr.full(UInt32, n - 1, num_rays)
    iters = max(1, (n - 1).bit_length())
    for _ in range(iters):
        mid = (lo + hi) >> 1
        c_mid = dr.gather(Float, cdf_dr, mid)
        go_right = c_mid < u
        lo = dr.select(go_right, mid + 1, lo)
        hi = dr.select(go_right, hi, mid)
    return dr.gather(Float, wl_dr, dr.minimum(lo, UInt32(n - 1))), False


def _sample_gaussian_disk(
    seed: int,
    ray_id: Any,
    num_rays: int,
    aperture_radius: float,
    gaussian_sigma: float,
    mod: Any,
) -> tuple[Any, Any]:
    """Sample a truncated Gaussian disk using bounded Box-Muller rejection."""
    Float = mod.Float
    UInt32 = mod.UInt32
    bounce0 = UInt32(0)
    max_r2 = float(aperture_radius) * float(aperture_radius)
    sigma = float(gaussian_sigma)

    lx = dr.zeros(Float, num_rays)
    ly = dr.zeros(Float, num_rays)
    pending = dr.full(mod.Bool, True, num_rays)

    for attempt in range(_MAX_GAUSSIAN_ATTEMPTS):
        u1 = pcg32_uniform(
            seed,
            ray_id,
            bounce0,
            int(EventSlot.SOURCE_U1),
            mod,
            offset=attempt,
            max_bits=_GAUSSIAN_RNG_BITS,
        )
        u2 = pcg32_uniform(
            seed,
            ray_id,
            bounce0,
            int(EventSlot.SOURCE_U2),
            mod,
            offset=attempt,
            max_bits=_GAUSSIAN_RNG_BITS,
        )
        r_bm = dr.sqrt(-2.0 * dr.log(dr.maximum(u1, 1e-30)))
        theta_bm = (2.0 * math.pi) * u2
        x = sigma * r_bm * dr.cos(theta_bm)
        y = sigma * r_bm * dr.sin(theta_bm)
        accept = pending & ((x * x + y * y) <= max_r2)
        lx = dr.select(accept, x, lx)
        ly = dr.select(accept, y, ly)
        pending = pending & ~accept

    # Deterministic boundary-clamp fallback if all attempts rejected.
    theta_fb = (2.0 * math.pi) * pcg32_uniform(
        seed,
        ray_id,
        bounce0,
        int(EventSlot.SOURCE_U2),
        mod,
        offset=_MAX_GAUSSIAN_ATTEMPTS,
        max_bits=_GAUSSIAN_RNG_BITS,
    )
    lx = dr.select(pending, float(aperture_radius) * dr.cos(theta_fb), lx)
    ly = dr.select(pending, float(aperture_radius) * dr.sin(theta_fb), ly)
    return lx, ly


def generate_emitter_rays(
    emitter: EmitterIR,
    seed: int,
    ray_id: Any,
    num_rays: int,
    media: tuple[MediumIR, ...],
    mod: Any,
) -> tuple[Any, Any, Any, Any, Any, Any, Any, Any]:
    """Generate world-space ray state for one ``EmitterIR`` launch.

    Args:
        emitter: Emitter IR descriptor.
        seed: Trace-level PCG32 RNG seed.
        ray_id: Per-ray integer identifiers (``mod.UInt32``).
        num_rays: Number of rays to generate in this launch.
        media: Scene media table tuple (for embedded ``k_init`` lookup).
        mod: Active Dr.Jit backend module.

    Returns:
        Tuple ``(ox, oy, oz, dx, dy, dz, wl, k_init)`` of ``mod.Float`` arrays.

    Raises:
        ValueError: If ``emitter.kind`` or collimated profile is unsupported.
    """
    Float = mod.Float
    UInt32 = mod.UInt32
    bounce0 = UInt32(0)
    params = emitter.params
    kind = emitter.kind
    tf = extract_transform(emitter.to_world)

    if kind == "collimated":
        ap = float(params["aperture_radius"])
        profile = params.get("profile", "tophat")
        if profile == "gaussian":
            sigma = float(params.get("gaussian_sigma") or (0.5 * ap))
            lx, ly = _sample_gaussian_disk(seed, ray_id, num_rays, ap, sigma, mod)
        elif profile == "tophat":
            u1 = pcg32_uniform(
                seed, ray_id, bounce0, int(EventSlot.SOURCE_U1), mod, max_bits=0
            )
            u2 = pcg32_uniform(
                seed, ray_id, bounce0, int(EventSlot.SOURCE_U2), mod, max_bits=0
            )
            r = ap * dr.sqrt(u1)
            phi = (2.0 * math.pi) * u2
            lx = r * dr.cos(phi)
            ly = r * dr.sin(phi)
        else:
            raise ValueError(f"Unsupported collimated profile {profile!r}.")
        lz = dr.zeros(Float, num_rays)
        ox, oy, oz = local_to_world_pt(lx, ly, lz, tf)
        _, r_mat = tf
        dx = dr.full(Float, r_mat[0][2], num_rays)
        dy = dr.full(Float, r_mat[1][2], num_rays)
        dz = dr.full(Float, r_mat[2][2], num_rays)

    elif kind == "point":
        half_deg = float(params.get("half_angle_deg", 90.0))
        cos_max = math.cos(math.radians(half_deg))
        u1 = pcg32_uniform(
            seed, ray_id, bounce0, int(EventSlot.SOURCE_U1), mod, max_bits=0
        )
        u2 = pcg32_uniform(
            seed, ray_id, bounce0, int(EventSlot.SOURCE_U2), mod, max_bits=0
        )
        cos_theta = 1.0 - u1 * (1.0 - cos_max)
        sin_theta = dr.sqrt(dr.maximum(1.0 - cos_theta * cos_theta, 0.0))
        phi = (2.0 * math.pi) * u2
        ldx = sin_theta * dr.cos(phi)
        ldy = sin_theta * dr.sin(phi)
        ldz = cos_theta
        dx, dy, dz = local_to_world_dir(ldx, ldy, ldz, tf)
        t_pos, _ = tf
        ox = dr.full(Float, t_pos[0], num_rays)
        oy = dr.full(Float, t_pos[1], num_rays)
        oz = dr.full(Float, t_pos[2], num_rays)

    elif kind == "extended":
        u1 = pcg32_uniform(
            seed, ray_id, bounce0, int(EventSlot.SOURCE_U1), mod, max_bits=0
        )
        u2 = pcg32_uniform(
            seed, ray_id, bounce0, int(EventSlot.SOURCE_U2), mod, max_bits=0
        )
        ap_opt = params.get("aperture_radius")
        if ap_opt is not None:
            r = float(ap_opt) * dr.sqrt(u1)
            phi_pos = (2.0 * math.pi) * u2
            lx = r * dr.cos(phi_pos)
            ly = r * dr.sin(phi_pos)
        else:
            w = float(params.get("width", 1.0))
            h = float(params.get("height", 1.0))
            lx = (u1 - 0.5) * w
            ly = (u2 - 0.5) * h
        lz = dr.zeros(Float, num_rays)
        ox, oy, oz = local_to_world_pt(lx, ly, lz, tf)

        half_deg = float(params.get("half_angle_deg", 90.0))
        u1d = pcg32_uniform(
            seed, ray_id, bounce0, int(EventSlot.SOURCE_U3), mod, max_bits=0
        )
        u2d = pcg32_uniform(
            seed, ray_id, bounce0, int(EventSlot.SOURCE_U4), mod, max_bits=0
        )
        if half_deg >= 90.0:
            cos_theta = dr.sqrt(u1d)
        else:
            cos_max = math.cos(math.radians(half_deg))
            cos_theta = 1.0 - u1d * (1.0 - cos_max)
        sin_theta = dr.sqrt(dr.maximum(1.0 - cos_theta * cos_theta, 0.0))
        phi_dir = (2.0 * math.pi) * u2d
        ldx = sin_theta * dr.cos(phi_dir)
        ldy = sin_theta * dr.sin(phi_dir)
        ldz = cos_theta
        dx, dy, dz = local_to_world_dir(ldx, ldy, ldz, tf)
    else:
        raise ValueError(f"Unsupported emitter kind {kind!r} in P2a Dr.Jit kernel.")

    wl, _ = sample_spectrum(params["spectrum"], seed, ray_id, num_rays, mod)

    if emitter.medium_id is not None and media[emitter.medium_id].k_table is not None:
        k_init = eval_spectral_table(media[emitter.medium_id].k_table, wl, mod)
        if dr.width(k_init) == 1 and num_rays > 1:
            k_init = dr.full(Float, float(np.asarray(k_init)[0]), num_rays)
    else:
        k_init = dr.zeros(Float, num_rays)

    return ox, oy, oz, dx, dy, dz, wl, k_init
