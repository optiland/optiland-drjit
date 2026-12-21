"""Surface interactions and lookup-table evaluation for Dr.Jit.

Consumes only ``SceneIR`` data (tables, medium ids, sampling policy) — never
live ``NSQMaterial``, coating, or component objects.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import drjit as dr
import numpy as np
from optiland.nonsequential.ir.tables import AngularSpectralTable, SpectralTable
from optiland.nonsequential.rng import EventSlot

from optiland_drjit.rng import pcg32_uniform

if TYPE_CHECKING:
    from optiland.nonsequential.ir.medium_ir import MediumIR
    from optiland.nonsequential.ir.scene_ir import PrimitiveIR, SamplingPolicy

_AUTO_CLAMP_LO = 0.25
_AUTO_CLAMP_HI = 0.75


def _is_uniform_grid(grid: np.ndarray) -> bool:
    """Return True if a 1D strictly increasing array is uniform within 1e-6."""
    if grid.size <= 2:
        return True
    diffs = np.diff(grid)
    return bool(np.allclose(diffs, diffs[0], rtol=1e-6, atol=1e-12))


def _interp_1d_index_frac(
    grid: np.ndarray, x: Any, mod: Any
) -> tuple[Any, Any, Any, int]:
    """Compute ``(i0, i1, frac, n)`` for clamped linear interpolation."""
    Float = mod.Float
    UInt32 = mod.UInt32
    n = int(grid.size)
    if n == 1:
        z = UInt32(0)
        return z, z, Float(0.0), 1

    g0 = float(grid[0])
    g1 = float(grid[-1])
    xc = dr.clip(x, g0, g1)

    if _is_uniform_grid(grid):
        inv_step = float(n - 1) / (g1 - g0)
        pos = (xc - g0) * inv_step
        i0 = dr.clip(UInt32(dr.floor(pos)), 0, n - 2)
        i1 = i0 + 1
        frac = dr.clip(pos - Float(i0), 0.0, 1.0)
        return i0, i1, frac, n

    # Binary search fallback for non-uniform wavelength grids.
    grid_dr = Float(grid.astype(np.float32))
    lo = UInt32(0)
    hi = UInt32(n - 1)
    iters = max(1, (n - 1).bit_length())
    for _ in range(iters):
        mid = (lo + hi) >> 1
        g_mid = dr.gather(Float, grid_dr, mid)
        go_right = g_mid <= xc
        lo = dr.select(go_right, mid, lo)
        hi = dr.select(go_right, hi, mid)
    i0 = dr.minimum(lo, UInt32(n - 2))
    i1 = i0 + 1
    x0 = dr.gather(Float, grid_dr, i0)
    x1 = dr.gather(Float, grid_dr, i1)
    frac = dr.clip((xc - x0) / dr.maximum(x1 - x0, 1e-30), 0.0, 1.0)
    return i0, i1, frac, n


def eval_spectral_table(table: SpectralTable, wl: Any, mod: Any) -> Any:
    """Linearly interpolate a 1D ``SpectralTable`` with clamping.

    Args:
        table: Lowered spectral table (``n``, ``k``, or ``R``).
        wl: Wavelength(s) in um (``mod.Float``).
        mod: Active Dr.Jit backend module.

    Returns:
        Interpolated ``mod.Float`` value(s).
    """
    Float = mod.Float
    if table.wavelengths_um.size == 1:
        return Float(float(table.values[0]))
    i0, i1, frac, _ = _interp_1d_index_frac(table.wavelengths_um, wl, mod)
    vals_dr = Float(table.values.astype(np.float32))
    v0 = dr.gather(Float, vals_dr, i0)
    v1 = dr.gather(Float, vals_dr, i1)
    return v0 * (1.0 - frac) + v1 * frac


def eval_angular_spectral_table(
    table: AngularSpectralTable, wl: Any, cos_aoi: Any, mod: Any
) -> tuple[Any, Any]:
    """Bilinearly interpolate a 2D ``AngularSpectralTable`` for ``(R, T)``.

    Args:
        table: Lowered angular-spectral table (uniform in ``cos(AOI)``).
        wl: Wavelength(s) in um (``mod.Float``).
        cos_aoi: Cosine of incidence angle in ``[0, 1]`` (``mod.Float``).
        mod: Active Dr.Jit backend module.

    Returns:
        Tuple ``(R, T)`` of ``mod.Float`` values.
    """
    Float = mod.Float
    UInt32 = mod.UInt32
    iw0, iw1, fw, _ = _interp_1d_index_frac(table.wavelengths_um, wl, mod)

    n_cos = int(table.cos_aoi.size)
    c_clamped = dr.clip(cos_aoi, 0.0, 1.0)
    c_pos = c_clamped * float(n_cos - 1)
    ic0 = dr.clip(UInt32(dr.floor(c_pos)), 0, n_cos - 2)
    ic1 = ic0 + 1
    fc = dr.clip(c_pos - Float(ic0), 0.0, 1.0)

    idx00 = iw0 * UInt32(n_cos) + ic0
    idx01 = iw0 * UInt32(n_cos) + ic1
    idx10 = iw1 * UInt32(n_cos) + ic0
    idx11 = iw1 * UInt32(n_cos) + ic1

    r_flat = Float(table.R.astype(np.float32).ravel())
    t_flat = Float(table.T.astype(np.float32).ravel())

    def _bilerp(buf: Any) -> Any:
        v00 = dr.gather(Float, buf, idx00)
        v01 = dr.gather(Float, buf, idx01)
        v10 = dr.gather(Float, buf, idx10)
        v11 = dr.gather(Float, buf, idx11)
        lo = v00 * (1.0 - fc) + v01 * fc
        hi = v10 * (1.0 - fc) + v11 * fc
        return lo * (1.0 - fw) + hi * fw

    return _bilerp(r_flat), _bilerp(t_flat)


def eval_mirror_reflectance(
    mirror_reflectance: float | SpectralTable | AngularSpectralTable | None,
    wl: Any,
    cos_aoi: Any,
    mod: Any,
) -> Any:
    """Evaluate a reflective primitive's IR ``mirror_reflectance``.

    Args:
        mirror_reflectance: Scalar, ``SpectralTable``, ``AngularSpectralTable``,
            or ``None`` (treated as ``1.0``).
        wl: Wavelength(s) in um (``mod.Float``).
        cos_aoi: Cosine of incidence angle in ``[0, 1]`` (``mod.Float``).
        mod: Active Dr.Jit backend module.

    Returns:
        Reflectance ``mod.Float`` value(s).
    """
    Float = mod.Float
    if mirror_reflectance is None:
        return Float(1.0)
    if isinstance(mirror_reflectance, AngularSpectralTable):
        r_val, _ = eval_angular_spectral_table(mirror_reflectance, wl, cos_aoi, mod)
        return r_val
    if isinstance(mirror_reflectance, SpectralTable):
        return eval_spectral_table(mirror_reflectance, wl, mod)
    return Float(float(mirror_reflectance))


def resolve_reflect_prob(sampling: SamplingPolicy, r_det: Any, mod: Any) -> Any:
    """Resolve the importance-sampled reflect-branch probability.

    Mirrors ``optiland.nonsequential.sampling.resolve_reflect_prob``.

    Args:
        sampling: Scene ``SamplingPolicy`` from ``SceneIR``.
        r_det: Detached reflectance ``mod.Float`` value(s).
        mod: Active Dr.Jit backend module.

    Returns:
        Branch probability ``mod.Float`` value(s).
    """
    mode = sampling.reflect_prob
    if mode == "fresnel":
        return r_det
    if mode == "auto":
        return dr.clip(r_det, _AUTO_CLAMP_LO, _AUTO_CLAMP_HI)
    return mod.Float(float(mode))


def apply_bulk_absorption(
    flux: Any,
    k_cur: Any,
    wl: Any,
    hit_t: Any,
    hit_first: Any,
    ray_bulk_flux: Any,
    mod: Any,
) -> tuple[Any, Any]:
    """Apply Beer-Lambert bulk absorption over a ray segment before interaction.

    Args:
        flux: Current per-ray flux.
        k_cur: Current medium extinction coefficient.
        wl: Per-ray wavelength [um].
        hit_t: Segment distance [mm] (safe/finite on ``hit_first`` lanes).
        hit_first: Boolean mask for rays hitting a component or detector.
        ray_bulk_flux: Running per-ray bulk-absorbed flux accumulator (Float64).
        mod: Active Dr.Jit backend module.

    Returns:
        Updated ``(flux, ray_bulk_flux)``.
    """
    alpha = (4.0 * math.pi) * k_cur / dr.maximum(wl, 1e-30)
    # hit_t is in mm; alpha is in 1/um -> multiply by 1e3.
    transmittance = dr.exp(-alpha * hit_t * 1e3)
    new_flux = dr.select(hit_first, flux * transmittance, flux)
    loss = dr.select(hit_first, mod.Float64(flux) - mod.Float64(new_flux), 0.0)
    return new_flux, ray_bulk_flux + loss


def apply_surface_interactions(
    *,
    primitives: tuple[PrimitiveIR, ...],
    media: tuple[MediumIR, ...],
    sampling: SamplingPolicy,
    dx: Any,
    dy: Any,
    dz: Any,
    flux: Any,
    wl: Any,
    k_cur: Any,
    bounce: Any,
    active: Any,
    comp_first: Any,
    comp_idx: Any,
    nx_w: Any,
    ny_w: Any,
    nz_w: Any,
    ngx_w: Any,
    ngy_w: Any,
    ngz_w: Any,
    ray_id: Any,
    seed: int,
    rng_bits: int,
    ray_abs_flux: Any,
    ray_coat_flux: Any,
    mod: Any,
) -> tuple[Any, Any, Any, Any, Any, Any, Any, Any, Any]:
    """Apply absorbing, reflective, and refractive IR surface interactions.

    Returns:
        Updated ``(dx, dy, dz, flux, k_cur, bounce, active, ray_abs_flux,
        ray_coat_flux)``.
    """
    Float = mod.Float
    UInt32 = mod.UInt32
    Bool = mod.Bool

    raw_dot = dx * nx_w + dy * ny_w + dz * nz_w
    cos_theta_i = dr.abs(raw_dot)
    dot_geom = dx * ngx_w + dy * ngy_w + dz * ngz_w
    entering_back = dot_geom > 0.0

    # Gather per-hit surface properties (unrolled over SceneIR.primitives).
    is_abs = Bool(False)
    is_refl = Bool(False)
    n_front = Float(1.0)
    n_back = Float(1.0)
    track_k = k_cur is not None
    k_front = Float(0.0)
    k_back = Float(0.0)
    has_coat = Bool(False)
    r_coat = Float(0.0)
    t_coat = Float(1.0)
    r_mir = Float(1.0)

    for si, prim in enumerate(primitives):
        m_si = comp_first & (comp_idx == si)
        ck = prim.component_kind
        if ck == "absorbing":
            is_abs = is_abs | m_si
        elif ck == "reflective":
            is_refl = is_refl | m_si
            rm = eval_mirror_reflectance(prim.mirror_reflectance, wl, cos_theta_i, mod)
            r_mir = dr.select(m_si, rm, r_mir)
        else:
            fm = media[prim.front_medium_id]
            bm = media[prim.back_medium_id]
            nf = eval_spectral_table(fm.n_table, wl, mod)
            nb = eval_spectral_table(bm.n_table, wl, mod)
            n_front = dr.select(m_si, nf, n_front)
            n_back = dr.select(m_si, nb, n_back)
            if track_k:
                kf = eval_spectral_table(fm.k_table, wl, mod)
                kb = eval_spectral_table(bm.k_table, wl, mod)
                k_front = dr.select(m_si, kf, k_front)
                k_back = dr.select(m_si, kb, k_back)

            if prim.coating_front is not None or prim.coating_back is not None:
                # Choose side-specific coating table based on entering_back.
                if prim.coating_front is not None and prim.coating_back is not None:
                    rf, tf = eval_angular_spectral_table(
                        prim.coating_front, wl, cos_theta_i, mod
                    )
                    rb, tb = eval_angular_spectral_table(
                        prim.coating_back, wl, cos_theta_i, mod
                    )
                    rc = dr.select(entering_back, rf, rb)
                    tc = dr.select(entering_back, tf, tb)
                    hc_side = Bool(True)
                elif prim.coating_front is not None:
                    rc, tc = eval_angular_spectral_table(
                        prim.coating_front, wl, cos_theta_i, mod
                    )
                    hc_side = entering_back
                else:
                    rc, tc = eval_angular_spectral_table(
                        prim.coating_back, wl, cos_theta_i, mod
                    )
                    hc_side = ~entering_back
                m_coat = m_si & hc_side
                has_coat = has_coat | m_coat
                r_coat = dr.select(m_coat, rc, r_coat)
                t_coat = dr.select(m_coat, tc, t_coat)

    abs_hit = comp_first & is_abs
    refl_hit = comp_first & is_refl
    refr_hit = comp_first & ~is_abs & ~is_refl

    # 1. Absorbing components
    ray_abs_flux = dr.select(abs_hit, ray_abs_flux + flux, ray_abs_flux)
    active = active & ~abs_hit

    # 2. Specular reflection direction (shared by mirrors and Fresnel reflect)
    rx = dx - 2.0 * raw_dot * nx_w
    ry = dy - 2.0 * raw_dot * ny_w
    rz = dz - 2.0 * raw_dot * nz_w
    r_inv = dr.rsqrt(rx * rx + ry * ry + rz * rz + 1e-30)
    rx, ry, rz = rx * r_inv, ry * r_inv, rz * r_inv

    # 3. Reflective components (mirrors)
    has_any_refl = any(p.component_kind == "reflective" for p in primitives)
    if has_any_refl:
        r_mir_clamped = dr.clip(r_mir, 0.0, 1.0)
        mir_after = flux * r_mir_clamped
        mir_loss = flux - mir_after
        ray_coat_flux = dr.select(refl_hit, ray_coat_flux + mir_loss, ray_coat_flux)
        flux = dr.select(refl_hit, mir_after, flux)
        dx = dr.select(refl_hit, rx, dx)
        dy = dr.select(refl_hit, ry, dy)
        dz = dr.select(refl_hit, rz, dz)

    # 4. Refractive components (authoritative medium ids, bare Fresnel or coating)
    n1 = dr.select(entering_back, n_front, n_back)
    n2 = dr.select(entering_back, n_back, n_front)

    n_ratio = n1 / (n2 + 1e-30)
    sin2_t = n_ratio * n_ratio * dr.maximum(1.0 - cos_theta_i * cos_theta_i, 0.0)
    tir = sin2_t > 1.0
    cos_theta_t = dr.select(tir, Float(0.0), dr.sqrt(dr.maximum(1.0 - sin2_t, 1e-12)))

    rs = (n1 * cos_theta_i - n2 * cos_theta_t) / (
        n1 * cos_theta_i + n2 * cos_theta_t + 1e-30
    )
    rp = (n2 * cos_theta_i - n1 * cos_theta_t) / (
        n2 * cos_theta_i + n1 * cos_theta_t + 1e-30
    )
    r_fresnel = dr.select(tir, Float(1.0), 0.5 * (rs * rs + rp * rp))
    r_used = dr.select(tir, Float(1.0), dr.select(has_coat, r_coat, r_fresnel))
    t_used = dr.select(tir, Float(0.0), dr.select(has_coat, t_coat, 1.0 - r_fresnel))

    has_any_coat = any(
        p.coating_front is not None or p.coating_back is not None for p in primitives
    )
    if has_any_coat:
        coat_loss = dr.maximum(1.0 - r_used - t_used, 0.0) * flux
        ray_coat_flux = dr.select(
            refr_hit & has_coat & ~tir, ray_coat_flux + coat_loss, ray_coat_flux
        )

    p_raw = resolve_reflect_prob(sampling, dr.detach(r_used), mod)
    p_det = dr.clip(p_raw, 1e-12, 1.0 - 1e-12)
    u_fresnel = pcg32_uniform(
        seed, ray_id, bounce, int(EventSlot.FRESNEL_BRANCH), mod, max_bits=rng_bits
    )
    do_reflect = (u_fresnel < p_det) | tir
    if sampling.reflect_prob == "fresnel":
        # When sampling with p == R, bare Fresnel has unit weight exactly and
        # coatings with R + T <= 1 only need the shortfall on the transmit side.
        coat_t_w = t_used / dr.maximum(1.0 - p_det, 1e-12)
        w_fresnel = dr.select(
            tir | ~has_coat,
            Float(1.0),
            dr.select(do_reflect, Float(1.0), coat_t_w),
        )
    else:
        w_fresnel = dr.select(
            tir,
            Float(1.0),
            dr.select(do_reflect, r_used / p_det, t_used / (1.0 - p_det)),
        )
    flux = dr.select(refr_hit, flux * w_fresnel, flux)

    sign_n = dr.select(raw_dot < 0.0, Float(1.0), Float(-1.0))
    fnx, fny, fnz = nx_w * sign_n, ny_w * sign_n, nz_w * sign_n
    k_refr = n_ratio * cos_theta_i - cos_theta_t
    tx = n_ratio * dx + k_refr * fnx
    ty = n_ratio * dy + k_refr * fny
    tz = n_ratio * dz + k_refr * fnz
    t_inv = dr.rsqrt(tx * tx + ty * ty + tz * tz + 1e-30)
    tx, ty, tz = tx * t_inv, ty * t_inv, tz * t_inv

    ndx = dr.select(do_reflect, rx, tx)
    ndy = dr.select(do_reflect, ry, ty)
    ndz = dr.select(do_reflect, rz, tz)
    dx = dr.select(refr_hit, ndx, dx)
    dy = dr.select(refr_hit, ndy, dy)
    dz = dr.select(refr_hit, ndz, dz)
    if track_k:
        k1 = dr.select(entering_back, k_front, k_back)
        k2 = dr.select(entering_back, k_back, k_front)
        k_cur = dr.select(refr_hit, dr.select(do_reflect, k1, k2), k_cur)

    bounce = dr.select(comp_first, bounce + UInt32(1), bounce)
    return (
        dx,
        dy,
        dz,
        flux,
        k_cur,
        bounce,
        active,
        ray_abs_flux,
        ray_coat_flux,
    )
