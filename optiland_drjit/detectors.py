"""Irradiance detector intersection and splatting for Dr.Jit.

Supports ``hard``, ``bilinear``, and ``gaussian`` splat modes matching
``optiland.nonsequential.detectors.irradiance.IrradianceDetector``,
accumulating both ``flux`` and ``flux_sq`` via ``dr.scatter_reduce``.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import drjit as dr
import numpy as np
from optiland.nonsequential.results.irradiance_map import IrradianceMap

if TYPE_CHECKING:
    from optiland.nonsequential.ir.scene_ir import SensorIR


def intersect_irradiance_detector(
    ox: Any,
    oy: Any,
    oz: Any,
    dx: Any,
    dy: Any,
    dz: Any,
    eps: Any,
    sensor: SensorIR,
    mod: Any,
) -> tuple[Any, Any, Any, Any]:
    """Intersect rays with a rectangular irradiance detector in local frame.

    Args:
        ox: Local ray origin x.
        oy: Local ray origin y.
        oz: Local ray origin z.
        dx: Local ray direction x.
        dy: Local ray direction y.
        dz: Local ray direction z.
        eps: Self-intersection threshold.
        sensor: Sensor IR descriptor.
        mod: Active Dr.Jit backend module.

    Returns:
        ``(t, hx, hy, hit)`` in local detector coordinates.
    """
    Float = mod.Float
    inf_val = Float(float("inf"))
    width = float(sensor.params["width"])
    height = float(sensor.params["height"])

    valid_dz = dr.abs(dz) > 1e-12
    safe_dz = dr.select(valid_dz, dz, Float(1.0))
    t = dr.select(valid_dz, -oz / safe_dz, inf_val)
    ok = valid_dz & (t > eps)
    safe_t = dr.select(ok, t, Float(0.0))
    hx = ox + safe_t * dx
    hy = oy + safe_t * dy
    in_ap = (dr.abs(hx) <= 0.5 * width) & (dr.abs(hy) <= 0.5 * height)
    hit = ok & in_ap
    return dr.select(hit, t, inf_val), hx, hy, hit


def _scatter_bin(
    det_flux_buf: Any,
    det_sq_buf: Any,
    contrib: Any,
    flat: Any,
    hit_mask: Any,
    mod: Any,
) -> None:
    """Scatter-add ``contrib`` (Float64) and ``contrib**2`` (Float32)."""
    c64 = mod.Float64(dr.detach(contrib))
    c32 = mod.Float(c64)
    dr.scatter_reduce(dr.ReduceOp.Add, det_flux_buf, c64, flat, hit_mask)
    dr.scatter_reduce(dr.ReduceOp.Add, det_sq_buf, c32 * c32, flat, hit_mask)


def splat_irradiance_hit(
    det_flux_buf: Any,
    det_sq_buf: Any,
    det_hit_buf: Any,
    hx: Any,
    hy: Any,
    flux: Any,
    hit_mask: Any,
    sensor: SensorIR,
    mod: Any,
) -> None:
    """Accumulate ray hits into an irradiance detector's buffers.

    Args:
        det_flux_buf: Flat ``mod.Float64`` flux buffer of size ``ny * nx``.
        det_sq_buf: Flat ``mod.Float`` squared-flux buffer of size ``ny * nx``.
        det_hit_buf: Flat ``mod.UInt32`` hit counter buffer of size ``ny * nx``.
        hx: Local hit x coordinates.
        hy: Local hit y coordinates.
        flux: Per-ray flux (normalized inside float32).
        hit_mask: Boolean mask of rays hitting this detector.
        sensor: Sensor IR descriptor.
        mod: Active Dr.Jit backend module.
    """
    Float64 = mod.Float64
    Int32 = mod.Int32
    UInt32 = mod.UInt32

    params = sensor.params
    width = float(params["width"])
    height = float(params["height"])
    nx = int(params["num_pixels_x"])
    ny = int(params["num_pixels_y"])
    splat = params.get("splat", "bilinear")
    sigma = float(params.get("splat_sigma", 0.5))

    px_w = width / nx
    py_w = height / ny
    flux64 = Float64(dr.detach(flux))

    if splat == "hard" or (splat == "gaussian" and sigma <= 0.0):
        ix = dr.clip(Int32(dr.floor((hx + 0.5 * width) / px_w)), 0, nx - 1)
        iy = dr.clip(Int32(dr.floor((hy + 0.5 * height) / py_w)), 0, ny - 1)
        flat = UInt32(iy * nx + ix)
        dr.scatter_reduce(dr.ReduceOp.Add, det_hit_buf, UInt32(1), flat, hit_mask)
        _scatter_bin(det_flux_buf, det_sq_buf, flux64, flat, hit_mask, mod)
        return

    px64 = (Float64(hx) + 0.5 * width) / px_w - 0.5
    py64 = (Float64(hy) + 0.5 * height) / py_w - 0.5
    ix0 = Int32(dr.floor(px64))
    iy0 = Int32(dr.floor(py64))
    hit_flat = UInt32(dr.clip(iy0, 0, ny - 1) * nx + dr.clip(ix0, 0, nx - 1))
    dr.scatter_reduce(dr.ReduceOp.Add, det_hit_buf, UInt32(1), hit_flat, hit_mask)

    if splat == "bilinear":
        wx1 = px64 - Float64(ix0)
        wy1 = py64 - Float64(iy0)
        wx0 = 1.0 - wx1
        wy0 = 1.0 - wy1
        for dix, diy, wx, wy in (
            (0, 0, wx0, wy0),
            (1, 0, wx1, wy0),
            (0, 1, wx0, wy1),
            (1, 1, wx1, wy1),
        ):
            ix = dr.clip(ix0 + dix, 0, nx - 1)
            iy = dr.clip(iy0 + diy, 0, ny - 1)
            flat = UInt32(iy * nx + ix)
            _scatter_bin(
                det_flux_buf, det_sq_buf, flux64 * wx * wy, flat, hit_mask, mod
            )
        return

    if splat == "gaussian":
        radius = max(1, int(math.ceil(3.0 * sigma)))
        inv_s2 = 0.5 / (sigma * sigma)
        offsets = range(-radius, radius + 1)
        gx: dict[int, Any] = {}
        gy: dict[int, Any] = {}
        sx = Float64(0.0)
        sy = Float64(0.0)
        for d in offsets:
            ddx = Float64(ix0 + d) - px64
            wx = dr.exp(-(ddx * ddx) * inv_s2)
            gx[d] = wx
            sx = sx + wx
            ddy = Float64(iy0 + d) - py64
            wy = dr.exp(-(ddy * ddy) * inv_s2)
            gy[d] = wy
            sy = sy + wy
        inv_norm = 1.0 / dr.maximum(sx * sy, 1e-300)
        for dix in offsets:
            ix = dr.clip(ix0 + dix, 0, nx - 1)
            for diy in offsets:
                iy = dr.clip(iy0 + diy, 0, ny - 1)
                flat = UInt32(iy * nx + ix)
                contrib = flux64 * (gx[dix] * gy[diy]) * inv_norm
                _scatter_bin(det_flux_buf, det_sq_buf, contrib, flat, hit_mask, mod)
        return

    raise ValueError(f"Unsupported splat mode {splat!r} in P2a Dr.Jit kernel.")


def build_irradiance_map(
    sensor: SensorIR,
    flux_host: np.ndarray,
    sq_host: np.ndarray,
    hit_count: int,
    num_rays_total: int,
) -> IrradianceMap:
    """Build a core ``IrradianceMap`` from float64 host accumulator arrays.

    Args:
        sensor: Sensor IR descriptor.
        flux_host: Flat float64 accumulated flux array of size ``ny * nx``.
        sq_host: Flat float64 accumulated squared-flux array of size ``ny * nx``.
        hit_count: Total ray hits recorded on this detector.
        num_rays_total: Total rays launched in the simulation.

    Returns:
        Populated ``IrradianceMap`` with variance metadata.
    """
    params = sensor.params
    width = float(params["width"])
    height = float(params["height"])
    nx = int(params["num_pixels_x"])
    ny = int(params["num_pixels_y"])
    pixel_area = (width / nx) * (height / ny)

    x_edges = np.linspace(-0.5 * width, 0.5 * width, nx + 1)
    y_edges = np.linspace(-0.5 * height, 0.5 * height, ny + 1)
    x_centres = 0.5 * (x_edges[:-1] + x_edges[1:])
    y_centres = 0.5 * (y_edges[:-1] + y_edges[1:])

    flux_f64 = np.asarray(flux_host, dtype=np.float64)
    irradiance = flux_f64.reshape(ny, nx) / pixel_area
    return IrradianceMap(
        data=flux_f64,
        irradiance=irradiance,
        x_coords=x_centres,
        y_coords=y_centres,
        total_flux=float(flux_f64.sum()),
        num_rays_hit=int(hit_count),
        flux_sq=np.asarray(sq_host, dtype=np.float64).reshape(ny, nx),
        num_rays_launched=int(num_rays_total),
    )
