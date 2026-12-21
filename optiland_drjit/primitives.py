"""Analytic primitive intersections in local coordinates for Dr.Jit.

Supports the P2a+P2c primitive kinds from ``SceneIR``: ``plane``, ``conic``,
``sphere``, ``annulus``, ``frustum``, and ``bspline_sag``. Each intersection
returns ``(t, nx, ny, nz, ngx, ngy, ngz, hit)`` in local coordinates, where
``(ngx, ngy, ngz)`` is the fixed geometric normal pointing from
``front_medium_id`` toward ``back_medium_id``, matching the core Optiland
``ComponentGeometry.ray_intersect`` contract.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import TYPE_CHECKING, Any

import drjit as dr
import numpy as np

if TYPE_CHECKING:
    from optiland.nonsequential.ir.scene_ir import PrimitiveIR

_CUBIC_DEGREE = 3
_BSPLINE_NEWTON_ITERS = 10

TransformTuple = tuple[
    tuple[float, float, float],
    tuple[
        tuple[float, float, float],
        tuple[float, float, float],
        tuple[float, float, float],
    ],
]

IntersectResult = tuple[Any, Any, Any, Any, Any, Any, Any, Any]


def extract_transform(to_world: np.ndarray) -> TransformTuple:
    """Extract plain Python ``(translation, rotation)`` tuples from ``(4, 4)``.

    Args:
        to_world: Homogeneous local-to-world transform matrix of shape ``(4, 4)``.

    Returns:
        ``((tx, ty, tz), ((r00, r01, r02), (r10, r11, r12), (r20, r21, r22)))``.
    """
    m = np.asarray(to_world, dtype=np.float64)
    t = (float(m[0, 3]), float(m[1, 3]), float(m[2, 3]))
    r = (
        (float(m[0, 0]), float(m[0, 1]), float(m[0, 2])),
        (float(m[1, 0]), float(m[1, 1]), float(m[1, 2])),
        (float(m[2, 0]), float(m[2, 1]), float(m[2, 2])),
    )
    return t, r


def world_to_local_pt(
    x: Any, y: Any, z: Any, tf: TransformTuple
) -> tuple[Any, Any, Any]:
    """Transform a 3D point from world coordinates to local coordinates.

    Args:
        x: World x coordinate.
        y: World y coordinate.
        z: World z coordinate.
        tf: Pre-extracted ``(translation, rotation)`` tuple.

    Returns:
        Local ``(lx, ly, lz)`` coordinates.
    """
    t, r = tf
    vx = x - t[0]
    vy = y - t[1]
    vz = z - t[2]
    lx = vx * r[0][0] + vy * r[1][0] + vz * r[2][0]
    ly = vx * r[0][1] + vy * r[1][1] + vz * r[2][1]
    lz = vx * r[0][2] + vy * r[1][2] + vz * r[2][2]
    return lx, ly, lz


def world_to_local_dir(
    dx: Any, dy: Any, dz: Any, tf: TransformTuple
) -> tuple[Any, Any, Any]:
    """Transform a 3D direction vector from world to local coordinates.

    Args:
        dx: World direction x component.
        dy: World direction y component.
        dz: World direction z component.
        tf: Pre-extracted ``(translation, rotation)`` tuple.

    Returns:
        Local ``(lx, ly, lz)`` direction vector.
    """
    _, r = tf
    lx = dx * r[0][0] + dy * r[1][0] + dz * r[2][0]
    ly = dx * r[0][1] + dy * r[1][1] + dz * r[2][1]
    lz = dx * r[0][2] + dy * r[1][2] + dz * r[2][2]
    return lx, ly, lz


def local_to_world_dir(
    lx: Any, ly: Any, lz: Any, tf: TransformTuple
) -> tuple[Any, Any, Any]:
    """Transform a 3D direction vector from local to world coordinates.

    Args:
        lx: Local direction x component.
        ly: Local direction y component.
        lz: Local direction z component.
        tf: Pre-extracted ``(translation, rotation)`` tuple.

    Returns:
        World ``(gx, gy, gz)`` direction vector.
    """
    _, r = tf
    gx = lx * r[0][0] + ly * r[0][1] + lz * r[0][2]
    gy = lx * r[1][0] + ly * r[1][1] + lz * r[1][2]
    gz = lx * r[2][0] + ly * r[2][1] + lz * r[2][2]
    return gx, gy, gz


def local_to_world_pt(
    lx: Any, ly: Any, lz: Any, tf: TransformTuple
) -> tuple[Any, Any, Any]:
    """Transform a 3D point from local to world coordinates.

    Args:
        lx: Local x coordinate.
        ly: Local y coordinate.
        lz: Local z coordinate.
        tf: Pre-extracted ``(translation, rotation)`` tuple.

    Returns:
        World ``(gx, gy, gz)`` coordinates.
    """
    t, r = tf
    gx = lx * r[0][0] + ly * r[0][1] + lz * r[0][2] + t[0]
    gy = lx * r[1][0] + ly * r[1][1] + lz * r[1][2] + t[1]
    gz = lx * r[2][0] + ly * r[2][1] + lz * r[2][2] + t[2]
    return gx, gy, gz


def primitive_extent(prim: PrimitiveIR) -> float:
    """Return a conservative local bounding radius for scene-scale flooring.

    Args:
        prim: Primitive IR descriptor.

    Returns:
        Non-negative local extent in mm.
    """
    p = prim.params
    kind = prim.kind
    if kind == "plane":
        ap = p.get("aperture_radius")
        w = p.get("width")
        h = p.get("height")
        ext = 0.0
        if ap is not None:
            ext = max(ext, float(ap))
        if w is not None:
            ext = max(ext, 0.5 * float(w))
        if h is not None:
            ext = max(ext, 0.5 * float(h))
        return ext
    if kind == "conic":
        return float(p.get("aperture_radius") or 0.0)
    if kind == "sphere":
        r = abs(float(p["radius"]))
        ap = p.get("aperture_radius")
        return max(r, float(ap) if ap is not None else 0.0)
    if kind == "annulus":
        return max(abs(float(p["outer_radius"])), abs(float(p.get("z_offset", 0.0))))
    if kind == "frustum":
        return max(
            abs(float(p["r_front"])),
            abs(float(p["r_back"])),
            abs(float(p["z_front"])),
            abs(float(p["z_back"])),
        )
    if kind == "bspline_sag":
        ap = p.get("aperture_radius")
        x0, x1, y0, y1 = (float(v) for v in p["domain"])
        coeffs = _coeffs_to_numpy(p["coefficients"], dtype=np.float64)
        c_max = float(np.max(np.abs(coeffs))) if coeffs.size else 0.0
        return max(
            abs(float(ap)) if ap is not None else 0.0,
            abs(x0),
            abs(x1),
            abs(y0),
            abs(y1),
            c_max,
        )
    return 0.0


def intersect_plane(
    ox: Any,
    oy: Any,
    oz: Any,
    dx: Any,
    dy: Any,
    dz: Any,
    eps: Any,
    params: dict[str, Any],
    mod: Any,
) -> IntersectResult:
    """Intersect rays with an infinite or finite plane at local ``z = 0``.

    Args:
        ox: Local ray origin x.
        oy: Local ray origin y.
        oz: Local ray origin z.
        dx: Local ray direction x.
        dy: Local ray direction y.
        dz: Local ray direction z.
        eps: Self-intersection threshold.
        params: Plane IR params (``width``, ``height``, ``aperture_radius``).
        mod: Active Dr.Jit backend module.

    Returns:
        ``(t, nx, ny, nz, ngx, ngy, ngz, hit)`` in local coordinates.
    """
    Float = mod.Float
    inf_val = Float(float("inf"))
    valid_dz = dr.abs(dz) > 1e-12
    safe_dz = dr.select(valid_dz, dz, Float(1.0))
    t = dr.select(valid_dz, -oz / safe_dz, inf_val)
    hit = valid_dz & (t > eps)

    ap = params.get("aperture_radius")
    w = params.get("width")
    h = params.get("height")
    if ap is not None or (w is not None and h is not None):
        safe_t = dr.select(hit, t, Float(0.0))
        hx = ox + safe_t * dx
        hy = oy + safe_t * dy
        if ap is not None:
            ap_f = float(ap)
            in_ap = (hx * hx + hy * hy) <= (ap_f * ap_f)
        else:
            hw = 0.5 * float(w)
            hh = 0.5 * float(h)
            in_ap = (dr.abs(hx) <= hw) & (dr.abs(hy) <= hh)
        hit = hit & in_ap

    t_out = dr.select(hit, t, inf_val)
    ngx, ngy, ngz = Float(0.0), Float(0.0), Float(1.0)
    nz = dr.select(dz < 0.0, Float(1.0), Float(-1.0))
    return t_out, Float(0.0), Float(0.0), nz, ngx, ngy, ngz, hit


def intersect_conic(
    ox: Any,
    oy: Any,
    oz: Any,
    dx: Any,
    dy: Any,
    dz: Any,
    eps: Any,
    params: dict[str, Any],
    mod: Any,
) -> IntersectResult:
    """Intersect rays with a conic surface in local frame using Citardauq's formula.

    Args:
        ox: Local ray origin x.
        oy: Local ray origin y.
        oz: Local ray origin z.
        dx: Local ray direction x.
        dy: Local ray direction y.
        dz: Local ray direction z.
        eps: Self-intersection threshold.
        params: Conic IR params (``radius``, ``conic``, ``aperture_radius``).
        mod: Active Dr.Jit backend module.

    Returns:
        ``(t, nx, ny, nz, ngx, ngy, ngz, hit)`` in local coordinates.
    """
    Float = mod.Float
    inf_val = Float(float("inf"))
    radius = float(params["radius"])
    curvature = 0.0 if (radius == 0.0 or math.isinf(radius)) else 1.0 / radius
    c = Float(curvature)
    kp = 1.0 + float(params["conic"])
    ap = float(params["aperture_radius"])
    ap_r2 = ap * ap

    a = c * (dx * dx + dy * dy + kp * dz * dz)
    b = 2.0 * (c * (ox * dx + oy * dy + kp * oz * dz) - dz)
    c_0 = c * (ox * ox + oy * oy + kp * oz * oz) - 2.0 * oz

    disc = b * b - 4.0 * a * c_0
    disc_ok = disc >= 0.0
    sqrt_disc = dr.select(disc_ok, dr.sqrt(dr.maximum(disc, 1e-12)), Float(0.0))

    sign_b = dr.select(b >= 0.0, Float(1.0), Float(-1.0))
    q = -0.5 * (b + sign_b * sqrt_disc)
    a_ok = dr.abs(a) > 1e-30
    q_ok = dr.abs(q) > 1e-30
    t1 = q / dr.select(a_ok, a, Float(1.0))
    t2 = c_0 / dr.select(q_ok, q, Float(1.0))

    def _valid(t_cand: Any, solvable: Any) -> tuple[Any, Any, Any]:
        safe_t = dr.select(solvable, t_cand, Float(0.0))
        px = ox + safe_t * dx
        py = oy + safe_t * dy
        pz = oz + safe_t * dz
        in_ap = (px * px + py * py) <= ap_r2
        on_sheet = (1.0 - kp * c * pz) >= 0.0
        ok = solvable & dr.isfinite(t_cand) & (t_cand > eps) & in_ap & on_sheet
        return ok, px, py

    v1, px1, py1 = _valid(t1, disc_ok & a_ok)
    v2, px2, py2 = _valid(t2, disc_ok & q_ok)

    pick1 = v1 & (~v2 | (t1 <= t2))
    pick2 = v2 & ~pick1
    hit = pick1 | pick2

    t_best = dr.select(pick1, t1, dr.select(pick2, t2, Float(0.0)))
    t_out = dr.select(hit, t_best, inf_val)

    px = dr.select(pick1, px1, dr.select(pick2, px2, Float(0.0)))
    py = dr.select(pick1, py1, dr.select(pick2, py2, Float(0.0)))
    r2 = px * px + py * py
    under_root = dr.maximum(1.0 - kp * c * c * r2, 1e-12)
    sqrt_term = dr.sqrt(under_root)
    gx = -c * px / sqrt_term
    gy = -c * py / sqrt_term
    gz = Float(1.0)
    inv_len = dr.rsqrt(gx * gx + gy * gy + gz * gz + 1e-30)
    ngx = gx * inv_len
    ngy = gy * inv_len
    ngz = gz * inv_len

    dot = dx * ngx + dy * ngy + dz * ngz
    flip = dot > 0.0
    nx = dr.select(flip, -ngx, ngx)
    ny = dr.select(flip, -ngy, ngy)
    nz = dr.select(flip, -ngz, ngz)
    return t_out, nx, ny, nz, ngx, ngy, ngz, hit


def intersect_sphere(
    ox: Any,
    oy: Any,
    oz: Any,
    dx: Any,
    dy: Any,
    dz: Any,
    eps: Any,
    params: dict[str, Any],
    mod: Any,
) -> IntersectResult:
    """Intersect rays with a sphere centred at the local origin.

    Matches ``SphereGeometry.ray_intersect``: ``n_geom`` points inward toward
    the sphere centre (the ``back_medium_id`` side by contract).

    Args:
        ox: Local ray origin x.
        oy: Local ray origin y.
        oz: Local ray origin z.
        dx: Local ray direction x.
        dy: Local ray direction y.
        dz: Local ray direction z.
        eps: Self-intersection threshold.
        params: Sphere IR params (``radius``, optional ``aperture_radius``).
        mod: Active Dr.Jit backend module.

    Returns:
        ``(t, nx, ny, nz, ngx, ngy, ngz, hit)`` in local coordinates.
    """
    Float = mod.Float
    inf_val = Float(float("inf"))
    radius = float(params["radius"])
    inv_r = 1.0 / radius

    b = 2.0 * (ox * dx + oy * dy + oz * dz)
    c = ox * ox + oy * oy + oz * oz - radius * radius
    disc = b * b - 4.0 * c
    disc_ok = disc >= 0.0
    sqrt_disc = dr.select(disc_ok, dr.sqrt(dr.maximum(disc, 1e-12)), Float(0.0))

    t1 = (-b - sqrt_disc) * 0.5
    t2 = (-b + sqrt_disc) * 0.5
    use_t1 = disc_ok & (t1 > eps)
    use_t2 = disc_ok & ~use_t1 & (t2 > eps)
    hit = use_t1 | use_t2
    t_best = dr.select(use_t1, t1, dr.select(use_t2, t2, Float(0.0)))

    hx = ox + t_best * dx
    hy = oy + t_best * dy
    hz = oz + t_best * dz

    ap = params.get("aperture_radius")
    if ap is not None:
        ap_f = float(ap)
        hit = hit & ((hx * hx + hy * hy) <= (ap_f * ap_f))

    t_out = dr.select(hit, t_best, inf_val)

    # Outward unit normal, then negate for inward n_geom (material_back side).
    nx_out = dr.select(hit, hx * inv_r, Float(0.0))
    ny_out = dr.select(hit, hy * inv_r, Float(0.0))
    nz_out = dr.select(hit, hz * inv_r, Float(0.0))
    ngx, ngy, ngz = -nx_out, -ny_out, -nz_out

    dot = dx * nx_out + dy * ny_out + dz * nz_out
    flip = dot > 0.0
    nx = dr.select(flip, -nx_out, nx_out)
    ny = dr.select(flip, -ny_out, ny_out)
    nz = dr.select(flip, -nz_out, nz_out)
    return t_out, nx, ny, nz, ngx, ngy, ngz, hit


def intersect_annulus(
    ox: Any,
    oy: Any,
    oz: Any,
    dx: Any,
    dy: Any,
    dz: Any,
    eps: Any,
    params: dict[str, Any],
    mod: Any,
) -> IntersectResult:
    """Intersect rays with a flat annular ring at local ``z = z_offset``.

    Args:
        ox: Local ray origin x.
        oy: Local ray origin y.
        oz: Local ray origin z.
        dx: Local ray direction x.
        dy: Local ray direction y.
        dz: Local ray direction z.
        eps: Self-intersection threshold.
        params: Annulus IR params (``inner_radius``, ``outer_radius``,
            ``z_offset``).
        mod: Active Dr.Jit backend module.

    Returns:
        ``(t, nx, ny, nz, ngx, ngy, ngz, hit)`` in local coordinates.
    """
    Float = mod.Float
    inf_val = Float(float("inf"))
    r_in = float(params["inner_radius"])
    r_out = float(params["outer_radius"])
    z_off = float(params.get("z_offset", 0.0))

    valid_dz = dr.abs(dz) > 1e-12
    safe_dz = dr.select(valid_dz, dz, Float(1.0))
    t = dr.select(valid_dz, (z_off - oz) / safe_dz, inf_val)
    safe_t = dr.select(valid_dz & (t > eps), t, Float(0.0))
    hx = ox + safe_t * dx
    hy = oy + safe_t * dy
    r2 = hx * hx + hy * hy
    hit = valid_dz & (t > eps) & (r2 >= r_in * r_in) & (r2 <= r_out * r_out)

    t_out = dr.select(hit, t, inf_val)
    ngx, ngy, ngz = Float(0.0), Float(0.0), Float(1.0)
    nz = dr.select(dz > 0.0, Float(-1.0), Float(1.0))
    return t_out, Float(0.0), Float(0.0), nz, ngx, ngy, ngz, hit


def intersect_frustum(
    ox: Any,
    oy: Any,
    oz: Any,
    dx: Any,
    dy: Any,
    dz: Any,
    eps: Any,
    params: dict[str, Any],
    mod: Any,
) -> IntersectResult:
    """Intersect rays with a cylindrical frustum lateral barrel.

    Args:
        ox: Local ray origin x.
        oy: Local ray origin y.
        oz: Local ray origin z.
        dx: Local ray direction x.
        dy: Local ray direction y.
        dz: Local ray direction z.
        eps: Self-intersection threshold.
        params: Frustum IR params (``r_front``, ``r_back``, ``z_front``,
            ``z_back``).
        mod: Active Dr.Jit backend module.

    Returns:
        ``(t, nx, ny, nz, ngx, ngy, ngz, hit)`` in local coordinates.
    """
    Float = mod.Float
    inf_val = Float(float("inf"))
    r_front = float(params["r_front"])
    r_back = float(params["r_back"])
    z_front = float(params["z_front"])
    z_back = float(params["z_back"])
    h = z_back - z_front
    if abs(h) < 1e-15:
        z0 = Float(0.0)
        return inf_val, z0, z0, z0, z0, z0, z0, mod.Bool(False)

    slope = (r_back - r_front) / h
    rz = r_front + slope * (oz - z_front)
    rv = slope * dz

    a = dx * dx + dy * dy - rv * rv
    b = 2.0 * (ox * dx + oy * dy - rz * rv)
    c = ox * ox + oy * oy - rz * rz

    disc = b * b - 4.0 * a * c
    disc_ok = disc >= 0.0
    sqrt_disc = dr.sqrt(dr.maximum(disc, 0.0))

    a_small = dr.abs(a) < 1e-14
    t_lin = dr.select(dr.abs(b) > 1e-14, -c / (b + 1e-30), inf_val)
    inv2a = dr.select(a_small, Float(0.0), 1.0 / (2.0 * a + 1e-30))
    t1 = (-b - sqrt_disc) * inv2a
    t2 = (-b + sqrt_disc) * inv2a

    def _valid(t_cand: Any) -> Any:
        z_hit = oz + t_cand * dz
        in_z = (z_hit >= z_front - eps) & (z_hit <= z_back + eps)
        return disc_ok & (t_cand > eps) & in_z

    v1 = _valid(t1)
    v2 = _valid(t2)
    v_lin = _valid(t_lin)

    t_best = inf_val
    t_best = dr.select(v2, t2, t_best)
    t_best = dr.select(v1, t1, t_best)
    t_best = dr.select(a_small & v_lin, t_lin, t_best)
    hit = dr.isfinite(t_best)

    t_nrm = dr.select(hit, t_best, Float(0.0))
    hx = ox + t_nrm * dx
    hy = oy + t_nrm * dy
    hz = oz + t_nrm * dz
    rz_hit = r_front + slope * (hz - z_front)
    nx_r = hx
    ny_r = hy
    nz_r = -rz_hit * slope
    inv_len = dr.rsqrt(nx_r * nx_r + ny_r * ny_r + nz_r * nz_r + 1e-30)
    ngx = nx_r * inv_len
    ngy = ny_r * inv_len
    ngz = nz_r * inv_len

    dot = dx * ngx + dy * ngy + dz * ngz
    flip = dot > 0.0
    nx = dr.select(flip, -ngx, ngx)
    ny = dr.select(flip, -ngy, ngy)
    nz = dr.select(flip, -ngz, ngz)
    t_out = dr.select(hit, t_best, inf_val)
    return t_out, nx, ny, nz, ngx, ngy, ngz, hit


def _coeffs_to_numpy(coeffs: Any, *, dtype: Any = np.float32) -> np.ndarray:
    """Convert B-spline coefficient arrays (including Torch tensors) to NumPy."""
    if hasattr(coeffs, "detach") and hasattr(coeffs, "cpu"):
        return np.asarray(coeffs.detach().cpu().numpy(), dtype=dtype)
    return np.asarray(coeffs, dtype=dtype)


def _clamped_cubic_knots(num_spans: int) -> np.ndarray:
    """Return a clamped uniform cubic knot vector on ``[0, num_spans]``."""
    return np.concatenate(
        [
            np.zeros(_CUBIC_DEGREE, dtype=np.float64),
            np.arange(num_spans + 1.0, dtype=np.float64),
            np.full(_CUBIC_DEGREE, float(num_spans), dtype=np.float64),
        ]
    )


def _cubic_basis_at_span(knots: np.ndarray, span: int, u: float) -> np.ndarray:
    """Evaluate the four non-zero cubic B-spline basis functions in ``span``.

    Matches ``optiland.geometries.bspline_sag._basis_at_span`` (Cox-de Boor,
    The NURBS Book algorithm A2.2).
    """
    basis = np.zeros(_CUBIC_DEGREE + 1, dtype=np.float64)
    basis[0] = 1.0
    left = np.zeros(_CUBIC_DEGREE + 1, dtype=np.float64)
    right = np.zeros(_CUBIC_DEGREE + 1, dtype=np.float64)
    for j in range(1, _CUBIC_DEGREE + 1):
        left[j] = u - knots[span + 1 - j]
        right[j] = knots[span + j] - u
        saved = 0.0
        for r in range(j):
            temp = basis[r] / (right[r + 1] + left[j - r])
            basis[r] = saved + right[r + 1] * temp
            saved = left[j - r] * temp
        basis[j] = saved
    return basis


@lru_cache(maxsize=32)
def _bspline_span_polynomials(num_spans: int) -> np.ndarray:
    """Return flattened float32 power-basis coefficients for every knot span.

    Layout is row-major ``(num_spans, 4, 4)`` flattened to ``(num_spans * 16,)``:
    entry ``[s, k, p]`` is the coefficient of ``t**p`` for control point ``s+k``
    with local coordinate ``t`` in ``[0, 1]``.
    """
    knots = _clamped_cubic_knots(num_spans)
    ts = np.array([0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0], dtype=np.float64)
    vander = np.vander(ts, increasing=True)
    out = np.zeros((num_spans, _CUBIC_DEGREE + 1, _CUBIC_DEGREE + 1), dtype=np.float64)
    for s in range(num_spans):
        samples = np.array(
            [_cubic_basis_at_span(knots, s + _CUBIC_DEGREE, s + t) for t in ts]
        )
        out[s] = np.linalg.solve(vander, samples).T
    flat = np.ascontiguousarray(out, dtype=np.float32).ravel()
    flat.flags.writeable = False
    return flat


def _eval_bspline_axis(
    v: Any, lo: float, hi: float, spans: int, poly_flat: Any, mod: Any
) -> tuple[Any, list[Any], list[Any]]:
    """Evaluate 1D clamped uniform cubic B-spline basis values and slopes."""
    Float = mod.Float
    UInt32 = mod.UInt32
    scale = spans / (hi - lo)
    u = dr.clip((v - lo) * scale, Float(0.0), Float(float(spans)))
    idx = dr.clip(UInt32(dr.floor(u)), UInt32(0), UInt32(spans - 1))
    t = u - Float(idx)
    base = idx * UInt32(16)

    basis: list[Any] = []
    dbasis: list[Any] = []
    for k in range(4):
        off = base + UInt32(k * 4)
        p0 = dr.gather(Float, poly_flat, off)
        p1 = dr.gather(Float, poly_flat, off + UInt32(1))
        p2 = dr.gather(Float, poly_flat, off + UInt32(2))
        p3 = dr.gather(Float, poly_flat, off + UInt32(3))
        basis.append(p0 + t * (p1 + t * (p2 + t * p3)))
        dbasis.append((p1 + t * (2.0 * p2 + t * (3.0 * p3))) * scale)
    return idx, basis, dbasis


def _eval_bspline_departure(
    x: Any,
    y: Any,
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    nx: int,
    ny: int,
    c_flat: Any,
    poly_x: Any,
    poly_y: Any,
    mod: Any,
) -> tuple[Any, Any, Any]:
    """Evaluate bicubic B-spline departure ``(z, dz/dx, dz/dy)``."""
    Float = mod.Float
    UInt32 = mod.UInt32
    ix, bx, dbx = _eval_bspline_axis(x, x0, x1, nx - _CUBIC_DEGREE, poly_x, mod)
    iy, by, dby = _eval_bspline_axis(y, y0, y1, ny - _CUBIC_DEGREE, poly_y, mod)

    z = Float(0.0)
    dzdx = Float(0.0)
    dzdy = Float(0.0)
    nx_u = UInt32(nx)
    for a in range(4):
        row_base = (iy + UInt32(a)) * nx_u + ix
        row_z = Float(0.0)
        row_dx = Float(0.0)
        for b in range(4):
            c_ab = dr.gather(Float, c_flat, row_base + UInt32(b))
            row_z = row_z + c_ab * bx[b]
            row_dx = row_dx + c_ab * dbx[b]
        z = z + by[a] * row_z
        dzdx = dzdx + by[a] * row_dx
        dzdy = dzdy + dby[a] * row_z
    return z, dzdx, dzdy


def _conic_sag_and_slopes(
    px: Any, py: Any, c: float, kp: float, mod: Any
) -> tuple[Any, Any, Any, Any]:
    """Evaluate base conic sag, slopes ``(cx, cy)``, and domain validity mask."""
    Float = mod.Float
    if c == 0.0:
        z0 = Float(0.0)
        return z0, z0, z0, mod.Bool(True)
    r2 = px * px + py * py
    rad = 1.0 - kp * c * c * r2
    conic_ok = rad > 1e-12
    root = dr.sqrt(dr.maximum(rad, 1e-12))
    z_c = (c * r2) / (1.0 + root)
    cx = (c * px) / root
    cy = (c * py) / root
    return z_c, cx, cy, conic_ok


def intersect_bspline_sag(
    ox: Any,
    oy: Any,
    oz: Any,
    dx: Any,
    dy: Any,
    dz: Any,
    eps: Any,
    params: dict[str, Any],
    mod: Any,
) -> IntersectResult:
    """Intersect rays with a base conic plus clamped uniform bicubic B-spline sag.

    Uses the base-conic intersection as the seed (falling back to the vertex
    tangent plane when a ray misses the base conic) followed by a fixed-count
    Newton-Raphson iteration. Rays outside ``domain = [x0, x1] x [y0, y1]`` or
    outside ``aperture_radius`` are strictly rejected (never extrapolated).

    Args:
        ox: Local ray origin x.
        oy: Local ray origin y.
        oz: Local ray origin z.
        dx: Local ray direction x.
        dy: Local ray direction y.
        dz: Local ray direction z.
        eps: Self-intersection threshold.
        params: B-spline sag IR params (``radius``, ``conic``, ``domain``,
            ``coefficients``, ``aperture_radius``).
        mod: Active Dr.Jit backend module.

    Returns:
        ``(t, nx, ny, nz, ngx, ngy, ngz, hit)`` in local coordinates.
    """
    Float = mod.Float
    inf_val = Float(float("inf"))
    eps_f = float(dr.epsilon(Float))

    radius = float(params["radius"])
    c = 0.0 if (radius == 0.0 or math.isinf(radius)) else 1.0 / radius
    kp = 1.0 + float(params.get("conic", 0.0))
    x0, x1, y0, y1 = (float(v) for v in params["domain"])
    ap = params.get("aperture_radius")
    ap_r2 = float(ap) * float(ap) if ap is not None else None

    coeffs = _coeffs_to_numpy(params["coefficients"], dtype=np.float32)
    if coeffs.ndim != 2 or min(coeffs.shape) < _CUBIC_DEGREE + 1:
        raise ValueError(
            "bspline_sag coefficients must be a 2D array of at least 4 x 4, "
            f"got shape {tuple(coeffs.shape)}."
        )
    ny, nx = coeffs.shape
    c_flat = Float(np.ascontiguousarray(coeffs, dtype=np.float32).ravel())
    poly_x = Float(_bspline_span_polynomials(nx - _CUBIC_DEGREE))
    poly_y = Float(_bspline_span_polynomials(ny - _CUBIC_DEGREE))

    # Base conic seed, with vertex-plane fallback matching NewtonRaphsonGeometry.
    valid_dz = dr.abs(dz) > 1e-12
    safe_dz = dr.select(valid_dz, dz, Float(1.0))
    t_plane = dr.select(valid_dz, -oz / safe_dz, Float(0.0))
    if c == 0.0:
        t = t_plane
    else:
        c_f = Float(c)
        a = c_f * (dx * dx + dy * dy + kp * dz * dz)
        b = 2.0 * (c_f * (ox * dx + oy * dy + kp * oz * dz) - dz)
        c_0 = c_f * (ox * ox + oy * oy + kp * oz * oz) - 2.0 * oz

        disc = b * b - 4.0 * a * c_0
        disc_ok = disc >= 0.0
        sqrt_disc = dr.select(disc_ok, dr.sqrt(dr.maximum(disc, 1e-12)), Float(0.0))

        sign_b = dr.select(b >= 0.0, Float(1.0), Float(-1.0))
        q = -0.5 * (b + sign_b * sqrt_disc)
        a_ok = dr.abs(a) > 1e-30
        q_ok = dr.abs(q) > 1e-30
        t1 = q / dr.select(a_ok, a, Float(1.0))
        t2 = c_0 / dr.select(q_ok, q, Float(1.0))

        def _seed_valid(t_cand: Any, solvable: Any) -> tuple[Any, Any]:
            safe_t = dr.select(solvable, t_cand, Float(0.0))
            sx = ox + safe_t * dx
            sy = oy + safe_t * dy
            sz = oz + safe_t * dz
            on_sheet = (1.0 - kp * c_f * sz) >= 0.0
            ok = solvable & dr.isfinite(t_cand) & (t_cand > 0.0) & on_sheet
            if ap_r2 is not None:
                in_ap = (sx * sx + sy * sy) <= ap_r2
                return ok, ok & in_ap
            return ok, ok

        ok1, ap1 = _seed_valid(t1, disc_ok & a_ok)
        ok2, ap2 = _seed_valid(t2, disc_ok & q_ok)
        # Prefer admissible roots inside aperture_radius, then nearest forward root.
        pick_ap1 = ap1 & (~ap2 | (t1 <= t2))
        any_ap = ap1 | ap2
        pick_ok1 = ~any_ap & ok1 & (~ok2 | (t1 <= t2))
        has_seed = any_ap | ok1 | ok2
        t_conic = dr.select(pick_ap1 | pick_ok1, t1, t2)
        t = dr.select(has_seed, t_conic, t_plane)

    # Fixed-count Newton-Raphson loop (no nested symbolic while_loop).
    for _ in range(_BSPLINE_NEWTON_ITERS):
        px = ox + t * dx
        py = oy + t * dy
        pz = oz + t * dz
        z_c, cx, cy, conic_ok = _conic_sag_and_slopes(px, py, c, kp, mod)
        z_b, bx_s, by_s = _eval_bspline_departure(
            px, py, x0, x1, y0, y1, nx, ny, c_flat, poly_x, poly_y, mod
        )
        f = (z_c + z_b) - pz
        sx = cx + bx_s
        sy = cy + by_s
        df_dt = sx * dx + sy * dy - dz
        scale = dr.abs(sx * dx) + dr.abs(sy * dy) + dr.abs(dz)
        tau = (32.0 * eps_f) * dr.maximum(Float(1.0), scale)
        safe_df = dr.select(
            dr.abs(df_dt) > tau, df_dt, dr.select(df_dt >= 0.0, tau, -tau)
        )
        conv_tol = dr.maximum(
            Float(1e-6), (8.0 * eps_f) * dr.maximum(Float(1.0), dr.abs(t))
        )
        done = (dr.abs(f) <= conv_tol) | ~dr.isfinite(t) | ~conic_ok
        t = dr.select(done, t, t - f / safe_df)

    # Final evaluation at the converged root for residual, domain, and normals.
    px = ox + t * dx
    py = oy + t * dy
    pz = oz + t * dz
    z_c, cx, cy, conic_ok = _conic_sag_and_slopes(px, py, c, kp, mod)
    z_b, bx_s, by_s = _eval_bspline_departure(
        px, py, x0, x1, y0, y1, nx, ny, c_flat, poly_x, poly_y, mod
    )
    f_final = (z_c + z_b) - pz
    final_tol = dr.maximum(
        Float(1e-5), (16.0 * eps_f) * dr.maximum(Float(1.0), dr.abs(t))
    )
    dom_eps = (4.0 * eps_f) * max(x1 - x0, y1 - y0)
    in_domain = (
        (px >= x0 - dom_eps)
        & (px <= x1 + dom_eps)
        & (py >= y0 - dom_eps)
        & (py <= y1 + dom_eps)
    )
    in_ap = (px * px + py * py) <= ap_r2 if ap_r2 is not None else mod.Bool(True)
    hit = (
        dr.isfinite(t)
        & dr.isfinite(f_final)
        & (dr.abs(f_final) <= final_tol)
        & conic_ok
        & (t > eps)
        & in_domain
        & in_ap
    )
    t_out = dr.select(hit, t, inf_val)

    # Fixed geometric normal pointing toward local +z (front_medium -> back_medium).
    sx = cx + bx_s
    sy = cy + by_s
    inv_len = dr.rsqrt(sx * sx + sy * sy + 1.0)
    ngx = -sx * inv_len
    ngy = -sy * inv_len
    ngz = inv_len

    dot = dx * ngx + dy * ngy + dz * ngz
    flip = dot > 0.0
    nx_s = dr.select(flip, -ngx, ngx)
    ny_s = dr.select(flip, -ngy, ngy)
    nz_s = dr.select(flip, -ngz, ngz)
    return t_out, nx_s, ny_s, nz_s, ngx, ngy, ngz, hit


def intersect_primitive(
    ox: Any,
    oy: Any,
    oz: Any,
    dx: Any,
    dy: Any,
    dz: Any,
    eps: Any,
    prim: PrimitiveIR,
    mod: Any,
) -> IntersectResult:
    """Dispatch intersection for a single P2a ``PrimitiveIR`` node.

    Args:
        ox: Local ray origin x.
        oy: Local ray origin y.
        oz: Local ray origin z.
        dx: Local ray direction x.
        dy: Local ray direction y.
        dz: Local ray direction z.
        eps: Self-intersection threshold.
        prim: Primitive IR descriptor.
        mod: Active Dr.Jit backend module.

    Returns:
        ``(t, nx, ny, nz, ngx, ngy, ngz, hit)`` in local coordinates.

    Raises:
        ValueError: If ``prim.kind`` is not a supported P2a primitive.
    """
    kind = prim.kind
    params = prim.params
    if kind == "plane":
        return intersect_plane(ox, oy, oz, dx, dy, dz, eps, params, mod)
    if kind == "conic":
        return intersect_conic(ox, oy, oz, dx, dy, dz, eps, params, mod)
    if kind == "sphere":
        return intersect_sphere(ox, oy, oz, dx, dy, dz, eps, params, mod)
    if kind == "annulus":
        return intersect_annulus(ox, oy, oz, dx, dy, dz, eps, params, mod)
    if kind == "frustum":
        return intersect_frustum(ox, oy, oz, dx, dy, dz, eps, params, mod)
    if kind == "bspline_sag":
        return intersect_bspline_sag(ox, oy, oz, dx, dy, dz, eps, params, mod)
    raise ValueError(f"Unsupported primitive kind {kind!r} in Dr.Jit kernel.")
