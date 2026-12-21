"""Freeform surface: a base conic plus a bicubic B-spline departure.

The departure is a clamped, uniform cubic tensor-product spline, the same
surface as ``optiland.geometries.bspline_sag.BSplineSagGeometry``. Its control
net is converted once per launch into one 4 x 4 power-basis polynomial per knot
cell. Inside the bounce loop a sag evaluation is then 16 contiguous reads and a
Horner scheme, instead of building two sets of basis functions and gathering 16
scattered coefficients.
"""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING, Any

import drjit as dr
import numpy as np

from optiland_drjit.device import kernel_scalar, to_float, to_numpy
from optiland_drjit.primitives.analytic import (
    ConicBase,
    intersect_plane,
    nearest_root,
    normal_from_slopes,
    optional_float,
)
from optiland_drjit.primitives.base import Hit, Primitive

if TYPE_CHECKING:
    from collections.abc import Mapping
    from types import ModuleType

_DEGREE = 3
_ORDER = _DEGREE + 1
_MAX_NEWTON_STEPS = 10


def _basis_at(knots: np.ndarray, span: int, u: float) -> np.ndarray:
    """Evaluate the four non-zero cubic basis functions (NURBS Book, A2.2)."""
    basis = np.zeros(_ORDER)
    basis[0] = 1.0
    for j in range(1, _ORDER):
        saved = 0.0
        for r in range(j):
            right = knots[span + r + 1] - u
            left = u - knots[span + 1 - j + r]
            term = basis[r] / (right + left)
            basis[r] = saved + right * term
            saved = left * term
        basis[j] = saved
    return basis


@lru_cache(maxsize=32)
def span_polynomials(num_spans: int) -> np.ndarray:
    """Power-basis form of the clamped cubic basis functions of every span.

    Args:
        num_spans: Number of knot spans along the axis.

    Returns:
        Read-only array of shape ``(num_spans, 4, 4)``. Entry ``[s, k, p]`` is
        the coefficient of ``t**p``, with ``t`` in ``[0, 1]`` across span
        ``s``, in the basis function of control point ``s + k``.
    """
    knots = np.concatenate(
        [np.zeros(_DEGREE), np.arange(num_spans + 1.0), np.full(_DEGREE, num_spans)]
    )
    ts = np.linspace(0.0, 1.0, _ORDER)
    samples = np.array(
        [[_basis_at(knots, s + _DEGREE, s + t) for t in ts] for s in range(num_spans)]
    )
    vandermonde = np.vander(ts, increasing=True)
    out = np.linalg.solve(vandermonde, samples).transpose(0, 2, 1)
    out.flags.writeable = False
    return out


def _contract_axis(values: Any, rows: int, count: int, mod: ModuleType) -> Any:
    """Convert the last axis of a flat array from control points to polynomials.

    Args:
        values: Flat ``(rows, count)`` array of control values.
        rows: Number of rows.
        count: Control points per row.
        mod: Active Dr.Jit module.

    Returns:
        Flat ``(4 * spans, rows)`` array: the coefficient of ``t**p`` in span
        ``s`` is row ``4 * s + p``. The axes are swapped so that applying this
        function twice converts both axes of a control net.
    """
    spans = count - _DEGREE
    basis = mod.Float(span_polynomials(spans).astype(np.float32).ravel())
    index = dr.arange(mod.UInt32, _ORDER * spans * rows)
    row = index % rows
    coefficient = index // rows
    span, power = coefficient // _ORDER, coefficient % _ORDER
    total = mod.Float(0.0)
    for k in range(_ORDER):
        weight = dr.gather(mod.Float, basis, _ORDER * (_ORDER * span + k) + power)
        total += weight * dr.gather(mod.Float, values, row * count + span + k)
    return total


class _Axis:
    """Maps one lateral coordinate to a knot cell and its local parameter."""

    def __init__(self, low: float, high: float, spans: int, mod: ModuleType) -> None:
        self._mod = mod
        self._last = spans - 1
        self._spans = float(spans)
        self._low = kernel_scalar(low, mod)
        self._high = kernel_scalar(high, mod)
        self._slack = 4.0 * dr.epsilon(mod.Float) * (high - low)
        self.scale = kernel_scalar(spans / (high - low), mod)

    def locate(self, v: Any) -> tuple[Any, Any]:
        """Return ``(cell, t)``, clamping ``v`` to the domain."""
        u = dr.clip((v - self._low) * self.scale, 0.0, self._spans)
        cell = dr.minimum(self._mod.UInt32(dr.detach(u)), self._last)
        return cell, u - self._mod.Float(cell)

    def contains(self, v: Any) -> Any:
        """Whether ``v`` lies in the domain, to rounding error."""
        return (v >= self._low - self._slack) & (v <= self._high + self._slack)


class BSplineSag(Primitive):
    """A base conic plus a bicubic B-spline departure on a rectangle."""

    DIFFERENTIABLE = ("radius", "conic", "coefficients")

    def __init__(self, params: Mapping[str, Any], mod: ModuleType) -> None:
        """Upload the base conic and precompute the cell polynomials.

        Raises:
            ValueError: If the control net is not 2D or is smaller than 4 x 4.
        """
        super().__init__(params, mod)
        self._base = ConicBase(params, mod)
        ny, nx = params.get("shape") or np.shape(params["coefficients"]) or (0, 0)
        if min(ny, nx) < _ORDER:
            raise ValueError(
                "bspline_sag coefficients must be a 2D array of at least 4 x 4, "
                f"got shape {(ny, nx)}."
            )
        net = params["coefficients"]
        if not isinstance(net, mod.Float):
            net = mod.Float(to_numpy(net, np.float32).ravel())
        x0, x1, y0, y1 = (to_float(v) for v in params["domain"])
        self._x = _Axis(x0, x1, nx - _DEGREE, mod)
        self._y = _Axis(y0, y1, ny - _DEGREE, mod)
        self._cells_x = nx - _DEGREE
        # Flat (4 * cells_y, 4 * cells_x): rows are powers of ty, columns of tx.
        self._patches = _contract_axis(
            _contract_axis(net, ny, nx, mod), _ORDER * self._cells_x, ny, mod
        )
        dr.eval(self._patches)
        aperture = optional_float(params, "aperture_radius")
        self._r2_max = None if aperture is None else kernel_scalar(aperture**2, mod)

    @staticmethod
    def extent(params: Mapping[str, Any]) -> float:
        """Largest domain coordinate or control-net departure [mm]."""
        return max(
            float(np.max(np.abs(to_numpy(params["coefficients"])), initial=0.0)),
            *(abs(to_float(v)) for v in params["domain"]),
        )

    def _sag(self, x: Any, y: Any) -> tuple[Any, Any, Any, Any]:
        """Evaluate ``(z, dz/dx, dz/dy, inside)`` of conic plus departure."""
        mod = self._mod
        cell_x, tx = self._x.locate(x)
        cell_y, ty = self._y.locate(y)
        first = _ORDER * cell_y * self._cells_x + cell_x
        rows = [
            dr.gather(mod.Array4f, self._patches, first + p * self._cells_x)
            for p in range(_ORDER)
        ]
        value = rows[0] + ty * (rows[1] + ty * (rows[2] + ty * rows[3]))
        slope = rows[1] + ty * (2.0 * rows[2] + ty * (3.0 * rows[3]))

        z = value[0] + tx * (value[1] + tx * (value[2] + tx * value[3]))
        zx = value[1] + tx * (2.0 * value[2] + tx * (3.0 * value[3]))
        zy = slope[0] + tx * (slope[1] + tx * (slope[2] + tx * slope[3]))
        zx, zy = zx * self._x.scale, zy * self._y.scale
        if self._base.flat:
            return z, zx, zy, mod.Bool(True)
        zc, cx, cy, inside = self._base.sag(x, y)
        return zc + z, cx + zx, cy + zy, inside

    def _seed(self, o: Any, d: Any, t_min: Any) -> Any:
        """Starting distance: the base conic, else its vertex plane."""
        t_plane, _ = intersect_plane(o, d)
        if self._base.flat:
            return t_plane
        t1, ok1, t2, ok2 = self._base.roots(o, d)
        ok1 &= t1 > t_min
        ok2 &= t2 > t_min

        def in_aperture(t: Any) -> Any:
            if self._r2_max is None:
                return self._mod.Bool(True)
            x, y = o.x + t * d.x, o.y + t * d.y
            return x * x + y * y <= self._r2_max

        t_any, any_ok = nearest_root(t1, ok1, t2, ok2)
        t_best, best_ok = nearest_root(
            t1, ok1 & in_aperture(t1), t2, ok2 & in_aperture(t2)
        )
        return dr.select(best_ok, t_best, dr.select(any_ok, t_any, t_plane))

    def _newton(self, o: Any, d: Any, t: Any) -> tuple[Any, Any]:
        """Iterate to the root; return ``(t, residual)`` at the last iterate."""
        mod = self._mod
        eps = dr.epsilon(mod.Float)
        tolerance = dr.maximum(1e-6, 8.0 * eps * dr.maximum(dr.abs(o.z), dr.abs(t)))

        def body(t: Any, residual: Any, step: Any) -> tuple[Any, Any, Any]:
            z, sx, sy, _ = self._sag(o.x + t * d.x, o.y + t * d.y)
            residual = z - (o.z + t * d.z)
            slope = sx * d.x + sy * d.y - d.z
            slope = dr.copysign(dr.maximum(dr.abs(slope), 32.0 * eps), slope)
            converged = dr.abs(residual) <= tolerance
            t = dr.select(converged, t, t - residual / slope)
            step = dr.select(converged, _MAX_NEWTON_STEPS, step + 1)
            return t, residual, step

        width = dr.width(o, d)
        t, residual, _ = dr.while_loop(
            state=(t, dr.full(mod.Float, dr.inf, width), dr.zeros(mod.UInt32, width)),
            cond=lambda t, residual, step: step < _MAX_NEWTON_STEPS,
            body=body,
            label="bspline_newton",
        )
        return t, dr.abs(residual) <= 16.0 * tolerance

    def _solve(self, o: Any, d: Any, t_min: Any) -> Hit:
        """Find the root without gradients, then attach them implicitly.

        At a root of ``F(t, theta) = sag - z`` the implicit function theorem
        gives ``dt = -dF / F_t``. One Newton step from the detached root, with
        ``F`` attached and ``F_t`` detached, has exactly that derivative.
        """
        with dr.suspend_grad():
            o_, d_ = dr.detach(o), dr.detach(d)
            t, valid = self._newton(o_, d_, self._seed(o_, d_, t_min))
            valid &= dr.isfinite(t)
            t = dr.select(valid, t, 0.0)
        z, sx, sy, inside = self._sag(o.x + t * d.x, o.y + t * d.y)
        if dr.is_diff_v(self._mod.Float):
            slope = dr.detach(sx * d.x + sy * d.y - d.z)
            slope = dr.copysign(dr.maximum(dr.abs(slope), 1e-6), slope)
            t = dr.replace_grad(t, -(z - (o.z + t * d.z)) / slope)
            _, sx, sy, _ = self._sag(o.x + t * d.x, o.y + t * d.y)
        x, y = o.x + t * d.x, o.y + t * d.y
        valid &= inside & (t > t_min) & self._x.contains(x) & self._y.contains(y)
        if self._r2_max is not None:
            valid &= x * x + y * y <= self._r2_max
        return Hit(t, normal_from_slopes(sx, sy, self._mod), valid)
