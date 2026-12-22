"""Directions from a tabulated distribution, for IES photometry.

The intensity is bilinear in polar angle and azimuth. Both angles are sampled by
inverting the exact cumulative distribution, so no ray carries a weight.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import drjit as dr
import numpy as np

from optiland_drjit.device import to_numpy

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from types import ModuleType

# Gauss-Legendre rule on [0, 1]. For the integrand here, a linear function times
# a sine, 6 points are exact to float32 on any interval up to 180 degrees. The
# closed form is not: it cancels badly on the 1 degree intervals of a real file.
_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(6)
_NODES, _WEIGHTS = 0.5 * (_NODES + 1.0), 0.5 * _WEIGHTS

# The bracket at least halves, or Newton converges, long before this many steps.
_MAX_STEPS = 40
_STEP_TOLERANCE = 1e-7


class AngularTable:
    """A distribution over directions around local +z, tabulated in the IR.

    Args:
        params: ``EmitterIR.params`` of kind ``"ies"``.
        mod: Active Dr.Jit module.
    """

    def __init__(self, params: Mapping[str, Any], mod: ModuleType) -> None:
        """Upload the tables."""
        self._mod = mod
        theta, phi = to_numpy(params["theta"]), to_numpy(params["phi"])
        integral = to_numpy(params["phi_integral"])
        self._num_theta, self._num_phi = theta.size, phi.size
        self._theta = self._upload(theta)
        self._theta_step = self._upload(np.diff(theta))
        self._theta_cdf = self._upload(to_numpy(params["theta_cdf"]))
        self._ring = self._upload(integral[:, -1])
        self._phi = self._upload(phi)
        self._phi_step = self._upload(np.diff(phi))
        self._phi_integral = self._upload(integral)
        self._intensity = self._upload(to_numpy(params["intensity"]))

    def _upload(self, table: np.ndarray) -> Any:
        return self._mod.Float(table.reshape(-1).astype(np.float32))

    def _last_at_most(self, value: Callable[[Any], Any], target: Any, size: int) -> Any:
        """Return the last interval whose start value does not exceed the target.

        Intervals that hold no flux start and end at the same value, so none of
        them is ever returned for a target below the total.
        """
        uint = self._mod.UInt32
        first_above = dr.binary_search(1, size - 1, lambda i: value(uint(i)) <= target)
        return uint(first_above) - 1

    def _sample_polar(self, u: Any) -> tuple[Any, Any, Any]:
        """Return the table row, the position in the interval and the angle."""
        mod = self._mod

        def read(table: Any, index: Any) -> Any:
            return dr.gather(mod.Float, table, index)

        row = self._last_at_most(lambda i: read(self._theta_cdf, i), u, self._num_theta)
        start, step = read(self._theta, row), read(self._theta_step, row)
        value, end_value = read(self._ring, row), read(self._ring, row + 1)
        rise = end_value - value
        below = read(self._theta_cdf, row)
        fraction = (u - below) / (read(self._theta_cdf, row + 1) - below)

        def density(t: Any) -> Any:
            return (value + rise * t) * dr.sin(start + step * t)

        def integral(t: Any) -> Any:
            total = mod.Float(0.0)
            for node, weight in zip(_NODES.tolist(), _WEIGHTS.tolist(), strict=True):
                total += weight * density(t * node)
            return t * total

        target = fraction * integral(mod.Float(1.0))

        def body(i: Any, moving: Any, low: Any, high: Any, t: Any) -> tuple[Any, ...]:
            error = integral(t) - target
            too_far = error > 0.0
            low, high = dr.select(too_far, low, t), dr.select(too_far, t, high)
            newton = t - error / density(t)
            # A step that leaves the bracket, or is NaN, becomes a bisection.
            inside = (newton >= low) & (newton <= high)
            new = dr.select(inside, newton, 0.5 * (low + high))
            moving = (dr.abs(new - t) > _STEP_TOLERANCE) & (i + 1 < _MAX_STEPS)
            return i + 1, moving, low, high, new

        width = dr.width(u)
        _, _, _, _, t = dr.while_loop(
            state=(
                dr.zeros(mod.UInt32, width),
                dr.full(mod.Bool, True, width),
                dr.zeros(mod.Float, width),
                dr.ones(mod.Float, width),
                dr.full(mod.Float, 0.5, width),
            ),
            cond=lambda i, moving, low, high, t: moving,
            body=body,
            label="ies_polar_inversion",
        )
        return row, t, start + step * t

    def _sample_azimuth(self, row: Any, t: Any, u: Any) -> Any:
        """Sample the azimuth on the blend of two table rows."""
        mod, stride = self._mod, self._num_phi

        def blend(table: Any, column: Any) -> Any:
            index = row * stride + column
            low = dr.gather(mod.Float, table, index)
            high = dr.gather(mod.Float, table, index + stride)
            return (1.0 - t) * low + t * high

        target = u * blend(self._phi_integral, mod.UInt32(stride - 1))
        column = self._last_at_most(
            lambda i: blend(self._phi_integral, i), target, stride
        )
        first = blend(self._intensity, column)
        last = blend(self._intensity, column + 1)
        step = dr.gather(mod.Float, self._phi_step, column)
        area = dr.maximum(target - blend(self._phi_integral, column), 0.0) / step
        # Solve first * s + (last - first) * s**2 / 2 = area for s in [0, 1].
        root = dr.sqrt(dr.maximum(first * first + 2.0 * (last - first) * area, 0.0))
        denominator = first + root
        s = dr.select(denominator > 0.0, 2.0 * area / denominator, 0.0)
        return dr.gather(mod.Float, self._phi, column) + step * dr.minimum(s, 1.0)

    def sample(self, u1: Any, u2: Any) -> tuple[Any, Any]:
        """Map two uniforms to a direction.

        Args:
            u1: Uniforms for the polar angle.
            u2: Uniforms for the azimuth.

        Returns:
            Polar angles from local +z and azimuths from local +x [rad].
        """
        row, t, theta = self._sample_polar(u1)
        return theta, self._sample_azimuth(row, t, u2)
