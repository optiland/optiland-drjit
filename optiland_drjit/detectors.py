"""Irradiance detectors: intersection, splatting and its adjoint.

One :class:`Footprint` per splat mode defines which pixels a hit touches and
with what weights. The forward trace scatters flux through it and the gradient
replay gathers through it, so the two passes cannot disagree.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

import drjit as dr

from optiland_drjit.device import kernel_scalar, to_float
from optiland_drjit.primitives.analytic import intersect_plane
from optiland_drjit.transforms import RigidTransform

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping
    from types import ModuleType

    from optiland.nonsequential.ir.scene_ir import SensorIR


class Footprint(ABC):
    """The separable set of pixels touched by one hit."""

    @abstractmethod
    def axis(
        self, pos: Any, count: int, real: type, mod: ModuleType
    ) -> list[tuple[Any, Any]]:
        """Return the pixels touched along one axis.

        Args:
            pos: Hit position in pixel edges: pixel ``i`` spans ``[i, i + 1]``.
            count: Number of pixels along the axis.
            real: Float type of the weights. They are normalized in this type,
                so with ``mod.Float64`` they add up to 1 to float64 rounding.
            mod: Active Dr.Jit module.

        Returns:
            ``(index, weight)`` pairs. Indices are clamped to the detector, so
            flux near an edge is folded inward and never lost.
        """


class HardFootprint(Footprint):
    """All flux goes to the pixel that was hit."""

    def axis(
        self, pos: Any, count: int, real: type, mod: ModuleType
    ) -> list[tuple[Any, Any]]:
        """Return the pixel that contains ``pos``; see :class:`Footprint`."""
        index = dr.clip(mod.Int32(dr.floor(dr.detach(pos))), 0, count - 1)
        return [(index, real(1.0))]


class _SmoothFootprint(Footprint):
    """Weights that vary smoothly with the hit position."""

    offsets: range

    @abstractmethod
    def weight(self, distance: Any) -> Any:
        """Unnormalized weight of a pixel centre ``distance`` pixels away."""

    def axis(
        self, pos: Any, count: int, real: type, mod: ModuleType
    ) -> list[tuple[Any, Any]]:
        """Return the pixels around ``pos``; see :class:`Footprint`."""
        centred = pos - 0.5
        first = dr.floor(dr.detach(centred))
        frac = centred - first
        index = mod.Int32(first)
        raw = [real(self.weight(frac - offset)) for offset in self.offsets]
        # Not `dr.rcp`: on CUDA it is only accurate to float32, even for float64.
        scale = 1.0 / sum(raw[1:], raw[0])
        return [
            (dr.clip(index + offset, 0, count - 1), w * scale)
            for offset, w in zip(self.offsets, raw, strict=True)
        ]


class BilinearFootprint(_SmoothFootprint):
    """Linear weights over the four nearest pixel centres."""

    offsets = range(2)

    def weight(self, distance: Any) -> Any:
        """Tent function of one pixel half width."""
        return 1.0 - dr.abs(distance)


class GaussianFootprint(_SmoothFootprint):
    """Gaussian weights truncated at three sigma.

    Args:
        sigma: Standard deviation in pixels, positive.
    """

    def __init__(self, sigma: float) -> None:
        """Set the kernel width and its support."""
        radius = max(1, math.ceil(3.0 * sigma))
        self.offsets = range(-radius, radius + 1)
        self._rate = -0.5 / (sigma * sigma)

    def weight(self, distance: Any) -> Any:
        """Gaussian of the distance."""
        return dr.exp(self._rate * distance * distance)


def _gaussian(params: Mapping[str, Any]) -> Footprint:
    sigma = to_float(params.get("splat_sigma", 0.5))
    return GaussianFootprint(sigma) if sigma > 0.0 else HardFootprint()


SPLATS = {
    "hard": lambda params: HardFootprint(),
    "bilinear": lambda params: BilinearFootprint(),
    "gaussian": _gaussian,
}
"""Maps every supported ``params["splat"]`` to a footprint factory."""


class IrradianceSensor:
    """A rectangular irradiance detector on the device.

    Args:
        sensor: IR node; ``to_world`` may be an attached ``mod.Float``.
        mod: Active Dr.Jit module.
    """

    def __init__(self, sensor: SensorIR, mod: ModuleType) -> None:
        """Upload the geometry and choose the splat footprint."""
        self._mod = mod
        params = sensor.params
        self.absorb = sensor.absorb
        self.nx = int(params["num_pixels_x"])
        self.ny = int(params["num_pixels_y"])
        width, height = to_float(params["width"]), to_float(params["height"])
        self._half_x = kernel_scalar(0.5 * width, mod)
        self._half_y = kernel_scalar(0.5 * height, mod)
        self._pixels_per_x = kernel_scalar(self.nx / width, mod)
        self._pixels_per_y = kernel_scalar(self.ny / height, mod)
        self._transform = RigidTransform(sensor.to_world, mod)
        self._footprint = SPLATS[params.get("splat", "bilinear")](params)

    @staticmethod
    def extent(params: Mapping[str, Any]) -> float:
        """Return the larger half side [mm]."""
        return 0.5 * max(to_float(params["width"]), to_float(params["height"]))

    @property
    def num_pixels(self) -> int:
        """Total number of pixels."""
        return self.nx * self.ny

    def intersect(self, o: Any, d: Any, t_min: Any) -> tuple[Any, Any, Any]:
        """Intersect world-space rays with the detector.

        Args:
            o: World ray origins (``mod.Array3f``).
            d: World unit directions (``mod.Array3f``).
            t_min: Smallest accepted distance.

        Returns:
            ``(t, px, py)``. ``t`` is infinity for a miss, and ``(px, py)`` is
            the hit position in pixels from the detector's corner.
        """
        o = self._transform.point_to_local(o)
        d = self._transform.direction_to_local(d)
        t, valid = intersect_plane(o, d)
        x, y = o.x + t * d.x, o.y + t * d.y
        valid &= (t > t_min) & (dr.abs(x) <= self._half_x)
        valid &= dr.abs(y) <= self._half_y
        px = (x + self._half_x) * self._pixels_per_x
        py = (y + self._half_y) * self._pixels_per_y
        return dr.select(valid, t, dr.inf), px, py

    def _pixels(self, px: Any, py: Any, real: type) -> Iterator[tuple[Any, Any]]:
        """Yield ``(flat pixel index, weight)`` over the footprint of a hit."""
        columns = self._footprint.axis(px, self.nx, real, self._mod)
        for iy, wy in self._footprint.axis(py, self.ny, real, self._mod):
            for ix, wx in columns:
                yield self._mod.UInt32(iy * self.nx + ix), wy * wx

    def splat(
        self, flux_sum: Any, square_sum: Any, px: Any, py: Any, flux: Any, mask: Any
    ) -> None:
        """Add hits to the pixel buffers.

        Args:
            flux_sum: ``mod.Float64`` buffer, one sum of flux per pixel.
            square_sum: ``mod.Float`` buffer, one sum of squared contributions
                per pixel, for the variance estimate.
            px: Hit column in pixels, from :meth:`intersect`.
            py: Hit row in pixels.
            flux: Ray flux.
            mask: Rays that hit this detector.
        """
        mod = self._mod
        flux = mod.Float64(flux)
        for pixel, weight in self._pixels(px, py, mod.Float64):
            part = flux * weight
            single = mod.Float(part)
            dr.scatter_add(flux_sum, part, pixel, mask)
            dr.scatter_add(square_sum, single * single, pixel, mask)

    def splat_adjoint(self, image: Any, px: Any, py: Any, flux: Any, mask: Any) -> Any:
        """Read a gradient image back through the footprint of each hit.

        Args:
            image: Detached derivative of the loss with respect to each pixel.
            px: Hit column in pixels (attached).
            py: Hit row in pixels (attached).
            flux: Ray flux (attached).
            mask: Rays that hit this detector.

        Returns:
            Per-ray ``sum(image * contribution)``. Its derivative is the
            derivative of the loss through these hits.
        """
        float_ = self._mod.Float
        total = float_(0.0)
        for pixel, weight in self._pixels(px, py, float_):
            total += weight * dr.gather(float_, image, pixel, mask)
        return dr.select(mask, flux * total, 0.0)
