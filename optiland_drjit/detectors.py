"""Detectors: intersection, splatting and its adjoint.

One :class:`Footprint` per splat mode defines which pixels a hit touches and
with what weights. The forward trace scatters flux through it and the gradient
replay gathers through it, so the two passes cannot disagree.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import drjit as dr
import numpy as np

from optiland_drjit.device import kernel_scalar, to_float
from optiland_drjit.primitives.analytic import intersect_plane
from optiland_drjit.transforms import RigidTransform

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence
    from types import ModuleType

    from optiland.nonsequential.ir.scene_ir import EmitterIR, SensorIR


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


@dataclass(frozen=True)
class DetectorHit:
    """How rays arrive at a detector.

    Attributes:
        px: Hit column in pixels, from :meth:`Sensor.intersect`.
        py: Hit row in pixels.
        direction: World unit direction.
        wavelength: Wavelength [um].
    """

    px: Any
    py: Any
    direction: Any
    wavelength: Any


class Sensor(ABC):
    """A detector on the device, which adds up flux in a flat array of pixels.

    Args:
        sensor: IR node; ``to_world`` may be an attached ``mod.Float``.
        mod: Active Dr.Jit module.
    """

    def __init__(self, sensor: SensorIR, mod: ModuleType) -> None:
        """Upload the placement."""
        self._mod = mod
        self.absorb = sensor.absorb
        self._transform = RigidTransform(sensor.to_world, mod)

    @staticmethod
    @abstractmethod
    def extent(params: Mapping[str, Any]) -> float:
        """Return a bound on the local coordinates that limit precision [mm]."""

    @property
    @abstractmethod
    def num_pixels(self) -> int:
        """Total number of pixels."""

    @abstractmethod
    def intersect(self, o: Any, d: Any, t_min: Any) -> tuple[Any, Any, Any]:
        """Intersect world-space rays with the detector.

        Args:
            o: World ray origins (``mod.Array3f``).
            d: World unit directions (``mod.Array3f``).
            t_min: Smallest accepted distance.

        Returns:
            ``(t, px, py)``. ``t`` is infinity for a miss, and ``(px, py)`` is
            the hit position in pixels from the detector's corner, or 0 if the
            detector does not record positions.
        """

    @abstractmethod
    def _pixels(self, hit: DetectorHit, real: type) -> Iterator[tuple[Any, Any]]:
        """Yield ``(flat pixel index, weight)`` over the footprint of a hit."""

    def splat(
        self, flux_sum: Any, square_sum: Any, hit: DetectorHit, flux: Any, mask: Any
    ) -> None:
        """Add hits to the pixel buffers.

        Args:
            flux_sum: ``mod.Float64`` buffer, one sum of flux per pixel.
            square_sum: ``mod.Float`` buffer, one sum of squared contributions
                per pixel, for the variance estimate.
            hit: Where and how the rays arrive.
            flux: Ray flux.
            mask: Rays that hit this detector.
        """
        mod = self._mod
        flux = mod.Float64(flux)
        for pixel, weight in self._pixels(hit, mod.Float64):
            part = flux * weight
            single = mod.Float(part)
            dr.scatter_add(flux_sum, part, pixel, mask)
            dr.scatter_add(square_sum, single * single, pixel, mask)

    def splat_adjoint(self, image: Any, hit: DetectorHit, flux: Any, mask: Any) -> Any:
        """Read a gradient image back through the footprint of each hit.

        Args:
            image: Detached derivative of the loss with respect to each pixel.
            hit: Where and how the rays arrive (attached).
            flux: Ray flux (attached).
            mask: Rays that hit this detector.

        Returns:
            Per-ray ``sum(image * contribution)``. Its derivative is the
            derivative of the loss through these hits.
        """
        float_ = self._mod.Float
        total = float_(0.0)
        for pixel, weight in self._pixels(hit, float_):
            total += weight * dr.gather(float_, image, pixel, mask)
        return dr.select(mask, flux * total, 0.0)


class IrradianceSensor(Sensor):
    """A rectangular irradiance detector on the device.

    Args:
        sensor: IR node; ``to_world`` may be an attached ``mod.Float``.
        mod: Active Dr.Jit module.
    """

    def __init__(self, sensor: SensorIR, mod: ModuleType) -> None:
        """Upload the geometry and choose the splat footprint."""
        super().__init__(sensor, mod)
        params = sensor.params
        self.nx = int(params["num_pixels_x"])
        self.ny = int(params["num_pixels_y"])
        width, height = to_float(params["width"]), to_float(params["height"])
        self._half_x = kernel_scalar(0.5 * width, mod)
        self._half_y = kernel_scalar(0.5 * height, mod)
        self._pixels_per_x = kernel_scalar(self.nx / width, mod)
        self._pixels_per_y = kernel_scalar(self.ny / height, mod)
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
        """Intersect the rectangle; see :meth:`Sensor.intersect`."""
        o = self._transform.point_to_local(o)
        d = self._transform.direction_to_local(d)
        t, valid = intersect_plane(o, d)
        x, y = o.x + t * d.x, o.y + t * d.y
        valid &= (t > t_min) & (dr.abs(x) <= self._half_x)
        valid &= dr.abs(y) <= self._half_y
        px = (x + self._half_x) * self._pixels_per_x
        py = (y + self._half_y) * self._pixels_per_y
        return dr.select(valid, t, dr.inf), px, py

    def _pixels(self, hit: DetectorHit, real: type) -> Iterator[tuple[Any, Any]]:
        """Yield the pixels of the splat; see :class:`Sensor`."""
        columns = self._footprint.axis(hit.px, self.nx, real, self._mod)
        for iy, wy in self._footprint.axis(hit.py, self.ny, real, self._mod):
            for ix, wx in columns:
                yield self._mod.UInt32(iy * self.nx + ix), wy * wx


def _edges_in_float32(edges: np.ndarray, lines: np.ndarray) -> np.ndarray:
    """Round bin edges so that every line stays in its float64 bin.

    A line just below an edge can round to the same float32 value, which would
    move all its flux into the next bin. Such an edge is moved up by one ulp.
    """
    rounded = edges.astype(np.float32)
    shared = np.zeros(edges.shape, dtype=bool)
    for line in lines:
        shared |= (np.float32(line) == rounded) & (line < edges)
    return np.where(shared, np.nextafter(rounded, np.float32(np.inf)), rounded)


class SpectralSensor(IrradianceSensor):
    """An irradiance detector with one image per wavelength bin.

    Args:
        sensor: IR node.
        mod: Active Dr.Jit module.
        lines: Every wavelength that the scene emits [um].
    """

    def __init__(self, sensor: SensorIR, mod: ModuleType, lines: np.ndarray) -> None:
        """Upload the geometry and the bin edges."""
        super().__init__(sensor, mod)
        edges = np.asarray(sensor.params["wavelength_bins"], dtype=np.float64)
        self._bins = edges.size - 1
        # The outer edges are not needed: light beyond them is clamped.
        self._inner_edges = mod.Float(_edges_in_float32(edges, lines)[1:-1])

    @property
    def num_pixels(self) -> int:
        """Number of pixels times wavelength bins."""
        return super().num_pixels * self._bins

    def _pixels(self, hit: DetectorHit, real: type) -> Iterator[tuple[Any, Any]]:
        """Yield the splat in the bin of each ray; see :class:`Sensor`."""
        mod, u32 = self._mod, self._mod.UInt32
        band = u32(0)
        if self._bins > 1:
            band = u32(
                dr.binary_search(
                    0,
                    self._bins - 1,
                    lambda i: (
                        dr.gather(mod.Float, self._inner_edges, u32(i))
                        <= hit.wavelength
                    ),
                )
            )
        for pixel, weight in super()._pixels(hit, real):
            yield pixel * self._bins + band, weight


class FarFieldSensor(Sensor):
    """A flat disk that bins ray directions by polar angle and azimuth.

    The buffers hold two images: first the light that travels along local +z,
    then the light that travels against it.

    The IR of core has no ``theta_max_deg`` and ``aperture_radius``. They must
    be added to ``params`` before the scene is uploaded.
    """

    def __init__(self, sensor: SensorIR, mod: ModuleType) -> None:
        """Upload the aperture and the bins."""
        super().__init__(sensor, mod)
        params = sensor.params
        self._num_theta = int(params["num_bins_theta"])
        self._num_phi = int(params["num_bins_phi"])
        theta_max = math.radians(to_float(params["theta_max_deg"]))
        self._bins_per_theta = kernel_scalar(self._num_theta / theta_max, mod)
        self._r2_max = kernel_scalar(to_float(params["aperture_radius"]) ** 2, mod)

    @staticmethod
    def extent(params: Mapping[str, Any]) -> float:
        """Return 0: the default aperture of 1 km says nothing about the scene."""
        return 0.0

    @property
    def num_pixels(self) -> int:
        """Number of angular bins times two directions of travel."""
        return 2 * self._num_theta * self._num_phi

    def intersect(self, o: Any, d: Any, t_min: Any) -> tuple[Any, Any, Any]:
        """Intersect the disk; see :meth:`Sensor.intersect`."""
        o = self._transform.point_to_local(o)
        d = self._transform.direction_to_local(d)
        t, valid = intersect_plane(o, d)
        x, y = o.x + t * d.x, o.y + t * d.y
        valid &= (t > t_min) & (x * x + y * y <= self._r2_max)
        zero = self._mod.Float(0.0)
        return dr.select(valid, t, dr.inf), zero, zero

    def _pixels(self, hit: DetectorHit, real: type) -> Iterator[tuple[Any, Any]]:
        """Yield the bin of the ray direction; see :class:`Sensor`."""
        mod = self._mod
        d = self._transform.direction_to_local(dr.detach(hit.direction))
        # Not `acos`: in float32 it is off by 0.02 deg near the axis.
        theta = dr.atan2(dr.sqrt(d.x * d.x + d.y * d.y), dr.abs(d.z))
        # Centred on azimuth 0, so that an axial ray falls into the same bin as
        # in core and is not moved by rounding.
        turns = dr.atan2(d.y, d.x) / dr.two_pi
        column = turns * self._num_phi + 0.5 * self._num_phi

        def to_bin(position: Any, count: int) -> Any:
            return dr.clip(mod.Int32(dr.floor(position)), 0, count - 1)

        row = to_bin(theta * self._bins_per_theta, self._num_theta)
        row = dr.select(d.z < 0.0, row + self._num_theta, row)
        yield (
            mod.UInt32(row * self._num_phi + to_bin(column, self._num_phi)),
            real(1.0),
        )


SENSORS: dict[str, type[Sensor]] = {
    "irradiance": IrradianceSensor,
    "spectral": SpectralSensor,
    "far_field": FarFieldSensor,
}
"""Maps every supported ``SensorIR.kind`` to its class."""


def make_sensor(
    sensor: SensorIR, emitters: Sequence[EmitterIR], mod: ModuleType
) -> Sensor:
    """Upload a detector.

    Args:
        sensor: IR node of a supported kind.
        emitters: Light sources of the scene, for their spectral lines.
        mod: Active Dr.Jit module.
    """
    if sensor.kind == "spectral":
        lines = [np.ravel(e.params["spectrum"]["wavelengths"]) for e in emitters]
        return SpectralSensor(sensor, mod, np.concatenate(lines or [np.empty(0)]))
    return SENSORS[sensor.kind](sensor, mod)
