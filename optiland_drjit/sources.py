"""Ray generation for the emitters in a scene.

``EMITTERS`` maps every supported ``EmitterIR.kind`` to its class. To add a
kind, implement :class:`Emitter` and register it here.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

import drjit as dr
import numpy as np
from optiland.nonsequential.rng import EventSlot

from optiland_drjit.device import kernel_scalar, to_float
from optiland_drjit.ies import AngularTable
from optiland_drjit.transforms import RigidTransform

if TYPE_CHECKING:
    from collections.abc import Mapping
    from types import ModuleType

    from optiland.nonsequential.ir.scene_ir import EmitterIR

    from optiland_drjit.rng import KeyedRng

GAUSSIAN_ATTEMPTS = 32
"""Rejection attempts of the truncated Gaussian profile, fixed by core."""

COLLIMATED_PROFILES = frozenset({"tophat", "gaussian"})


class _SourceDraws:
    """The uniform draws of one ray launch, all at bounce 0."""

    def __init__(self, rng: KeyedRng, ray_id: Any, mod: ModuleType) -> None:
        self._rng = rng
        self._ray_id = ray_id
        self._mod = mod

    def __call__(self, slot: EventSlot, attempt: Any = 0) -> Any:
        """Draw one uniform per ray from ``slot``."""
        stream = self._rng.stream(self._ray_id, int(slot))
        return self._rng.uniform(stream, self._mod.UInt32(attempt))


class _Spectrum:
    """Discrete wavelength sampling from an IR spectrum dict."""

    def __init__(self, spectrum: Mapping[str, Any], mod: ModuleType) -> None:
        self._mod = mod
        lines = np.asarray(spectrum["wavelengths"], dtype=np.float64).reshape(-1)
        self._count = lines.size
        if self._count == 1:
            self._line = kernel_scalar(lines[0], mod)
            return
        weights = np.asarray(spectrum["weights"], dtype=np.float64).reshape(-1)
        cdf = np.cumsum(weights) / np.sum(weights)
        self._lines = mod.Float(lines.astype(np.float32))
        self._cdf = mod.Float(cdf.astype(np.float32))

    def sample(self, draw: _SourceDraws) -> Any:
        """Return wavelengths [um]; a single line is returned as a scalar."""
        if self._count == 1:
            return self._line
        float_, u = self._mod.Float, draw(EventSlot.SOURCE_WAVELENGTH)
        index = dr.binary_search(
            0,
            self._count - 1,
            lambda i: dr.gather(float_, self._cdf, self._mod.UInt32(i)) < u,
        )
        return dr.gather(float_, self._lines, self._mod.UInt32(index))


class Emitter(ABC):
    """A ray source: a transform, a spectrum and a local emission profile.

    Args:
        emitter: IR node; ``to_world`` may be an attached ``mod.Float``.
        mod: Active Dr.Jit module.
    """

    def __init__(self, emitter: EmitterIR, mod: ModuleType) -> None:
        """Upload the transform and spectrum; subclasses add their profile."""
        self._mod = mod
        self._transform = RigidTransform(emitter.to_world, mod)
        self._spectrum = _Spectrum(emitter.params["spectrum"], mod)
        self.medium_id = emitter.medium_id

    @staticmethod
    def extent(params: Mapping[str, Any]) -> float:
        """Return a bound on the local emission coordinates [mm]."""
        return max(
            to_float(params.get("aperture_radius") or 0.0),
            0.5 * to_float(params.get("width") or 0.0),
            0.5 * to_float(params.get("height") or 0.0),
        )

    @abstractmethod
    def _sample_local(self, draw: _SourceDraws) -> tuple[Any, Any]:
        """Return local origins and unit directions as ``mod.Array3f``."""

    def sample(self, rng: KeyedRng, ray_id: Any) -> tuple[Any, Any, Any]:
        """Launch one ray per identifier.

        Args:
            rng: Random numbers of this trace.
            ray_id: Ray identifiers (``mod.UInt32``).

        Returns:
            ``(origin, direction, wavelength)`` in world coordinates.
        """
        draw = _SourceDraws(rng, ray_id, self._mod)
        with dr.suspend_grad():
            origin, direction = self._sample_local(draw)
            wavelength = self._spectrum.sample(draw)
        return (
            self._transform.point_to_world(origin),
            self._transform.direction_to_world(direction),
            wavelength,
        )


def _on_disk(radius: Any, u1: Any, u2: Any, mod: ModuleType) -> Any:
    """Map two uniforms to a uniform point on a disk at ``z = 0``."""
    sin, cos = dr.sincos(dr.two_pi * u2)
    r = radius * dr.sqrt(u1)
    return mod.Array3f(r * cos, r * sin, 0.0)


class _Cone:
    """Directions within a half angle of local +z, uniform in solid angle."""

    def __init__(self, params: Mapping[str, Any], mod: ModuleType) -> None:
        self._mod = mod
        self.half_angle_deg = to_float(params.get("half_angle_deg", 90.0))
        cos_max = math.cos(math.radians(self.half_angle_deg))
        self._span = kernel_scalar(1.0 - cos_max, mod)

    def cosine(self, u: Any) -> Any:
        """Sample the direction cosine to the axis."""
        return 1.0 - u * self._span

    def direction(self, cosine: Any, u: Any) -> Any:
        """Build the unit direction from its axial cosine and an azimuth draw."""
        sin, cos = dr.sincos(dr.two_pi * u)
        sine = dr.sqrt(dr.maximum(1.0 - cosine * cosine, 0.0))
        return self._mod.Array3f(sine * cos, sine * sin, cosine)


class CollimatedEmitter(Emitter):
    """Parallel rays along local +z from a disk, top-hat or Gaussian."""

    def __init__(self, emitter: EmitterIR, mod: ModuleType) -> None:
        """Upload the aperture and profile.

        Raises:
            ValueError: If the profile is unknown.
        """
        super().__init__(emitter, mod)
        profile = emitter.params.get("profile", "tophat")
        if profile not in COLLIMATED_PROFILES:
            raise ValueError(f"Unsupported collimated profile {profile!r}.")
        radius = to_float(emitter.params["aperture_radius"])
        self._radius = kernel_scalar(radius, mod)
        self._sigma = None
        if profile == "gaussian":
            sigma = emitter.params.get("gaussian_sigma") or 0.5 * radius
            self._sigma = kernel_scalar(sigma, mod)

    def _sample_local(self, draw: _SourceDraws) -> tuple[Any, Any]:
        mod = self._mod
        if self._sigma is None:
            u1, u2 = draw(EventSlot.SOURCE_U1), draw(EventSlot.SOURCE_U2)
            origin = _on_disk(self._radius, u1, u2, mod)
        else:
            origin = self._sample_gaussian(draw)
        return origin, mod.Array3f(0.0, 0.0, 1.0)

    def _sample_gaussian(self, draw: _SourceDraws) -> Any:
        """Rejection-sample a Gaussian truncated at the aperture.

        A ray that is rejected on every attempt lands on the rim, as in core.
        """
        mod = self._mod
        width = dr.width(draw(EventSlot.SOURCE_U1))

        def body(attempt: Any, done: Any, x: Any, y: Any) -> tuple[Any, ...]:
            u1 = draw(EventSlot.SOURCE_U1, attempt)
            sin, cos = dr.sincos(dr.two_pi * draw(EventSlot.SOURCE_U2, attempt))
            exhausted = attempt == GAUSSIAN_ATTEMPTS
            r = self._sigma * dr.sqrt(-2.0 * dr.log(dr.maximum(u1, 1e-30)))
            r = dr.select(exhausted, self._radius, r)
            accepted = exhausted | (r <= self._radius)
            return attempt + 1, mod.UInt32(accepted), r * cos, r * sin

        _, _, x, y = dr.while_loop(
            state=(
                dr.zeros(mod.UInt32, width),
                dr.zeros(mod.UInt32, width),
                dr.zeros(mod.Float, width),
                dr.zeros(mod.Float, width),
            ),
            cond=lambda attempt, done, x, y: done == 0,
            body=body,
            label="gaussian_rejection",
        )
        return mod.Array3f(x, y, 0.0)


class PointEmitter(Emitter):
    """Rays from one point into a cone, uniform in solid angle."""

    def __init__(self, emitter: EmitterIR, mod: ModuleType) -> None:
        """Upload the emission cone."""
        super().__init__(emitter, mod)
        self._cone = _Cone(emitter.params, mod)

    def _sample_local(self, draw: _SourceDraws) -> tuple[Any, Any]:
        cosine = self._cone.cosine(draw(EventSlot.SOURCE_U1))
        direction = self._cone.direction(cosine, draw(EventSlot.SOURCE_U2))
        return self._mod.Array3f(0.0, 0.0, 0.0), direction


class ExtendedEmitter(Emitter):
    """A flat disk or rectangle, Lambertian or emitting into a cone."""

    def __init__(self, emitter: EmitterIR, mod: ModuleType) -> None:
        """Upload the emitting area and the cone."""
        super().__init__(emitter, mod)
        params = emitter.params
        radius = params.get("aperture_radius")
        self._radius = None if radius is None else kernel_scalar(radius, mod)
        self._width = kernel_scalar(params.get("width") or 1.0, mod)
        self._height = kernel_scalar(params.get("height") or 1.0, mod)
        self._cone = _Cone(params, mod)

    def _sample_local(self, draw: _SourceDraws) -> tuple[Any, Any]:
        u1, u2 = draw(EventSlot.SOURCE_U1), draw(EventSlot.SOURCE_U2)
        if self._radius is not None:
            origin = _on_disk(self._radius, u1, u2, self._mod)
        else:
            x, y = (u1 - 0.5) * self._width, (u2 - 0.5) * self._height
            origin = self._mod.Array3f(x, y, 0.0)
        u3 = draw(EventSlot.SOURCE_U3)
        lambertian = self._cone.half_angle_deg >= 90.0
        cosine = dr.sqrt(u3) if lambertian else self._cone.cosine(u3)
        return origin, self._cone.direction(cosine, draw(EventSlot.SOURCE_U4))


class IESEmitter(Emitter):
    """A point, disk or rectangle with a tabulated angular distribution."""

    def __init__(self, emitter: EmitterIR, mod: ModuleType) -> None:
        """Upload the emitting area and the table."""
        super().__init__(emitter, mod)
        radius, width, height = (
            None if value is None else kernel_scalar(value, mod)
            for value in map(emitter.params.get, ("aperture_radius", "width", "height"))
        )
        self._radius, self._size = radius, (width, height)
        self._table = AngularTable(emitter.params, mod)

    def _sample_origin(self, draw: _SourceDraws) -> Any:
        width, height = self._size
        if self._radius is None and width is None:
            return self._mod.Array3f(0.0, 0.0, 0.0)
        u1, u2 = draw(EventSlot.SOURCE_U1), draw(EventSlot.SOURCE_U2)
        if self._radius is not None:
            return _on_disk(self._radius, u1, u2, self._mod)
        return self._mod.Array3f((u1 - 0.5) * width, (u2 - 0.5) * height, 0.0)

    def _sample_local(self, draw: _SourceDraws) -> tuple[Any, Any]:
        theta, phi = self._table.sample(
            draw(EventSlot.SOURCE_U3), draw(EventSlot.SOURCE_U4)
        )
        sin_theta, cos_theta = dr.sincos(theta)
        sin_phi, cos_phi = dr.sincos(phi)
        direction = self._mod.Array3f(
            sin_theta * cos_phi, sin_theta * sin_phi, cos_theta
        )
        return self._sample_origin(draw), direction


EMITTERS: dict[str, type[Emitter]] = {
    "collimated": CollimatedEmitter,
    "point": PointEmitter,
    "extended": ExtendedEmitter,
    "ies": IESEmitter,
}
