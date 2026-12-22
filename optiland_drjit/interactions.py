"""What happens to a ray at a surface: absorption, reflection, refraction.

Reads only values lowered into the IR (tables, medium ids, sampling policy).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import drjit as dr

from optiland_drjit.bsdf import LOBES
from optiland_drjit.device import kernel_scalar
from optiland_drjit.primitives import PRIMITIVES
from optiland_drjit.signatures import PathEvent
from optiland_drjit.tables import CoatingLookup, MirrorLookup
from optiland_drjit.transforms import RigidTransform

if TYPE_CHECKING:
    from collections.abc import Sequence
    from types import ModuleType

    from optiland.nonsequential.ir.scene_ir import PrimitiveIR, SamplingPolicy

    from optiland_drjit.bsdf import LobeDraws
    from optiland_drjit.kernel import RayState

COMPONENT_KINDS = frozenset({"absorbing", "reflective", "refractive"})

_AUTO_REFLECT_RANGE = (0.25, 0.75)
_MIN_PROBABILITY = 1e-12


@dataclass
class MediaSamples:
    """Optical constants of every medium at the wavelength of each ray.

    A ray keeps its wavelength, so these are looked up once per launch.

    Attributes:
        n: Refractive index per medium id.
        k: Extinction coefficient per medium id; None in a lossless scene.
    """

    n: Sequence[Any]
    k: Sequence[Any] | None


class Surface:
    """One IR primitive on the device: shape, placement and optical role.

    Args:
        prim: IR node, in which differentiable values may be attached arrays.
        mod: Active Dr.Jit module.
    """

    def __init__(self, prim: PrimitiveIR, mod: ModuleType) -> None:
        """Upload the geometry, coatings and reflectance."""
        self._shape = PRIMITIVES[prim.kind](prim.params, mod)
        self._transform = RigidTransform(prim.to_world, mod)
        self.kind = prim.component_kind
        self.front_medium = prim.front_medium_id
        self.back_medium = prim.back_medium_id
        self.coatings = [
            None if table is None else CoatingLookup(table, mod)
            for table in (prim.coating_front, prim.coating_back)
        ]
        self.mirror = MirrorLookup(prim.mirror_reflectance, mod)
        self.lobe = None
        if self.kind != "absorbing" and prim.bsdf.kind != "none":
            self.lobe = LOBES[prim.bsdf.kind](prim.bsdf.params, mod)
            self.scatter_fraction = kernel_scalar(prim.scatter_fraction, mod)

    @property
    def lossy(self) -> bool:
        """Whether a coating or mirror here can absorb flux."""
        if self.kind == "reflective":
            return not self.mirror.lossless
        return self.kind == "refractive" and any(self.coatings)

    def intersect(self, o: Any, d: Any, t_min: Any) -> tuple[Any, Any]:
        """Intersect world-space rays.

        Returns:
            ``(t, normal)``: distance (infinity for a miss) and the world unit
            normal, which points from the front into the back medium.
        """
        hit = self._shape.intersect(
            self._transform.point_to_local(o),
            self._transform.direction_to_local(d),
            t_min,
        )
        return hit.t, self._transform.direction_to_world(hit.normal)


def attenuate(flux: Any, k: Any, wavelength: Any, distance: Any) -> Any:
    """Apply Beer-Lambert absorption along a path.

    Args:
        flux: Ray flux.
        k: Extinction coefficient of the medium.
        wavelength: Vacuum wavelength [um].
        distance: Path length [mm].

    Returns:
        ``flux * exp(-4 pi k distance / wavelength)``.
    """
    um_per_mm = 1e3
    return flux * dr.exp(-4.0 * math.pi * um_per_mm * k * distance / wavelength)


class SurfaceInteraction:
    """Applies the physics of whichever surface each ray has reached.

    Args:
        surfaces: Every surface of the scene; a hit is identified by its index.
        sampling: Branch-sampling policy of the scene.
        mod: Active Dr.Jit module.
    """

    def __init__(
        self, surfaces: Sequence[Surface], sampling: SamplingPolicy, mod: ModuleType
    ) -> None:
        """Group the surfaces by role, so unused physics costs nothing."""
        self._mod = mod
        self._policy = sampling.reflect_prob
        self._fixed_probability = (
            None if isinstance(self._policy, str) else kernel_scalar(self._policy, mod)
        )

        def of_kind(kind: str) -> list[tuple[int, Surface]]:
            return [(i, s) for i, s in enumerate(surfaces) if s.kind == kind]

        self._absorbing = of_kind("absorbing")
        self._mirrors = of_kind("reflective")
        self._refractive = of_kind("refractive")
        self.is_random = bool(self._refractive)
        self.has_lobes = any(s.lobe for _, s in self._mirrors + self._refractive)

    def _any_of(self, group: list[tuple[int, Surface]], index: Any) -> Any:
        """Mask of rays whose surface is in ``group``."""
        mask = self._mod.Bool(False)
        for i, _ in group:
            mask |= index == i
        return mask

    def absorbed(self, index: Any) -> Any:
        """Mask of rays that end on an absorbing surface."""
        return self._any_of(self._absorbing, index)

    def scatter(
        self,
        state: RayState,
        index: Any,
        normal: Any,
        wavelength: Any,
        media: MediaSamples,
        u: Any,
        draws: LobeDraws | None,
        clearance: Any,
    ) -> None:
        """Reflect, refract or scatter rays in place.

        Args:
            state: Ray state; direction, flux, medium and coating loss change.
            index: Surface reached by each ray, or -1 for none.
            normal: World geometric normal at the hit.
            wavelength: Wavelength of each ray [um].
            media: Optical constants of the scene's media.
            u: Uniform draw that selects the reflected or refracted branch.
            draws: Uniform draws for the BSDF lobes; None in a scene without.
            clearance: Distance [mm] by which scattered rays leave the surface.
        """
        direction = state.d
        cos_signed = dr.dot(direction, normal)
        to_back = cos_signed > 0.0
        cos_i = dr.abs(cos_signed)
        facing = dr.select(to_back, -normal, normal)
        reflected = dr.normalize(direction + 2.0 * cos_i * facing)
        if self._mirrors:
            self._reflect(state, index, reflected, wavelength, cos_i)
            scattered, _ = self._enter_lobes(
                state, index, self._mirrors, direction, facing, draws, clearance
            )
            # Whatever its side: a mirror has no far medium.
            state.mark_event(PathEvent.SCATTER_R, scattered)
        if self._refractive:
            incidence = (direction, facing, cos_i, to_back)
            reflect = self._refract(
                state, index, incidence, reflected, wavelength, media, u
            )
            # As in core, a lobe gets the direction after the Fresnel branch.
            scattered, transmitted = self._enter_lobes(
                state, index, self._refractive, state.d, facing, draws, clearance
            )
            state.mark_event(PathEvent.SCATTER_R, scattered)
            state.mark_event(PathEvent.SCATTER_T, transmitted)
            if media.k is not None:
                # The lobe, not the Fresnel branch, decides the medium.
                stays = dr.select(scattered, ~transmitted, reflect)
                self._change_medium(state, index, to_back ^ stays, media)

    def _enter_lobes(
        self,
        state: RayState,
        index: Any,
        group: list[tuple[int, Surface]],
        incident: Any,
        normal: Any,
        draws: LobeDraws | None,
        clearance: Any,
    ) -> tuple[Any, Any]:
        """Scatter a random ``scatter_fraction`` of the rays in place.

        The branch is drawn from the detached fraction, so its weight is
        exactly 1 but carries the derivative with respect to the fraction.

        Returns:
            ``(scattered, transmitted)``: the rays that entered a lobe, and
            those of them that left on the far side.
        """
        mod = self._mod
        scattered, transmitted = mod.Bool(False), mod.Bool(False)
        for i, surface in group:
            if surface.lobe is None:
                continue
            hit = index == i
            fraction = surface.scatter_fraction
            probability = dr.detach(fraction)
            enters = hit & (draws.branch < probability)
            if dr.grad_enabled(fraction):
                gate = dr.select(
                    enters,
                    fraction / probability,
                    (1.0 - fraction) / (1.0 - probability),
                )
                gate = dr.replace_grad(mod.Float(1.0), gate)
                state.flux = dr.select(hit, state.flux * gate, state.flux)

            sample = surface.lobe.sample(incident, normal, draws)
            state.d = dr.select(enters, sample.direction, state.d)
            if not surface.lobe.lossless:
                kept = state.flux * sample.weight
                lost = mod.Float64(state.flux) - mod.Float64(kept)
                state.lose_to_coating(lost, enters)
                state.flux = dr.select(enters, kept, state.flux)
            # A grazing ray would hit its own surface again: the rounding error
            # of its origin is too large compared with its angle.
            axis = dr.detach(normal)
            side = dr.copysign(clearance, dr.dot(dr.detach(sample.direction), axis))
            state.o = dr.select(enters, state.o + side * axis, state.o)
            scattered |= enters
            transmitted |= enters & sample.transmitted
        return scattered, transmitted

    def _change_medium(
        self, state: RayState, index: Any, to_back: Any, media: MediaSamples
    ) -> None:
        """Set the medium behind (``to_back``) or in front of each interface."""
        for i, surface in self._refractive:
            k = dr.select(
                to_back, media.k[surface.back_medium], media.k[surface.front_medium]
            )
            state.k = dr.select(index == i, k, state.k)

    def _reflect(
        self, state: RayState, index: Any, reflected: Any, wavelength: Any, cos_i: Any
    ) -> None:
        """Send rays off mirrors, charging the shortfall to the coating."""
        for i, surface in self._mirrors:
            hit = index == i
            state.d = dr.select(hit, reflected, state.d)
            state.mark_event(PathEvent.MIRROR_R, hit)
            if surface.mirror.lossless:
                continue
            kept = state.flux * surface.mirror(wavelength, cos_i)
            lost = self._mod.Float64(state.flux) - self._mod.Float64(kept)
            state.lose_to_coating(lost, hit)
            state.flux = dr.select(hit, kept, state.flux)

    def _coated(
        self, index: Any, to_back: Any, wavelength: Any, cos_i: Any
    ) -> tuple[Any, Any, Any]:
        """Look up ``(R, T, coated)`` for the side each ray arrives from."""
        mod = self._mod
        r, t, coated = mod.Float(0.0), mod.Float(1.0), mod.Bool(False)
        for i, surface in self._refractive:
            for coating, side in zip(
                surface.coatings, (to_back, ~to_back), strict=True
            ):
                if coating is not None:
                    hit = (index == i) & side
                    r_side, t_side = coating(wavelength, cos_i)
                    r = dr.select(hit, r_side, r)
                    t = dr.select(hit, t_side, t)
                    coated |= hit
        return r, t, coated

    def _reflect_probability(self, reflectance: Any) -> Any:
        """Detached probability of sampling the reflected branch."""
        if self._policy == "fresnel":
            p = dr.detach(reflectance)
        elif self._policy == "auto":
            p = dr.clip(dr.detach(reflectance), *_AUTO_REFLECT_RANGE)
        else:
            p = self._fixed_probability
        return dr.clip(p, _MIN_PROBABILITY, 1.0 - _MIN_PROBABILITY)

    def _refract(
        self,
        state: RayState,
        index: Any,
        incidence: tuple[Any, Any, Any, Any],
        reflected: Any,
        wavelength: Any,
        media: MediaSamples,
        u: Any,
    ) -> Any:
        """Split rays at dielectric interfaces by sampling one branch.

        The branch is drawn from a detached probability ``p``, and the flux is
        weighted by the attached ``R / p`` or ``T / (1 - p)``. The derivative
        of that weight is how the Fresnel terms reach the gradient, even when
        ``p = R`` makes its value exactly 1.

        Returns:
            Mask of the rays that took the reflected branch.
        """
        mod = self._mod
        direction, facing, cos_i, to_back = incidence
        hit = mod.Bool(False)
        n_front, n_back = mod.Float(1.0), mod.Float(1.0)
        for i, surface in self._refractive:
            here = index == i
            hit |= here
            n_front = dr.select(here, media.n[surface.front_medium], n_front)
            n_back = dr.select(here, media.n[surface.back_medium], n_back)

        n1 = dr.select(to_back, n_front, n_back)
        n2 = dr.select(to_back, n_back, n_front)
        ratio = n1 / n2
        sin2_t = ratio * ratio * dr.maximum(1.0 - cos_i * cos_i, 0.0)
        total_reflection = sin2_t > 1.0
        cos_t = dr.sqrt(dr.maximum(1.0 - sin2_t, 1e-12))
        r_s = (n1 * cos_i - n2 * cos_t) / (n1 * cos_i + n2 * cos_t)
        r_p = (n2 * cos_i - n1 * cos_t) / (n2 * cos_i + n1 * cos_t)
        r = 0.5 * (r_s * r_s + r_p * r_p)
        t = 1.0 - r
        coated = mod.Bool(False)
        if any(surface.lossy for _, surface in self._refractive):
            r_coat, t_coat, coated = self._coated(index, to_back, wavelength, cos_i)
            r = dr.select(coated, r_coat, r)
            t = dr.select(coated, t_coat, t)
            absorbed = dr.maximum(1.0 - r - t, 0.0) * state.flux
            state.lose_to_coating(mod.Float64(absorbed), coated & ~total_reflection)

        p = self._reflect_probability(r)
        reflect = total_reflection | (u < p)
        state.mark_event(PathEvent.FRESNEL_R, hit & reflect)
        weight = dr.select(reflect, r / p, t / dr.maximum(1.0 - p, _MIN_PROBABILITY))
        if self._policy == "fresnel":
            # The value is exactly 1 here; do not let rounding leak flux.
            weight = dr.select(
                reflect | ~coated, dr.replace_grad(mod.Float(1.0), weight), weight
            )
        weight = dr.select(total_reflection, 1.0, weight)

        refracted = dr.normalize(ratio * direction + (ratio * cos_i - cos_t) * facing)
        state.d = dr.select(hit, dr.select(reflect, reflected, refracted), state.d)
        state.flux = dr.select(hit, state.flux * weight, state.flux)
        return reflect
