"""The bounce loop: one symbolic megakernel for tracing and for replay.

:func:`trace_rays` follows rays until they end. What a detector hit does is up
to a :class:`Recorder`: the forward trace accumulates images, the gradient
replay reads a gradient image. Both therefore follow identical paths.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
from enum import IntEnum
from typing import TYPE_CHECKING, Any

import drjit as dr
from optiland.nonsequential.rng import EventSlot

from optiland_drjit.bsdf import LobeStreams
from optiland_drjit.detectors import DetectorHit
from optiland_drjit.interactions import attenuate
from optiland_drjit.rng import KeyedRng
from optiland_drjit.sources import GAUSSIAN_ATTEMPTS

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from optiland.nonsequential.ir.scene_ir import SamplingPolicy

    from optiland_drjit.detectors import Sensor
    from optiland_drjit.scene import DeviceScene
    from optiland_drjit.signatures import DetectorPlane, PathEvent

_MIN_SURVIVAL = 0.05
_SELF_HIT_ULPS = 25.0


class RayStatus(IntEnum):
    """Where a ray is, or how it ended."""

    ACTIVE = 0
    DETECTED = 1
    ABSORBED = 2
    ESCAPED = 3
    DEPTH_LIMIT = 4
    ROULETTE = 5
    FILTERED = 6  # Ended at a detector that did not record it.


@dataclass
class RayState:
    """Everything a ray carries from one bounce to the next.

    Every field costs registers and, in the gradient replay, a stored value per
    bounce. Optional fields are None when the scene does not need them.
    A ray ends exactly once, so its final ``flux`` and ``status`` replace
    separate per-ray sums for each way of ending.

    Attributes:
        o: World origin [mm].
        d: World unit direction.
        flux: Carried flux, as a fraction of the launched flux.
        bounce: Surface and detector hits so far.
        status: :class:`RayStatus` as ``UInt32``. (A ``Bool`` state variable
            breaks LLVM reverse-mode loops in Dr.Jit 1.5.)
        k: Extinction coefficient of the current medium.
        coating_loss: Flux absorbed in coatings and mirrors. This and the next
            field are float64: they add up many small steps.
        bulk_loss: Flux absorbed in media.
        loss: Contribution to the scalar loss, in the gradient replay.
        path: Signature, in a trace that tracks paths.
    """

    o: Any
    d: Any
    flux: Any
    bounce: Any
    status: Any
    k: Any = None
    coating_loss: Any = None
    bulk_loss: Any = None
    loss: Any = None
    path: Any = None  # PathState; Dr.Jit resolves these annotations at run time

    @property
    def active(self) -> Any:
        """Mask of the rays still travelling."""
        return self.status == int(RayStatus.ACTIVE)

    def finish(self, mask: Any, status: RayStatus) -> None:
        """Set the final status of the active rays in ``mask``."""
        self.status = dr.select(mask & self.active, int(status), self.status)

    def mark_event(self, event: PathEvent, mask: Any) -> None:
        """Declare what this interaction adds to the signature, if there is one.

        A later call replaces the event of an earlier one for the same ray.
        """
        if self.path is not None:
            self.path.mark(event, mask)

    def lose_to_coating(self, loss: Any, mask: Any) -> None:
        """Book float64 flux absorbed in a coating, if this trace keeps a ledger."""
        if self.coating_loss is not None:
            self.coating_loss += dr.select(mask, loss, 0.0)


class Recorder(ABC):
    """What a trace does with its hits."""

    keeps_ledger: bool
    """Whether to accumulate coating and bulk losses."""

    @abstractmethod
    def on_detector(
        self,
        state: RayState,
        index: int,
        sensor: Sensor,
        hit: DetectorHit,
        mask: Any,
    ) -> None:
        """Handle rays in ``mask`` that detector ``index`` records.

        Args:
            state: Ray state on arrival; may be updated in place.
            index: Detector index.
            sensor: The detector.
            hit: Where and how the rays arrive.
            mask: Rays that hit it and pass its path filter.
        """

    def after_detectors(self, state: RayState) -> None:  # noqa: B027 -- optional
        """Finish a bounce, after every call of :meth:`on_detector` for it."""

    def on_surface(self, index: Any, mask: Any) -> None:  # noqa: B027 -- optional
        """Handle rays in ``mask`` that reached surface ``index``."""


@dataclass(frozen=True)
class TraceSettings:
    """Numerical settings of one trace.

    Attributes:
        num_rays: Rays to launch over all emitters.
        max_depth: Maximum surface and detector hits per ray.
        min_flux_fraction: Flux fraction below which roulette may start.
        seed: Seed of the PCG32 streams.
        paths: Whether to rank paths, or how many events to keep per ray.
    """

    num_rays: int
    max_depth: int
    min_flux_fraction: float
    seed: int
    paths: bool | int = False

    def roulette_threshold(self, sampling: SamplingPolicy) -> float:
        """Flux fraction below which rays play Russian roulette."""
        return max(float(self.min_flux_fraction), float(sampling.rr_start_flux))


@dataclass(frozen=True)
class Launch:
    """A contiguous block of rays from one emitter.

    Attributes:
        emitter: Emitter index.
        first_ray: Identifier of the first ray.
        num_rays: Rays in this block.
        emitter_rays: Rays of this emitter over all blocks.
    """

    emitter: int
    first_ray: int
    num_rays: int
    emitter_rays: int


def plan_launches(rays_per_emitter: Sequence[int], size: int) -> Iterator[Launch]:
    """Split every emitter's rays into blocks of at most ``size``.

    Args:
        rays_per_emitter: Ray budget of each emitter.
        size: Largest block.

    Yields:
        Blocks in order of ray identifier.
    """
    first = 0
    for emitter, total in enumerate(rays_per_emitter):
        end = first + total
        for start in range(first, end, size):
            yield Launch(emitter, start, min(size, end - start), total)
        first = end


def _nearest_surface(
    scene: DeviceScene, o: Any, d: Any, t_min: Any
) -> tuple[Any, Any, Any]:
    """Return ``(t, index, normal)`` of the first surface along each ray."""
    mod = scene.mod
    t, index = mod.Float(dr.inf), mod.Int32(-1)
    normal = mod.Array3f(0.0, 0.0, 1.0)
    for i, surface in enumerate(scene.surfaces):
        t_i, normal_i = surface.intersect(o, d, t_min)
        closer = t_i < t
        t = dr.select(closer, t_i, t)
        index = dr.select(closer, i, index)
        normal = dr.select(closer, normal_i, normal)
    return t, index, normal


def _nearest_detector(
    scene: DeviceScene, o: Any, d: Any, t_min: Any
) -> tuple[Any, Any, tuple[Any, Any]]:
    """Return ``(t, index, (px, py))`` of the first detector along each ray."""
    mod = scene.mod
    t, index = mod.Float(dr.inf), mod.Int32(-1)
    px, py = mod.Float(0.0), mod.Float(0.0)
    for plane in scene.planes:
        i = plane.members[0]
        t_i, px_i, py_i = scene.sensors[i].intersect(o, d, t_min)
        closer = t_i < t
        t = dr.select(closer, t_i, t)
        index = dr.select(closer, i, index)
        px, py = dr.select(closer, px_i, px), dr.select(closer, py_i, py)
    return t, index, (px, py)


def make_rng(settings: TraceSettings, scene: DeviceScene) -> KeyedRng:
    """Create the random numbers of a trace, covering every reachable step."""
    steps = max(settings.max_depth, GAUSSIAN_ATTEMPTS) + 1
    return KeyedRng(settings.seed, steps, scene.mod)


def trace_rays(
    scene: DeviceScene,
    launch: Launch,
    settings: TraceSettings,
    roulette_threshold: Any,
    rng: KeyedRng,
    recorder: Recorder,
) -> tuple[Any, RayState]:
    """Launch a block of rays and follow each until it ends.

    Args:
        scene: Scene on the device.
        launch: Rays to trace.
        settings: Trace settings.
        roulette_threshold: Flux fraction below which roulette applies, on the
            device.
        rng: Random numbers from :func:`make_rng`.
        recorder: Receives the hits.

    Returns:
        ``(ray_id, state)`` with the final state of every ray.
    """
    mod = scene.mod
    width = launch.num_rays
    ray_id = dr.arange(mod.UInt32, width) + dr.opaque(mod.UInt32, launch.first_ray)
    emitter = scene.emitters[launch.emitter]
    origin, direction, wavelength = emitter.sample(rng, ray_id)
    media = scene.media_at(wavelength)
    # Per-ray stream keys do not change between bounces.
    branch_stream = rng.stream(ray_id, int(EventSlot.FRESNEL_BRANCH))
    roulette_stream = rng.stream(ray_id, int(EventSlot.RR))
    lobes = LobeStreams(rng, ray_id) if scene.interaction.has_lobes else None
    max_depth = dr.opaque(mod.UInt32, settings.max_depth)

    def step(state: RayState) -> tuple[RayState]:
        reach = dr.maximum(dr.max(dr.abs(dr.detach(state.o))), scene.scale)
        t_min = _SELF_HIT_ULPS * dr.epsilon(mod.Float) * reach
        t_surface, index, normal = _nearest_surface(scene, state.o, state.d, t_min)
        t_detector, detector, position = _nearest_detector(
            scene, state.o, state.d, t_min
        )
        t = dr.minimum(t_surface, t_detector)
        state.finish(~dr.isfinite(t), RayStatus.ESCAPED)
        active = state.active
        at_detector = active & (t_detector < t_surface)
        at_surface = active & ~at_detector
        index = dr.select(at_surface, index, -1)

        t = dr.select(active, t, 0.0)
        if media.k is not None:
            arriving = attenuate(state.flux, state.k, wavelength, t)
            if state.bulk_loss is not None:
                state.bulk_loss += mod.Float64(state.flux) - mod.Float64(arriving)
            state.flux = arriving
        segment = (state.o, state.d, t_min)
        state.o = state.o + t * state.d
        state.bounce = dr.select(active, state.bounce + 1, state.bounce)

        hit = DetectorHit(*position, state.d, wavelength)
        for plane in scene.planes:
            here = at_detector & (detector == plane.members[0])
            _read_plane(scene, plane, segment, state, hit, here, recorder)
        recorder.after_detectors(state)

        recorder.on_surface(index, at_surface)
        state.finish(scene.interaction.absorbed(index), RayStatus.ABSORBED)
        # Rays that escape at once are still at bounce 0. Their draws are not used,
        # but step -1 would read outside the random number tables.
        interaction = dr.maximum(state.bounce, 1) - 1
        u = 0.0
        if scene.interaction.is_random:
            u = rng.uniform(branch_stream, interaction)
        draws = None if lobes is None else lobes.draw(interaction)
        if state.path is not None:
            scene.paths.begin_interaction(state.path)
        scene.interaction.scatter(
            state, index, normal, wavelength, media, u, draws, t_min
        )
        if state.path is not None:
            scene.paths.commit(state.path, index)

        state.finish(state.bounce >= max_depth, RayStatus.DEPTH_LIMIT)
        _play_roulette(state, roulette_threshold, rng, roulette_stream)
        return (state,)

    def zeros(needed: bool, dtype: type) -> Any:
        return dr.zeros(dtype, width) if needed else None

    ledger = recorder.keeps_ledger
    k_start = None
    if media.k is not None:
        inside = emitter.medium_id
        k_start = dr.zeros(mod.Float, width)
        k_start += 0.0 if inside is None else media.k[inside]
    initial = RayState(
        o=origin + dr.zeros(mod.Array3f, width),
        d=direction + dr.zeros(mod.Array3f, width),
        flux=dr.ones(mod.Float, width),
        bounce=dr.zeros(mod.UInt32, width),
        status=dr.zeros(mod.UInt32, width),
        k=k_start,
        coating_loss=zeros(ledger and scene.has_lossy_coatings, mod.Float64),
        bulk_loss=zeros(ledger and scene.absorbs, mod.Float64),
        loss=zeros(not ledger, mod.Float),
        path=None if scene.paths is None else scene.paths.start(width),
    )
    (final,) = dr.while_loop(
        state=(initial,),
        cond=lambda state: state.active,
        body=step,
        max_iterations=settings.max_depth,
        label="bounce",
    )
    return ray_id, final


def _read_plane(
    scene: DeviceScene,
    plane: DetectorPlane,
    segment: tuple[Any, Any, Any],
    state: RayState,
    hit: DetectorHit,
    here: Any,
    recorder: Recorder,
) -> None:
    """Let every detector of a plane read the rays that arrive there.

    Args:
        scene: Scene on the device.
        plane: Detectors that share the plane.
        segment: Arguments ``(o, d, t_min)`` of the intersection just found.
        state: Ray state on arrival; rays that end here are finished.
        hit: How they arrive, with the position on the plane's first detector.
        here: Rays that arrived.
        recorder: Receives the hits.
    """
    read, unfiltered = scene.mod.Bool(False), False
    for i in plane.members:
        sensor = scene.sensors[i]
        if i != plane.members[0]:
            # Its pixels, and in a replay its derivatives, are its own.
            _, px, py = sensor.intersect(*segment)
            hit = replace(hit, px=px, py=py)
        accepted = None if scene.paths is None else scene.paths.accepts(i, state.path)
        mask = here if accepted is None else here & accepted
        recorder.on_detector(state, i, sensor, hit, mask)
        read |= mask
        unfiltered |= accepted is None
    if plane.absorb:
        state.finish(here if unfiltered else read, RayStatus.DETECTED)
        if not unfiltered:
            state.finish(here, RayStatus.FILTERED)


def _play_roulette(state: RayState, threshold: Any, rng: KeyedRng, stream: Any) -> None:
    """End weak rays at random and boost the survivors, without bias."""
    weak = state.active & (state.flux < threshold) & (state.flux > 0.0)
    survival = dr.clip(dr.detach(state.flux) / threshold, _MIN_SURVIVAL, 1.0)
    killed = weak & (rng.uniform(stream, state.bounce) >= survival)
    state.finish(killed, RayStatus.ROULETTE)
    state.flux = dr.select(weak & ~killed, state.flux / survival, state.flux)
