"""The forward trace: launches rays and accumulates images and the ledger."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import drjit as dr
import numpy as np
from optiland.nonsequential._utils import distribute_ray_budget

from optiland_drjit.device import Variant, kernel_scalar, load_module, to_float
from optiland_drjit.kernel import (
    RayState,
    RayStatus,
    Recorder,
    TraceSettings,
    make_rng,
    plan_launches,
    trace_rays,
)
from optiland_drjit.path_log import HitLog, PathTally
from optiland_drjit.scene import DeviceScene, coordinate_scale
from optiland_drjit.signatures import plan_paths

if TYPE_CHECKING:
    from collections.abc import Sequence
    from types import ModuleType

    from optiland.nonsequential.ir.scene_ir import SceneIR

    from optiland_drjit.detectors import IrradianceSensor

# Bounds the rounding error of the float32 sums of squares (spec section 6.3).
_MAX_LAUNCH = 1 << 24

# A trace that tracks paths also logs every detected ray, in 24 bytes or more.
_MAX_LOGGED_LAUNCH = 1 << 22

# Totals are spread over this many cells, summed on the host. Atomic adds from
# all rays into a single cell would serialize the GPU.
_SPREAD = 4096

# Ledger rows: one per final status, then the two losses along the way.
_COATING_ROW = len(RayStatus)
_BULK_ROW = _COATING_ROW + 1
_NUM_ROWS = _BULK_ROW + 1


class _ImageRecorder(Recorder):
    """Accumulates one launch into device buffers, in units of launched flux."""

    keeps_ledger = True

    def __init__(
        self,
        sensors: Sequence[IrradianceSensor],
        num_surfaces: int,
        mod: ModuleType,
        log: HitLog | None = None,
    ) -> None:
        """Allocate zeroed buffers."""
        self._mod = mod
        self.log = log
        self.flux = [dr.zeros(mod.Float64, s.num_pixels) for s in sensors]
        self.square = [dr.zeros(mod.Float, s.num_pixels) for s in sensors]
        self.hits = [dr.zeros(mod.UInt32, _SPREAD) for _ in sensors]
        self.surface_hit = dr.zeros(mod.UInt32, max(1, num_surfaces))
        self.ledger = dr.zeros(mod.Float64, _NUM_ROWS * _SPREAD)
        self.count = dr.zeros(mod.UInt32, len(RayStatus) * _SPREAD)

    def on_detector(
        self,
        state: RayState,
        index: int,
        sensor: IrradianceSensor,
        position: tuple[Any, Any],
        mask: Any,
    ) -> None:
        """Splat the hits into the detector's image."""
        px, py = position
        sensor.splat(self.flux[index], self.square[index], px, py, state.flux, mask)
        lane = dr.arange(self._mod.UInt32, dr.width(state.flux)) % _SPREAD
        dr.scatter_add(self.hits[index], self._mod.UInt32(1), lane, mask)
        if self.log is not None:
            self.log.mark(index, mask)

    def after_detectors(self, state: RayState) -> None:
        """Log the paths of the rays just recorded."""
        if self.log is not None:
            self.log.append(state.path, state.flux)

    def on_surface(self, index: Any, mask: Any) -> None:
        """Flag surfaces that were reached (idempotent, so not atomic)."""
        dr.scatter(self.surface_hit, self._mod.UInt32(1), self._mod.UInt32(index), mask)

    def close(self, ray_id: Any, state: RayState) -> None:
        """Book every ray's final flux and evaluate the kernel."""
        mod = self._mod
        lane = ray_id % _SPREAD
        cell = state.status * _SPREAD + lane
        dr.scatter_add(self.ledger, mod.Float64(state.flux), cell)
        dr.scatter_add(self.count, mod.UInt32(1), cell, state.flux > 0.0)
        for row, loss in (
            (_COATING_ROW, state.coating_loss),
            (_BULK_ROW, state.bulk_loss),
        ):
            if loss is not None:
                dr.scatter_add(self.ledger, loss, row * _SPREAD + lane)
        dr.eval(
            self.flux,
            self.square,
            self.hits,
            self.surface_hit,
            self.ledger,
            self.count,
            () if self.log is None else self.log.buffers,
        )


@dataclass
class ForwardTally:
    """Float64 host totals of a forward trace.

    Attributes:
        rays_per_emitter: Rays launched by each emitter.
        flux_in: Launched flux [W].
        scale: Coordinate bound of the scene, reused by the gradient replay.
        flux: Flat flux image of each detector [W].
        square: Flat sum of squared ray contributions per detector [W^2].
        hits: Rays recorded by each detector.
        surface_hit: Whether each surface was reached.
        ended: Flux by final :class:`RayStatus` [W].
        ended_count: Rays by final status, not counting rays with no flux.
        coating_loss: Flux absorbed in coatings and mirrors [W].
        bulk_loss: Flux absorbed in media [W].
        paths: Flux by path, in a trace that tracks paths.
        elapsed: Wall-clock time [s].
    """

    rays_per_emitter: list[int]
    flux_in: float
    scale: float
    flux: list[np.ndarray]
    square: list[np.ndarray]
    hits: list[int]
    surface_hit: np.ndarray
    ended: np.ndarray = field(default_factory=lambda: np.zeros(len(RayStatus)))
    ended_count: np.ndarray = field(
        default_factory=lambda: np.zeros(len(RayStatus), dtype=np.int64)
    )
    coating_loss: float = 0.0
    bulk_loss: float = 0.0
    paths: PathTally | None = None
    elapsed: float = 0.0

    def add(self, launch: _ImageRecorder, flux_per_ray: float) -> None:
        """Add one evaluated launch, scaled to watts."""
        for i, (flux, square, hits) in enumerate(
            zip(launch.flux, launch.square, launch.hits, strict=True)
        ):
            self.flux[i] += flux.numpy() * flux_per_ray
            self.square[i] += square.numpy().astype(np.float64) * flux_per_ray**2
            self.hits[i] += int(hits.numpy().sum(dtype=np.int64))
        reached = launch.surface_hit.numpy()[: self.surface_hit.size]
        self.surface_hit |= reached > 0
        rows = launch.ledger.numpy().reshape(_NUM_ROWS, _SPREAD).sum(axis=1)
        rows *= flux_per_ray
        self.ended += rows[: len(RayStatus)]
        self.coating_loss += float(rows[_COATING_ROW])
        self.bulk_loss += float(rows[_BULK_ROW])
        counts = launch.count.numpy().reshape(len(RayStatus), _SPREAD)
        self.ended_count += counts.sum(axis=1, dtype=np.int64)
        if self.paths is not None:
            self.paths.add(launch.log, flux_per_ray)


def trace_forward(
    ir: SceneIR, settings: TraceSettings, variant: Variant
) -> ForwardTally:
    """Trace a scene without gradients.

    Args:
        ir: Lowered scene that the backend supports.
        settings: Trace settings.
        variant: Dr.Jit target.

    Returns:
        Images, ledger and counts.
    """
    start = time.perf_counter()
    plan = plan_paths(ir, settings.paths)
    mod = load_module(variant)
    fluxes = [to_float(e.params.get("total_flux", 0.0)) for e in ir.emitters]
    budget = distribute_ray_budget(settings.num_rays, fluxes) if fluxes else []
    scale = coordinate_scale(ir)
    scene = DeviceScene(ir, scale, mod, plan)
    rng = make_rng(settings, scene)
    threshold = kernel_scalar(settings.roulette_threshold(ir.sampling), mod)
    tally = ForwardTally(
        rays_per_emitter=budget,
        flux_in=float(sum(fluxes)),
        scale=scale,
        flux=[np.zeros(s.num_pixels) for s in scene.sensors],
        square=[np.zeros(s.num_pixels) for s in scene.sensors],
        hits=[0] * len(scene.sensors),
        surface_hit=np.zeros(len(scene.surfaces), dtype=bool),
        paths=None if plan is None else PathTally(ir, plan, sum(budget)),
    )
    hits_per_ray = 1
    size = _MAX_LAUNCH if plan is None else _MAX_LOGGED_LAUNCH
    for launch in plan_launches(budget, size):
        while True:
            log = None
            if plan is not None:
                log = HitLog(plan, hits_per_ray * launch.num_rays, mod)
            recorder = _ImageRecorder(scene.sensors, len(scene.surfaces), mod, log)
            rays = trace_rays(scene, launch, settings, threshold, rng, recorder)
            recorder.close(*rays)
            if log is None or log.num_records <= log.capacity:
                break
            # Transmissive detectors read a ray more than once. Trace the same
            # rays again, now that the size of the log is known.
            hits_per_ray = math.ceil(log.num_records / launch.num_rays)
        tally.add(recorder, fluxes[launch.emitter] / launch.emitter_rays)
    tally.elapsed = time.perf_counter() - start
    return tally
