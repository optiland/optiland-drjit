"""The scene as the kernel sees it: every ``SceneIR`` node on the device."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from optiland_drjit.detectors import SENSORS, make_sensor
from optiland_drjit.device import kernel_scalar, to_numpy
from optiland_drjit.interactions import MediaSamples, Surface, SurfaceInteraction
from optiland_drjit.primitives import PRIMITIVES
from optiland_drjit.signatures import DetectorPlane, SignatureTracker
from optiland_drjit.sources import EMITTERS, Emitter
from optiland_drjit.tables import SpectralLookup

if TYPE_CHECKING:
    from collections.abc import Iterator
    from types import ModuleType

    from optiland.nonsequential.ir.scene_ir import SceneIR

    from optiland_drjit.signatures import PathPlan


def coordinate_scale(ir: SceneIR) -> float:
    """Bound the world coordinates that occur in a scene.

    The bound sets the float32 self-intersection threshold: a ray cannot be
    located better than a few ulps of the largest coordinate it has had.

    Args:
        ir: Lowered scene with host-side values.

    Returns:
        The largest absolute coordinate [mm], at least 1.
    """

    def extents() -> Iterator[tuple[Any, float]]:
        for emitter in ir.emitters:
            yield emitter.to_world, Emitter.extent(emitter.params)
        for prim in ir.primitives:
            yield prim.to_world, PRIMITIVES[prim.kind].extent(prim.params)
        for sensor in ir.sensors:
            yield sensor.to_world, SENSORS[sensor.kind].extent(sensor.params)

    return max(
        1.0,
        *(
            float(np.abs(to_numpy(to_world)[:3, 3]).max()) + extent
            for to_world, extent in extents()
        ),
    )


class DeviceScene:
    """A lowered scene uploaded to one Dr.Jit module.

    Args:
        ir: Supported scene. Differentiable values may already be attached
            ``mod.Float`` arrays (see :mod:`optiland_drjit.parameters`).
        scale: Result of :func:`coordinate_scale` for the host-side scene.
        mod: Active Dr.Jit module.
        plan: What to track of each ray's path; None for nothing.
    """

    def __init__(
        self, ir: SceneIR, scale: float, mod: ModuleType, plan: PathPlan | None = None
    ) -> None:
        """Upload every node."""
        self.mod = mod
        self.scale = kernel_scalar(scale, mod)
        self.surfaces = [Surface(prim, mod) for prim in ir.primitives]
        self.sensors = [make_sensor(sensor, ir.emitters, mod) for sensor in ir.sensors]
        self.paths = None if plan is None else SignatureTracker(plan, mod)
        self.planes = (
            [DetectorPlane((i,), s.absorb) for i, s in enumerate(self.sensors)]
            if plan is None
            else plan.planes
        )
        self.emitters = [EMITTERS[e.kind](e, mod) for e in ir.emitters]
        self.interaction = SurfaceInteraction(self.surfaces, ir.sampling, mod)
        self.has_lossy_coatings = any(
            s.lossy or (s.lobe is not None and not s.lobe.lossless)
            for s in self.surfaces
        )
        self.absorbs = any(
            m.k_table is not None and bool(np.any(m.k_table.values > 0.0))
            for m in ir.media
        )
        self._n = [SpectralLookup(m.n_table, mod) for m in ir.media]
        self._k = [SpectralLookup(m.k_table, mod) for m in ir.media]

    def media_at(self, wavelength: Any) -> MediaSamples:
        """Look up the constants of every medium at each ray's wavelength."""
        n = [lookup(wavelength) for lookup in self._n]
        k = [lookup(wavelength) for lookup in self._k] if self.absorbs else None
        return MediaSamples(n, k)
