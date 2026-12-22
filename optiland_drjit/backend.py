"""The tracer backend that core Optiland discovers and calls."""

from __future__ import annotations

import dataclasses
import secrets
from typing import TYPE_CHECKING, get_args

from optiland.nonsequential._utils import DEFAULT_BATCH_SIZE, get_detector_names
from optiland.nonsequential.backends.base import (
    TracerBackend,
    Unsupported,
    UnsupportedSceneError,
)
from optiland.nonsequential.backends.registry import ir_requires_grad
from optiland.nonsequential.ir.lower import lower

from optiland_drjit.device import Variant, VariantRequest, resolve_variant, to_float
from optiland_drjit.forward import trace_forward
from optiland_drjit.kernel import TraceSettings
from optiland_drjit.parameters import find_unsupported_gradients
from optiland_drjit.results import build_result
from optiland_drjit.support import find_unsupported_nodes

if TYPE_CHECKING:
    from optiland.nonsequential.ir.scene_ir import SceneIR
    from optiland.nonsequential.scene import NSQScene
    from optiland.nonsequential.tracer import SimulationResult


def _name_sensors(ir: SceneIR, scene: NSQScene) -> SceneIR:
    """Name the sensors of a lowered scene as ``SimulationResult`` reports them."""
    sensors = tuple(
        dataclasses.replace(sensor, name=name or sensor.name)
        for sensor, name in zip(ir.sensors, get_detector_names(scene), strict=True)
    )
    return dataclasses.replace(ir, sensors=sensors)


def _complete_far_field(ir: SceneIR, scene: NSQScene) -> tuple[SceneIR, list]:
    """Add what the IR of a far-field detector lacks, from the live detector.

    Without it, a detector with another angular range or aperture than the
    default would be traced with wrong bins.

    Returns:
        ``(ir, problems)``, with one problem per detector that does not tell.
    """
    sensors, problems = list(ir.sensors), []
    for i, (sensor, detector) in enumerate(
        zip(ir.sensors, scene.detectors, strict=True)
    ):
        if sensor.kind != "far_field":
            continue
        edges = getattr(detector, "_theta_edges", None)
        radius = getattr(detector.geometry, "aperture_radius", None)
        if edges is None or radius is None:
            reason = "Cannot read the angular range and aperture of this detector."
            problems.append(Unsupported(f"sensors[{i}]", reason))
            continue
        live = {"theta_max_deg": float(edges[-1]), "aperture_radius": to_float(radius)}
        sensors[i] = dataclasses.replace(sensor, params={**sensor.params, **live})
    return dataclasses.replace(ir, sensors=tuple(sensors)), problems


def trace_scene_ir(
    ir: SceneIR, settings: TraceSettings, variant: Variant
) -> SimulationResult:
    """Trace a lowered scene, with gradients if any parameter requires them.

    Args:
        ir: Scene that passed :meth:`DrJitBackend.unsupported`.
        settings: Trace settings.
        variant: Dr.Jit target.

    Returns:
        Detector images, the energy ledger and diagnostics.
    """
    if ir_requires_grad(ir):
        from optiland_drjit.prb import trace_with_gradients  # noqa: PLC0415

        return trace_with_gradients(ir, settings, variant)
    return build_result(ir, trace_forward(ir, settings, variant), variant)


class DrJitBackend(TracerBackend):
    """Dr.Jit CPU (LLVM) and GPU (CUDA) non-sequential ray-tracing backend.

    The backend traces a scene completely or refuses it before launching a ray
    (D-26). Conic and B-spline shape parameters, placement, source flux and
    scatter fractions are differentiable when given as Torch tensors; material
    and coating parameters are not (D-13).
    """

    supported_ir_versions: tuple[int, int] = (3, 6)
    priority: int = 10
    # Core versions without this flag never pass ``ir``.
    accepts_ir: bool = True
    supports_paths: bool = True

    def __init__(
        self, variant: VariantRequest = "auto", seed: int | None = None
    ) -> None:
        """Initialize the backend.

        Args:
            variant: ``"cuda"``, ``"llvm"``, or ``"auto"`` to prefer CUDA and
                fall back to LLVM.
            seed: Default seed for traces that do not pass one.

        Raises:
            ValueError: If ``variant`` is not one of these names.
        """
        if variant not in get_args(VariantRequest):
            raise ValueError(
                f"Unsupported variant {variant!r}; expected 'auto', 'cuda', or 'llvm'."
            )
        self.variant: VariantRequest = variant
        self._seed = seed

    def resolve_variant(self) -> Variant:
        """Return the concrete variant that a trace would run on.

        Raises:
            RuntimeError: If it is unavailable, with install instructions.
        """
        return resolve_variant(self.variant)

    def unsupported(self, ir: SceneIR, *, requires_grad: bool) -> list[Unsupported]:
        """List everything that prevents this backend from tracing a scene.

        A missing Dr.Jit target counts, so ``backend="auto"`` falls back to the
        reference engine on a host with neither CUDA nor LLVM. The angular range
        and aperture of a far-field detector are not in the IR, so only
        :meth:`trace` can check them.

        Args:
            ir: Lowered scene.
            requires_grad: Whether any parameter in ``ir`` requires gradients.

        Returns:
            All problems found; empty if the scene can be traced.
        """
        problems = find_unsupported_nodes(ir)
        if requires_grad:
            problems += find_unsupported_gradients(ir)
        try:
            self.resolve_variant()
        except RuntimeError as error:
            problems.append(Unsupported("variant", str(error)))
        return problems

    def trace(
        self,
        scene: NSQScene,
        num_rays: int,
        max_depth: int = 16,
        min_flux_fraction: float = 1e-6,
        batch_size: int = DEFAULT_BATCH_SIZE,
        seed: int | None = None,
        record_paths: bool | int = False,
        paths: bool | int = False,
        *,
        ir: SceneIR | None = None,
    ) -> SimulationResult:
        """Trace a scene.

        Args:
            scene: Scene to trace.
            num_rays: Rays to launch over all sources.
            max_depth: Maximum surface and detector hits per ray.
            min_flux_fraction: Flux fraction below which Russian roulette may
                start; the scene's sampling policy can raise it.
            batch_size: Ignored; the backend sizes its own launches.
            seed: Seed of this trace. Defaults to the backend's seed, else a
                random one.
            record_paths: Must be False; path recording is not available.
            paths: Whether to rank the paths into each detector as
                ``result.paths``, or how many events to keep per ray (4 to 16).
                Path filters turn tracking on by themselves.
            ir: ``scene`` as lowered by the caller, with tables, for this trace.
                Lowered here if None.

        Returns:
            Detector images, the energy ledger and diagnostics. The images are
            attached Torch tensors if the scene holds parameters that require
            gradients.

        Raises:
            NotImplementedError: If ``record_paths`` is requested, or ``paths``
                with an Optiland version that has no path signatures.
            UnsupportedSceneError: If the scene cannot be traced.
        """
        if record_paths:
            raise NotImplementedError("DrJitBackend cannot record ray paths.")

        if ir is None:
            ir = lower(scene, strict=False, tables=True)
        ir = _name_sensors(ir, scene)
        ir, problems = _complete_far_field(ir, scene)
        low, high = self.supported_ir_versions
        if not low <= ir.schema_version <= high:
            reason = (
                f"IR version {ir.schema_version} is outside the supported range "
                f"[{low}, {high}]."
            )
            problems.append(Unsupported("schema_version", reason))
        requires_grad = ir_requires_grad(ir)
        problems += self.unsupported(ir, requires_grad=requires_grad)
        if problems:
            raise UnsupportedSceneError("drjit", problems)

        if seed is None:
            seed = secrets.randbits(31) if self._seed is None else self._seed
        settings = TraceSettings(
            num_rays=int(num_rays),
            max_depth=int(max_depth),
            min_flux_fraction=float(min_flux_fraction),
            seed=int(seed),
            paths=paths,
        )
        return trace_scene_ir(ir, settings, self.resolve_variant())
