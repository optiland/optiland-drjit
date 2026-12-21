"""Dr.Jit tracer backend entry point for Optiland non-sequential scenes."""

from __future__ import annotations

import dataclasses
import secrets
import sys
from dataclasses import fields, is_dataclass
from typing import TYPE_CHECKING, Any, Literal

import drjit as dr
from optiland.backend.utils import is_torch_tensor
from optiland.nonsequential._utils import DEFAULT_BATCH_SIZE, get_detector_names
from optiland.nonsequential.backends.base import (
    TracerBackend,
    Unsupported,
    UnsupportedSceneError,
)
from optiland.nonsequential.backends.registry import ir_requires_grad
from optiland.nonsequential.ir.lower import lower
from optiland.nonsequential.ir.scene_ir import IR_SCHEMA_VERSION

from optiland_drjit.kernel import trace_scene_ir

if TYPE_CHECKING:
    from optiland.nonsequential.ir.scene_ir import SceneIR
    from optiland.nonsequential.scene import NSQScene
    from optiland.nonsequential.tracer import SimulationResult

Variant = Literal["auto", "cuda", "llvm"]
ConcreteVariant = Literal["cuda", "llvm"]

_SUPPORTED_PRIMITIVES = frozenset({"plane", "conic", "sphere", "annulus", "frustum"})
_SUPPORTED_COMPONENTS = frozenset({"refractive", "reflective", "absorbing"})
_SUPPORTED_EMITTERS = frozenset({"collimated", "point", "extended"})
_SUPPORTED_PROFILES = frozenset({"tophat", "gaussian"})
_SUPPORTED_SPLATS = frozenset({"hard", "bilinear", "gaussian"})


def _llvm_install_hint() -> str:
    """Return OS-specific LLVM install steps and ``DRJIT_LIBLLVM_PATH`` hint."""
    if sys.platform == "win32":
        return (
            "Install LLVM on Windows (`winget install LLVM.LLVM`) and set "
            '$env:DRJIT_LIBLLVM_PATH = "C:\\Program Files\\LLVM\\bin\\LLVM-C.dll" '
            "before importing drjit."
        )
    if sys.platform == "darwin":
        return (
            "Install LLVM on macOS (`brew install llvm`) and set "
            '`export DRJIT_LIBLLVM_PATH="$(brew --prefix llvm)/lib/libLLVM.dylib"` '
            "before importing drjit."
        )
    return (
        "Install LLVM on Linux (e.g. `sudo apt-get install llvm`) and set "
        "`export DRJIT_LIBLLVM_PATH=/usr/lib/llvm-<ver>/lib/libLLVM.so` "
        "if it is not on the default library search path."
    )


def _has_grad_tensor(value: Any) -> bool:
    """Return True if ``value`` contains a ``torch.Tensor`` with ``requires_grad``."""
    if is_torch_tensor(value):
        return bool(value.requires_grad)
    if isinstance(value, dict):
        return any(_has_grad_tensor(v) for v in value.values())
    if isinstance(value, list | tuple):
        return any(_has_grad_tensor(v) for v in value)
    if is_dataclass(value) and not isinstance(value, type):
        return any(_has_grad_tensor(getattr(value, f.name)) for f in fields(value))
    return False


class DrJitBackend(TracerBackend):
    """Dr.Jit CPU (LLVM) and GPU (CUDA) non-sequential ray-tracing backend.

    Selects CUDA when available and falls back to LLVM in ``"auto"`` mode.
    Enforces strict IR compatibility (D-26) and rejects tabulated material
    or coating gradients (D-13) before any ray is launched.
    """

    supported_ir_versions: tuple[int, int] = (IR_SCHEMA_VERSION, IR_SCHEMA_VERSION)
    priority: int = 10

    def __init__(self, variant: Variant = "auto", seed: int | None = None) -> None:
        """Initialize the Dr.Jit backend.

        Args:
            variant: Execution target, one of ``"auto"``, ``"cuda"``, or
                ``"llvm"``.
            seed: Optional default RNG seed for reproducible traces.

        Raises:
            ValueError: If ``variant`` is not a recognized target name.
        """
        if variant not in ("auto", "cuda", "llvm"):
            raise ValueError(
                f"Unsupported variant {variant!r}; expected 'auto', 'cuda', or 'llvm'."
            )
        self.variant: Variant = variant
        self._seed = seed

    def resolve_variant(self) -> ConcreteVariant:
        """Resolve ``self.variant`` to ``"cuda"`` or ``"llvm"``.

        Returns:
            Available concrete Dr.Jit backend name.

        Raises:
            RuntimeError: If the requested target (or both in ``"auto"`` mode)
                is unavailable on this host.
        """
        if self.variant == "cuda":
            if dr.has_backend(dr.JitBackend.CUDA):
                return "cuda"
            raise RuntimeError(
                "Dr.Jit CUDA backend is not available on this host. "
                "Use variant='llvm' or variant='auto'. "
                f"{_llvm_install_hint()}"
            )
        if self.variant == "llvm":
            if dr.has_backend(dr.JitBackend.LLVM):
                return "llvm"
            raise RuntimeError(
                f"Dr.Jit LLVM backend is not available. {_llvm_install_hint()}"
            )
        if dr.has_backend(dr.JitBackend.CUDA):
            return "cuda"
        if dr.has_backend(dr.JitBackend.LLVM):
            return "llvm"
        raise RuntimeError(
            "Neither Dr.Jit CUDA nor LLVM backend is available on this host. "
            f"{_llvm_install_hint()}"
        )

    def unsupported(self, ir: SceneIR, *, requires_grad: bool) -> list[Unsupported]:
        """List every IR node that this backend cannot trace (strict, D-26).

        Args:
            ir: Lowered ``SceneIR`` to inspect.
            requires_grad: True if any parameter reachable from ``ir`` requires
                gradients.

        Returns:
            All unsupported nodes found; empty when the whole scene is supported.
        """
        problems: list[Unsupported] = []

        if requires_grad:
            for i, med in enumerate(ir.media):
                if any(
                    _has_grad_tensor(getattr(med, name))
                    for name in ("n_model", "k_model", "n_table", "k_table")
                ):
                    problems.append(
                        Unsupported(
                            f"media[{i}]",
                            "Gradients w.r.t. tabulated material parameters are "
                            "unsupported by DrJitBackend (D-13).",
                        )
                    )
            for i, prim in enumerate(ir.primitives):
                if any(
                    _has_grad_tensor(getattr(prim, name))
                    for name in ("coating_front", "coating_back", "mirror_reflectance")
                ):
                    problems.append(
                        Unsupported(
                            f"primitives[{i}]",
                            "Gradients w.r.t. tabulated coating/mirror parameters "
                            "are unsupported by DrJitBackend (D-13).",
                        )
                    )
            problems.append(
                Unsupported(
                    "requires_grad",
                    "Gradients are not yet supported by DrJitBackend "
                    "(planned for P4; tabulated material/coating gradients are "
                    "unsupported per D-13).",
                )
            )

        if ir.sampling.split_depth > 0:
            problems.append(
                Unsupported(
                    "sampling.split_depth",
                    f"Bounded splitting (split_depth={ir.sampling.split_depth}) "
                    "is NumPy-only and unsupported by DrJitBackend.",
                )
            )

        if ir.rng.algorithm != "pcg32" or ir.rng.version != 1:
            problems.append(
                Unsupported(
                    "rng",
                    f"Unsupported RNG contract {ir.rng.algorithm!r} "
                    f"v{ir.rng.version}; expected 'pcg32' v1.",
                )
            )

        for i, prim in enumerate(ir.primitives):
            if prim.kind not in _SUPPORTED_PRIMITIVES:
                problems.append(
                    Unsupported(
                        f"primitives[{i}]",
                        f"Primitive kind {prim.kind!r} is not yet supported "
                        "by DrJitBackend (P2a supports plane, conic, sphere, "
                        "annulus, frustum).",
                    )
                )
            if prim.component_kind not in _SUPPORTED_COMPONENTS:
                problems.append(
                    Unsupported(
                        f"primitives[{i}].component_kind",
                        f"Component kind {prim.component_kind!r} is unsupported.",
                    )
                )
            if prim.bsdf.kind != "none":
                problems.append(
                    Unsupported(
                        f"primitives[{i}].bsdf",
                        f"BSDF kind {prim.bsdf.kind!r} is not yet supported "
                        "by DrJitBackend (planned for P2b).",
                    )
                )

        for i, em in enumerate(ir.emitters):
            if em.kind not in _SUPPORTED_EMITTERS:
                problems.append(
                    Unsupported(
                        f"emitters[{i}]",
                        f"Emitter kind {em.kind!r} is not yet supported "
                        "by DrJitBackend (planned for P2b).",
                    )
                )
            elif em.kind == "collimated":
                profile = em.params.get("profile", "tophat")
                if profile not in _SUPPORTED_PROFILES:
                    problems.append(
                        Unsupported(
                            f"emitters[{i}].params.profile",
                            f"Collimated profile {profile!r} is unsupported.",
                        )
                    )

        for i, sensor in enumerate(ir.sensors):
            if sensor.kind != "irradiance":
                problems.append(
                    Unsupported(
                        f"sensors[{i}]",
                        f"Sensor kind {sensor.kind!r} is not yet supported "
                        "by DrJitBackend (planned for P2b).",
                    )
                )
            else:
                splat = sensor.params.get("splat", "bilinear")
                if splat not in _SUPPORTED_SPLATS:
                    problems.append(
                        Unsupported(
                            f"sensors[{i}].params.splat",
                            f"Splat mode {splat!r} is unsupported.",
                        )
                    )

        if ir.emitters:
            for i, med in enumerate(ir.media):
                if med.n_table is None or med.k_table is None:
                    problems.append(
                        Unsupported(
                            f"media[{i}]",
                            "Medium is missing n_table/k_table; lower the scene "
                            "with tables=True.",
                        )
                    )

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
    ) -> SimulationResult:
        """Trace ``scene`` via its lowered schema-v3 ``SceneIR`` on Dr.Jit.

        Args:
            scene: Scene to lower and trace.
            num_rays: Total number of rays to launch.
            max_depth: Maximum surface/detector bounces per ray.
            min_flux_fraction: Minimum Russian-roulette threshold fraction.
            batch_size: Unused by the megakernel (uses ``2**24`` launch chunks).
            seed: Optional RNG seed overriding the backend default.
            record_paths: Not yet supported (raises ``NotImplementedError``).

        Returns:
            ``SimulationResult`` with float64 energy-ledger closure.

        Raises:
            NotImplementedError: If ``record_paths`` is truthy.
            UnsupportedSceneError: If any IR node is unsupported.
        """
        if record_paths:
            raise NotImplementedError(
                "record_paths is not yet supported by DrJitBackend (planned for P3)."
            )

        ir = lower(scene, strict=False, tables=True)
        det_names = get_detector_names(scene)
        if det_names:
            sensors = tuple(
                dataclasses.replace(s, name=det_names[i])
                if i < len(det_names) and det_names[i]
                else s
                for i, s in enumerate(ir.sensors)
            )
            ir = dataclasses.replace(ir, sensors=sensors)
        lo, hi = self.supported_ir_versions
        problems: list[Unsupported] = []
        if not lo <= ir.schema_version <= hi:
            problems.append(
                Unsupported(
                    "schema_version",
                    f"IR version {ir.schema_version} is outside the supported "
                    f"range [{lo}, {hi}].",
                )
            )
        problems.extend(self.unsupported(ir, requires_grad=ir_requires_grad(ir)))
        if problems:
            raise UnsupportedSceneError("drjit", problems)

        variant = self.resolve_variant()
        effective_seed = (
            int(seed)
            if seed is not None
            else (int(self._seed) if self._seed is not None else secrets.randbits(31))
        )
        return trace_scene_ir(
            ir,
            num_rays=int(num_rays),
            variant=variant,
            max_depth=max_depth,
            min_flux_fraction=min_flux_fraction,
            seed=effective_seed,
        )
