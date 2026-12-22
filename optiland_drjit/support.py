"""Decides whether the backend can trace a scene (spec decision D-26)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from optiland.nonsequential.backends.base import Unsupported

from optiland_drjit.detectors import SPLATS
from optiland_drjit.interactions import COMPONENT_KINDS
from optiland_drjit.primitives import PRIMITIVES
from optiland_drjit.signatures import unknown_filter_ops
from optiland_drjit.sources import COLLIMATED_PROFILES, EMITTERS

if TYPE_CHECKING:
    from collections.abc import Collection, Iterator

    from optiland.nonsequential.ir.scene_ir import SceneIR


def _check(
    path: str, what: str, value: str, allowed: Collection[str]
) -> list[Unsupported]:
    """Report ``value`` at ``path`` unless it is one of ``allowed``."""
    if value in allowed:
        return []
    options = ", ".join(sorted(allowed))
    return [
        Unsupported(
            path,
            f"{what} {value!r} is not supported by DrJitBackend "
            f"(supported: {options}).",
        )
    ]


def _policies(ir: SceneIR) -> Iterator[Unsupported]:
    if ir.sampling.split_depth > 0:
        yield Unsupported(
            "sampling.split_depth",
            f"Bounded splitting (split_depth={ir.sampling.split_depth}) is "
            "NumPy-only and unsupported by DrJitBackend.",
        )
    if (ir.rng.algorithm, ir.rng.version) != ("pcg32", 1):
        yield Unsupported(
            "rng",
            f"RNG contract {ir.rng.algorithm!r} v{ir.rng.version} is not "
            "supported; expected 'pcg32' v1.",
        )


def _primitives(ir: SceneIR) -> Iterator[Unsupported]:
    for i, prim in enumerate(ir.primitives):
        path = f"primitives[{i}]"
        yield from _check(path, "Primitive kind", prim.kind, PRIMITIVES)
        yield from _check(
            f"{path}.component_kind",
            "Component kind",
            prim.component_kind,
            COMPONENT_KINDS,
        )
        yield from _check(f"{path}.bsdf", "BSDF kind", prim.bsdf.kind, {"none"})


def _emitters(ir: SceneIR) -> Iterator[Unsupported]:
    for i, emitter in enumerate(ir.emitters):
        path = f"emitters[{i}]"
        yield from _check(path, "Emitter kind", emitter.kind, EMITTERS)
        if emitter.kind == "collimated":
            profile = emitter.params.get("profile", "tophat")
            yield from _check(
                f"{path}.params.profile",
                "Collimated profile",
                profile,
                COLLIMATED_PROFILES,
            )


def _sensors(ir: SceneIR) -> Iterator[Unsupported]:
    for i, sensor in enumerate(ir.sensors):
        path = f"sensors[{i}]"
        yield from _check(path, "Sensor kind", sensor.kind, {"irradiance"})
        # IR v5 adds path filters; older versions have no such field.
        path_filter = getattr(sensor, "path_filter", None)
        if path_filter is not None:
            for op in unknown_filter_ops(path_filter):
                yield Unsupported(
                    f"{path}.path_filter",
                    f"Path-filter operation {op} is not supported by DrJitBackend.",
                )
        if sensor.kind == "irradiance":
            splat = sensor.params.get("splat", "bilinear")
            yield from _check(f"{path}.params.splat", "Splat mode", splat, SPLATS)


def _media(ir: SceneIR) -> Iterator[Unsupported]:
    if not ir.emitters:
        return  # Nothing is traced, and lowering tabulates only with a source.
    for i, medium in enumerate(ir.media):
        if medium.n_table is None or medium.k_table is None:
            yield Unsupported(
                f"media[{i}]",
                "Medium has no n_table/k_table; lower the scene with tables=True.",
            )


def find_unsupported_nodes(ir: SceneIR) -> list[Unsupported]:
    """List every IR node that the forward trace cannot handle.

    Args:
        ir: Lowered scene.

    Returns:
        All problems, not only the first; empty if the scene is supported.
    """
    checks = (_policies, _primitives, _emitters, _sensors, _media)
    return [problem for check in checks for problem in check(ir)]
