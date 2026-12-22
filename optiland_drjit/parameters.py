"""Finds the differentiable tensors in a scene and puts them on the device."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from optiland.backend.utils import is_torch_tensor
from optiland.nonsequential.backends.base import Unsupported

from optiland_drjit.device import to_float
from optiland_drjit.primitives import PRIMITIVES
from optiland_drjit.primitives.analytic import is_flat

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from optiland.nonsequential.ir.scene_ir import SceneIR

NodeGroup = Literal["primitives", "emitters", "sensors"]
_GROUPS: tuple[NodeGroup, ...] = ("primitives", "emitters", "sensors")

TO_WORLD = "to_world"
TOTAL_FLUX = "total_flux"
SCATTER_FRACTION = "scatter_fraction"

# Core draws from a fraction clipped to this distance from 0 and 1.
_FRACTION_MARGIN = 1e-6

_TABULATED = (
    "Gradients w.r.t. tabulated material, coating and mirror parameters are "
    "unsupported by DrJitBackend (D-13)."
)


@dataclass(frozen=True)
class Parameter:
    """A tensor in the scene that the backend can differentiate.

    Attributes:
        group: ``SceneIR`` field that holds the node.
        index: Index of the node in that field.
        name: ``"to_world"``, ``"scatter_fraction"``, or a key of the node's
            ``params``.
        tensor: The ``torch.Tensor``, attached to the caller's graph.
    """

    group: NodeGroup
    index: int
    name: str
    tensor: Any


def needs_grad(value: Any) -> bool:
    """Whether ``value`` is a Torch tensor that requires a gradient."""
    return is_torch_tensor(value) and value.requires_grad


def _grad_leaves(value: Any, path: str) -> Iterator[str]:
    """Yield the path of every tensor under ``value`` that requires grad."""
    if needs_grad(value):
        yield path
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from _grad_leaves(item, f"{path}.{key}")
    elif isinstance(value, list | tuple):
        for i, item in enumerate(value):
            yield from _grad_leaves(item, f"{path}[{i}]")
    elif dataclasses.is_dataclass(value) and not isinstance(value, type):
        for f in dataclasses.fields(value):
            yield from _grad_leaves(getattr(value, f.name), f"{path}.{f.name}")


def _differentiable_params(group: NodeGroup, node: Any) -> tuple[str, ...]:
    """Names in ``node.params`` whose gradients are supported."""
    if group == "primitives":
        kind = PRIMITIVES.get(node.kind)
        return () if kind is None else kind.DIFFERENTIABLE
    return (TOTAL_FLUX,) if group == "emitters" else ()


def _scatters(node: Any) -> bool:
    """Whether a surface uses its ``scatter_fraction``."""
    return node.bsdf.kind != "none" and node.component_kind != "absorbing"


def _supported_paths(group: NodeGroup, node: Any, path: str) -> set[str]:
    """Paths of the tensors under ``node`` whose gradients are supported."""
    supported = {
        f"{path}.params.{name}" for name in _differentiable_params(group, node)
    }
    # Only irradiance images carry gradients, in core too.
    if group != "sensors" or node.kind == "irradiance":
        supported.add(f"{path}.{TO_WORLD}")
    if group == "primitives" and _scatters(node):
        supported.add(f"{path}.{SCATTER_FRACTION}")
    return supported


def _has_constant_lobe(prim: Any) -> bool:
    """Whether scattered directions depend only on the placement of a surface.

    That holds for a Lambertian lobe on a flat surface: it ignores the direction
    of the incident ray, and the normal is the same everywhere.
    """
    flat = prim.kind in ("plane", "annulus") or (
        prim.kind == "conic" and is_flat(prim.params["radius"])
    )
    return prim.bsdf.kind == "lambertian" and flat


def _lobe_problems(ir: SceneIR) -> list[Unsupported]:
    """Reject gradients that would be wrong because lobes are detached."""
    # Flux and scatter fraction do not move rays, and detectors only receive them.
    moving = [
        p
        for p in find_parameters(ir)
        if p.name not in (TOTAL_FLUX, SCATTER_FRACTION) and p.group != "sensors"
    ]
    problems = []
    for i, prim in enumerate(ir.primitives):
        path = f"primitives[{i}]"
        if not _scatters(prim):
            continue
        if needs_grad(prim.scatter_fraction):
            value = to_float(prim.scatter_fraction)
            if not _FRACTION_MARGIN < value < 1.0 - _FRACTION_MARGIN:
                reason = "Only a fraction strictly between 0 and 1 has a gradient."
                problems.append(Unsupported(f"{path}.{SCATTER_FRACTION}", reason))
        if prim.bsdf.kind == "specular":
            continue
        if _has_constant_lobe(prim):
            conflicts = [p for p in moving if (p.group, p.index) == ("primitives", i)]
        else:
            conflicts = moving
        if conflicts:
            names = ", ".join(f"{p.group}[{p.index}].{p.name}" for p in conflicts)
            reason = (
                f"Sampled {prim.bsdf.kind} directions are detached, so the gradient "
                f"with respect to {names} would be wrong. Shape and placement "
                "gradients need a specular BSDF, or a Lambertian one on a flat "
                "surface that is not itself differentiated."
            )
            problems.append(Unsupported(f"{path}.bsdf", reason))
    return problems


def _has_no_effect(node: Any, name: str) -> bool:
    """Whether a base-conic param acts on a flat base, so its gradient is zero."""
    return name in ("radius", "conic") and is_flat(node.params["radius"])


def find_parameters(ir: SceneIR) -> list[Parameter]:
    """List every supported tensor that requires a gradient, in scene order.

    Radius and conic constant of a flat base surface are left out: their
    gradient is identically zero. They occur because core Optiland creates
    those scalars with ``requires_grad`` whenever gradient mode is on.

    Args:
        ir: Lowered scene.

    Returns:
        The parameters to differentiate.
    """
    found = []
    for group in _GROUPS:
        for i, node in enumerate(getattr(ir, group)):
            if group == "primitives" and _scatters(node):
                tensor = node.scatter_fraction
                if needs_grad(tensor):
                    found.append(Parameter(group, i, SCATTER_FRACTION, tensor))
            if needs_grad(node.to_world):
                found.append(Parameter(group, i, TO_WORLD, node.to_world))
            for name in _differentiable_params(group, node):
                tensor = node.params.get(name)
                if needs_grad(tensor) and not _has_no_effect(node, name):
                    found.append(Parameter(group, i, name, tensor))
    return found


def find_unsupported_gradients(ir: SceneIR) -> list[Unsupported]:
    """List every node that asks for a gradient the backend cannot provide.

    Without this check such a gradient would silently come back as zero.

    Args:
        ir: Lowered scene.

    Returns:
        One entry per node or parameter; empty if every gradient is supported.
    """
    problems = [
        Unsupported(f"media[{i}]", _TABULATED)
        for i, medium in enumerate(ir.media)
        if any(_grad_leaves(medium, ""))
    ]
    for group in _GROUPS:
        for i, node in enumerate(getattr(ir, group)):
            path = f"{group}[{i}]"
            supported = _supported_paths(group, node, path)
            leaves = [p for p in _grad_leaves(node, path) if p not in supported]
            tables = ("coating_front", "coating_back", "mirror_reflectance")
            tabulated = [
                p
                for p in leaves
                if p.startswith(tuple(f"{path}.{table}" for table in tables))
            ]
            if tabulated:
                problems.append(Unsupported(path, _TABULATED))
            problems.extend(
                Unsupported(p, "DrJitBackend has no gradient for this parameter.")
                for p in leaves
                if p not in tabulated
            )
    return problems + _lobe_problems(ir)


def substitute(
    ir: SceneIR, parameters: Sequence[Parameter], arrays: Sequence[Any]
) -> SceneIR:
    """Replace parameters by device arrays.

    Args:
        ir: Lowered scene.
        parameters: Result of :func:`find_parameters`.
        arrays: One flat ``mod.Float`` per parameter.

    Returns:
        A copy of the scene for :class:`~optiland_drjit.scene.DeviceScene`. A
        flattened 2D param keeps its original shape under ``"shape"``.
    """
    nodes = {group: list(getattr(ir, group)) for group in _GROUPS}
    for parameter, array in zip(parameters, arrays, strict=True):
        siblings = nodes[parameter.group]
        node = siblings[parameter.index]
        if parameter.name in (TO_WORLD, SCATTER_FRACTION):
            node = dataclasses.replace(node, **{parameter.name: array})
        else:
            params = {**node.params, parameter.name: array}
            shape = np.shape(parameter.tensor)
            if len(shape) == 2:
                params["shape"] = tuple(shape)
            node = dataclasses.replace(node, params=params)
        siblings[parameter.index] = node
    return dataclasses.replace(ir, **{g: tuple(n) for g, n in nodes.items()})
