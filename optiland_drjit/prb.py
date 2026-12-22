"""Gradients by path replay, as a PyTorch autograd function.

The forward pass traces the whole scene without derivatives and hands the
detector images to PyTorch. The backward pass receives the derivative of the
loss with respect to every pixel, traces the same rays again (the random
numbers are keyed by ray, so the paths are identical) and differentiates
``sum(pixel_gradient * ray_contribution)`` with reverse-mode Dr.Jit. This is
the two-pass scheme of path replay backpropagation (Vicini et al. 2021).

One difference from the paper: optical design needs the derivative of the path
itself, because moving a surface moves every later hit. The replay therefore
does keep the state of every bounce, but in thread-local kernel memory: only for
the rays that the hardware traces at that moment, not for all rays launched.
Device memory holds one float per ray of a replay block, whatever the depth.

This module imports PyTorch and is only loaded when a scene needs gradients.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import drjit as dr
import torch
from torch.autograd.function import once_differentiable

from optiland_drjit.device import Variant, kernel_scalar, load_module, to_float
from optiland_drjit.forward import ForwardTally, trace_forward
from optiland_drjit.kernel import (
    RayState,
    Recorder,
    TraceSettings,
    make_rng,
    plan_launches,
    trace_rays,
)
from optiland_drjit.parameters import (
    TOTAL_FLUX,
    Parameter,
    find_parameters,
    substitute,
)
from optiland_drjit.results import build_result
from optiland_drjit.scene import DeviceScene
from optiland_drjit.signatures import has_path_filters, plan_paths

if TYPE_CHECKING:
    from collections.abc import Sequence
    from types import ModuleType

    from optiland.nonsequential.ir.scene_ir import SceneIR
    from optiland.nonsequential.tracer import SimulationResult

    from optiland_drjit.detectors import IrradianceSensor

# Rays per replay kernel. Larger blocks gain no speed; smaller ones add launches.
_REPLAY_BLOCK: dict[Variant, int] = {"cuda": 1 << 22, "llvm": 1 << 19}


class _AdjointRecorder(Recorder):
    """Reads the pixel gradients back at every detector hit."""

    keeps_ledger = False

    def __init__(self, pixel_gradients: Sequence[Any | None]) -> None:
        """Store one flat gradient image per detector (None: not used)."""
        self._images = pixel_gradients

    def on_detector(
        self,
        state: RayState,
        index: int,
        sensor: IrradianceSensor,
        position: tuple[Any, Any],
        mask: Any,
    ) -> None:
        """Add the hits' contribution to the per-ray loss."""
        image = self._images[index]
        if image is not None:
            state.loss += sensor.splat_adjoint(image, *position, state.flux, mask)


@dataclass
class _Trace:
    """What the backward pass needs to repeat a forward trace.

    Attributes:
        ir: Traced scene.
        settings: Trace settings.
        variant: Dr.Jit target.
        parameters: Tensors to differentiate.
        tally: Totals of the forward pass, filled in by it.
    """

    ir: SceneIR
    settings: TraceSettings
    variant: Variant
    parameters: list[Parameter]
    tally: ForwardTally | None = None


def _to_device_array(tensor: torch.Tensor, variant: Variant, mod: ModuleType) -> Any:
    """View a tensor as a flat float32 array, without a copy where possible."""
    device = "cuda" if variant == "cuda" else "cpu"
    flat = tensor.detach().to(device=device, dtype=torch.float32).reshape(-1)
    return mod.Float(flat.contiguous())


def _replay(
    trace: _Trace, values: Sequence[torch.Tensor], pixel_gradients: Sequence[Any | None]
) -> list[Any]:
    """Differentiate the traced images with respect to every parameter.

    Args:
        trace: The forward trace to repeat.
        values: Parameter values, in the order of ``trace.parameters``.
        pixel_gradients: Loss derivative of each detector's flat image.

    Returns:
        One flat detached ``mod.Float`` gradient per parameter.
    """
    ir, tally = trace.ir, trace.tally
    mod = load_module(trace.variant, differentiable=True)
    arrays = [_to_device_array(v, trace.variant, mod) for v in values]
    recorder = _AdjointRecorder(
        [
            None if g is None else _to_device_array(g, trace.variant, mod)
            for g in pixel_gradients
        ]
    )
    dr.enable_grad(arrays)
    attached = substitute(ir, trace.parameters, arrays)
    # Filters select which hits count, so the replay has to track them as well.
    plan = plan_paths(ir, trace.settings.paths) if has_path_filters(ir) else None
    threshold = kernel_scalar(trace.settings.roulette_threshold(ir.sampling), mod)
    for launch in plan_launches(tally.rays_per_emitter, _REPLAY_BLOCK[trace.variant]):
        # Backpropagation consumes the graph that links the scene to `arrays`.
        scene = DeviceScene(attached, tally.scale, mod, plan)
        rng = make_rng(trace.settings, scene)
        _, rays = trace_rays(scene, launch, trace.settings, threshold, rng, recorder)
        flux = attached.emitters[launch.emitter].params.get(TOTAL_FLUX, 0.0)
        if not isinstance(flux, mod.Float):
            flux = to_float(flux)
        flux_per_ray = kernel_scalar(flux, mod) / launch.emitter_rays
        dr.backward(dr.sum(rays.loss) * flux_per_ray)
        # Evaluate now, so that every block is a kernel launch of its own.
        dr.eval([dr.grad(a) for a in arrays])
    return [dr.detach(dr.grad(a)) for a in arrays]


class _PathReplay(torch.autograd.Function):
    """Detector images as a differentiable function of scene parameters."""

    @staticmethod
    def forward(ctx: Any, trace: _Trace, *values: torch.Tensor) -> tuple[Any, ...]:
        """Trace the scene and return one flat flux image per detector."""
        trace.tally = trace_forward(trace.ir, trace.settings, trace.variant)
        ctx.trace = trace
        ctx.save_for_backward(*values)
        ctx.set_materialize_grads(False)
        return tuple(
            torch.as_tensor(image, dtype=values[0].dtype, device=values[0].device)
            for image in trace.tally.flux
        )

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, *pixel_gradients: Any) -> tuple[Any, ...]:
        """Replay the trace and return one gradient per parameter."""
        values = ctx.saved_tensors
        if all(g is None for g in pixel_gradients):
            return (None,) * (len(values) + 1)
        gradients = _replay(ctx.trace, values, pixel_gradients)
        return (
            None,
            *(
                g.torch().to(device=v.device, dtype=v.dtype).reshape(v.shape)
                for g, v in zip(gradients, values, strict=True)
            ),
        )


def trace_with_gradients(
    ir: SceneIR, settings: TraceSettings, variant: Variant
) -> SimulationResult:
    """Trace a scene whose detector images can be backpropagated.

    Args:
        ir: Supported scene that holds Torch tensors requiring gradients.
        settings: Trace settings.
        variant: Dr.Jit target.

    Returns:
        A result whose ``data`` and ``total_flux`` are Torch tensors with a
        ``grad_fn``, in the dtype and on the device of the first parameter.
    """
    trace = _Trace(ir, settings, variant, find_parameters(ir))
    if not trace.parameters or not ir.sensors:
        return build_result(ir, trace_forward(ir, settings, variant), variant)
    images = _PathReplay.apply(trace, *(p.tensor for p in trace.parameters))
    return build_result(ir, trace.tally, variant, images)
