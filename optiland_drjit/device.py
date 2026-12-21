"""Dr.Jit variant selection and kernel-constant upload.

Everything that depends on *which* Dr.Jit target runs the kernel lives here;
the rest of the package receives the resolved backend module as ``mod``.
"""

from __future__ import annotations

import importlib
import math
import sys
from typing import TYPE_CHECKING, Any, Literal

import drjit as dr
import numpy as np

if TYPE_CHECKING:
    from types import ModuleType

Variant = Literal["cuda", "llvm"]
VariantRequest = Literal["auto", "cuda", "llvm"]

_JIT_BACKENDS: dict[Variant, dr.JitBackend] = {
    "cuda": dr.JitBackend.CUDA,
    "llvm": dr.JitBackend.LLVM,
}

# Values that select a simpler kernel when Dr.Jit can fold them.
_FOLDABLE = frozenset({0.0, 1.0, -1.0})


def llvm_install_hint() -> str:
    """Return OS-specific LLVM install steps and the ``DRJIT_LIBLLVM_PATH`` hint."""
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


def resolve_variant(requested: VariantRequest) -> Variant:
    """Resolve a requested target to one that is available on this host.

    Args:
        requested: ``"cuda"``, ``"llvm"``, or ``"auto"`` (CUDA, then LLVM).

    Returns:
        The concrete variant to run.

    Raises:
        RuntimeError: If no acceptable target is available. The message holds
            the install steps for this operating system.
    """
    candidates = tuple(_JIT_BACKENDS) if requested == "auto" else (requested,)
    for variant in candidates:
        if dr.has_backend(_JIT_BACKENDS[variant]):
            return variant
    tried = " and ".join(name.upper() for name in candidates)
    raise RuntimeError(
        f"Dr.Jit {tried} unavailable on this host. {llvm_install_hint()}"
    )


def load_module(variant: Variant, *, differentiable: bool = False) -> ModuleType:
    """Import the Dr.Jit array module of a variant.

    Args:
        variant: Concrete target.
        differentiable: If True, return the ``.ad`` module, whose arrays carry
            derivatives.

    Returns:
        For example ``drjit.cuda`` or ``drjit.llvm.ad``.
    """
    suffix = ".ad" if differentiable else ""
    return importlib.import_module(f"drjit.{variant}{suffix}")


def to_numpy(value: Any, dtype: Any = np.float64) -> np.ndarray:
    """Copy an IR value (NumPy array, list or Torch tensor) to a host array."""
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=dtype)


def to_float(value: Any) -> float:
    """Read an IR scalar (Python number, NumPy scalar or Torch tensor)."""
    return float(value.detach()) if hasattr(value, "detach") else float(value)


def kernel_scalar(value: Any, mod: ModuleType) -> Any:
    """Make a scene parameter usable in a kernel without baking in its value.

    Dr.Jit embeds literal constants in the generated code, so a literal radius,
    position or seed would force a recompilation, which takes seconds, every
    time an optimizer changes it. This returns the value as device data
    instead. The exceptions are 0, +-1 and infinities: they mark structure (an
    unrotated axis, a flat face), and folding them gives a faster kernel.

    Args:
        value: Host scalar, or a ``mod.Float`` that is already on the device
            (returned unchanged, so attached parameters keep their gradient).
        mod: Active Dr.Jit module.

    Returns:
        A ``mod.Float`` of width 1.
    """
    if isinstance(value, mod.Float):
        return value
    number = to_float(value)
    if number in _FOLDABLE or math.isinf(number):
        return mod.Float(number)
    return dr.opaque(mod.Float, number)
