"""The primitive interface and the hit record it returns."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar

import drjit as dr

if TYPE_CHECKING:
    from collections.abc import Mapping
    from types import ModuleType


@dataclass
class Hit:
    """Nearest accepted intersection of each ray with one surface.

    Attributes:
        t: Distance along the ray [mm]; infinity where ``valid`` is False.
        normal: Unit geometric normal. It points from the front medium into
            the back medium, whatever side the ray arrives from.
        valid: Whether the ray hits the surface.
    """

    t: Any
    normal: Any
    valid: Any


class Primitive(ABC):
    """A surface in its local frame, with its parameters on the device.

    Subclasses upload their parameters in ``__init__`` and solve the
    intersection in :meth:`_solve`.

    Args:
        params: ``PrimitiveIR.params``, in which differentiable entries may be
            replaced by attached ``mod.Float`` arrays.
        mod: Active Dr.Jit module.
    """

    DIFFERENTIABLE: ClassVar[tuple[str, ...]] = ()
    """Names of the params whose gradients are supported."""

    def __init__(self, params: Mapping[str, Any], mod: ModuleType) -> None:
        """Store the array module; subclasses upload ``params``."""
        self._mod = mod

    @staticmethod
    @abstractmethod
    def extent(params: Mapping[str, Any]) -> float:
        """Return a bound on the local coordinates of the surface [mm]."""

    @abstractmethod
    def _solve(self, o: Any, d: Any, t_min: Any) -> Hit:
        """Intersect rays that start at their closest approach to the origin."""

    def intersect(self, o: Any, d: Any, t_min: Any) -> Hit:
        """Intersect rays with the surface.

        Each ray is first moved to its closest approach to the local origin.
        In float32 a quadratic solved from a distant origin loses the digits
        that locate the surface (0.05 mm at 5 m); solved near the surface it
        is accurate to a few ulps.

        Args:
            o: Local ray origins (``mod.Array3f``).
            d: Local unit directions (``mod.Array3f``).
            t_min: Smallest accepted distance; rejects the surface being left.

        Returns:
            The nearest hit with ``t > t_min``.
        """
        shift = dr.detach(-dr.dot(o, d))
        hit = self._solve(o + shift * d, d, t_min - shift)
        hit.t = dr.select(hit.valid, hit.t + shift, dr.inf)
        return hit


def nearest_root(t1: Any, valid1: Any, t2: Any, valid2: Any) -> tuple[Any, Any]:
    """Return ``(t, valid)`` of the smaller valid root; ``t`` is 0 if none is."""
    use1 = valid1 & (~valid2 | (t1 <= t2))
    return dr.select(use1, t1, dr.select(valid2, t2, 0.0)), valid1 | valid2
