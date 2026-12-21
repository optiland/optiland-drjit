"""Rigid local-to-world transforms on Dr.Jit vectors."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import drjit as dr
import numpy as np

from optiland_drjit.device import kernel_scalar, to_numpy

if TYPE_CHECKING:
    from types import ModuleType


class RigidTransform:
    """Rotation plus translation taken from a ``(4, 4)`` IR matrix.

    Args:
        matrix: Homogeneous local-to-world matrix (NumPy or Torch), or a flat
            row-major ``mod.Float`` of width 16 that may carry gradients.
        mod: Active Dr.Jit module.
    """

    def __init__(self, matrix: Any, mod: ModuleType) -> None:
        """Upload the matrix; an exact identity rotation is skipped entirely."""
        vec3 = mod.Array3f
        if isinstance(matrix, mod.Float):
            entry = [
                dr.gather(mod.Float, matrix, mod.UInt32(i))
                for i in range(dr.width(matrix))
            ]
            identity = False
        else:
            host = to_numpy(matrix)
            entry = [kernel_scalar(v, mod) for v in host.ravel()]
            identity = bool(np.array_equal(host[:3, :3], np.eye(3)))
        self._translation = vec3(entry[3], entry[7], entry[11])
        # Rows map local to world; columns, the transpose, map world to local.
        self._rows = None if identity else [vec3(*entry[i : i + 3]) for i in (0, 4, 8)]
        self._cols = None if identity else [vec3(*entry[i:12:4]) for i in (0, 1, 2)]
        self._vec3 = vec3

    def _apply(self, axes: list[Any] | None, v: Any) -> Any:
        if axes is None:
            return v
        return self._vec3(*(dr.dot(axis, v) for axis in axes))

    def point_to_local(self, p: Any) -> Any:
        """Map a world point into the local frame."""
        return self._apply(self._cols, p - self._translation)

    def direction_to_local(self, d: Any) -> Any:
        """Map a world direction into the local frame."""
        return self._apply(self._cols, d)

    def point_to_world(self, p: Any) -> Any:
        """Map a local point into the world frame."""
        return self._apply(self._rows, p) + self._translation

    def direction_to_world(self, d: Any) -> Any:
        """Map a local direction into the world frame."""
        return self._apply(self._rows, d)
