"""Surface primitives that the Dr.Jit kernel can intersect.

``PRIMITIVES`` maps every supported ``PrimitiveIR.kind`` to its class. To add a
kind, implement :class:`~optiland_drjit.primitives.base.Primitive` and register
it here; the kernel and the support check pick it up from the registry.
"""

from __future__ import annotations

from optiland_drjit.primitives.analytic import (
    Annulus,
    Conic,
    Frustum,
    Plane,
    Sphere,
)
from optiland_drjit.primitives.base import Hit, Primitive
from optiland_drjit.primitives.bspline import BSplineSag

PRIMITIVES: dict[str, type[Primitive]] = {
    "plane": Plane,
    "conic": Conic,
    "sphere": Sphere,
    "annulus": Annulus,
    "frustum": Frustum,
    "bspline_sag": BSplineSag,
}

__all__ = ["PRIMITIVES", "Hit", "Primitive"]
