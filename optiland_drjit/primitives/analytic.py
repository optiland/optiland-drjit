"""Closed-form primitives: plane, annulus, conic, sphere and frustum."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import drjit as dr

from optiland_drjit.device import kernel_scalar, to_float
from optiland_drjit.primitives.base import Hit, Primitive, nearest_root

if TYPE_CHECKING:
    from collections.abc import Mapping
    from types import ModuleType

_PARALLEL = 1e-12
_TINY = 1e-30


def optional_float(params: Mapping[str, Any], key: str) -> float | None:
    """Read an optional scalar param; None if it is absent or None."""
    value = params.get(key)
    return None if value is None else to_float(value)


def is_flat(radius: Any) -> bool:
    """Whether a conic radius means "no curvature" (0 or infinite)."""
    value = to_float(radius)
    return value == 0.0 or math.isinf(value)


def intersect_plane(o: Any, d: Any, z: Any = 0.0) -> tuple[Any, Any]:
    """Intersect rays with the plane at local ``z``.

    Returns:
        ``(t, solvable)``; ``t`` is 0 for rays parallel to the plane.
    """
    solvable = dr.abs(d.z) > _PARALLEL
    t = (z - o.z) / dr.select(solvable, d.z, 1.0)
    return dr.select(solvable, t, 0.0), solvable


class ConicBase:
    """A conic of revolution with its vertex at the local origin.

    The surface solves ``c (x^2 + y^2 + k1 z^2) - 2 z = 0`` with curvature
    ``c`` and ``k1 = 1 + conic``. Shared by :class:`Conic` and the freeform
    surfaces that add a departure to a base conic.

    Args:
        params: IR params holding ``radius`` and ``conic``.
        mod: Active Dr.Jit module.
    """

    def __init__(self, params: Mapping[str, Any], mod: ModuleType) -> None:
        """Upload curvature and conic constant."""
        radius = params["radius"]
        if isinstance(radius, mod.Float):
            self.curvature = dr.rcp(radius)
            self.flat = False
        else:
            self.flat = is_flat(radius)
            c = 0.0 if self.flat else 1.0 / to_float(radius)
            self.curvature = kernel_scalar(c, mod)
        self.k1 = 1.0 + kernel_scalar(params.get("conic", 0.0), mod)

    def roots(self, o: Any, d: Any) -> tuple[Any, Any, Any, Any]:
        """Solve for both crossings of the vertex sheet.

        Uses Citardauq's form, which stays accurate as the curvature vanishes.

        Returns:
            ``(t1, ok1, t2, ok2)``: root distances, finite everywhere, and
            whether each is a real crossing of the sheet that holds the vertex.
        """
        c, k1 = self.curvature, self.k1
        a = c * (d.x * d.x + d.y * d.y + k1 * d.z * d.z)
        half_b = c * (o.x * d.x + o.y * d.y + k1 * o.z * d.z) - d.z
        c0 = c * (o.x * o.x + o.y * o.y + k1 * o.z * o.z) - 2.0 * o.z
        disc = half_b * half_b - a * c0
        real = disc >= 0.0
        q = -(half_b + dr.copysign(dr.sqrt(dr.maximum(disc, _PARALLEL)), half_b))

        def finish(num: Any, den: Any) -> tuple[Any, Any]:
            solvable = real & (dr.abs(den) > _TINY)
            t = dr.select(solvable, num / dr.select(solvable, den, 1.0), 0.0)
            on_sheet = 1.0 - k1 * c * (o.z + t * d.z) >= 0.0
            return t, solvable & on_sheet

        t1, ok1 = finish(q, a)
        t2, ok2 = finish(c0, q)
        return t1, ok1, t2, ok2

    def sag(self, x: Any, y: Any) -> tuple[Any, Any, Any, Any]:
        """Evaluate ``(z, dz/dx, dz/dy, inside)`` at lateral points."""
        c = self.curvature
        r2 = x * x + y * y
        under_root = 1.0 - self.k1 * c * c * r2
        root = dr.sqrt(dr.maximum(under_root, _PARALLEL))
        slope = c / root
        return c * r2 / (1.0 + root), slope * x, slope * y, under_root > _PARALLEL


def normal_from_slopes(sx: Any, sy: Any, mod: ModuleType) -> Any:
    """Unit normal, toward local +z, of a surface ``z = f(x, y)``."""
    return dr.normalize(mod.Array3f(-sx, -sy, 1.0))


class Plane(Primitive):
    """The plane ``z = 0``, optionally bounded by a disk or a rectangle."""

    def __init__(self, params: Mapping[str, Any], mod: ModuleType) -> None:
        """Upload the aperture; a disk takes precedence over a rectangle."""
        super().__init__(params, mod)
        radius = optional_float(params, "aperture_radius")
        width = optional_float(params, "width")
        height = optional_float(params, "height")
        self._r2_max = None if radius is None else kernel_scalar(radius**2, mod)
        self._half = None
        if radius is None and width is not None and height is not None:
            self._half = [kernel_scalar(0.5 * v, mod) for v in (width, height)]

    @staticmethod
    def extent(params: Mapping[str, Any]) -> float:
        """Largest of the aperture radius and the half sides [mm]."""
        return max(
            optional_float(params, "aperture_radius") or 0.0,
            0.5 * (optional_float(params, "width") or 0.0),
            0.5 * (optional_float(params, "height") or 0.0),
        )

    def _solve(self, o: Any, d: Any, t_min: Any) -> Hit:
        t, valid = intersect_plane(o, d)
        valid &= t > t_min
        p = o + t * d
        if self._r2_max is not None:
            valid &= p.x * p.x + p.y * p.y <= self._r2_max
        elif self._half is not None:
            valid &= (dr.abs(p.x) <= self._half[0]) & (dr.abs(p.y) <= self._half[1])
        return Hit(t, self._mod.Array3f(0.0, 0.0, 1.0), valid)


class Annulus(Primitive):
    """A flat ring at ``z = z_offset``."""

    def __init__(self, params: Mapping[str, Any], mod: ModuleType) -> None:
        """Upload the radii and the offset."""
        super().__init__(params, mod)
        self._r2_min = kernel_scalar(to_float(params["inner_radius"]) ** 2, mod)
        self._r2_max = kernel_scalar(to_float(params["outer_radius"]) ** 2, mod)
        self._z = kernel_scalar(params.get("z_offset", 0.0), mod)

    @staticmethod
    def extent(params: Mapping[str, Any]) -> float:
        """Largest of the outer radius and the axial offset [mm]."""
        return max(
            abs(to_float(params["outer_radius"])),
            abs(to_float(params.get("z_offset", 0.0))),
        )

    def _solve(self, o: Any, d: Any, t_min: Any) -> Hit:
        t, valid = intersect_plane(o, d, self._z)
        p = o + t * d
        r2 = p.x * p.x + p.y * p.y
        valid &= (t > t_min) & (r2 >= self._r2_min) & (r2 <= self._r2_max)
        return Hit(t, self._mod.Array3f(0.0, 0.0, 1.0), valid)


class Conic(Primitive):
    """A conic of revolution inside a circular aperture."""

    DIFFERENTIABLE = ("radius", "conic")

    def __init__(self, params: Mapping[str, Any], mod: ModuleType) -> None:
        """Upload the conic and its aperture."""
        super().__init__(params, mod)
        self._base = ConicBase(params, mod)
        self._r2_max = kernel_scalar(to_float(params["aperture_radius"]) ** 2, mod)

    @staticmethod
    def extent(params: Mapping[str, Any]) -> float:
        """Aperture radius [mm]."""
        return optional_float(params, "aperture_radius") or 0.0

    def _solve(self, o: Any, d: Any, t_min: Any) -> Hit:
        t1, ok1, t2, ok2 = self._base.roots(o, d)

        def accept(t: Any, ok: Any) -> Any:
            x, y = o.x + t * d.x, o.y + t * d.y
            return ok & (t > t_min) & (x * x + y * y <= self._r2_max)

        t, valid = nearest_root(t1, accept(t1, ok1), t2, accept(t2, ok2))
        _, sx, sy, _ = self._base.sag(o.x + t * d.x, o.y + t * d.y)
        return Hit(t, normal_from_slopes(sx, sy, self._mod), valid)


class Sphere(Primitive):
    """A sphere centred at the local origin; its back medium is the inside."""

    DIFFERENTIABLE = ("radius",)

    def __init__(self, params: Mapping[str, Any], mod: ModuleType) -> None:
        """Upload the radius and the optional clear aperture."""
        super().__init__(params, mod)
        self._radius = kernel_scalar(params["radius"], mod)
        aperture = optional_float(params, "aperture_radius")
        self._r2_max = None if aperture is None else kernel_scalar(aperture**2, mod)

    @staticmethod
    def extent(params: Mapping[str, Any]) -> float:
        """Larger of the radius and the aperture radius [mm]."""
        return max(
            abs(to_float(params["radius"])),
            optional_float(params, "aperture_radius") or 0.0,
        )

    def _solve(self, o: Any, d: Any, t_min: Any) -> Hit:
        half_b = dr.dot(o, d)
        disc = half_b * half_b - (dr.dot(o, o) - self._radius * self._radius)
        real = disc >= 0.0
        root = dr.sqrt(dr.maximum(disc, _PARALLEL))
        near, far = -half_b - root, -half_b + root
        t, valid = nearest_root(near, real & (near > t_min), far, real & (far > t_min))
        p = o + t * d
        if self._r2_max is not None:
            valid &= p.x * p.x + p.y * p.y <= self._r2_max
        return Hit(t, p * dr.rcp(-self._radius), valid)


class Frustum(Primitive):
    """The lateral surface of a cone frustum (a lens barrel or edge)."""

    def __init__(self, params: Mapping[str, Any], mod: ModuleType) -> None:
        """Upload the profile; zero height means there is no surface."""
        super().__init__(params, mod)
        r_front, r_back, z_front, z_back = (
            to_float(params[k]) for k in ("r_front", "r_back", "z_front", "z_back")
        )
        height = z_back - z_front
        self._degenerate = abs(height) < 1e-15
        slope = 0.0 if self._degenerate else (r_back - r_front) / height
        self._slope = kernel_scalar(slope, mod)
        self._r0 = kernel_scalar(r_front - slope * z_front, mod)
        self._z_front = kernel_scalar(z_front, mod)
        self._z_back = kernel_scalar(z_back, mod)

    @staticmethod
    def extent(params: Mapping[str, Any]) -> float:
        """Largest absolute radius or axial position [mm]."""
        keys = ("r_front", "r_back", "z_front", "z_back")
        return max(abs(to_float(params[k])) for k in keys)

    def _solve(self, o: Any, d: Any, t_min: Any) -> Hit:
        mod = self._mod
        if self._degenerate:
            return Hit(mod.Float(0.0), mod.Array3f(0.0, 0.0, 1.0), mod.Bool(False))

        rate = self._slope * d.z
        r_o = self._r0 + self._slope * o.z
        a = d.x * d.x + d.y * d.y - rate * rate
        half_b = o.x * d.x + o.y * d.y - r_o * rate
        c0 = o.x * o.x + o.y * o.y - r_o * r_o
        disc = half_b * half_b - a * c0
        real = disc >= 0.0
        q = -(half_b + dr.copysign(dr.sqrt(dr.maximum(disc, 0.0)), half_b))

        def candidate(num: Any, den: Any) -> tuple[Any, Any]:
            solvable = real & (dr.abs(den) > _TINY)
            t = num / dr.select(solvable, den, 1.0)
            z = o.z + t * d.z
            inside = (z >= self._z_front) & (z <= self._z_back)
            return t, solvable & (t > t_min) & inside

        t, valid = nearest_root(*candidate(q, a), *candidate(c0, q))
        p = o + t * d
        nz = -(self._r0 + self._slope * p.z) * self._slope
        length2 = dr.maximum(p.x * p.x + p.y * p.y + nz * nz, _TINY)
        return Hit(t, mod.Array3f(p.x, p.y, nz) * dr.rsqrt(length2), valid)
