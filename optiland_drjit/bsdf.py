"""Surface scattering: the lobes a ray can be scattered into.

``LOBES`` maps every supported ``BsdfIR.kind`` to its class. To add a kind,
implement :class:`Lobe` and register it here. All sampling follows
``optiland.nonsequential.bsdf`` draw by draw.

Sampled directions and weights are detached, except in a specular lobe. Which
shape gradients that allows is decided in :mod:`optiland_drjit.parameters`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

import drjit as dr
import numpy as np
from optiland.nonsequential.rng import EventSlot

from optiland_drjit.device import kernel_scalar, to_float

if TYPE_CHECKING:
    from collections.abc import Mapping
    from types import ModuleType

    from optiland_drjit.rng import KeyedRng

# Size and range of the radial Harvey-Shack table, fixed by core.
_HARVEY_TABLE_SIZE = 4096
_HARVEY_BETA_MAX = 2.0

# Tolerance of the tabulated incidence range: several float32 ulps at 90 deg.
_ANGLE_TOLERANCE_DEG = 1e-4


@dataclass(frozen=True)
class LobeDraws:
    """The uniform draws of one scattering event.

    Attributes:
        branch: Decides whether the ray enters the lobe at all.
        side: Selects the reflective or the transmissive side of the lobe.
        u1: First direction draw.
        u2: Second direction draw.
    """

    branch: Any
    side: Any
    u1: Any
    u2: Any


class LobeStreams:
    """Per-ray random streams of all scattering decisions.

    Args:
        rng: Random numbers of this trace.
        ray_id: Ray identifiers (``mod.UInt32``).
    """

    def __init__(self, rng: KeyedRng, ray_id: Any) -> None:
        """Derive one stream per decision."""
        self._rng = rng
        slots = (
            EventSlot.SCATTER_BRANCH,
            EventSlot.BSDF_LOBE_BRANCH,
            EventSlot.BSDF_U1,
            EventSlot.BSDF_U2,
        )
        self._streams = [rng.stream(ray_id, int(slot)) for slot in slots]

    def draw(self, step: Any) -> LobeDraws:
        """Draw the uniforms of bounce ``step``; unused ones cost nothing."""
        return LobeDraws(*(self._rng.uniform(s, step) for s in self._streams))


@dataclass(frozen=True)
class LobeSample:
    """A scattered ray.

    Attributes:
        direction: World unit direction.
        weight: Fraction of the incident flux that the ray keeps.
        transmitted: Whether the draw chose the far side of the surface.
    """

    direction: Any
    weight: Any
    transmitted: Any


def _around(axis: Any, cos: Any, sin: Any, u: Any, mod: ModuleType) -> Any:
    """Direction at a polar angle to ``axis``, with azimuth ``2 pi u``."""
    tangent, bitangent = _orthonormal_basis(axis, mod)
    sin_phi, cos_phi = dr.sincos(dr.two_pi * u)
    return dr.normalize(
        sin * cos_phi * tangent + sin * sin_phi * bitangent + cos * axis
    )


def _orthonormal_basis(n: Any, mod: ModuleType) -> tuple[Any, Any]:
    """Two tangents of a unit vector (Duff et al. 2017), as in core."""
    sign = dr.copysign(mod.Float(1.0), n.z)
    a = -1.0 / (sign + n.z)
    b = n.x * n.y * a
    return (
        mod.Array3f(1.0 + sign * n.x * n.x * a, sign * b, -sign * n.x),
        mod.Array3f(b, sign + n.y * n.y * a, -n.y),
    )


def _invert_cdf(cdf: Any, first: Any, points: int, u: Any, mod: ModuleType) -> Any:
    """Invert a piecewise linear CDF, normalized to 1.

    Args:
        cdf: Buffer that holds the CDF.
        first: Index of its first point in the buffer.
        points: Number of points.
        u: Uniform draw in ``[0, 1)``.
        mod: Active Dr.Jit module.

    Returns:
        ``(cell, fraction)``. An interval without mass gives fraction 0.5.
    """
    u32 = mod.UInt32

    def point(i: Any) -> Any:
        return dr.gather(mod.Float, cdf, first + u32(i))

    cell = u32(dr.binary_search(0, points - 2, lambda i: point(u32(i) + 1) <= u))
    low, high = point(cell), point(cell + 1)
    mass = high - low
    fraction = dr.select(mass > 0.0, (u - low) / dr.select(mass > 0.0, mass, 1.0), 0.5)
    return cell, dr.clip(fraction, 0.0, 1.0)


class Lobe(ABC):
    """A scatter model on the device.

    Args:
        params: ``BsdfIR.params``.
        mod: Active Dr.Jit module.
    """

    lossless = False
    """Whether every scattered ray keeps its full flux."""

    def __init__(self, params: Mapping[str, Any], mod: ModuleType) -> None:
        """Upload the probability of the transmissive side."""
        self._mod = mod
        fraction = to_float(params.get("transmissive_fraction", 0.0))
        self._transmissive = kernel_scalar(fraction, mod) if fraction > 0.0 else None

    @staticmethod
    def problem(params: Mapping[str, Any]) -> str | None:
        """Say why a lobe with these params cannot be traced, or return None."""
        return None

    def _choose_side(self, draws: LobeDraws) -> Any:
        """Mask of the rays that take the transmissive side."""
        if self._transmissive is None:
            return self._mod.Bool(False)
        return draws.side < self._transmissive

    @abstractmethod
    def sample(self, incident: Any, normal: Any, draws: LobeDraws) -> LobeSample:
        """Scatter rays.

        Args:
            incident: World unit directions handed to the lobe.
            normal: World unit normals on the side that the rays came from.
            draws: Uniform draws of this event.
        """


class SpecularLobe(Lobe):
    """A perfect mirror reflection of the incident direction."""

    lossless = True

    def sample(self, incident: Any, normal: Any, draws: LobeDraws) -> LobeSample:
        """Reflect the rays; see :meth:`Lobe.sample`."""
        direction = incident - 2.0 * dr.dot(incident, normal) * normal
        mod = self._mod
        return LobeSample(dr.normalize(direction), mod.Float(1.0), mod.Bool(False))


class LambertianLobe(Lobe):
    """Cosine-weighted scattering into either hemisphere."""

    def __init__(self, params: Mapping[str, Any], mod: ModuleType) -> None:
        """Upload the reflectance."""
        super().__init__(params, mod)
        reflectance = to_float(params["reflectance_value"])
        self.lossless = reflectance == 1.0
        self._reflectance = kernel_scalar(reflectance, mod)

    def sample(self, incident: Any, normal: Any, draws: LobeDraws) -> LobeSample:
        """Sample by Malley's method; see :meth:`Lobe.sample`."""
        normal = dr.detach(normal)
        transmitted = self._choose_side(draws)
        axis = dr.select(transmitted, -normal, normal)
        cos, sin = dr.sqrt(draws.u2), dr.sqrt(1.0 - draws.u2)
        direction = _around(axis, cos, sin, draws.u1, self._mod)
        return LobeSample(direction, self._reflectance, transmitted)


def _harvey_shack_cdf(params: Mapping[str, Any]) -> np.ndarray:
    """Radial CDF of the ABg lobe on a uniform grid of direction-cosine offsets."""
    b0, l0, s = (to_float(params[name]) for name in ("b0", "l0", "s"))
    beta = np.linspace(0.0, _HARVEY_BETA_MAX, _HARVEY_TABLE_SIZE)
    with np.errstate(all="ignore"):
        radial = b0 / (1.0 + (beta / np.float64(l0)) ** s) * 2.0 * np.pi * beta
        steps = 0.5 * (radial[1:] + radial[:-1]) * np.diff(beta)
        cdf = np.concatenate([[0.0], np.cumsum(steps)])
        if cdf[-1] <= 0.0:
            return np.linspace(0.0, 1.0, cdf.size)
        return cdf / cdf[-1]


class HarveyShackLobe(Lobe):
    """An ABg blur around the reflected or the straight-through direction."""

    def __init__(self, params: Mapping[str, Any], mod: ModuleType) -> None:
        """Tabulate the radial CDF and upload it."""
        super().__init__(params, mod)
        self._cdf = mod.Float(_harvey_shack_cdf(params).astype(np.float32))
        self._step = _HARVEY_BETA_MAX / (_HARVEY_TABLE_SIZE - 1)

    @staticmethod
    def problem(params: Mapping[str, Any]) -> str | None:
        """Reject parameters without a finite lobe; see :meth:`Lobe.problem`."""
        if np.all(np.isfinite(_harvey_shack_cdf(params))):
            return None
        return "Harvey-Shack parameters b0, l0 and s do not give a finite lobe."

    def sample(self, incident: Any, normal: Any, draws: LobeDraws) -> LobeSample:
        """Offset the reference direction; see :meth:`Lobe.sample`.

        An offset that leaves the unit disk has no direction. Such a ray keeps
        the reference direction and loses all its flux.
        """
        mod = self._mod
        incident, normal = dr.detach(incident), dr.detach(normal)
        transmitted = self._choose_side(draws)
        mirrored = incident - 2.0 * dr.dot(incident, normal) * normal
        reference = dr.normalize(dr.select(transmitted, incident, mirrored))
        tangent, bitangent = _orthonormal_basis(normal, mod)

        points = _HARVEY_TABLE_SIZE
        cell, fraction = _invert_cdf(self._cdf, mod.UInt32(0), points, draws.u1, mod)
        offset = (mod.Float(cell) + fraction) * self._step
        sin, cos = dr.sincos(dr.two_pi * draws.u2)
        x = dr.dot(reference, tangent) + offset * cos
        y = dr.dot(reference, bitangent) + offset * sin
        r2 = x * x + y * y
        reachable = r2 < 1.0
        z = dr.sqrt(dr.maximum(1.0 - r2, 0.0))
        z = dr.select(dr.dot(reference, normal) < 0.0, -z, z)
        direction = dr.normalize(x * tangent + y * bitangent + z * normal)
        direction = dr.select(reachable, direction, reference)
        return LobeSample(direction, dr.select(reachable, 1.0, 0.0), transmitted)


@dataclass(frozen=True)
class ScatterTable:
    """A scatter file, prepared for importance sampling as in core.

    Attributes:
        theta_i: Angles of incidence [deg], one per row.
        theta_s: Scatter angles [rad], one per column.
        bsdf: BSDF [1/sr] per row and column.
        cdf: CDF of ``bsdf cos sin`` per row, normalized to 1, or 0 in a row
            that scatters nothing.
        density: Sampling density [1/rad] per row and interval of ``theta_s``.
    """

    theta_i: np.ndarray
    theta_s: np.ndarray
    bsdf: np.ndarray
    cdf: np.ndarray
    density: np.ndarray


def load_scatter_table(path: str) -> ScatterTable:
    """Read a scatter file with columns ``theta_i, theta_s, bsdf``.

    Args:
        path: CSV file named in the IR.

    Returns:
        The table; a file that has not changed is read only once.

    Raises:
        OSError: If the file cannot be read.
        ValueError: If it does not hold a full grid of at least 2 by 2 angles.
    """
    file = Path(path).resolve()
    status = file.stat()
    return _load_scatter_table(file, status.st_mtime_ns, status.st_size)


@lru_cache(maxsize=16)
def _load_scatter_table(file: Path, _modified: int, _size: int) -> ScatterTable:
    data = np.loadtxt(file, delimiter=",", comments="#", ndmin=2)
    if data.shape[1] < 3:
        raise ValueError("expected the columns theta_i, theta_s, bsdf")
    theta_i, theta_s = np.unique(data[:, 0]), np.unique(data[:, 1])
    if theta_i.size < 2 or theta_s.size < 2:
        raise ValueError("need at least two angles theta_i and two angles theta_s")
    if len(data) != theta_i.size * theta_s.size or not np.isfinite(data).all():
        raise ValueError("expected one finite value for every pair of angles")
    bsdf = data[:, 2].reshape(theta_i.size, theta_s.size)
    theta_s = np.radians(theta_s)
    integrand = np.clip(bsdf, 0.0, None) * np.cos(theta_s) * np.sin(theta_s)
    integrand = np.clip(integrand, 0.0, None)
    widths = np.diff(theta_s)
    mass = 0.5 * (integrand[:, 1:] + integrand[:, :-1]) * widths
    cdf = np.concatenate([np.zeros((len(mass), 1)), np.cumsum(mass, axis=1)], axis=1)
    total = np.where(cdf[:, -1:] > 0.0, cdf[:, -1:], 1.0)
    return ScatterTable(theta_i, theta_s, bsdf, cdf / total, mass / widths / total)


class TabulatedLobe(Lobe):
    """Scattering from a file, independent of azimuth."""

    def __init__(self, params: Mapping[str, Any], mod: ModuleType) -> None:
        """Load the file and upload its tables."""
        super().__init__(params, mod)
        table = load_scatter_table(params["path"])

        def upload(values: np.ndarray) -> Any:
            return mod.Float(values.ravel().astype(np.float32))

        self._rows, self._columns = table.bsdf.shape
        self._theta_i, self._theta_s = upload(table.theta_i), upload(table.theta_s)
        self._bsdf, self._cdf = upload(table.bsdf), upload(table.cdf)
        self._density = upload(table.density)

    @staticmethod
    def problem(params: Mapping[str, Any]) -> str | None:
        """Report a file that cannot be used; see :meth:`Lobe.problem`."""
        try:
            load_scatter_table(params["path"])
        except (OSError, ValueError) as error:
            return f"Cannot use BSDF file {params['path']!r}: {error}"
        return None

    def _bracket(self, theta: Any) -> tuple[Any, Any, Any]:
        """Return the lower row, the fraction to the next and the range mask."""
        mod, u32 = self._mod, self._mod.UInt32

        def angle(i: Any) -> Any:
            return dr.gather(mod.Float, self._theta_i, u32(i))

        row = u32(
            dr.binary_search(0, self._rows - 2, lambda i: angle(u32(i) + 1) <= theta)
        )
        low, high = angle(row), angle(row + 1)
        inside = theta >= angle(0) - _ANGLE_TOLERANCE_DEG
        inside &= theta <= angle(self._rows - 1) + _ANGLE_TOLERANCE_DEG
        return row, dr.clip((theta - low) / (high - low), 0.0, 1.0), inside

    def sample(self, incident: Any, normal: Any, draws: LobeDraws) -> LobeSample:
        """Importance-sample the scatter angle; see :meth:`Lobe.sample`.

        One of the two rows around the angle of incidence is picked with the
        interpolation weight, reusing ``u2``, and its CDF is inverted. The
        weight is the interpolated BSDF over the density of that mixture.
        """
        mod = self._mod
        incident, normal = dr.detach(incident), dr.detach(normal)
        transmitted = self._choose_side(draws)
        cos_i = -dr.dot(incident, normal)
        # Not `acos`: in float32 it is off by 0.02 deg near normal incidence.
        theta_i = dr.atan2(dr.norm(dr.cross(incident, normal)), cos_i)
        theta_i = dr.select(cos_i > 0.0, dr.rad2deg(theta_i), 90.0)
        row, f, inside = self._bracket(theta_i)

        upper = draws.u2 < f
        u = dr.select(
            upper,
            draws.u2 / dr.select(f > 0.0, f, 1.0),
            (draws.u2 - f) / dr.select(f < 1.0, 1.0 - f, 1.0),
        )
        chosen = dr.select(upper, row + 1, row) * self._columns
        cell, fraction = _invert_cdf(self._cdf, chosen, self._columns, u, mod)
        low = dr.gather(mod.Float, self._theta_s, cell)
        high = dr.gather(mod.Float, self._theta_s, cell + 1)
        sin, cos = dr.sincos(dr.lerp(low, high, fraction))

        def between_rows(table: Any, columns: int, column: Any) -> Any:
            index = row * columns + column
            return dr.lerp(
                dr.gather(mod.Float, table, index),
                dr.gather(mod.Float, table, index + columns),
                f,
            )

        density = between_rows(self._density, self._columns - 1, cell)
        bsdf = dr.lerp(
            between_rows(self._bsdf, self._columns, cell),
            between_rows(self._bsdf, self._columns, cell + 1),
            fraction,
        )
        flux = dr.two_pi * dr.maximum(bsdf, 0.0) * cos * sin
        usable = inside & (density > 0.0)
        weight = flux / dr.select(usable, density, 1.0)
        weight = dr.select(usable, dr.maximum(weight, 0.0), 0.0)

        axis = dr.select(transmitted, -normal, normal)
        return LobeSample(_around(axis, cos, sin, draws.u1, mod), weight, transmitted)


LOBES: dict[str, type[Lobe]] = {
    "specular": SpecularLobe,
    "lambertian": LambertianLobe,
    "harvey_shack": HarveyShackLobe,
    "tabulated": TabulatedLobe,
}
