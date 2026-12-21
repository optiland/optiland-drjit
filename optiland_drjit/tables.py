"""Device-side lookup of the spectral and angular tables lowered into the IR."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import drjit as dr
import numpy as np
from optiland.nonsequential.ir.tables import AngularSpectralTable, SpectralTable

from optiland_drjit.device import kernel_scalar

if TYPE_CHECKING:
    from types import ModuleType


def _is_uniform(grid: np.ndarray) -> bool:
    """Whether an increasing grid has equal steps, to 1e-6 relative."""
    steps = np.diff(grid)
    return bool(np.allclose(steps, steps[0], rtol=1e-6, atol=1e-12))


class _Grid:
    """Clamped linear interpolation on an increasing 1D grid."""

    def __init__(self, grid: np.ndarray, mod: ModuleType) -> None:
        self._mod = mod
        self._last_cell = grid.size - 2
        self._low = kernel_scalar(grid[0], mod)
        self._uniform = _is_uniform(grid)
        if self._uniform:
            cells = (grid.size - 1) / float(grid[-1] - grid[0])
            self._cells_per_unit = kernel_scalar(cells, mod)
        else:
            self._points = mod.Float(grid.astype(np.float32))

    def locate(self, x: Any) -> tuple[Any, Any]:
        """Return the lower grid index and the fraction toward the next point."""
        u32 = self._mod.UInt32
        if self._uniform:
            pos = dr.maximum((x - self._low) * self._cells_per_unit, 0.0)
            cell = dr.minimum(u32(dr.detach(pos)), self._last_cell)
            return cell, dr.minimum(pos - self._mod.Float(cell), 1.0)

        def point(i: Any) -> Any:
            return dr.gather(self._mod.Float, self._points, i)

        # First cell whose upper point is not below x.
        cell = dr.binary_search(0, self._last_cell, lambda i: point(u32(i) + 1) < x)
        cell = u32(cell)
        low, high = point(cell), point(cell + 1)
        return cell, dr.clip((x - low) / (high - low), 0.0, 1.0)


class SpectralLookup:
    """A quantity tabulated against wavelength.

    Args:
        table: Lowered table (refractive index, extinction or reflectance).
        mod: Active Dr.Jit module.
    """

    def __init__(self, table: SpectralTable, mod: ModuleType) -> None:
        """Upload the table; a constant table becomes a scalar."""
        self._mod = mod
        values = np.asarray(table.values, dtype=np.float64)
        self._constant = None
        if np.all(values == values[0]):
            self._constant = kernel_scalar(values[0], mod)
        else:
            self._grid = _Grid(table.wavelengths_um, mod)
            self._values = mod.Float(values.astype(np.float32))

    def __call__(self, wavelength: Any) -> Any:
        """Interpolate at ``wavelength`` [um], clamping to the table span."""
        if self._constant is not None:
            return self._constant
        cell, frac = self._grid.locate(wavelength)
        low = dr.gather(self._mod.Float, self._values, cell)
        high = dr.gather(self._mod.Float, self._values, cell + 1)
        return dr.lerp(low, high, frac)


class CoatingLookup:
    """Reflectance and transmittance against wavelength and incidence angle.

    Args:
        table: Lowered table, uniform in ``cos(AOI)`` from 0 to 1.
        mod: Active Dr.Jit module.
    """

    def __init__(self, table: AngularSpectralTable, mod: ModuleType) -> None:
        """Upload the table with ``(R, T)`` pairs interleaved."""
        self._mod = mod
        self._num_cos = table.cos_aoi.size
        pairs = np.stack([table.R, table.T], axis=-1).astype(np.float32)
        self._pairs = mod.Float(pairs.ravel())
        self._grid = (
            _Grid(table.wavelengths_um, mod) if table.wavelengths_um.size > 1 else None
        )

    def __call__(self, wavelength: Any, cos_i: Any) -> tuple[Any, Any]:
        """Interpolate ``(R, T)`` at ``wavelength`` [um] and ``cos(AOI)``."""
        mod = self._mod
        pos = dr.clip(cos_i, 0.0, 1.0) * float(self._num_cos - 1)
        cell = dr.minimum(mod.UInt32(dr.detach(pos)), self._num_cos - 2)
        frac = pos - mod.Float(cell)

        def along_angle(row: Any) -> Any:
            index = row * self._num_cos + cell
            low = dr.gather(mod.Array2f, self._pairs, index)
            high = dr.gather(mod.Array2f, self._pairs, index + 1)
            return low + frac * (high - low)

        if self._grid is None:
            pair = along_angle(mod.UInt32(0))
        else:
            row, weight = self._grid.locate(wavelength)
            low = along_angle(row)
            pair = low + weight * (along_angle(row + 1) - low)
        return pair.x, pair.y


class MirrorLookup:
    """Reflectance of a mirror in any of the forms the IR allows.

    Args:
        reflectance: Constant, spectral or angular table; None means 1.
        mod: Active Dr.Jit module.
    """

    def __init__(
        self,
        reflectance: float | SpectralTable | AngularSpectralTable | None,
        mod: ModuleType,
    ) -> None:
        """Pick the lookup that matches the type of ``reflectance``."""
        self.lossless = reflectance is None
        if isinstance(reflectance, AngularSpectralTable):
            angular = CoatingLookup(reflectance, mod)
            self._evaluate = lambda wl, cos_i: angular(wl, cos_i)[0]
        elif isinstance(reflectance, SpectralTable):
            spectral = SpectralLookup(reflectance, mod)
            self._evaluate = lambda wl, cos_i: spectral(wl)
        else:
            value = 1.0 if reflectance is None else float(reflectance)
            self.lossless = value == 1.0
            constant = kernel_scalar(value, mod)
            self._evaluate = lambda wl, cos_i: constant

    def __call__(self, wavelength: Any, cos_i: Any) -> Any:
        """Return the reflectance in ``[0, 1]``."""
        return dr.clip(self._evaluate(wavelength, cos_i), 0.0, 1.0)
