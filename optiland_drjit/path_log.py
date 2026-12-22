"""Adds up the detected flux of every distinct path.

The kernel appends one record per detected ray to a :class:`HitLog`. It holds the
ray's signature, its flux and the set of detectors that read it. After each
launch the records are grouped on the device, and only one row per distinct
path reaches the host. The log is therefore bounded by the size of a launch,
not by the number of rays in the trace.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import drjit as dr
import numpy as np

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence
    from types import ModuleType

    from optiland.nonsequential.ir.scene_ir import SceneIR
    from optiland.nonsequential.paths import PathResult

    from optiland_drjit.signatures import PathPlan, PathState

# ``(slots, lanes)`` of the hash table. A few paths carry most rays, so the first
# pass spreads each path over many lanes: atomic adds into a single cell would
# serialize the GPU. Later passes see only the paths that lost a collision.
_FIRST_TABLE = (1 << 12, 1 << 6)
_LATER_TABLE = (1 << 16, 1 << 2)

_WORD_BITS = 64
_HASH_MULTIPLIER = 0x9E3779B97F4A7C15  # 2**64 / golden ratio, odd


@dataclass(frozen=True)
class PathGroup:
    """Rays of one launch that took the same path into the same detectors.

    Attributes:
        detectors: Indices of the detectors that read them.
        signature: Event codes, or None for rays with too many events.
        flux: Sum of the ray fluxes, as fractions of the launched flux.
        square: Sum of their squares.
        num_rays: Number of rays.
    """

    detectors: tuple[int, ...]
    signature: tuple[int, ...] | None
    flux: float
    square: float
    num_rays: int


class HitLog:
    """Device buffers with one record per detected ray.

    Args:
        plan: What the trace tracks.
        capacity: Largest number of records.
        mod: Active Dr.Jit module.
    """

    def __init__(self, plan: PathPlan, capacity: int, mod: ModuleType) -> None:
        """Allocate the buffers."""
        self._plan = plan
        self._mod = mod
        self.capacity = capacity
        self._limit = dr.opaque(mod.UInt32, capacity)
        self._words = [dr.zeros(mod.UInt64, capacity) for _ in range(plan.num_words)]
        num_masks = -(-len(plan.filters) // _WORD_BITS)
        self._masks = [dr.zeros(mod.UInt64, capacity) for _ in range(num_masks)]
        self._length = dr.zeros(mod.UInt32, capacity)
        self._flux = dr.zeros(mod.Float, capacity)
        self._next = dr.zeros(mod.UInt32, 1)
        self._readers: list[Any] | None = None

    @property
    def _keys(self) -> tuple[Any, ...]:
        """Buffers that together identify a path and its detectors."""
        return *self._words, *self._masks, self._length

    @property
    def buffers(self) -> tuple[Any, ...]:
        """Everything that the kernel writes."""
        return *self._keys, self._flux, self._next

    @property
    def num_records(self) -> int:
        """Records that the evaluated kernel wanted to write.

        If this exceeds the capacity, the surplus was dropped.
        """
        return int(self._next.numpy()[0])

    def mark(self, detector: int, mask: Any) -> None:
        """Note that a detector reads the rays in ``mask`` this bounce."""
        mod = self._mod
        if self._readers is None:
            self._readers = [mod.UInt64(0) for _ in self._masks]
        word, bit = divmod(detector, _WORD_BITS)
        self._readers[word] |= dr.select(mask, mod.UInt64(1 << bit), mod.UInt64(0))

    def append(self, path: PathState, flux: Any) -> None:
        """Log the rays marked in this bounce, except those without flux.

        One call per bounce for all detectors: Dr.Jit cannot increment the same
        counter twice in a loop.
        """
        if self._readers is None:
            return
        mod = self._mod
        mask = mod.Bool(False)
        for readers in self._readers:
            mask |= readers != 0
        mask &= flux > 0.0
        slot = dr.scatter_inc(self._next, mod.UInt32(0), mask)
        mask &= slot < self._limit
        overflow = path.length > self._plan.max_events
        for buffer, word in zip(self._words, path.words, strict=True):
            # All rays that lost events form one group.
            dr.scatter(buffer, dr.select(overflow, mod.UInt64(0), word), slot, mask)
        for buffer, readers in zip(self._masks, self._readers, strict=True):
            dr.scatter(buffer, readers, slot, mask)
        dr.scatter(self._length, path.length, slot, mask)
        dr.scatter(self._flux, flux, slot, mask)
        self._readers = None

    def _slot(self, records: Any, bits: int, salt: int) -> Any:
        """Hash the path of each record to ``bits`` bits."""
        mod = self._mod
        value = dr.opaque(mod.UInt64, salt)
        for key in self._keys:
            value ^= mod.UInt64(dr.gather(type(key), key, records))
            value *= mod.UInt64(_HASH_MULTIPLIER)
            value ^= value >> mod.UInt64(32)
        value *= mod.UInt64(_HASH_MULTIPLIER)
        return mod.UInt32(value >> mod.UInt64(64 - bits))

    def groups(self) -> Iterator[PathGroup]:
        """Group the records by path.

        Every pass elects one record per hash slot and adds up the records with
        the same path. Those that share the slot but not the path go into the
        next pass with another hash, so the result is exact.

        Yields:
            One group per distinct path and set of detectors.
        """
        mod = self._mod
        records = dr.arange(mod.UInt32, self.num_records)
        table, salt = _FIRST_TABLE, 1
        while dr.width(records) > 0:
            slots, lanes = table
            slot = self._slot(records, slots.bit_length() - 1, salt)
            elected = dr.zeros(mod.UInt32, slots)
            dr.scatter(elected, records, slot)
            dr.eval(elected, slot)

            winner = dr.gather(mod.UInt32, elected, slot)
            same = mod.Bool(True)
            for key in self._keys:
                same &= dr.gather(type(key), key, records) == dr.gather(
                    type(key), key, winner
                )
            flux = mod.Float64(dr.gather(mod.Float, self._flux, records))
            cell = slot * lanes + records % lanes
            sums = [dr.zeros(mod.Float64, slots * lanes) for _ in range(2)]
            count = dr.zeros(mod.UInt32, slots * lanes)
            dr.scatter_add(sums[0], flux, cell, same)
            dr.scatter_add(sums[1], flux * flux, cell, same)
            dr.scatter_add(count, mod.UInt32(1), cell, same)
            dr.eval(sums, count, same)
            yield from self._rows(elected, sums, count, table)

            records = dr.gather(mod.UInt32, records, dr.compress(~same))
            table, salt = _LATER_TABLE, salt + 1

    def _rows(
        self, elected: Any, sums: Sequence[Any], count: Any, table: tuple[int, int]
    ) -> Iterator[PathGroup]:
        """Read the occupied slots of one pass back to the host."""
        rays = count.numpy().reshape(table).sum(axis=1, dtype=np.int64)
        used = np.flatnonzero(rays)
        flux, square = (s.numpy().reshape(table).sum(axis=1)[used] for s in sums)
        winners = dr.gather(self._mod.UInt32, elected, self._mod.UInt32(used))
        keys = [dr.gather(type(key), key, winners).numpy() for key in self._keys]
        num_words = len(self._words)
        for i, key in enumerate(zip(*(k.tolist() for k in keys), strict=True)):
            words, masks, length = key[:num_words], key[num_words:-1], key[-1]
            lost = length > self._plan.max_events
            yield PathGroup(
                detectors=tuple(
                    d
                    for d in range(len(self._plan.filters))
                    if masks[d // _WORD_BITS] >> (d % _WORD_BITS) & 1
                ),
                signature=None if lost else self._plan.unpack(words, length),
                flux=float(flux[i]),
                square=float(square[i]),
                num_rays=int(rays[used[i]]),
            )


class PathTally:
    """Collects the groups of all launches into core's ``PathResult``.

    Args:
        ir: The traced scene.
        plan: What the trace tracks.
        num_rays: Rays launched in the whole trace.
    """

    def __init__(self, ir: SceneIR, plan: PathPlan, num_rays: int) -> None:
        """Start with an empty result."""
        from optiland.nonsequential.paths import PathResult  # noqa: PLC0415

        self._names = [s.name or f"detector_{i}" for i, s in enumerate(ir.sensors)]
        self.result: PathResult = PathResult(
            primitive_names=tuple(prim.name for prim in ir.primitives),
            max_events=plan.max_events,
            num_rays_launched=num_rays,
            _totals={name: {} for name in self._names},
        )

    def add(self, log: HitLog, flux_per_ray: float) -> None:
        """Add the records of one launch, scaled to watts."""
        from optiland.nonsequential.paths import (  # noqa: PLC0415
            _OVERFLOW_KEY,
            _PathTotals,
        )

        for group in log.groups():
            key = _OVERFLOW_KEY if group.signature is None else group.signature
            for detector in group.detectors:
                totals = self.result._totals[self._names[detector]]
                totals.setdefault(key, _PathTotals()).add(
                    group.flux * flux_per_ray,
                    group.square * flux_per_ray**2,
                    group.num_rays,
                )
