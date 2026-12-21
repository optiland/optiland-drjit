"""Counter-based PCG32 random numbers, bit-exact with core Optiland.

``optiland.nonsequential.rng`` keys every draw by ``(seed, ray_id, bounce,
event_slot, offset)`` and jumps a PCG32 stream ahead by ``k = bounce + offset``
steps. This module produces the same integers with far less arithmetic. With
multiplier ``M`` and stream increment ``inc``, unrolling the seeding and the
jump-ahead gives::

    state_k = M**(k+1) * splitmix64(seed) + inc * (1 + M + ... + M**(k+1))
            =          base[k]            + inc *         gain[k]

``base`` and ``gain`` depend only on the seed and ``k``, so they are tabulated
on the host. A draw then costs two table reads and one 64-bit multiply-add,
and the seed is data: changing it never recompiles a kernel.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import drjit as dr
import numpy as np

if TYPE_CHECKING:
    from types import ModuleType

_MASK64 = 0xFFFFFFFFFFFFFFFF
_PCG_MULT = 6364136223846793005
_SM64_GAMMA = 0x9E3779B97F4A7C15
_SM64_MIX1 = 0xBF58476D1CE4E5B9
_SM64_MIX2 = 0x94D049BB133111EB
_SLOT_MULT = 0xC2B2AE3D27D4EB4F

# Largest float32 below 1. Rounding a 32-bit integer to float32 can reach 2**32.
_ONE_MINUS_EPS = 1.0 - 2.0**-24


def _splitmix64_host(z: int) -> int:
    """Apply the SplitMix64 finalizer to a Python integer."""
    z = (z + _SM64_GAMMA) & _MASK64
    z = ((z ^ (z >> 30)) * _SM64_MIX1) & _MASK64
    z = ((z ^ (z >> 27)) * _SM64_MIX2) & _MASK64
    return z ^ (z >> 31)


def _splitmix64(z: Any, mod: ModuleType) -> Any:
    """Apply the SplitMix64 finalizer to a ``mod.UInt64`` array."""
    u64 = mod.UInt64
    z = z + u64(_SM64_GAMMA)
    z = (z ^ (z >> 30)) * u64(_SM64_MIX1)
    z = (z ^ (z >> 27)) * u64(_SM64_MIX2)
    return z ^ (z >> 31)


class KeyedRng:
    """PCG32 draws for one trace, keyed by ray, event slot and step.

    Args:
        seed: Trace-level seed.
        num_steps: Number of distinct steps ``k`` that will be drawn; valid
            steps are ``0 .. num_steps - 1``.
        mod: Active Dr.Jit module.
    """

    def __init__(self, seed: int, num_steps: int, mod: ModuleType) -> None:
        """Tabulate the seed-dependent part of every reachable PCG32 state."""
        init = _splitmix64_host(int(seed) & _MASK64)
        base = np.empty(num_steps, dtype=np.uint64)
        gain = np.empty(num_steps, dtype=np.uint64)
        power, partial_sum = 1, 1
        for k in range(num_steps):
            power = (power * _PCG_MULT) & _MASK64
            partial_sum = (partial_sum + power) & _MASK64
            base[k] = (power * init) & _MASK64
            gain[k] = partial_sum
        self._mod = mod
        self._base = mod.UInt64(base)
        self._gain = mod.UInt64(gain)

    def stream(self, ray_id: Any, slot: int) -> Any:
        """Return the per-ray stream increment of an event slot.

        It does not depend on the step, so a loop can compute it once.

        Args:
            ray_id: Ray identifiers (``mod.UInt32``).
            slot: ``EventSlot`` value.

        Returns:
            Odd increments (``mod.UInt64``), one per ray.
        """
        u64 = self._mod.UInt64
        key = u64(ray_id) * u64(_SM64_GAMMA)
        key ^= u64((int(slot) * _SLOT_MULT) & _MASK64)
        return (_splitmix64(key, self._mod) << 1) | u64(1)

    def bits(self, stream: Any, step: Any) -> Any:
        """Draw 32 random bits.

        Args:
            stream: Increment from :meth:`stream`.
            step: Step index ``bounce + offset`` (``mod.UInt32``).

        Returns:
            ``mod.UInt32`` equal to core ``pcg32_uint32`` for the same key.
        """
        u32, u64 = self._mod.UInt32, self._mod.UInt64
        state = dr.gather(u64, self._base, step)
        state += dr.gather(u64, self._gain, step) * stream
        # XSH-RR output permutation.
        xorshifted = u32(((state >> 18) ^ state) >> 27)
        rot = u32(state >> 59)
        return (xorshifted >> rot) | (xorshifted << ((u32(0) - rot) & u32(31)))

    def uniform(self, stream: Any, step: Any) -> Any:
        """Draw a uniform ``mod.Float`` in ``[0, 1)``; arguments as :meth:`bits`."""
        value = self._mod.Float(self.bits(stream, step)) * 2.0**-32
        return dr.minimum(value, _ONE_MINUS_EPS)
