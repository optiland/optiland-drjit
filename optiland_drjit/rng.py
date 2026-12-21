"""Counter-based PCG32 RNG ported bit-exactly to Dr.Jit UInt64 operations.

Mirrors ``optiland.nonsequential.rng`` so that every ray's random stream
keyed by ``(seed, ray_id, bounce, event_slot, offset)`` produces the exact
same 32-bit integers on CUDA and LLVM as the NumPy reference.
"""

from __future__ import annotations

from typing import Any

import drjit as dr

_PCG_MULT = 6364136223846793005
_SM64_GAMMA = 0x9E3779B97F4A7C15
_SM64_MIX1 = 0xBF58476D1CE4E5B9
_SM64_MIX2 = 0x94D049BB133111EB
_SLOT_MULT = 0xC2B2AE3D27D4EB4F
_INV_TWO_POW_32 = 1.0 / 4294967296.0


def _splitmix64(z: Any, mod: Any) -> Any:
    """Apply the SplitMix64 finalizer hash to a UInt64 Dr.Jit array.

    Args:
        z: Input ``mod.UInt64`` array.
        mod: Active Dr.Jit backend module (e.g. ``drjit.cuda`` or ``drjit.llvm``).

    Returns:
        Hashed ``mod.UInt64`` array.
    """
    u64 = mod.UInt64
    z = z + u64(_SM64_GAMMA)
    z = (z ^ (z >> 30)) * u64(_SM64_MIX1)
    z = (z ^ (z >> 27)) * u64(_SM64_MIX2)
    return z ^ (z >> 31)


def _pcg32_seed(initstate: Any, initseq: Any, mod: Any) -> tuple[Any, Any]:
    """Derive initial PCG32 ``(state, inc)`` from ``(initstate, initseq)``.

    Args:
        initstate: Initial state seed as ``mod.UInt64``.
        initseq: Stream selector seed as ``mod.UInt64``.
        mod: Active Dr.Jit backend module.

    Returns:
        Tuple ``(state, inc)`` of ``mod.UInt64`` arrays.
    """
    u64 = mod.UInt64
    mult = u64(_PCG_MULT)
    inc = (initseq << 1) | u64(1)
    state = u64(0) * mult + inc
    state = state + initstate
    state = state * mult + inc
    return state, inc


def _pcg32_advance(
    state: Any, delta: Any, inc: Any, mod: Any, max_bits: int = 64
) -> Any:
    """Advance PCG32 ``state`` by ``delta`` LCG steps in closed form.

    Uses the standard doubling identity over ``max_bits`` fixed iterations.
    When ``delta < 2**max_bits`` is guaranteed (e.g. ``max_bits=0`` at
    ``bounce=0, offset=0``, or ``max_bits=5`` for ``max_depth <= 16``), the
    result is bit-identical to the full 64-bit loop.

    Args:
        state: Step-0 PCG32 state (``mod.UInt64``).
        delta: Non-negative step count (``mod.UInt64``).
        inc: Odd LCG increment (``mod.UInt64``).
        mod: Active Dr.Jit backend module.
        max_bits: Number of low bits of ``delta`` to process (0..64).

    Returns:
        Advanced ``mod.UInt64`` state.
    """
    if max_bits <= 0:
        return state
    u64 = mod.UInt64
    one = u64(1)
    acc_mult = u64(1)
    acc_plus = u64(0)
    cur_mult = u64(_PCG_MULT)
    cur_plus = inc
    d = delta
    for _ in range(max_bits):
        bit = (d & one) != u64(0)
        acc_mult = dr.select(bit, acc_mult * cur_mult, acc_mult)
        acc_plus = dr.select(bit, acc_plus * cur_mult + cur_plus, acc_plus)
        cur_plus = (cur_mult + one) * cur_plus
        cur_mult = cur_mult * cur_mult
        d = d >> 1
    return acc_mult * state + acc_plus


def _pcg32_output(state: Any, mod: Any) -> Any:
    """Compute the PCG32 XSH-RR 64/32 output permutation.

    Args:
        state: PCG32 state (``mod.UInt64``).
        mod: Active Dr.Jit backend module.

    Returns:
        ``mod.UInt32`` output array.
    """
    u32 = mod.UInt32
    xorshifted = u32(((state >> 18) ^ state) >> 27)
    rot = u32(state >> 59)
    neg_rot = (u32(0) - rot) & u32(31)
    return (xorshifted >> rot) | (xorshifted << neg_rot)


def pcg32_uint32(
    seed: int,
    ray_id: Any,
    bounce: Any,
    event_slot: int,
    mod: Any,
    offset: int = 0,
    max_bits: int = 64,
) -> Any:
    """Draw one PCG32 32-bit unsigned integer per key.

    Args:
        seed: Trace-level RNG seed.
        ray_id: Per-ray integer identifiers (convertible to ``mod.UInt64``).
        bounce: Per-ray bounce count (convertible to ``mod.UInt64``).
        event_slot: Event slot integer discriminating independent streams.
        mod: Active Dr.Jit backend module.
        offset: Extra step offset added to ``bounce``.
        max_bits: Maximum bit width of ``bounce + offset`` (default 64).

    Returns:
        ``mod.UInt32`` array of random bits.
    """
    u64 = mod.UInt64
    ray_id_u64 = u64(ray_id)
    bounce_u64 = u64(bounce)
    seed_u64 = u64(int(seed) & 0xFFFFFFFFFFFFFFFF)
    slot_u64 = u64(int(event_slot))

    initstate = _splitmix64(seed_u64, mod)
    initseq = _splitmix64(
        (ray_id_u64 * u64(_SM64_GAMMA)) ^ (slot_u64 * u64(_SLOT_MULT)),
        mod,
    )
    state0, inc = _pcg32_seed(initstate, initseq, mod)
    delta = bounce_u64 + u64(int(offset))
    state_k = _pcg32_advance(state0, delta, inc, mod, max_bits=max_bits)
    return _pcg32_output(state_k, mod)


def pcg32_uniform(
    seed: int,
    ray_id: Any,
    bounce: Any,
    event_slot: int,
    mod: Any,
    offset: int = 0,
    max_bits: int = 64,
) -> Any:
    """Draw one PCG32-derived uniform float in ``[0, 1)`` per key.

    Args:
        seed: Trace-level RNG seed.
        ray_id: Per-ray integer identifiers.
        bounce: Per-ray bounce count.
        event_slot: Event slot integer.
        mod: Active Dr.Jit backend module.
        offset: Extra step offset added to ``bounce``.
        max_bits: Maximum bit width of ``bounce + offset`` (default 64).

    Returns:
        ``mod.Float`` array in ``[0, 1)``.
    """
    bits = pcg32_uint32(
        seed, ray_id, bounce, event_slot, mod, offset=offset, max_bits=max_bits
    )
    return mod.Float(bits) * _INV_TWO_POW_32
