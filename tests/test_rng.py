"""Bit-exact PCG32 parity tests against optiland.nonsequential.rng."""

from __future__ import annotations

import drjit as dr
import numpy as np
import pytest
from optiland.nonsequential.rng import EventSlot
from optiland.nonsequential.rng import pcg32_uint32 as np_pcg32_uint32

from optiland_drjit.rng import KeyedRng


def _check_pcg32(variant: str) -> None:
    mod = dr.llvm if variant == "llvm" else dr.cuda
    n = 10_000
    ray_id_np = np.arange(n, dtype=np.int64)
    ray_id_dr = mod.UInt32(ray_id_np)

    steps = (0, 1, 5, 15, 16, 47)
    for seed in (0, 42, 123456789, 2**64 - 1):
        rng = KeyedRng(seed, max(steps) + 1, mod)
        for slot in EventSlot:
            stream = rng.stream(ray_id_dr, slot)
            for step in steps:
                ref = np_pcg32_uint32(seed, ray_id_np, np.full(n, step), int(slot))
                got = np.asarray(rng.bits(stream, mod.UInt32(step)))
                assert np.array_equal(got, ref), (
                    f"Mismatch at variant={variant} seed={seed} step={step} slot={slot}"
                )


def test_uniform_stays_below_one() -> None:
    """Integers that round up to 2**32 in float32 still map below 1."""
    if not dr.has_backend(dr.JitBackend.LLVM):
        pytest.skip("LLVM backend unavailable (set DRJIT_LIBLLVM_PATH)")
    mod = dr.llvm
    rng = KeyedRng(0, 1, mod)
    rng.bits = lambda stream, step: mod.UInt32([0, 2**32 - 1])  # type: ignore[method-assign]
    low, high = np.asarray(rng.uniform(None, None))
    assert low == 0.0
    assert high < 1.0


def test_pcg32_bit_exact_llvm() -> None:
    """Dr.Jit LLVM PCG32 matches NumPy reference bit-for-bit."""
    if not dr.has_backend(dr.JitBackend.LLVM):
        pytest.skip("LLVM backend unavailable (set DRJIT_LIBLLVM_PATH)")
    _check_pcg32("llvm")


@pytest.mark.gpu
def test_pcg32_bit_exact_cuda() -> None:
    """Dr.Jit CUDA PCG32 matches NumPy reference bit-for-bit."""
    if not dr.has_backend(dr.JitBackend.CUDA):
        pytest.skip("CUDA backend unavailable")
    _check_pcg32("cuda")
