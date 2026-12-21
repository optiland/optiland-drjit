"""Bit-exact PCG32 parity tests against optiland.nonsequential.rng."""

from __future__ import annotations

import drjit as dr
import numpy as np
import pytest
from optiland.nonsequential.rng import EventSlot
from optiland.nonsequential.rng import pcg32_uint32 as np_pcg32_uint32

from optiland_drjit.rng import pcg32_uint32 as dr_pcg32_uint32


def _check_pcg32(variant: str) -> None:
    mod = dr.llvm if variant == "llvm" else dr.cuda
    n = 10_000
    ray_id_np = np.arange(n, dtype=np.int64)
    ray_id_dr = mod.UInt32(ray_id_np)

    for seed in (0, 42, 123456789):
        for bounce_val in (0, 1, 5, 15, 16):
            bounce_np = np.full(n, bounce_val, dtype=np.int64)
            bounce_dr = mod.UInt32(bounce_np)
            max_bits = 0 if bounce_val == 0 else 5
            for slot in (
                EventSlot.SOURCE_U1,
                EventSlot.SOURCE_U2,
                EventSlot.SOURCE_U3,
                EventSlot.SOURCE_U4,
                EventSlot.SOURCE_WAVELENGTH,
                EventSlot.FRESNEL_BRANCH,
                EventSlot.RR,
            ):
                ref = np_pcg32_uint32(seed, ray_id_np, bounce_np, int(slot))
                got = np.asarray(
                    dr_pcg32_uint32(
                        seed,
                        ray_id_dr,
                        bounce_dr,
                        int(slot),
                        mod,
                        max_bits=max_bits,
                    )
                )
                assert np.array_equal(got, ref), (
                    f"Mismatch at variant={variant} seed={seed} "
                    f"bounce={bounce_val} slot={slot}"
                )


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
