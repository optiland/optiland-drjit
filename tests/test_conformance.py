"""Run the Optiland NSQ forward conformance kit on LLVM and CUDA."""

from __future__ import annotations

import drjit as dr
import pytest
from optiland.nonsequential.testing import run_conformance

from optiland_drjit import DrJitBackend


def test_conformance_forward_llvm() -> None:
    """DrJitBackend('llvm') passes all forward conformance scenes."""
    if not dr.has_backend(dr.JitBackend.LLVM):
        pytest.skip("LLVM backend unavailable (set DRJIT_LIBLLVM_PATH)")
    report = run_conformance(DrJitBackend("llvm"), "forward")
    assert report.passed, report.summary()


@pytest.mark.gpu
def test_conformance_forward_cuda() -> None:
    """DrJitBackend('cuda') passes all forward conformance scenes."""
    if not dr.has_backend(dr.JitBackend.CUDA):
        pytest.skip("CUDA backend unavailable")
    report = run_conformance(DrJitBackend("cuda"), "forward")
    assert report.passed, report.summary()
