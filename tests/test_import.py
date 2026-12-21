"""Smoke tests for optiland-drjit package setup."""

import pytest

from optiland_drjit import DrJitBackend


def test_backend_init_variants() -> None:
    """Verify valid and invalid variant arguments."""
    for variant in ("auto", "cuda", "llvm"):
        backend = DrJitBackend(variant=variant)
        assert backend.variant == variant

    with pytest.raises(ValueError, match="Unsupported variant"):
        DrJitBackend(variant="invalid")  # type: ignore[arg-type]


def test_record_paths_raises_not_implemented() -> None:
    """Verify record_paths raises NotImplementedError until P3."""
    backend = DrJitBackend()
    with pytest.raises(NotImplementedError):
        backend.trace(None, num_rays=10, record_paths=True)  # type: ignore[arg-type]
