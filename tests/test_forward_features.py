"""Targeted parity tests for P2a primitives, tables, sources, and splat modes."""

from __future__ import annotations

import drjit as dr
import numpy as np
import pytest
from optiland.coatings import SimpleCoating
from optiland.coordinate_system import CoordinateSystem
from optiland.materials import IdealMaterial
from optiland.nonsequential import (
    VACUUM,
    CollimatedSourceConfig,
    ExtendedSourceConfig,
    IrradianceDetectorConfig,
    NSQMaterial,
    NSQScene,
    PointSourceConfig,
    ReflectiveComponent,
    RefractiveComponent,
    Spectrum,
)
from optiland.nonsequential.backends.numpy_backend import NumpyBackend
from optiland.nonsequential.components.absorbing import AbsorbingComponent
from optiland.nonsequential.components.geometry.analytic.annulus import (
    AnnularPlaneGeometry,
)
from optiland.nonsequential.components.geometry.analytic.plane import PlaneGeometry
from optiland.nonsequential.components.geometry.analytic.sphere import SphereGeometry
from optiland.nonsequential.ir.scene_ir import SamplingPolicy
from optiland.nonsequential.testing import compare_results

from optiland_drjit import DrJitBackend


def _assert_parity(scene: NSQScene, *, num_rays: int = 100_000, max_depth: int = 16):
    ref = scene.trace(
        num_rays=num_rays, max_depth=max_depth, seed=42, backend=NumpyBackend(seed=42)
    )
    test = scene.trace(
        num_rays=num_rays,
        max_depth=max_depth,
        seed=42,
        backend=DrJitBackend("llvm", seed=42),
    )
    report = compare_results(ref, test)
    assert report.passed, f"Parity failed: {report.failures}"
    assert test.flux_conservation_error <= 1e-9


def _require_llvm() -> None:
    if not dr.has_backend(dr.JitBackend.LLVM):
        pytest.skip("LLVM backend unavailable (set DRJIT_LIBLLVM_PATH)")


def test_ball_lens_sphere_parity() -> None:
    """SphereGeometry ball lens matches NumPy reference (inward n_geom contract)."""
    _require_llvm()
    scene = NSQScene()
    scene.add_source(
        "S",
        CoordinateSystem(z=-20.0),
        CollimatedSourceConfig(
            spectrum=Spectrum.monochromatic(0.55), total_flux=1.0, aperture_radius=3.0
        ),
    )
    scene.add_component(
        "Ball",
        RefractiveComponent(
            CoordinateSystem(z=0.0),
            SphereGeometry(radius=5.0),
            material_front=VACUUM,
            material_back=NSQMaterial(optiland_material=IdealMaterial(n=1.5)),
            name="Ball",
        ),
    )
    scene.add_detector(
        "D",
        CoordinateSystem(z=15.0),
        IrradianceDetectorConfig(
            width=12.0, height=12.0, num_pixels_x=16, num_pixels_y=16, splat="hard"
        ),
    )
    _assert_parity(scene)


def test_annulus_baffle_parity() -> None:
    """AnnularPlaneGeometry absorbing ring matches NumPy reference."""
    _require_llvm()
    scene = NSQScene()
    scene.add_source(
        "S",
        CoordinateSystem(z=-10.0),
        CollimatedSourceConfig(
            spectrum=Spectrum.monochromatic(0.55), total_flux=1.0, aperture_radius=5.0
        ),
    )
    scene.add_component(
        "Ring",
        AbsorbingComponent(
            CoordinateSystem(z=0.0),
            AnnularPlaneGeometry(inner_radius=2.0, outer_radius=6.0, z_offset=1.0),
            name="Ring",
        ),
    )
    scene.add_detector(
        "D",
        CoordinateSystem(z=10.0),
        IrradianceDetectorConfig(
            width=12.0, height=12.0, num_pixels_x=16, num_pixels_y=16, splat="hard"
        ),
    )
    _assert_parity(scene)


def test_polychromatic_glass_and_coating_parity() -> None:
    """Polychromatic N-BK7 dispersion + SimpleCoating tables match NumPy."""
    _require_llvm()
    spec = Spectrum(
        wavelengths=np.array([0.45, 0.55, 0.65]),
        weights=np.array([0.25, 0.5, 0.25]),
    )
    scene = NSQScene()
    scene.add_source(
        "S",
        CoordinateSystem(z=-10.0),
        CollimatedSourceConfig(spectrum=spec, total_flux=1.0, aperture_radius=3.0),
    )
    scene.add_component(
        "W1",
        RefractiveComponent(
            CoordinateSystem(z=0.0, rx=float(np.radians(20.0))),
            PlaneGeometry(),
            material_front=VACUUM,
            material_back=NSQMaterial.from_glass("N-BK7"),
            coating=SimpleCoating(reflectance=0.05, transmittance=0.90),
            name="W1",
        ),
    )
    scene.add_component(
        "M1",
        ReflectiveComponent(
            CoordinateSystem(z=15.0, rx=float(np.radians(10.0))),
            PlaneGeometry(),
            reflectance=0.85,
            name="M1",
        ),
    )
    scene.add_detector(
        "D",
        CoordinateSystem(z=-15.0),
        IrradianceDetectorConfig(
            width=40.0, height=40.0, num_pixels_x=16, num_pixels_y=16, splat="bilinear"
        ),
    )
    # SimpleCoating(R=0.05, T=0.90) has R + T < 1, so both NumPy and Dr.Jit
    # incur matching Monte Carlo ledger variance on the lossy coating draw.
    ref = scene.trace(
        num_rays=100_000, max_depth=8, seed=42, backend=NumpyBackend(seed=42)
    )
    test = scene.trace(
        num_rays=100_000,
        max_depth=8,
        seed=42,
        backend=DrJitBackend("llvm", seed=42),
    )
    report = compare_results(ref, test)
    assert report.n_exceed == 0
    assert report.chi2_p >= 1e-4
    assert abs(test.flux_conservation_error - ref.flux_conservation_error) < 1e-5


def test_collimated_gaussian_profile_parity() -> None:
    """Truncated Gaussian collimated source matches NumPy reference."""
    _require_llvm()
    scene = NSQScene()
    scene.add_source(
        "S",
        CoordinateSystem(z=-5.0),
        CollimatedSourceConfig(
            spectrum=Spectrum.monochromatic(0.55),
            total_flux=1.0,
            aperture_radius=4.0,
            profile="gaussian",
            gaussian_sigma=1.5,
        ),
    )
    scene.add_detector(
        "D",
        CoordinateSystem(z=10.0),
        IrradianceDetectorConfig(
            width=10.0, height=10.0, num_pixels_x=16, num_pixels_y=16, splat="hard"
        ),
    )
    _assert_parity(scene)


def test_extended_circular_and_gaussian_splat_parity() -> None:
    """Circular extended source + Gaussian splat matches NumPy reference."""
    _require_llvm()
    scene = NSQScene()
    scene.add_source(
        "S",
        CoordinateSystem(z=0.0),
        ExtendedSourceConfig(
            spectrum=Spectrum.monochromatic(0.55),
            total_flux=1.5,
            aperture_radius=0.5,
            half_angle_deg=35.0,
        ),
    )
    scene.add_detector(
        "D",
        CoordinateSystem(z=10.0),
        IrradianceDetectorConfig(
            width=20.0,
            height=20.0,
            num_pixels_x=16,
            num_pixels_y=16,
            splat="gaussian",
            splat_sigma=0.75,
        ),
    )
    _assert_parity(scene)


def test_multi_source_parity() -> None:
    """Multiple sources (Point + Collimated) match NumPy with tight ledger."""
    _require_llvm()
    scene = NSQScene()
    scene.add_source(
        "S1",
        CoordinateSystem(x=-2.0, z=-5.0),
        PointSourceConfig(
            spectrum=Spectrum.monochromatic(0.55), total_flux=1.0, half_angle_deg=30.0
        ),
    )
    scene.add_source(
        "S2",
        CoordinateSystem(x=2.0, z=-5.0),
        CollimatedSourceConfig(
            spectrum=Spectrum.monochromatic(0.55), total_flux=2.0, aperture_radius=1.0
        ),
    )
    scene.add_component(
        "G",
        RefractiveComponent(
            CoordinateSystem(z=0.0),
            PlaneGeometry(),
            material_front=VACUUM,
            material_back=NSQMaterial(optiland_material=IdealMaterial(n=1.5)),
            name="G",
        ),
    )
    scene.add_detector(
        "D",
        CoordinateSystem(z=10.0),
        IrradianceDetectorConfig(
            width=30.0, height=30.0, num_pixels_x=16, num_pixels_y=16, splat="bilinear"
        ),
    )
    _assert_parity(scene, max_depth=4)


def test_reflect_prob_auto_parity() -> None:
    """SamplingPolicy(reflect_prob='auto') matches NumPy statistically."""
    _require_llvm()
    scene = NSQScene()
    scene.sampling_policy = SamplingPolicy(reflect_prob="auto")
    scene.add_source(
        "S",
        CoordinateSystem(z=-5.0),
        CollimatedSourceConfig(
            spectrum=Spectrum.monochromatic(0.55), total_flux=1.0, aperture_radius=2.0
        ),
    )
    scene.add_component(
        "G",
        RefractiveComponent(
            CoordinateSystem(z=0.0),
            PlaneGeometry(),
            material_front=VACUUM,
            material_back=NSQMaterial(optiland_material=IdealMaterial(n=1.5)),
            name="G",
        ),
    )
    scene.add_detector(
        "D",
        CoordinateSystem(z=10.0),
        IrradianceDetectorConfig(
            width=10.0, height=10.0, num_pixels_x=16, num_pixels_y=16, splat="bilinear"
        ),
    )
    ref = scene.trace(
        num_rays=100_000, max_depth=4, seed=42, backend=NumpyBackend(seed=42)
    )
    test = scene.trace(
        num_rays=100_000,
        max_depth=4,
        seed=42,
        backend=DrJitBackend("llvm", seed=42),
    )
    report = compare_results(ref, test)
    assert report.n_exceed == 0
    assert report.chi2_p >= 1e-4
    assert abs(test.flux_conservation_error - ref.flux_conservation_error) < 1e-4
