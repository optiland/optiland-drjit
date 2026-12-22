"""Spectral and far-field detectors, compared with the NumPy reference."""

from __future__ import annotations

import drjit as dr
import numpy as np
import pytest
from optiland.coordinate_system import CoordinateSystem
from optiland.nonsequential import (
    VACUUM,
    CollimatedSourceConfig,
    HarveyShackBSDF,
    NSQMaterial,
    NSQScene,
    PointSourceConfig,
    RefractiveComponent,
    Spectrum,
)
from optiland.nonsequential.backends.base import UnsupportedSceneError
from optiland.nonsequential.backends.numpy_backend import NumpyBackend
from optiland.nonsequential.components.geometry.analytic.plane import PlaneGeometry
from optiland.nonsequential.detectors.far_field import FarFieldDetector
from optiland.nonsequential.detectors.spectral import SpectralDetector
from optiland.nonsequential.testing import compare_results

from optiland_drjit import DrJitBackend

VARIANTS = ["llvm", pytest.param("cuda", marks=pytest.mark.gpu)]


@pytest.fixture(params=VARIANTS)
def variant(request) -> str:
    """Each Dr.Jit target that this host has."""
    jit = {"llvm": dr.JitBackend.LLVM, "cuda": dr.JitBackend.CUDA}[request.param]
    if not dr.has_backend(jit):
        pytest.skip(f"{request.param} is unavailable")
    return request.param


def _scene(detector, *, half_angle: float = 40.0) -> NSQScene:
    """Polychromatic light through a dispersive, slightly scattering window."""
    scene = NSQScene()
    spectrum = Spectrum(
        wavelengths=np.array([0.35, 0.45, 0.55, 0.65, 0.9]),
        weights=np.array([0.1, 0.2, 0.4, 0.2, 0.1]),
    )
    scene.add_source(
        "S",
        CoordinateSystem(z=-5.0, rx=0.1),
        PointSourceConfig(
            spectrum=spectrum, total_flux=2.0, half_angle_deg=half_angle
        ),
    )
    window = RefractiveComponent(
        CoordinateSystem(z=0.0, ry=0.1),
        PlaneGeometry(),
        material_front=NSQMaterial.from_glass("N-BK7"),
        material_back=VACUUM,
        bsdf=HarveyShackBSDF(1.0, 0.05, 2.0, transmissive_fraction=1.0),
        scatter_fraction=0.3,
    )
    scene.add_component("W", window)
    detector.name = "D"
    scene.detector_registry.add("D", detector)
    return scene


def _compare(scene: NSQScene, variant: str):
    ref = scene.trace(num_rays=100_000, seed=3, backend=NumpyBackend())
    test = scene.trace(num_rays=100_000, seed=3, backend=DrJitBackend(variant))
    report = compare_results(ref, test)
    assert report.passed, report.failures
    assert report.n_lit > 50
    a, b = ref.detectors["D"], test.detectors["D"]
    assert type(a) is type(b)
    assert b.flux.shape == a.flux.shape
    assert np.abs(b.flux - a.flux).sum() < 2e-3 * a.total_flux
    assert b.total_flux == pytest.approx(a.total_flux, rel=1e-3)
    assert b.num_rays_hit == pytest.approx(a.num_rays_hit, rel=1e-3)
    assert b.num_rays_launched == a.num_rays_launched
    ours, core = test.diagnostics.detectors[0], ref.diagnostics.detectors[0]
    assert ours.num_pixels == core.num_pixels
    return a, b


@pytest.mark.parametrize("splat", ["hard", "bilinear", "gaussian"])
@pytest.mark.parametrize("bins", [[0.4, 0.5, 0.6, 0.7], [0.4, 0.42, 0.7], [0.4, 0.7]])
def test_spectral_detector_matches_numpy(variant: str, splat: str, bins: list) -> None:
    """Light outside the edges goes to the first or the last bin."""
    detector = SpectralDetector(
        CoordinateSystem(z=6.0, rx=0.2), 20.0, 16.0, 10, 8, np.array(bins), splat=splat
    )
    a, b = _compare(_scene(detector), variant)
    for name in ("x_coords", "y_coords", "wavelengths"):
        np.testing.assert_allclose(getattr(b, name), getattr(a, name), atol=1e-12)
    np.testing.assert_allclose(b.irradiance.sum(), a.irradiance.sum(), rtol=1e-3)


@pytest.mark.parametrize("side", [-1, 0, 1])
def test_line_next_to_a_bin_edge_stays_in_its_bin(variant: str, side: int) -> None:
    """Edges and lines that differ only in float64 must not trade places."""
    line = 0.6
    edge = line if side == 0 else np.nextafter(line, line + side)
    scene = NSQScene()
    config = CollimatedSourceConfig(
        spectrum=Spectrum.monochromatic(line), total_flux=1.0, aperture_radius=1.0
    )
    scene.add_source("S", CoordinateSystem(z=-5.0), config)
    edges = np.array([0.4, edge, 0.7])
    detector = SpectralDetector(
        CoordinateSystem(z=1.0), 4.0, 4.0, 2, 2, edges, name="D"
    )
    scene.detector_registry.add("D", detector)
    result = scene.trace(num_rays=1_000, seed=0, backend=DrJitBackend(variant))
    flux = result.detectors["D"].flux.sum(axis=(0, 1))
    np.testing.assert_allclose(flux, [1.0, 0.0] if side > 0 else [0.0, 1.0], atol=1e-9)


@pytest.mark.parametrize(
    ("theta_max", "aperture"), [(90.0, 1e6), (30.0, 1e6), (90.0, 4.0)]
)
def test_far_field_detector_matches_numpy(
    variant: str, theta_max: float, aperture: float
) -> None:
    """Range and aperture come from the live detector; the IR has neither."""
    detector = FarFieldDetector(
        CoordinateSystem(z=6.0, rx=0.3, ry=-0.2),
        theta_max,
        18,
        12,
        aperture_radius=aperture,
    )
    a, b = _compare(_scene(detector), variant)
    np.testing.assert_allclose(b.theta, a.theta, atol=1e-10)
    np.testing.assert_allclose(b.phi, a.phi, atol=1e-10)
    lit = a.flux > 0.0
    np.testing.assert_allclose(
        b.intensity[lit] / b.flux[lit].clip(1e-30), a.intensity[lit] / a.flux[lit]
    )


@pytest.mark.parametrize("turned", [False, True])
def test_far_field_tells_the_direction_of_travel(variant: str, turned: bool) -> None:
    """Sources on both sides of the detector share its bins, but not this sum."""
    scene = NSQScene()
    for z, rx, flux in ((-5.0, 0.0, 1.0), (5.0, np.pi, 3.0)):
        config = CollimatedSourceConfig(
            spectrum=Spectrum.monochromatic(0.55), total_flux=flux, aperture_radius=1.0
        )
        scene.add_source(f"S{z}", CoordinateSystem(z=z, rx=rx), config)
    cs = CoordinateSystem(rx=np.pi if turned else 0.0)
    detector = FarFieldDetector(cs, 90.0, 9, 4, name="D")
    scene.detector_registry.add("D", detector)
    for backend in (NumpyBackend(), DrJitBackend(variant)):
        pattern = scene.trace(num_rays=2_000, seed=0, backend=backend).detectors["D"]
        assert pattern.total_flux == pytest.approx(4.0, rel=1e-6)
        assert pattern.backward_flux == pytest.approx(1.0 if turned else 3.0, rel=1e-6)


def test_far_field_detector_does_not_coarsen_the_scene(variant: str) -> None:
    """Its default aperture of 1 km must not enter the float32 hit threshold."""
    detector = FarFieldDetector(CoordinateSystem(z=0.5), 90.0, 90, 36)
    scene = _scene(detector)
    scene.surfaces[0].cs = CoordinateSystem(z=0.4)
    a, _ = _compare(scene, variant)
    assert a.num_rays_hit > 50_000


@pytest.mark.parametrize("angle", [0.003, 0.015, 0.105])
def test_far_field_resolves_small_angles(variant: str, angle: float) -> None:
    """Bins of 0.01 deg need more than `acos` gives in float32."""
    scene = NSQScene()
    config = CollimatedSourceConfig(
        spectrum=Spectrum.monochromatic(0.55), total_flux=1.0, aperture_radius=1.0
    )
    tilt = float(np.radians(angle))
    scene.add_source("S", CoordinateSystem(z=-5.0, rx=tilt, ry=tilt), config)
    detector = FarFieldDetector(CoordinateSystem(z=6.0), 0.2, 20, 4)
    scene.detector_registry.add("D", detector)
    ref = scene.trace(num_rays=1_000, seed=3, backend=NumpyBackend())
    test = scene.trace(num_rays=1_000, seed=3, backend=DrJitBackend(variant))
    np.testing.assert_allclose(
        test.detectors["D"].flux, ref.detectors["D"].flux, atol=1e-9
    )


def test_far_field_without_known_range_is_rejected() -> None:
    """A detector whose range cannot be read must not get default bins."""
    detector = FarFieldDetector(CoordinateSystem(z=6.0), 45.0, 9, 4)
    scene = _scene(detector)
    detector.geometry.aperture_radius = None
    with pytest.raises(UnsupportedSceneError, match="angular range"):
        scene.trace(num_rays=100, seed=0, backend=DrJitBackend("llvm"))
