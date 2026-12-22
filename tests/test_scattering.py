"""BSDF lobes and scatter gradients, compared with the core engines."""

from __future__ import annotations

from contextlib import contextmanager

import drjit as dr
import numpy as np
import optiland.backend as be
import pytest
import torch
from optiland.coordinate_system import CoordinateSystem
from optiland.materials import IdealMaterial
from optiland.nonsequential import (
    VACUUM,
    CollimatedSourceConfig,
    HarveyShackBSDF,
    IrradianceDetectorConfig,
    LambertianBSDF,
    NSQMaterial,
    NSQScene,
    PointSourceConfig,
    ReflectiveComponent,
    RefractiveComponent,
    Spectrum,
)
from optiland.nonsequential.backends.base import UnsupportedSceneError
from optiland.nonsequential.backends.numpy_backend import NumpyBackend
from optiland.nonsequential.backends.torch_backend import TorchBackend
from optiland.nonsequential.bsdf import SpecularBRDF, TabulatedBSDF
from optiland.nonsequential.components.geometry.analytic.conic import ConicGeometry
from optiland.nonsequential.components.geometry.analytic.plane import (
    FinitePlaneGeometry,
    PlaneGeometry,
)
from optiland.nonsequential.ir.scene_ir import SamplingPolicy
from optiland.nonsequential.testing import compare_results

from optiland_drjit import DrJitBackend

VARIANTS = ["llvm", pytest.param("cuda", marks=pytest.mark.gpu)]
KINDS = ["specular", "lambertian", "harvey_shack", "tabulated"]
MONO = Spectrum.monochromatic(0.55)


@pytest.fixture(params=VARIANTS)
def variant(request) -> str:
    """Each Dr.Jit target that this host has."""
    jit = {"llvm": dr.JitBackend.LLVM, "cuda": dr.JitBackend.CUDA}[request.param]
    if not dr.has_backend(jit):
        pytest.skip(f"{request.param} is unavailable")
    return request.param


@pytest.fixture(scope="module")
def scatter_file(tmp_path_factory) -> str:
    """A table with uneven angles, an empty row region and a loss."""
    path = tmp_path_factory.mktemp("bsdf") / "scatter.csv"
    rows = [
        (ti, ts, (0.1 + 0.002 * ti) * np.exp(-(((ts - ti) / 25.0) ** 2)) + 0.05)
        for ti in (0.0, 20.0, 50.0, 90.0)
        for ts in (0.0, 5.0, 15.0, 30.0, 60.0, 90.0)
    ]
    np.savetxt(path, rows, delimiter=",", header="theta_i,theta_s,bsdf")
    return str(path)


def _bsdf(kind: str, transmissive: float, path: str):
    if kind == "specular":
        return SpecularBRDF()
    if kind == "lambertian":
        return LambertianBSDF(0.8, transmissive_fraction=transmissive)
    if kind == "harvey_shack":
        return HarveyShackBSDF(1.0, 0.05, 2.0, transmissive_fraction=transmissive)
    return TabulatedBSDF(path, transmissive_fraction=transmissive)


def _scene(surface: str, bsdf, fraction, *, curved: bool = False) -> NSQScene:
    """A tilted scattering surface between two detectors, with absorbing glass."""
    scene = NSQScene()
    # Roulette keeps the energy only on average, which would hide a real leak.
    scene.sampling_policy = SamplingPolicy(rr_start_flux=0.0)
    scene.add_source(
        "S",
        CoordinateSystem(z=-5.0),
        PointSourceConfig(spectrum=MONO, total_flux=1.0, half_angle_deg=25.0),
    )
    cs = CoordinateSystem(z=0.0, rx=0.4, ry=0.2)
    shape = (
        ConicGeometry(radius=20.0, conic=-0.5, aperture_radius=8.0)
        if curved
        else PlaneGeometry()
    )
    if surface == "reflective":
        component = ReflectiveComponent(
            cs, shape, reflectance=0.9, bsdf=bsdf, scatter_fraction=fraction
        )
    else:
        glass = NSQMaterial(optiland_material=IdealMaterial(n=1.5, k=1e-6))
        component = RefractiveComponent(
            cs,
            shape,
            material_front=VACUUM,
            material_back=glass,
            bsdf=bsdf,
            scatter_fraction=fraction,
        )
    scene.add_component("X", component)
    for name, z in (("front", -9.0), ("back", 9.0)):
        config = IrradianceDetectorConfig(
            width=60.0, height=60.0, num_pixels_x=12, num_pixels_y=12
        )
        scene.add_detector(name, CoordinateSystem(z=z), config)
    return scene


def _assert_matches_numpy(scene: NSQScene, variant: str, num_rays: int = 60_000):
    """Compare with core statistically, and ray by ray through the shared seed."""
    options = {"num_rays": num_rays, "seed": 11, "min_flux_fraction": 0.0}
    ref = scene.trace(**options, backend=NumpyBackend())
    test = scene.trace(**options, backend=DrJitBackend(variant))
    report = compare_results(ref, test)
    # Core leaks up to 1e-6 of the flux when scatter_fraction is exactly 1.
    failures = [f for f in report.failures if "ledger error of result 0" not in f]
    assert not failures
    assert ref.flux_conservation_error < 1e-5
    assert test.flux_conservation_error <= 1e-9
    # Same random numbers, so far closer than the Monte Carlo error.
    for name, expected in ref.detectors.items():
        moved = np.abs(test.detectors[name].flux - expected.flux).sum()
        assert moved < 1e-3
    for term in ("coating", "bulk_absorbed", "escaped", "lost"):
        name = f"total_flux_{term}"
        assert getattr(test, name) == pytest.approx(getattr(ref, name), abs=1e-3)
    return ref, test


@pytest.mark.parametrize("fraction", [1.0, 0.4])
@pytest.mark.parametrize("transmissive", [0.0, 0.3])
@pytest.mark.parametrize("surface", ["reflective", "refractive"])
@pytest.mark.parametrize("kind", KINDS)
def test_lobes_match_numpy(
    variant: str,
    scatter_file: str,
    kind: str,
    surface: str,
    transmissive: float,
    fraction: float,
) -> None:
    """Every lobe on both surface types, with and without its far side."""
    if kind == "specular" and transmissive:
        pytest.skip("a specular lobe has no far side")
    scene = _scene(surface, _bsdf(kind, transmissive, scatter_file), fraction)
    ref, _ = _assert_matches_numpy(scene, variant)
    assert ref.detectors["front"].num_rays_hit > 1_000


@pytest.mark.parametrize("surface", ["reflective", "refractive"])
@pytest.mark.parametrize("kind", KINDS)
def test_lobes_match_numpy_on_a_curved_surface(
    variant: str, scatter_file: str, kind: str, surface: str
) -> None:
    """The lobe follows the local normal."""
    bsdf = _bsdf(kind, 0.3, scatter_file)
    _assert_matches_numpy(_scene(surface, bsdf, 0.7, curved=True), variant)


def test_repeated_scattering_matches_numpy(variant: str) -> None:
    """A diffuse cavity: grazing rays must not hit their own surface again."""
    scene = NSQScene()
    scene.add_source(
        "S",
        CoordinateSystem(z=1.0),
        CollimatedSourceConfig(spectrum=MONO, total_flux=1.0, aperture_radius=1.0),
    )
    for name, z in (("A", 100.0), ("B", 0.0)):
        mirror = ReflectiveComponent(
            CoordinateSystem(z=z),
            PlaneGeometry(),
            reflectance=1.0,
            bsdf=LambertianBSDF(0.9),
        )
        scene.add_component(name, mirror)
    config = IrradianceDetectorConfig(
        width=100.0, height=100.0, num_pixels_x=8, num_pixels_y=8
    )
    scene.add_detector("D", CoordinateSystem(z=50.0), config)
    _assert_matches_numpy(scene, variant, num_rays=200_000)


@pytest.mark.parametrize("coordinate", [0.0, 300.0])
def test_scattered_rays_leave_their_surface(variant: str, coordinate: float) -> None:
    """A lossless diffuser returns all light on the first bounce."""
    scene = NSQScene()
    scene.add_source(
        "S",
        CoordinateSystem(z=coordinate - 40.0),
        PointSourceConfig(spectrum=MONO, total_flux=1.0, half_angle_deg=20.0),
    )
    mirror = ReflectiveComponent(
        CoordinateSystem(z=coordinate, rx=0.3),
        PlaneGeometry(),
        reflectance=1.0,
        bsdf=LambertianBSDF(1.0),
    )
    scene.add_component("M", mirror)
    # Behind the mirror, where no light must arrive.
    config = IrradianceDetectorConfig(width=1e4, height=1e4)
    scene.add_detector("D", CoordinateSystem(z=coordinate + 50.0, rx=0.3), config)
    result = scene.trace(
        num_rays=1_000_000, max_depth=2, seed=0, backend=DrJitBackend(variant)
    )
    assert result.num_rays_escaped == 1_000_000


def test_missing_scatter_file_is_reported(tmp_path) -> None:
    """The table is read from the path in the IR, so the file must still exist."""
    path = tmp_path / "gone.csv"
    np.savetxt(path, [(i, s, 0.1) for i in (0, 90) for s in (0, 90)], delimiter=",")
    scene = _scene("reflective", TabulatedBSDF(path), 1.0)
    path.unlink()
    with pytest.raises(UnsupportedSceneError, match="gone.csv"):
        scene.trace(num_rays=100, seed=0, backend=DrJitBackend("llvm"))


# Gradients


@contextmanager
def _torch_mode():
    previous = be.get_backend()
    be.set_backend("torch")
    device, precision = be.get_device(), be.get_precision()
    be.set_device("cpu")
    be.set_precision("float64")
    try:
        yield
    finally:
        be.set_precision("float64" if "64" in str(precision) else "float32")
        be.set_device(device)
        be.set_backend(previous)


def _loss(result, name: str):
    """Flux near a point off the axis, fading out long before the edge.

    No engine differentiates light that crosses the edge of a detector.
    """
    image = result.detectors[name]
    x, y = np.meshgrid(image.x_coords, image.y_coords)
    weight = np.exp(-((x - 1.0) ** 2 + y**2) / (2.0 * 3.0**2)).ravel()
    return (image.data * torch.as_tensor(weight, dtype=image.data.dtype)).sum()


def _gradient(build, value: float, detector: str, backend, num_rays: int) -> float:
    leaf = torch.tensor(value, dtype=torch.float64, requires_grad=True)
    result = build(leaf).trace(num_rays=num_rays, seed=5, backend=backend)
    _loss(result, detector).backward()
    return float(leaf.grad)


@pytest.mark.parametrize("surface", ["reflective", "refractive"])
@pytest.mark.parametrize("kind", KINDS[1:])  # Core Torch cannot trace specular.
def test_scatter_fraction_gradient_matches_torch(
    variant: str, scatter_file: str, kind: str, surface: str
) -> None:
    """The weight of the scatter branch is 1 but carries the derivative."""

    def build(fraction) -> NSQScene:
        return _scene(surface, _bsdf(kind, 0.3, scatter_file), fraction)

    with _torch_mode():
        for detector in ("front", "back"):
            expected = _gradient(build, 0.4, detector, TorchBackend(), 20_000)
            actual = _gradient(build, 0.4, detector, DrJitBackend(variant), 20_000)
            assert actual == pytest.approx(expected, rel=5e-3, abs=2e-3)


@pytest.mark.parametrize(
    ("surface", "bsdf"),
    [("reflective", LambertianBSDF(0.5)), ("refractive", SpecularBRDF())],
    ids=["lambertian", "specular"],
)
def test_scatter_fraction_gradient_matches_expected_difference(
    variant: str, surface: str, bsdf
) -> None:
    """Flux is linear in the fraction, so the difference 1 - 0 is the slope."""

    def build(fraction) -> NSQScene:
        return _scene(surface, bsdf, fraction)

    def flux(fraction, seed: int):
        backend = DrJitBackend(variant)
        result = build(fraction).trace(num_rays=400_000, seed=seed, backend=backend)
        return result.detectors["front"].total_flux

    with _torch_mode():
        leaf = torch.tensor(0.5, dtype=torch.float64, requires_grad=True)
        flux(leaf, seed=5).backward()
        expected = float(flux(1.0, seed=6)) - float(flux(0.0, seed=7))
    assert abs(expected) > 0.05
    assert float(leaf.grad) == pytest.approx(expected, rel=0.05)


def _lens_and_diffuser(radius, bsdf, *, own: bool = False) -> NSQScene:
    """A refracting surface that lights a scattering window.

    ``radius`` is that of the first surface, or with ``own`` of the window.
    """
    glass = NSQMaterial(optiland_material=IdealMaterial(n=1.5))
    curved = ConicGeometry(radius=20.0, conic=0.0, aperture_radius=8.0)
    curved.radius = radius
    # Not infinite: core Torch gives NaN when a ray escapes such a scene.
    flat = FinitePlaneGeometry(aperture_radius=30.0)
    first, second = (flat, curved) if own else (curved, flat)
    scene = NSQScene()
    scene.add_source(
        "S",
        CoordinateSystem(x=1.0, z=-10.0),
        CollimatedSourceConfig(spectrum=MONO, total_flux=1.0, aperture_radius=3.0),
    )
    scene.add_component(
        "L", RefractiveComponent(CoordinateSystem(z=0.0), first, VACUUM, glass)
    )
    window = RefractiveComponent(
        CoordinateSystem(z=20.0),
        second,
        glass,
        VACUUM,
        bsdf=bsdf,
        scatter_fraction=0.6,
    )
    scene.add_component("W", window)
    config = IrradianceDetectorConfig(
        width=60.0, height=60.0, num_pixels_x=40, num_pixels_y=40
    )
    scene.add_detector("D", CoordinateSystem(z=24.0), config)
    return scene


@pytest.mark.parametrize(
    ("bsdf", "own"),
    [
        (LambertianBSDF(0.9, transmissive_fraction=0.8), False),
        (SpecularBRDF(), False),
        (SpecularBRDF(), True),
    ],
    ids=["flat_lambertian", "specular", "own_specular"],
)
def test_shape_gradient_through_a_scatterer(variant: str, bsdf, own: bool) -> None:
    """Allowed where the detached lobe does not depend on the shape."""

    def build(radius) -> NSQScene:
        return _lens_and_diffuser(radius, bsdf, own=own)

    def loss(radius: float) -> float:
        result = build(radius).trace(num_rays=100_000, seed=5, backend=backend)
        return float(_loss(result, "D"))

    with _torch_mode():
        backend = DrJitBackend(variant)
        actual = _gradient(build, 20.0, "D", backend, 100_000)
        difference = loss(20.5) - loss(19.5)
        assert abs(difference) > 5e-4
        assert actual == pytest.approx(difference, rel=0.05)
        if not isinstance(bsdf, SpecularBRDF):
            expected = _gradient(build, 20.0, "D", TorchBackend(), 100_000)
            assert actual == pytest.approx(expected, rel=0.01)


@pytest.mark.parametrize(
    ("build", "match"),
    [
        (lambda r: _lens_and_diffuser(r, HarveyShackBSDF(1.0, 0.05, 2.0)), "detached"),
        (lambda r: _lens_and_diffuser(r, LambertianBSDF(), own=True), "detached"),
        (lambda r: _scene("reflective", LambertianBSDF(r / 40.0), 0.5), "reflectance"),
        (lambda r: _scene("reflective", LambertianBSDF(), r / 20.0), "between 0 and 1"),
    ],
    ids=["direction_dependent", "own_normal", "reflectance", "fraction_at_1"],
)
def test_wrong_scatter_gradients_are_rejected(build, match: str) -> None:
    """A gradient that would be biased or zero is an error."""
    with _torch_mode():
        leaf = torch.tensor(20.0, dtype=torch.float64, requires_grad=True)
        with pytest.raises(UnsupportedSceneError, match=match):
            build(leaf).trace(num_rays=100, seed=0, backend=DrJitBackend("llvm"))
