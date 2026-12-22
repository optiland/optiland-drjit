"""Precision, caching and integration defects that parity tests can miss."""

from __future__ import annotations

from contextlib import contextmanager
from unittest.mock import patch

import drjit as dr
import numpy as np
import optiland.backend as be
import pytest
import torch
from optiland.coordinate_system import CoordinateSystem
from optiland.materials import IdealMaterial
from optiland.nonsequential import (
    CollimatedSourceConfig,
    FarFieldDetectorConfig,
    HarveyShackBSDF,
    IrradianceDetectorConfig,
    LambertianBSDF,
    LensConfig,
    NSQMaterial,
    NSQScene,
    ReflectiveComponent,
    SpectralDetectorConfig,
    Spectrum,
)
from optiland.nonsequential.backends.base import UnsupportedSceneError
from optiland.nonsequential.backends.torch_backend import TorchBackend
from optiland.nonsequential.components.geometry.analytic.plane import PlaneGeometry
from optiland.nonsequential.optim import target_irradiance_loss

from optiland_drjit import DrJitBackend
from optiland_drjit.device import load_module
from optiland_drjit.primitives import PRIMITIVES

VARIANTS = ["llvm", pytest.param("cuda", marks=pytest.mark.gpu)]


@pytest.fixture(params=VARIANTS)
def variant(request) -> str:
    """Each Dr.Jit target that this host has."""
    jit = {"llvm": dr.JitBackend.LLVM, "cuda": dr.JitBackend.CUDA}[request.param]
    if not dr.has_backend(jit):
        pytest.skip(f"{request.param} is unavailable")
    return request.param


@contextmanager
def _torch_mode(*, grad: bool):
    previous = be.get_backend()
    be.set_backend("torch")
    device, precision = be.get_device(), be.get_precision()
    requires_grad = be.grad_mode.requires_grad
    be.set_device("cpu")
    be.set_precision("float64")
    be.grad_mode.requires_grad = grad
    try:
        yield
    finally:
        be.grad_mode.requires_grad = requires_grad
        be.set_precision("float64" if "64" in str(precision) else "float32")
        be.set_device(device)
        be.set_backend(previous)


def _source(scene: NSQScene, z: float, radius: float) -> None:
    config = CollimatedSourceConfig(
        spectrum=Spectrum.monochromatic(0.55), total_flux=1.0, aperture_radius=radius
    )
    scene.add_source("S", CoordinateSystem(z=z), config)


def _detector(scene: NSQScene, z: float, size: float, **options) -> None:
    config = IrradianceDetectorConfig(
        width=size, height=size, num_pixels_x=16, num_pixels_y=16, **options
    )
    scene.add_detector("D", CoordinateSystem(z=z), config)


def _lens_scene(radius=6.0, **detector_options) -> NSQScene:
    """A strongly curved plano-convex lens in front of a large detector."""
    scene = NSQScene()
    _source(scene, -10.0, 4.0)
    lens = LensConfig(
        r1=6.0,
        r2=np.inf,
        thickness=4.0,
        material=NSQMaterial(optiland_material=IdealMaterial(n=1.8)),
        front_aperture_radius=5.0,
        back_aperture_radius=5.0,
    )
    scene.add_lens("L", CoordinateSystem(z=0.0), lens)
    scene.surfaces[0].geometry.radius = radius
    _detector(scene, 6.0, 60.0, **detector_options)
    return scene


def _cavity_scene() -> NSQScene:
    """Two facing mirrors that each absorb 5 %."""
    scene = NSQScene()
    _source(scene, 0.0, 2.0)
    for name, z in (("A", 5.0), ("B", -5.0)):
        mirror = ReflectiveComponent(
            CoordinateSystem(z=z), PlaneGeometry(), reflectance=0.95, name=name
        )
        scene.add_component(name, mirror)
    _detector(scene, 4.0, 1.0)
    return scene


@pytest.mark.parametrize("z", [-100.0, -5000.0])
def test_distant_source_hits_are_accurate_to_a_few_ulps(variant: str, z: float) -> None:
    """The quadratic must not cancel when a ray starts far from the surface."""
    mod = load_module(variant)
    radius, n = 50.0, 20_000
    rng = np.random.default_rng(0)
    d = np.stack([*rng.uniform(-8.0, 8.0, (2, n)), np.full(n, -z)])
    d = (d / np.linalg.norm(d, axis=0)).astype(np.float32)
    dx, dy, dz = d.astype(np.float64)

    a = dx**2 + dy**2 + dz**2
    b = (z - radius) * dz
    c = z**2 - 2.0 * radius * z
    expected = c / (-b + np.sqrt(b**2 - a * c))

    params = {"radius": radius, "conic": 0.0, "aperture_radius": 20.0}
    hit = PRIMITIVES["conic"](params, mod).intersect(
        mod.Array3f(0.0, 0.0, z), mod.Array3f(d), mod.Float(1e-3)
    )
    assert np.asarray(hit.valid).all()
    error = np.abs(np.asarray(hit.t, dtype=np.float64) - expected).max()
    assert error <= 4.0 * np.spacing(np.float32(-z))


def test_detected_flux_does_not_depend_on_scene_position(variant: str) -> None:
    """A ray must not hit the surface that it has just reached a second time.

    Near the global origin a hit point has small coordinates, but its error is
    that of the long segment before it.
    """

    def detected(shift: float) -> float:
        scene = NSQScene()
        _source(scene, shift - 60.0, 4.0)
        lens = LensConfig(
            r1=20.0,
            r2=-20.0,
            thickness=4.0,
            material=NSQMaterial(optiland_material=IdealMaterial(n=1.5)),
            front_aperture_radius=6.0,
            back_aperture_radius=6.0,
        )
        scene.add_lens("L", CoordinateSystem(z=shift), lens)
        _detector(scene, shift + 10.0, 20.0)
        result = scene.trace(num_rays=200_000, seed=3, backend=DrJitBackend(variant))
        return result.total_flux_detected

    # Same rays, so only a few may differ, by rounding at an aperture edge.
    assert detected(0.0) == pytest.approx(detected(37.0), abs=5e-5)


@pytest.mark.parametrize(
    "scene",
    [lambda: _lens_scene(splat="gaussian", splat_sigma=0.6), _cavity_scene],
    ids=["gaussian_splat", "lossy_mirrors"],
)
def test_ledger_closes_in_float64(variant: str, scene) -> None:
    """Splat weights and accumulated coating losses are float64 on every target."""
    result = scene().trace(num_rays=100_000, seed=1, backend=DrJitBackend(variant))
    assert result.flux_conservation_error <= 1e-12


def test_new_seed_and_geometry_reuse_the_kernels(variant: str) -> None:
    """Parameter values are kernel inputs: an optimizer step must not recompile."""

    def step(radius: float, seed: int) -> None:
        with _torch_mode(grad=True):
            leaf = torch.tensor(radius, dtype=torch.float64, requires_grad=True)
            result = _lens_scene(leaf).trace(
                num_rays=2_000, max_depth=4, seed=seed, backend=DrJitBackend(variant)
            )
            result.detectors["D"].total_flux.backward()
            assert leaf.grad is not None

    step(6.0, seed=0)
    with dr.scoped_set_flag(dr.JitFlag.KernelHistory, True):
        dr.kernel_history_clear()
        step(6.5, seed=1)
        kernels = dr.kernel_history([dr.KernelType.JIT])
    assert kernels
    assert all(kernel["cache_hit"] for kernel in kernels)


def test_new_bsdf_and_detector_parameters_reuse_the_kernels(variant: str) -> None:
    """Lobe, scatter fraction and bin parameters are kernel inputs as well."""

    def step(value: float, seed: int) -> None:
        scene = _lens_scene()
        front, back = scene.surfaces[:2]
        front.bsdf = LambertianBSDF(value, transmissive_fraction=0.5 * value)
        back.bsdf = HarveyShackBSDF(1.0, 0.1 * value, 1.0 + value)
        front.scatter_fraction = back.scatter_fraction = 0.9 * value
        pose = CoordinateSystem(x=value, z=7.0, rx=0.1 * value)
        config = FarFieldDetectorConfig(num_theta=9, num_phi=8)
        scene.add_detector("F", pose, config)
        config = SpectralDetectorConfig(
            width=30.0 * value,
            height=20.0,
            num_pixels_x=4,
            num_pixels_y=4,
            wl_max=1.0 + value,
            num_bins=5,
        )
        scene.add_detector("W", pose, config)
        scene.trace(
            num_rays=2_000, max_depth=4, seed=seed, backend=DrJitBackend(variant)
        )

    step(0.6, seed=0)
    with dr.scoped_set_flag(dr.JitFlag.KernelHistory, True):
        dr.kernel_history_clear()
        step(0.7, seed=1)
        kernels = dr.kernel_history([dr.KernelType.JIT])
    assert kernels
    assert all(kernel["cache_hit"] for kernel in kernels)


def test_fresnel_weight_reaches_the_gradient(variant: str) -> None:
    """Transmission depends on the radius even when the sampled weight is 1."""

    def gradient(backend) -> float:
        leaf = torch.tensor(6.0, dtype=torch.float64, requires_grad=True)
        result = _lens_scene(leaf).trace(
            num_rays=40_000, max_depth=6, seed=0, backend=backend
        )
        result.detectors["D"].total_flux.backward()
        return float(leaf.grad)

    with _torch_mode(grad=True):
        expected = gradient(TorchBackend())
        assert expected > 1e-3
        assert gradient(DrJitBackend(variant)) == pytest.approx(expected, rel=0.02)


def test_torch_mode_without_gradients_returns_tensors(variant: str) -> None:
    """Core losses take the active array type, with or without gradients."""
    with _torch_mode(grad=False):
        result = _lens_scene().trace(
            num_rays=1_000, seed=0, backend=DrJitBackend(variant)
        )
        image = result.detectors["D"].data
        assert isinstance(image, torch.Tensor)
        assert not image.requires_grad
        loss = target_irradiance_loss(result, "D", np.ones((16, 16)))
        assert torch.isfinite(loss)


def test_unsupported_gradient_is_an_error_not_a_zero(variant: str) -> None:
    """A tensor that the backend cannot differentiate is reported by path."""
    with _torch_mode(grad=True):
        scene = _lens_scene()
        scene.surfaces[0].geometry.aperture_radius = torch.tensor(
            5.0, dtype=torch.float64, requires_grad=True
        )
        with pytest.raises(UnsupportedSceneError, match="aperture_radius"):
            scene.trace(num_rays=100, seed=0, backend=DrJitBackend(variant))


def test_auto_falls_back_without_any_drjit_target() -> None:
    """Installing the plugin must not break hosts with neither CUDA nor LLVM."""
    with patch.object(dr, "has_backend", return_value=False):
        result = _lens_scene().trace(num_rays=100, seed=0, backend="auto")
    assert "NumpyBackend" in result.diagnostics.engine


def test_escaping_rays_read_no_table_out_of_bounds(variant: str, capfd) -> None:
    """A ray that hits nothing has no bounce to draw for.

    The draw was made at step -1. CUDA then read outside the random number table,
    which ended the process on some scenes. Only the debug mode reports it.
    """
    glass = LensConfig(
        r1=40.0,
        r2=-40.0,
        thickness=5.0,
        material=NSQMaterial(optiland_material=IdealMaterial(n=1.5)),
        front_aperture_radius=2.0,
    )
    scene = NSQScene()
    _source(scene, -10.0, 8.0)
    scene.add_lens("L", CoordinateSystem(), glass)
    _detector(scene, 20.0, 4.0)
    with dr.scoped_set_flag(dr.JitFlag.Debug, True):
        result = scene.trace(num_rays=2_000, seed=1, backend=DrJitBackend(variant))
    assert result.num_rays_escaped > 0
    captured = capfd.readouterr()
    assert "out-of-bounds" not in captured.out + captured.err
