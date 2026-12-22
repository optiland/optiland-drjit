"""IES sources against the NumPy reference engine."""

from __future__ import annotations

import dataclasses

import drjit as dr
import numpy as np
import optiland.backend as be
import pytest
import torch
from optiland.coordinate_system import CoordinateSystem
from optiland.nonsequential import (
    FarFieldDetectorConfig,
    IESSourceConfig,
    IrradianceDetectorConfig,
    NSQScene,
    Spectrum,
)
from optiland.nonsequential.backends.numpy_backend import NumpyBackend
from optiland.nonsequential.backends.torch_backend import TorchBackend
from optiland.nonsequential.ies_format import read_ies, write_ies
from optiland.nonsequential.ir.lower import lower
from optiland.nonsequential.sources.ies import IntensityTable
from optiland.nonsequential.testing import compare_results
from optiland.nonsequential.units import lumens_to_watts

from optiland_drjit import DrJitBackend
from optiland_drjit.device import load_module
from optiland_drjit.ies import AngularTable
from optiland_drjit.parameters import find_unsupported_gradients
from optiland_drjit.scene import coordinate_scale

WHITE = Spectrum(np.array([0.45, 0.55, 0.62]), np.array([1.0, 2.0, 1.5]))
V_ANGLES = np.array([0.0, 5.0, 20.0, 45.0, 70.0, 90.0, 120.0, 180.0])
H_ANGLES = np.array([0.0, 45.0, 90.0, 150.0, 210.0, 300.0, 360.0])


@pytest.fixture(params=["llvm", pytest.param("cuda", marks=pytest.mark.gpu)])
def variant(request) -> str:
    backend = {"llvm": dr.JitBackend.LLVM, "cuda": dr.JitBackend.CUDA}[request.param]
    if not dr.has_backend(backend):
        pytest.skip(f"{request.param} unavailable")
    return request.param


def _write(path, horizontal=H_ANGLES, skew=0.6):
    """Write a distribution without mirror symmetry over the whole sphere."""
    v, h = np.meshgrid(np.radians(V_ANGLES), np.radians(horizontal), indexing="ij")
    candela = 500.0 * (1.2 + np.cos(v)) * (1.0 + skew * np.sin(v) * np.sin(h + 0.4))
    lines = [
        "IESNA:LM-63-2002",
        "TILT=NONE",
        f"1 -1 1 {V_ANGLES.size} {len(horizontal)} 1 2 0 0 0",
        "1 1 0",
        " ".join(map(str, V_ANGLES)),
        " ".join(map(str, horizontal)),
        *(" ".join(map(str, column)) for column in candela.T),
    ]
    path.write_text("\n".join(lines))
    return path


def _scene(
    path, emitter="point", size=None, total_flux=None, splat="hard"
) -> NSQScene:
    """Build a moved and tilted source between two detector planes."""
    scene = NSQScene()
    scene.add_source(
        "S",
        CoordinateSystem(x=1.0, y=-0.5, z=2.0, rx=0.5, ry=-0.3, rz=0.8),
        IESSourceConfig(path, emitter, size, WHITE, total_flux=total_flux),
    )
    for name, z in (("front", 8.0), ("back", -4.0)):
        scene.add_detector(
            name,
            CoordinateSystem(z=z),
            IrradianceDetectorConfig(
                width=24.0, height=24.0, num_pixels_x=24, num_pixels_y=24, splat=splat
            ),
        )
    return scene


@pytest.mark.parametrize(
    ("emitter", "size"), [("point", None), ("disk", 3.0), ("rect", (4.0, 2.0))]
)
@pytest.mark.parametrize("horizontal", [H_ANGLES, [0.0]], ids=["full", "rotational"])
def test_parity_with_numpy(tmp_path, variant, emitter, size, horizontal) -> None:
    """Independent seeds, so the comparison also sees the sampling noise."""
    path = _write(tmp_path / "a.ies", horizontal)
    scene = _scene(path, emitter, size)
    path.unlink()  # The backend may read only the IR.
    ref = scene.trace(num_rays=400_000, seed=1, backend=NumpyBackend())
    test = scene.trace(num_rays=400_000, seed=2, backend=DrJitBackend(variant))
    report = compare_results(ref, test)
    assert report.passed, report.failures
    assert test.flux_conservation_error <= 1e-9
    assert test.total_flux_in == pytest.approx(float(scene.sources[0].total_flux))


def _fine_table() -> IntensityTable:
    """A 1 degree grid with dark sectors and a sharp cutoff, as in real files."""
    theta, phi = np.radians(np.arange(181.0)), np.radians(np.arange(0.0, 361.0, 5.0))
    value = np.cos(theta)[:, None] ** 8 * (1.0 + 0.8 * np.sin(phi))
    value[(theta > 1.0) & (theta < 3.0)] = 0.0
    value[:, 20:30] = 0.0
    return IntensityTable.build(theta, phi, value)[0]


def _coarse_table() -> IntensityTable:
    """One interval over the whole sphere, dark at the first pole."""
    theta, phi = np.array([0.0, np.pi]), np.array([0.0, 2.0 * np.pi])
    return IntensityTable.build(theta, phi, np.array([[0.0, 0.0], [1.0, 1.0]]))[0]


@pytest.mark.parametrize("make", [_fine_table, _coarse_table])
def test_same_uniforms_give_the_same_angles(variant, make) -> None:
    """The float32 inversion follows the float64 one draw by draw."""
    table = make()
    mod = load_module(variant)
    params = {
        f.name: getattr(table, f.name).tolist() for f in dataclasses.fields(table)
    }
    u = np.random.default_rng(0).random((2, 200_000)).astype(np.float32)
    u[0, :3] = 0.0, 2.0**-32, 1.0 - 2.0**-24
    theta, phi = table.sample(*u.astype(np.float64))
    got_theta, got_phi = AngularTable(params, mod).sample(*map(mod.Float, u))
    got_theta, got_phi = np.array(got_theta), np.array(got_phi)
    # The error in the cumulative distribution, not in the angle, is what
    # float32 bounds: the angle is ill defined where there is little light.
    fine = np.linspace(0.0, np.pi, 400_001)
    density = np.interp(fine, table.theta, table.phi_integral[:, -1]) * np.sin(fine)
    cdf = np.concatenate([[0.0], np.cumsum(0.5 * (density[1:] + density[:-1]))])
    cdf /= cdf[-1]
    error = np.interp(got_theta, fine, cdf) - np.interp(theta, fine, cdf)
    assert np.abs(error).max() < 1e-6
    # An azimuth may jump over a dark sector; everything else must agree.
    assert np.mean(np.abs(got_phi - phi) > 1e-3) < 1e-4


def test_new_file_reuses_the_kernels(tmp_path, variant) -> None:
    """Table values are data: a file with the same grid must not recompile."""

    def step(skew: float, size: float, seed: int) -> None:
        path = _write(tmp_path / f"{seed}.ies", skew=skew)
        _scene(path, "disk", size).trace(
            num_rays=2_000, seed=seed, backend=DrJitBackend(variant)
        )

    step(0.6, 3.0, seed=0)
    with dr.scoped_set_flag(dr.JitFlag.KernelHistory, True):
        dr.kernel_history_clear()
        step(-0.3, 2.5, seed=1)
        kernels = dr.kernel_history([dr.KernelType.JIT])
    assert kernels
    assert all(kernel["cache_hit"] for kernel in kernels)


@pytest.mark.parametrize(
    ("emitter", "size", "extent"),
    [("point", None, 0.0), ("disk", 30.0, 15.0), ("rect", (40.0, 20.0), 20.0)],
)
def test_extent_sets_the_coordinate_scale(tmp_path, emitter, size, extent) -> None:
    scene = _scene(_write(tmp_path / "a.ies"), emitter, size)
    ir = lower(scene, tables=True)
    ir = dataclasses.replace(ir, sensors=())
    assert coordinate_scale(ir) == pytest.approx(2.0 + extent)


@pytest.fixture
def torch_mode():
    be.set_backend("torch")
    be.set_precision("float64")
    yield
    be.set_precision("float32")
    be.set_backend("numpy")


def test_flux_gradient_matches_torch(tmp_path, variant, torch_mode) -> None:
    path = _write(tmp_path / "a.ies")

    def gradient(backend) -> tuple[float, float]:
        flux = torch.tensor(2.5, dtype=torch.float64, requires_grad=True)
        result = _scene(path, "disk", 3.0, flux, "bilinear").trace(
            num_rays=100_000, seed=0, backend=backend
        )
        total = result.detectors["front"].total_flux
        total.backward()
        return float(total), float(flux.grad)

    total, grad = gradient(DrJitBackend(variant))
    assert grad == pytest.approx(total / 2.5, rel=1e-6)
    assert (total, grad) == pytest.approx(gradient(TorchBackend()), rel=1e-3)


@pytest.mark.parametrize("name", ["intensity", "theta", "aperture_radius"])
def test_other_gradients_are_errors(tmp_path, name) -> None:
    scene = _scene(_write(tmp_path / "a.ies"), "disk", 3.0)
    ir = lower(scene, tables=True)
    (node,) = ir.emitters
    leaf = torch.tensor(np.asarray(node.params[name]), requires_grad=True)
    node = dataclasses.replace(node, params={**node.params, name: leaf})
    (problem,) = find_unsupported_gradients(dataclasses.replace(ir, emitters=(node,)))
    assert name in problem.node_path


def test_export_round_trip(tmp_path, variant) -> None:
    """A traced file, exported and read again, describes the same light."""
    v = np.radians(np.linspace(0.0, 90.0, 91))
    h = np.radians(np.linspace(0.0, 360.0, 73))
    candela = 500.0 * np.cos(v) * (1.0 + 0.6 * np.sin(v) * np.sin(h[:, None] + 0.4))
    write_ies(tmp_path / "a.ies", np.degrees(v), np.degrees(h), candela.T, {})
    scene = NSQScene()
    config = IESSourceConfig(tmp_path / "a.ies", spectrum=WHITE)
    scene.add_source("S", CoordinateSystem(rx=0.5, ry=-0.3), config)
    axis = be.to_numpy(CoordinateSystem(rx=0.5, ry=-0.3).get_rotation_matrix())[:, 2]
    x, y, z = 5.0 * axis
    scene.add_detector(
        "D",
        CoordinateSystem(x=x, y=y, z=z, rx=0.5, ry=-0.3),
        FarFieldDetectorConfig(num_theta=90, num_phi=72),
    )
    result = scene.trace(num_rays=1_000_000, seed=1, backend=DrJitBackend(variant))
    pattern = result.detectors["D"]
    assert pattern.backward_flux == 0.0
    pattern.to_ies(tmp_path / "b.ies", spectrum_for_photometry=WHITE)
    again = read_ies(tmp_path / "b.ies").candela
    # Noise of one bin. The rows at both ends are extrapolated, not averaged.
    watts_per_ray = scene.sources[0].total_flux / 1_000_000
    lumens_per_ray = watts_per_ray / lumens_to_watts(1.0, WHITE)
    solid_angle = np.sin(v[1:-1]) * np.radians(1.0) * np.radians(5.0)
    expected = candela.T[1:-1]
    z = (again[1:-1] - expected) / np.sqrt(
        expected * lumens_per_ray / solid_angle[:, None]
    )
    assert np.abs(z).max() < 5.0
    assert abs(z.mean()) < 0.05
    # Each value averages the four bins around it.
    assert np.sqrt(np.mean(z**2)) == pytest.approx(0.5, abs=0.1)


def test_far_field_parity(tmp_path, variant) -> None:
    """The angular distribution itself, on a detector turned with the source."""
    path = _write(tmp_path / "a.ies")
    tilt = {"rx": 0.5, "ry": -0.3, "rz": 0.8}
    scene = NSQScene()
    scene.add_source(
        "S",
        CoordinateSystem(x=1.0, y=-0.5, z=2.0, **tilt),
        IESSourceConfig(path, "disk", 3.0, WHITE),
    )
    axis = be.to_numpy(CoordinateSystem(**tilt).get_rotation_matrix())[:, 2]
    x, y, z = np.array([1.0, -0.5, 2.0]) + 5.0 * axis
    scene.add_detector(
        "D",
        CoordinateSystem(x=x, y=y, z=z, **tilt),
        FarFieldDetectorConfig(num_theta=30, num_phi=36),
    )
    ref = scene.trace(num_rays=400_000, seed=1, backend=NumpyBackend())
    test = scene.trace(num_rays=400_000, seed=2, backend=DrJitBackend(variant))
    report = compare_results(ref, test)
    assert report.passed, report.failures
