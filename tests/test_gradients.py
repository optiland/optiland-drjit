"""PRB gradient validation, Torch interop, D-13 rejection, and peak VRAM tests."""

from __future__ import annotations

import dataclasses
import re
from contextlib import contextmanager
from unittest.mock import patch

import drjit as dr
import numpy as np
import optiland.backend as be
import pytest
import torch
from optiland.coordinate_system import CoordinateSystem
from optiland.geometries.bspline_sag import BSplineSagGeometry
from optiland.materials import IdealMaterial
from optiland.nonsequential import (
    VACUUM,
    CollimatedSourceConfig,
    IrradianceDetectorConfig,
    LensConfig,
    NSQMaterial,
    NSQScene,
    PointSourceConfig,
    ReflectiveComponent,
    RefractiveComponent,
    Spectrum,
    SurfaceConfig,
)
from optiland.nonsequential.backends.base import UnsupportedSceneError
from optiland.nonsequential.backends.torch_backend import TorchBackend
from optiland.nonsequential.components.geometry.adapter import SequentialGeometryAdapter
from optiland.nonsequential.components.geometry.analytic.plane import PlaneGeometry
from optiland.nonsequential.ir import lower
from optiland.nonsequential.optim import (
    NSQOptimizationProblem,
    target_irradiance_loss,
)
from optiland.nonsequential.testing import compare_gradients
from optiland.nonsequential.testing.conformance import (
    ConformanceScene,
    GradientParam,
    conformance_scenes,
)

from optiland_drjit import DrJitBackend
from optiland_drjit.backend import trace_scene_ir
from optiland_drjit.kernel import TraceSettings


def _require_llvm() -> None:
    if not dr.has_backend(dr.JitBackend.LLVM):
        pytest.skip("LLVM backend unavailable (set DRJIT_LIBLLVM_PATH)")


def _require_cuda() -> None:
    if not dr.has_backend(dr.JitBackend.CUDA):
        pytest.skip("CUDA backend unavailable")


@contextmanager
def _active_engine_with_drjit(backend):
    """Patch core ``active_engine`` so ``DrJitBackend`` runs under Torch backend."""
    previous = be.get_backend()
    if not isinstance(backend, (TorchBackend, DrJitBackend)):
        be.set_backend("numpy")
        try:
            yield
        finally:
            be.set_backend(previous)
        return

    be.set_backend("torch")
    old_device = be.get_device()
    old_precision = be.get_precision()
    old_grad = be.grad_mode.requires_grad
    be.set_device("cpu")
    be.set_precision("float64")
    be.grad_mode.enable()
    try:
        yield
    finally:
        be.grad_mode.requires_grad = old_grad
        be.set_precision("float64" if "64" in str(old_precision) else "float32")
        be.set_device(old_device)
        be.set_backend(previous)


@contextmanager
def _torch_cpu_f64():
    previous = be.get_backend()
    be.set_backend("torch")
    old_device = be.get_device()
    old_precision = be.get_precision()
    old_grad = be.grad_mode.requires_grad
    be.set_device("cpu")
    be.set_precision("float64")
    be.grad_mode.enable()
    try:
        yield
    finally:
        be.grad_mode.requires_grad = old_grad
        be.set_precision("float64" if "64" in str(old_precision) else "float32")
        be.set_device(old_device)
        be.set_backend(previous)


def _weighted_detector_metric(nx: int = 16, ny: int = 16):
    """Smooth spatial moment metric sensitive to hit positions and flux."""
    xs = np.linspace(-1.0, 1.0, nx)
    ys = np.linspace(-1.0, 1.0, ny)
    gx, gy = np.meshgrid(xs, ys)
    w = (gx**2 + 0.5 * gy**2 + 0.3 * gx + 0.2 * gy + 0.4).ravel()

    def _metric(result):
        det = result.detectors["D"] if "D" in result.detectors else next(
            iter(result.detectors.values())
        )
        data = det.data
        if isinstance(data, torch.Tensor):
            wt = torch.tensor(w, dtype=data.dtype, device=data.device)
            return torch.sum(data * wt)
        return float(np.sum(np.asarray(data, dtype=np.float64) * w))

    return _metric


def _conic_lens_scene(splat: str = "bilinear") -> NSQScene:
    scene = NSQScene()
    scene.add_source(
        "S",
        CoordinateSystem(z=-10.0),
        CollimatedSourceConfig(
            spectrum=Spectrum.monochromatic(0.55),
            total_flux=1.0,
            aperture_radius=3.5,
        ),
    )
    scene.add_lens(
        "L",
        CoordinateSystem(z=0.0),
        LensConfig(
            r1=25.0,
            r2=-30.0,
            thickness=5.0,
            material=NSQMaterial(optiland_material=IdealMaterial(n=1.5)),
            front_aperture_radius=5.0,
            back_aperture_radius=5.0,
        ),
    )
    scene.surfaces[0].geometry.conic = -0.4
    scene.add_detector(
        "D",
        CoordinateSystem(z=15.0),
        IrradianceDetectorConfig(
            width=12.0,
            height=12.0,
            num_pixels_x=16,
            num_pixels_y=16,
            splat=splat,
            splat_sigma=0.6,
        ),
    )
    return scene


def _bspline_lens_scene(
    splat: str = "bilinear",
    *,
    nx_c: int = 6,
    ny_c: int = 6,
    nx_d: int = 16,
    ny_d: int = 16,
    coeffs: np.ndarray | torch.Tensor | None = None,
    back_r: float = -30.0,
) -> NSQScene:
    if coeffs is None:
        xs = np.linspace(-1.0, 1.0, nx_c)
        ys = np.linspace(-1.0, 1.0, ny_c)
        gx, gy = np.meshgrid(xs, ys)
        coeffs = 0.08 * (
            np.sin(np.pi * gx) * np.cos(0.5 * np.pi * gy) + 0.3 * gx * gy
        )
    geom = BSplineSagGeometry(
        CoordinateSystem(),
        radius=back_r,
        domain=(-6.0, 6.0, -6.0, 6.0),
        coefficients=coeffs,
        conic=0.0,
        aperture_radius=5.0,
    )
    scene = NSQScene()
    scene.add_source(
        "S",
        CoordinateSystem(z=-10.0),
        CollimatedSourceConfig(
            spectrum=Spectrum.monochromatic(0.55),
            total_flux=1.0,
            aperture_radius=3.5,
        ),
    )
    scene.add_lens(
        "L",
        CoordinateSystem(z=0.0),
        LensConfig(
            r1=np.inf,
            r2=back_r,
            thickness=5.0,
            material=NSQMaterial(optiland_material=IdealMaterial(n=1.5)),
            front_aperture_radius=5.0,
            back_aperture_radius=5.0,
            back=SurfaceConfig(geometry=geom),
        ),
    )
    scene.add_detector(
        "D",
        CoordinateSystem(z=15.0),
        IrradianceDetectorConfig(
            width=12.0,
            height=12.0,
            num_pixels_x=nx_d,
            num_pixels_y=ny_d,
            splat=splat,
            splat_sigma=0.6,
        ),
    )
    return scene


def _flux_scene(source_kind: str = "collimated") -> NSQScene:
    scene = NSQScene()
    if source_kind == "point":
        cfg = PointSourceConfig(
            spectrum=Spectrum.monochromatic(0.55),
            total_flux=2.5,
            half_angle_deg=15.0,
        )
    else:
        cfg = CollimatedSourceConfig(
            spectrum=Spectrum.monochromatic(0.55),
            total_flux=2.5,
            aperture_radius=3.0,
        )
    scene.add_source("S", CoordinateSystem(z=-5.0), cfg)
    scene.add_detector(
        "D",
        CoordinateSystem(z=10.0),
        IrradianceDetectorConfig(
            width=12.0,
            height=12.0,
            num_pixels_x=16,
            num_pixels_y=16,
            splat="bilinear",
        ),
    )
    return scene


def _run_compare_gradients(variant: str, scene_spec: ConformanceScene) -> None:
    with patch(
        "optiland.nonsequential.testing.gradients.active_engine",
        _active_engine_with_drjit,
    ):
        report = compare_gradients(
            TorchBackend(),
            DrJitBackend(variant=variant),
            scene_spec,
            num_batches=4,
        )
    assert report.passed, (
        f"Gradient comparison failed ({variant}, {scene_spec.name}): "
        f"{report.failures} | {report.parameters}"
    )


def _conic_radius_param() -> GradientParam:
    def get(s: NSQScene) -> float:
        return float(s.surfaces[0].geometry.radius)

    def set_(s: NSQScene, v) -> None:
        s.surfaces[0].geometry.radius = v

    return GradientParam("r1", get, set_, step=0.2)


def _conic_k_param() -> GradientParam:
    def get(s: NSQScene) -> float:
        return float(s.surfaces[0].geometry.conic)

    def set_(s: NSQScene, v) -> None:
        s.surfaces[0].geometry.conic = v

    return GradientParam("k1", get, set_, step=0.05)


def _bspline_single_coeff_param(iy: int = 2, ix: int = 3) -> GradientParam:
    def get(s: NSQScene) -> float:
        c = s.surfaces[1].geometry.geometry.coefficients
        return float(c[iy, ix].detach().cpu().item() if torch.is_tensor(c) else c[iy, ix])

    def set_(s: NSQScene, v) -> None:
        geom = s.surfaces[1].geometry.geometry
        if isinstance(v, torch.Tensor):
            base = (
                geom.coefficients.detach().clone()
                if torch.is_tensor(geom.coefficients)
                else torch.tensor(geom.coefficients, dtype=v.dtype)
            )
            # Construct a differentiable grid carrying leaf v at (iy, ix).
            grid = base.clone()
            mask = torch.zeros_like(grid)
            mask[iy, ix] = 1.0
            geom.coefficients = grid * (1.0 - mask) + v * mask
        else:
            arr = np.array(
                geom.coefficients.detach().cpu().numpy()
                if torch.is_tensor(geom.coefficients)
                else geom.coefficients,
                dtype=np.float64,
                copy=True,
            )
            arr[iy, ix] = float(v)
            geom.coefficients = (
                torch.tensor(arr, dtype=torch.float64)
                if be.get_backend() == "torch"
                else arr
            )

    return GradientParam(f"coeff_{iy}_{ix}", get, set_, step=0.005)


def _source_flux_param() -> GradientParam:
    def get(s: NSQScene) -> float:
        return float(s.sources[0].total_flux)

    def set_(s: NSQScene, v) -> None:
        s.sources[0].total_flux = v

    return GradientParam("total_flux", get, set_, step=0.1)


@pytest.mark.parametrize("splat", ["bilinear", "gaussian"])
def test_conic_gradients_vs_torch_llvm(splat: str) -> None:
    """Conic radius and k gradients match TorchBackend via compare_gradients."""
    _require_llvm()
    spec = ConformanceScene(
        f"conic_{splat}",
        lambda: _conic_lens_scene(splat),
        num_rays=10_000,
        seed=3001,
        level="gradient",
        max_depth=4,
        params=(_conic_radius_param(), _conic_k_param()),
        metric=_weighted_detector_metric(16, 16),
    )
    _run_compare_gradients("llvm", spec)


@pytest.mark.parametrize("splat", ["bilinear", "gaussian"])
def test_bspline_sag_gradients_vs_torch_llvm(splat: str) -> None:
    """bspline_sag coefficient gradient matches TorchBackend on LLVM."""
    _require_llvm()
    spec = ConformanceScene(
        f"bspline_{splat}",
        lambda: _bspline_lens_scene(splat),
        num_rays=10_000,
        seed=3010,
        level="gradient",
        max_depth=4,
        params=(_bspline_single_coeff_param(2, 3),),
        metric=_weighted_detector_metric(16, 16),
    )
    _run_compare_gradients("llvm", spec)


@pytest.mark.parametrize("source_kind", ["collimated", "point"])
def test_source_flux_gradient_vs_torch_llvm(source_kind: str) -> None:
    """Source total_flux gradient matches TorchBackend on LLVM."""
    _require_llvm()
    spec = ConformanceScene(
        f"flux_{source_kind}",
        lambda: _flux_scene(source_kind),
        num_rays=5_000,
        seed=3020,
        level="gradient",
        max_depth=2,
        params=(_source_flux_param(),),
        metric=lambda r: r.detectors["D"].total_flux,
    )
    _run_compare_gradients("llvm", spec)


def _run_scatter_conformance(variant: str) -> None:
    """Both scatter_fraction scenes of the conformance kit."""
    specs = [s for s in conformance_scenes() if s.name.startswith("gradient_scatter")]
    assert len(specs) == 2
    for spec in specs:
        _run_compare_gradients(variant, spec)


def test_scatter_fraction_conformance_llvm() -> None:
    """scatter_fraction gradients pass the conformance kit on LLVM."""
    _require_llvm()
    _run_scatter_conformance("llvm")


@pytest.mark.gpu
def test_scatter_fraction_conformance_cuda() -> None:
    """scatter_fraction gradients pass the conformance kit on CUDA."""
    _require_cuda()
    _run_scatter_conformance("cuda")


def _check_bspline_grid_vs_crn_fd(variant: str) -> None:
    """Verify full 2D bspline_sag coefficient grid gradient against CRN FD."""
    with _torch_cpu_f64():
        nx_c, ny_c = 5, 5
        xs = np.linspace(-1.0, 1.0, nx_c)
        ys = np.linspace(-1.0, 1.0, ny_c)
        gx, gy = np.meshgrid(xs, ys)
        c0 = 0.06 * (np.sin(np.pi * gx) * np.cos(0.5 * np.pi * gy) + 0.2 * gx * gy)
        c_leaf = torch.tensor(c0, dtype=torch.float64, requires_grad=True)

        scene = _bspline_lens_scene(
            "gaussian", nx_c=nx_c, ny_c=ny_c, coeffs=c_leaf
        )
        res = scene.trace(
            num_rays=16_000,
            max_depth=4,
            seed=42,
            backend=DrJitBackend(variant=variant),
        )
        metric_fn = _weighted_detector_metric(16, 16)
        loss = metric_fn(res)
        assert isinstance(loss, torch.Tensor) and loss.requires_grad
        loss.backward()
        grad_a = c_leaf.grad.detach().cpu().numpy()

        h = 2e-3
        # Check a representative interior + edge subset across the 5x5 grid.
        check_indices = [(1, 1), (1, 2), (2, 2), (2, 3), (3, 1), (3, 3)]
        for iy, ix in check_indices:
            vals = []
            for sign in (+1.0, -1.0):
                cp = c0.copy()
                cp[iy, ix] += sign * h
                sp = _bspline_lens_scene(
                    "gaussian", nx_c=nx_c, ny_c=ny_c, coeffs=cp
                )
                rp = sp.trace(
                    num_rays=16_000,
                    max_depth=4,
                    seed=42,
                    backend=DrJitBackend(variant=variant),
                )
                vals.append(float(metric_fn(rp)))
            g_fd = (vals[0] - vals[1]) / (2.0 * h)
            np.testing.assert_allclose(
                grad_a[iy, ix], g_fd, rtol=5e-2, atol=5e-3
            )


def test_bspline_grid_vs_crn_fd_llvm() -> None:
    """Full B-spline coefficient grid gradients match CRN FD on LLVM."""
    _require_llvm()
    _check_bspline_grid_vs_crn_fd("llvm")


def _rotation_y(deg: float) -> np.ndarray:
    th = np.radians(deg)
    c, s = np.cos(th), np.sin(th)
    m = np.eye(4, dtype=np.float64)
    m[0, 0], m[0, 2] = c, s
    m[2, 0], m[2, 2] = -s, c
    return m


def _check_to_world_vs_crn_fd(variant: str) -> None:
    """Verify primitive, emitter, and detector to_world gradients vs CRN FD."""
    scene = NSQScene()
    scene.add_source(
        "S",
        CoordinateSystem(z=-10.0),
        CollimatedSourceConfig(
            spectrum=Spectrum.monochromatic(0.55),
            total_flux=1.0,
            aperture_radius=2.5,
        ),
    )
    scene.add_component(
        "M",
        ReflectiveComponent(
            CoordinateSystem(z=0.0, ry=np.radians(20.0)),
            PlaneGeometry(),
            reflectance=1.0,
            name="M",
        ),
    )
    scene.add_detector(
        "D",
        CoordinateSystem(x=5.0, z=-5.0, ry=np.radians(-90.0)),
        IrradianceDetectorConfig(
            width=16.0,
            height=16.0,
            num_pixels_x=16,
            num_pixels_y=16,
            splat="bilinear",
        ),
    )
    base_ir = lower(scene, strict=False, tables=True)
    metric_fn = _weighted_detector_metric(16, 16)

    def _eval_with_tf(kind: str, mat_np: np.ndarray, *, grad: bool):
        if grad:
            t_mat = torch.tensor(mat_np, dtype=torch.float64, requires_grad=True)
        else:
            t_mat = mat_np
        if kind == "prim":
            p0 = dataclasses.replace(base_ir.primitives[0], to_world=t_mat)
            ir = dataclasses.replace(base_ir, primitives=(p0,))
        elif kind == "em":
            e0 = dataclasses.replace(base_ir.emitters[0], to_world=t_mat)
            ir = dataclasses.replace(base_ir, emitters=(e0,))
        else:
            s0 = dataclasses.replace(base_ir.sensors[0], to_world=t_mat)
            ir = dataclasses.replace(base_ir, sensors=(s0,))
        res = trace_scene_ir(
            ir,
            TraceSettings(num_rays=8_000, max_depth=4, min_flux_fraction=1e-6, seed=99),
            variant,
        )
        loss = metric_fn(res)
        if grad:
            loss.backward()
            return t_mat.grad.detach().cpu().numpy()
        return float(loss)

    h = 1e-2
    for kind, base_m, entry in [
        ("prim", base_ir.primitives[0].to_world, (0, 2)),
        ("em", base_ir.emitters[0].to_world, (0, 3)),
        ("sensor", base_ir.sensors[0].to_world, (2, 3)),
    ]:
        g_mat = _eval_with_tf(kind, base_m, grad=True)
        mp = base_m.copy()
        mm = base_m.copy()
        mp[entry] += h
        mm[entry] -= h
        g_fd = (
            _eval_with_tf(kind, mp, grad=False) - _eval_with_tf(kind, mm, grad=False)
        ) / (2.0 * h)
        np.testing.assert_allclose(g_mat[entry], g_fd, rtol=5e-2, atol=5e-3)


def test_to_world_gradients_vs_crn_fd_llvm() -> None:
    """Primitive, emitter, and detector to_world gradients match CRN FD on LLVM."""
    _require_llvm()
    _check_to_world_vs_crn_fd("llvm")


def test_d13_tabulated_media_and_coatings_rejected_on_trace() -> None:
    """D-13: requires_grad on IR media/coating/mirror tensors raises on trace."""
    from optiland.nonsequential.ir.medium_ir import MediumIR

    _require_llvm()
    with _torch_cpu_f64():
        scene = _flux_scene("collimated")
        ir = lower(scene, strict=False, tables=True)
        t_val = torch.tensor(1.5, dtype=torch.float64, requires_grad=True)
        bad_med = MediumIR(
            id=0,
            name="custom",
            n_model={"kind": "constant", "n": t_val},
            k_model={"kind": "constant", "k": 0.0},
        )
        bad_ir = dataclasses.replace(ir, media=(bad_med,))
        problems = DrJitBackend("llvm").unsupported(bad_ir, requires_grad=True)
        assert any(u.node_path == "media[0]" and "D-13" in u.reason for u in problems)
        # Also verify UnsupportedSceneError is raised when lowering keeps a tensor.
        with pytest.raises(UnsupportedSceneError, match="D-13"):
            DrJitBackend("llvm").trace(
                scene, num_rays=100, max_depth=4, seed=0, ir=bad_ir
            )


def _run_nsq_optimization_problem(variant: str) -> None:
    """Verify C6a NSQOptimizationProblem works unchanged with backend='drjit'."""
    with _torch_cpu_f64():
        res0 = 16
        xs = np.linspace(-1.0, 1.0, res0)
        ys = np.linspace(-1.0, 1.0, res0)
        gx, gy = np.meshgrid(xs, ys)
        target = np.exp(-((gx - 0.15) ** 2 + (gy + 0.1) ** 2) / (2.0 * 0.35**2))

        def build_scene(params, stage):
            n_px = stage.resolution or res0
            geom = BSplineSagGeometry(
                CoordinateSystem(),
                radius=np.inf,
                domain=(-6.0, 6.0, -6.0, 6.0),
                coefficients=params["coeffs"],
                aperture_radius=5.0,
            )
            sc = NSQScene()
            sc.add_source(
                "S",
                CoordinateSystem(z=-10.0),
                CollimatedSourceConfig(
                    spectrum=Spectrum.monochromatic(0.55),
                    total_flux=1.0,
                    aperture_radius=3.5,
                ),
            )
            sc.add_lens(
                "L",
                CoordinateSystem(z=0.0),
                LensConfig(
                    r1=np.inf,
                    r2=np.inf,
                    thickness=5.0,
                    material=NSQMaterial(optiland_material=IdealMaterial(n=1.5)),
                    front_aperture_radius=5.0,
                    back_aperture_radius=5.0,
                    back=SurfaceConfig(geometry=geom),
                ),
            )
            sc.add_detector(
                "D",
                CoordinateSystem(z=15.0),
                IrradianceDetectorConfig(
                    width=12.0,
                    height=12.0,
                    num_pixels_x=n_px,
                    num_pixels_y=n_px,
                    splat="gaussian",
                    splat_sigma=0.6,
                ),
            )
            return sc

        prob = NSQOptimizationProblem(
            build_scene,
            params={"coeffs": np.zeros((5, 5), dtype=np.float64)},
            loss_fn=lambda r: target_irradiance_loss(
                r, "D", target, metric="mse", normalize=True
            ),
            backend="drjit",
            num_rays=4_000,
            resolution=res0,
            seed=123,
            ray_schedule={2: {"refine": ["coeffs"]}},
        )
        # Pin the requested concrete variant via backend instance.
        prob.backend = DrJitBackend(variant=variant)
        history = prob.run(optimizer=torch.optim.Adam, steps=4, lr=0.05)
        assert len(history) == 4
        assert all(np.isfinite(v) for v in history)
        assert prob.params["coeffs"].shape[0] > 5
        assert history[-1] < history[0]


def test_nsq_optimization_problem_llvm() -> None:
    """NSQOptimizationProblem (C6a) runs and reduces loss on DrJit LLVM."""
    _require_llvm()
    _run_nsq_optimization_problem("llvm")


@pytest.mark.gpu
def test_conic_and_bspline_gradients_vs_torch_cuda() -> None:
    """Conic, bspline_sag, and source flux gradients match TorchBackend on CUDA."""
    _require_cuda()
    _run_compare_gradients(
        "cuda",
        ConformanceScene(
            "conic_gaussian_cuda",
            lambda: _conic_lens_scene("gaussian"),
            num_rays=10_000,
            seed=3051,
            level="gradient",
            max_depth=4,
            params=(_conic_radius_param(), _conic_k_param()),
            metric=_weighted_detector_metric(16, 16),
        ),
    )
    _run_compare_gradients(
        "cuda",
        ConformanceScene(
            "bspline_gaussian_cuda",
            lambda: _bspline_lens_scene("gaussian"),
            num_rays=10_000,
            seed=3052,
            level="gradient",
            max_depth=4,
            params=(_bspline_single_coeff_param(2, 3),),
            metric=_weighted_detector_metric(16, 16),
        ),
    )
    _run_compare_gradients(
        "cuda",
        ConformanceScene(
            "flux_collimated_cuda",
            lambda: _flux_scene("collimated"),
            num_rays=5_000,
            seed=3053,
            level="gradient",
            max_depth=2,
            params=(_source_flux_param(),),
            metric=lambda r: r.detectors["D"].total_flux,
        ),
    )


@pytest.mark.gpu
def test_bspline_grid_and_to_world_vs_crn_fd_cuda() -> None:
    """Full B-spline grid and to_world gradients match CRN FD on CUDA."""
    _require_cuda()
    _check_bspline_grid_vs_crn_fd("cuda")
    _check_to_world_vs_crn_fd("cuda")


@pytest.mark.gpu
def test_nsq_optimization_problem_cuda() -> None:
    """NSQOptimizationProblem (C6a) runs and reduces loss on DrJit CUDA."""
    _require_cuda()
    _run_nsq_optimization_problem("cuda")


def _peak_drjit_bytes() -> int:
    """Largest amount of CUDA memory that Dr.Jit has held in this process."""
    match = re.search(
        r"CUDA\s+:.*peak: ([\d.]+) (B|KiB|MiB|GiB)", dr.whos(as_string=True)
    )
    assert match is not None
    unit = {"B": 1, "KiB": 2**10, "MiB": 2**20, "GiB": 2**30}[match[2]]
    return int(float(match[1]) * unit)


@pytest.mark.gpu
def test_peak_vram_1e7_depth16_bspline64_cuda() -> None:
    """1e7 rays at depth 16 through a 64x64 B-spline, with gradients, below 6 GB.

    The bar is spec P4. The peak also covers earlier tests in this process, so
    it can only be overestimated. Thread-local kernel memory, which the driver
    allocates, is covered by the change in total device usage.
    """
    _require_cuda()
    previous = be.get_backend()
    be.set_backend("torch")
    old_device = be.get_device()
    old_precision = be.get_precision()
    old_grad = be.grad_mode.requires_grad
    be.set_device("cuda")
    be.set_precision("float32")
    be.grad_mode.enable()
    try:
        c_leaf = torch.zeros((64, 64), device="cuda", requires_grad=True)
        free_before, _ = torch.cuda.mem_get_info()
        scene = _bspline_lens_scene(
            "gaussian",
            nx_c=64,
            ny_c=64,
            nx_d=256,
            ny_d=256,
            coeffs=c_leaf,
            back_r=np.inf,
        )
        result = scene.trace(
            num_rays=10_000_000,
            max_depth=16,
            seed=7,
            backend=DrJitBackend(variant="cuda"),
        )
        image = result.detectors["D"].data
        torch.sum(image * image).backward()
        dr.sync_thread()
        free_after, _ = torch.cuda.mem_get_info()
        peak = _peak_drjit_bytes() + torch.cuda.max_memory_allocated()
        peak = max(peak, free_before - free_after)

        assert torch.isfinite(c_leaf.grad).all()
        assert torch.any(c_leaf.grad != 0.0)
        assert peak < 6 * 2**30
    finally:
        be.grad_mode.requires_grad = old_grad
        be.set_precision("float64" if "64" in str(old_precision) else "float32")
        be.set_device(old_device)
        be.set_backend(previous)
