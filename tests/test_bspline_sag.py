"""Unit and statistical parity tests for P2c ``bspline_sag`` support."""

from __future__ import annotations

import drjit as dr
import numpy as np
import pytest
from optiland.coordinate_system import CoordinateSystem
from optiland.geometries.bspline_sag import BSplineSagGeometry
from optiland.geometries.even_asphere import EvenAsphere
from optiland.materials import IdealMaterial
from optiland.nonsequential import (
    VACUUM,
    CollimatedSourceConfig,
    IrradianceDetectorConfig,
    LensConfig,
    NSQMaterial,
    NSQScene,
    ReflectiveComponent,
    RefractiveComponent,
    Spectrum,
    SurfaceConfig,
)
from optiland.nonsequential.backends.base import UnsupportedSceneError
from optiland.nonsequential.backends.numpy_backend import NumpyBackend
from optiland.nonsequential.components.geometry.adapter import SequentialGeometryAdapter
from optiland.nonsequential.components.geometry.analytic.plane import PlaneGeometry
from optiland.nonsequential.ir import lower
from optiland.nonsequential.testing import compare_results

from optiland_drjit import DrJitBackend
from optiland_drjit.primitives import intersect_bspline_sag


def _require_llvm() -> None:
    if not dr.has_backend(dr.JitBackend.LLVM):
        pytest.skip("LLVM backend unavailable (set DRJIT_LIBLLVM_PATH)")


def _require_cuda() -> None:
    if not dr.has_backend(dr.JitBackend.CUDA):
        pytest.skip("CUDA backend unavailable")


def _get_mod(variant: str):
    if variant == "cuda":
        import drjit.cuda as mod

        return mod
    import drjit.llvm as mod

    return mod


def _assert_parity(
    scene: NSQScene,
    variant: str = "llvm",
    *,
    num_rays: int = 100_000,
    max_depth: int = 16,
    seed: int = 42,
) -> None:
    ref = scene.trace(
        num_rays=num_rays,
        max_depth=max_depth,
        seed=seed,
        backend=NumpyBackend(seed=seed),
    )
    test = scene.trace(
        num_rays=num_rays,
        max_depth=max_depth,
        seed=seed,
        backend=DrJitBackend(variant=variant, seed=seed),
    )
    report = compare_results(ref, test)
    assert report.passed, f"Parity failed ({variant}): {report.failures}"
    assert test.flux_conservation_error <= 1e-9


def _smooth_departure(nx: int = 7, ny: int = 7, amp: float = 0.25) -> np.ndarray:
    """Return a smooth, asymmetric bicubic B-spline departure control net."""
    xs = np.linspace(-1.0, 1.0, nx)
    ys = np.linspace(-1.0, 1.0, ny)
    gx, gy = np.meshgrid(xs, ys)
    return amp * (
        0.6 * np.sin(np.pi * gx) * np.cos(0.5 * np.pi * gy)
        + 0.4 * (gx * gy)
        - 0.25 * (gx**2 + 0.5 * gy**2)
    )


def _caustic_lens_scene(*, biconvex: bool = False) -> NSQScene:
    """Build a freeform lens with a ``BSplineSagGeometry`` back face."""
    ap = 5.0
    domain = (-6.0, 6.0, -6.0, 6.0)
    coeffs = _smooth_departure(nx=7, ny=7, amp=0.2 if not biconvex else 0.15)
    back_r = -30.0 if biconvex else np.inf
    back_k = -0.3 if biconvex else 0.0
    front_r = 25.0 if biconvex else np.inf
    back_geom = BSplineSagGeometry(
        CoordinateSystem(),
        radius=back_r,
        domain=domain,
        coefficients=coeffs,
        conic=back_k,
        aperture_radius=ap,
    )
    scene = NSQScene()
    scene.add_source(
        "S",
        CoordinateSystem(z=-10.0),
        CollimatedSourceConfig(
            spectrum=Spectrum.monochromatic(0.55),
            total_flux=1.0,
            aperture_radius=4.0,
        ),
    )
    scene.add_lens(
        "L",
        CoordinateSystem(z=0.0),
        LensConfig(
            r1=front_r,
            r2=back_r,
            thickness=5.0,
            material=NSQMaterial(optiland_material=IdealMaterial(n=1.5)),
            front_aperture_radius=ap,
            back_aperture_radius=ap,
            back=SurfaceConfig(geometry=back_geom),
        ),
    )
    scene.add_detector(
        "D",
        CoordinateSystem(z=25.0),
        IrradianceDetectorConfig(
            width=16.0,
            height=16.0,
            num_pixels_x=16,
            num_pixels_y=16,
            splat="bilinear",
        ),
    )
    return scene


def _zero_coeff_scene(*, radius: float, conic: float = 0.0) -> NSQScene:
    """Build a single-face scene with zero-coefficient ``BSplineSagGeometry``."""
    ap = 4.0
    geom = BSplineSagGeometry(
        CoordinateSystem(),
        radius=radius,
        domain=(-5.0, 5.0, -5.0, 5.0),
        coefficients=np.zeros((6, 6)),
        conic=conic,
        aperture_radius=ap,
    )
    scene = NSQScene()
    scene.add_source(
        "S",
        CoordinateSystem(z=-10.0),
        CollimatedSourceConfig(
            spectrum=Spectrum.monochromatic(0.55),
            total_flux=1.0,
            aperture_radius=3.0,
        ),
    )
    scene.add_component(
        "F",
        RefractiveComponent(
            CoordinateSystem(z=0.0),
            SequentialGeometryAdapter(geom, aperture_radius=ap),
            material_front=VACUUM,
            material_back=NSQMaterial(optiland_material=IdealMaterial(n=1.5)),
            name="F",
        ),
    )
    scene.add_detector(
        "D",
        CoordinateSystem(z=20.0),
        IrradianceDetectorConfig(
            width=12.0,
            height=12.0,
            num_pixels_x=16,
            num_pixels_y=16,
            splat="hard",
        ),
    )
    return scene


def test_zero_coeff_flat_and_conic_parity_llvm() -> None:
    """Zero-coefficient flat and conic ``bspline_sag`` match NumPy reference."""
    _require_llvm()
    _assert_parity(_zero_coeff_scene(radius=np.inf), "llvm", max_depth=4)
    _assert_parity(_zero_coeff_scene(radius=25.0, conic=-0.5), "llvm", max_depth=4)


def test_caustic_and_biconvex_freeform_parity_llvm() -> None:
    """Flat-front and biconvex ``BSplineSagGeometry`` lenses match NumPy."""
    _require_llvm()
    _assert_parity(_caustic_lens_scene(biconvex=False), "llvm")
    _assert_parity(_caustic_lens_scene(biconvex=True), "llvm")


def test_reverse_and_retro_reflection_parity_llvm() -> None:
    """Both -z source incidence and mirror retro-reflection match NumPy."""
    _require_llvm()
    scene = _caustic_lens_scene(biconvex=False)
    scene.add_component(
        "M",
        ReflectiveComponent(
            CoordinateSystem(z=15.0, rx=float(np.radians(4.0))),
            PlaneGeometry(),
            reflectance=0.9,
            name="M",
        ),
    )
    scene.add_detector(
        "D_ret",
        CoordinateSystem(z=-15.0),
        IrradianceDetectorConfig(
            width=20.0,
            height=20.0,
            num_pixels_x=16,
            num_pixels_y=16,
            splat="bilinear",
        ),
    )
    _assert_parity(scene, "llvm", max_depth=16)

    # Direct -z incidence onto a standalone bspline_sag surface.
    rev = NSQScene()
    geom = BSplineSagGeometry(
        CoordinateSystem(),
        radius=-30.0,
        domain=(-5.0, 5.0, -5.0, 5.0),
        coefficients=_smooth_departure(nx=6, ny=6, amp=0.18),
        aperture_radius=4.0,
    )
    rev.add_source(
        "S_rev",
        CoordinateSystem(z=10.0, ry=np.pi),
        CollimatedSourceConfig(
            spectrum=Spectrum.monochromatic(0.55),
            total_flux=1.0,
            aperture_radius=3.0,
        ),
    )
    rev.add_component(
        "F_rev",
        RefractiveComponent(
            CoordinateSystem(z=0.0),
            SequentialGeometryAdapter(geom, aperture_radius=4.0),
            material_front=VACUUM,
            material_back=NSQMaterial(optiland_material=IdealMaterial(n=1.5)),
            name="F_rev",
        ),
    )
    rev.add_detector(
        "D_rev",
        CoordinateSystem(z=-15.0),
        IrradianceDetectorConfig(
            width=12.0,
            height=12.0,
            num_pixels_x=16,
            num_pixels_y=16,
            splat="bilinear",
        ),
    )
    _assert_parity(rev, "llvm", max_depth=4)


def test_domain_and_aperture_masking_direct() -> None:
    """Out-of-domain and out-of-aperture rays are cleanly rejected."""
    _require_llvm()
    mod = _get_mod("llvm")
    Float = mod.Float

    params_dom = {
        "radius": float("inf"),
        "conic": 0.0,
        "domain": [-2.0, 2.0, -2.0, 2.0],
        "coefficients": np.zeros((5, 5), dtype=np.float32),
        "aperture_radius": 5.0,
    }
    ox = Float([0.0, 1.5, 2.5, -2.2, 0.0])
    oy = Float([0.0, -1.5, 0.0, 0.0, 2.3])
    oz = Float([-5.0] * 5)
    dx = Float([0.0] * 5)
    dy = Float([0.0] * 5)
    dz = Float([1.0] * 5)
    _, _, _, _, _, _, _, hit_dom = intersect_bspline_sag(
        ox, oy, oz, dx, dy, dz, Float(1e-5), params_dom, mod
    )
    np.testing.assert_array_equal(
        np.asarray(hit_dom), np.array([True, True, False, False, False])
    )

    params_ap = {
        "radius": float("inf"),
        "conic": 0.0,
        "domain": [-5.0, 5.0, -5.0, 5.0],
        "coefficients": np.zeros((5, 5), dtype=np.float32),
        "aperture_radius": 2.0,
    }
    ox_ap = Float([0.0, 1.9, 2.1, 0.0, 1.6])
    oy_ap = Float([0.0, 0.0, 0.0, 2.5, 1.6])
    _, _, _, _, _, _, _, hit_ap = intersect_bspline_sag(
        ox_ap, oy_ap, oz, dx, dy, dz, Float(1e-5), params_ap, mod
    )
    np.testing.assert_array_equal(
        np.asarray(hit_ap), np.array([True, True, False, False, False])
    )


def test_sag_newton_strictly_rejected_and_auto_fallback() -> None:
    """``sag_newton`` primitives are rejected by Dr.Jit and fall back in auto mode."""
    scene = NSQScene()
    scene.add_source(
        "S",
        CoordinateSystem(z=-10.0),
        CollimatedSourceConfig(
            spectrum=Spectrum.monochromatic(0.55),
            total_flux=1.0,
            aperture_radius=2.0,
        ),
    )
    asphere = EvenAsphere(
        CoordinateSystem(),
        radius=40.0,
        conic=0.0,
        coefficients=[0.0, 1e-5],
    )
    scene.add_component(
        "A",
        RefractiveComponent(
            CoordinateSystem(z=0.0),
            SequentialGeometryAdapter(asphere, aperture_radius=4.0),
            material_front=VACUUM,
            material_back=NSQMaterial(optiland_material=IdealMaterial(n=1.5)),
            name="A",
        ),
    )
    scene.add_detector(
        "D",
        CoordinateSystem(z=15.0),
        IrradianceDetectorConfig(
            width=10.0,
            height=10.0,
            num_pixels_x=8,
            num_pixels_y=8,
            splat="hard",
        ),
    )

    ir = lower(scene, strict=False, tables=True)
    assert ir.primitives[0].kind == "sag_newton"
    problems = DrJitBackend("llvm").unsupported(ir, requires_grad=False)
    assert any(
        u.node_path == "primitives[0]" and "sag_newton" in u.reason for u in problems
    )

    with pytest.raises(UnsupportedSceneError, match="sag_newton"):
        scene.trace(num_rays=100, seed=0, backend="drjit")

    res = scene.trace(num_rays=100, seed=0, backend="auto")
    assert "NumpyBackend" in res.diagnostics.engine
    assert "drjit" in res.diagnostics.engine


@pytest.mark.gpu
def test_bspline_sag_parity_cuda() -> None:
    """Caustic and biconvex ``BSplineSagGeometry`` lenses match NumPy on CUDA."""
    _require_cuda()
    _assert_parity(_caustic_lens_scene(biconvex=False), "cuda")
    _assert_parity(_caustic_lens_scene(biconvex=True), "cuda")
