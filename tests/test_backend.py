"""Unit tests for DrJitBackend discovery, variant resolution, and strict IR checks."""

from __future__ import annotations

import dataclasses
from unittest.mock import patch

import drjit as dr
import numpy as np
import pytest
from optiland.coordinate_system import CoordinateSystem
from optiland.nonsequential import (
    CollimatedSourceConfig,
    IrradianceDetectorConfig,
    LambertianBSDF,
    NSQScene,
    ReflectiveComponent,
    Spectrum,
)
from optiland.nonsequential.backends.base import TracerBackend, UnsupportedSceneError
from optiland.nonsequential.backends.registry import available_backends, get_backend
from optiland.nonsequential.components.geometry.analytic.plane import PlaneGeometry
from optiland.nonsequential.ir import IR_SCHEMA_VERSION, BsdfIR, lower
from optiland.nonsequential.ir.scene_ir import SamplingPolicy

from optiland_drjit import DrJitBackend


def _simple_scene() -> NSQScene:
    scene = NSQScene()
    scene.add_source(
        "S",
        CoordinateSystem(z=-5.0),
        CollimatedSourceConfig(
            spectrum=Spectrum.monochromatic(0.55),
            total_flux=1.0,
            aperture_radius=2.0,
        ),
    )
    scene.add_detector(
        "D",
        CoordinateSystem(z=10.0),
        IrradianceDetectorConfig(
            width=10.0, height=10.0, num_pixels_x=8, num_pixels_y=8, splat="hard"
        ),
    )
    return scene


def test_entry_point_discovery_and_contract() -> None:
    """DrJitBackend is registered under optiland.nsq_backends and matches IR version."""
    backends = available_backends()
    assert "drjit" in backends
    b = get_backend("drjit", seed=7)
    assert isinstance(b, TracerBackend)
    assert isinstance(b, DrJitBackend)
    assert b.supported_ir_versions == (3, 5)
    assert b.supported_ir_versions[0] <= IR_SCHEMA_VERSION <= b.supported_ir_versions[1]


def test_invalid_variant_raises() -> None:
    """Invalid variant names raise ValueError."""
    with pytest.raises(ValueError, match="Unsupported variant"):
        DrJitBackend(variant="metal")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("platform", "expected_snippet"),
    [
        ("win32", "DRJIT_LIBLLVM_PATH"),
        ("darwin", "brew install llvm"),
        ("linux", "apt-get install llvm"),
    ],
)
def test_auto_unavailable_gives_os_specific_llvm_hint(
    platform: str, expected_snippet: str
) -> None:
    """When neither CUDA nor LLVM is available, error includes OS-specific steps."""
    backend = DrJitBackend("auto")
    with (
        patch("optiland_drjit.device.sys.platform", platform),
        patch.object(dr, "has_backend", return_value=False),
        pytest.raises(RuntimeError, match=expected_snippet),
    ):
        backend.resolve_variant()


def test_unsupported_lists_all_violations_strictly() -> None:
    """unsupported() returns every failing IR node without short-circuiting."""
    scene = _simple_scene()
    scene.add_component(
        "M",
        ReflectiveComponent(
            CoordinateSystem(z=2.0),
            PlaneGeometry(),
            reflectance=0.9,
            bsdf=LambertianBSDF(reflectance_value=0.8),
            scatter_fraction=0.5,
        ),
    )
    ir = lower(scene, strict=False, tables=True)

    # Inject multiple unsupported features simultaneously.
    bad_prim = dataclasses.replace(ir.primitives[0], kind="mesh")
    bad_emitter = dataclasses.replace(ir.emitters[0], kind="ray_file")  # type: ignore[arg-type]
    bad_sensor = dataclasses.replace(ir.sensors[0], kind="far_field")  # type: ignore[arg-type]
    bad_ir = dataclasses.replace(
        ir,
        primitives=(bad_prim, ir.primitives[0]),
        emitters=(bad_emitter,),
        sensors=(bad_sensor,),
        sampling=SamplingPolicy(split_depth=2),
    )

    problems = DrJitBackend("llvm").unsupported(bad_ir, requires_grad=True)
    paths = {u.node_path for u in problems}
    assert "requires_grad" not in paths
    assert "sampling.split_depth" in paths
    assert "primitives[0]" in paths
    assert "primitives[0].bsdf" in paths
    assert "emitters[0]" in paths
    assert "sensors[0]" in paths


def test_unsupported_allows_diff_geometry_placement_and_flux() -> None:
    """P4: geometry, to_world, and source total_flux gradients are accepted."""
    torch = pytest.importorskip("torch")
    from optiland.nonsequential.ir.scene_ir import PrimitiveIR

    ir = lower(_simple_scene(), strict=False, tables=True)
    r_leaf = torch.tensor(25.0, requires_grad=True)
    k_leaf = torch.tensor(-0.5, requires_grad=True)
    c_leaf = torch.zeros((6, 6), dtype=torch.float32, requires_grad=True)
    tf_leaf = torch.eye(4, dtype=torch.float64, requires_grad=True)
    flux_leaf = torch.tensor(2.0, requires_grad=True)

    conic_prim = PrimitiveIR(
        id=0,
        kind="conic",
        to_world=tf_leaf,
        params={"radius": r_leaf, "conic": k_leaf, "aperture_radius": 5.0},
        bsdf=BsdfIR(kind="none"),
        interior_medium_id=0,
        exterior_medium_id=0,
        volume_id=None,
        component_kind="reflective",
        scatter_fraction=0.0,
        name="C",
    )
    bspline_prim = PrimitiveIR(
        id=1,
        kind="bspline_sag",
        to_world=np.eye(4),
        params={
            "radius": float("inf"),
            "conic": 0.0,
            "domain": [-5.0, 5.0, -5.0, 5.0],
            "coefficients": c_leaf,
            "aperture_radius": 4.0,
        },
        bsdf=BsdfIR(kind="none"),
        interior_medium_id=0,
        exterior_medium_id=0,
        volume_id=None,
        component_kind="reflective",
        scatter_fraction=0.0,
        name="B",
    )
    em = dataclasses.replace(
        ir.emitters[0], params={**ir.emitters[0].params, "total_flux": flux_leaf}
    )
    ok_ir = dataclasses.replace(ir, primitives=(conic_prim, bspline_prim), emitters=(em,))
    assert DrJitBackend("llvm").unsupported(ok_ir, requires_grad=True) == []


def test_unsupported_rejects_tabulated_material_grad() -> None:
    """D-13: requires_grad on material/coating/mirror tensors is strictly rejected."""
    from optiland.nonsequential.ir.medium_ir import MediumIR

    torch = pytest.importorskip("torch")
    ir = lower(_simple_scene(), strict=False, tables=True)
    t_val = torch.tensor(1.5, requires_grad=True)
    bad_med = MediumIR(
        id=0,
        name="custom",
        n_model={"kind": "constant", "n": t_val},
        k_model={"kind": "constant", "k": 0.0},
    )
    coat_prim = dataclasses.replace(
        _make_dummy_prim(),
        coating_front=torch.tensor([0.1, 0.9], requires_grad=True),  # type: ignore[arg-type]
    )
    mir_prim = dataclasses.replace(
        _make_dummy_prim(),
        id=1,
        mirror_reflectance=torch.tensor(0.9, requires_grad=True),  # type: ignore[arg-type]
    )
    bad_ir = dataclasses.replace(
        ir, media=(bad_med,), primitives=(coat_prim, mir_prim)
    )

    problems = DrJitBackend("llvm").unsupported(bad_ir, requires_grad=True)
    assert any(u.node_path == "media[0]" and "D-13" in u.reason for u in problems)
    assert any(u.node_path == "primitives[0]" and "D-13" in u.reason for u in problems)
    assert any(u.node_path == "primitives[1]" and "D-13" in u.reason for u in problems)


def test_unsupported_missing_tables_rejected() -> None:
    """Media without n_table/k_table are rejected by unsupported()."""
    from optiland.materials import IdealMaterial
    from optiland.nonsequential import VACUUM, NSQMaterial, RefractiveComponent

    scene = _simple_scene()
    scene.add_component(
        "G",
        RefractiveComponent(
            CoordinateSystem(z=2.0),
            PlaneGeometry(),
            material_front=VACUUM,
            material_back=NSQMaterial(optiland_material=IdealMaterial(n=1.5)),
            name="G",
        ),
    )
    ir = lower(scene, strict=False, tables=False)
    problems = DrJitBackend("llvm").unsupported(ir, requires_grad=False)
    assert any(u.node_path.startswith("media[") for u in problems)


def test_named_strict_raises_and_auto_falls_back() -> None:
    """Named 'drjit' raises UnsupportedSceneError; 'auto' falls back to numpy."""
    scene = _simple_scene()
    scene.add_component(
        "M",
        ReflectiveComponent(
            CoordinateSystem(z=2.0),
            PlaneGeometry(),
            reflectance=0.9,
            bsdf=LambertianBSDF(reflectance_value=0.8),
            scatter_fraction=0.5,
        ),
    )

    with pytest.raises(UnsupportedSceneError, match="bsdf"):
        scene.trace(num_rays=100, seed=0, backend="drjit")

    res = scene.trace(num_rays=100, seed=0, backend="auto")
    assert "NumpyBackend" in res.diagnostics.engine
    assert "drjit" in res.diagnostics.engine


@pytest.mark.parametrize("given", [True, False], ids=["ir_given", "ir_missing"])
def test_trace_lowers_only_when_core_did_not(given: bool) -> None:
    """New core versions hand over the IR; older ones call trace() without it."""
    backend = DrJitBackend("llvm", seed=0)
    scene = _simple_scene()
    kwargs = {"ir": lower(scene, strict=False)} if given else {}
    with patch("optiland_drjit.backend.lower", wraps=lower) as spy:
        result = backend.trace(scene, num_rays=1_000, **kwargs)
    assert spy.call_count == (0 if given else 1)
    assert result.detectors["D"].total_flux == pytest.approx(1.0)


@pytest.mark.skipif(
    not hasattr(TracerBackend, "accepts_ir"), reason="core does not hand over the IR"
)
@pytest.mark.parametrize("backend", ["drjit", "auto"])
def test_scene_is_lowered_once_per_trace(backend: str) -> None:
    """The registry's support check and the trace share one lowering."""
    with patch("optiland_drjit.backend.lower", wraps=lower) as spy:
        result = _simple_scene().trace(num_rays=1_000, seed=0, backend=backend)
    assert "drjit" in result.diagnostics.engine
    assert spy.call_count == 0


def test_unsupported_bsdf_and_prim_direct() -> None:
    """Direct BsdfIR check reports unsupported scatter model."""
    ir = lower(_simple_scene(), strict=False, tables=True)
    prim = dataclasses.replace(
        ir.primitives[0] if ir.primitives else _make_dummy_prim(),
        bsdf=BsdfIR(kind="harvey_shack", params={"b0": 1.0, "l0": 0.1, "s": -1.5}),
    )
    bad_ir = dataclasses.replace(ir, primitives=(prim,))
    problems = DrJitBackend("llvm").unsupported(bad_ir, requires_grad=False)
    assert any(u.node_path == "primitives[0].bsdf" for u in problems)


def test_path_filter_is_rejected() -> None:
    """A path filter (IR v5) must not be ignored: the image would be wrong."""
    ir = lower(_simple_scene(), strict=False, tables=True)
    object.__setattr__(ir.sensors[0], "path_filter", object())
    problems = DrJitBackend("llvm").unsupported(ir, requires_grad=False)
    assert "sensors[0].path_filter" in {u.node_path for u in problems}


def _make_dummy_prim():
    from optiland.nonsequential.ir.scene_ir import PrimitiveIR

    return PrimitiveIR(
        id=0,
        kind="plane",
        to_world=np.eye(4),
        params={"width": None, "height": None, "aperture_radius": None},
        bsdf=BsdfIR(kind="none"),
        interior_medium_id=0,
        exterior_medium_id=0,
        volume_id=None,
        component_kind="reflective",
        scatter_fraction=0.0,
        name="dummy",
    )
