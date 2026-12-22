"""Path signatures, detector path filters and path ranking against core Optiland.

Random numbers are identical in both engines, so with one seed the same rays
take the same paths, except for a few that rounding sends the other way.
"""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace
from unittest.mock import patch

import drjit as dr
import numpy as np
import optiland.backend as be
import pytest
import torch
from optiland.coordinate_system import CoordinateSystem
from optiland.nonsequential import (
    CollimatedSourceConfig,
    FarFieldDetectorConfig,
    HarveyShackBSDF,
    IrradianceDetectorConfig,
    LambertianBSDF,
    LensConfig,
    MirrorConfig,
    NSQScene,
    SpectralDetectorConfig,
    Spectrum,
)
from optiland.nonsequential.backends.base import UnsupportedSceneError
from optiland.nonsequential.backends.numpy_backend import NumpyBackend
from optiland.nonsequential.backends.torch_backend import TorchBackend
from optiland.nonsequential.ir import lower
from optiland.nonsequential.ir.scene_ir import SamplingPolicy

paths = pytest.importorskip(
    "optiland.nonsequential.paths", reason="core has no path signatures"
)

from optiland.nonsequential.analysis import (  # noqa: E402
    ghost_analysis,
    point_source_transmittance,
)
from optiland.nonsequential.ir.path_filter_ir import PathFilterIR  # noqa: E402
from optiland.nonsequential.paths import (  # noqa: E402
    exact_path,
    ghost_order,
    hit,
    nominal,
    overflowed,
    reflected_at,
    scattered_at,
)
from optiland.nonsequential.signatures import (  # noqa: E402
    NO_EVENT,
    EventType,
    commit_events,
)
from optiland.samples.objectives import CookeTriplet  # noqa: E402

import optiland_drjit.path_log as path_log  # noqa: E402
from optiland_drjit import DrJitBackend  # noqa: E402
from optiland_drjit.device import load_module  # noqa: E402
from optiland_drjit.signatures import (  # noqa: E402
    PathEvent,
    PathPlan,
    SignatureTracker,
    plan_paths,
)

pytestmark = pytest.mark.filterwarnings("ignore:.*refractive surface.*:UserWarning")

VARIANTS = ["llvm", pytest.param("cuda", marks=pytest.mark.gpu)]
FLAT = 1e9


@pytest.fixture(params=VARIANTS)
def variant(request) -> str:
    """Each Dr.Jit target that this host has."""
    jit = {"llvm": dr.JitBackend.LLVM, "cuda": dr.JitBackend.CUDA}[request.param]
    if not dr.has_backend(jit):
        pytest.skip(f"{request.param} is unavailable")
    return request.param


@pytest.fixture
def torch_grad():
    """Torch in float64 with gradients, restored afterwards."""
    previous = be.get_backend()
    be.set_backend("torch")
    device, precision = be.get_device(), be.get_precision()
    grad = be.grad_mode.requires_grad
    be.set_device("cpu")
    be.set_precision("float64")
    be.grad_mode.requires_grad = True
    yield
    be.grad_mode.requires_grad = grad
    be.set_precision("float64" if "64" in str(precision) else "float32")
    be.set_device(device)
    be.set_backend(previous)


def _detector(scene, name, path_filter=None, z=60.0, size=80.0, pixels=8, **options):
    config = IrradianceDetectorConfig(
        width=size,
        height=size,
        num_pixels_x=pixels,
        num_pixels_y=pixels,
        path_filter=path_filter,
        **options,
    )
    scene.add_detector(name, CoordinateSystem(z=z), config)


def _windows(
    detectors=None, *, num_windows=2, reflect_prob=0.4, radius=FLAT, flux=1.0, **options
) -> NSQScene:
    """Collimated beam through windows W0, W1, ... onto detectors at z = 60."""
    scene = NSQScene()
    source = CollimatedSourceConfig(
        spectrum=Spectrum.monochromatic(0.55), total_flux=1.0, aperture_radius=2.0
    )
    scene.add_source("S", CoordinateSystem(z=-5.0, ry=0.05), source)
    scene.sources[0].total_flux = flux
    for i in range(num_windows):
        lens = LensConfig(
            r1=100.0 if i == 0 and radius is not FLAT else FLAT,
            r2=FLAT,
            thickness=3.0,
            material="N-BK7",
            front_aperture_radius=20.0,
        )
        scene.add_lens(f"W{i}", CoordinateSystem(z=10.0 * i), lens)
    if radius is not FLAT:
        scene.surfaces[0].geometry.radius = radius
    for name, path_filter in (detectors or {"D": None}).items():
        _detector(scene, name, path_filter, **options)
    scene.sampling_policy = SamplingPolicy(
        reflect_prob=reflect_prob, rr_start_flux=0.0
    )
    return scene


def _mirror_scene() -> NSQScene:
    """A mirror behind a window, and a detector behind the source."""
    scene = _windows({"D": None}, num_windows=1, z=-20.0)
    mirror = MirrorConfig(radius=FLAT, reflectance=0.9, aperture_radius=20.0)
    scene.add_mirror("M", CoordinateSystem(z=20.0), mirror)
    return scene


def _assert_same_table(expected, actual, min_rays=20) -> None:
    """Compare two path tables of the same rays within Monte Carlo error."""
    want = {r.path: r for r in expected}
    got = {r.path: r for r in actual}
    assert {p for p, r in want.items() if r.num_rays >= min_rays} <= set(got)
    assert {p for p, r in got.items() if r.num_rays >= min_rays} <= set(want)
    assert want
    for path in set(want) & set(got):
        a, b = want[path], got[path]
        assert (a.signature, a.overflow) == (b.signature, b.overflow)
        assert a.ghost_order == b.ghost_order
        assert abs(a.num_rays - b.num_rays) <= 3.0 * np.sqrt(a.num_rays)
        sigma = np.hypot(a.flux * a.relative_error, b.flux * b.relative_error)
        assert abs(a.flux - b.flux) <= 3.0 * sigma + 1e-6 * a.flux, path


def _assert_same_ledger(expected, actual, atol=2e-3) -> None:
    for name in ("detected", "tapped", "filtered", "absorbed", "escaped", "lost"):
        name = f"total_flux_{name}"
        assert getattr(actual, name) == pytest.approx(
            getattr(expected, name), abs=atol
        ), name
    # Not zero: with `reflect_prob` a ray keeps its flux only on average.
    assert actual.flux_conservation_error == pytest.approx(
        expected.flux_conservation_error, abs=atol
    )


# ---------------------------------------------------------------------------
# Signatures and filters, ray by ray
# ---------------------------------------------------------------------------


def test_event_types_equal_those_of_core() -> None:
    assert {e.name: int(e) for e in PathEvent} == {e.name: int(e) for e in EventType}


def _random_signatures(rng, plan: PathPlan, num_rays: int, num_bounces: int, mod):
    """The same random interactions, recorded by core and by the kernel code."""
    core = SimpleNamespace(
        sig_events=np.full((num_rays, plan.max_events), NO_EVENT, dtype=np.int32),
        sig_len=np.zeros(num_rays, dtype=np.uint8),
        sig_overflow=np.zeros(num_rays, dtype=bool),
        touched=np.zeros(num_rays, dtype=np.uint64),
        event_type=np.full(num_rays, NO_EVENT, dtype=np.int8),
    )
    tracker = SignatureTracker(plan, mod)
    path = tracker.start(num_rays)
    # Many rays with few events, so that short paths occur often.
    busy = rng.uniform(size=num_rays)
    for _ in range(num_bounces):
        index = rng.integers(-1, plan.num_primitives, num_rays)
        kind = rng.integers(0, 4, num_rays)
        happens = (rng.uniform(size=num_rays) < busy) & (index >= 0)
        core.event_type[happens] = kind[happens]
        tracker.begin_interaction(path)
        for event in PathEvent:
            path.mark(event, mod.Bool(happens & (kind == int(event))))
        tracker.commit(path, mod.Int32(index.astype(np.int32)))
        assert path.event is None
        for i in range(plan.num_primitives):
            touch = sum(1 << b for b, ids in enumerate(plan.targets) if i in ids)
            commit_events(core, index == i, i, touch)
        dr.eval(path)
    return core, tracker, path


@pytest.mark.parametrize("max_events", [4, 8, 16])
@pytest.mark.parametrize("num_primitives", [1, 3, 64, 1000])
def test_packed_signatures_equal_core(variant, max_events, num_primitives) -> None:
    """Recording, overflow and packing, for one to four words per ray."""
    plan = PathPlan(max_events, num_primitives, (), (), ())
    core, _, path = _random_signatures(
        np.random.default_rng(1), plan, 2_000, 14, load_module(variant)
    )
    length = path.length.numpy()
    words = np.stack([w.numpy() for w in path.words], axis=1)
    assert np.array_equal(length > max_events, core.sig_overflow)
    assert np.array_equal(np.minimum(length, max_events), core.sig_len)
    for i in range(0, 2_000, 7):
        n = int(core.sig_len[i])
        codes = plan.unpack(words[i], n)
        assert codes == tuple(core.sig_events[i, :n].tolist())
        packed = plan.pack(codes)
        assert packed == [int(w) for w in words[i]]


def test_every_filter_operation_equals_core(variant) -> None:
    """All leaves and combinators, scatter events and all 64 targets included."""
    mod = load_module(variant)
    n = 70
    targets = tuple((i, i + 1) for i in range(64))

    def leaf(op, **kwargs):
        return PathFilterIR(op=op, **kwargs)

    leaves = [
        leaf("ghost_order", min_order=1, max_order=2),
        leaf("ghost_order", min_order=2),
        leaf("reflected_at", primitive_ids=(3, 5, 8, 13, 21, 34, 55)),
        leaf("scattered_at", primitive_ids=tuple(range(20))),
        leaf("scattered_at"),
        leaf("hit", primitive_ids=targets[0]),
        leaf("hit", primitive_ids=targets[63]),
        leaf("overflowed"),
        leaf("exact"),
        leaf("exact", events=(4 * n + 1,)),
        leaf("exact", events=(1,) * 9),
    ]
    filters = [
        *leaves,
        leaf("not", operands=(leaves[0],)),
        leaf("and", operands=(leaves[4], leaves[0])),
        leaf("or", operands=(leaves[5], leaf("not", operands=(leaves[2],)))),
    ]
    plan = PathPlan(8, n, tuple(filters), (), targets)
    core, tracker, path = _random_signatures(
        np.random.default_rng(2), plan, 20_000, 12, mod
    )
    seen = core.sig_events[core.sig_len == 2][0, :2]
    exact = leaf("exact", events=tuple(int(c) for c in seen))
    plan = dataclasses.replace(plan, filters=(*filters, exact))
    tracker = SignatureTracker(plan, mod)

    bit_of = {ids: bit for bit, ids in enumerate(targets)}
    rows = np.arange(20_000)
    matched = []
    for i, node in enumerate(plan.filters):
        expected = paths.evaluate_filter(node, core, rows, bit_of)
        actual = np.broadcast_to(tracker.accepts(i, path).numpy(), expected.shape)
        assert np.array_equal(actual, expected), node
        matched.append(int(expected.sum()))
    # Only the two impossible paths select nothing.
    assert [i for i, m in enumerate(matched) if m == 0] == [9, 10]


def test_grouping_is_exact_despite_hash_collisions(variant, monkeypatch) -> None:
    """With two slots nearly every path collides, and nothing may be mixed up."""
    monkeypatch.setattr(path_log, "_FIRST_TABLE", (2, 4))
    monkeypatch.setattr(path_log, "_LATER_TABLE", (4, 1))
    mod = load_module(variant)
    plan = PathPlan(4, 6, (None,) * 71, (), ())
    rng = np.random.default_rng(3)
    core, _, path = _random_signatures(rng, plan, 3_000, 5, mod)
    flux = rng.uniform(0.1, 1.0, 3_000).astype(np.float32)
    flux[::50] = 0.0
    log = path_log.HitLog(plan, 3_000, mod)
    keep = rng.uniform(size=3_000) < 0.5
    log.mark(0, mod.Bool(True))
    log.mark(70, mod.Bool(keep))
    log.append(path, mod.Float(flux))
    dr.eval(log.buffers)

    expected: dict = {}
    for i in np.flatnonzero(flux):
        n = core.sig_len[i]
        key = None if core.sig_overflow[i] else tuple(core.sig_events[i, :n].tolist())
        readers = (0, 70) if keep[i] else (0,)
        expected.setdefault((readers, key), []).append(float(flux[i]))
    groups = list(log.groups())
    assert len(groups) == len(expected) > 50
    for group in groups:
        fluxes = np.array(expected[group.detectors, group.signature])
        assert group.num_rays == fluxes.size
        assert group.flux == pytest.approx(fluxes.sum(), rel=1e-12)
        assert group.square == pytest.approx((fluxes**2).sum(), rel=1e-12)


# ---------------------------------------------------------------------------
# Traces
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("scene", [_windows, _mirror_scene], ids=["windows", "mirror"])
def test_ranking_matches_numpy(variant, scene) -> None:
    kwargs = {"num_rays": 100_000, "seed": 3, "paths": True}
    want = scene().trace(backend=NumpyBackend(), **kwargs)
    got = scene().trace(backend=DrJitBackend(variant), **kwargs)
    assert type(got.paths) is type(want.paths)
    assert got.paths.primitive_names == want.paths.primitive_names
    table = got.paths.rank("D", top_k=None)
    assert len(table) > 5
    _assert_same_table(want.paths.rank("D", top_k=None), table)
    _assert_same_ledger(want, got)
    assert table.total_flux == pytest.approx(got.total_flux_detected, rel=1e-12)
    hits = got.detectors["D"].num_rays_hit
    assert sum(r.num_rays for r in table) == hits


def test_overflow_row_matches_numpy(variant) -> None:
    kwargs = {"num_rays": 40_000, "seed": 1, "max_depth": 40}
    scene = _windows(reflect_prob=0.75)
    want = scene.trace(paths=4, backend=NumpyBackend(), **kwargs).paths.rank("D", None)
    backend = DrJitBackend(variant)
    small = scene.trace(paths=4, backend=backend, **kwargs).paths.rank("D", None)
    large = scene.trace(paths=16, backend=backend, **kwargs).paths.rank("D", None)
    _assert_same_table(want, small)
    (over,) = [r for r in small if r.overflow]
    assert over.path == "overflow (> 4 events)"
    assert over.num_rays == sum(
        r.num_rays for r in large if r.overflow or len(r.signature) > 4
    )


def test_tracking_does_not_change_the_trace(variant) -> None:
    backend = DrJitBackend(variant)
    plain = _windows().trace(50_000, seed=5, backend=backend)
    tracked = _windows().trace(50_000, seed=5, backend=backend, paths=True)
    assert plain.paths is None
    assert tracked.paths is not None
    a, b = (r.detectors["D"].data for r in (plain, tracked))
    np.testing.assert_allclose(a, b, rtol=1e-12)
    for name in ("detected", "tapped", "absorbed", "escaped", "lost"):
        name = f"total_flux_{name}"
        assert getattr(plain, name) == pytest.approx(getattr(tracked, name), rel=1e-12)


def test_untracked_trace_has_no_signature_state(variant) -> None:
    """The kernel without paths is the same before and after a tracked trace."""

    def kernel(**kwargs):
        dr.kernel_history_clear()
        _windows().trace(1_000, seed=0, backend=DrJitBackend(variant), **kwargs)
        kernels = dr.kernel_history([dr.KernelType.JIT])
        return max(kernels, key=lambda k: k["operation_count"])

    with (
        dr.scoped_set_flag(dr.JitFlag.KernelHistory, True),
        patch("optiland_drjit.scene.SignatureTracker", wraps=SignatureTracker) as spy,
    ):
        before = kernel()
        assert spy.call_count == 0
        tracked = kernel(paths=True)
        assert spy.call_count == 1
        after = kernel()
    assert before["hash"] == after["hash"] != tracked["hash"]
    assert before["operation_count"] < tracked["operation_count"]


FILTERS = {
    "order": (ghost_order(2), lambda r: r.ghost_order == 2),
    "order_range": (
        ghost_order(min=1, max=3) | nominal(),
        lambda r: r.ghost_order <= 3,
    ),
    "nominal": (nominal(), lambda r: r.signature == ()),
    "component": (reflected_at("W1"), lambda r: "W1." in r.path),
    "surface": (reflected_at("W0.back"), lambda r: "W0.back" in r.path),
    "and_not": (
        ghost_order(2) & ~reflected_at("W0"),
        lambda r: r.ghost_order == 2 and "W0" not in r.path,
    ),
    "exact": (exact_path([4, 0]), lambda r: r.signature == (4, 0)),
}


@pytest.mark.parametrize("case", FILTERS)
def test_filtered_image_matches_ranking_and_numpy(variant, case) -> None:
    """Every filter selects the paths it names, into the right pixels."""
    path_filter, predicate = FILTERS[case]
    scene = _windows({"all": None, "some": path_filter})
    kwargs = {"num_rays": 60_000, "seed": 7, "paths": 16}
    got = scene.trace(backend=DrJitBackend(variant), **kwargs)
    rows = [r for r in got.paths.rank("all", None) if not r.overflow]
    expected = sum(r.flux for r in rows if predicate(r))
    assert 0.0 < expected < got.paths.rank("all").total_flux
    assert float(got.detectors["some"].total_flux) == pytest.approx(expected, rel=1e-9)

    want = scene.trace(backend=NumpyBackend(), **kwargs)
    _assert_same_table(want.paths.rank("some", None), got.paths.rank("some", None))
    a, b = want.detectors["some"], got.detectors["some"]
    assert np.all(np.abs(a.flux - b.flux) <= 5.0 * np.sqrt(a.variance) + 1e-4)
    _assert_same_ledger(want, got)


def test_hit_scatter_and_overflow_filters(variant) -> None:
    detectors = {
        "all": None,
        "through": hit("W1.back"),
        "untouched": ~hit("W1"),
        "scattered": scattered_at(),
        "over": overflowed(),
    }
    scene = _windows(detectors, reflect_prob=0.75)
    kwargs = {"num_rays": 20_000, "seed": 1, "max_depth": 60, "paths": 4}
    got = scene.trace(backend=DrJitBackend(variant), **kwargs)
    flux = {name: float(d.total_flux) for name, d in got.detectors.items()}
    assert flux["through"] == pytest.approx(flux["all"], rel=1e-12)
    assert flux["untouched"] == flux["scattered"] == 0.0
    (over,) = [r for r in got.paths.rank("all", None) if r.overflow]
    assert flux["over"] == pytest.approx(over.flux, rel=1e-12)
    _assert_same_ledger(scene.trace(backend=NumpyBackend(), **kwargs), got, atol=0.01)


def test_hit_distinguishes_rays_that_miss_a_component(variant) -> None:
    """``hit`` sees transmission, which leaves no event in the signature."""
    scene = _windows({"through": hit("W0"), "beside": ~hit("W0")}, reflect_prob=0.1)
    scene.surfaces[0].geometry.aperture_radius = 1.0
    for surface in scene.surfaces[:3]:
        surface.cs.x = be.array(4.0)
    want = scene.trace(50_000, seed=2, backend=NumpyBackend())
    got = scene.trace(50_000, seed=2, backend=DrJitBackend(variant))
    for name in ("through", "beside"):
        flux = float(want.detectors[name].total_flux)
        assert float(got.detectors[name].total_flux) == pytest.approx(flux, abs=2e-3)
    _assert_same_ledger(want, got)


@pytest.mark.parametrize("absorb", [True, False])
def test_rejected_rays_end_at_an_absorbing_detector(variant, absorb) -> None:
    backend = DrJitBackend(variant)
    plain = _windows(absorb=absorb).trace(40_000, seed=9, backend=backend)
    scene = _windows({"D": ghost_order(2)}, absorb=absorb)
    got = scene.trace(40_000, seed=9, backend=backend)
    _assert_same_ledger(scene.trace(40_000, seed=9, backend=NumpyBackend()), got)
    assert got.num_rays_escaped == plain.num_rays_escaped
    if absorb:
        rejected = plain.total_flux_detected - got.total_flux_detected
        assert got.total_flux_filtered == pytest.approx(rejected, rel=1e-9)
        assert got.total_flux_tapped == pytest.approx(0.0, abs=1e-12)
    else:
        assert got.total_flux_filtered == 0.0
        assert got.total_flux_tapped == pytest.approx(
            got.total_flux_detected, rel=1e-12
        )


def test_detectors_on_one_plane_share_every_ray(variant) -> None:
    """Members keep their own pixels, and one that absorbs ends every ray."""
    scene = _windows({"all": None, "nominal": nominal()}, absorb=False)
    _detector(scene, "rest", ~nominal(), pixels=16)
    _detector(scene, "elsewhere", z=70.0)
    kwargs = {"num_rays": 40_000, "seed": 9}
    got = scene.trace(backend=DrJitBackend(variant), **kwargs)
    images = {name: d.flux for name, d in got.detectors.items()}
    rest = images["rest"].reshape(8, 2, 8, 2).sum(axis=(1, 3))
    total = images["nominal"].sum() + images["rest"].sum()
    assert total == pytest.approx(images["all"].sum(), rel=1e-12)
    assert rest.sum() > 0.0
    assert images["elsewhere"].sum() == 0.0
    want = scene.trace(backend=NumpyBackend(), **kwargs)
    for name, image in images.items():
        reference = want.detectors[name]
        tolerance = 5.0 * np.sqrt(reference.variance) + 1e-4
        assert np.all(np.abs(reference.flux - image) <= tolerance), name
    _assert_same_ledger(want, got)


@pytest.mark.parametrize("absorb", [True, False])
def test_ledger_closes_with_filters(variant, absorb) -> None:
    """Fresnel sampling conserves the flux of every ray, so the sum is exact."""
    scene = _windows(
        {"ghosts": ghost_order(2), "W0": reflected_at("W0")},
        reflect_prob="fresnel",
        absorb=absorb,
    )
    _detector(scene, "tap", ~nominal(), z=50.0, absorb=False)
    _detector(scene, "behind", ghost_order(1), z=-20.0)
    kwargs = {"num_rays": 50_000, "seed": 1}
    got = scene.trace(backend=DrJitBackend(variant), **kwargs)
    assert got.flux_conservation_error <= 1e-12
    assert got.total_flux_tapped > 0.0
    assert (got.total_flux_filtered > 0.5) == absorb
    _assert_same_ledger(scene.trace(backend=NumpyBackend(), **kwargs), got)


def test_unfiltered_detectors_on_one_plane_behave_as_before(variant) -> None:
    scene = _windows({"first": None, "second": None})
    for kwargs in ({}, {"paths": True}):
        got = scene.trace(1_000, seed=1, backend=DrJitBackend(variant), **kwargs)
        assert got.detectors["first"].total_flux > 0.0
        assert got.detectors["second"].total_flux == 0.0


def test_log_grows_when_rays_are_read_several_times(variant) -> None:
    """Three transmissive planes and a stack of detectors read each ray often."""
    scene = _windows({"a": None, "b": ghost_order(min=0), "c": ~scattered_at()})
    for i, z in enumerate((55.0, 56.0, 57.0)):
        _detector(scene, f"tap{i}", z=z, absorb=False)
    kwargs = {"num_rays": 20_000, "seed": 4, "paths": True}
    with patch("optiland_drjit.forward.trace_rays", wraps=_trace_rays()) as spy:
        got = scene.trace(backend=DrJitBackend(variant), **kwargs)
    assert spy.call_count == 2
    want = scene.trace(backend=NumpyBackend(), **kwargs)
    for name, image in got.detectors.items():
        table = got.paths.rank(name, None)
        assert sum(r.num_rays for r in table) == image.num_rays_hit > 0
        assert table.total_flux == pytest.approx(float(image.total_flux), rel=1e-12)
        _assert_same_table(want.paths.rank(name, None), table)
    _assert_same_ledger(want, got, atol=5e-3)


def _trace_rays():
    from optiland_drjit.kernel import trace_rays

    return trace_rays


def test_paths_add_up_over_launches(variant) -> None:
    """The result does not depend on how the rays are split into launches."""
    kwargs = {"num_rays": 30_000, "seed": 2, "paths": True}
    backend = DrJitBackend(variant)
    whole = _windows().trace(backend=backend, **kwargs).paths.rank("D", None)
    with patch("optiland_drjit.forward._MAX_LOGGED_LAUNCH", 7_000):
        split = _windows().trace(backend=backend, **kwargs).paths.rank("D", None)
    assert {r.path: r.num_rays for r in whole} == {r.path: r.num_rays for r in split}
    for a, b in zip(whole, split, strict=True):
        assert a.flux == pytest.approx(b.flux, rel=1e-9)
        assert a.relative_error == pytest.approx(b.relative_error, rel=1e-9)


# ---------------------------------------------------------------------------
# Gradients
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("path_filter", [ghost_order(2), hit("W1") & ~nominal()])
def test_replay_selects_the_same_rays(variant, torch_grad, path_filter) -> None:
    """Each pixel is proportional to the source flux, so its derivative is known.

    The replay is the only source of the gradient, so it must have accepted
    exactly the rays that the forward trace accepted.
    """
    flux = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)
    scene = _windows({"all": None, "some": path_filter}, flux=flux)
    result = scene.trace(50_000, seed=6, backend=DrJitBackend(variant), paths=True)
    assert result.paths.rank("some").total_flux > 0.0
    data = result.detectors["some"].data
    weights = torch.linspace(0.5, 2.0, data.numel(), dtype=data.dtype)
    value = (weights * data).sum()
    value.backward()
    assert float(flux.grad) == pytest.approx(float(value.detach()) / 2.0, rel=1e-5)


def test_gradient_through_filters_matches_torch(variant, torch_grad) -> None:
    """Shape gradients of a ghost image and of the nominal one next to it."""

    def gradients(backend) -> list[float]:
        out = []
        for name in ("ghost", "nominal"):
            radius = torch.tensor(100.0, dtype=torch.float64, requires_grad=True)
            detectors = {"ghost": ghost_order(2), "nominal": nominal()}
            scene = _windows(
                detectors, radius=radius, size=40.0, pixels=16, splat="bilinear"
            )
            image = scene.trace(40_000, seed=8, backend=backend).detectors[name]
            x = torch.as_tensor(image.x_coords)
            r2 = (x[None, :] ** 2 + x[:, None] ** 2).reshape(-1)
            (r2 * image.data.reshape(-1)).sum().backward()
            out.append(float(radius.grad))
        return out

    expected = gradients(TorchBackend())
    assert all(abs(g) > 1e-6 for g in expected)
    assert gradients(DrJitBackend(variant)) == pytest.approx(expected, rel=0.02)


# ---------------------------------------------------------------------------
# Analyses built on paths
# ---------------------------------------------------------------------------


def test_point_source_transmittance(variant) -> None:
    kwargs = {"num_rays": 60_000, "seed": 0}
    angles = [0.0, 10.0, 45.0]
    want = point_source_transmittance(
        CookeTriplet(), angles, backend=NumpyBackend(), **kwargs
    )
    got = point_source_transmittance(
        CookeTriplet(), angles, backend=DrJitBackend(variant), **kwargs
    )
    assert got.nominal[0] > 0.0 and got.ghost[2] > 0.0
    assert np.all(got.scatter == 0.0)
    sigma = np.hypot(want.nominal_error, got.nominal_error)
    assert np.all(np.abs(want.nominal - got.nominal) <= 4.0 * sigma)
    sigma = np.hypot(want.stray_error, got.stray_error)
    assert np.all(np.abs(want.ghost - got.ghost) <= 4.0 * sigma)


def test_ghost_analysis_ranks_on_drjit(variant) -> None:
    """Pass one runs here; pass two stores rays, which only core can do."""
    kwargs = {"num_rays": 60_000, "seed": 0}
    want = ghost_analysis(CookeTriplet(), backend=NumpyBackend(), **kwargs)
    engines = []
    trace = NSQScene.trace

    def spy(scene, *args, **options):
        result = trace(scene, *args, **options)
        engines.append(result.diagnostics.engine)
        return result

    with (
        patch("optiland_drjit.backend.resolve_variant", return_value=variant),
        patch.object(NSQScene, "trace", spy),
    ):
        got = ghost_analysis(CookeTriplet(), backend="auto", **kwargs)
    assert engines[0].startswith("drjit") and engines[1].startswith("NumpyBackend")
    assert len(got.ghosts) == 15
    assert {g.path for g in got.ghosts} == {g.path for g in want.ghosts}
    _assert_same_table(want.ranking, got.ranking)
    sigma = 3e-3 * want.nominal_flux
    assert got.nominal_flux == pytest.approx(want.nominal_flux, abs=sigma)

    with pytest.raises(UnsupportedSceneError, match="ray_database"):
        ghost_analysis(CookeTriplet(), backend=DrJitBackend(variant), **kwargs)


# ---------------------------------------------------------------------------
# Limits
# ---------------------------------------------------------------------------


def test_limits_equal_those_of_core() -> None:
    backend = DrJitBackend("llvm")
    with pytest.raises(ValueError, match="between 4 and 16"):
        _windows().trace(10, backend=backend, paths=3)
    with pytest.raises(NotImplementedError, match="record"):
        _windows().trace(10, backend=backend, record_paths=True)
    many = hit("W0")
    for i in range(1, 65):
        many = many | hit(f"W{i}")
    with pytest.raises(ValueError, match="65 different hit.. targets; at most 64"):
        _windows({"D": many}, num_windows=65).trace(10, backend=backend)


def test_unknown_filter_operation_is_rejected() -> None:
    ir = lower(_windows({"D": ~nominal()}), strict=False, tables=True)
    assert DrJitBackend("llvm").unsupported(ir, requires_grad=False) == []
    bad = PathFilterIR(op="not", operands=(PathFilterIR(op="polarized"),))
    sensor = dataclasses.replace(ir.sensors[0], path_filter=bad)
    ir = dataclasses.replace(ir, sensors=(sensor,))
    (problem,) = DrJitBackend("llvm").unsupported(ir, requires_grad=False)
    assert problem.node_path == "sensors[0].path_filter"
    assert "polarized" in problem.reason


def test_plan_is_none_without_paths_and_filters() -> None:
    ir = lower(_windows(), strict=False, tables=True)
    assert plan_paths(ir, False) is None
    assert plan_paths(ir, True).max_events == 8


# ---------------------------------------------------------------------------
# Scattering surfaces, spectral and far-field detectors
# ---------------------------------------------------------------------------


def _scattering_windows(detectors=None, *, mirror=False, **options) -> NSQScene:
    """Windows of which the second front scatters to both sides."""
    if mirror:
        scene = _mirror_scene()
        # Half of its light goes behind it, which still counts as SCATTER_R.
        rough, bsdf = 3, LambertianBSDF(0.8, transmissive_fraction=0.5)
    else:
        scene = _windows(detectors, reflect_prob="fresnel", **options)
        rough = 3
        bsdf = HarveyShackBSDF(1.0, 0.1, 2.0, transmissive_fraction=0.6)
    surface = scene.surfaces[rough]
    surface.bsdf, surface.scatter_fraction = bsdf, 0.5
    return scene


@pytest.mark.parametrize("mirror", [False, True], ids=["window", "mirror"])
def test_scatter_events_match_numpy(variant, mirror) -> None:
    """A scatter replaces the Fresnel or mirror event of the same hit."""
    scene = _scattering_windows(mirror=mirror)
    kwargs = {"num_rays": 60_000, "seed": 5, "paths": 16}
    want = scene.trace(backend=NumpyBackend(), **kwargs)
    got = scene.trace(backend=DrJitBackend(variant), **kwargs)
    rows = got.paths.rank("D", None)
    _assert_same_table(want.paths.rank("D", None), rows)
    _assert_same_ledger(want, got)
    kinds = {code & 3 for row in rows if not row.overflow for code in row.signature}
    assert int(EventType.SCATTER_R) in kinds
    assert (int(EventType.SCATTER_T) in kinds) == (not mirror)


def test_scattered_at_filters_match_ranking_and_numpy(variant) -> None:
    detectors = {
        "all": None,
        "scattered": scattered_at(),
        "there": scattered_at("W1.front"),
        "elsewhere": scattered_at("W0"),
        "clean": ~scattered_at(),
    }
    scene = _scattering_windows(detectors)
    assert scene.surfaces[3].bsdf is not None
    kwargs = {"num_rays": 60_000, "seed": 7, "paths": 16}
    got = scene.trace(backend=DrJitBackend(variant), **kwargs)
    want = scene.trace(backend=NumpyBackend(), **kwargs)
    flux = {name: float(d.total_flux) for name, d in got.detectors.items()}
    expected = sum(
        row.flux
        for row in got.paths.rank("all", None)
        if not row.overflow and any(code & 3 in (1, 2) for code in row.signature)
    )
    assert flux["scattered"] == pytest.approx(expected, rel=1e-9)
    assert flux["scattered"] > 0.05
    # Not `==`: the order of atomic float64 adds varies on CUDA.
    assert flux["there"] == pytest.approx(flux["scattered"], rel=1e-12)
    assert flux["elsewhere"] == 0.0
    assert flux["clean"] + flux["scattered"] == pytest.approx(flux["all"], rel=1e-12)
    for name in detectors:
        reference = float(want.detectors[name].total_flux)
        assert flux[name] == pytest.approx(reference, abs=1e-3), name
    _assert_same_ledger(want, got)


def _add_spectral(scene, name, path_filter=None, size=80.0, z=60.0, **options) -> None:
    config = SpectralDetectorConfig(
        width=size,
        height=size,
        num_pixels_x=8,
        num_pixels_y=8,
        num_bins=3,
        path_filter=path_filter,
        **options,
    )
    scene.add_detector(name, CoordinateSystem(z=z), config)


def _add_far_field(scene, name, path_filter=None, z=60.0, **options) -> None:
    # An odd number of bins: the beam has phi = 0, which must not be a bin edge.
    config = FarFieldDetectorConfig(
        num_theta=9, num_phi=7, path_filter=path_filter, **options
    )
    scene.add_detector(name, CoordinateSystem(z=z), config)


def _assert_same_images(want, got) -> None:
    for name, reference in want.detectors.items():
        image = got.detectors[name]
        assert type(image) is type(reference)
        tolerance = 5.0 * np.sqrt(reference.variance) + 1e-4
        assert np.all(np.abs(reference.flux - image.flux) <= tolerance), name
        flux = float(reference.total_flux)
        assert float(image.total_flux) == pytest.approx(flux, abs=2e-3), name


@pytest.mark.parametrize("add", [_add_spectral, _add_far_field])
def test_filters_on_other_detector_kinds(variant, add) -> None:
    """Two filtered detectors of one kind split the light of a third."""
    scene = _scattering_windows({"behind": None}, z=90.0)
    # On CUDA, the landing position on the first detector of a plane is rounded
    # differently from the others. That moves bilinear weights by about 1e-7, so
    # only a hard splat can show that the split is exact.
    options = {"splat": "hard"} if add is _add_spectral else {}
    add(scene, "all", **options)
    add(scene, "scattered", scattered_at(), **options)
    add(scene, "clean", ~scattered_at(), **options)
    kwargs = {"num_rays": 60_000, "seed": 3, "paths": True}
    want = scene.trace(backend=NumpyBackend(), **kwargs)
    got = scene.trace(backend=DrJitBackend(variant), **kwargs)
    images = {name: d.flux for name, d in got.detectors.items()}
    assert images["scattered"].sum() > 0.05
    np.testing.assert_allclose(
        images["scattered"] + images["clean"], images["all"], atol=1e-12
    )
    _assert_same_images(want, got)
    for name in ("all", "scattered"):
        _assert_same_table(want.paths.rank(name, None), got.paths.rank(name, None))
    _assert_same_ledger(want, got)
    assert got.flux_conservation_error <= 1e-9


def test_detector_kinds_share_a_plane_as_in_core(variant) -> None:
    """Equal rectangles share a plane whatever their kind; a disk never joins."""
    scene = _scattering_windows({"image": scattered_at()}, absorb=False)
    _add_spectral(scene, "colors", absorb=False)
    _add_spectral(scene, "smaller", size=40.0, absorb=False)
    _add_far_field(scene, "angles")
    _add_far_field(scene, "wide", ~scattered_at(), z=70.0, absorb=False)
    _add_far_field(scene, "narrow", z=70.0)
    scene.detectors[-1].geometry.aperture_radius = 50.0
    kwargs = {"num_rays": 60_000, "seed": 3}
    want = scene.trace(backend=NumpyBackend(), **kwargs)
    got = scene.trace(backend=DrJitBackend(variant), **kwargs)
    assert want.detectors["colors"].total_flux > 0.5
    _assert_same_images(want, got)
    _assert_same_ledger(want, got)


def test_point_source_transmittance_of_a_scattering_scene(variant) -> None:
    scene = _scattering_windows()
    kwargs = {"num_rays": 60_000, "seed": 0}
    angles = [0.0, 8.0]
    want = point_source_transmittance(scene, angles, backend=NumpyBackend(), **kwargs)
    got = point_source_transmittance(
        scene, angles, backend=DrJitBackend(variant), **kwargs
    )
    assert np.all(got.scatter > 0.0)
    for name in ("nominal", "ghost", "scatter"):
        error = "nominal_error" if name == "nominal" else "stray_error"
        sigma = np.hypot(getattr(want, error), getattr(got, error))
        difference = np.abs(getattr(want, name) - getattr(got, name))
        assert np.all(difference <= 4.0 * sigma), name


def test_scatter_fraction_gradient_through_filters(variant, torch_grad) -> None:
    """The replay filters scattered light, also next to a spectral detector."""
    # Without this, the surfaces' own radii become leaves next to the fraction.
    be.grad_mode.requires_grad = False

    def gradients(backend) -> list[float]:
        out = []
        for name in ("scattered", "clean"):
            detectors = {"scattered": scattered_at(), "clean": ~scattered_at()}
            scene = _scattering_windows(detectors)
            _add_spectral(scene, "colors")
            fraction = torch.tensor(0.5, dtype=torch.float64, requires_grad=True)
            scene.surfaces[3].scatter_fraction = fraction
            image = scene.trace(40_000, seed=8, backend=backend).detectors[name]
            image.data.sum().backward()
            out.append(float(fraction.grad))
        return out

    scattered, clean = gradients(TorchBackend())
    assert scattered > 0.1 and clean < -0.1
    assert gradients(DrJitBackend(variant)) == pytest.approx(
        [scattered, clean], rel=0.02
    )
