"""Single-megakernel Dr.Jit forward ray tracer consuming ``SceneIR``.

Implements a symbolic ``dr.while_loop`` megakernel with per-lane termination,
scene-scaled float32 self-intersection thresholds, normalized per-ray launch
weights flushed to float64 host accumulators (at most ``2**24`` rays per
launch), and float64 energy-ledger closure.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any, Literal

import drjit as dr
import numpy as np
from optiland.nonsequential._utils import distribute_ray_budget
from optiland.nonsequential.diagnostics import DetectorDiagnostic, Diagnostics
from optiland.nonsequential.rng import EventSlot
from optiland.nonsequential.tracer import SimulationResult

from optiland_drjit.detectors import (
    build_irradiance_map,
    intersect_irradiance_detector,
    splat_irradiance_hit,
)
from optiland_drjit.interactions import (
    apply_bulk_absorption,
    apply_surface_interactions,
)
from optiland_drjit.primitives import (
    extract_transform,
    intersect_primitive,
    local_to_world_dir,
    primitive_extent,
    world_to_local_dir,
    world_to_local_pt,
)
from optiland_drjit.rng import pcg32_uniform
from optiland_drjit.sources import generate_emitter_rays

if TYPE_CHECKING:
    from optiland.nonsequential.ir.scene_ir import EmitterIR, SceneIR

Variant = Literal["cuda", "llvm"]
_RR_SURVIVE_FLOOR = 0.05
_MAX_LAUNCH_RAYS = 1 << 24
_UNDERSAMPLED_HITS_PER_PIXEL = 10.0
_TARGET_HITS_PER_PIXEL = 400.0


def _get_backend_module(variant: Variant) -> Any:
    """Import and return the Dr.Jit backend module for ``variant``."""
    if variant == "cuda":
        import drjit.cuda as mod  # noqa: PLC0415

        return mod
    if variant == "llvm":
        import drjit.llvm as mod  # noqa: PLC0415

        return mod
    raise ValueError(f"Unsupported variant {variant!r}; expected 'cuda' or 'llvm'.")


def _compute_scene_scale(ir: SceneIR) -> float:
    """Compute a conservative coordinate-extent floor for self-intersection eps."""
    scale = 1.0
    for em in ir.emitters:
        t_pos, _ = extract_transform(em.to_world)
        ap = max(
            float(em.params.get("aperture_radius") or 0.0),
            0.5 * float(em.params.get("width") or 0.0),
            0.5 * float(em.params.get("height") or 0.0),
        )
        scale = max(scale, max(abs(c) for c in t_pos) + ap)
    for prim in ir.primitives:
        t_pos, _ = extract_transform(prim.to_world)
        scale = max(scale, max(abs(c) for c in t_pos) + primitive_extent(prim))
    for sensor in ir.sensors:
        t_pos, _ = extract_transform(sensor.to_world)
        ext = max(
            0.5 * float(sensor.params.get("width", 0.0)),
            0.5 * float(sensor.params.get("height", 0.0)),
        )
        scale = max(scale, max(abs(c) for c in t_pos) + ext)
    return scale


def _scene_has_bulk_absorption(ir: SceneIR) -> bool:
    """Return True if any medium in ``ir`` has a positive extinction coefficient."""
    return any(
        m.k_table is not None and bool(np.any(m.k_table.values > 0.0)) for m in ir.media
    )


def _trace_launch(
    ir: SceneIR,
    emitter: EmitterIR,
    num_rays_launch: int,
    ray_id_offset: int,
    flux_per_ray: float,
    max_depth: int,
    min_flux_fraction: float,
    seed: int,
    scene_scale: float,
    has_bulk: bool,
    mod: Any,
) -> dict[str, Any]:
    """Execute one Dr.Jit symbolic-loop megakernel launch for one emitter."""
    Float = mod.Float
    Int32 = mod.Int32
    UInt32 = mod.UInt32

    ray_id = dr.arange(UInt32, num_rays_launch) + UInt32(ray_id_offset)
    ox, oy, oz, dx, dy, dz, wl, k_init = generate_emitter_rays(
        emitter, seed, ray_id, num_rays_launch, ir.media, mod
    )

    # Normalized per-ray weight = 1.0 in float32; scaled by flux_per_ray on host.
    flux = dr.ones(Float, num_rays_launch)
    bounce = dr.zeros(UInt32, num_rays_launch)
    # Keep active as UInt32 (0/1) in loop state (Dr.Jit 1.5.0 LLVM workaround).
    active_u32 = dr.full(UInt32, 1, num_rays_launch)

    ray_abs_flux = dr.zeros(Float, num_rays_launch)
    ray_coat_flux = dr.zeros(Float, num_rays_launch)
    ray_esc_flux = dr.zeros(Float, num_rays_launch)
    ray_depth_flux = dr.zeros(Float, num_rays_launch)
    ray_rr_flux = dr.zeros(Float, num_rays_launch)

    det_sizes = [
        int(s.params["num_pixels_x"]) * int(s.params["num_pixels_y"])
        for s in ir.sensors
    ]
    det_flux_bufs = [dr.zeros(mod.Float64, sz) for sz in det_sizes]
    det_sq_bufs = [dr.zeros(Float, sz) for sz in det_sizes]
    det_hit_bufs = [dr.zeros(UInt32, sz) for sz in det_sizes]
    prim_hit_buf = dr.zeros(UInt32, max(1, len(ir.primitives)))

    rr_thresh = max(float(min_flux_fraction), float(ir.sampling.rr_start_flux))
    rng_bits = max(1, int(max_depth).bit_length())
    ulp_scale = 25.0 * dr.epsilon(Float)

    prim_tfs = [extract_transform(p.to_world) for p in ir.primitives]
    det_tfs = [extract_transform(s.to_world) for s in ir.sensors]

    def _step_common(
        ox: Any,
        oy: Any,
        oz: Any,
        dx: Any,
        dy: Any,
        dz: Any,
        flux: Any,
        k_cur: Any | None,
        bounce: Any,
        active_u32: Any,
        ray_abs_flux: Any,
        ray_coat_flux: Any,
        ray_bulk_flux: Any | None,
        ray_esc_flux: Any,
        ray_depth_flux: Any,
        ray_rr_flux: Any,
    ) -> tuple[Any, ...]:
        active = active_u32 != 0
        mag = dr.maximum(
            dr.maximum(dr.abs(ox), dr.abs(oy)),
            dr.maximum(dr.abs(oz), Float(scene_scale)),
        )
        eps = ulp_scale * mag
        inf_val = Float(float("inf"))

        # 1. Nearest component intersection (unrolled over SceneIR.primitives)
        t_comp = inf_val
        comp_idx = Int32(-1)
        nx_w = Float(0.0)
        ny_w = Float(0.0)
        nz_w = Float(0.0)
        ngx_w = Float(0.0)
        ngy_w = Float(0.0)
        ngz_w = Float(0.0)

        for si, prim in enumerate(ir.primitives):
            tf = prim_tfs[si]
            lox, loy, loz = world_to_local_pt(ox, oy, oz, tf)
            ldx, ldy, ldz = world_to_local_dir(dx, dy, dz, tf)
            t_s, lnx, lny, lnz, lngx, lngy, lngz, hit_s = intersect_primitive(
                lox, loy, loz, ldx, ldy, ldz, eps, prim, mod
            )
            wnx, wny, wnz = local_to_world_dir(lnx, lny, lnz, tf)
            wngx, wngy, wngz = local_to_world_dir(lngx, lngy, lngz, tf)
            better = hit_s & (t_s < t_comp)
            t_comp = dr.select(better, t_s, t_comp)
            comp_idx = dr.select(better, Int32(si), comp_idx)
            nx_w = dr.select(better, wnx, nx_w)
            ny_w = dr.select(better, wny, ny_w)
            nz_w = dr.select(better, wnz, nz_w)
            ngx_w = dr.select(better, wngx, ngx_w)
            ngy_w = dr.select(better, wngy, ngy_w)
            ngz_w = dr.select(better, wngz, ngz_w)

        # 2. Nearest detector intersection
        t_det = inf_val
        det_idx = Int32(-1)
        det_hx = Float(0.0)
        det_hy = Float(0.0)
        for di, sensor in enumerate(ir.sensors):
            tf = det_tfs[di]
            lox, loy, loz = world_to_local_pt(ox, oy, oz, tf)
            ldx, ldy, ldz = world_to_local_dir(dx, dy, dz, tf)
            t_d, hx_d, hy_d, hit_d = intersect_irradiance_detector(
                lox, loy, loz, ldx, ldy, ldz, eps, sensor, mod
            )
            better_d = hit_d & (t_d < t_det)
            t_det = dr.select(better_d, t_d, t_det)
            det_idx = dr.select(better_d, Int32(di), det_idx)
            det_hx = dr.select(better_d, hx_d, det_hx)
            det_hy = dr.select(better_d, hy_d, det_hy)

        any_comp = comp_idx >= 0
        any_det = det_idx >= 0
        comp_closer = t_comp <= t_det
        det_first = active & any_det & (~any_comp | ~comp_closer)
        comp_first = active & any_comp & ~det_first
        escaped = active & ~any_comp & ~any_det
        hit_first = comp_first | det_first

        if ir.primitives:
            # Non-atomic write: we only need a boolean "was hit" flag per primitive.
            dr.scatter(
                prim_hit_buf,
                UInt32(1),
                UInt32(dr.maximum(comp_idx, Int32(0))),
                comp_first,
            )

        # 3. Beer-Lambert bulk absorption BEFORE detector or surface interaction
        safe_tc = dr.select(comp_first, t_comp, Float(0.0))
        safe_td = dr.select(det_first, t_det, Float(0.0))
        if has_bulk:
            hit_t = dr.select(comp_first, safe_tc, safe_td)
            flux, ray_bulk_flux = apply_bulk_absorption(
                flux, k_cur, wl, hit_t, hit_first, ray_bulk_flux, mod
            )

        # 4. Detector recording and ray advancement
        for di, sensor in enumerate(ir.sensors):
            hit_di = det_first & (det_idx == di)
            splat_irradiance_hit(
                det_flux_bufs[di],
                det_sq_bufs[di],
                det_hit_bufs[di],
                det_hx,
                det_hy,
                flux,
                hit_di,
                sensor,
                mod,
            )
            if sensor.absorb:
                active = active & ~hit_di
            else:
                ox = dr.select(hit_di, ox + safe_td * dx, ox)
                oy = dr.select(hit_di, oy + safe_td * dy, oy)
                oz = dr.select(hit_di, oz + safe_td * dz, oz)
        bounce = dr.select(det_first, bounce + UInt32(1), bounce)

        # 5. Component position advance and interactions
        ox = dr.select(comp_first, ox + safe_tc * dx, ox)
        oy = dr.select(comp_first, oy + safe_tc * dy, oy)
        oz = dr.select(comp_first, oz + safe_tc * dz, oz)
        (
            dx,
            dy,
            dz,
            flux,
            k_cur,
            bounce,
            active,
            ray_abs_flux,
            ray_coat_flux,
        ) = apply_surface_interactions(
            primitives=ir.primitives,
            media=ir.media,
            sampling=ir.sampling,
            dx=dx,
            dy=dy,
            dz=dz,
            flux=flux,
            wl=wl,
            k_cur=k_cur,
            bounce=bounce,
            active=active,
            comp_first=comp_first,
            comp_idx=comp_idx,
            nx_w=nx_w,
            ny_w=ny_w,
            nz_w=nz_w,
            ngx_w=ngx_w,
            ngy_w=ngy_w,
            ngz_w=ngz_w,
            ray_id=ray_id,
            seed=seed,
            rng_bits=rng_bits,
            ray_abs_flux=ray_abs_flux,
            ray_coat_flux=ray_coat_flux,
            mod=mod,
        )

        # 6. Escaped & max-depth termination
        ray_esc_flux = dr.select(escaped, ray_esc_flux + flux, ray_esc_flux)
        active = active & ~escaped

        depth_killed = active & (bounce >= max_depth)
        ray_depth_flux = dr.select(depth_killed, ray_depth_flux + flux, ray_depth_flux)
        active = active & ~depth_killed

        # 7. Russian roulette
        rr_cand = active & (flux < rr_thresh) & (flux > 0.0)
        survive_prob = dr.clip(
            dr.detach(flux) / max(rr_thresh, 1e-30), _RR_SURVIVE_FLOOR, 1.0
        )
        u_rr = pcg32_uniform(
            seed, ray_id, bounce, int(EventSlot.RR), mod, max_bits=rng_bits
        )
        rr_survive = u_rr < survive_prob
        rr_killed = rr_cand & ~rr_survive
        rr_boost = rr_cand & rr_survive
        ray_rr_flux = dr.select(rr_killed, ray_rr_flux + flux, ray_rr_flux)
        flux = dr.select(rr_boost, flux / survive_prob, flux)
        active = active & ~rr_killed

        active_out = dr.select(active, UInt32(1), UInt32(0))
        if has_bulk:
            return (
                ox,
                oy,
                oz,
                dx,
                dy,
                dz,
                flux,
                k_cur,
                bounce,
                active_out,
                ray_abs_flux,
                ray_coat_flux,
                ray_bulk_flux,
                ray_esc_flux,
                ray_depth_flux,
                ray_rr_flux,
            )
        return (
            ox,
            oy,
            oz,
            dx,
            dy,
            dz,
            flux,
            bounce,
            active_out,
            ray_abs_flux,
            ray_coat_flux,
            ray_esc_flux,
            ray_depth_flux,
            ray_rr_flux,
        )

    if has_bulk:
        ray_bulk_flux_init = dr.zeros(mod.Float64, num_rays_launch)

        def cond_bulk(
            ox: Any,
            oy: Any,
            oz: Any,
            dx: Any,
            dy: Any,
            dz: Any,
            flux: Any,
            k_cur: Any,
            bounce: Any,
            active_u32: Any,
            ray_abs_flux: Any,
            ray_coat_flux: Any,
            ray_bulk_flux: Any,
            ray_esc_flux: Any,
            ray_depth_flux: Any,
            ray_rr_flux: Any,
        ) -> Any:
            return active_u32 != 0

        def body_bulk(
            ox: Any,
            oy: Any,
            oz: Any,
            dx: Any,
            dy: Any,
            dz: Any,
            flux: Any,
            k_cur: Any,
            bounce: Any,
            active_u32: Any,
            ray_abs_flux: Any,
            ray_coat_flux: Any,
            ray_bulk_flux: Any,
            ray_esc_flux: Any,
            ray_depth_flux: Any,
            ray_rr_flux: Any,
        ) -> tuple[Any, ...]:
            return _step_common(
                ox,
                oy,
                oz,
                dx,
                dy,
                dz,
                flux,
                k_cur,
                bounce,
                active_u32,
                ray_abs_flux,
                ray_coat_flux,
                ray_bulk_flux,
                ray_esc_flux,
                ray_depth_flux,
                ray_rr_flux,
            )

        state_out = dr.while_loop(
            state=(
                ox,
                oy,
                oz,
                dx,
                dy,
                dz,
                flux,
                k_init,
                bounce,
                active_u32,
                ray_abs_flux,
                ray_coat_flux,
                ray_bulk_flux_init,
                ray_esc_flux,
                ray_depth_flux,
                ray_rr_flux,
            ),
            cond=cond_bulk,
            body=body_bulk,
            max_iterations=max_depth,
        )
        (
            _ox,
            _oy,
            _oz,
            _dx,
            _dy,
            _dz,
            _flux,
            _k_cur,
            _bounce,
            _active,
            ray_abs_flux,
            ray_coat_flux,
            ray_bulk_flux,
            ray_esc_flux,
            ray_depth_flux,
            ray_rr_flux,
        ) = state_out
        bulk_tot = float(np.asarray(ray_bulk_flux, dtype=np.float64).sum())
    else:

        def cond_nobulk(
            ox: Any,
            oy: Any,
            oz: Any,
            dx: Any,
            dy: Any,
            dz: Any,
            flux: Any,
            bounce: Any,
            active_u32: Any,
            ray_abs_flux: Any,
            ray_coat_flux: Any,
            ray_esc_flux: Any,
            ray_depth_flux: Any,
            ray_rr_flux: Any,
        ) -> Any:
            return active_u32 != 0

        def body_nobulk(
            ox: Any,
            oy: Any,
            oz: Any,
            dx: Any,
            dy: Any,
            dz: Any,
            flux: Any,
            bounce: Any,
            active_u32: Any,
            ray_abs_flux: Any,
            ray_coat_flux: Any,
            ray_esc_flux: Any,
            ray_depth_flux: Any,
            ray_rr_flux: Any,
        ) -> tuple[Any, ...]:
            return _step_common(
                ox,
                oy,
                oz,
                dx,
                dy,
                dz,
                flux,
                None,
                bounce,
                active_u32,
                ray_abs_flux,
                ray_coat_flux,
                None,
                ray_esc_flux,
                ray_depth_flux,
                ray_rr_flux,
            )

        state_out = dr.while_loop(
            state=(
                ox,
                oy,
                oz,
                dx,
                dy,
                dz,
                flux,
                bounce,
                active_u32,
                ray_abs_flux,
                ray_coat_flux,
                ray_esc_flux,
                ray_depth_flux,
                ray_rr_flux,
            ),
            cond=cond_nobulk,
            body=body_nobulk,
            max_iterations=max_depth,
        )
        (
            _ox,
            _oy,
            _oz,
            _dx,
            _dy,
            _dz,
            _flux,
            _bounce,
            _active,
            ray_abs_flux,
            ray_coat_flux,
            ray_esc_flux,
            ray_depth_flux,
            ray_rr_flux,
        ) = state_out
        bulk_tot = 0.0

    dr.sync_thread()

    abs_np = np.asarray(ray_abs_flux, dtype=np.float64)
    coat_np = np.asarray(ray_coat_flux, dtype=np.float64)
    esc_np = np.asarray(ray_esc_flux, dtype=np.float64)
    depth_np = np.asarray(ray_depth_flux, dtype=np.float64)
    rr_np = np.asarray(ray_rr_flux, dtype=np.float64)

    return {
        "flux_maps": [
            np.asarray(b, dtype=np.float64) * flux_per_ray for b in det_flux_bufs
        ],
        "sq_maps": [
            np.asarray(b, dtype=np.float64) * (flux_per_ray * flux_per_ray)
            for b in det_sq_bufs
        ],
        "hit_counts": [int(np.asarray(b, dtype=np.uint64).sum()) for b in det_hit_bufs],
        "prim_hits": np.asarray(prim_hit_buf, dtype=np.uint64),
        "abs_flux": float(abs_np.sum()) * flux_per_ray,
        "coat_flux": float(coat_np.sum()) * flux_per_ray,
        "bulk_flux": bulk_tot * flux_per_ray,
        "esc_flux": float(esc_np.sum()) * flux_per_ray,
        "depth_flux": float(depth_np.sum()) * flux_per_ray,
        "rr_flux": float(rr_np.sum()) * flux_per_ray,
        "abs_count": int(np.count_nonzero(abs_np > 0.0)),
        "esc_count": int(np.count_nonzero(esc_np > 0.0)),
        "depth_count": int(np.count_nonzero(depth_np > 0.0)),
        "rr_count": int(np.count_nonzero(rr_np > 0.0)),
    }


def _median_rel_error(result: object) -> float | None:
    """Compute median relative standard error over lit bins of a detector."""
    rel = getattr(result, "relative_error", None)
    if rel is None:
        return None
    finite = np.asarray(rel)[np.isfinite(rel)]
    return float(np.median(finite)) if finite.size else None


def trace_scene_ir(
    ir: SceneIR,
    num_rays: int,
    *,
    variant: Variant,
    max_depth: int = 16,
    min_flux_fraction: float = 1e-6,
    seed: int = 0,
    launch_size: int = _MAX_LAUNCH_RAYS,
) -> SimulationResult:
    """Trace a lowered ``SceneIR`` using the Dr.Jit megakernel.

    Args:
        ir: Validated schema-v3/v4 ``SceneIR`` (no live scene objects accessed).
        num_rays: Total rays to launch across all emitters.
        variant: Concrete Dr.Jit target (``"cuda"`` or ``"llvm"``).
        max_depth: Maximum surface/detector bounces per ray.
        min_flux_fraction: Minimum Russian-roulette threshold fraction.
        seed: Trace-level PCG32 RNG seed.
        launch_size: Maximum rays per kernel launch (capped at ``2**24``).

    Returns:
        ``SimulationResult`` with float64 ledger closure and diagnostics.
    """
    mod = _get_backend_module(variant)
    num_rays_total = int(num_rays)
    chunk_cap = max(1, min(int(launch_size), _MAX_LAUNCH_RAYS))
    scene_scale = _compute_scene_scale(ir)
    has_bulk = _scene_has_bulk_absorption(ir)

    emitter_fluxes = [float(em.params.get("total_flux", 0.0)) for em in ir.emitters]
    total_flux_in = float(sum(emitter_fluxes))
    rays_per_emitter = (
        distribute_ray_budget(num_rays_total, emitter_fluxes)
        if ir.emitters and num_rays_total > 0
        else []
    )

    det_flux_host = [
        np.zeros(
            int(s.params["num_pixels_x"]) * int(s.params["num_pixels_y"]),
            dtype=np.float64,
        )
        for s in ir.sensors
    ]
    det_sq_host = [
        np.zeros(
            int(s.params["num_pixels_x"]) * int(s.params["num_pixels_y"]),
            dtype=np.float64,
        )
        for s in ir.sensors
    ]
    det_hits_host = [0 for _ in ir.sensors]
    prim_hit_any = np.zeros(len(ir.primitives), dtype=bool)

    abs_flux = 0.0
    coat_flux = 0.0
    bulk_flux = 0.0
    esc_flux = 0.0
    depth_flux = 0.0
    rr_flux = 0.0
    abs_count = 0
    esc_count = 0
    depth_count = 0
    rr_count = 0

    dr.sync_thread()
    t_start = time.perf_counter()

    next_ray_id = 0
    for em, em_rays in zip(ir.emitters, rays_per_emitter, strict=True):
        if em_rays <= 0:
            continue
        em_flux_per_ray = float(em.params.get("total_flux", 0.0)) / float(em_rays)
        remaining = em_rays
        while remaining > 0:
            n_launch = min(chunk_cap, remaining)
            out = _trace_launch(
                ir=ir,
                emitter=em,
                num_rays_launch=n_launch,
                ray_id_offset=next_ray_id,
                flux_per_ray=em_flux_per_ray,
                max_depth=max_depth,
                min_flux_fraction=min_flux_fraction,
                seed=seed,
                scene_scale=scene_scale,
                has_bulk=has_bulk,
                mod=mod,
            )
            for di in range(len(ir.sensors)):
                det_flux_host[di] += out["flux_maps"][di]
                det_sq_host[di] += out["sq_maps"][di]
                det_hits_host[di] += out["hit_counts"][di]
            if ir.primitives:
                prim_hit_any |= out["prim_hits"][: len(ir.primitives)] > 0

            abs_flux += out["abs_flux"]
            coat_flux += out["coat_flux"]
            bulk_flux += out["bulk_flux"]
            esc_flux += out["esc_flux"]
            depth_flux += out["depth_flux"]
            rr_flux += out["rr_flux"]
            abs_count += out["abs_count"]
            esc_count += out["esc_count"]
            depth_count += out["depth_count"]
            rr_count += out["rr_count"]

            next_ray_id += n_launch
            remaining -= n_launch

    dr.sync_thread()
    elapsed = time.perf_counter() - t_start

    detector_results: dict[str, object] = {}
    total_flux_detected = 0.0
    total_flux_tapped = 0.0
    det_diags: list[DetectorDiagnostic] = []
    for di, sensor in enumerate(ir.sensors):
        name = sensor.name or f"detector_{di}"
        imap = build_irradiance_map(
            sensor,
            det_flux_host[di],
            det_sq_host[di],
            det_hits_host[di],
            num_rays_total,
        )
        detector_results[name] = imap
        flux_here = float(imap.total_flux)
        total_flux_detected += flux_here
        if not sensor.absorb:
            total_flux_tapped += flux_here

        num_pixels = int(sensor.params["num_pixels_x"]) * int(
            sensor.params["num_pixels_y"]
        )
        mean_hits = det_hits_host[di] / num_pixels if num_pixels > 0 else 0.0
        undersampled = mean_hits < _UNDERSAMPLED_HITS_PER_PIXEL
        rays_needed = (
            int(num_rays_total * (_TARGET_HITS_PER_PIXEL / mean_hits))
            if mean_hits > 0.0
            else None
        )
        det_diags.append(
            DetectorDiagnostic(
                name=name,
                num_rays_hit=det_hits_host[di],
                num_pixels=num_pixels,
                mean_hits_per_pixel=mean_hits,
                undersampled=undersampled,
                rays_needed_for_5pct=rays_needed,
                median_relative_error=_median_rel_error(imap),
            )
        )

    total_flux_lost = depth_flux + rr_flux
    flux_err = (
        abs(
            total_flux_in
            - (total_flux_detected - total_flux_tapped)
            - abs_flux
            - coat_flux
            - bulk_flux
            - esc_flux
            - total_flux_lost
        )
        / total_flux_in
        if total_flux_in > 0.0
        else 0.0
    )

    unreached = tuple(
        (prim.name or f"component_{i}")
        for i, prim in enumerate(ir.primitives)
        if not prim_hit_any[i]
    )
    diagnostics = Diagnostics(
        depth_truncated_flux_fraction=(
            depth_flux / total_flux_in if total_flux_in > 0.0 else 0.0
        ),
        rr_killed_flux_fraction=(
            rr_flux / total_flux_in if total_flux_in > 0.0 else 0.0
        ),
        coating_loss_flux_fraction=(
            coat_flux / total_flux_in if total_flux_in > 0.0 else 0.0
        ),
        flux_conservation_error=flux_err,
        unreached_geometry=unreached,
        detectors=tuple(det_diags),
        engine=f"drjit ({variant})",
    )

    return SimulationResult(
        detectors=detector_results,
        num_rays_total=num_rays_total,
        num_rays_absorbed=abs_count,
        num_rays_escaped=esc_count,
        num_rays_flux_killed=rr_count,
        num_rays_depth_killed=depth_count,
        total_flux_in=total_flux_in,
        total_flux_detected=total_flux_detected,
        total_flux_tapped=total_flux_tapped,
        total_flux_absorbed=abs_flux,
        total_flux_coating=coat_flux,
        total_flux_bulk_absorbed=bulk_flux,
        total_flux_escaped=esc_flux,
        total_flux_lost=total_flux_lost,
        flux_conservation_error=flux_err,
        trace_time_sec=elapsed,
        diagnostics=diagnostics,
    )
