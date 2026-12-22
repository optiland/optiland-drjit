"""Builds core ``SimulationResult`` objects from the totals of a trace."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import optiland.backend as be
from optiland.nonsequential.diagnostics import DetectorDiagnostic, Diagnostics
from optiland.nonsequential.results.far_field_pattern import FarFieldPattern
from optiland.nonsequential.results.irradiance_map import IrradianceMap
from optiland.nonsequential.results.spectral_result import SpectralResult
from optiland.nonsequential.tracer import SimulationResult

from optiland_drjit.device import Variant, to_float
from optiland_drjit.kernel import RayStatus
from optiland_drjit.signatures import has_path_filters

if TYPE_CHECKING:
    from collections.abc import Sequence

    from optiland.nonsequential.ir.scene_ir import SceneIR, SensorIR

    from optiland_drjit.forward import ForwardTally

    DetectorResult = IrradianceMap | SpectralResult | FarFieldPattern

_UNDERSAMPLED_HITS_PER_PIXEL = 10.0
_TARGET_HITS_PER_PIXEL = 400.0  # 1 / 0.05**2: a 5 % relative error per pixel


class _PlaneCoordinates(NamedTuple):
    """Pixel centres [mm] and pixel area [mm^2] of a rectangular detector."""

    x: np.ndarray
    y: np.ndarray
    pixel_area: float


def _plane_coordinates(sensor: SensorIR) -> _PlaneCoordinates:
    nx = int(sensor.params["num_pixels_x"])
    ny = int(sensor.params["num_pixels_y"])
    width = to_float(sensor.params["width"])
    height = to_float(sensor.params["height"])
    return _PlaneCoordinates(
        x=((np.arange(nx) + 0.5) / nx - 0.5) * width,
        y=((np.arange(ny) + 0.5) / ny - 0.5) * height,
        pixel_area=(width / nx) * (height / ny),
    )


def _default_images(tally: ForwardTally) -> Sequence[Any]:
    """Return the images in the array type of the active Optiland backend.

    Core loss functions work on whatever array type is active, so in Torch mode
    even a scene without gradients must return tensors.
    """
    if be.get_backend() != "torch":
        return tally.flux
    return [be.to_tensor(flux) for flux in tally.flux]


def _spectral_result(
    sensor: SensorIR, tally: ForwardTally, index: int, num_rays: int, _data: Any
) -> SpectralResult:
    """Build the image stack of one spectral detector, detached as in core."""
    plane = _plane_coordinates(sensor)
    edges = np.asarray(sensor.params["wavelength_bins"], dtype=np.float64)
    shape = (plane.y.size, plane.x.size, edges.size - 1)
    flux = tally.flux[index].reshape(shape)
    return SpectralResult(
        irradiance=flux / plane.pixel_area,
        x_coords=plane.x,
        y_coords=plane.y,
        wavelengths=0.5 * (edges[:-1] + edges[1:]),
        total_flux=flux.sum(),
        num_rays_hit=tally.hits[index],
        flux=flux,
        flux_sq=tally.square[index].reshape(shape),
        num_rays_launched=num_rays,
    )


def _far_field_pattern(
    sensor: SensorIR, tally: ForwardTally, index: int, num_rays: int, _data: Any
) -> FarFieldPattern:
    """Build the angular distribution of one far-field detector."""
    params = sensor.params
    shape = (int(params["num_bins_theta"]), int(params["num_bins_phi"]))
    d_theta = to_float(params["theta_max_deg"]) / shape[0]
    d_phi = 360.0 / shape[1]
    theta = (np.arange(shape[0]) + 0.5) * d_theta
    solid_angle = np.sin(np.radians(theta)) * np.radians(d_theta) * np.radians(d_phi)
    solid_angle = np.where(solid_angle > 0.0, solid_angle, 1.0)
    # As in core, both directions of travel share the bins.
    by_direction = tally.flux[index].reshape(2, *shape)
    flux = by_direction.sum(axis=0)
    pattern = FarFieldPattern(
        intensity=flux / solid_angle[:, None],
        theta=theta,
        phi=(np.arange(shape[1]) + 0.5) * d_phi - 180.0,
        total_flux=flux.sum(),
        num_rays_hit=tally.hits[index],
        flux=flux,
        flux_sq=tally.square[index].reshape(2, *shape).sum(axis=0),
        num_rays_launched=num_rays,
    )
    # Not an argument: core versions before IR schema 6 do not have it.
    pattern.backward_flux = float(by_direction[1].sum())
    return pattern


def _irradiance_map(
    sensor: SensorIR, tally: ForwardTally, index: int, num_rays: int, data: Any
) -> IrradianceMap:
    """Build the image of one detector; ``data`` may carry an autograd graph."""
    plane = _plane_coordinates(sensor)
    shape = (plane.y.size, plane.x.size)
    return IrradianceMap(
        irradiance=tally.flux[index].reshape(shape) / plane.pixel_area,
        x_coords=plane.x,
        y_coords=plane.y,
        total_flux=data.sum(),
        num_rays_hit=tally.hits[index],
        data=data,
        flux_sq=tally.square[index].reshape(shape),
        num_rays_launched=num_rays,
    )


_BUILDERS = {
    "irradiance": _irradiance_map,
    "spectral": _spectral_result,
    "far_field": _far_field_pattern,
}


def _detector_diagnostic(
    name: str, image: DetectorResult, num_rays: int
) -> DetectorDiagnostic:
    """Judge whether a detector image is converged."""
    # As in core, the wavelength bins of a pixel do not count separately.
    num_pixels = math.prod(image.flux_sq.shape[:2])
    mean_hits = image.num_rays_hit / num_pixels
    error = image.relative_error
    lit = error[np.isfinite(error)]
    return DetectorDiagnostic(
        name=name,
        num_rays_hit=image.num_rays_hit,
        num_pixels=num_pixels,
        mean_hits_per_pixel=mean_hits,
        undersampled=mean_hits < _UNDERSAMPLED_HITS_PER_PIXEL,
        rays_needed_for_5pct=(
            int(num_rays * _TARGET_HITS_PER_PIXEL / mean_hits) if mean_hits else None
        ),
        median_relative_error=float(np.median(lit)) if lit.size else None,
    )


def build_result(
    ir: SceneIR,
    tally: ForwardTally,
    variant: Variant,
    images: Sequence[Any] | None = None,
) -> SimulationResult:
    """Assemble the result of a trace.

    Args:
        ir: The traced scene.
        tally: Totals from :func:`~optiland_drjit.forward.trace_forward`.
        variant: Dr.Jit target that ran, for the report.
        images: Flat flux tensor of each detector that carries an autograd
            graph. Defaults to the images in ``tally``. Only irradiance detectors
            use them.

    Returns:
        Detector maps, the energy ledger and diagnostics.
    """
    num_rays = sum(tally.rays_per_emitter)
    images = _default_images(tally) if images is None else images
    detectors: dict[str, Any] = {}
    diagnostics = []
    for i, sensor in enumerate(ir.sensors):
        name = sensor.name or f"detector_{i}"
        image = _BUILDERS[sensor.kind](sensor, tally, i, num_rays, images[i])
        detectors[name] = image
        diagnostics.append(_detector_diagnostic(name, image, num_rays))

    recorded = [float(flux.sum()) for flux in tally.flux]
    detected = float(sum(recorded))
    tapped = float(
        sum(f for f, s in zip(recorded, ir.sensors, strict=True) if not s.absorb)
    )
    ended = {status: float(tally.ended[status]) for status in RayStatus}
    if has_path_filters(ir):
        # Detectors on one plane may read a ray several times, and it may end
        # there unread. What was read beyond the rays that ended was tapped.
        tapped = max(0.0, detected - ended[RayStatus.DETECTED])
    lost = ended[RayStatus.DEPTH_LIMIT] + ended[RayStatus.ROULETTE]
    accounted = (
        (detected - tapped)
        + ended[RayStatus.FILTERED]
        + ended[RayStatus.ABSORBED]
        + ended[RayStatus.ESCAPED]
        + lost
        + tally.coating_loss
        + tally.bulk_loss
    )

    def fraction(flux: float) -> float:
        return flux / tally.flux_in if tally.flux_in > 0.0 else 0.0

    # Core versions without path signatures do not have these fields.
    path_fields = (
        {}
        if tally.paths is None
        else {
            "paths": tally.paths.result,
            "total_flux_filtered": ended[RayStatus.FILTERED],
        }
    )
    imbalance = fraction(abs(tally.flux_in - accounted))
    return SimulationResult(
        detectors=detectors,
        num_rays_total=num_rays,
        num_rays_absorbed=int(tally.ended_count[RayStatus.ABSORBED]),
        num_rays_escaped=int(tally.ended_count[RayStatus.ESCAPED]),
        num_rays_flux_killed=int(tally.ended_count[RayStatus.ROULETTE]),
        num_rays_depth_killed=int(tally.ended_count[RayStatus.DEPTH_LIMIT]),
        total_flux_in=tally.flux_in,
        total_flux_detected=detected,
        total_flux_tapped=tapped,
        total_flux_absorbed=ended[RayStatus.ABSORBED],
        total_flux_coating=tally.coating_loss,
        total_flux_bulk_absorbed=tally.bulk_loss,
        total_flux_escaped=ended[RayStatus.ESCAPED],
        total_flux_lost=lost,
        flux_conservation_error=imbalance,
        trace_time_sec=tally.elapsed,
        diagnostics=Diagnostics(
            depth_truncated_flux_fraction=fraction(ended[RayStatus.DEPTH_LIMIT]),
            rr_killed_flux_fraction=fraction(ended[RayStatus.ROULETTE]),
            coating_loss_flux_fraction=fraction(tally.coating_loss),
            flux_conservation_error=imbalance,
            unreached_geometry=tuple(
                prim.name or f"component_{i}"
                for i, prim in enumerate(ir.primitives)
                if not tally.surface_hit[i]
            ),
            detectors=tuple(diagnostics),
            engine=f"drjit ({variant})",
        ),
        **path_fields,
    )
