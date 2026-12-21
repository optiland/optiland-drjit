"""Throughput of a forward trace and of a gradient step.

Runs one Dr.Jit variant per invocation, for example::

    python scripts/benchmark_reference.py --variant cuda --rays 1e7

Each repetition builds the scene again and uses a new seed, as an optimizer does.
Two times are printed. "total" is wall clock for the whole step. "engine" is the
part spent in this package; the rest is Optiland building, checking and lowering
the scene, which does not depend on the number of rays. Run it on an idle
machine: laptop GPU clocks change results by a factor of two.
"""

from __future__ import annotations

import argparse
import time
from typing import TYPE_CHECKING

import numpy as np
import optiland.backend as be
import torch
from optiland.coordinate_system import CoordinateSystem
from optiland.geometries.bspline_sag import BSplineSagGeometry
from optiland.materials import IdealMaterial
from optiland.nonsequential import (
    CollimatedSourceConfig,
    IrradianceDetectorConfig,
    LensConfig,
    NSQMaterial,
    NSQScene,
    Spectrum,
    SurfaceConfig,
)
from optiland.nonsequential.testing.scenes import lens_scene

from optiland_drjit import DrJitBackend

if TYPE_CHECKING:
    from collections.abc import Callable

_REPETITIONS = 5
_MAX_DEPTH = 16


def freeform_scene(coefficients: torch.Tensor) -> NSQScene:
    """Build a plano-freeform lens that images onto 256 x 256 pixels.

    Args:
        coefficients: B-spline control net of the back face [mm].

    Returns:
        The scene.
    """
    face = BSplineSagGeometry(
        CoordinateSystem(),
        radius=np.inf,
        domain=(-6.0, 6.0, -6.0, 6.0),
        coefficients=coefficients,
        aperture_radius=5.0,
    )
    scene = NSQScene()
    source = CollimatedSourceConfig(
        spectrum=Spectrum.monochromatic(0.55), total_flux=1.0, aperture_radius=3.5
    )
    lens = LensConfig(
        r1=np.inf,
        r2=np.inf,
        thickness=5.0,
        material=NSQMaterial(optiland_material=IdealMaterial(n=1.5)),
        front_aperture_radius=5.0,
        back_aperture_radius=5.0,
        back=SurfaceConfig(geometry=face),
    )
    detector = IrradianceDetectorConfig(
        width=12.0,
        height=12.0,
        num_pixels_x=256,
        num_pixels_y=256,
        splat="gaussian",
        splat_sigma=0.6,
    )
    scene.add_source("S", CoordinateSystem(z=-10.0), source)
    scene.add_lens("L", CoordinateSystem(z=0.0), lens)
    scene.add_detector("D", CoordinateSystem(z=15.0), detector)
    return scene


def measure(step: Callable[[int], float]) -> tuple[float, float, float]:
    """Time a step that returns the seconds it spent in the engine.

    Args:
        step: Function of the seed.

    Returns:
        ``(first, total, engine)`` in seconds: the first call, which may compile
        kernels, and the medians over the later calls.
    """
    totals, engines = [], []
    for seed in range(_REPETITIONS + 1):
        start = time.perf_counter()
        engines.append(step(seed))
        totals.append(time.perf_counter() - start)
    return totals[0], float(np.median(totals[1:])), float(np.median(engines[1:]))


def main() -> None:
    """Run both benchmarks and print one line for each."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=["cuda", "llvm"], required=True)
    parser.add_argument("--rays", type=float, default=1e6)
    args = parser.parse_args()
    rays = int(args.rays)
    backend = DrJitBackend(args.variant)

    def forward(seed: int) -> float:
        result = lens_scene().trace(
            rays, max_depth=_MAX_DEPTH, seed=seed, backend=backend
        )
        return result.trace_time_sec

    def gradient(seed: int) -> float:
        net = torch.zeros((64, 64), requires_grad=True)
        result = freeform_scene(net).trace(
            rays, max_depth=_MAX_DEPTH, seed=seed, backend=backend
        )
        loss = torch.sum(result.detectors["D"].data ** 2)
        start = time.perf_counter()
        loss.backward()
        net.grad.cpu()
        return result.trace_time_sec + time.perf_counter() - start

    for name, step in (("forward", forward), ("gradient step", gradient)):
        if step is gradient:
            be.set_backend("torch")
            be.set_device("cuda" if args.variant == "cuda" else "cpu")
            be.grad_mode.enable()
            torch.set_default_device(be.get_device())
        first, total, engine = measure(step)
        print(
            f"{args.variant} {name}, {rays:.0e} rays: engine {engine:.3f} s "
            f"({rays / engine / 1e6:.0f} M rays/s), total {total:.3f} s, "
            f"first call {first:.2f} s"
        )


if __name__ == "__main__":
    main()
