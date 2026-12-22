# optiland-drjit

A [Dr.Jit](https://drjit.readthedocs.io) backend for [Optiland](https://github.com/optiland/optiland) non-sequential ray tracing. It compiles a scene into one GPU (CUDA) or CPU (LLVM) kernel, and it computes gradients of detector images with respect to surface shape by replaying the traced paths.

> **Status:** unreleased. It needs an Optiland version with the non-sequential backend registry (IR schema 3 to 6), which is newer than the 0.7.0 release.

## Use

Installing the package registers the backend. Existing scenes need no change:

```python
result = scene.trace(num_rays=10_000_000, backend="drjit")  # CUDA, else LLVM
result = scene.trace(num_rays=10_000_000, backend="auto")   # fastest backend that supports the scene
```

To choose the target, pass an instance: `backend=DrJitBackend("llvm")`.

With `backend="drjit"`, a scene that uses an unsupported feature raises `UnsupportedSceneError` with a list of every problem. With `backend="auto"` it runs on Optiland's reference engine instead, and `result.diagnostics.engine` says why. No feature is ignored silently.

## What is supported

| | Supported | Not yet |
|---|---|---|
| Surfaces | plane, annulus, conic, sphere, frustum, bicubic B-spline sag | other freeforms, meshes |
| Interactions | Fresnel, tabulated coatings and mirrors, absorption | bounded splitting |
| Scattering | specular, Lambertian, Harvey-Shack and tabulated BSDFs, reflective and transmissive | |
| Sources | collimated, point, extended, IES files; line spectra | ray files |
| Detectors | irradiance and spectral with hard, bilinear or Gaussian splat; far field | ray database |
| Paths | signatures and ranking (`paths=True`), detector path filters | path recording (`record_paths`) |

Results agree with the NumPy reference engine statistically, not bit for bit: random numbers are identical, but geometry is computed in float32. The energy ledger and images are accumulated in float64.

Path signatures need an Optiland version with IR schema 5. `result.paths` holds the same object as with the reference engines, and path filters also work with gradients. `point_source_transmittance` runs entirely on this backend. `ghost_analysis` needs `backend="auto"`: its first pass, which finds and ranks the ghosts, runs here, and its second pass stores rays in a ray database, so it runs on the reference engine.

A tabulated BSDF is read from the file that the scene names, at the time of the trace. The file must still be there, and it needs at least two angles of incidence.

IES sources need an Optiland version with IR schema 6. `FarFieldPattern.to_ies` refuses the far-field results of this backend, because they do not say from which side the light arrived. To export an IES file, trace with a reference engine.

## Gradients

In Torch mode, the images of irradiance detectors carry an autograd graph to these parameters: radius and conic constant, B-spline coefficients, source flux, the scatter fraction of a surface, and the `to_world` matrices of the scene IR. `NSQOptimizationProblem` works unchanged. Any other tensor that requires a gradient is an error, including material and coating data. Spectral and far-field results are NumPy arrays, as with the reference engines, and carry no gradient.

Four limits to know about:

- Optiland detaches coordinate systems when it lowers a scene, so gradients of position and tilt do not reach `scene.trace()` yet. They work only for a scene IR that you build yourself.
- As in every method of this kind, the gradient misses light that enters or leaves an aperture as the surface moves.
- Directions sampled from a BSDF are detached, as in Optiland's Torch engine. Shape and placement gradients are therefore rejected where that would make them wrong. They work through a specular BSDF, and through a Lambertian one on a flat surface that is not itself differentiated.
- Use a `bilinear` or `gaussian` splat. A `hard` splat has no gradient with respect to where a ray lands.

Replay memory does not grow with the path length and hardly with the number of rays: 10 million rays through a 64 x 64 B-spline used less than 0.1 GB of GPU memory.

## Speed

From `scripts/benchmark_reference.py` on a laptop (RTX 3070 Laptop, Core i7-12700H), depth 16, with the scene rebuilt and a new seed on every repetition. The machine was idle, and each row is one run. Short runs vary with the GPU clock: the engine time of the first row was between 0.006 s and 0.016 s in repeated runs. A hot or busy laptop took up to about twice as long. The figures need an Optiland that passes its lowered scene to the backend (`accepts_ir`), which is not released yet. With an older one, the total of the 1e6 gradient step on CUDA is about 0.13 s longer.

| Target | Task | Rays | Engine | Total |
|---|---|---|---|---|
| CUDA | forward, lens | 1e6 | 0.016 s | 0.045 s |
| CUDA | forward, lens | 1e7 | 0.023 s | 0.030 s |
| CUDA | gradient step, 64 x 64 B-spline | 1e6 | 0.027 s | 0.090 s |
| CUDA | gradient step, 64 x 64 B-spline | 1e7 | 0.133 s | 0.208 s |
| LLVM | forward, lens | 1e6 | 0.068 s | 0.084 s |
| LLVM | gradient step, 64 x 64 B-spline | 1e6 | 0.455 s | 0.502 s |

"Engine" is the time in this package. "Total" adds what Optiland needs to build, check and lower the scene, which does not depend on the number of rays. The first call compiles the kernels, which takes up to three seconds the first time. Later calls reuse them, also when the seed or any parameter value changes.

## Install for development

```powershell
uv venv --python 3.13 .venv
uv pip install --python .venv -e ".[dev]" -e path\to\optiland
```

Gradients need PyTorch, which the `gradients` extra installs. The CPU target needs the LLVM shared library. If Dr.Jit does not find it, set `DRJIT_LIBLLVM_PATH`, for example to `C:\Program Files\LLVM\bin\LLVM-C.dll`.

```powershell
.venv\Scripts\python.exe -m pytest -m "not gpu"
.venv\Scripts\python.exe -m pytest -m gpu
.venv\Scripts\python.exe -m ruff check .
.venv\Scripts\python.exe -m ruff format --check .
```

## How it works

`backend.py` receives a scene and its `SceneIR`, or lowers the scene itself if Optiland did not pass one, and checks it (`support.py`, `parameters.py`). `scene.py` uploads it. `kernel.py` holds the only bounce loop. The forward trace (`forward.py`) and the gradient replay (`prb.py`) both run that loop and differ only in what they do at a detector. `signatures.py` tracks paths and evaluates filters, in traces that need it, and `path_log.py` adds up the flux of each path after every launch. To add a surface, source or splat, implement the base class and add it to the registry in the same module.
