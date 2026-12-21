# optiland-drjit

Dr.Jit CPU (LLVM) and GPU (CUDA) backend plugin for [Optiland](https://github.com/optiland/optiland) non-sequential ray tracing, with Path Replay Backpropagation (PRB) for large-scale differentiable optics.

> **Status:** Early setup (P0 spike / P1 skeleton).

## Installation (Development)

```powershell
uv venv --python 3.13 .venv
.venv\Scripts\python.exe -m pip install -e ".[dev]"
# Or with uv:
uv pip install --python .venv\Scripts\python.exe -e ".[dev]" -e C:\Users\kdani\Documents\Python_Scripts\optiland
```

### LLVM Backend Note

On systems without a CUDA-capable NVIDIA GPU, Dr.Jit falls back to its LLVM CPU backend, which requires a system LLVM shared library (`DRJIT_LIBLLVM_PATH` if not on the default library search path).

## Testing & Linting

```powershell
.venv\Scripts\python.exe -m pytest -m "not gpu"
.venv\Scripts\python.exe -m ruff check .
.venv\Scripts\python.exe -m ruff format --check .
```
