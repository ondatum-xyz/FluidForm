# Installation

## Requirements

- Python 3.10–3.13
- A GPU with a CUDA, Metal (macOS), or Vulkan backend. [Taichi](https://taichi-lang.org/) auto-selects the best available backend at startup — you don't configure this yourself.

## Install

```bash
git clone https://github.com/GibbinsJosh/FluidForm.git
cd FluidForm
pip install -e .
```

This installs FluidForm in editable mode, plus the dependencies listed in `setup.cfg` (`requirements.txt` pins the exact versions of the tested environment) — notably `taichi`, `numpy`, `trimesh`, `scikit-image` (marching cubes), and `Pillow` (voxel slice export).

## Verify it works

```bash
python main.py
```

This runs the demo scene at the top of the README — the graded-gyroid heat exchanger, which lives in `Examples/Advanced/example_heat_exchanger.py` (`main.py` is a shim for it). The first run compiles its kernels, so expect around ten seconds before the window is interactive. If a window opens and you can orbit the camera with the left mouse button, the install is good.

## First-run compile time

Taichi JIT-compiles kernels the first time they run. Taichi is initialised on first use (the first `Scene` or object that allocates GPU fields) with `ti.init(arch=ti.gpu, offline_cache=True)` unless you called `fluidform.init(...)` first, and `offline_cache=True` means the compiled kernels are cached to disk — the **first** run after a fresh install (or after editing `fluidform/` source) is slow; subsequent runs are fast. Switching into Ray Trace mode compiles its own kernel on demand the first time you use it (see [Rendering Modes](Rendering-Modes)).

## Troubleshooting

- **No window appears / crashes on startup** — your GPU driver likely doesn't expose a backend Taichi can use. Check `ti.init()` output in the terminal for the backend it picked.
- **Slow first frame** — expected; see "First-run compile time" above.
- **`ModuleNotFoundError` for `trimesh`/`skimage`/`PIL`** — these are required dependencies; reinstall with `pip install -e .` (or `pip install -r requirements.txt` for the exact tested versions).
