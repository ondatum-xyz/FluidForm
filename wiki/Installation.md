# Installation

FluidForm is on [PyPI](https://pypi.org/project/fluidform/): `pip install fluidform`. Install from a clone of the repository instead to run the examples or work on FluidForm itself (below).

## Requirements

| Requirement | Detail |
|---|---|
| Python | 3.11 or newer (`python_requires = >=3.11`; 3.11 to 3.14 are the declared versions). 0.4.x was the last series for 3.10. |
| GPU, for rendering only | Any adapter that [wgpu](https://github.com/pygfx/wgpu-py) can open: Metal (macOS), Vulkan (Linux, Windows) or Direct3D 12 (Windows) |
| GPU, for everything else | None. Building geometry, `obj.evaluate(points)`, voxel bakes and mesh export run on NumPy without one. When wgpu finds an adapter, large grids (export, voxelising, printability) are sampled on the GPU instead, with the same values |

The renderer is tested on Metal (Apple Silicon) by CI on a self-hosted Mac: on pull requests labelled `gpu`, on
every push to main and weekly. Vulkan and Direct3D 12 are tested
by CI on the software adapters of GitHub's hosted runners, Mesa's lavapipe on Linux and Microsoft's WARP on
Windows: the GPU suites and the golden images pass on both. That checks the shader translation and the backends'
limits, not vendor drivers or speed; reports from real Vulkan and Direct3D 12 GPUs are welcome.

On Windows, Direct3D 12 shaders compile with DXC (`dxcompiler.dll`), which FluidForm finds in the Windows SDK, in
wgpu's own resources or at `FLUIDFORM_DXC_PATH`. wgpu's fallback compiler, FXC, builds shaders that lose the device
on some scenes, so FluidForm warns when DXC is missing; install the Windows SDK or use Vulkan
(`WGPU_BACKEND_TYPE=Vulkan`). A machine with no GPU renders on a software adapter, if one is installed.

`pip` installs these dependencies (from `setup.cfg`):

| Package | Minimum | Used for |
|---|---|---|
| `numpy` | 1.24 | All geometry evaluation |
| `scipy` | 1.12 | Fast voxelisation in mesh import |
| `scikit-image` | 0.21 | Marching cubes (STL export) |
| `trimesh` | 4.0 | Mesh import |
| `lxml` | 4.9.3 | 3MF import through trimesh |
| `rtree` | 1.0.1 | Signed distance to an imported mesh |
| `Pillow` | 13.0 | Panel text, loading screen, `Scene.save_image` |
| `imageio` | 2.30 | `Scene.load_hdri` |
| `wgpu` | 0.31 | The renderer |
| `rendercanvas` | 2.7 | The window |
| `glfw` | 2.9 | The window |

There is no Taichi dependency. Versions before 0.4 used Taichi; 0.4.0 removed it.

## Install

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install fluidform
```

That installs the latest release from PyPI (0.5.0 was the first there). An older version installs from its git tag, for example `pip install "fluidform @ git+https://github.com/ondatum-xyz/FluidForm@v0.4.2"`.

The examples in `Examples/` are in the repository, not the package: to run them, or to work on FluidForm itself, install from a clone instead:

```bash
git clone https://github.com/ondatum-xyz/FluidForm.git
cd FluidForm
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e .
```

`pip install -e .` installs the package in editable mode, so the clone is the installed code. The examples in `Examples/` are part of the clone, not of the installed package.

To use an unreleased commit or tag without keeping a clone:

```bash
pip install "fluidform @ git+https://github.com/ondatum-xyz/FluidForm@main"
```

Four optional extras exist:

- `pip install "fluidform[denoise]"` adds `pyoidn` (Intel Open Image Denoise, about 50 MB) for [denoised renders](Rendering-Modes.md#denoising).
- `pip install "fluidform[medical]"` adds `pydicom` and `nibabel` for compressed DICOM and NIfTI-2 scans ([Medical Imaging](Medical-Imaging.md)); the built-in readers cover uncompressed DICOM and NIfTI-1.
- `pip install "fluidform[slang]"` adds `slangpy` for the Slang backend of the SDF IR. Nothing in this manual needs it.
- `pip install "fluidform[edt]"` adds `edt` for faster distance transforms, which speeds up the [minimum feature size check](Printability.md#minimum-feature-size) and [lattice metrology](Infills-and-Lattices.md#measuring-a-lattice) on large grids. Lattice metrology gives identical results with it; the feature size check's distances agree to about seven significant figures. `edt` is licensed LGPL-3.0-or-later, unlike FluidForm (Apache-2.0); it is only ever an optional extra.

## Verify the install

Check each layer in turn. Stop at the first one that fails and see [Troubleshooting](#troubleshooting).

**1. The package imports and evaluates geometry (no GPU needed).**

```python
import numpy as np
import fluidform
from fluidform import Sphere

print(fluidform.__version__)
ball = Sphere(center=(0, 0, 0), radius=2)
print(ball.evaluate(np.array([[3.0, 0.0, 0.0]])))    # [1.]: one unit outside the surface
```

**2. wgpu finds a GPU adapter.**

```python
import wgpu

adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
print(adapter.info)      # backend_type is Metal, Vulkan or D3D12
```

**3. The renderer works without a window.**

```python
from fluidform import Camera, Scene, Sphere

ball = Sphere(center=(0, 0, 0), radius=2, color=(0.8, 0.3, 0.2))
scene = Scene(objects=[ball], headless=True, res=(320, 180),
              camera=Camera(pos=(0, 3, 9), target=(0, 0, 0)))
scene.save_image("check.png", samples=16)
```

This writes `check.png`, a small path-traced picture of a sphere.

**4. A window opens.**

```bash
python Examples/Basic/example_primitives.py
```

A window shows a gallery of the built-in shapes. Drag with the left mouse button to orbit. Press `Esc` to quit.

`python main.py` from the repository root runs the scene shown in the README, a gyroid heat exchanger. `main.py` is a shim for `Examples/Advanced/example_heat_exchanger.py`. It does more geometry work before the window opens than the basic examples do.

## What happens on first run

- **Importing `fluidform` starts nothing.** Names are loaded on first use and no GPU device is opened.
- **The GPU is opened when a scene first renders.** A windowed `Scene` opens its window in the constructor. A headless `Scene` opens the GPU on its first `render()`, `precompile()` or `render_image()` call.
- **Shaders are compiled on every start.** The renderer generates WGSL for the scene and compiles it when the scene first renders. A window shows a loading screen ("Compiling the WGSL renderer") while this happens, and the console prints `WGSL renderer ready` with the time taken. There is no on-disk cache, so the first run and later runs behave the same.
- **A windowed scene prints to the console.** It prints a banner and the FluidForm and wgpu versions. A headless scene is silent. Call `fluidform.enable_console_logging()` to see the same messages, or configure the `fluidform` logger with the standard `logging` module.
- **`fluidform.init()` is gone.** It did nothing since 0.4.0 and warned. Delete the call from scripts written for older versions.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `pip install` refuses to install | The Python version is below 3.11. Create the virtual environment with a newer interpreter. |
| `RuntimeError: the window needs wgpu (with a GPU adapter), rendercanvas and glfw` | Raised when a windowed `Scene` is created and wgpu cannot find an adapter, or `rendercanvas` or `glfw` is missing. Run verification step 2. Update the GPU driver, or on Linux install a Vulkan driver. |
| `RuntimeError: the WGSL renderer can't render this scene (no wgpu adapter)` | The same cause on a headless scene. The error appears at the first render, not at construction. |
| Rendering is very slow on a machine with no GPU | Expected: wgpu has fallen back to a software adapter (Mesa's lavapipe on Linux, WARP on Windows; `adapter.info` in verification step 2 shows `adapter_type` `CPU`). The images are the same, many times slower. `evaluate`, voxelisation and export do not need a GPU at all. |
| Nothing renders on a machine with no GPU (a no-adapter `RuntimeError`) | No software adapter is installed either. On Linux install Mesa's Vulkan drivers (`mesa-vulkan-drivers`, which include lavapipe); Windows ships WARP. macOS has no software adapter. Geometry, `evaluate`, voxelisation and export still work without one. |
| `ValueError` mentioning `backend='taichi'` | The script passes `backend="taichi"` to `Scene`. Remove the argument. The WGSL path tracer is the only renderer. |
| `DirectSDFError` (a `TypeError`) when an object enters a scene | The class defines its own Taichi `SDF` method, which FluidForm can no longer evaluate. Rewrite it as described in [Custom SDFs](Custom-SDFs.md). |
| `DeprecationWarning: 'fluidform.SceneRenderer' is deprecated` | The script imports a pre-0.2 module name. Import from the top-level package: `from fluidform import Scene`. |
| `ModuleNotFoundError: No module named 'taichi'` | The script is written for a version before 0.4 and imports Taichi itself. Remove `import taichi`, `ti.init(...)` and `ti.Vector(...)`. Pass tuples for vectors, or use `fluidform.vec3`. |

## Next

Go to the [Quickstart](Quickstart.md).
