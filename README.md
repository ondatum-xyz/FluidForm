# FluidForm

<p align="center">
  <img width="49%" alt="FluidForm — gyroid TPMS heat exchanger with hot and cold fluid labyrinths, a glass wall and a cut-away housing, light theme" src="Renders/Light.png" />
  <img width="49%" alt="FluidForm — gyroid TPMS heat exchanger with hot and cold fluid labyrinths, a glass wall and a cut-away housing, dark theme" src="Renders/Dark.png" />
</p>
<p align="center"><em>The scene above is <a href="Examples/Advanced/example_heat_exchanger.py">example_heat_exchanger.py</a> (also runnable as <code>python main.py</code>), a graded-gyroid counterflow heat exchanger, path traced in FluidForm's Light and Dark themes via <a href="Renders/generate_renders.py">Renders/generate_renders.py</a>.</em></p>

**GPU-accelerated implicit geometry for 3D printing and visualisation.**

FluidForm is a Python library for building solid geometry out of math instead of triangles. Every shape — a box, a Gyroid lattice, an imported STL — is represented as a Signed Distance Field (SDF) and evaluated in real time on the GPU. Combine primitives, TPMS infills, and meshes with boolean CSG, then watch the result update live in a progressive GPU path tracer with physically-based materials. The window's renderer is WGSL on [wgpu](https://github.com/pygfx/wgpu-py); [Taichi](https://taichi-lang.org/) still runs the Taichi window, the voxel bakes and the grid edits' storage. Headless, `scene.render_image()` / `scene.save_image(path)` path-trace an image.

It's built for two audiences at once: engineers who need precise, printable lattice infill and CSG for additive manufacturing, and anyone who wants an interactive, code-first alternative to a mesh modeller.

---

## Why implicit geometry?

- **No topology to manage.** Booleans, blends, and lattices are just SDF math — no mesh cleanup, no non-manifold errors.
- **Infinite resolution.** Geometry is evaluated analytically at render time, then only meshed (via marching cubes) when you actually need an STL.
- **Physically accurate infill.** TPMS lattices (Gyroid, Schwarz P/D, Lidinoid, Neovius, …) are the same surfaces used in real AM lattice design — not an approximation.
- **Everything is live.** Change a parameter, drag a slider, and the GPU ray marcher redraws at interactive frame rates.

---

## Installation

```bash
git clone https://github.com/GibbinsJosh/FluidForm.git
cd FluidForm
pip install -e .
```

To use a tagged version from another project without cloning:

```bash
pip install "fluidform @ git+https://github.com/GibbinsJosh/FluidForm@v0.2.0"
```

FluidForm isn't on PyPI yet; [Docs/RELEASE_ROADMAP.md](Docs/RELEASE_ROADMAP.md) is the plan for getting there.

**Requirements:** Python 3.10–3.13 and, for interactive rendering, a GPU that wgpu can drive (Metal, Vulkan or Direct3D 12). The window is a WGSL path tracer in a wgpu window; scenes it can't draw yet (point clouds, a field, a `direct_sdf` part) open Taichi's window instead, as does `Scene(backend="taichi")` or `FLUIDFORM_BACKEND=taichi`. Taichi picks its own backend at startup; `fluidform.init(arch=ti.cpu)` runs the Taichi side on the CPU (slower, no GPU needed).

**What's tested where:** CI runs the test suite on Taichi's CPU backend (Linux, Python 3.10–3.13, and at the minimum dependency versions) and an install-and-export smoke test on Linux, Windows and macOS. Hosted CI has no GPU, so the GPU backends are tested only on macOS/Metal by hand; CUDA and Vulkan are untested. Reports from those platforms are welcome.

---

## Quickstart

```python
import taichi as ti
from fluidform import Box, Gyroid, Scene, BuildVolume, MaterialsLibrary

mat = MaterialsLibrary()

box    = Box(center=ti.Vector([0, 25, 0]), bounds=ti.Vector([20, 20, 20]))
gyroid = Gyroid(period=10.0, thickness=0.8, lattice_type='skeletal')
part   = box.intersection(gyroid)
part.material = mat.copper

bv = BuildVolume(center=[0, 25, 0], size=[60, 60, 60])
scene = Scene(name="Hello FluidForm", res=(1280, 720),
              build_volume=bv, show_controls=True, objects=[part])
scene.start()
```

Everything public is importable from `fluidform` directly. The pre-0.2
module names (`fluidform.SceneRenderer`, `fluidform.Primitives`, ...) still
import, with a `DeprecationWarning`; use `fluidform.scene_renderer` etc. or
the top-level names instead.

```bash
python main.py
```

For everything else — the full primitive and lattice catalogue, materials, mesh import/export, fields, fluid simulation, the controls panel, and 20+ runnable examples — see **the [Wiki](https://github.com/GibbinsJosh/FluidForm/wiki)**.

---

## What's in the box

| | |
|---|---|
| **Geometry** | 25+ SDF primitives, boolean CSG (union/subtract/intersect + smooth blends), domain warps (twist/bend/shear/tile/pattern) |
| **Lattices** | Gyroid, Schwarz P/D, Lidinoid, Neovius, Fischer–Koch, Split-P, GridLattice — skeletal or sheet, Cartesian/cylindrical/polar |
| **Materials** | PBR (metallic, roughness, IOR, alpha, emissivity), 18 built-in presets, procedural surface roughening |
| **Import / export** | STL, OBJ, 3MF, glTF → SDF voxel grid; SDF → STL / multi-material STL via marching cubes |
| **Simulation** | Point-cloud density fields that drive infill thickness; SPH-style particle fluid with SDF collision |
| **Rendering** | GPU ray marcher, BVH acceleration, two modes — instant raster and a progressive multi-bounce path tracer |
| **UI** | Built-in controls panel (rendering, lighting, slicing, per-object, materials, fields, fluid) with typed numeric entry and live readouts — no code changes needed to tweak a scene |

See the [Wiki Home](https://github.com/GibbinsJosh/FluidForm/wiki) page for a full tour, or jump straight to [Examples](Examples/README.md) for 20+ runnable scenes.

---

## Controls

| Input | Action |
|-------|--------|
| `LMB drag` | Orbit camera |
| `Shift + LMB` / `MMB` | Pan |
| `RMB drag` / wheel | Zoom (the wheel needs the WGSL window; over the panel it scrolls the panel) |
| `R` | Reset camera |
| `O` | Toggle auto-orbit |
| `B` | Cycle out-of-bounds mode |
| `L` / `P` | Toggle bounding box / floor |
| `G` | Toggle reference objects |
| `ESC` | Quit |

The **Controls panel** (`show_controls=True`) exposes rendering quality, lighting, slicing, per-object toggles, and more live — see [Controls Panel](https://github.com/GibbinsJosh/FluidForm/wiki/Controls-Panel) on the wiki.

---

## Using FluidForm as a library

- **Taichi initialisation.** Importing `fluidform` doesn't initialise Taichi.
  It's initialised on first use (the first `Scene`, primitive or mesh) with
  `arch=ti.gpu, offline_cache=True`, unless your application has already
  called `ti.init()`. To pick the backend yourself, call
  `fluidform.init(arch=ti.cpu)` (any `ti.init` keyword) before creating anything.
- **Logging.** Messages go to the `fluidform` logger and are silent by default
  in headless use. Configure `logging` as usual, or call
  `fluidform.enable_console_logging()`. A windowed `Scene` turns console
  logging on itself so startup progress is visible.
- **First run is slow.** The WGSL window compiles in a second or two; Taichi's
  kernels (headless rendering, the Taichi window) JIT-compile on first use,
  tens of seconds for the ray tracer, and the offline cache makes later runs fast.
- **Hard limits.** 128 objects per scene; BVH traversal is 16 levels deep
  (the builder keeps within it); Taichi allows 512 SNode trees per process
  and each `Scene` uses about two, so a process can create roughly 250 scenes.

---

## License

Apache License 2.0; see [LICENSE](LICENSE). The bundled IBM Plex fonts are
under the SIL Open Font License ([OFL.txt](fluidform/assets/Fonts/OFL.txt)).
