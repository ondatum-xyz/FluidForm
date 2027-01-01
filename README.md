<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ondatum-xyz/FluidForm/main/Docs/brand/wordmark-dark-transparent.png">
    <img width="420" alt="FluidForm" src="https://raw.githubusercontent.com/ondatum-xyz/FluidForm/main/Docs/brand/wordmark-light-transparent.png">
  </picture>
</h1>

<p align="center">
  <img width="49%" alt="FluidForm — gyroid TPMS heat exchanger with hot and cold fluid labyrinths, a glass wall and a cut-away housing, light theme" src="https://raw.githubusercontent.com/ondatum-xyz/FluidForm/main/Renders/Light.png" />
  <img width="49%" alt="FluidForm — gyroid TPMS heat exchanger with hot and cold fluid labyrinths, a glass wall and a cut-away housing, dark theme" src="https://raw.githubusercontent.com/ondatum-xyz/FluidForm/main/Renders/Dark.png" />
</p>
<p align="center"><em>The scene above is <a href="https://github.com/ondatum-xyz/FluidForm/blob/main/Examples/Advanced/example_heat_exchanger.py">example_heat_exchanger.py</a> (also runnable as <code>python main.py</code>), a graded-gyroid counterflow heat exchanger, path traced in FluidForm's Light and Dark themes via <a href="https://github.com/ondatum-xyz/FluidForm/blob/main/Renders/generate_renders.py">Renders/generate_renders.py</a>.</em></p>

**GPU-accelerated implicit geometry for 3D printing and visualisation.**

FluidForm is a Python library for building solid geometry out of math instead of triangles. Every shape — a box, a Gyroid lattice, an imported STL — is represented as a Signed Distance Field (SDF) and evaluated in real time on the GPU. Combine primitives, TPMS infills, and meshes with boolean CSG, then watch the result update live in a progressive GPU path tracer with physically-based materials. Rendering is a WGSL path tracer on [wgpu](https://github.com/pygfx/wgpu-py); everything else (evaluating, baking, meshing, exporting) runs on NumPy, and samples its grids on the GPU when there is one. Headless, `scene.render_image()` / `scene.save_image(path)` path-trace an image.

It's built for two audiences at once: engineers who need precise, printable lattice infill and CSG for additive manufacturing, and anyone who wants an interactive, code-first alternative to a mesh modeller.

---

## Why implicit geometry?

- **No topology to manage.** Booleans, blends, and lattices are just SDF math — no mesh cleanup, no non-manifold errors.
- **Infinite resolution.** Geometry is evaluated analytically at render time, then only meshed (via marching cubes) when you actually need an STL.
- **Physically accurate infill.** TPMS lattices (Gyroid, Schwarz P/D, Lidinoid, Neovius, …) are the same surfaces used in real AM lattice design — not an approximation.
- **Everything is live.** Change a parameter, drag a slider, and the GPU path tracer redraws at interactive frame rates.

---

## Installation

```bash
pip install fluidform
```

That installs the latest release from [PyPI](https://pypi.org/project/fluidform/). The manual is at [fluidform.xyz](https://fluidform.xyz/).

To work on FluidForm itself, or to run the examples (they are in the repository, not the package):

```bash
git clone https://github.com/ondatum-xyz/FluidForm.git
cd FluidForm
pip install -e .
```

It is alpha software: the API can change between minor versions, and the [changelog](https://github.com/ondatum-xyz/FluidForm/blob/main/Docs/CHANGELOG.md) records what did.

**Requirements:** Python 3.11–3.14 and, for rendering, a GPU that wgpu can drive (Metal, Vulkan or Direct3D 12). The window and `Scene.render_image` are a WGSL path tracer on wgpu. Building geometry, `obj.evaluate(points)`, voxel bakes and STL/3MF/STEP export run on NumPy and need no GPU; with one, their grid sampling runs on it.

**What's tested where:** CI runs the test suite on macOS (Python 3.14 at the latest dependency versions on every pull request, Python 3.11 at the minimum ones weekly and before each release) and an install-and-export smoke test on Python 3.11 and 3.14. The GPU path (wgpu) is tested on Metal on a self-hosted Mac, and on Vulkan and Direct3D 12 through the software adapters (lavapipe, WARP) of GitHub's hosted runners. Reports from real Vulkan and Direct3D 12 GPUs are welcome.

---

## Quickstart

```python
from fluidform import Box, Gyroid, Scene, BuildVolume, MaterialsLibrary

mat = MaterialsLibrary()

box    = Box(center=(0, 25, 0), bounds=(20, 20, 20))
gyroid = Gyroid(period=10.0, thickness=0.8, lattice_type='skeletal')
part   = box.intersection(gyroid)
part.material = mat.copper

bv = BuildVolume(center=[0, 25, 0], size=[60, 60, 60])
scene = Scene(name="Hello FluidForm", res=(1280, 720),
              build_volume=bv, show_controls=True, objects=[part])
scene.start()
```

Positions, sizes and colours take any 3-sequence (tuple, list, NumPy array);
they're stored as `fluidform.Vec`, a small NumPy array with `.x/.y/.z`.
Everything public is importable from `fluidform` directly. The pre-0.2
module names (`fluidform.SceneRenderer`, `fluidform.Primitives`, ...) still
import, with a `DeprecationWarning`; use `fluidform.scene_renderer` etc. or
the top-level names instead.

```bash
python main.py
```

For everything else (the full primitive and lattice catalogue, materials, mesh import/export, fields, fluid simulation, the controls panel, and 35+ runnable examples) see **the [documentation](https://fluidform.xyz/)**: the manual and the API reference (source in [`wiki/`](https://github.com/ondatum-xyz/FluidForm/tree/main/wiki)).

---

## What's in the box

| | |
|---|---|
| **Geometry** | 25+ SDF primitives, boolean CSG (union/subtract/intersect + smooth blends), domain warps (twist/bend/shear/tile/pattern) |
| **Lattices** | Gyroid, Schwarz P/D, Lidinoid, Neovius, Fischer–Koch, Split-P, GridLattice — skeletal or sheet, Cartesian/cylindrical/polar |
| **Materials** | PBR (metallic, roughness, IOR, alpha, emissivity), 18 built-in presets, procedural surface roughening |
| **Import / export** | STL, OBJ, 3MF, glTF → SDF voxel grid; SDF → STL / multi-material STL via marching cubes |
| **Simulation** | Point-cloud density fields that drive infill thickness; SPH-style particle fluid with SDF collision |
| **Rendering** | GPU sphere tracing with BVH acceleration in a progressive multi-bounce path tracer (WGSL on wgpu) |
| **UI** | Built-in controls panel (rendering, lighting, slicing, per-object, materials, fields, fluid) with typed numeric entry and live readouts — no code changes needed to tweak a scene |

See the [documentation](https://fluidform.xyz/) for a full tour and the [API reference](https://fluidform.xyz/api/), or jump straight to [Examples](https://github.com/ondatum-xyz/FluidForm/blob/main/Examples/README.md) for 35+ runnable scenes.

## Advanced examples

<p align="center">
  <img width="100%" alt="Twelve path-traced parts, each cut away: a gyroid heat exchanger, a graded lattice midsole, a coral fuel-gas injector, a routed hydraulic manifold, a micromixer chip, a conformal-cooled core insert, a printed gearbox housing, a sand mould opened round its casting, a SCARA arm link, a graded bone scaffold and lattice cage, a lattice cold plate, and a vertebra from a CT scan with a gyroid core" src="https://raw.githubusercontent.com/ondatum-xyz/FluidForm/main/Renders/advanced_examples.jpg" />
</p>

Twelve parts in [Examples/Advanced](https://github.com/ondatum-xyz/FluidForm/tree/main/Examples/Advanced), each designed against the conventional way to make it, with a
report whose headline the tests check: a heat exchanger with more heat transfer for its ports and footprint, a midsole graded
from a pressure map, a fuel injector that mixes in less length, a manifold whose channels are routed by a solver, a
micromixer chip, a mould insert cooled by a conformal spiral, a gearbox housing lighter than a cast one, a sand mould
for a part known only from a scan, an arm link printed as a closed bone, a bone scaffold and implant cage whose pores are
measured, a cold plate with a thermal report, and a vertebra taken from a CT scan. Each runs headless with `--render PATH`;
[Renders/generate_advanced_gallery.py](https://github.com/ondatum-xyz/FluidForm/blob/main/Renders/generate_advanced_gallery.py) renders them all and tiles this sheet.

---

## Controls

| Input | Action |
|-------|--------|
| `LMB drag` | Orbit camera |
| `Shift + LMB` / `MMB` | Pan |
| `RMB drag` / wheel | Zoom (over the panel, the wheel scrolls the panel) |
| `R` | Reset camera |
| `O` | Toggle auto-orbit (hold it and turn the wheel for the speed) |
| `B` | Cycle out-of-bounds mode |
| `L` / `P` | Toggle bounding box / floor |
| `G` | Toggle reference objects |
| `ESC` | Quit |

The **Controls panel** (`show_controls=True`) exposes rendering quality, lighting, slicing, per-object toggles, and more live — see [Controls Panel](https://fluidform.xyz/Controls-Panel/) in the manual.

---

## Using FluidForm as a library

- **No runtime to initialise.** Importing `fluidform` starts nothing; the GPU
  is opened the first time something renders. (`fluidform.init()`, a no-op
  since 0.4, is removed: delete the call from older scripts.)
- **Logging.** Messages go to the `fluidform` logger and are silent by default
  in headless use. Configure `logging` as usual, or call
  `fluidform.enable_console_logging()`. A windowed `Scene` turns console
  logging on itself so startup progress is visible.
- **Startup.** The WGSL renderer compiles its shaders in a second or two
  when a scene first renders; there's no kernel cache to warm.
- **Custom shapes.** Write your own SDF as a `CustomSDF` (WGSL plus a NumPy
  twin); see [Docs/DIRECT_SDF_TO_IR.md](https://github.com/ondatum-xyz/FluidForm/blob/main/Docs/DIRECT_SDF_TO_IR.md).

---

## Contributing

Bug reports, and reports from Vulkan and Direct3D 12 GPUs, are the most
useful thing right now. [CONTRIBUTING.md](https://github.com/ondatum-xyz/FluidForm/blob/main/CONTRIBUTING.md) covers setting up,
running the tests and what a pull request needs;
[SECURITY.md](https://github.com/ondatum-xyz/FluidForm/blob/main/SECURITY.md) covers reporting a vulnerability privately.

---

## License

Apache License 2.0; see [LICENSE](https://github.com/ondatum-xyz/FluidForm/blob/main/LICENSE). The bundled IBM Plex fonts are
under the SIL Open Font License ([OFL.txt](https://github.com/ondatum-xyz/FluidForm/blob/main/fluidform/assets/Fonts/OFL.txt)).
