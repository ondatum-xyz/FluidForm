# FluidForm — Architecture

## Overview

FluidForm is a GPU-accelerated implicit geometry engine. Every shape is a **Signed Distance Field (SDF)**: a function `f(p) → ℝ` where negative values are inside the object and zero is the surface. Every shape is described as a tree of IR nodes (`fluidform/ir/`, see [SDF_IR.md](SDF_IR.md)) that runs as WGSL on the GPU through [wgpu](https://github.com/pygfx/wgpu-py) for rendering, and as NumPy (float64) on the CPU for everything else: evaluation, grid bakes, voxelising, meshing and export. Since 0.4.0 there is no Taichi.

The library is structured in four layers:

```
┌─────────────────────────────────────────────────────┐
│  Examples / User Scripts                            │
├─────────────────────────────────────────────────────┤
│  Scene / Renderer  (scene_renderer.py, viewer.py)   │
│  Controls UI       (controls/, custom-drawn)        │
├─────────────────────────────────────────────────────┤
│  Geometry Objects  (primitives, infills, mesh_object│
│                     geometry_object, references)    │
│  Fluid Simulation  (fluid_system.py)                │
│  Voxelizer         (voxelizer.py)                   │
├─────────────────────────────────────────────────────┤
│  SDF IR  (ir/): NumPy on the CPU, WGSL on wgpu      │
│          (Metal / Vulkan / Direct3D 12)             │
└─────────────────────────────────────────────────────┘
```

---

## Core Concepts

### Signed Distance Fields

Every object's SDF is its IR tree (`obj.to_ir()`): a function of a world-space point `p` that returns a signed distance, evaluated by `obj.evaluate(points)` on NumPy or emitted as WGSL. Boolean operations compose SDFs:

```
union(a, b)        = min(a, b)
subtraction(a, b)  = max(a, -b)
intersection(a, b) = max(a, b)       ← conservative, not exact
smooth_union(a, b) = smin(a, b, k)   ← polynomial smooth-min
```

> **Note on intersection:** `max(d1, d2)` is a valid conservative lower-bound for sphere tracing but not an exact SDF. It tends to underestimate the true surface distance when one SDF is large, causing the tracer to approach the surface more slowly than optimal.

### BVH Acceleration

Objects are organised into an Axis-Aligned Bounding Box Hierarchy (BVH). During sphere tracing, the BVH is traversed first to find the nearest candidate objects, then only those SDFs are evaluated. This reduces per-step cost from O(N) to O(log N).

BVH is rebuilt (median-split, O(N log N)) whenever objects are added/removed/moved. Guarded by `_bvh_dirty` flag — no-op on clean frames.

### Sphere Tracing (Ray Marching)

All rendering uses sphere tracing: advance the ray by `d = SDF(p)` at each step. Because `d` is a conservative lower bound, the ray cannot overshoot a surface. Convergence criterion: `d < 0.001` world units (configurable).

**Adaptive LOD:** An optional minimum step `lod_min = d_scene × 0.0015` kicks in once the ray has travelled > 3 units inside the scene AABB (`d_scene` = depth since AABB entry, **not** camera-to-scene distance). This prevents spending excessive iterations on sub-pixel lattice detail deep in the scene while preserving feature resolution near the entry.

> **Important:** `d_scene` (within-scene depth) is used, **not** `d_total` (camera-to-hit distance). Using `d_total` was the cause of a radial shading artifact on large scenes (the inflated min-step exceeded gyroid feature size at grazing angles).

---

## Module Map

### `fluidform/geometry_object.py`

Base class for all geometry. Defines:
- `Material` — a dataclass: `color`, `alpha`, `metallic`, `roughness`, `ior`, `diffusivity`, `emissivity`, `radiance`, `coat`, `coat_roughness` (colours stored as `Vec`)
- `GeometryObject` — quaternion transform helpers (`translate`, `rotate`, `scale`), CSG composition (`csg_type`, `csg_other`, `csg_k`)
- `get_material(p)` — default returns uniform material; override (NumPy: `(N, 3)` points in, per-point fields out) for spatially-varying materials; the renderer bakes it to a grid
- `to_ir()` / `evaluate(points)` / `sample(p)` — the SDF as IR, and its value on NumPy (or `backend="wgsl"`)

### `fluidform/primitives.py`

All built-in geometry primitives — each maps to an IR node in its local frame, placed by a `Transform` (position/orientation):

| Class | Description |
|-------|-------------|
| `Box` | Axis-aligned box |
| `Sphere` | Exact sphere SDF |
| `Cylinder` | Finite cylinder |
| `Pipe` | Hollow cylinder (shell) |
| `Torus` | Standard torus |
| `Capsule` | Line-segment rounded capsule |
| `Cone` | Finite cone |
| `Helix` | Helical tube |
| `Pyramid` | N-sided pyramid |
| `Polyhedron` | Convex hull of vertex list |
| `Spline` | Variable-radius swept spline |
| `Sweep` | Arbitrary 2D profile along a 3D path |
| `LineSegments` | Skeleton of line segments (fractal trees, wires) |
| `RevolutionSolid` | 2D (r, z) profile swept around the Y axis (default; `orientation` can override) |
| `Thread` | Parametric screw thread |
| `RoundedBox` | Box with uniform corner/edge rounding (IQ) |
| `Ellipsoid` | Per-axis radii, approximate SDF (IQ) |
| `HexPrism` | Regular hexagonal prism (IQ) |
| `Octahedron` | Vertex-to-centre scale, exact SDF (IQ) |
| `RoundedCylinder` | Cylinder with rounded edges (IQ) |
| `Link` | Chain-link primitive (IQ) |
| `Cone` | Truncated cone, exact SDF (IQ sdCappedCone) |
| `TriangularPrism` | Equilateral triangular prism (IQ sdTriPrism) |
| `CutSphere` | Sphere with a flat planar cap (IQ sdCutSphere) |
| `CutHollowSphere` | Open hollow spherical bowl with wall thickness (IQ sdCutHollowSphere) |
| `SolidAngle` | Cone-capped sphere sector / wedge (IQ sdSolidAngle) |
| `RoundCone` | Tapered round cone — capsule with different end radii (IQ sdRoundCone) |
| `DeathStar` | Sphere with spherical hollow carved from one side (IQ sdDeathStar) |
| `Vesica` | Lens / vesica piscis from two offset spheres (IQ sdVesica) |

### `fluidform/infills.py`

TPMS (Triply Periodic Minimal Surface) lattice infills. All implement both `skeletal` (strut network) and `sheet` (solid volume) modes, with optional coordinate warping:

| Class | Formula |
|-------|---------|
| `Gyroid` | `sin(x)cos(y) + sin(y)cos(z) + sin(z)cos(x)` |
| `SchwarzP` | `cos(x) + cos(y) + cos(z)` |
| `SchwarzD` | Double diamond surface |
| `Lidinoid` | Lidinoid minimal surface |
| `Neovius` | Neovius surface |
| `GridLattice` | Orthogonal / diagonal / reinforced grid |
| `FischerKoch` | Fischer–Koch S surface (six-fold symmetry TPMS) |
| `SplitP` | Split-P surface (two connected channels) |
| `GyroidShell` | Symmetric two-sided gyroid membrane (constant wall thickness) |

Coordinate modes: Cartesian (default), cylindrical, polar.
`lattice_type` is stored as a numeric code (0 = skeletal, 1 = sheet); field-driven blending and thickness modulation are encoded in `params.z` with offsets (+10, +20).

### `fluidform/fractal_manifold.py`

`FractalManifold`, a branching flow manifold (the IR's `FractalTree` node): an inlet stem
that bifurcates `levels` times (alternating local X and Z, each branch
descending at `branch_angle_deg`) into `2**levels` parallel tubes, plus an
optional mirrored collector. Lengths shrink by 2^-1/2 per level (an
area-filling H-tree: equal path lengths, tubes on a uniform grid) and radii
follow Murray's law, `r_k = r_s * 2**(-(k+1)/n)`. The SDF folds space across
each level's mirror plane, so it costs `levels + 2` capsule evaluations
however many branches there are; the fold is exact because every subtree's
skeleton stays on its own side of the plane (tested against a brute-force
union in `Tests/test_fractal_manifold.py`). `blend` rounds each crotch
(a C1 soft fold) and fillets each junction (cubic smooth-min).

`PlanarFractal` is the same idea flat: a trunk that forks in two `levels`
times in one plane into `2**levels` parallel leaf channels on a uniform
pitch (`dv_k = width / 2**(k+2)` across, `dx_k = dv_k / tan(angle)` along),
Murray radii, optional stem. It is a building block (`channel(q)` takes
`(a, b, c)`: along the tree, across, through the sheet), not a scene object,
for a row of channels across a wall panel or the manifold inside a thin
injector bar. Folded across each node's axis like `FractalManifold`, with
the level loop at run time.
Tested against a brute-force union (`Tests/test_fractal_manifold.py`, P1).

`Examples/Advanced/example_fractal_mixer.py` (two staggered 16-jet
`FractalManifold` banks facing across a 3 mm lamination chamber, one clear
cartridge body) is built the same way: `CustomSDF` parts that read
shared channel fields, so the fluids and the structure tile space without
overlap. It puts its first-order flow estimate in the example
(`mixing_estimate`), not the library.
`FractalTreeSpec` is the pure-Python half: dimensions, every segment,
clearance between unrelated channels, channel length/area/volume.
`channel(q)` exposes the local-frame SDF for composing walls and shells
around it (see `Examples/Advanced/example_fractal_mixer.py`).

### `fluidform/evolving_section.py`

Solids whose 2D cross-section evolves continuously along an axis. A *section
generator* is a 2D field `F(x, z; s)` (`s` = 0..1 along local +Y) that
returns `(F, |∇xy F|, |∂F/∂s|)`; an `EvolvingSection` thresholds it into a
band `lo <= F/|∇xy F| <= hi`, so channels, wall and outside come from one
generator and can't overlap. Band faces are offsets *in the section* (a
wall is `hi - lo` thick in every printed layer); the 3D distance divides
by `sqrt(1 + lean²)`. Generators: `SplittingSection` (one channel budding
into `2**levels`, by H-tree folds with offsets that grow along s, Murray
radii; F is a true distance, `exact = True`) and `FingeringSection` (a
two-fluid interface twisted by nested vortex twist maps; each map is a
diffeomorphism fixing the envelope, so each fluid stays one connected
region). `MazeSection` grows a random spanning tree tip-first from a hub
(each branch over its own stretch of the axis; `symmetric` retracts it
again): hot is within half a corridor of the tree, cold the maze's walls,
both connected by construction, with exact distance from a 3 x 3 cell
lookup. `SplittingSection` also takes `arity` 3/4 (kaleidoscopic mirror
folds per level), `symmetric` (re-merge in mirror image) and, for 2-way
splits, a *pointed crotch*: a rhombus web joins the two children and
closes at a finite slope, so the arch over the crotch prints unsupported.
3-/4-way splits leave islands at cluster centres and merges are upside-down
splits, so both need support. `DiscSplittingSection` is the circular budding: the unit disc is cut into
equal-area halves along each region's principal axis (alternating when the
region is round), `levels` times; the channels are the final cells'
centroids, and each node's children sit at `+-delta` from it. There's no
mirror symmetry to fold, so the field is the exact distance to all
`2**levels` channels and their pointed webs, with every level, channel and
web loop at run time (an unrolled version compiled 3x slower: 23 s -> 7.9 s
cold for three bands). The envelope has no closed form and is tabulated.
`TransitionSection(disc, target)` is the vent adapter: the disc section's
budding, then each channel glides in a straight line to a site of a
rectangular layout (a `SplittingSection`'s finished centres), matched by the
assignment of least total squared move (Hungarian), for which straight paths
can't cross; the field is the exact distance to the circles at the moved
centres. A section may supply an **envelope shape** instead of a radius:
`envelope_dist_py(P, s)` (its IR form returns `(d, rate)`; |∇d| <= 1; `rate` is d's change per unit
s, so `EvolvingSection` can divide by `sqrt(1 + (rate/L)²)`), which
`EvolvingSection` and `SectionStrip` use when present. Here it is the circle's
and a rounded rectangle's distances blended by the move's progress and
inflated, from a tabulated conservative curve, by whatever holds every channel.
`MazeSection` takes `straightness` and `grain` (growing-tree weights: keep
heading, prefer X or Z). `ChainSection(split, ...)` chains rules: the
`SplittingSection`'s `_fold` gives the frame of the nearest bud (mirrors on
the cell boundaries), the bud's cell sets a `MazeSection`'s radius, and
after the budding ends the maze grows in that frame (mirror-image mazes
that stay inside their cells, so neither fluid ever disconnects). The split's
`gap` is raised so its envelope holds the mazes, or the envelope would cut
the trees. It can't retract (a merge is an upside-down split).
Each generator's IR form (`fluidform/ir/sections.py`) is a NumPy `np_eval`
and the same in WGSL, reading the generator's tables from the parameter
buffer; level loops run at run time rather than unrolled, which kept the
(pre-0.4, Taichi) compile cost down and keeps the WGSL small.
`FingeringSection` is `exact = False`: F/|∇F| overshoots up to
200x mid-labyrinth, so it bakes, with scipy, the exact in-section distance
to each band face at stations along the axis (EDT) plus per-cell bounds on
how fast the faces move; `_BandMixin` uses the bake (less its error, over
the lean) and falls back to a halved local estimate, capped at 0.1 mm a
step, only within the bake's error of a face. Ground-truthed in
`Tests/test_evolving_section.py` (S6, with a mutation check). `SectionStrip`
lays slices at evenly spaced stations side by side as one object.

### How an object reaches the renderer

`GeometryObject.to_ir()` (via `fluidform/ir/from_objects.py`) turns any library
object, its transform, CSG operands and warps into an IR tree. The class tables
in `from_objects.py` route each library class (found by its nearest library
class in the MRO) to its node; a user class that overrides `SDF` raises
`DirectSDFError` and should be a `CustomSDF`. Grid-backed primitives
(`Polyhedron`, `Spline`, `Sweep`, `LineSegments`, `RevolutionSolid`,
`MeshObject`) carry a NumPy distance grid baked at construction (`GridSDF`
node); `FluidSystem` and `PointCloud` are `FluidSet` / `PointSet` nodes over
live NumPy buffers, so a physics step or a point edit needs no recompile.

### `fluidform/scene_renderer.py`

`Scene` is a plain Python class. Its state is ordinary attributes: scalars as
numbers (`scene.use_sdf_cache`, `scene.show_bbox`), colours and grid bounds as
`Vec`, `scene.lights[i]` a `SceneLight` (`.pos .color .intensity .type`),
`scene.slices[i]` a `SceneSlice`, `scene.hdri_image` an `(H, W, 3)` array or
`None`, and the SDF grid a NumPy array in a `GridStore` (`scene.grid_store.array`).
The `Camera` wraps a plain `CameraState`.

**Rendering**

`render()`, `precompile()`, `show()`, `pick_object_at()` and `render_image()` go to the WGSL renderer:

```
Scene.render() / show() / pick_object_at() / render_image()
  └── fluidform/viewer.py  Viewer (a window, or a HeadlessWindow for headless scenes)
        └── fluidform/ir/from_scene.py  SceneSync: the scene's objects → IR trees, materials, lights, env
              └── fluidform/ir/wgsl_run.py  WgslScene (wgpu): BVH, sphere tracing, shading, path tracing
                    (progressive: ir/progressive.py), editor overlays and printability tints
```

- One render mode: a progressive path tracer (a cheap preview while the camera moves). `Scene(rt_enabled=...)`
  and `Scene(backend="wgsl")` are accepted for old scripts and ignored; `backend="taichi"` raises.
  `set_render_tier` and `fluidform.init()` are deprecated no-ops that warn (removed in the next release).
- `Scene.render_image(samples, camera, seed, bounces)` path-traces to a float image on a headless scene; the
  same seed repeats the image. A window needs wgpu with an adapter, rendercanvas and glfw; a headless scene needs
  wgpu only when it renders (building, exporting and voxelising it need none).
- `Scene.ray_cast(origin, direction)` sphere-traces one ray on the same WGSL scene (`WgslScene.trace_ray`).
- The grid bake (`bake_sdf_grid`), the grid edits (`offset`, `shell`, `fillet`, `smoothen`, filters,
  booleans; `fluidform/grid_ops.py`), `closest_point` / `surface_normal`, the voxeliser and marching
  cubes evaluate the IR on NumPy (`fluidform/scene_sampling.py`).

**Fluid simulation controls** (Python-side, on Scene):
- `fluid_paused: bool` — pause/resume automatic physics stepping
- `fluid_speed: float` — time-scale multiplier (0.1 = slow-mo, 2.0 = fast)

### `fluidform/controls/` (re-exported as `ControlsWindow`)

An in-viewport panel that FluidForm draws itself (it began as a replacement for Taichi's GGUI widgets, which had no styling hooks). It is not a separate OS window: a `tkinter` window was tried once and reverted because it conflicted with the single-threaded GPU render loop. `ControlsWindow.py` is a thin re-export shim.

| Module | Role |
|-----|----------|
| `window.py` | `ControlsWindow`: tab list, input polling, the camera event filter, and the decision to redraw |
| `panel.py` | `Panel`: an immediate-mode GUI with GGUI's call surface (`text/checkbox/slider_*/color_edit_3/button`) plus `section/segmented/hint` |
| `widgets.py` | Helpers the tabs call. They use the native panel widgets when `gui.native`, otherwise they make the plain GGUI calls (which is what the tests' fake GUIs use) |
| `canvas.py` | `DrawList` (SDF rects, capsules, colour ramps, text quads), its layout constants, and CPU band binning (`bin_bands`) |
| `wgpu_overlay.py` | Rasterises the draw list on wgpu into the window's premultiplied RGBA8 panel layer, which the viewer's presenter blends over the picture |
| `text.py` | IBM Plex (`Assets/Fonts`, OFL) via Pillow/FreeType; whole strings are cached in one 8-bit atlas |
| `anim.py` | Critically damped springs stepped in closed form, so motion depends on wall time rather than frame rate |
| `style.py` | Colour tokens (Docs/BRAND.md), metrics, motion constants |
| `hud.py` / `loading.py` | The selection card, and the boot screen (drawn on the CPU because it shows while kernels compile) |
| `*_tab.py` | One `draw(gui, renderer, state)` per tab |

**Per-frame cost.** Tab code runs only when needed: pointer or keyboard activity over the panel, an animation in flight, or an idle poll every 250 ms for live readouts. The layer is re-rasterised only when the primitives actually changed, and only over the panel's bounding box; the presenter blends it over the frame in the same pass that writes the swapchain, so an idle panel never touches the accumulation buffers.

**Input.** `Camera.ui_event_filter` sees every PRESS event first. The panel consumes LMB presses over itself, so Ctrl+click picking never fires through it, and consumes every key while a numeric field is being edited. Mouse state is polled with `is_pressed`. A tall tab scrolls with the wheel, a rail or the ↑/↓ keys.

**Limitations.** Text is rasterised by Pillow into one atlas at a fixed size per style.

### `fluidform/mesh_object.py`

Converts STL/3MF meshes to a voxel SDF grid via `trimesh` + signed distance baking (`mesh_sdf_grid`, NumPy). Inherits `GeometryObject`; its IR is a `GridSDF` node that tri-linearly interpolates the grid. Resolution controlled by `grid_res` (default 128).

### `fluidform/marching_cubes.py`

Exports any scene's SDF back to a polygon mesh (STL) using marching cubes. Useful for 3D-printing workflow: design in implicit form → export to slicer.

### `fluidform/voxelizer.py`

Converts any FluidForm scene to a solid-fill voxel grid (NumPy, through the IR). API:
- `voxelize()` → returns `(solid, obj_ids, colors)` numpy arrays
- `to_csv(path)` → exports solid voxels as `x,y,z,r,g,b` CSV
- `to_numpy_rgba()` → returns `(N,N,N,4)` uint8 RGBA array
- `show()` → a still PIL preview of the voxels (rotated by `angle`/`elevation`), opened in the system viewer unless `open_viewer=False`

### `fluidform/fluid_system.py`

Particle fluid simulation on NumPy (`positions`, `velocities`, `particle_colors`, `count`), rendered as metaballs through the IR's `FluidSet` node over a `CellGrid`. Key API:
- `spawn_cube(count, center, size)` / `set_particles(...)` — place particles
- `obstacle = geometry_obj` — set SDF collision obstacle (its distance from `evaluate`)
- `update(dt)` — step physics (called automatically by `Scene.render()`)

### `fluidform/field.py` / `fluidform/point_cloud.py`

`PointCloudField` splats a point-cloud density into a 3D NumPy grid (`.field`); the field value modulates infill thickness of TPMS lattices at render time. `PointCloud` holds `points`/`colors` arrays and a `current_count`.

---

## Physics (planned: structural optimisation)

The rocket-engine physics package that lived in `fluidform/physics/` (gas
models, nozzle flow, combustion, heat transfer, pipe hydraulics, an engine
optimiser) was removed in October 2026: nothing in the library used it, and
propulsion analysis belongs in the projects that need it. A new
`fluidform/physics/` is planned for **structural optimisation** of the
geometry FluidForm builds; see `ROADMAP.md` → *Structural Optimisation*.

---

## Test Structure

See **`Docs/TESTING.md`** for how to run suites; `python3 Tests/run_tests.py --list` lists all of them.

```
Tests/
├── run_tests.py                        # CLI runner — subprocess per suite with timeout
├── test_sdf_primitives.py              # SDF value correctness for all 28+ primitive types
├── test_scene_sdf.py                   # BVH vs linear scan; CSG composition
├── test_sdf_ir_*.py / test_wgsl_*.py   # the IR, its NumPy/WGSL/Slang backends, the WGSL renderer
├── test_ray_cast.py                    # Scene.ray_cast on the WGSL scene
├── test_issue*.py                      # one regression suite per fixed issue
├── bench/                              # benchmarks and profiling scripts (not suites)
└── goldens/                            # 42 scenes rendered on WGSL (128 samples, seed 0), compared to PNGs
```

`run_tests.py` runs each suite in a fresh subprocess with a configurable timeout.

---------|--------------|
| A | Intersection CSG SDF values at known probe points |
| B | Depth variance for 50mm and 200mm Box∩Gyroid |
| C | Radial uniformity of hit rate across image rings |
| D | Near vs far camera: depth-std ratio diagnoses LOD artifact |
| E | Step exhaustion rate (`vis_id == -1` inside scene AABB) |
| F | Normal/shading variation on gyroid vs plain box |
| G | Full ComplexGyroid benchmark regression (200mm, period=8) |

---

## Data Flow: Adding a New Object

```python
box = Box(center=..., bounds=...)    # 1. Python object — stores params
box.material = mat.copper            # 2. Set material
scene = Scene(objects=[box])         # 3. Scene.__init__ calls sync_objects_to_gpu()
                                     #    → marks the scene box, grid and renderer dirty;
                                     #      the objects' IR is rebuilt lazily
scene.precompile()                   # 4. builds the WGSL scene and compiles its shaders
scene.render()                       # 5. the WGSL renderer path-traces one more sample
scene.show()                         # 6. the wgpu window presents the frame and the panel
```

---

## Extending the Library

### Add a new primitive

Outside the package, write it as a `CustomSDF` (WGSL plus a NumPy twin). Inside it, add an IR node:
see the checklist in [DIRECT_SDF_TO_IR.md](DIRECT_SDF_TO_IR.md) §4 (`ir/nodes.py`, `ir/numpy_eval.py`,
`ir/wgsl_emit.py`, `ir/analysis.py`, `ir/from_objects.py`, tests).

### Add a new rendering feature

Render features live in the WGSL scene: add the shader code to `fluidform/ir/wgsl_scene.py`, feed its inputs
from `fluidform/ir/from_scene.py`, and add a control in the relevant `fluidform/controls/*_tab.py`.
There is one render mode, so there is no dispatch to extend.

---

## RISC Optimisation Overhaul

> **History.** This section describes the pre-0.4 Taichi renderer (its kernels,
> `type_id` dispatch and `ti.field` grid). The grid ops it introduced survive as
> NumPy (`fluidform/grid_ops.py`, the grid a NumPy array in `GridStore`), and the
> renderer is now the WGSL path tracer; the rest is kept as the design record.

Inspired by [PicoGK](https://github.com/leap71/PicoGK) and the RISC-for-geometry
argument in Lissner/Kayser, *[The Power of Reduced Instruction Sets](https://jlk.ae/2023/12/06/the-power-of-reduced-instruction-sets/)*.
Phases 1–8 and 10–16 are implemented, including Phase 6's compile-time
teardown (below). Phase 9 (sparse grid) was implemented and then reverted —
see *Storage* below. Full tracker and phase-by-phase status in
`ROADMAP.md` → *RISC Optimisation Overhaul*.

### Motivation

FluidForm's hot path today is a live analytic SDF tree evaluated per ray step:

```
render_visibility → sphere trace → scene_sdf_with_id_bvh
  → BVH traversal → evaluate_single_sdf → evaluate_primitive
    → 32-way if/elif on type_id → one of ~30 _sdf_* functions
```

Three costs compound:

1. **Compile time.** Every kernel that calls `evaluate_primitive` inlines all
   30+ primitive SDF bodies. Adding a primitive taxes every kernel's cold JIT
   budget. The SDF chain is the largest Taichi compile unit in the repo.
2. **Runtime per step.** Every ray step re-evaluates the full analytic tree
   (BVH culls objects, not primitive branches).
3. **Dispatch branching.** The `if/elif` type_id ladder is a branchy kernel —
   warps diverge wherever neighbouring pixels hit different primitive types.

PicoGK's answer: collapse every geometric input (primitives, meshes, lattices,
implicits) into a single **narrow-band sparse voxel SDF field**, then expose a
tiny universal operator set on that field. Per-primitive code runs **once**,
at bake time, into the grid. Rendering reads trilinear samples from the grid —
one memory lookup, no dispatch.

As of Phase 6, the grid is the **unconditional** primary render path.
`sync_objects_to_gpu` always sets `use_sdf_cache=1` for any scene that contains
at least one bakeable object. The sphere-march inner loop calls `sample_sdf_grid`
with no branch; `scene_sdf_with_id_bvh` is only reached inside
`if has_analytic_layer` (non-bakeable objects) or once per pixel at hit time.
Grid invalidation (`_grid_dirty`) is paired with `_bvh_dirty` and rebaked lazily
at render start.

### The RISC Instruction Set

All operations act on `sdf_grid` — a 256³ dense SDF grid (see *Storage* below
for why it's dense rather than sparse).

| Category | Op | Status | Purpose |
|----------|-----|--------|---------|
| **Bake** | `bake_sdf_grid()` | ✅ | Voxelise all bakeable objects into the grid |
| **Bool** | `bool_add(other)` | ✅ | min(a, b); b sampled at a's voxel positions, a's grid grown to cover b |
| | `bool_subtract(other)` | ✅ | max(a, -b), b sampled by world position |
| | `bool_intersect(other)` | ✅ | max(a, b), b sampled by world position |
| **Offset** | `offset(mm)` | ✅ | Dilate (+) or erode (−) |
| | `shell(thickness)` | ✅ | Hollow shell |
| | `fillet(r)` | ✅ | Round convex and concave edges to `r` (offsets re-distanced by jump flooding) |
| | `smoothen(mm)` | ✅ | `mm > 0` closes gaps, `mm < 0` removes thin features (re-distanced double offset) |
| **Filter** | `gaussian(sigma)` | ✅ | Separable 3D Gaussian blur |
| | `median(r)` | ✅ | Median filter (radius 1-2) |
| | `mean(r)` | ✅ | Box blur |
| **Query** | `ray_cast(o, d)` | ✅ | Grid-accelerated ray → surface hit |
| | `closest_point(p)` | ✅ | Nearest surface point to `p` |
| | `surface_normal(p)` | ✅ | Gradient at `p` (tetrahedron stencil) |
| | `as_mesh(res)` | — | Marching cubes (existing `MarchingCubes.py`) |

Render kernels (visibility, shading, RT path tracer, soft/hard shadows)
treat the grid as the primary SDF source, but the call is not unconditional:
each kernel hoists `use_grid = self.use_sdf_cache[None]` once per invocation
(a Taichi field read is a GPU memory load, so it's read once rather than
per-step) and branches `if use_grid == 1: d = self.sample_sdf_grid(p)`
(commit `9168564`, SceneRenderer.py:3298, 3445, 4365) — this skips 8 texture
reads/step on analytic-only scenes where the cache is off. `scene_sdf_with_id_bvh`
runs when `has_analytic_layer` is set (non-bakeable objects present) *or*
`use_grid == 0`, and always at per-pixel hit-ID resolution time (Phase 6).
For scenes mixing bakeable and non-bakeable objects, both paths run every
step — see `Docs/ROADMAP.md` (Phase 19) for the case this makes worth an
early-exit optimization.

### Storage

`sdf_grid` is a dense `ti.field(f32, shape=(256,256,256))` — 64 MB. A
block-sparse `ti.root.pointer` layout (8³ blocks) was implemented (Phase 9)
to cut this to ~15–40 MB and make 512³ feasible, then **reverted**
(commit `a1a52f8`): `ti.root.pointer` SNodes aren't supported on the Metal
or CPU backends this project actually ships on. See `Docs/ROADMAP.md`
Phase 9 for the full status and what a Metal/CPU-compatible retry would
need to look like. The dense 256³ grid is sufficient for current scene
complexity.

### Analytic fallback for non-bakeable objects

Some geometry must stay analytic to preserve fidelity:

- **TPMS infills** at fine periods (< `Lattice.BAKEABLE_MIN_PERIOD`, currently
  4 mm, raised from 2 mm in Phase 10; see `fluidform/infills.py`) — baking would need
  1024³+ grids.
- **Fluids** — particle positions change every frame.
- **References** — interactively edited, bake budget too high per frame.

Each `GeometryObject` grows a `bakeable: bool` flag (default `True` for
primitives, `False` for `Infills.*` and `FluidSystem`). The render path
becomes:

```
sphere_trace step (Phase 6 — unconditional grid):
  d = sample_sdf_grid(p)                   # always: O(1) trilinear lookup
  if has_analytic_layer:                   # only when refs/meshes/fluids present
    d_a, _ = scene_sdf_with_id_bvh(p)     # BVH for non-bakeable contribution
    d = min(d, d_a)

on hit:
  _, hit_id = scene_sdf_with_id_bvh(p)    # one BVH call per pixel for obj ID
```

When no non-bakeable objects exist (`has_analytic_layer=0`), the BVH path in
the inner loop is compiled away — the hot loop is just a trilinear sample and
a step advance.

### Grid-backed primitives (type_id = 33)

Distinct from the `bakeable` flag above: `Polyhedron`, `Spline`, `Sweep`,
`LineSegments`, `RevolutionSolid`, and `MeshObject` all stay `bakeable=True`
(they participate in the scene's dense 256³ bake normally) but each *also*
maintains its own private baked SDF grid, built at construction time in
Python (quickhull planes for `Polyhedron`, Catmull-Rom spine segments for
`Spline`/`Sweep`, trimesh voxelization for `MeshObject`, etc.) — the scene
grid samples *that* grid rather than an analytic formula. They share one
`type_id` (33) rather than each getting its own slot in the 30-way dispatch;
`evaluate_primitive`'s `type_id==33` branch resolves `params.x` (an index
into `Scene.grid_objects`, assigned in `sync_objects_to_gpu`) through a
`ti.static`-unrolled loop and calls that object's own `SDF(p)` directly —
identical in shape to the `FluidSystem`/`type_id=32` branch from Phase 11.
CSG aux operands need the same slot (`_collect_grid_objects()` walks
`csg_other` as well as `Scene.objects`), and each object's world-space AABB
for the scene BVH comes from its own `grid_min`/`grid_max` (or
`bounds_min`/`bounds_max` for `MeshObject`) rather than the generic
`center + bounds/radius` fallback, which doesn't apply to these types (see
the reachability audit above for why this was previously broken).

### Invalidation

`sync_objects_to_gpu()` sets both `_bvh_dirty` and `_grid_dirty`.
`_ensure_grid_clean()` runs at the top of `render()` — if the grid is dirty
and `use_sdf_cache` is enabled, it rebuilds the BVH then rebakes the grid.
First-frame bake cost is paid once (~15s for 256³ with 3 objects on Metal);
steady-state cost is zero because the flag stays clean while the camera moves.

### Compile-time win (Phase 6)

The `evaluate_primitive` if/elif chain is no longer on the hot path of any
render kernel. `evaluate_primitive` is now called **only** by `bake_sdf_grid`
(compiled once) and via the `has_analytic_layer` conditional path and per-pixel
hit-ID resolution (each called at most once per pixel, not per march step).

Every render kernel's inner sphere-march loop now compiles to a single
trilinear sample (`sample_sdf_grid`) plus step-advance — the 32-way dispatch
no longer bloats the inner loop IR. Adding a new primitive only recompiles the
bake kernel. (The static regression gate in `test_shading_compile_perf.py` retired with
Taichi's renderer.)

### CSG composition

Python-side CSG uses closure chaining: `a.union(b).subtraction(c.intersection(d))`
composes arbitrary-depth trees at definition time. Each call wraps the
previous SDF in a new closure. The GPU `aux_*` 2-operand path on `ObjectData`
is bypassed for bakeable scenes (the grid bake evaluates the closure-chained SDF
directly). A flat `csg_nodes[]` GPU array for runtime CSG is deferred to
future need.

### What this does NOT change

- Taichi as the GPU runtime. No move to CUDA/Vulkan directly.
- Standard vs Ray Trace mode selection. Both consume the voxel field.
- Scene API, example scripts.
- TPMS infills **by default** — `bakeable=False` keeps analytic fidelity.
- Material editor, undo stack, scene I/O — all untouched.

### Reference: PicoGK correspondence

| FluidForm concept | PicoGK equivalent |
|-------------------|-------------------|
| `sdf_grid` (dense → sparse narrow-band) | `Voxels` field |
| `bake_sdf_grid` | `RenderImplicit` / `RenderLattice` / `RenderMesh` |
| `scene.offset(mm)` | `Voxels.Offset(fDistMM)` |
| `scene.shell(t)` | `Voxels.voxShell(fOffset)` |
| `scene.smoothen(mm)` | `Voxels.Smoothen(fDistMM)` |
| `scene.ray_cast()` | `Voxels.bRayCastToSurface` |
| `scene.closest_point()` | `Voxels.bClosestPointOnSurface` |
| `MarchingCubes.export_sdf_to_stl` | `Voxels.mshAsMesh` |
