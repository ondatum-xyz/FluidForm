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

`FractalTreeSpec` is the pure-Python half: dimensions, every segment,
clearance between unrelated channels, channel length/area/volume.
`channel(q)` exposes the local-frame SDF for composing walls and shells
around it.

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
  is ignored and warns (to be removed); `Scene(backend="wgsl")` is accepted and ignored; `backend="taichi"` raises.
- `Scene.render_image(samples, camera, seed, bounces)` path-traces to a float image on a headless scene; the
  same seed repeats the image. A window needs wgpu with an adapter, rendercanvas and glfw; a headless scene needs
  wgpu only when it renders (building, exporting and voxelising it need none).
- `Scene.ray_cast(origin, direction)` sphere-traces one ray on the same WGSL scene (`WgslScene.trace_ray`).
- The grid bake (`bake_sdf_grid`), the grid edits (`offset`, `shell`, `fillet`, `smoothen`, filters,
  booleans; `fluidform/grid_ops.py`), `closest_point` / `surface_normal`, the voxeliser and marching
  cubes evaluate the IR on NumPy (`fluidform/scene_sampling.py`). Without a GPU, large evaluations run in
  256k-point chunks on a thread pool of `min(4, cpu_count)` workers (`fluidform/cpu_parallel.py`; NumPy's
  ufuncs release the GIL), bitwise equal to one call; trees holding a `CustomSDF` that hasn't set
  `THREAD_SAFE = True` stay on the calling thread.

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

Exports any scene's SDF back to a polygon mesh (STL) using marching cubes. Useful for 3D-printing workflow: design in implicit form → export to slicer. `method="dual_contouring"` meshes with `fluidform/dual_contouring.py` instead, which keeps sharp edges.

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

## Physics: `fluidform/physics/` (structural optimisation)

Analysis of the parts FluidForm builds, on a voxel grid of the part (cell centres, sampled from the
formula by `physics.voxelise`). Everything runs on the CPU (NumPy and SciPy); units are mm, N, MPa.
The API is experimental and may move to its own package.

| Module | What it holds |
|--------|---------------|
| `materials.py` | `MechanicalMaterial` and presets (`PLA`, `SS316L`, ...), set as `obj.mechanical` |
| `loads.py` | `LoadCase` with `FixedSupport`, `Force`, `Pressure`, `Gravity`, `RemoteMass` (a point mass on a distributing coupling), rasterised onto the grid's nodes |
| `fea.py` | Linear-elastic hexahedral finite elements (`analyse`, `solve`): conjugate gradients with a geometric multigrid preconditioner; displacement, von Mises stress, safety factor, compliance |
| `lattice.py` | `grade_lattice`: a TPMS infill sized from place to place by the stress it carries |
| `modal.py` | `natural_frequencies`: the lowest modes of the supported part with its own and its remote masses (LOBPCG, the static multigrid as preconditioner) |
| `topology.py` | `optimise_topology`: the stiffest part in a design space for a given amount of material; `solver=` picks the CPU solver, Streamwise's GPU one (optional) or a callable |
| `view.py`, `panel.py` | The stress overlay (`show_stress`) and the Build tab's analysis panel |

The rocket-engine physics package that used this name until October 2026 was removed: nothing in the
library used it.

---

## Test Structure

See **`Docs/TESTING.md`** for how to run suites; `python3 Tests/run_tests.py --list` lists all of them.

```
Tests/
├── run_tests.py                        # CLI runner — subprocess per suite with timeout
├── test_sdf_primitives.py              # the primitives at points worked out by hand
├── test_scene_sdf.py                   # BVH vs linear scan; CSG composition
├── test_sdf_ir_*.py / test_wgsl_*.py   # the IR, its NumPy/WGSL backends, the WGSL renderer
├── test_ray_cast.py                    # Scene.ray_cast on the WGSL scene
├── test_issue*.py                      # one regression suite per fixed issue
├── bench/                              # benchmarks and profiling scripts (not suites)
└── goldens/                            # 42 scenes rendered on WGSL (128 samples, seed 0), compared to PNGs
```

`run_tests.py` runs each suite in a fresh subprocess with a configurable timeout.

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

Outside the package, write it as a `CustomSDF` (one Python function, `sdf_formula`; or WGSL plus a NumPy twin). Inside it, add an IR node:
see the checklist in [DIRECT_SDF_TO_IR.md](DIRECT_SDF_TO_IR.md) §4 (`ir/nodes.py`, the formula in
`ir/formulas.py`, `ir/analysis.py`, `ir/from_objects.py`, tests).

### Add a new rendering feature

Render features live in the WGSL scene: add the shader code to `fluidform/ir/wgsl_scene.py`, feed its inputs
from `fluidform/ir/from_scene.py`, and add a control in the relevant `fluidform/controls/*_tab.py`.
There is one render mode, so there is no dispatch to extend.

---

## The baked SDF grid

By default the renderer evaluates each object's formula at every march step, and so do the exporters
and the checks. The scene can also hold its geometry as samples: a dense 256³ float32 grid over the
scene's box (`GridStore` in `fluidform/grid_store.py`, a NumPy array with a cached GPU copy). The idea
comes from [PicoGK](https://github.com/leap71/PicoGK): once the geometry is a sampled distance field, a
small set of operators works on any shape.

The grid is used in two cases:

- **`Scene(sdf_cache=True)`** (or `scene.sdf_cache = True`, or the panel's SDF Cache box). A march step
  is then one trilinear lookup whatever the scene holds. It pays for scenes of many expensive objects;
  it is off by default because the grid softens sharp edges, which reflections make visible.
- **Grid edits.** `offset`, `shell`, `fillet`, `smoothen`, the booleans and the filters change the samples
  (`fluidform/grid_ops.py`), so afterwards the grid is the only place the edited shape exists. The
  renderer, the exporters and `sample_grid(rendered=True)` read it. Calling one turns the cache on.

| Operation | Method | What it does |
|-----------|--------|--------------|
| Bake | `bake_sdf_grid()` | Samples the bakeable objects' formulas into the grid (done lazily when it is stale) |
| Booleans | `bool_add`, `bool_subtract`, `bool_intersect` | Combine with another scene's grid, sampled by world position |
| Offset | `offset(mm)`, `shell(thickness)` | Grow or shrink the surface; hollow to a wall |
| Rounding | `fillet(r)`, `smoothen(mm)` | Offsets out and back, re-distanced by jump flooding on the GPU (SciPy without one) |
| Filters | `gaussian(sigma)`, `median(r)`, `mean(r)` | Smooth the samples |

Things to know:

- **Any change to an object rebakes the grid from the formulas and discards the edits.** There is no
  incremental rebake. `Scene.has_grid_edits` says whether edits are pending.
- **Not every object is baked.** An object whose `bakeable` is false (a mesh or scan, which is a grid
  already; a lattice finer than `Lattice.BAKEABLE_MIN_PERIOD`; fluids, point clouds, references) is
  evaluated from its formula beside the grid, and grid edits do not act on it.
- **Resolution is fixed at 256 samples per axis** of the scene's box plus a two-voxel margin, so cells
  are not cubes for a box that is not a cube. `Scene.grid_detail = f` adds a detail layer
  (`grid_store.bake_detail`): in the cells the surface crosses, bricks of samples at 1/f of the pitch,
  for memory that grows with the surface's area. A grid edit drops the layer.
- **The grid is dense.** A sparse grid is not built; see `ROADMAP.md` for when it would be.
- **Queries.** `Scene.ray_cast` traces the scene on the GPU; `closest_point` and `surface_normal`
  evaluate the formulas on NumPy.

Separately, some objects hold a sampled field of their own and enter the scene through the IR's
`GridSDF` node (`MeshObject`, `ScanObject`, `RevolutionSolid`, the segment-baked splines and sweeps).
That is how meshes and scans become SDF objects; it does not depend on the scene's cache.

### PicoGK correspondence

| FluidForm | PicoGK |
|-----------|--------|
| The scene grid (`GridStore`) | `Voxels` field |
| `bake_sdf_grid` | `RenderImplicit` / `RenderLattice` / `RenderMesh` |
| `scene.offset(mm)` | `Voxels.Offset(fDistMM)` |
| `scene.shell(t)` | `Voxels.voxShell(fOffset)` |
| `scene.smoothen(mm)` | `Voxels.Smoothen(fDistMM)` |
| `scene.ray_cast()` | `Voxels.bRayCastToSurface` |
| `scene.closest_point()` | `Voxels.bClosestPointOnSurface` |
| `MarchingCubes.export_sdf_to_stl` | `Voxels.mshAsMesh` |
