# FluidForm — Architecture

## Overview

FluidForm is a GPU-accelerated implicit geometry engine. Every shape is a **Signed Distance Field (SDF)**: a function `f(p) → ℝ` where negative values are inside the object and zero is the surface. All SDFs are evaluated in real-time on the GPU via [Taichi](https://taichi-lang.org/).

The library is structured in four layers:

```
┌─────────────────────────────────────────────────────┐
│  Examples / User Scripts                            │
├─────────────────────────────────────────────────────┤
│  Scene / Renderer  (SceneRenderer.py)               │
│  Controls UI       (ControlsWindow.py)              │
├─────────────────────────────────────────────────────┤
│  Geometry Objects  (Primitives, Infills, MeshObject,│
│                     GeometryObject, References)     │
│  Physics Layer     (fluidform/Physics/)             │
│  Fluid Simulation  (FluidSystem.py)                 │
│  Voxelizer         (Voxelizer.py)                   │
├─────────────────────────────────────────────────────┤
│  Taichi GPU backend  (CUDA / Metal / Vulkan)        │
└─────────────────────────────────────────────────────┘
```

---

## Core Concepts

### Signed Distance Fields

The SDF of every object is a `@ti.func` method that takes a world-space point `p` and returns a signed distance. Boolean operations compose SDFs:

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

### `fluidform/GeometryObject.py`

Base class for all geometry. Defines:
- `Material` — Taichi struct: `color`, `alpha`, `metallic`, `roughness`, `ior`, `diffusivity`, `emissivity`, `radiance`
- `GeometryObject` — quaternion transform helpers (`translate`, `rotate`, `scale`), CSG composition (`csg_type`, `csg_other`, `csg_k`)
- `get_material(p)` — default returns uniform material; override for spatially-varying materials

### `fluidform/Primitives.py`

All built-in geometry primitives — each implements `SDF(p)` in the local frame after applying position/orientation/scale transforms:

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
| `RevolutionSolid` | 2D (r, z) profile swept around the Z axis |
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

### `fluidform/Infills.py`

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
| `SplitP` | Split-P surface (alternating Schwarz-P topology) |
| `GyroidShell` | Symmetric two-sided gyroid membrane (constant wall thickness) |

Coordinate modes: Cartesian (default), cylindrical, polar.
`lattice_type` is stored as a numeric code (0 = skeletal, 1 = sheet); field-driven blending and thickness modulation are encoded in `params.z` with offsets (+10, +20).

### `fluidform/SceneRenderer.py`

The main class `Scene` is a `@ti.data_oriented` class containing all GPU buffers and Taichi kernels. It owns:

**GPU Buffers**
| Buffer | Purpose |
|--------|---------|
| `pixels` | RGB output, written by render kernels |
| `vis_id[i,j]` | Object hit ID from visibility pass |
| `vis_depth[i,j]` | Ray depth `t` from visibility pass |
| `pixels_accum` | Accumulation buffer for TAA / RT progressive refinement |
| `rt_accum` | Running HDR radiance sum per pixel (RT mode) |
| `rt_sample_count` | Per-pixel sample count for RT averaging |
| `obj_buffer[]` | Packed object data (type, transform, params, material) |
| `bvh_nodes[]` | AABB BVH tree nodes |
| `sdf_grid` | Voxel SDF grid for mesh imports |
| `lights[]` | Light positions, colours, intensities |
| `uniforms` | Per-frame scalar uniforms (camera, flags, bv params) |

**Render Pipeline**

```
precompile()
  └── Warms JIT for: render_visibility, render_shading_q0, render_standard_opaque/glass
      Does NOT compile render_raytrace_sample (lazy, on first RT use)

render()  [called each frame]
  ├── Standard mode (render_mode == 0):
  │     render_visibility()          # sphere trace → vis_id, vis_depth
  │     render_standard_opaque()     # 3-band cel-shading for opaque objects
  │     render_standard_glass()      # Fresnel rim + alpha blend for glass
  │     apply_overhang_overlay()     # optional overhang colouring
  │
  └── Ray Trace mode (render_mode == 1):
        [first use] render_raytrace_sample(stride=1)  # JIT compile trigger
        ── Progressive refinement sequence on camera settle ──
        Phase 0: render_raytrace_sample(stride=4) × 4 frames
                 _rt_fill_blocks(4)   # 4×4 block nearest-neighbour upsample
        Phase 1: render_raytrace_sample(stride=2) × 4 frames
                 _rt_fill_blocks(2)   # 2×2 block upsample
        Phase 2+: render_raytrace_sample(stride=1) continuously
                 _rt_tonemap()        # ACES + γ2.2 → pixels_accum

Fluid physics (if FluidSystem objects present, not paused):
  fs.update(min(dt, 1/30) × fluid_speed)   # called at top of render()
```

**Rendering Modes**

*Standard* (`render_standard_opaque` / `render_standard_glass` kernels):
- Reads `vis_id`/`vis_depth` from visibility pass.
- Opaque: N·L quantised to 3 bands (0.2 / 0.55 / 1.0) — cel-shading.
- Glass (alpha < 0.99): Fresnel rim highlight + alpha blend against background.
- Overlays: floor grid, build-volume bbox via `render_overlays()`.

*Ray Trace* (`render_raytrace_sample` kernel):
- Unidirectional path tracer, 8 bounces, 256 sphere-trace steps per bounce.
- `stride` parameter: only pixels at `(i%stride==0, j%stride==0)` are computed per frame. Progressive refinement: stride 4 → 2 → 1.
- Ray origin starts at AABB scene boundary (avoids step-budget exhaustion in empty space).
- Glass: hit condition `|d| < 0.001`; step `max(|d|, 0.001)` for forward progress inside medium; refraction origin offset along inward normal (`-n × 0.002`).
- Metal: throughput uses `fresnel_schlick(cos_i, mat.color)` where colour is F0.
- **Orbit mode**: renders one fresh single-sample RT frame per orbit step (noisy but live). Progressive accumulation restarts when orbit stops.
- **Pan/zoom**: holds last settled `pixels_accum` frame as preview; falls back to fast rasteriser if no settled frame exists yet.
- Accumulates into `rt_accum`; `_rt_tonemap` applies ACES and γ-encodes into `pixels_accum`.

**Key `@ti.func` helpers**

| Function | Purpose |
|----------|---------|
| `scene_sdf_with_id_bvh(p, show_refs)` | Full scene SDF via BVH traversal (O(log N)) |
| `scene_sdf_with_id(p, show_refs)` | Linear scan fallback when BVH not built |
| `evaluate_single_sdf(obj_idx, p)` | Single-object SDF with CSG dispatch |
| `evaluate_primitive(type_id, p, …)` | Data-driven dispatch for known type IDs |
| `get_normal_optimized(p, obj_idx)` | 4-tap tetrahedral gradient (h = 0.0005) |
| `render_overlays(ro, rd, t_scene, …)` | Composite floor / bounding-box |
| `get_background(ro, rd, bg_color)` | Floor/bbox intersection for RT missed rays |
| `calc_soft_shadow_optimized(ro, rd, …)` | BVH-accelerated penumbra shadow |
| `intersect_aabb(ro, rd, mn, mx)` | Slab-method AABB ray intersection |
| `_rt_fill_blocks(stride)` | Block nearest-neighbour tonemap for coarse RT display |
| `_rt_tonemap()` | Average rt_accum, ACES tonemap, γ2.2 → pixels_accum |
| `refract(I, N, eta)` | Snell's law refraction direction |
| `fresnel_schlick(cos_theta, F0)` | Schlick Fresnel approximation |
| `distribution_ggx / geometry_smith` | GGX microfacet BRDF terms |

**Type ID Mapping** (`sync_objects_to_gpu`, `evaluate_primitive`)

| ID | Type | params layout |
|----|------|---------------|
| 0 | Box | [hx, hy, hz, 0] |
| 1 | Sphere | [radius, 0, 0, 0] |
| 2 | Cylinder | [radius, height, 0, 0] |
| 3 | Gyroid | [period, thickness, lattice_type, coord_type] |
| 4 | SchwarzP | [period, thickness, lattice_type, coord_type] |
| 5 | SchwarzD | [period, thickness, lattice_type, coord_type] |
| 6 | GridLattice | [period, thickness, grid_type_id, coord_type] |
| 7 | Lidinoid | [period, thickness, lattice_type, coord_type] |
| 8 | Neovius | [period, thickness, lattice_type, coord_type] |
| 9 | Thread | [major_r, half_len, pitch, taper_r] |
| 10 | Torus | [tx (major r), ty (tube r), 0, 0] |
| 11 | Capsule | [height, radius, 0, 0] |
| 12 | Cone | [r_bottom, r_top, height, 0] |
| 13 | Helix | [radius, height, pitch, thickness] |
| 14 | Pipe | [height, radius, thickness, 0] |
| 15 | Pyramid | [height, base_size, 0, 0] |
| 16 | RoundedBox | [hx, hy, hz, corner_radius] |
| 17 | Ellipsoid | [rx, ry, rz, 0] |
| 18 | HexPrism | [radius, height, 0, 0] |
| 19 | Octahedron | [size, 0, 0, 0] |
| 20 | RoundedCylinder | [radius, rounding, height, 0] |
| 21 | Link | [half_length, ring_r, tube_r, 0] |
| 22 | TriangularPrism | [base_radius, height, 0, 0] |
| 23 | CutSphere | [radius, cut_height, 0, 0] |
| 24 | CutHollowSphere | [radius, cut_height, thickness, 0] |
| 25 | SolidAngle | [radius, half_angle, 0, 0] |
| 26 | RoundCone | [r1 (base), r2 (apex), height, 0] |
| 27 | DeathStar | [ra (outer r), rb (cut r), d (separation), 0] |
| 28 | Vesica | [r (sphere r), d (half-separation), 0, 0] |
| 29 | FischerKoch | [period, thickness, lattice_type, coord_type] |
| 30 | SplitP | [period, thickness, lattice_type, coord_type] |
| 31 | GyroidShell | [period, thickness, 0, coord_type] |
| -1 | Fallback | MeshObject, FluidSystem, References — billboard/grid only |

**Fluid simulation controls** (Python-side, on Scene):
- `fluid_paused: bool` — pause/resume automatic physics stepping
- `fluid_speed: float` — time-scale multiplier (0.1 = slow-mo, 2.0 = fast)

### `fluidform/ControlsWindow.py`

A separate `tkinter` OS window (avoids Taichi GUI freeze when mouse enters the panel). Exposes:
- Rendering mode toggle: **Standard** / **Ray Trace**
- Slice plane X/Y/Z controls
- Build volume / floor / bbox visibility toggles
- SDF cache controls

### `fluidform/MeshObject.py`

Converts STL/3MF meshes to a voxel SDF grid via `trimesh` + signed distance baking. Inherits `GeometryObject`; the `SDF(p)` method tri-linearly interpolates the grid. Resolution controlled by `grid_res` (default 128).

### `fluidform/MarchingCubes.py`

Exports any scene's SDF back to a polygon mesh (STL) using marching cubes. Useful for 3D-printing workflow: design in implicit form → export to slicer.

### `fluidform/Voxelizer.py`

GPU kernel converts any FluidForm scene to a solid-fill voxel grid. API:
- `voxelize()` → returns `(solid, obj_ids, colors)` numpy arrays
- `to_csv(path)` → exports solid voxels as `x,y,z,r,g,b` CSV
- `to_numpy_rgba()` → returns `(N,N,N,4)` uint8 RGBA array
- `show()` → interactive rotating 3D point-cloud viewer

### `fluidform/FluidSystem.py`

FLIP/PIC-inspired particle fluid simulation on the GPU. Rendered as billboard particles via `gui_scene.particles()` (not ray-marched). Key API:
- `spawn_cube(count, center, size)` — spawn particles
- `obstacle = geometry_obj` — set SDF collision obstacle
- `update(dt)` — step physics (called automatically by `Scene.render()`)
- `SDF(p)` — metaball SDF via spatial hash (available but not wired into render pipeline)

### `fluidform/Field.py` / `fluidform/PointCloud.py`

`PointCloudField` bakes a point-cloud density into a 3D grid; the field value modulates infill thickness of TPMS lattices at render time.

---

## Physics Layer (`fluidform/Physics/`)

A standalone compressible-flow / thermodynamics library. No Taichi dependency — pure Python/NumPy. Designed to drive geometry parameters from first principles.

| Module | Provides |
|--------|---------|
| `gas_models.py` | `CaloricallyPerfectGas`, `VanDerWaals`, `PengRobinson` EOS; species database |
| `isentropic_flow.py` | Mach ratios, A/A*, CF, Isp, Vandenkerckhove Γ |
| `shock_models.py` | Normal shock, oblique shock (θ-β-M), Prandtl-Meyer expansion |
| `heat_transfer.py` | Bartz hot-gas correlation, Dittus-Boelter coolant h, 1D wall resistance |
| `pipe_hydraulics.py` | Darcy-Weisbach, Moody chart, choked/unchoked orifice, showerhead injector |
| `combustion.py` | Frozen-equilibrium adiabatic T, O/F sweep, `CombustionCEA` NASA-CEA wrapper |
| `nozzle_design.py` | Rao 80% parabolic bell, conical, convergent-arc; outputs `[(r, z)]` profile |
| `optimization.py` | Multi-variable constrained optimiser for cooling channel trade-off |

---

## Test Structure

See **`Docs/TESTING.md`** for the full guide: how to run suites, coverage map, gap analysis, and implementation queue for new tests.

```
Tests/
├── run_tests.py                        # CLI runner — subprocess per suite with timeout
├── test_sdf_primitives.py              # SDF value correctness for all 28+ primitive types
├── test_scene_sdf.py                   # BVH vs linear scan; CSG composition
├── test_visibility_pass.py             # render_visibility G-buffer
├── test_shading_pass.py                # Shading q0 pixel correctness
├── test_shading_q1.py                  # q1 tone / shadow / glass
├── test_q1_optimizations.py            # q1 performance regression
├── test_shading_compile_perf.py        # Cold/warm JIT compile budget
├── test_raytrace_mode.py               # RT hit/miss/convergence/accumulation
├── test_wireframe_mode.py              # Standard mode correctness
├── test_render_modes_integration.py    # Mode switching integration
├── test_sphere_tracer_lod.py           # LOD & radial-artifact diagnostics (A–G)
└── Renderer/
    ├── test_regression_fixes.py        # Bug-fix regression suite
    ├── test_standard_mode.py           # Standard cel-shading, floor, bbox, glass
    ├── test_rt_convergence.py          # RT path tracer — convergence, floor, glass
    └── test_mode_switching.py          # Standard↔RT state transitions
```

`run_tests.py` runs each suite in a fresh subprocess (one `ti.init` per suite) with a configurable timeout.

### LOD Diagnostic Suite (`test_sphere_tracer_lod.py`)

| Section | What it tests |
|---------|--------------|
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
                                     #    → packs GeometryObject fields into obj_buffer[]
                                     #    → _build_bvh() constructs AABB tree
scene.precompile()                   # 4. JIT-compiles Taichi kernels (first run only)
scene.render()                       # 5. GPU kernels read obj_buffer[] / bvh_nodes[]
                                     #    evaluate SDF, shade, write pixels[]
scene.show()                         # 6. Taichi window blits pixels[] to screen
```

---

## Extending the Library

### Add a new primitive

1. Subclass `Primitives` in `Primitives.py`.
2. Implement `@ti.func SDF(self, p) -> ti.f32` in the object's local frame.
3. Register the type ID in `SceneRenderer.evaluate_primitive()`.
4. Add `sync_objects_to_gpu` entry for the new type ID.

### Add a new rendering mode

1. Write a new `@ti.kernel render_<mode>(self, cam_pos, cam_target)` in `SceneRenderer.py`.
2. Assign a new `render_mode` integer constant.
3. Add the dispatch branch in `render()`.
4. Add a button in `ControlsWindow.py`.

### Add a new physics module

1. Create `fluidform/Physics/<module>.py` — pure Python, no Taichi dependency.
2. Import in the relevant example script and use outputs to parameterise geometry.

---

## Planned: RISC Optimisation Overhaul

Inspired by [PicoGK](https://github.com/leap71/PicoGK) and the RISC-for-geometry
argument in Lissner/Kayser, *[The Power of Reduced Instruction Sets](https://jlk.ae/2023/12/06/the-power-of-reduced-instruction-sets/)*.
This section describes the **target** architecture. Tracked phases live in
`ROADMAP.md` under *RISC Optimisation Overhaul*.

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

FluidForm already has most of the machinery (`sdf_grid`, `bake_sdf_grid`,
`sample_sdf_grid`, gated by `use_sdf_cache`). The overhaul promotes the grid
from an off-by-default cache to the primary render path, adds automatic
invalidation, and builds a RISC operator API on top of it.

### The RISC Instruction Set (target)

All operations act on a single `Voxels` field — a sparse narrow-band SDF grid.

| Category | Op | Purpose |
|----------|----|---------|
| **Bake** | `render_implicit(obj, bbox)` | Voxelise a `GeometryObject` into the field |
| | `render_mesh(mesh)` | Voxelise an `MeshObject` |
| | `render_lattice(lat)` | Voxelise a TPMS infill (opt-in; defaults to analytic) |
| **Bool** | `bool_add(other)` | min(a, b) |
| | `bool_subtract(other)` | max(a, -b) |
| | `bool_intersect(other)` | max(a, b) |
| **Offset** | `offset(mm)` | Dilate (+) or erode (−) — morphological offset |
| | `double_offset(d1, d2)` | Offset then offset — smooths sharp concavities |
| | `triple_offset(mm)` | Offset trio — fillets convex + concave edges |
| | `shell(thickness)` | `offset(+t/2)` − `offset(−t/2)` — hollow shell |
| | `fillet(r)` | Round convex edges |
| | `smoothen(mm)` | Remove features smaller than `mm` |
| **Filter** | `gaussian(sigma)` | Separable 3D Gaussian blur |
| | `median(r)` | Median filter — noise removal |
| | `mean(r)` | Box blur |
| **Query** | `ray_cast(ro, rd)` | Grid-accelerated ray → surface hit |
| | `closest_point(p)` | Nearest surface point to `p` |
| | `surface_normal(p)` | Gradient at `p` (central differences) |
| | `as_mesh(res)` | Marching cubes → polygon mesh |

Everything else in the renderer (visibility, shading, RT path tracer, shadows,
picker, voxelizer, STL export) becomes a **consumer** of this field. They stop
calling `scene_sdf_with_id*` and read `sample_sdf_grid(p)` directly.

### Storage: narrow-band sparse field

Current `sdf_grid` is a dense `ti.field(f32, shape=(128,128,128))` — 8 MB.
Target: a Taichi `ti.root.pointer` tree over 8³ blocks, allocated only in
voxels near the surface (|d| < ~3 voxels). Typical 256³ scenes drop to
~15–40 MB sparse instead of 64 MB dense, and 512³ becomes feasible.

Block-sparse also gives free culling: BVH-style traversal disappears because
empty blocks are never allocated.

### Dual-path dispatch (analytic fallback retained)

Some geometry must stay analytic to preserve fidelity:

- **TPMS infills** at fine periods (< ~2 mm) — baking would need 1024³+ grids.
- **Fluids** — particle positions change every frame.
- **References** — interactively edited, bake budget too high per frame.

Each `GeometryObject` grows a `bakeable: bool` flag (default `True` for
primitives, `False` for `Infills.*` and `FluidSystem`). The render path
becomes:

```
sphere_trace step:
  d_grid = sample_sdf_grid(p)              # fast path (O(1) memory lookup)
  if scene.has_analytic_layer:
    d_analytic = scene_sdf_with_id_bvh(p)  # only non-bakeable objects
    d = min(d_grid, d_analytic)
  else:
    d = d_grid
```

When no non-bakeable objects exist, the analytic BVH traversal is dropped
entirely — the hot loop shrinks to a trilinear sample and a step advance.

### Invalidation

`sync_objects_to_gpu()` already sets `_bvh_dirty`. Extend to `_grid_dirty`.
Before `render()`, if `_grid_dirty`, re-run `bake_sdf_grid()` over the
bakeable subset. `_rt_clear()` still fires for RT accumulation reset (already
correct). First-frame bake cost is paid once; steady-state cost is zero
because the flag stays clean while the camera moves.

### Compile-time win

The `evaluate_primitive` if/elif chain stops being on the hot path. It is
called **only** by `bake_sdf_grid` — one kernel, compiled once. Every other
kernel (`render_visibility`, `render_standard_opaque`, `render_raytrace_sample`,
`calc_soft_shadow_optimized`, `render_ssao`, `_dof_blur`, `render_voxelize`)
reads from `sdf_grid` and no longer inlines the 30-way dispatch.

Estimated impact: ~50–70% reduction in cold JIT time across the kernel set.
Adding a new primitive only recompiles the bake kernel.

### Deep CSG trees

Current `ObjectData` holds a single aux operand (`aux_type_id`, `aux_params`,
`aux_center`, `aux_orientation`, `csg_mode`, `csg_k`). Target: flat
`csg_nodes[]` array of `{op, left_idx, right_idx, k}`, evaluated iteratively
with a fixed-size stack (matches BVH traversal pattern). Unlocks expressions
like `(A ∪ B) − (C ∩ D)` without hand-nesting aux slots.

In the RISC model this is purely a **bake-time** concern: the CSG tree is
evaluated per voxel during `bake_sdf_grid` and never seen by the renderer.

### What this does NOT change

- Taichi as the GPU runtime. No move to CUDA/Vulkan directly.
- Standard vs Ray Trace mode selection. Both consume the voxel field.
- Python-side Physics module, Scene API, example scripts.
- TPMS infills **by default** — `bakeable=False` keeps analytic fidelity.
- Material editor, undo stack, scene I/O — all untouched.

### Reference: PicoGK correspondence

| FluidForm concept | PicoGK equivalent |
|-------------------|-------------------|
| `sdf_grid` (dense → sparse narrow-band) | `Voxels` field |
| `bake_sdf_grid` | `RenderImplicit` / `RenderLattice` / `RenderMesh` |
| Planned `scene.offset(mm)` | `Voxels.Offset(fDistMM)` |
| Planned `scene.shell(t)` | `Voxels.voxShell(fOffset)` |
| Planned `scene.smoothen(mm)` | `Voxels.Smoothen(fDistMM)` |
| Planned `scene.ray_cast()` | `Voxels.bRayCastToSurface` |
| Planned `scene.closest_point()` | `Voxels.bClosestPointOnSurface` |
| `MarchingCubes.export_sdf_to_stl` | `Voxels.mshAsMesh` |
