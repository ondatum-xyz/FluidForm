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
intersection(a, b) = max(a, b)
smooth_union(a, b) = smin(a, b, k)  # polynomial smooth-min
```

### BVH Acceleration

Objects are organised into an Axis-Aligned Bounding Box Hierarchy (BVH). During sphere tracing, the BVH is traversed first to find the nearest candidate objects, then only those SDFs are evaluated. This reduces per-step cost from O(N) to O(log N).

### Sphere Tracing (Ray Marching)

All rendering uses sphere tracing: advance the ray by `d = SDF(p)` at each step. Because `d` is a true lower-bound distance, the ray cannot overshoot a surface. Convergence criterion: `d < ε` (typically 0.001 world units).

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
| `Box` | Axis-aligned box with rounded edges |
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

### `fluidform/Infills.py`

TPMS (Triply Periodic Minimal Surface) lattice infills. All implement both `skeletal` (strut network) and `sheet` (thin shell) modes, with optional coordinate warping:

| Class | Formula |
|-------|---------|
| `Gyroid` | `sin(x)cos(y) + sin(y)cos(z) + sin(z)cos(x)` |
| `SchwarzP` | `cos(x) + cos(y) + cos(z)` |
| `SchwarzD` | Double diamond surface |
| `Lidinoid` | Lidinoid minimal surface |
| `Neovius` | Neovius surface |
| `GridLattice` | Orthogonal / diagonal / reinforced grid |

Coordinate modes: Cartesian (default), cylindrical, polar.

### `fluidform/SceneRenderer.py`

The main class `Scene` is a `@ti.data_oriented` class containing all GPU buffers and Taichi kernels. It owns:

**GPU Buffers**
| Buffer | Purpose |
|--------|---------|
| `pixels` | RGB output, written by render kernels |
| `vis_id[i,j]` | Object hit ID from visibility pass |
| `vis_depth[i,j]` | Ray depth `t` from visibility pass |
| `pixels_accum` | Accumulation buffer for TAA / RT |
| `objects_gpu[]` | Packed object data (type, transform, params, material) |
| `bvh_nodes[]` | AABB BVH tree nodes |
| `sdf_grid` | Voxel SDF grid for mesh imports |
| `lights[]` | Light positions, colours, intensities |
| `uniforms` | Per-frame scalar uniforms (camera, flags, bv params) |

**Render Pipeline**

```
precompile()
  └── Warms JIT for: render_visibility, render_standard (Standard kernel)
      Does NOT compile render_raytrace_sample (lazy, on first RT use)

render()  [called each frame]
  ├── Standard mode (render_mode == 0):
  │     render_visibility()          # sphere trace → vis_id, vis_depth
  │     render_standard()            # cel-shade vis results + render_overlays()
  │     _blend_accum() / TAA
  └── Ray Trace mode (render_mode == 1):
        [first use] render_raytrace_sample()   # JIT compile + 1 warm sample
        render_raytrace_sample()               # accumulate 1 path-trace sample
        _rt_tonemap()                          # ACES tonemap accum → pixels
```

**Rendering Modes**

*Standard* (`render_standard` kernel):
- Single-pass: reads `vis_id`/`vis_depth` from visibility. Glass objects (alpha < 0.99) get a Fresnel rim highlight + alpha blend against background; opaque objects get `n·l` quantised to 3 bands (0.2 / 0.55 / 1.0). Calls `render_overlays()` for floor/bbox.
- Default mode on startup.

*Ray Trace* (`render_raytrace_sample` kernel):
- Unidirectional path tracer, 5 bounces, 256 sphere-trace steps per bounce.
- Ray origin starts at AABB scene boundary (not camera origin) to avoid step-budget exhaustion.
- Lambertian direct lighting with soft shadow ray per light.
- Glass: refracted direction offset by `rd*0.02` to clear the entry surface.
- Cosine-weighted hemisphere sampling for diffuse indirect bounces.
- Accumulates into `rt_accum`; `_rt_tonemap` applies ACES and writes `pixels`.

**Key `@ti.func` helpers**

| Function | Purpose |
|----------|---------|
| `scene_sdf_with_id_bvh(p, show_refs)` | Full scene SDF via BVH traversal |
| `get_normal_optimized(p, obj_idx)` | Central-difference normal with object-local step |
| `render_overlays(ro, rd, t_scene, color, show_refs)` | Composite floor / bounding-box |
| `get_background(ro, rd, bg_color)` | Floor/bbox intersection for RT missed rays |
| `calc_soft_shadow_optimized(ro, rd, …)` | BVH-accelerated penumbra shadow |
| `intersect_aabb(ro, rd, mn, mx)` | Slab-method AABB ray intersection |
| `refract(I, N, eta)` | Snell's law refraction direction |
| `fresnel_schlick(cos_theta, F0)` | Schlick Fresnel approximation |
| `distribution_ggx / geometry_smith` | GGX microfacet BRDF terms |

### `fluidform/ControlsWindow.py`

A separate `tkinter` OS window (avoids Taichi GUI freeze when mouse enters the panel). Exposes:
- Rendering mode toggle: **Standard** / **Ray Trace**
- Slice plane X/Y/Z controls
- Build volume / floor / bbox visibility toggles
- SDF cache controls
- Video capture

### `fluidform/MeshObject.py`

Converts STL/3MF meshes to a voxel SDF grid via `trimesh` + signed distance baking. Inherits `GeometryObject`; the `SDF(p)` method tri-linearly interpolates the grid. Resolution controlled by `grid_res` (default 128).

### `fluidform/MarchingCubes.py`

Exports any scene's SDF back to a polygon mesh (STL) using marching cubes. Useful for 3D-printing workflow: design in implicit form → export to slicer.

### `fluidform/FluidSystem.py`

FLIP/PIC particle fluid simulation on the GPU. Outputs particle positions/colours for rendering as metaballs (smooth-union of spheres via SDF). Not yet integrated into the main BVH scene.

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

```
Tests/
├── run_tests.py                      # Test runner — subprocess per suite with timeout
├── test_sdf_primitives.py            # SDF value correctness for all primitives
├── test_scene_sdf.py                 # BVH traversal, CSG composition
├── test_visibility_pass.py           # render_visibility kernel
├── test_shading_pass.py              # Shading q0/q1 kernels
├── test_shading_q1.py                # q1-specific tone/shadow tests
├── test_q1_optimizations.py          # q1 performance regression
├── test_shading_compile_perf.py      # Precompile timing
├── test_raytrace_mode.py             # RT kernel — basic hit/miss/convergence
├── test_wireframe_mode.py            # Standard mode correctness
├── test_render_modes_integration.py  # Mode switching integration
└── Renderer/
    ├── test_regression_fixes.py      # Regression tests for the 5 fixed bugs
    ├── test_standard_mode.py         # Standard cel-shading, floor, bbox, glass transparency
    ├── test_rt_convergence.py        # RT path tracer — convergence, floor, glass, banding
    └── test_mode_switching.py        # Standard↔RT switching, UI labels, lazy compile
```

`run_tests.py` runs each suite in a subprocess with a configurable timeout. Results are aggregated and printed with per-suite pass/fail counts.

---

## Data Flow: Adding a New Object

```python
box = Box(center=..., bounds=...)    # 1. Python object — stores params
box.material = mat.copper            # 2. Set material
scene = Scene(objects=[box])         # 3. Scene.__init__ calls sync_objects_to_gpu()
                                     #    → packs GeometryObject fields into objects_gpu[]
                                     #    → _build_bvh() constructs AABB tree
scene.precompile()                   # 4. JIT-compiles Taichi kernels (first run only)
scene.render()                       # 5. GPU kernels read objects_gpu[] / bvh_nodes[]
                                     #    evaluate SDF, shade, write pixels[]
scene.show()                         # 6. Taichi window blit pixels[] to screen
```

---

## Extending the Library

### Add a new primitive

1. Subclass `Primitives` in `Primitives.py`.
2. Implement `@ti.func SDF(self, p) -> ti.f32` in the object's local frame.
3. Register the type ID in `SceneRenderer.evaluate_primitive()`.

### Add a new rendering mode

1. Write a new `@ti.kernel render_<mode>(self, cam_pos, cam_target)` in `SceneRenderer.py`.
2. Assign a new `render_mode` integer constant.
3. Add the dispatch branch in `render()`.
4. Add a button in `ControlsWindow.py`.

### Add a new physics module

1. Create `fluidform/Physics/<module>.py` — pure Python, no Taichi dependency.
2. Import in the relevant example script and use outputs to parameterise geometry.
