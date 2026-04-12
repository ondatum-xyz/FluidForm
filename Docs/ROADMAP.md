# FluidForm — Roadmap

Features not yet implemented, grouped by theme. See BUGS.md for open defects.
Effort annotations: S = hours, M = days, L = week+.

---

## RISC Optimisation Overhaul

Target architecture described in `ARCHITECTURE.md` → *Planned: RISC Optimisation
Overhaul*. Inspired by [PicoGK](https://github.com/leap71/PicoGK) and
[The Power of Reduced Instruction Sets](https://jlk.ae/2023/12/06/the-power-of-reduced-instruction-sets/).

Goal: collapse the live 30-way analytic SDF dispatch into a single voxel
field, consumed by every render kernel as trilinear samples. Compile time
drops ~50–70%; runtime hot loop shrinks to one memory lookup per step; a
minimal universal operator set (offset / shell / smoothen / boolean /
filter / query) becomes available on the Python API.

### Phase 1 — Foundation (S)

- **[ ] Audit remaining `ti.static` unrolls** (S)
  Grep for `ti.static` over object lists anywhere in `SceneRenderer.py`.
  Goal: confirm no kernel compile-cost scales with `len(scene.objects)`.
  `scene_sdf_with_id` / `get_object_sdf` already data-driven — audit the
  rest (shadow, SSAO, DOF, RT, voxelizer).

- **[ ] Rename the kernel catalog** (S)
  Formalise the RISC kernel names in `SceneRenderer.py`:
  `bake_scene_to_grid`, `apply_offset`, `apply_shell`, `apply_gaussian`,
  `render_visibility`, `render_shading`, `ray_cast`, `closest_point`.
  No behaviour change — pure rename for discoverability.

- **[ ] Add `bakeable` flag on `GeometryObject`** (S)
  Default `True`; override to `False` in `Infills.*`, `FluidSystem`,
  `References`. Used by Phase 2 to partition the scene into voxel vs
  analytic subsets. Zero runtime effect until Phase 2 ships.

### Phase 2 — Voxel bake path becomes primary (M)

- **[ ] Narrow-band sparse `sdf_grid`** (M)
  Replace dense `ti.field(f32, shape=(128,128,128))` with a `ti.root.pointer`
  block-sparse tree (8³ blocks). Allocate only near the surface
  (|d| < ~3 voxels). Target resolution 256³ effective, 512³ feasible.
  Memory drops from 64 MB dense → ~20 MB typical sparse.

- **[ ] Automatic grid invalidation** (S)
  Extend `_bvh_dirty` → `_grid_dirty`. `sync_objects_to_gpu()` sets both.
  `render()` rebakes lazily on the first clean frame after dirty.

- **[ ] Dual-path visibility kernel** (M)
  `render_visibility` samples `sdf_grid` first; adds analytic BVH layer
  only when `has_analytic_layer == True` (i.e. scene contains
  non-bakeable objects). When all objects are bakeable, the inner loop
  shrinks to `sample_sdf_grid(p)` + step advance — no dispatch, no tree.

- **[ ] Port RT path tracer to voxel field** (M)
  `render_raytrace_sample` currently calls `scene_sdf_with_id_bvh` per step.
  Switch to `sample_sdf_grid` with analytic fallback. Glass/refraction
  continues to work because the grid stores signed distance, not occupancy.

- **[ ] Benchmark: voxel vs analytic** (S)
  Add `Tests/bench_risc_voxel_path.py` — runs `ComplexGyroid`,
  `MultiPrimitive`, and `BoxIntersectGyroid` at 512×512 in both modes,
  records ms/frame, cold JIT time, and peak GPU memory. Regression gate
  for later phases.

### Phase 3 — RISC voxel operators (M)

- **[ ] `scene.offset(mm)`** (S)
  Single-pass stencil: `sdf_grid[I] -= mm` on the narrow-band cells,
  re-extend band if `|mm|` exceeds one block. Wraps PicoGK's `voxOffset`.

- **[ ] `scene.shell(thickness)`** (S)
  Composition: `offset(+t/2)` then subtract `offset(−t/2)` via a second
  field. Mirrors `Voxels.voxShell`.

- **[ ] `scene.smoothen(mm)`** (M)
  Double/triple-offset chain per PicoGK — `offset(+mm); offset(−mm)` removes
  features smaller than `mm` without rounding large curvature.

- **[ ] `scene.fillet(radius)`** (M)
  Over-offset pattern: `offset(−r); offset(+2r); offset(−r)`. Rounds convex
  edges while preserving overall form.

- **[ ] `scene.gaussian(sigma)` / `median(r)` / `mean(r)`** (M)
  Separable 3D filters on the sparse grid. Gaussian first (largest
  utility); median for mesh-import cleanup; mean as free byproduct.

- **[ ] Python API: `scene.bool_add/subtract/intersect(other_scene)`** (S)
  Field-level boolean ops between two baked scenes. Mirrors PicoGK's
  `BoolAdd` / `BoolSubtract` / `BoolIntersect`.

### Phase 4 — Deep CSG trees (M)

- **[ ] Flat `csg_nodes[]` tree in `ObjectData`** (M)
  Replace the 2-operand `aux_type_id`/`aux_*`/`csg_mode` slots with a
  flat array `csg_nodes: CSGNode.field(shape=256)` where each node stores
  `{op, left_idx, right_idx, k}`. Evaluated iteratively in
  `bake_scene_to_grid` with a fixed-depth stack. Unlocks
  `(A ∪ B) − (C ∩ D)` without aux hacks. Bake-time only — renderer never
  sees the tree.

- **[ ] Python CSG builder API** (S)
  `a.union(b).subtract(c.intersect(d))` chains construct the flat tree.
  Backwards-compatible with current 2-operand usage.

### Phase 5 — RISC query API (S)

- **[ ] `scene.ray_cast(origin, dir) → (hit, normal, obj_id)`** (S)
  Grid-accelerated sphere trace exposed as a Python call. Replaces the
  ad-hoc `pick_object_at` ray marcher and enables snap tools.

- **[ ] `scene.closest_point(p) → (point, normal)`** (S)
  Gradient descent on `sdf_grid`. Used by future constraint solvers and
  the measurement tool.

- **[ ] `scene.surface_normal(p) → normal`** (S)
  Expose `get_normal_optimized` as a public query. Currently internal to
  shading kernels.

### Phase 6 — Compile-time teardown (S)

- **[ ] Drop `evaluate_primitive` from render kernels** (S)
  Once Phase 2 is stable and benchmarks confirm parity, delete the
  `if use_sdf_cache` branches in render kernels and call `sample_sdf_grid`
  unconditionally (with analytic fallback only when `has_analytic_layer`).
  `evaluate_primitive` remains live inside `bake_scene_to_grid` only.
  Expected impact: 50–70% cold JIT time reduction across all render
  kernels. Measured against the Phase 2 benchmark.

- **[ ] Test: regression gate on JIT time** (S)
  Extend `test_shading_compile_perf.py` with a pre/post RISC budget.
  Fails if compile time of any render kernel exceeds the Phase 6 target.

### Phase 7 — Documentation & examples (S)

- **[ ] Rewrite `ARCHITECTURE.md` current-state sections** (S)
  After Phase 6, demote *Planned: RISC Optimisation Overhaul* to a
  historical note and fold the new model into the main architecture
  description (SDF Evaluation Paths, Render Pipeline, Type ID Mapping).

- **[ ] New example: `Examples/example_risc_ops.py`** (S)
  Shows `scene.offset`, `scene.shell`, `scene.smoothen`, `scene.fillet`
  in action on a primitive stack. Serves as end-to-end test.

### What stays untouched

- Taichi as the GPU runtime.
- Standard / Ray Trace mode selection.
- TPMS infills at fine periods (stay analytic via `bakeable=False`).
- Fluid simulation, Physics module, material editor, undo, scene I/O.

---

## Fluid Simulation

- **[x] Interactive fluid controls in GUI** (S)
  Spawn particles at runtime, reset, pause/step buttons in ControlsWindow.
  Physics is already implemented — this is purely UI wiring.

- **[ ] Fluid metaball SDF in ray march pipeline** (M)
  `FluidSystem.SDF()` exists but is not wired into `render_visibility`.
  Currently fluids render as billboards only.
  Main challenge: dynamic particle count changes between frames; BVH rebuild
  strategy needed.

- **[ ] Fluid particle→SDF export for 3D printing** (M)
  Freeze a fluid shape to a static SDF for STL export.
  Needs marching cubes over the metaball field.

---

## Rendering

- **[ ] RT mode: dynamic scene support** (M)
  Any `sync_objects_to_gpu()` call currently clears RT accumulation entirely.
  Approach: `scene_dirty` flag + single low-sample RT frame (1–4 spp, stride=4)
  for immediate feedback, then progressive accumulation while the scene is static.
  For per-frame animations: fixed low budget (4 spp), no reset between frames.
  Long-term: temporal reprojection to reuse samples from the previous frame.

- **[ ] Image-Based Lighting (IBL)** (L)
  Load an HDRI, sample for environment specular/diffuse.
  Requires: texture field, spherical mapping, integration into raster + RT shading paths.

- **[ ] RT mode: Multi-Importance Sampling (MIS)** (L)
  Balance BSDF and light sampling for faster convergence on small/bright lights.

- **[ ] RT mode: volumetric scattering** (L)
  Fog / participating media for glass objects.

- **[ ] RT mode: denoiser** (L)
  OIDN or SVGF temporal denoiser for faster perceptual convergence.

- **[ ] Adaptive LOD for lattice infills** (M)
  Coarser SDF evaluation far from camera, fine near camera.
  `lod_min` min-step partially handles this; a proper version would increase
  effective TPMS period at distance.

---

## Geometry

- **[ ] Displacement map support** (L)
  Sample a field/texture to perturb surface normals.
  Requires texture infrastructure not yet present.

- **[x] Pipe network builder** (S)
  Python-side utility to auto-connect `Pipe` primitives at joints.
  No GPU work required.

---

## Export

- **[ ] STEP / BREP export investigation** (M)
  Investigate via CadQuery; may require marching cubes as an intermediate step.

---

## Scene Management

- **[x] Live material editor** (S)
  Sliders in ControlsWindow that write directly to `obj_buffer[i].material` and
  call `sync_objects_to_gpu()`. Straightforward GUI plumbing.

- **[x] Field.py — expose influence strength in GUI slider** (S)
  Single slider in ControlsWindow for `PointCloudField` influence weight.

---

## Testing / Infrastructure

See TESTING.md for the full test implementation plan and priority queue.

- **[x] `Tests/test_undo_stack.py`** (S) — pure Python UndoStack unit tests
- **[x] `Tests/test_physics.py`** (S) — analytic formula correctness for Physics/
- **[x] `Tests/test_scene_undo.py`** (M) — Scene-level undo/redo integration (after BUG-01 fix)
- **[x] `Tests/test_scene_io.py`** (M) — SceneIO round-trip tests
- **[x] `Tests/test_ssao.py`** (M) — SSAO kernel pixel correctness
- **[x] `Tests/test_export.py`** (M) — MarchingCubes / Voxelizer export tests
- **[x] CI workflow** (S) — GitHub Actions for pure-Python suites (no GPU needed)
- **[x] Gyroid ring-artifact regression in `test_sphere_tracer_lod.py`** (S) — Section H
