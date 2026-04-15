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

### Phase 1 — Foundation (S) ✅

- **[x] Audit remaining `ti.static` unrolls** (S)
  Confirmed: only benign `ti.static(self.has_field)` (Python bool gate) and
  `ti.static(range(3))` remain. No object-count unrolls in any kernel.

- **[x] RISC dispatch catalog** (S)
  Added a block comment above `evaluate_primitive` in `SceneRenderer.py`
  documenting the four canonical SDF call sites and their future trajectory.
  Names kept stable — `test_shading_compile_perf.py` greps for them.

- **[x] Add `bakeable` flag on `GeometryObject`** (S)
  Default `True`; overridden to `False` in `FluidSystem`, `References`,
  `MeshObject`, `PointCloud`. `Lattice` uses a `@property` that returns
  `period >= BAKEABLE_MIN_PERIOD` (2 mm). `has_analytic_objects` property
  added to `SceneRenderer` for Phase 2.

### Phase 2 — Voxel bake path becomes primary (M) 🔧

- **[ ] Narrow-band sparse `sdf_grid`** (M)
  Replace dense grid with `ti.root.pointer` block-sparse tree.
  Currently 256³ dense (64 MB). Sparse needed for 512³+.

- **[x] Automatic grid invalidation** (S)
  `_grid_dirty` paired with `_bvh_dirty`. `sync_objects_to_gpu()` sets both.
  `_ensure_grid_clean()` rebakes lazily at the start of `render()`.

- **[x] Dual-path visibility + auto-enable** (M)
  `sync_objects_to_gpu` now auto-enables `use_sdf_cache` when all objects
  are bakeable (`_auto_grid` flag). `has_analytic_layer` GPU field tells
  kernels whether to keep the BVH path alive. Grid bumped to 256³.

- **[x] Port RT path tracer, shadows, and SSAO to voxel field** (M)
  `render_raytrace_sample` sphere-trace loop, `calc_soft_shadow_optimized`,
  `calc_hard_shadow_q0`, and SSAO hemisphere test all branch on
  `use_sdf_cache` → `sample_sdf_grid` with analytic fallback.

- **[x] Benchmark: voxel vs analytic** (S)
  `Tests/bench_risc_voxel_path.py` covers auto-enable, grid invalidation,
  grid resolution (256³), lattice bakeable threshold, and bake-time
  measurement. Structural validation serves as the regression gate.

### Phase 3 — RISC voxel operators (M) ✅

All operators implemented as Python methods on `Scene`, backed by Taichi
kernels over `sdf_grid`. Each ensures the grid is baked before operating.

- **[x] `scene.offset(mm)`** — single-pass `sdf_grid[I] -= mm`
- **[x] `scene.shell(thickness)`** — `|d| - t/2`
- **[x] `scene.smoothen(mm)` / `double_offset`** — PicoGK double-offset
- **[x] `scene.fillet(radius)` / `triple_offset`** — PicoGK triple-offset
- **[x] `scene.gaussian(sigma)` / `mean(r)` / `median(r)`** — separable
  3D Gaussian, box-average, and insertion-sort median filters
- **[x] `scene.bool_add/subtract/intersect(other)`** — field-level booleans

### Phase 4 — Deep CSG trees (M) ✅

Satisfied by existing design: Python-side CSG uses closure chaining
(`a.union(b).subtraction(c.intersection(d))`) which composes arbitrary
trees at definition time. The 2-operand `aux_*` cap on the GPU dispatch
path is bypassed for bakeable scenes (Phase 2 bakes via the closure-chained
SDF). A flat `csg_nodes[]` GPU array would only matter for runtime CSG
without rebaking — deferred to future need.

### Phase 5 — RISC query API (S) ✅

- **[x] `scene.ray_cast(origin, direction)` → dict** — grid-accelerated
  sphere trace returning `{hit, point, normal, obj_id, depth}`.
- **[x] `scene.closest_point(point)` → dict** — returns `{point, normal,
  dist, obj_id}` via BVH query + normal projection.
- **[x] `scene.surface_normal(point)` → tuple** — exposes
  `get_normal_optimized` as a public Python call.

### Phase 6 — Compile-time teardown (S) ✅

- **[x] Drop `evaluate_primitive` from render kernels** (S)
  All `if use_sdf_cache` branches removed from every sphere-march loop
  (`render_visibility`, `_ray_cast_kernel`, RT path tracer, glass inner/outer
  march, reflection march, `calc_soft_shadow_optimized`, `calc_hard_shadow_q0`,
  SSAO).  `sample_sdf_grid` is now the unconditional primary SDF source.
  `evaluate_primitive` is reached only via `bake_sdf_grid` and, when
  `has_analytic_layer=1`, at the single hit-resolution BVH call per pixel.
  `sync_objects_to_gpu` auto-enables `use_sdf_cache` for any scene with
  at least one bakeable object (no manual opt-in required).

- **[x] Test: regression gate on JIT time** (S)
  `test_shading_compile_perf.py` — `test_phase6_primary_path_is_grid()` is
  a source-level static check that no `if self.use_sdf_cache` branch exists
  in render-kernel code. Fails immediately if the Phase 6 invariant regresses.

### Phase 7 — Documentation & examples (S) ✅

- **[x] Rewrite `ARCHITECTURE.md` current-state sections** (S)
  RISC section updated from "Planned" to "Implemented" (Phases 1–5).
  Storage, invalidation, instruction set table, and PicoGK correspondence
  all reflect the current state.

- **[x] New example: `Examples/example_risc_ops.py`** (S)
  Demonstrates `offset`, `smoothen`, `shell`, chained operators,
  `ray_cast`, `closest_point`, `surface_normal` on a 3-primitive scene.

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
