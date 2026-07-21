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
- **[x] `scene.smoothen(mm)`** — PicoGK double-offset
- **[x] `scene.fillet(radius)`** — PicoGK triple-offset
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

- **[x] New example: `Examples/Benchmark/example_risc_ops.py`** (S)
  Demonstrates `offset`, `smoothen`, `shell`, chained operators,
  `ray_cast`, `closest_point`, `surface_normal` on a 3-primitive scene.

### Phase 8 — RT Dynamic Scene Support (M)

> **Status: ✅ Implemented** — see notes below.

Interactive editing in RT mode currently triggers a hard `_rt_clear()` on every
`sync_objects_to_gpu()` call, wiping all accumulated samples and restarting
progressive refinement from scratch. This causes jarring visual flashes when
moving a slider or tweaking a material.

- **[x] `_scene_dirty` flag and animation mode** (S)
  `sync_objects_to_gpu()` sets `_scene_dirty = True` instead of directly calling
  `_rt_clear()`. `render()` consumes the flag once at the start of the RT path:
  clears buffers, resets to stride=4, and begins a new accumulation cycle.
  `_restore_state()` (undo/redo) retains its explicit `_rt_clear()` — hard state
  changes should immediately reflect the restored geometry.
  `ControlsWindow._draw_material()` removes its direct `_rt_clear()` call; the
  flag mechanism handles restart gracefully.

- **[x] Per-frame animation path** (S)
  When objects change every frame (live fluid, animated parameters), `render()`
  detects repeated `_scene_dirty` flags and caps at stride=4 (1 sample/frame,
  no accumulation between frames). Progressive accumulation resumes the moment
  the scene is stable for ≥ 1 frame. Flag: `_anim_mode` (bool, auto-set when
  `_scene_dirty` fires on ≥ 2 consecutive frames).

### Phase 9 — Narrow-Band Sparse SDF Grid (M)

> **Status: ⛔ Reverted** — commit `a1a52f8` ("fix(renderer): restore PBR shading
> as default, drop sparse grid"), April 2026. Reason: `ti.root.pointer` SNodes
> are unsupported on the Metal and CPU backends — the two backends this project
> actually ships on. `SceneRenderer.py` currently has none of the fields this
> section describes (`sdf_coarse`, `_narrow_band_world`, `_BLOCK_SIZE`,
> `_sdf_block` — zero grep hits) and uses a plain dense
> `ti.field(f32, shape=(256,256,256))` again. The checklist below is kept as a
> historical record of what was tried; do not treat it as describing current
> code. If sparse storage is revisited, it needs a mechanism that works on
> Metal/CPU (e.g. a coarse dense occupancy mask alongside the dense field, or
> CPU-side bounds-only baking), not a retry of the same SNode approach.

Replace the dense `ti.field(f32, shape=(256,256,256))` (64 MB, fixed resolution)
with a `ti.root.pointer` block-sparse layout. Only voxel blocks within the narrow
band of the surface are allocated. Enables substantial memory reduction and cuts
bake time by skipping empty space.

- **[x] Block-sparse `sdf_grid`** (M)
  Layout: `ti.root.pointer(ti.ijk, (32,32,32)).dense(ti.ijk, (8,8,8)).place(sdf_grid)`.
  For 256³: 32³ pointer blocks × 8³ dense leaf = 256³ addressable cells. Blocks outside
  the narrow band (`|SDF| ≥ _narrow_band_world`) are never activated.

- **[x] Two-pass bake: coarse + narrow-band** (M)
  `_bake_coarse_pass()`: 32³ = 32 768 BVH queries → `sdf_coarse` (dense 32³ block-centre
  SDF). `_bake_narrow_band_pass(narrow_band)`: iterates 256³ via `ti.ndrange`, activates
  and writes only cells where `|coarse_d| < narrow_band`. `_narrow_band_world` = 3 blocks
  × 8 voxels × voxel_size (≈ 9 mm for a 100 mm build volume).

- **[x] `sdf_coarse` fallback in `_safe_grid_fetch`** (S)
  `ti.is_active(self._sdf_block, [bi, bj, bk])` gates the fine read; inactive blocks
  return `sdf_coarse[bi, bj, bk]`. Prevents spurious zero-crossings at band edges
  during trilinear sampling in `sample_sdf_grid`.

- **[x] Boolean ops correctness** (M)
  `_grid_bool_min/subtract/max` rewritten to use `ti.ndrange` (reaches cells active
  in either grid). Coarse fallback applied to both self and other via `ti.is_active` /
  `other_coarse` parameter, preserving sparsity in the result.

- **[x] Pre-allocated `sdf_scratch`** (S)
  Dense 256³ scratch field declared once in `__init__`; replaces three per-call
  `ti.field(shape=grid_res)` allocations in `gaussian`, `mean`, `median` that leaked
  memory on every operator call.

- **[x] Benchmark gate** (S)
  `bench_risc_voxel_path.py` extended with four Phase 9 tests: coarse-pass
  population check, sparse activation ratio < 100%, `sdf_scratch` pre-allocation
  assertion, and memory-estimate report showing actual MB reduction.

- **[ ] 512³ grid option** (S) — deferred to Phase 10+
  `_BLOCK_SIZE = 8`, `_n = 256` are Python-side constants; changing `_n = 512`
  gives 512³ addressable cells at the same block granularity. A `grid_res`
  constructor parameter can expose this when needed.

### Phase 10 — Adaptive LOD for Lattice Infills (M)

> **Status: ✅ Implemented** — April 2026.

TPMS lattices (Gyroid, SchwarzP, etc.) have uniform `period` throughout the volume.
Far from the camera, sub-pixel lattice channels waste march steps on detail the
renderer can't resolve. `lod_min` partially addresses this via a minimum step
proportional to `d_scene`; Phase 10 scales the effective lattice period at distance.

- **[x] Camera-distance `lod_period` scaling** (M)
  `d_total: ti.f32` threaded through the full SDF call chain:
  `scene_sdf_with_id_bvh → get_object_sdf → evaluate_single_sdf → evaluate_primitive`.
  In `evaluate_primitive` for lattice type IDs 3–8 and 29–31:
  `p_eff = period × (1 + lod_factor × max(d_total − lod_near, 0) / lod_far)`.
  `lod_params = Vector([p_eff, params.y, params.z, params.w])` replaces `params` for
  all TPMS SDF functions; non-lattice types use the original `params`.
  Four Taichi scalar fields: `lod_enabled` (i32, default 1), `lod_factor` (f32, 0.5),
  `lod_near` (f32, 5.0 mm), `lod_far` (f32, 50.0 mm).
  Convention: `d_total = 0.0` disables LOD — used in bake passes, shadow rays,
  SSAO, AO, normals, and all API kernels; `d_total > 0` used in primary march loops.

- **[x] Period-aware `bakeable` threshold** (S)
  `BAKEABLE_MIN_PERIOD` raised 2 mm → 4 mm in `Infills.py`. A 4 mm lattice
  contributes `period × lod_factor = 2 mm` minimum detail, still above the 256³ voxel
  size (~0.4 mm/vox for a 100 mm build volume).

- **[x] ControlsWindow LOD section** (S)
  "Lattice LOD" group in the Controls tab: LOD Enabled checkbox + Factor/Near/Far
  sliders (visible only when enabled).

- **[x] Tests — Section G in `test_sphere_tracer_lod.py`** (S)
  G1: LOD fields exist with correct defaults. G2: BAKEABLE_MIN_PERIOD == 4.0.
  G3: |SDF(d_total=100)| ≥ |SDF(d_total=0)| — coarsening confirmed.
  G4: lod_enabled=0 makes d_total irrelevant (no-op). G5: render time with LOD ≤
  1.20× render time without LOD (no significant overhead regression).

- **[x] Example: `Examples/Benchmark/example_lod.py`** (S)
  Non-bakeable Gyroid (period=3 mm) in a bounding box; prints LOD scale table;
  live LOD controls in-window.

### Phase 11 — Fluid Metaball SDF in Render Pipeline (M) ✅

> **Status: Complete.**  `FluidSystem.SDF()` is wired into the analytic
> `has_analytic_layer` render path via `type_id = 32`.  Per-frame BVH
> AABB tracking and spatial-hash rebuild are handled automatically.

- **[x] Wire `FluidSystem.SDF` into `has_analytic_layer` path** (M)
  `type_id = 32` assigned in `sync_objects_to_gpu()`.  `params.x` stores
  the fluid system index so `evaluate_primitive` can dispatch via a
  `ti.static` unroll over `self.fluid_systems`.  The `type_id == -1`
  fallback no longer applies to `FluidSystem`.

- **[x] Per-frame spatial-hash rebuild** (S)
  `FluidSystem.update()` already calls `self.grid.build(...)` on each
  physics step.  `Scene.render()` calls `fs.update(physics_dt)` every
  frame; the hash is therefore always current before the render kernels run.

- **[x] BVH AABB for FluidSystem** (S)
  `_build_bvh()` detects `FluidSystem` instances and computes a tight
  world-space AABB from live `pos` data padded by `radius + 0.35`
  (smooth-union reach).  `render()` sets `_bvh_dirty = True` after each
  fluid update so the AABB is rebuilt every frame.

- **[x] Test** (S)
  `Tests/test_fluid_sdf.py` — five tests (H1–H5): type_id assignment,
  SDF sign at particle centre, AABB coverage, per-frame dirty flag, and
  visibility-pass fluid hit detection.  Registered in `run_tests.py`.

### Phase 12 — Fluid Particle → SDF Export (M) ✅

> **Status: Complete.**  `Scene.freeze_fluid()` samples the metaball SDF
> over a tight AABB and exports a watertight STL via marching cubes.

- **[x] `scene.freeze_fluid(fluid, filename=None, resolution=128, bounds=None)`** (M)
  Evaluates `fluid.SDF(p)` (world-space metaball SDF) over a dense voxel
  grid, runs `skimage.measure.marching_cubes` at level 0.0, and returns a
  `trimesh.Trimesh`.  `bounds` defaults to particle AABB + `radius+0.5`.
  Requires `trimesh` and `scikit-image` (advisory `ImportError` if absent).

- **[x] STL watertightness check** (S)
  `mesh.is_watertight` checked; a human-readable advisory is printed when
  the mesh has open edges (particles near the sampling boundary).

- **[x] MarchingCubes Phase 10 regression fix** (S)
  `export_sdf_to_stl` and `export_multi_material_stl` were calling
  `scene_sdf_with_id` / `get_object_sdf` with 2 arguments after Phase 10
  extended both to 3.  Both call sites patched.

- **[x] Tests** (S)
  `Tests/test_fluid_export.py` Section I (I1–I5): no-particle None return,
  mesh production, volume within 20% of analytic estimate, STL file write,
  Phase 10 signature regression guard.  Registered in `run_tests.py`.

### Phase 13 — STEP / BREP Export (M) ✅

> **Status: Complete.**  Pure-Python analytic STEP writer; CadQuery investigated
> and documented (not installed).

- **[x] CadQuery investigation** (S)
  `cadquery` is absent in the deployment environment.  Documented via J7 test.
  The analytic path is used as primary; CadQuery remains an optional future path.

- **[x] `StepWriter` — pure-Python ISO 10303-21 AP214 writer** (M)
  `fluidform/StepWriter.py`: `write_scene_step(objects, path)` supports Box,
  Sphere, and Cylinder with correct B-Rep topology (MANIFOLD_SOLID_BREP,
  CLOSED_SHELL, ADVANCED_FACE, shared EDGE_CURVEs).  Zero external dependencies.

- **[x] `scene.export_step(path, analytic=None)`** (S)
  Auto-selects analytic path when all scene objects are supported primitives;
  falls back to MarchingCubes + trimesh for mixed/mesh scenes.

- **[x] Tests** (S)
  `Tests/test_step_export.py` Section J (J1–J7): header validity, Box B-Rep
  entities, Sphere SPHERICAL_SURFACE, Cylinder CYLINDRICAL_SURFACE, multi-solid,
  unsupported-skip behaviour, CadQuery investigation note.

### Phase 14 — Image-Based Lighting (M) ✅

> **Status: Complete.**  Equirectangular HDRI texture fully wired into all three
> render paths (quick, quality, RT path tracer) with ambient IBL.

- **[x] HDRI texture field** (M)
  `hdri_pixels`: `ti.Vector.field(3, ti.f32, shape=(1024, 512))`.
  `hdri_enabled` (i32, default 0) and `hdri_exposure` (f32, default 1.0)
  scalar control fields.  All declared in `SceneRenderer.__init__`.

- **[x] `scene.load_hdri(path)`** (M)
  Loads any format supported by `imageio` (HDR/EXR) or PIL (LDR).  Resamples
  to 1024×512 in Python, uploads via `from_numpy`.  `hdri_enabled` set to 1.
  `scene.clear_hdri()` reverts to solid background colour.

- **[x] `sample_hdri(rd)` @ti.func** (S)
  Equirectangular projection: `θ = acos(rd.y)`, `φ = atan2(rd.z, rd.x)`.
  Returns `hdri_pixels[u, v]`; caller scales by `hdri_exposure`.

- **[x] Sky override in `get_background()`** (S)
  When `hdri_enabled == 1`, `bg_color` is replaced with
  `sample_hdri(rd) × hdri_exposure` before any BBox/floor logic.
  Affects: standard ray misses, reflection misses, refraction background.

- **[x] Ambient IBL in all shading kernels** (S)
  Quick-render (`ibl_q`), quality-render (`ibl`), and RT path-tracer (`ibl_rt`)
  ambient terms sample `sample_hdri(n)` in the surface-normal direction when
  HDRI is loaded, replacing `bg_color` as the environment irradiance.

- **[x] Tests** (S)
  `Tests/test_ibl.py` Section K (K1–K9): field declarations, `load_hdri`
  signature, `clear_hdri`, projection math, `get_background` override, IBL
  wiring in all three render kernels, normalisation/transpose correctness.

### Phase 15 — RT Path Tracer Quality (M) ✅

> **Status: Complete.** Temporal EMA denoiser + MIS infrastructure.

- **[x] Temporal EMA denoiser** (M)
  `td_enabled` (i32, 0), `td_alpha_motion` (f32, 0.1), `td_alpha_static` (f32, 0.05)
  scalar control fields.  `_rt_tonemap_ema(alpha)` @ti.kernel blends the newly
  tonemapped frame with the previous `pixels_accum` via:
  `pixels_accum ← prev × (1 − α) + new × α`.
  Orbit mode uses `td_alpha_motion` (faster fade: ~10 frames to settle).
  Static full-resolution uses `td_alpha_static` (gentle 20-frame blend).
  Both fall back to the original `_rt_tonemap()` overwrite when `td_enabled == 0`.

- **[x] MIS groundwork: PDF helpers + power heuristic** (M)
  `_lambert_pdf(n, l)` — cosine-weighted hemisphere: `p = max(n·l, 0) / π`.
  `_ggx_pdf(n, h, v, roughness)` — GGX VNDF PDF via existing `distribution_ggx`:
  `p = D(h) × (n·h) / (4 × (v·h))`.
  `_mis_power_weight(pdf_a, pdf_b)` — Veach (1997) power heuristic β=2:
  `w = pdf_a² / (pdf_a² + pdf_b²)`.
  `nee_enabled` (i32, 0) flag reserved for future NEE/MIS activation.

- **[x] Tests** (S)
  `Tests/test_rt_quality.py` Section L (L1–L9): all pass.

- **[x] Full NEE integration** (L) — Phase 16
  `nee_enabled` flag (i32, 0) gates MIS weight application.  When enabled,
  each direct-light contribution is scaled by `_mis_power_weight(1.0, p_bsdf)`
  where `p_bsdf` is `_ggx_pdf` (metallic) or `_lambert_pdf` (diffuse).
  Zero overhead when disabled. See Phase 16 entry below.

- **[ ] Volumetric scattering** (L) — deferred
  Participating media (fog, glass interiors) via delta tracking.

- **[ ] OIDN wrapper** (L) — deferred
  Optional offline quality pass using OpenImageDenoise.

### Phase 16 — Full NEE / MIS Integration (M) ✅

> **Status: Complete.**  MIS power-heuristic weights applied to the RT
> direct-lighting loop when `nee_enabled == 1`.

- **[x] MIS weight on direct lighting** (M)
  Inside `render_raytrace_sample`, after computing `direct` for each light:
  when `nee_enabled == 1`, compute `p_bsdf = _ggx_pdf(...)` (metallic) or
  `_lambert_pdf(...)` (diffuse), then `direct *= _mis_power_weight(1.0, p_bsdf)`.
  For delta lights `p_nee = 1.0`; the weight is ≈ 1 now but will become
  significant when area lights are added (both sampling strategies compete).

- **[x] Zero overhead when disabled** (S)
  The MIS block is wrapped in `if self.nee_enabled[None] == 1` so the default
  `nee_enabled = 0` path takes no additional GPU work.

- **[x] Tests** (S)
  `Tests/test_nee_mis.py` Section M (M1–M7). Registered as `nee_mis` suite.

- **[ ] Area light NEE sampling** (L) — deferred to Phase 17
  Sample random points on emissive scene objects; apply balance-heuristic
  weight against BSDF PDF to prevent double-counting with the scatter path.

### Phase 17 — Baseline profiling (prerequisite for everything below) (S)

> **Status: ✅ Done.** Numbers below measured on the CPU Taichi backend (no
> GPU available in this environment — Taichi's `adaptive_arch_select` fell
> back to `x64` after CUDA/Vulkan/OpenGL init all failed). Absolute times
> don't represent production GPU numbers, but the *relative* deltas between
> scenarios (extra work scaling with non-bakeable object count, rebuild cost
> scaling with total object count) hold regardless of backend, since they
> come from algorithmic differences, not backend-specific constants.

- **[x] Run `Tests/bench_risc_voxel_path.py` and `Tests/test_sphere_tracer_lod.py`** (S)
  **Both are currently broken** and could not produce numbers as-is:
  - `bench_risc_voxel_path.py`: 5 of ~8 checks raise `AttributeError` —
    `scene.sdf_coarse`, `scene._narrow_band_world`, `scene._BLOCK_SIZE` were
    all removed when the sparse grid was reverted (`a1a52f8`), but the Phase 9
    tests added in `29fc373` were never removed alongside it. Separately,
    `test_auto_disable_with_non_bakeable` asserts `use_sdf_cache == 0` for a
    scene containing a `RefPlane` — that was Phase 2's original ("all objects
    bakeable") semantics; the actual code (`SceneRenderer.py:1611-1619`)
    intentionally moved to "at least one bakeable object" + `has_analytic_layer`
    dual-path since, so the test asserts a design the code deliberately left
    behind rather than a regression.
  - `test_sphere_tracer_lod.py`: fails immediately with `TaichiSyntaxError` —
    `evaluate_single_sdf` now requires a `d_total` argument the test's `_probe`
    helper doesn't pass.
  - Both are real housekeeping debt (they can't currently gate any future
    change) but fixing them was out of scope for this profiling pass; a
    standalone script was used instead to get numbers.

- **[x] Per-scene-type timing pass** (S) — `/tmp/.../profile_phase17.py`,
  5-8 warm repeats per measurement, first (JIT-compile-inclusive) call
  discarded:

  | Measurement | Result |
  |---|---|
  | Bake time, 3 primitives | 199 ms |
  | Bake time, 20 primitives | 908 ms (scales ~linearly with object count) |
  | SSAO, all-bakeable scene (166,633 hit px) | 188 ms |
  | SSAO, + 1 non-bakeable `RefPlane` (166,722 hit px — same workload) | 205 ms (**+9%** from the extra analytic BVH query per AO sample) |
  | `_build_bvh` rebuild, 2 objects | 1.2 ms |
  | `_build_bvh` rebuild, 10 objects | 6.4 ms |
  | `_build_bvh` rebuild, 50 objects | 31.3 ms |
  | `_build_bvh` rebuild, 200 objects | 122 ms |

  **This reorders the plan.** `_build_bvh` cost scales ~linearly with total
  object count (it's a pure-Python recursive sort/split, not GPU work), and
  `SceneRenderer.py:5131-5137` reruns it unconditionally on *every frame* a
  `FluidSystem` is present and unpaused — regardless of how many other
  objects actually moved. At 50 static objects (a plausible print-bed-plus-
  fixtures scene) that's already 31 ms/frame of pure rebuild overhead against
  a 33 ms budget for 30 fps, before any rendering happens. **Phase 20 (BVH
  refit) is the highest-measured-impact change in this plan**, ahead of
  Phase 19 — promoted below. Phase 19's AO/shadow fallback overhead is real
  (+9% measured here) but smaller and scoped to scenes with non-bakeable
  objects; Phase 21's bake-time cost only matters for interactive-editing
  responsiveness, not the steady-state render loop, so it stays lowest
  priority of the three.

---

### Phase 18 — Correct Phase 9 documentation drift (S)

> **Status: Planned.** Documentation-only; no code change.

Phase 9 above is marked ✅ Implemented, but commit `a1a52f8` ("fix(renderer):
restore PBR shading as default, drop sparse grid") reverted the
`ti.root.pointer` block-sparse layout entirely — `SceneRenderer.py` today
declares a plain dense `ti.field(f32, shape=(256,256,256))`
(`SceneRenderer.py:827-834`), with an inline comment explaining why:
`ti.root.pointer` SNodes aren't supported on Metal or CPU backends, which are
real deployment targets here. Reintroducing sparse storage (even gated by
backend) is **not** proposed as its own phase below — the only stated driver
was a hypothetical 512³ grid, which remains deferred with no concrete need,
so the maintenance cost of a second grid-storage code path (threaded through
`sample_sdf_grid`, `_safe_grid_fetch`, and every boolean op) isn't justified
yet. Revisit only if 512³ becomes an actual requirement.

- **[ ] Amend Phase 9 status line** (S)
  Replace "✅ Implemented — April 2026" with a note pointing at `a1a52f8` and
  the Metal/CPU limitation, so future readers don't plan on top of sparse
  storage that isn't there.

---

### Phase 19 — Drop the redundant analytic BVH query in AO / shadows (S)

> **Status: Planned.** Phase 17 measured a real **+9%** SSAO cost from this
> fallback (188 ms → 205 ms, same hit-pixel count, one non-bakeable object
> added). Real, but scoped to scenes with non-bakeable objects and smaller
> in absolute terms than Phase 20's finding — implement second, after
> Phase 20.

`render_ssao` (`SceneRenderer.py:4717-4796`), `calc_soft_shadow_optimized`
(`SceneRenderer.py:4041-4067`), and `calc_hard_shadow_q0`
(`SceneRenderer.py:4069-4086`) each pay for a full exact
`scene_sdf_with_id_bvh` query *in addition to* the `sample_sdf_grid` lookup on
every step/sample whenever `has_analytic_layer` is set
(`SceneRenderer.py:4789-4791`, `4053-4055`, `4079-4081`) — 16 such pairs per
pixel for SSAO alone. This only fires in scenes containing at least one
non-bakeable object (a mesh, fluid, reference, or fine-period lattice); pure
analytic scenes already skip the fallback entirely.

Occlusion is a low-frequency effect, so the honest justification for dropping
the fallback is that the resulting error is an *acceptable approximation*,
not that it's negligible — omitting an entire non-bakeable object (e.g. a
mesh or fluid pool) from the AO/shadow term is an object-scale effect, not
sub-pixel noise. Confirm the trade-off visually before shipping it as the
default.

- **[ ] Drop the analytic BVH fallback from SSAO and shadow rays** (S)
  Use `sample_sdf_grid` alone. Cuts 16 full BVH traversals per pixel in SSAO
  down to 16 grid lookups whenever a non-bakeable object is present.
- **[ ] Visual regression check** (S)
  Extend `Tests/test_ssao.py` with a before/after comparison on a scene
  containing a non-bakeable object (mesh or fluid), so the accepted error is
  measured and documented rather than assumed.

---

### Phase 20 — Incremental BVH refit for per-frame fluid scenes (S)

> **Status: ✅ Implemented — July 2026.** Phase 17 found `_build_bvh` cost
> scales ~linearly with total object count (1.2 ms at 2 objects → 31.3 ms at
> 50 → 122 ms at 200), and it reran unconditionally every frame a
> `FluidSystem` is present. 31 ms/frame against a 33 ms budget for 30 fps, on
> a scene with only 50 static objects, before any rendering happened.
>
> **Measured speedup** (`Tests/profile_phase20.py`, CPU backend, avg of 8
> timed calls after a JIT warm-up call): refit vs. a full rebuild from the
> same fluid-present scene, per simulated frame —
>
> | Objects | Full rebuild | Refit | Refit / rebuild |
> |---|---|---|---|
> | 2 | 1.2 ms | 0.6–0.9 ms | ~50–80% |
> | 10 | 4.1 ms | 1.0–1.1 ms | ~26–28% |
> | 50 | 20.5 ms | 1.8–2.0 ms | ~9–10% |
> | 200 | 81 ms | 2.7–2.9 ms | ~3–4% |
>
> Refit cost stays roughly flat (~O(log N) tree-depth walk) while rebuild
> keeps scaling with N, so the win grows with scene size — the 50-object
> case this phase was scoped around drops from ~20 ms/frame to ~2 ms/frame.
> At N=10 the ratio is a less dramatic ~27% because a fixed ~1 ms of
> Python/Taichi per-call dispatch overhead is a bigger fraction of an
> already-small rebuild; it's still a real ~3.5x wall-clock speedup, just
> not the `<20%` figure originally suggested as an example threshold.

`_build_bvh` (`SceneRenderer.py:2044-2105`) is a full Python-side
O(N log N) rebuild — recursive sort-and-split over every scene object,
re-run whenever `_bvh_dirty` is set. For a scene containing a `FluidSystem`,
that flag was set every single frame because the particle AABB changes
continuously (`SceneRenderer.py:2060-2079`), so every other (static) object
in the scene got re-sorted and re-split needlessly each frame too.

- **[x] Refit in place instead of rebuilding** (S)
  Split the single `_bvh_dirty` flag into two: `_bvh_dirty` ("the BVH needs
  *some* update") and a new `_bvh_topology_dirty` ("the object set or a
  non-fluid object's bounds changed — a full rebuild is required"). Every
  existing `_bvh_dirty = True` call site tied to `sync_objects_to_gpu()`
  (object add/remove/replace/mutate) now also sets `_bvh_topology_dirty =
  True`; the fluid-physics-step site (`render()`, `SceneRenderer.py:5137`)
  still sets only `_bvh_dirty`, since a particle-position change alone can't
  affect anything but the fluid leaf's own AABB.
  `_build_bvh()` takes the cheap path (`_refit_bvh()`) whenever
  `_bvh_topology_dirty` is `False`: recompute each `FluidSystem`'s leaf AABB
  from its live particle positions (unchanged from the old rebuild code),
  then walk parent pointers up to the root, recomputing each ancestor as the
  union of its two children's *current* bounds — skipping the sort/split
  entirely. Otherwise it falls back to the original full
  `_build_bvh_recursive` rebuild.
  Addressed the brief's parent-pointer gotcha: the GPU-side `BVHNodeStruct`
  intentionally still carries no `parent` field (the render kernels never
  need one). Instead, every full rebuild now also populates two Python-side
  caches — `self._bvh_parent` (child→parent index array, built in O(N) from
  the existing `left`/`right` fields after `temp_nodes` is flattened) and
  `self._bvh_leaf_of_obj` (object-index→leaf-node-index map) — which the
  refit path consumes and which a subsequent full rebuild always
  regenerates from scratch, so they can never go stale independently of the
  tree they describe.
  New: `_can_refit()` (`SceneRenderer.py`, next to `_build_bvh_recursive`)
  gates the refit path on `_bvh_topology_dirty` being clear, a parent map
  existing and matching the current node count, and at least one
  `FluidSystem` being present.
- **[x] Benchmark against Phase 17 baseline** (S)
  `Tests/profile_phase20.py`, following `profile_phase17.py`'s pattern:
  builds N-static-object + one-`FluidSystem` scenes (N = 2, 10, 50, 200),
  times `_build_bvh()` per simulated frame both forcing a full rebuild and
  taking the refit path, and asserts (a) refit is meaningfully faster at
  N≥10 — tiered thresholds (<50% at N=10, <20% at N≥50) reflecting the
  measured ratios above rather than a single flat bar — and (b) a
  refit-computed root AABB agrees with a from-scratch rebuild's root AABB
  for the same particle state, within float tolerance.
- **[x] Existing tests still pass**
  `Tests/test_fluid_sdf.py` (H3, H4) and
  `Tests/test_scene_sdf.py::test_bvh_agrees_with_linear_scan` pass unchanged
  — H3/H4 exercise the refit path directly (they dirty the BVH without
  touching topology) and confirm AABB correctness and `_bvh_dirty` clearing;
  `test_bvh_agrees_with_linear_scan` has no `FluidSystem`, so it only ever
  exercises the full-rebuild path. `Tests/bench_risc_voxel_path.py` (no
  fluid objects, same reasoning) also passes unchanged.

---

### Phase 21 — Coarse-pass bake speedup (backend-agnostic) (M)

> **Status: Planned.** Phase 17 confirmed non-trivial bake cost (199 ms at 3
> primitives, 908 ms at 20, scaling ~linearly with object count) — real, but
> bake only runs on scene edits, not the per-frame render loop, so it affects
> interactive-editing responsiveness rather than steady-state frame rate.
> Lowest priority of Phases 19-21 for that reason.

`_bake_dense_pass` (`SceneRenderer.py:867-878`) runs a full BVH query for
every one of 256³ = 16.7M cells on every bake, regardless of storage layout.
Independent of grid storage (dense today, sparse-if-ever per Phase 18's
note): bake a coarse 32³ pass first (32,768 BVH queries), then in the fine
pass use each coarse cell's value to bound whether a fine cell can possibly
be near the surface, skipping the exact query and writing a coarse-derived
estimate when it can't be. Works on every backend and doesn't touch
`test_phase6_primary_path_is_grid`'s invariants.

- **[ ] Coarse-then-fine two-pass bake** (M)
- **[ ] Benchmark against Phase 17 baseline** (S)
  Confirm actual bake-time reduction against the numbers recorded in
  Phase 17, on both a simple analytic scene and a scene near the current
  256³ resolution's practical limits.

---

### Deferred — needs a concrete driver before scheduling

These were part of the original SDF-tree-optimisation techniques considered
(Lipschitz pruning of CSG trees, sparse/neural implicit compression) but on
inspection don't have a foothold in FluidForm's current architecture. Listed
here so they aren't silently forgotten, not because they're queued work.

- **CSG-tree Lipschitz pruning.** The classic technique targets deep
  procedural CSG trees, but FluidForm's GPU dispatch caps every object at
  **one base + one aux operand** (`_eval_obj_sdf`, `SceneRenderer.py:3046-3080`)
  — `_check_csg_chain_depth` (`GeometryObject.py:174-213`) actively *forbids*
  building deeper trees. There is no deep tree at render or bake time to
  prune. It would only become relevant if the 2-operand cap were lifted (a
  flat `csg_nodes[]` array, deferred since Phase 4) — not worth pursuing
  ahead of that. Note for anyone revisiting this: hard `min`/`max(d1,-d2)`
  CSG operators stay 1-Lipschitz and are already safe for the existing BVH
  cull (`point_to_aabb_distance`, `SceneRenderer.py:3225`); the smooth-blend
  variants (`GeometryObject.py:113-170`, default `k=0.1`) are the ones whose
  Lipschitz bound actually needs care, not the exact fallback path.
- **Sparse/block-sparse SDF grid.** See Phase 18 — reverted once already for
  a real backend-support reason; only worth reintroducing if 512³ becomes a
  concrete requirement.
- **Neural / learned SDF compression.** No neural implicit representation
  exists anywhere in this codebase today (grepped for
  `neural|autoencoder|torch|onnx|latent` — zero hits); it's a pure
  analytic-CSG + dense-voxel-cache renderer. Adopting Sparse Neural
  Compression or a convolutional autoencoder means introducing a new ML
  dependency (torch/ONNX) with no current forcing function. If ever needed
  (e.g. shipping baked scenes as compact files), a quantized/CSR encoding of
  the existing dense grid is a cheaper first step than a learned model.

---

### What stays untouched

- Taichi as the GPU runtime.
- Standard / Ray Trace mode selection.
- TPMS infills at fine periods (stay analytic via `bakeable=False`).
- Fluid simulation, Physics module, material editor, undo, scene I/O.

---

## Fluid Simulation

- **[x] Interactive fluid controls in GUI** (S)
  Spawn particles at runtime, reset, pause/step buttons in ControlsWindow.

- **[x] Fluid metaball SDF in ray march pipeline** (M) — Phase 11
  `type_id = 32` in `evaluate_primitive`; BVH AABB rebuilt from live particle
  positions every frame via `_bvh_dirty`.

- **[x] Fluid particle→SDF export for 3D printing** (M) — Phase 12
  `Scene.freeze_fluid()` runs marching cubes over the metaball SDF → STL.

---

## Rendering

- **[x] RT mode: dynamic scene support** (M) — Phase 8.
- **[x] Image-Based Lighting (IBL)** (L) — Phase 14. HDRI equirectangular texture.
- **[x] RT mode: Multi-Importance Sampling (MIS)** (L) — Phase 16. Power heuristic.
- **[x] RT mode: denoiser** (M) — Phase 15. Temporal EMA denoiser.
- **[x] Adaptive LOD for lattice infills** (M) — Phase 10. Period scaling at distance.

- **[ ] RT mode: volumetric scattering** (L)
  Fog / participating media for glass objects.

- **[ ] Displacement map support** (L)
  Sample a texture/field to perturb surface normals or SDF.
  Texture infrastructure now present via Phase 14 HDRI field — feasible.

---

## Geometry

- **[x] Pipe network builder** (S)
  Python-side utility to auto-connect `Pipe` primitives at joints.

---

## Export

- **[x] STEP / BREP export** (M) — Phase 13.
  Pure-Python ISO 10303-21 AP214 writer (Box, Sphere, Cylinder).
  `Scene.export_step()` with analytic and tessellated paths.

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

- **[x] Fix `Tests/bench_risc_voxel_path.py` post sparse-grid revert** (S)
  Found during Phase 17 profiling: 5 of ~8 checks raised `AttributeError` on
  `scene.sdf_coarse` / `scene._narrow_band_world` / `scene._BLOCK_SIZE`,
  removed when the sparse grid was reverted (`a1a52f8`) but never cleaned out
  of the Phase 9 tests added in `29fc373`. Dropped those, rewrote
  `test_auto_disable_with_non_bakeable` → `test_dual_path_with_non_bakeable`
  to match the actual dual-path semantics (`SceneRenderer.py:1611-1619`), and
  fixed `test_lattice_bakeable_threshold`'s boundary probe (2mm → 4mm,
  matching Phase 10's `BAKEABLE_MIN_PERIOD` change it never picked up). All
  checks pass now.
- **[x] Fix `Tests/test_sphere_tracer_lod.py` `evaluate_single_sdf` call** (S)
  Fixed the missing `d_total` argument. While fixing, also found and fixed:
  a missing `_section()` helper (five Phase 10 tests called it, never
  defined); `from __future__ import annotations` silently breaking Taichi
  kernel introspection for one locally-scoped `@ti.kernel` with typed args
  (stringified annotations aren't resolved by Taichi's `extract_arguments`) —
  removed, not needed on this project's Python 3.10+ baseline; a genuine CSG
  chain-depth bug in `test_step_exhaustion_rate` reusing the same mutable
  `Box` across two independent `.intersection()` calls; and a stale
  `lod_enabled` default assumption (deliberately flipped 1→0 in `7c8cc9d`
  since the grid-cache path doesn't apply LOD scaling). Full suite passes
  end-to-end now, verified via `Tests/run_tests.py sphere_tracer_lod`.

- **[x] Fix the 8 other suites broken by the same `from __future__ import annotations` bug** (M)
  `scene_sdf`, `visibility_pass`, `shading_pass`, `ssao`, `export`,
  `fluid_export`, `fluid_sdf`, `scene_undo` all failed with the same root
  cause as the two harnesses above — removed the import from each (not
  needed on this project's Python 3.10+ baseline; still present in 23 more
  `Tests/` files that don't happen to define a locally-scoped `@ti.kernel`
  with typed args, so weren't triggering the bug). Fixing each surfaced
  further issues, most notably: five test files (`visibility_pass`,
  `shading_pass`, `ssao`, `scene_undo`, `fluid_sdf`) called
  `render_visibility` directly without baking the SDF grid first — since
  Phase 6 the grid is the unconditional primary SDF source, and an unbaked
  (all-zero) grid reads as "on the surface" everywhere, producing false
  hits regardless of actual geometry; and a real bug in
  `SceneRenderer._restore_state` (`SceneRenderer.py:5852-5864`) — it
  rebuilds an object's CSG composition via `union()`/`subtraction()`/
  `intersection()` without resetting `csg_type` first, so `undo()` crashed
  via `_check_csg_chain_depth` whenever the live object's CSG type differed
  from the snapshot being restored (e.g. try union, don't like it, undo
  back to an earlier subtraction) — a real, user-reachable regression from
  the chain-depth guard added in `7c8cc9d`, now fixed. All 8 suites verified
  passing end-to-end via `Tests/run_tests.py`.
  CI (`.github/workflows/unit-tests.yml`) still only runs the 3 pure-Python
  suites (`undo_stack`, `physics`, `pipe_network`) — none of the GPU/Taichi
  suites are gated, which is how this drift went unnoticed for as long as
  it did. Worth considering a CPU-backend Taichi CI job as follow-up.
