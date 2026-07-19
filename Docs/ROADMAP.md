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

> **Status: ✅ Implemented** — April 2026.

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

### Phase 17 — SDF tree optimisation: correct Phase 9 drift + portable narrow-band grid (M)

> **Status: Planned.**

**Documentation fix first.** Phase 9 above is marked ✅ Implemented, but commit
`a1a52f8` ("fix(renderer): restore PBR shading as default, drop sparse grid")
reverted the `ti.root.pointer` block-sparse layout entirely — `SceneRenderer.py`
today declares a plain dense `ti.field(f32, shape=(256,256,256))`
(`SceneRenderer.py:827-834`) with an inline comment explaining why: Taichi's
`ti.root.pointer` SNodes are not supported on Metal or CPU backends, and those
are real deployment targets for this project. The Phase 9 section's checkboxes
should be amended to note the revert and the backend constraint, rather than
left claiming a state the code no longer has.

- **[ ] Amend Phase 9 status line** (S)
  Replace "✅ Implemented — April 2026" with a note pointing at `a1a52f8` and
  the Metal/CPU limitation, so future readers don't plan on top of sparse
  storage that isn't there.

- **[ ] Backend-conditional sparse grid** (M)
  Gate the block-sparse layout on `ti.lang.impl.current_cfg().arch` at
  `Scene.__init__` time: `ti.root.pointer(...).dense(...).place(sdf_grid)` when
  `arch in (ti.cuda, ti.vulkan)`, dense `ti.field` fallback otherwise (today's
  behaviour, unconditionally). Reintroduces Phase 9's memory/bake-time win on
  the backends that actually support it instead of leaving it off the table
  entirely. `_safe_grid_fetch`'s `ti.is_active` coarse-fallback logic from the
  reverted `29fc373` commit is a reasonable starting point to resurrect behind
  the new conditional.

- **[ ] Bake-time-only narrow band (no sparse memory required)** (M)
  Independent of the above and works on every backend: keep `sdf_grid` fully
  dense, but stop paying a full BVH query (`scene_sdf_with_id_bvh`) for every
  one of the 256³ = 16.7M cells in `_bake_dense_pass`
  (`SceneRenderer.py:867-878`). Bake a coarse 32³ pass first (32,768 BVH
  queries), then in the fine pass use the coarse cell's value ± the local
  Lipschitz bound (see Phase 18) to decide whether a fine cell can possibly be
  within the narrow band; skip the exact query and write the coarse-derived
  estimate when it can't. Cuts bake time on every architecture without
  touching the storage layout or `test_phase6_primary_path_is_grid`'s
  invariants.

---

### Phase 18 — Lipschitz-bound-aware CSG pruning (M)

> **Status: Planned.** Addresses "heavy nested operations" in the closure-chained
> CSG trees (`GeometryObject.union/subtraction/intersection`,
> `GeometryObject.py:215-280`) and the flat GPU `csg_mode` operators
> (`SceneRenderer.py:3046-3091`).

Union of exact SDFs stays 1-Lipschitz (`min(d1,d2)`), but `smooth_subtraction`
and `smooth_intersection` (`GeometryObject.py:135-161`) use
`max(d1,-d2)`/`max(d1,d2)`, which is a **conservative, non-exact** bound — it
under-estimates the true distance to the surface in the blended region. Sphere
tracing against a non-exact bound either takes smaller, safer steps than
necessary everywhere (slow), or risks overshooting thin features if a caller
assumes exactness. This is exactly the "Lipschitz pruning" opportunity called
out for CSG trees: use per-node Lipschitz bounds to safely skip or coarsen
work.

- **[ ] BVH-node Lipschitz-bound early-out for bake and shading queries** (M)
  `scene_sdf_with_id_bvh` (`SceneRenderer.py:3194-3245`) already culls subtrees
  via `point_to_aabb_distance(p, node.min, node.max) >= min_dist`
  (`SceneRenderer.py:3225`) — that's a Lipschitz-1 bound on *union* branches
  today. Extend the node metadata with a per-node Lipschitz constant (1.0 for
  pure-union subtrees, a computed multiplier — e.g. `max(1, k_blend factor)`
  — for any subtree containing a `subtraction`/`intersection`/smooth-blend
  operator) so the culling test stays valid (rather than silently
  approximate) for non-union subtrees too, instead of applying a Lipschitz-1
  assumption uniformly regardless of operator mix.

- **[ ] Per-object safe step multiplier for subtract/intersect CSG** (S)
  In `evaluate_single_sdf`/`_eval_obj_sdf` (`SceneRenderer.py:3046-3091`),
  when `csg_mode` is subtraction (2) or intersection (3), apply a documented
  conservative step-scale (e.g. multiply the returned step by a fixed
  `<1.0` factor, mirroring the over-relaxation guard already used in
  `calc_soft_shadow_optimized`, `SceneRenderer.py:4062-4064`) so the march
  loop's existing step logic doesn't have to assume every object it visits is
  an exact field.

- **[ ] Cheaper per-frame BVH refresh for the fluid layer** (S)
  `_build_bvh` (`SceneRenderer.py:2044-2105`) is a full Python-side
  O(N log N) rebuild across *every* scene object, re-run whenever
  `_bvh_dirty` is set — which happens every frame a `FluidSystem` is present,
  since its particle AABB changes continuously (`SceneRenderer.py:2060-2079`).
  For the common case (fluid object's bounds changed, nothing else moved),
  update that one leaf's AABB and refit ancestor bounds in place instead of
  re-running `_build_bvh_recursive`'s full sort-and-split over the whole
  object list every frame.

---

### Phase 19 — Low-frequency "coarse map()" for AO and soft shadows (S)

> **Status: Planned.** Matches the "Smooth Map Approximation" LoD technique:
> occlusion is low-frequency, so it doesn't need the same SDF precision as
> primary visibility.

`render_ssao` (`SceneRenderer.py:4717-4796`), `calc_soft_shadow_optimized`
(`SceneRenderer.py:4041-4067`), and `calc_hard_shadow_q0`
(`SceneRenderer.py:4069-4086`) all currently pay for a full exact
`scene_sdf_with_id_bvh` query *in addition to* the `sample_sdf_grid` lookup on
every single step/sample whenever `has_analytic_layer` is set
(`SceneRenderer.py:4789-4791`, `4053-4055`, `4079-4081`) — 16 such pairs per
pixel for SSAO alone. None of these effects need per-primitive analytic
accuracy; they only need to know roughly how occluded a region is.

- **[ ] Drop the analytic BVH fallback from SSAO** (S)
  Use `sample_sdf_grid` alone in `render_ssao`'s hemisphere loop. The grid
  already captures every bakeable object; any error from a non-bakeable object
  missing from the grid is sub-pixel in an already-low-frequency occlusion
  term, unlike primary visibility where missing an object is a visible hole.

- **[ ] Optional coarse AO/shadow grid** (M)
  Bake a small (e.g. 64³) box-filtered downsample of `sdf_grid` once per
  scene bake (reuses the coarse-pass machinery proposed in Phase 17) and point
  `render_ssao`/`calc_soft_shadow_optimized`/`calc_hard_shadow_q0` at it
  instead of the full-resolution grid. Fewer cache lines touched per sample,
  and it naturally low-pass-filters high-frequency surface detail that
  occlusion tests don't need to resolve anyway.

- **[ ] Tests** (S)
  Extend `Tests/test_ssao.py` with a case asserting AO output is visually
  unchanged (within tolerance) after removing the analytic fallback, and add a
  timing assertion analogous to `test_sphere_tracer_lod.py`'s "≤1.20× baseline"
  pattern.

---

### Phase 20 — Neural / learned SDF compression (XL, stretch — only if a concrete need arises)

> **Status: Not started; no current driver.** FluidForm has no neural implicit
> representation anywhere in the codebase today (grepped for
> `neural|autoencoder|torch|onnx|latent` — zero hits). It's a pure analytic-CSG
> + dense-voxel-cache renderer. Sparse Neural Compression and convolutional
> autoencoders are real techniques, but adopting them here means introducing a
> new ML dependency (torch/ONNX) this project doesn't otherwise need, so this
> phase should stay dormant until there's an actual forcing function — e.g.
> shipping baked scenes as compact files, or out-of-core builds larger than a
> 256³/512³ dense grid can hold.

- **[ ] Cheaper near-term alternative: quantized/CSR on-disk grid encoding** (M)
  Before reaching for a neural approach, compress the existing dense 256³ f32
  grid (64 MB) for storage/transfer: int16 quantization relative to voxel
  size, plus run-length or CSR encoding of the narrow band from Phase 17.
  Solves the "small file size" half of the motivation without a new ML
  dependency.
- **[ ] Convolutional autoencoder over narrow-band blocks** (L)
  Only if the above isn't sufficient: train an offline autoencoder over
  8³/16³ blocks of the narrow-band grid (from Phase 17), decode on load.
  Disproportionate to current needs — flag as future R&D, not a near-term
  optimization.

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
