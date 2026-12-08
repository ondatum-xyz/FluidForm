# FluidForm — Roadmap

Features not yet implemented, grouped by theme. See BUGS.md for open defects
(note: `BUGS.md` does not currently exist in the repo — this is a stale
reference; open bugs are tracked as GitHub issues plus follow-up items in
this file instead).
Effort annotations: S = hours, M = days, L = week+.

As of 0.4.0 FluidForm has no Taichi: entries below that name Taichi kernels,
fields or compile times describe the pre-0.4 renderer and are kept as history.

---

## Capability gaps — December 2026 (open issues)

A review of what FluidForm needs before it can carry heat-exchanger and
biomedical design work. Each item is a GitHub issue; this list is the index.
Everything ticked here ships in 0.5.0. #308 is still open, and #316 closes when
the v0.5.0 tag publishes the package.

**Validation and analysis**
- [ ] #308 Flow and thermal validation: OpenFOAM case export and conjugate heat transfer (L)
- [x] #114 Structural optimisation, including voxel FEA and its validation (L; see the section below)

**Export and traceability**
- [x] #309 Lattice export: adaptive meshing, larger STL/3MF, analytic STEP for the solid envelope (L)
- [x] #310 Traceability: a build record (version, parameters, hashes) beside every export (M)

**Lattices and input**
- [x] #311 Lattice metrology: pore size, strut thickness, specific surface area, interconnectivity (M)
- [x] #312 Medical imaging input: DICOM / NIfTI volumes as SDF objects (M)

**Examples**
- [x] #313 A lattice cold plate with a thermal report (M)
- [x] #314 A porous scaffold and a lattice implant block (M; needs #311)

**Platform and release**
- [x] #315 Test the renderer on Vulkan and Direct3D 12 (M)
- [ ] #316 Publish FluidForm to PyPI (S; steps in `RELEASE_ROADMAP.md`)

---

## Structural Optimisation — a new `fluidform/physics/` (L)

Tracked in GitHub issue #114.

The old `fluidform/physics/` was rocket-propulsion analysis that nothing in
the library used, and was removed in October 2026. Physics comes back with
a different job: making the parts FluidForm builds stronger and lighter. The
pieces it builds on already exist:

- `SceneVoxelizer` (`Voxelizer.py`) turns a scene into a solid voxel grid on
  the GPU, the natural mesh for a voxel finite-element solve.
- TPMS infills take a spatially varying thickness through
  `set_field_driven()`, fed by a grid field (`Field.py`); a stress field can
  drive it the same way a point-cloud density does today.
- `Printability` already measures overhangs, so manufacturability can be a
  constraint, and the Build tab is where the controls would live.

### S1 — Materials and load cases (M) [x]

Done: `fluidform/physics/materials.py` (`MechanicalMaterial`, six-material
library, `obj.mechanical`) and `fluidform/physics/loads.py` (`LoadCase`,
`FixedSupport`, `Force`, `Pressure`, `Gravity`, rasterised onto voxel-grid
nodes by `LoadCase.rasterise(VoxelGrid)`, which the solver reads). Units mm, N, MPa. Regions select the
boundary faces whose centres lie in them. Tests:
`Tests/test_issue114_s1_materials_loads.py`.

- Mechanical properties beside the visual `Material`: Young's modulus,
  Poisson's ratio, yield strength, density. A small library of print
  materials (PLA, PETG, nylon, AlSi10Mg, Ti-6Al-4V, 316L).
- Load cases defined with SDF regions, the same way geometry is: fixed
  supports, point and distributed forces, pressure on a surface, gravity.

### S2 — Voxel linear-elastic FEA (L) [x]

Done: `fluidform/physics/fea.py`. Every solid voxel is an 8-node brick
sharing one element matrix; the operator is matrix-free (gather, one batched
product, scatter) and the solve is conjugate gradients preconditioned by a
geometric multigrid V-cycle: Galerkin coarse operators built element by
element (each fine element lies in one coarse cell), damped Jacobi smoothing
at omega 0.5, semi-coarsening of thin axes, a direct solve on the coarsest
level (and on the whole grid when it is small). 17 iterations at 64k
elements and about as many at 500k; high-contrast designs (solid next to
near-void) stay at tens of iterations. It runs on the CPU in NumPy/SciPy,
not Taichi as first planned (Taichi has left the project): about 15 s for
half a million elements. Outputs: displacement, element stresses, von Mises,
strain energy, compliance, safety factor; `analyse(parts, case)` voxelises
parts with per-part materials.

### S3 — Validation (M) [x]

Done: `Tests/test_issue114_s2_fea.py` (24 checks): the element's rigid-body
modes, a patch test, a cantilever within 3% of Timoshenko at 8 elements
through the depth (converging), a plate with a hole against Kirsch, a thick
cylinder within 1% of Lamé, multigrid against Jacobi, and analyse() with two
materials and gravity.

### S4 — Stress-graded lattices (M) [x]

Done: `fluidform/physics/lattice.py`. Periodic homogenisation of one unit
cell (opposite faces share nodes; a solid cell returns E and nu exactly)
gives E*/E = C rho^n and the peak wall stress per carried stress, A rho^-b,
fitted per lattice type (stored for the gyroid, Schwarz P and D; others
fitted on first use). `grade_lattice(part, lattice, case, safety=...)` is a
fully stressed design on the homogenised continuum, smoothed over a lattice
period without going below what a region needs, with an optional solid skin
and kept regions; `to_object()` is the lattice with a `FieldThickness`
volume of its thickness, clipped to the part. Skeletal lattices only (a
sheet lattice's thin end is a negative thickness). Tests:
`Tests/test_issue114_s4_lattice.py`.

### S5 — Topology optimisation (L) [x]

Done: `fluidform/physics/topology.py`. SIMP (p = 3) with a cone density
filter, Heaviside projection with beta continuation, optimality criteria
(move limit halved when the compliance two-cycles) and an optional overhang
constraint: Langelaar's additive-manufacturing filter, layer by layer up a
grid-axis build direction (45°), rather than `Printability`, so it has exact
sensitivities. `keep`/`avoid` regions; loaded faces kept solid. The result
becomes a shape through a 1-Lipschitz distance field of the filtered
density's 0.5 level (cubic refinement, EDT, Gaussian), a `GridSDF`, so it
renders, combines and exports. Tests: `Tests/test_issue114_s5_topology.py`
(gradients against finite differences, the classic cantilever, overhangs).

### S6 — In the panel (M) [x]

`show_stress(part, result)` (`fluidform.physics.view`) colours a part by von
Mises stress or displacement, blue to red at the 99th percentile, the yield
stress or a given value. It is a `VolumePaint` over the part, drawn the same
way as a `get_material` override, so the renderer needs nothing new. The
Build tab's Structure section lists the parts that have a `load_case`, runs
the analysis at a chosen resolution, shows peak stress, safety factor and
deflection, and toggles the overlay (red at yield). Load cases are still set
in code. Suite `issue114_s6_overlay`.

---

## Issue #28 — GridLattice crashes on explicit `lattice_type` kwarg (S) [x]

`GridLattice(..., lattice_type='skeletal')` crashed:
`TypeError: got multiple values for keyword argument 'lattice_type'`.

**Root cause**: `fluidform/infills.py`'s `GridLattice.__init__` (~line 183)
hardcoded `super().__init__(lattice_type='skeletal', **kwargs)` without
`lattice_type` being one of its own named parameters, so a caller passing
it explicitly landed in `**kwargs` and collided with the hardcoded value.
Every other `Lattice` subclass (`Gyroid`, `SchwarzP`, `SchwarzD`,
`Lidinoid`, `Neovius`, `FischerKoch`, `SplitP`) exposes `lattice_type` as a
named parameter and forwards it safely; `GridLattice` was the only
outlier.

**Fixed** 24 Jul 2026 (commit 7cda293): `GridLattice.__init__` now does
`kwargs.pop('lattice_type', None)` before calling
`super().__init__(lattice_type='skeletal', **kwargs)`, discarding any
caller-supplied value rather than colliding with it — `GridLattice` is
always skeletal (strut-based, not a TPMS level-set) so the value it
receives from a caller was never going to be used anyway.

Not conflated with the separate, still-open "Cylindrical/polar safety
factor missing for GridLattice" item in the P2 section further down this
file — that's a different bug (coordinate-mapping overshoot near r → 0).

Verified: reproduced the crash directly (`GridLattice(period=4.0,
thickness=0.5, center=[0,0,0], lattice_type='skeletal')` under
`ti.init(arch=ti.cpu)`) before the fix, confirmed no exception after.
`grep -rn "GridLattice" Tests/` covers `Tests/test_sdf_primitives.py` and
`Tests/goldens/scenes.py` — added a source-text regression test,
`test_grid_lattice_accepts_lattice_type_kwarg`, to
`Tests/test_sdf_primitives.py` (Taichi-free, consistent with that file's
existing convention) asserting the `kwargs.pop` guard is present; checked
it fails against the pre-fix code and passes against the fix. Full
`Tests/test_sdf_primitives.py` suite: 192 passed. `Tests/goldens/scenes.py`
also exercises `GridLattice` (no `lattice_type=` kwarg, so it wasn't
hitting this bug) — its golden test was already failing on this repo
before this fix, for an unrelated pre-existing reason
(`AttributeError: 'Scene' object has no attribute 'render_shading_q1'`,
confirmed present on `main` prior to this commit too — not caused by or
related to this change).

The remaining open, in-scope issues are #7, #9, #10, #20, #21, #26
(physics/rocket issues #11–19 are explicitly out of scope; see the July
2026 review below for the #37–#42 batch).

---

## Issue #61 — `Scene.precompile()` crashes with a Taichi-internal
`IndexError` past a grid-backed object-count threshold (M) [x]

`Scene.precompile()` crashed with `taichi.lang.exception.TaichiCompilationError`
wrapping `IndexError: list index out of range` inside Taichi's own
`ast_transformer.py:transform_as_kernel` while JIT-compiling the
Reflections-tier `render_raytrace_motion` kernel — but only once a scene's
object count crossed a threshold (the reporter's repro: ~36 total objects,
~21 grid-backed). The Visibility pass always compiled fine first; only
Reflections crashed at the same object count.

**Root cause**: not a FluidForm-authored argpack (`grep -rn
"argpack\|ArgPackType" fluidform/` returns nothing — `ArgPackType` only
appears inside Taichi's own compiler), so this is a genuine Taichi
internal bug, not something patchable from this codebase. It is,
however, a real and reproducible *compile-complexity threshold* effect,
consistent with the diagnosis already on file for issue #20 (T3–T5:
`ti.static` unrolls and inlined-`@ti.func` duplication blow up compiled
IR size). `get_normal_optimized` (4-tap tetrahedron stencil) and
`get_normal_forward_diff` (3-tap forward-difference stencil) were each
written as N separately-authored calls to `_eval_obj_sdf`, which inlines
`evaluate_primitive` — a dispatch tree with one branch per registered
type ID plus per-object `ti.static` unrolls over
`grid_objects`/`fluid_systems`. Since `@ti.func` always inlines at the
call site in Taichi 1.7.4, each tap duplicated the *entire* dispatch
tree. With 5 call sites for `get_normal_optimized` and 2 for
`get_normal_forward_diff` project-wide, this contributed roughly
`(4-1)*5 + (3-1)*2 = 19` redundant copies of the full per-object
dispatch tree to compiled kernel IR — a real, quantifiable, reducible
source of the compile-complexity pressure that empirically triggers the
Taichi-side crash.

**Fixed** 1 Aug 2026: collapsed each stencil to a single serialized
runtime loop (`ti.loop_config(serialize=True)` + `for s in range(N)`),
so `_eval_obj_sdf`/`evaluate_primitive` compiles once per stencil
regardless of tap count, instead of once per tap. `serialize=True` is
required, not cosmetic: two call sites (`_closest_point_kernel`,
`_surface_normal_kernel`) invoke `get_normal_optimized` directly from
kernel top-level scope with no enclosing pixel loop, so an unserialized
range-for would become the kernel's outermost loop and get
auto-parallelised across GPU threads, racing the shared normal
accumulator — the same hazard already documented on `apply_slicing`
(see comment there re: issue #53).

**Not a complete fix for the underlying Taichi bug** — this reduces one
concrete, measured source of IR duplication in the exact call path named
in the crash traceback, and is a genuine win for every kernel that calls
either normal stencil (all render paths), but the crash is
threshold-triggered, so a sufficiently large/complex scene could still
hit it. If it recurs, the next place to look is the same one
`evaluate_primitive`'s dispatch tree that issue #20 (T3/T5) already
targets for a broader IR-size reduction.

Verified: reproduced the pre-fix source structure (4 and 3 separate
`_eval_obj_sdf` call sites) via `git stash`, confirmed the new
regression test fails against it and passes against the fix. Numeric
regression check: `Scene.surface_normal()` / `Scene.closest_point()`
give bit-identical output pre- and post-fix on a sphere + box scene
(direct comparison script, not just tolerance-based). New test:
`Tests/test_issue61_precompile_ir_dedup.py` (4 tests: source-structure
single-call-site + serialize guard for both stencils, plus numeric
surface-normal/closest-point correctness). Also ran
`Tests/test_scene_sdf.py` (14 passed), `Tests/test_direct_sdf_objects.py`
(14 passed), `Tests/test_issue77_overlay_compile.py` (2 passed), and
`Tests/test_raytrace_mode.py` (14 passed, exercises
`render_raytrace_motion`/`render_raytrace_sample` directly) individually
— all green. Note: running multiple GPU-backed test files together in
one `pytest` invocation crashes this sandbox's Metal backend
independently of this change (reproduced identically on unmodified
`main`); run affected files individually.

Did not attempt to reproduce the reporter's original 36-object/~900s-compile
scene — no access to the downstream Lander project referenced in the
issue, and reproducing a ~15 minute compile-time crash from scratch was
out of scope for this pass. If the crash recurs on a real scene after
this fix, that is the next concrete data point needed.

---

## Perf & Correctness Review — July 2026 (priority queue)

> Code-review session, 23 Jul 2026. Six findings filed as GitHub issues
> #37–#42; full analysis lives in each issue body. This section is the
> action queue — work top-down. Each item is self-contained: the issue has
> the affected functions, a fix sketch, and acceptance criteria.
> Verify with `Tests/run_tests.py` suites named per item; add benchmarks
> where the issue asks for one.

### P0 — Correctness (do first)

- **[x] #37 — RT direct-light shadows & `ray_cast()` sample the never-baked
  SDF grid** (S)
  `sync_objects_to_gpu` forces `use_sdf_cache = 0`, so the grid is never
  baked — but `calc_hard_shadow_q0` and `_ray_cast_kernel` still treat the
  grid as the primary SDF source and only add the analytic BVH when
  `has_analytic_layer == 1`. On all-bakeable scenes (pure primitives —
  `has_analytic_layer == 0`) the zero-filled grid reads as "surface
  everywhere": every shadow ray reports occluded (direct lighting silently
  zeroed in RT mode) and `ray_cast()` returns a false hit at t≈0.005.
  Fix = mirror the `has_analytic == 1 or use_grid == 0` fallback the other
  march loops already have; hoist the `[None]` reads to parameters; stop
  `ray_cast()` allocating a fresh `ti.Vector.field` per call.
  Note for whoever picks this up: Phase 19 below was written when the grid
  was still the primary path — its "drop the redundant analytic query"
  framing is now inverted (the *grid* lookup is the redundant one). Fixing
  #37 supersedes Phase 19 for `calc_hard_shadow_q0`.
  Fixed 23 Jul 2026: `calc_hard_shadow_q0` now takes `has_analytic`/`use_grid`
  params (hoisted by `render_raytrace_sample`, no more per-step field read)
  and `_ray_cast_kernel` hoists the same flags, both applying the
  `has_analytic == 1 or use_grid == 0` fallback; `ray_cast()` reuses a
  `_ray_cast_result` field allocated once in `__init__` instead of per call.
  Also fixed a pre-existing, unrelated crash found while testing this:
  `_ray_cast_kernel`'s top-level `for step in range(256): ... break` was
  Taichi's "outermost loop" (auto-parallelised, `break` disallowed) — every
  `ray_cast()` call raised `TaichiSyntaxError`. Nested it inside a dummy
  `range(1)` loop to keep the march serial. Regression suite added:
  `Tests/test_shadow_grid_fallback.py` (`shadow_grid_fallback` in
  `run_tests.py`).

### P1 — Hot-loop / frame-budget efficiency

- **[x] #39 — BVH leaf double-fetches ObjectData** (S)
  `scene_sdf_with_id_bvh` fetches `obj_buffer[node.obj_id]` for the
  `is_ref` check, then `get_object_sdf` re-fetches the same ~40-scalar
  struct. Replace with the existing `_eval_obj_sdf(obj, p, d_total)` —
  it was split out for exactly this. Smallest change, hottest loop;
  do before #42 so the two BVH edits don't collide.
  Fixed 24 Jul 2026: leaf branch now calls `self._eval_obj_sdf(obj, p, d_total)`
  reusing the struct already fetched for the `is_ref` check, instead of
  `get_object_sdf(node.obj_id, ...)` re-fetching `obj_buffer[node.obj_id]`.
  `get_object_sdf`/`evaluate_single_sdf` untouched — still used by the
  linear-scan `scene_sdf_with_id` fallback. Verified with
  `Tests/test_scene_sdf.py::test_bvh_agrees_with_linear_scan`
  (`scene_sdf` suite, `Tests/run_tests.py`).

- **[x] #38 — Bulk-upload `obj_buffer` / BVH nodes; granular dirty flags** (M)
  `sync_objects_to_gpu` does ~20–30 Python-scope Taichi writes per object
  (each one a device round-trip); `_build_bvh`'s flatten loop does 5 per
  node. This is the per-frame path for dynamic scenes
  (`example_dynamic_spheres.py`, since replaced by
  `example_lens_refraction.py`) and material sliders — and a material-only
  edit currently forces a full topology rebuild. Stage into NumPy + single
  `from_numpy`/ndarray-kernel upload; add a `sync_materials()` cheap path
  (keep `_scene_dirty` firing so RT accumulation restarts).
  Fixed 24 Jul 2026: `sync_objects_to_gpu` keeps the existing ~30-branch
  name→type_id dispatch (both the base-object and `csg_other` aux passes)
  but now writes its results into pre-allocated NumPy staging arrays
  instead of `obj_buffer[i].field = ...`; one bulk `@ti.kernel`
  (`_upload_obj_buffer`, `ti.types.ndarray()` args) scatters all of it into
  `obj_buffer` with a single launch. `_build_bvh`'s flatten step got the
  same treatment: `min`/`max`/`left`/`right`/`obj_id` staged into NumPy,
  uploaded via a new `_upload_bvh_nodes` kernel instead of 5 field writes ×
  up to ~255 nodes. Added `sync_materials()` + `_upload_materials` kernel —
  bulk-writes only the `material` struct fields, sets `_scene_dirty` (RT
  accumulation restart) but never `_bvh_dirty`/`_bvh_topology_dirty`/
  `_grid_dirty` (material edits don't move geometry, and the SDF-cache grid
  stores distances only, never material). `fluidform/controls/material_tab.py`
  now calls `sync_materials()` instead of the full sync.
  Judgment call: `fluidform/controls/object_tab.py`'s enable/disable toggle
  was *not* moved to a cheap path, even though `is_enabled` alone doesn't
  affect BVH bounds/topology (grepped — it's only read inside
  `_eval_obj_sdf`'s per-sample gate, never by `_build_bvh`). Reason: the
  RISC SDF-cache grid (`_bake_dense_pass`) bakes distances through that same
  `is_enabled`-gated path, so a stale cached grid from an earlier
  `offset()`/`shell()`/etc. call would keep showing a toggled object in its
  old state unless `_grid_dirty` is set — which `sync_objects_to_gpu` does
  unconditionally today. A cheap path would have to reimplement that
  invalidation correctly for a rare-but-real interaction, so the toggle
  keeps calling full `sync_objects_to_gpu()`, which already gets the bulk
  benefit of this fix (a single kernel launch instead of per-field writes).
  Benchmark (isolated ObjectData/Material-struct micro-benchmark, CPU
  backend, 50 objects, post-JIT-warmup, 5 repeats): old per-field-write
  style ≈ 107 ms/sync average vs. new bulk-upload ≈ 0.26 ms/sync average
  (~400×, well past the >5× acceptance criterion). A real `Scene` with 50
  `Box` objects measures `sync_objects_to_gpu()` at ≈1.5 ms/call
  post-warmup end-to-end (staging + upload + `has_analytic_layer` +
  `_prepare_point_clouds`). Verified: `Tests/run_tests.py scene_sdf
  scene_undo fluid_sdf` all pass; `Tests/test_material_editor.py` (not
  registered in `run_tests.py`, run directly) passes 19/19; a targeted smoke
  test cross-checked every `obj_buffer`/`bvh_nodes` field written by the new
  kernels against the Python-side source values (including a CSG union with
  a Sphere aux operand) with zero mismatches, and confirmed `sync_materials()`
  leaves `type_id`/`center`/`_bvh_dirty`/`_bvh_topology_dirty` untouched
  while still setting `_scene_dirty`.

### P2 — Per-frame overhead, scoped scenes

- **[x] #40 — Fluid AABB via GPU reduction, not full `to_numpy()`** (S)
  `_build_bvh`/`_refit_bvh` copy the whole `max_particles` buffer to CPU
  every fluid frame (1.2 MB at 100k) just for min/max. Atomic min/max
  reduction kernel (or fold into `step_physics`), read back 24 bytes.
  Fixed 24 Jul 2026: added `self._fluid_aabb = ti.Vector.field(3, ti.f32,
  shape=2)` (allocated once in `Scene.__init__`, next to `bvh_nodes`), a new
  `@ti.kernel _reduce_particle_aabb(self, pos: ti.template(), n: ti.i32)`
  doing component-wise `ti.atomic_min`/`ti.atomic_max` on the two
  `_fluid_aabb` vector elements (verified standalone against Taichi 1.7.4 —
  vector-field-element atomics work and agree with NumPy `min`/`max` to
  float precision), and a `_compute_fluid_aabb(self, obj)` Python helper
  that both call sites now share. Both `_build_bvh`'s `isinstance(obj,
  FluidSystem)` branch and `_refit_bvh`'s per-fluid leaf update call
  `_compute_fluid_aabb` instead of `obj.pos.to_numpy()[:n]`; the `n == 0`
  placeholder-box fallback (`[-1,-1,-1]`/`[1,1,1]`) is preserved explicitly
  in Python (the kernel is only invoked when `n > 0`, since with `n == 0`
  its loop body never runs and `_fluid_aabb` would be left at its
  `1e10`/`-1e10` sentinel init — a degenerate box if read back as-is).
  Grep-verified no `to_numpy()` remains in either per-frame FluidSystem AABB
  path (`freeze_fluid`/export/grid-freeze `to_numpy()` calls elsewhere are
  unrelated one-shot operations, left alone).
  Verified: `Tests/run_tests.py fluid_sdf` passes (H3/H4 exercise the refit
  path). `Tests/bench/profile_phase20.py`'s numerical-agreement check (refit vs.
  from-scratch-rebuild root AABB for identical particle state) passes
  exactly.
  **Correction, same day**: the fix's own implementer reported the
  companion timing-ratio assertions in `profile_phase20.py` as a
  "pre-existing flake" identical on baseline and fixed code, based on a
  plain `cp -r` scratch copy rather than a clean checkout. Re-verified
  independently against an unmodified `HEAD` in an isolated `git worktree`
  (the same method used for the #37 raytrace_mode timeout check): the
  baseline passes the ratio assertions cleanly and consistently at every
  tested N (2/10/50/200 → 77%/27%/10%/5%, all under their ceilings), while
  the fixed code fails reproducibly across repeated runs at N=10, N=50,
  *and* N=200 (≈150–155% / ≈97% / ≈28%, all over ceiling) — this is a real,
  reproducible effect of the fix, not noise, and the "pre-existing" framing
  was wrong.
  Root cause (confirmed by reading `profile_phase20.py`'s `bench()`): the
  benchmark's `n_static` static objects don't touch `_compute_fluid_aabb`
  at all — but `_build_bvh`'s **full-rebuild** path also calls
  `_compute_fluid_aabb` for its `FluidSystem` AABB entry (same call this
  issue targeted in `_refit_bvh`), and on this benchmark's small
  `FluidSystem(max_particles=500)` the new GPU-reduction kernel turned out
  to be *dramatically* faster than the old `to_numpy()` call across every N
  (rebuild avg time dropped ~5–6× at every tested N, e.g. 18.99 ms → 3.16 ms
  at N=50) — apparently a `to_numpy()` call carries meaningful fixed
  Python/device-sync overhead on this backend even for a 500-element
  field, well beyond raw transfer cost. `_refit_bvh`'s own avg time barely
  moved (it was already dominated by the parent-pointer tree walk, not the
  fluid-AABB step). Net effect: **both paths got faster or stayed flat in
  absolute terms — a genuine improvement, not a regression** — but the
  *ratio* profile_phase20.py asserts on inverted, because the "slow"
  rebuild baseline the ratio is measured against is no longer particularly
  slow. The test's comparison premise (rebuild dominated by cost refit
  avoids) no longer holds at this benchmark's scale; its thresholds need a
  values update, tracked separately below rather than changed here without
  more thought given how much verification this session already spent.
  Benchmark (isolated timing script, not committed, Metal backend on this
  Mac — Taichi's `ti.gpu` resolves to `Arch.metal` here, unified memory, no
  discrete-GPU PCIe transfer): the win scales with how over-provisioned
  `max_particles` is relative to the live particle count, not with live
  count alone, exactly matching the issue's complaint that the old cost
  "grows with max_particles, not even with live count." At
  `max_particles == live_n == 100000` (no headroom) old and new are a wash
  (≈2.7 ms both, new 0.98×). At `max_particles = 500000`, `live_n =
  100000` (5× headroom) new is ≈33% faster (4.17 ms → 2.80 ms). At small
  live counts relative to a 100k buffer (`live_n = 5000`) new is slower
  (0.99 ms → 1.75 ms) — fixed kernel-launch overhead dominates and the
  atomic-min/max reduction serializes somewhat under contention, unlike a
  tree reduction. Net: this fix is a clear win on unified-memory Apple
  Silicon specifically in the over-provisioned-buffer case the issue was
  filed about; on discrete GPUs (CUDA/Vulkan, real PCIe transfer cost) the
  win should be larger and more uniform across the `max_particles`/`live_n`
  ratio, but that wasn't measurable on this machine. Not blocking — the
  acceptance criteria are the correctness/no-`to_numpy()` gates, both met.

- **[x] `Tests/bench/profile_phase20.py` ratio thresholds stale after #40** (S) — moot: the script was deleted in plan step 5 (the BVH refit it profiled is gone)
  See the #40 correction above: `RATIO_CEILING = {10: 0.50, 50: 0.20, 200:
  0.20}` (line ~75) was calibrated against the old `to_numpy()`-based fluid
  AABB cost, which #40 shrank so much the full-rebuild path is no longer a
  slow baseline to compare refit against at this benchmark's scale
  (`FluidSystem(max_particles=500)`). Re-measure both paths' *absolute*
  times post-#40 and either loosen the ratio ceilings to match, switch the
  N=10/50/200 assertions to an absolute-time bound instead of a ratio (e.g.
  "refit stays under N ms" — a ratio is a poor regression gate once both
  sides are already fast), or bump the benchmark's `max_particles` to a more
  realistic size. Don't just loosen the numbers without picking one of
  these rationales — the point of the test is still to catch a *real* future
  regression, and an arbitrarily loose ceiling stops doing that.

- **[x] #41 — Finish the uniform-hoisting pass** (S)
  `render_visibility` computes `get_scene_bounds` and reads `taa_jitter`
  per pixel (RT kernel already hoists both); `evaluate_primitive` does 4
  LOD `[None]` loads per SDF eval — pack into one vec4 uniform.
  Fixed 24 Jul 2026: `render_visibility` now computes `scene_mn`/`scene_mx`
  via `get_scene_bounds` and reads `self.taa_jitter[None]` once in the
  kernel prologue, before the pixel loop — mirrors the existing
  `render_raytrace_sample` hoist exactly.
  `evaluate_primitive`'s four separate `lod_enabled`/`lod_near`/`lod_far`/
  `lod_factor` scalar fields were consolidated into one
  `self.lod_uniform = ti.Vector.field(4, ti.f32, shape=())` (layout
  `[enabled, near, far, factor]`, defaults unchanged: `[0.0, 5.0, 50.0,
  0.5]`), so the hot path (`evaluate_primitive`, called at every BVH leaf
  on every march step) does one vector load instead of four scalar loads;
  `lod.x > 0.5` replaces the old i32 truthiness check. External Python-scope
  readers/writers (`controls/render_tab.py`'s LOD GUI section,
  `Tests/test_sphere_tracer_lod.py`, `Examples/Benchmark/example_lod.py`)
  all only ever use the `field[None]` get/set pattern, so a new
  `_Vec4ComponentProxy` class (module-level in `SceneRenderer.py`) keeps
  `scene.lod_enabled`/`lod_near`/`lod_far`/`lod_factor` working unmodified
  as thin views onto the four `lod_uniform` components, with none of that
  external code touched. Grep-confirmed across `fluidform/`, `Tests/`, and
  `Examples/` that `evaluate_primitive` is the *only* Taichi-scope
  (`@ti.kernel`/`@ti.func`) reader of these four fields — the proxy class
  only needs to work from Python scope (plain `__getitem__`/`__setitem__`),
  which is all it's asked to do.
  **Session note**: this fix was implemented by an agent whose machine
  crashed mid-task, before it ran verification or wrote this entry — the
  code changes above were independently reviewed and verified from scratch
  (not just re-reported) in the follow-up session that resumed the work.
  While reviewing, an unrelated, undocumented change to `main.py`
  (resolution doubled, `show_controls` flipped to `False`, no explanatory
  comment unlike every other change this session) was found in the working
  tree and reverted — almost certainly leftover manual-testing scratch
  state from the agent, out of scope for #41, not real work product.
  Verified: `Tests/run_tests.py visibility_pass` passes (30.6 s), confirming
  the `render_visibility` hoist doesn't change per-pixel G-buffer output.
  `Tests/run_tests.py sphere_tracer_lod` times out at 600 s on this
  machine's CPU backend — re-verified as pre-existing (same method as the
  #37/#40 corrections: unmodified `HEAD` in an isolated `git worktree`
  times out identically), so it's the same category of known-slow suite as
  `raytrace_mode`/`shading_pass`, not a regression. Since the full suite
  can't complete in this environment, the four LOD-specific sections it
  contains (G1 field/defaults check, G2 bakeable threshold — unrelated to
  #41 but a sanity check nothing else broke, G3 LOD coarsens SDF at
  distance via a direct `evaluate_primitive`/`scene_sdf_with_id_bvh` call,
  G4 `lod_enabled=0` is a no-op) plus the G5 performance-regression
  benchmark (LOD-on vs. LOD-off render time, must stay within 1.20×) were
  run directly via a standalone driver script, bypassing the suite's other
  slow, unrelated diagnostic tests — all five pass (G5: 4.4 ms both LOD-on
  and LOD-off, no measurable overhead from the consolidation).

- **[ ] Cylindrical/polar safety factor missing for GridLattice** (S)
  The 23 Jul working-tree change adds `_coord_safety_factor` to the TPMS
  SDFs (`Infills.py` `Lattice.SDF`/`GyroidShell.SDF`, all `_sdf_*` TPMS
  funcs in `SceneRenderer.py`) but not to `GridLattice.SDF` /
  `_sdf_gridlattice`, which support the same `set_cylindrical()` /
  `set_polar()` mappings and have the same angular-axis overshoot near
  r → 0. Apply the same divisor scaling to both grid-lattice SDFs, or
  document why struts don't need it. (Do after that change lands.)

### P3 — Algorithmic, needs measurement

- **[x] #42 — Nearest-child-first BVH traversal** (S/M)
  Fixed right-then-left push order wastes leaf evaluations; order children
  by `point_to_aabb_distance` so `min_dist` shrinks early and culls the far
  subtree. Verify with `test_bvh_agrees_with_linear_scan` (results must be
  identical) + leaf-count/frame-time measurement on a 20+ object scene.
  Fixed 24 Jul 2026: `scene_sdf_with_id_bvh`'s internal-node branch now
  computes `point_to_aabb_distance` to both `node.left` and `node.right`
  (missing `-1` children get a `1e10` sentinel so they never win the "near"
  comparison), picks `near`/`far` from that, and pushes `far` then `near` so
  `near` pops first off the LIFO stack — `-1` skip and `stack_ptr < 15`
  bounds-check semantics are unchanged, only push order and which variable
  ("near"/"far" vs. "left"/"right") feeds it.
  Verified: `Tests/test_scene_sdf.py::test_bvh_agrees_with_linear_scan`
  passes (`scene_sdf` suite in `Tests/run_tests.py`, 0 failures) — traversal
  order changes cost, not the reported minimum, as expected. Diff read
  directly (not taken on the implementing subagent's self-report) and
  confirmed it touches only the internal-node push logic in
  `scene_sdf_with_id_bvh`; no other traversal (shadows, raymarch, RT) or
  helper (`get_object_sdf`, `_eval_obj_sdf`, `scene_sdf_with_id`) modified.
  Perf measured directly (not just asserted) with a standalone benchmark
  against an isolated `git worktree` at the unmodified `be45e52` baseline:
  27-object well-separated scatter scene (mixed Sphere/Box, 3×3×3 grid,
  12-unit spacing), 20,000 random-point `scene_sdf_with_id_bvh` queries per
  trial, 5 trials each, repeated twice for stability. Baseline ≈1.2–1.3 ms
  avg per 20k-query batch; fixed ≈0.6–0.7 ms avg — a consistent ~45%
  reduction, matching the issue's expected-impact reasoning (fewer wasted
  TPMS/CSG leaf evaluations on the pre-cull-known-far subtree).
  Full `Tests/run_tests.py` also run on the fixed code: `scene_sdf`,
  `visibility_pass`, `fluid_sdf`, `scene_undo`, `shadow_grid_fallback` (the
  #37 regression suite) all pass. 4 suites failed (`ibl`, `nee_mis`,
  `shading_compile_perf`, `export`) and 5 timed out (`shading_pass`,
  `raytrace_mode`, `renderer_rt_convergence`, `renderer_mode_switching`,
  `sphere_tracer_lod`) — all confirmed pre-existing and unrelated by
  re-running the same suites against the unmodified `be45e52` worktree,
  where they fail/time out identically (the `ibl`/`nee_mis` failures are
  stale static source-text assertions checking for exact variable names
  unrelated to BVH code; the RT-suite timeouts match the already-established
  "RT compile is slow on this CPU backend" finding from the #37 fix, now
  additionally confirmed for `renderer_rt_convergence` and
  `renderer_mode_switching` specifically, which hadn't been checked before).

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
  `Tests/bench/bench_risc_voxel_path.py` covers auto-enable, grid invalidation,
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
- **[x] Exports read the edits (#99):** MarchingCubes (single and
  multi-material STL), `export_step` (tessellated path) and the Voxelizer
  sample the edited grid while edits are pending; growing edits refit the
  grid with room for the growth, and clipping at its edge is warned.
- **[ ] Open:** booleans combine the two grids index by index, misaligned
  when the scenes' extents differ (#139); `smoothen`/`fillet` offsets
  cancel exactly, so they do nothing (#140).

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
  `fluidform/step_writer.py`: `write_scene_step(objects, path)` supports Box,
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

- **[x] Volumetric scattering** (L) — glass interiors (`set_medium`), free-flight sampling in a
  homogeneous medium per object; see "RT mode: volumetric scattering".

- **[x] OIDN wrapper** (L) — done December 2026
  `fluidform.denoise` (the `denoise` extra, `pyoidn`): `render_image(denoise=...)` and the viewer's
  `rt_denoise`, guided by first-hit albedo and normal from the path kernel (`PathSession(aov=True)`).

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

- **[x] Area light NEE sampling** (L) — emissive objects in the WGSL path tracer: a uniform point in a
  picked emitter's bounding box, power-heuristic MIS against the diffuse bounce (`emissive_nee` suite).

### Phase 17 — Baseline profiling (prerequisite for everything below) (S)

> **Status: ✅ Done.** Numbers below measured on the CPU Taichi backend (no
> GPU available in this environment — Taichi's `adaptive_arch_select` fell
> back to `x64` after CUDA/Vulkan/OpenGL init all failed). Absolute times
> don't represent production GPU numbers, but the *relative* deltas between
> scenarios (extra work scaling with non-bakeable object count, rebuild cost
> scaling with total object count) hold regardless of backend, since they
> come from algorithmic differences, not backend-specific constants.

- **[x] Run `Tests/bench/bench_risc_voxel_path.py` and `Tests/test_sphere_tracer_lod.py`** (S)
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
> **Measured speedup** (`Tests/bench/profile_phase20.py`, CPU backend, avg of 8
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
  `Tests/bench/profile_phase20.py`, following `profile_phase17.py`'s pattern:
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
  exercises the full-rebuild path. `Tests/bench/bench_risc_voxel_path.py` (no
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
- **Segment tracing (Galin, Guérin, Paris & Peytavie, Eurographics 2020).**
  Evaluated against [SDF·EVAL](https://sdfeval-xyu6xdje.manus.space/)'s survey
  — the strongest result in the "fewer steps" family, computing the Lipschitz
  bound locally over a candidate ray segment rather than assuming the global
  bound of 1, permitting an order of magnitude fewer field queries on
  procedural BlobTree models. Its cost is generality: it requires analytic
  knowledge of the construction tree and a per-primitive local-bound
  derivation. FluidForm's primitives are all analytic, so the *representation*
  is there, but no per-type local-bound infrastructure exists (`_estimate_sdf_cost`,
  `SceneRenderer.py:169`, tracks per-type *cost*, not per-type *Lipschitz
  bound over a segment*), and deriving one correctly per primitive is
  substantial work with an uncertain payoff against the BVH culling already
  in place. Filed #67 (auto-relaxed sphere tracing) as the cheaper item in
  the same research family instead — worth revisiting segment tracing only if
  #67 lands and still leaves a step-count problem on procedural/looped
  primitive scenes specifically.
- **Hardware ray tracing over baked SDF grids** (Söderlund, Evans,
  Akenine-Möller, JCGT 2022, via the same survey). Abandons sphere tracing
  entirely in favour of a hardware BVH over non-empty voxels (RTX cores) with
  an analytic cubic solve per hit voxel. Doesn't port: Taichi doesn't expose
  hardware ray-tracing BVH acceleration (no RTX API surface), and FluidForm's
  own sparse-grid attempt was already reverted once (Phase 18, see below) for
  an unrelated backend-support reason. Would only become relevant alongside a
  from-scratch hardware-RT backend, which is a different project than this
  renderer today.
- **Sparse/block-sparse SDF grid.** See Phase 18 — reverted once already for
  a real backend-support reason; only worth reintroducing if 512³ becomes a
  concrete requirement.
- **Cone/patch marching with patch interpolation** (#68 spike, Aug 2026).
  The survey's headline variant — march one representative ray per pixel
  patch and *interpolate* the rest — is a dead end for this renderer, and the
  reason is the project's core use case. Measured on real `vis_steps`/`vis_id`
  G-buffer output at 256²: patches that are not internally uniform (where
  interpolation corrupts pixels) are 5.1% of pixels at 4×4 and 12.3% at 8×8 on
  a gyroid, 5.8%/13.7% on a tiled intersection — i.e. exactly the thin-wall
  TPMS silhouettes the `hit_eps`/`lod_min` machinery
  (`SceneRenderer.py:5139`, `:5198`) was built to protect. Trading that for
  speed inverts the renderer's stated priority.
  The survey's 3–4×-fewer-samples figure also does not transfer: it comes
  from a **CPU** tech report where cost ≈ sample count. `render_visibility`
  is a GPU kernel (one thread per pixel, `SceneRenderer.py:5004`) where a
  SIMD-group's cost is the *max* over its 32 lanes, not the sum. Measured
  sum-of-samples overstates wall-clock by ~22× (sphere: 725,623 samples vs
  32,522 warp-max units), and lane utilisation is already 61–72% across
  sparse/CSG/TPMS scenes — there is far less divergence headroom than the
  sample-count framing implies.
  The one variant that survives is **conservative**: share only the
  empty-space prefix (one cone march advances a patch to where the cone first
  touches geometry, then every pixel marches per-pixel from there). That is
  bit-exact — zero fidelity risk — and models at 1.67–2.47× on the visibility
  pass under the warp-aware model (vs 3.4–10× under the misleading
  sample-count model). Not scheduled: that estimate is still optimistic (it
  ignores the cone march's own steps, which are strictly more conservative
  than a ray's, plus a second kernel launch and G-buffer round trip), it
  overlaps `pixel_stride` (`SceneRenderer.py:5006`) which already
  coarsens motion frames, and it improves only the raster visibility pass
  while RT mode is dominated by `render_raytrace_sample`. Revisit only with a
  concrete complaint about settled-frame raster latency specifically.
  Repro scripts for both models are in the #68 thread.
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

- **[x] RT mode: volumetric scattering** (L) — `set_medium`: Beer-Lambert absorption, Henyey-Greenstein
  scattering with next-event estimation, in the WGSL path tracer (Dec 2026).

- **[x] Displacement map support** (L)
  `GeometryObject.displace(pattern, depth, size, mapping)` moves the surface
  along its normal by a height map (`fluidform.textures`: knurl, ribs,
  hexagons, dimples, Voronoi, text, pictures), mapped planar, triplanar or
  cylindrical. It is geometry (the `Displace` IR node, on NumPy and WGSL), so
  it exports; near the surface the field is divided by a bound on the
  texture's slope, so it stays a 1-Lipschitz lower bound on the distance.
  Saved in scene files. Suite `displacement_maps`; manual page Surface Textures.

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

- **[x] Fix `Tests/bench/bench_risc_voxel_path.py` post sparse-grid revert** (S)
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
