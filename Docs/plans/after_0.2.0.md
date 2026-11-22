# Leaving Taichi after 0.2.0: the plan (2026-11-12)

Follows `taichi_removal.md`. 0.2.0 makes the WGSL window the default; branch
`feature/wgsl-native-ports` then bakes `direct_sdf` parts into grids and brings fields
to the IR, so every example scene opens the WGSL window. What remains is Taichi as
(1) a second renderer nobody needs, (2) the evaluator of `.SDF` closures for a few
non-render features, (3) storage for scene state, and (4) part of the public API.

**Status (2026-11-22): all nine steps done; FluidForm 0.4.0 has no Taichi.** Step 5 landed
in PR #287; steps 6-9 on `feature/v0.4.0`. At the user's request the remaining epics (7: storage
and utilities, 8: scene state, 9: public API and the dependency, plus the test, example and docs
ports) landed together as one PR rather than one per step. See decision 4 and the 0.4.0 entry in
`Docs/CHANGELOG.md`.

## Where Taichi still is (counted on the branch)

| Where | Taichi | Notes |
|---|---|---|
| `scene_renderer.py` (9,557 lines) | 31 kernels, 98 funcs, 74 fields | render pipeline, type-id dispatch, BVH upload, grid store, scene state |
| `ir/taichi_lower.py` | 76 funcs | the IR's Taichi backend |
| `primitives.py`, `infills.py`, `geometry_object.py` | 26 + 22 + 52 funcs | the `.SDF` closures |
| `evolving_section.py`, `fractal_manifold.py`, `references.py`, `mesh_object.py` | 32 + 7 + 11 + 1 funcs | class SDFs (all have IR forms) |
| `voxelizer`, `marching_cubes`, `poly_hex_grid`, `spatial_hash`, `field`, `point_cloud`, `fluid_system`, `physics/loads`, `controls/canvas` | 1-5 kernels each | utility kernels and storage |
| Examples | 43 of 45 use `ti.Vector`; 15 define `@ti.func`/`ti.field` | 13 of those are `direct_sdf` classes |
| Tests | 111 of 120 import Taichi; 44 drive the render kernels | see step 3 |

## 0.2.0 regression found while planning

The Build tab's **overhang overlay** and the **minimum-feature overlay** draw only in
Taichi's render loop (`apply_overhang_overlay`, `apply_feature_overlay` after the
visibility pass). In the WGSL window the toggles do nothing: `example_min_feature` and
`example_printability` open without their overlays, and `check_min_feature` "turns the
overlay on" invisibly. See step 1.

## Steps, in order

### 1. Printability overlays in the WGSL window (done, in 0.2.0)

Both are screen-space tints on the primary hit, like the picked-object tint the WGSL
display already applies.

- `wgsl_scene.Editor` gains `overhang` (build direction, threshold angle, plate height
  and tolerance, alpha) and `features` (the mask as a `grids.Volume` of 0/1/2 over the
  report's box, alpha). The path kernel already has the primary hit's point and normal;
  tint there with `_overhang_tint`'s ramp (ported once to WGSL) and the mask lookup
  (nearest voxel, magenta 1 / cyan 2).
- `from_scene.editor` reads `show_overhang`, `overhang_overlay_alpha`, `show_feature_overlay`,
  `_feature_mask` (keep the NumPy mask in `set_feature_report`; drop the `ti.ndarray`).
- The Build tab stops calling `set_render_tier(0)` when the viewer is active.
- Tests: re-point `issue130_plate_overhang`, `issue135_overhang_colour_bar`,
  `issue208_min_feature_check`, `issue98_printability_controls` at the WGSL render
  (pixel colours over a known face), keeping their Taichi assertions until step 4.
- Size: a day. Gate: the four suites pass on WGSL; the two examples show their overlays.

### 2. Land `feature/wgsl-native-ports` (bake + fields + `t_max`)

Done on the branch (2026-11-12): merged with 0.2.0; on a quiet GPU `sdf_ir_wgsl_scene` passes
(266 s) and a never-compiled field scene with the volume overlay compiles in 0.5 s (the 45 s
seen earlier was another process holding the GPU at 100%). Remaining: the PR.

### 3. Re-point everything that renders through Taichi

Nothing in the product needs Taichi's renderer after steps 1-2; the work is moving its
callers.

**3a. Headless scenes render through WGSL.** Done on `feature/wgsl-headless` (2026-11-12): a
headless scene gets a `Viewer` on a `viewer.HeadlessWindow` on its first `render()`,
`precompile()` or pick; `Scene.frame_image()` reads the frame back. It falls back to Taichi
with no wgpu adapter or an unboxed `direct_sdf` part. `Tests/test_wgsl_headless.py`.

**3b. Scripts.** `Renders/generate_renders.py`, `generate_rocket_engine_render.py` (since removed),
`generate_cinematic_orbit.py`: replace the `render_raytrace_sample` loops with
`render_image` / `save_image`. `CaseStudies/micromixer/organic/render_organic.py`
(`render_view`): the same, coordinated with whoever owns the micromixer branch (another
session was rendering with it on 2026-11-12).

**3c. Tests (44 files).**

- *Retire with the kernels* (they test Taichi's pipeline itself): `Renderer/test_mode_switching`,
  `Renderer/test_regression_fixes`, `Renderer/test_rt_convergence`, `test_raytrace_mode`,
  `test_render_modes_integration`, `test_render_quality_tiers`, `test_rt_quality`,
  `test_shading_pass`, `test_visibility_pass`, `test_shading_compile_perf` (+
  `_compile_reference.py`), `test_sphere_tracer_lod`, `test_issue77_overlay_compile`,
  `test_issue67_relaxed_tracing`, `test_issue127_132_march_overshoot`,
  `test_issue143_direct_sdf_cache`, `test_sdf_ir_render`, and the unregistered
  `test_thread_primitive_render`, `test_certified_bounds` and `bench_*` files. Before
  deleting, list each one's assertions and confirm a WGSL suite covers the behaviour
  (glass transmission: `wgsl_path`; overshoot and relaxed tracing: `sdf_ir_wgsl_scene`'s
  brute-force march; thread rendering: goldens). Write the mapping into the PR.
- *Re-point at WGSL* (they test a feature through a render): `issue101_glass_see_through`,
  `issue26_slice_contour_gradient`, `issue89_references_render`, `refimage_srgb`,
  `scene_undo`, `scene_object_helpers`, `issue153_live_loading` (the boot screen),
  `fluid_sdf`, and the four printability suites from step 1.
- *WGSL suites that use Taichi as their reference*: `wgsl_editor`, `wgsl_grid` (W5),
  `wgsl_hdri`, `wgsl_path`, `wgsl_refs`, `wgsl_viewer`, `sdf_ir_wgsl`,
  `sdf_ir_wgsl_scene` (12 call sites). Replace the Taichi comparison with what the
  suites already trust elsewhere: the NumPy evaluator, the brute-force march, and the
  WGSL goldens. Drop `renderer="taichi"` from `Tests/goldens/harness.py`.

*Decisions (2026-11-13), from the retirement map (`3c_test_mapping.md`):*

- **Dropped with the kernels, no port:** the temporal denoiser, next-event estimation and MIS
  (`td_enabled`, `nee_enabled`, `_mis_power_weight`; off by default, no control or example
  switched them on, the WGSL window accumulates to convergence instead). Cost to record in the
  CHANGELOG: a scene lit only by small emissive objects converges more slowly. "Wireframe" was
  never a mode (a leftover name for the raster tier). `render_mode` and the tier slider go with the renderer.
- **`set_render_tier` stays one release as a deprecated no-op** (warns), because
  `Examples/Features/example_lens_refraction.py` and `ARCHITECTURE.md` use it; delete in 0.4.
- **`set_sdf_bounds` stays** (documented in `DIRECT_SDF_TO_IR.md`) and becomes the box the WGSL
  bake uses when a `direct_sdf` part has no `grid_min`/`grid_max`; the Taichi BVH half of
  `test_certified_bounds` retires, the Python-side validation and invalidation checks stay.
- **The thread golden is missing** (this plan said "thread rendering: goldens"; there is none).
  Thread is checked against NumPy (`test_sdf_ir_nodes`, M11); add a `thread_*` golden.

Gate: every registered suite passes with `FLUIDFORM_BACKEND=wgsl` forced and no
render kernel called (assert with a tripwire on the kernels for one CI run).

### 4. Delete Taichi's renderer

**Status (2026-11-14, branch `feature/wgsl-step4`):** done except what is listed here. `scene_renderer.py` went from
9,584 to ~5,970 lines (not ~5,000 less: what remains of its Taichi is the `.SDF` evaluation behind the grid bake,
`closest_point`, `ray_cast`'s old march chain's SDF side and the voxel ops, which are steps 5-9). `backend="taichi"` raises,
`FLUIDFORM_BACKEND=taichi` warns, there is no GGUI window path, `set_render_tier` is a warning no-op, `render_mode`,
`rt_enabled` (property), `relaxed_tracing` and the G-buffer/accumulation fields are gone, and `Scene.ray_cast` runs on
the WGSL scene. Two deviations: the Render tab keeps the SDF cache toggle (the WGSL scene bakes the same grid), and
`overhang_ramp` / `_overhang_tint` (the Build tab's colour bar) still run a Taichi kernel; a NumPy source for the ramp
comes with step 5. Found on the way, and fixed in the same PR: a hit on a baked grid reports the grid's pseudo-id (an
index past the last object) from `trace`, so `Scene.pick_object_at` found no object on a scene with the SDF cache on;
`Viewer.pick` now resolves it as `ray_cast` does (`Scene._grid_hit_owner`). The reference image (`import_reference_image`)
is drawn again, by the window's present pass.

Remove from `scene_renderer.py`: `render_visibility`, `render_overlays`,
`render_raytrace_sample`/`_motion`, `composite_overlays`, the tonemaps, `_blend_accum`,
`_rt_*`, `render_raster`, `render_field_volume`, `apply_overhang_overlay`,
`apply_feature_overlay`, `_apply_highlight_overlay`, `_trace_primary_*`,
`calc_hard_shadow_q0`, the tile and ray lists, the shading functions (`calculate_lighting`,
GGX, `sample_hdri`, `get_background`, ...), the G-buffer and accumulation fields,
`set_render_mode`/`set_render_tier`, `compile_profile`, the GGUI window path in
`__init__`/`show`/`start`, `backend="taichi"` and `FLUIDFORM_BACKEND=taichi`. The
Render tab loses the tier and SDF-cache-for-speed controls (the grid stays for grid
edits). Expect roughly 5,000 lines out of `scene_renderer.py`.

Gate: the suite and goldens pass; the examples sweep opens every example; cold start of
a plain scene is no slower.

### 5. The `.SDF` closures' last Taichi-scope callers (stage 1b) — done (PR #287)

After step 4, Taichi still evaluates scene SDFs for:

- `ray_cast`, `closest_point`, `surface_normal` (public API; used by
  `example_risc_ops` and three tests) → WGSL (`WgslScene.trace`/`evaluate`) or NumPy;
- `fill_printability_grid`, `fill_voxel_grid`/`_colors` (fallbacks behind
  `scene_sampling`), `marching_cubes`' `rendered_sdf`, `freeze_fluid`,
  `_bake_dense_pass` (the grid bake) → `scene_sampling` / `grid_ops`, which already
  do it through the IR;
- `fluid_system._step_taichi` (an obstacle with only a Taichi SDF).

Then the type-id dispatch (`evaluate_primitive`, the `_sdf_*` functions,
`obj_buffer`, BVH upload, cell lists, IR entries: about 3,000 lines), and the closures in
`primitives.py`, `infills.py`, `geometry_object.py`.

**Status (2026-11-16, branch `feature/taichi-step5`):** the NumPy/WGSL paths are in for everything on this list
except what needs a `direct_sdf` object. `closest_point` and `surface_normal` evaluate the IR through
`scene_sampling.sample_points` (the owning object and the 4-tap normal match the Taichi kernels exactly);
`bake_sdf_grid` samples the grid through `scene_sampling.sample_grid` (chunked, WGSL above 200k points, 0.1 s for 256^3)
and writes it with `GridStore.set`; `overhang_ramp` is NumPy. The printability, voxel, marching-cubes and fluid
obstacle paths were already IR-first. What still reaches a Taichi kernel, all of it behind a "an object has a
`Native` (`direct_sdf`) part" check that step 6 removes: `_closest_point_kernel`, `_surface_normal_kernel`,
`_bake_dense_pass`, `fill_printability_grid`, `fill_voxel_grid`/`_colors`, `rendered_sdf`'s marching-cubes sampler,
`_freeze_grid` and `FluidSystem._step_taichi`. Also left: a scene with grid edits beside non-bakeable objects
(`sample_grid(rendered=True)` returns None, since the renderer `min()`s the grid with an analytic layer there).
The type-id dispatch and the closures themselves go after step 6.

**Status (2026-11-22): done.** With step 6 finished, the `Native` IR node is gone and a user class with its own
Taichi `SDF` (a `direct_sdf` class, or an `.SDF` set on an object) raises a `TypeError` that points to `CustomSDF`
and `Docs/DIRECT_SDF_TO_IR.md`, when the object enters a `Scene` (`Scene(objects=...)`, `replace_objects`) or is
used as a CSG operand. Removed: every Taichi fallback listed above, `ray_cast`'s Taichi kernel (`ray_cast` is
WGSL), the type-id dispatch, `obj_buffer`, the GPU BVH and its upload, the cell lists, the IR entries and
`ir_params`, the freeze grid, the IR routing toggle (`FLUIDFORM_IR=0`, `ir.set_routing`), and the hand-written
`@ti.func SDF`s of the analytic primitives and lattices (with `Lattice.apply_coords`/`_level_set`/`_field`).
`from_objects` now finds an object's IR form by its nearest library class in the MRO. The scene box is a CPU
pair, `Scene.scene_aabb`. With grid edits beside objects the grid can't hold, `sample_grid(rendered=True)` returns
min(grid, union of the objects), as the renderer draws it.

Still on Taichi, for later steps: `GeometryObject.SDF` is now one generic `@ti.func` that lowers `to_ir()` with
`taichi_lower` (only a user kernel calling `obj.SDF(p)` reaches it; goes in step 9 with `taichi_lower`); the
field-backed classes keep their `@ti.func SDF`s over their fields (Polyhedron, Spline, LineSegments,
RevolutionSolid, MeshObject, the sections, FractalManifold, References, PointCloud, FluidSystem: step 7); a
`get_material` override is still baked to a paint on Taichi (`ir/bake.py`, step 7/9).

### 6. User `direct_sdf` classes (decided: A) — done

Without Taichi a user formula needs another way in. Options:

- **A. A `Custom` IR node:** the user supplies the formula as WGSL text plus a NumPy
  function (and optional bounds and Lipschitz constant). Exact, fast, no Taichi; users write
  two versions. Port the 13 examples' classes to it or to compositions (the CPU cooler's
  is 2,000 lines, so some will take days each).
- **B. Keep Taichi as an optional extra** only for baking `direct_sdf` parts (today's
  `ir/bake.py`). No porting; Taichi stays installable; the shape is approximate to a
  cell.
- **C. NumPy-only custom node**, baked to a grid like B. No Taichi, no WGSL to write,
  but slow bakes for large parts and approximate.

Decided: A. Port the examples over several PRs, largest last.

Status: the node and the `CustomSDF` base class landed (`Custom` in `ir/nodes.py`, `fluidform/custom_sdf.py`,
`Tests/test_custom_sdf.py`). Ported a whole example per PR, because a half-ported scene fails in the Taichi
fallbacks (a `CustomSDF` has no `@ti.func`). A `CustomSDF` can read other shapes' distances (`sdf_inputs`, the
`Custom` node's `inputs`), for the parts built on an imported mesh. Done: fractal_mixer, pipe_engineering,
organic_mixer, coral_vent, conformal_cooling, am_showcase, mechanical_assembly, mesh_lattice_mould,
heat_exchanger. Removed rather than ported: radial_engine, rocket_engine (not good examples). The cpu_cooler is not
ported either: it is removed and replaced by a new example written as a `CustomSDF` from the start
(`example_midsole.py`, a graded lattice midsole). No `direct_sdf` example is left to port.

**Status (2026-11-22): done.** A user `SDF` override raises `DirectSDFError` (a `TypeError`) pointing at
`CustomSDF`; the last Taichi code in the examples (`example_coral_cores.section_report`'s sampling kernel, the
micromixer case study's per-point material) is NumPy.

### 7. Storage and utilities off Taichi (stage 5 remainder) — done (`feature/v0.4.0`)

`field.py` (the RBF splat → NumPy/SciPy), `point_cloud` storage (NumPy, as
`FluidSystem` already is), `spatial_hash` (only the fluid mirror uses it; goes with the
mirror), `voxelizer` fields, `poly_hex_grid` (5 kernels), `marching_cubes` (3), `physics/loads`,
`evolving_section`'s station tables (its IR form already exists), `references`'
textures, `mesh_object`'s grid, `controls/canvas.py`'s GGUI raster (only the Taichi window
uses it).

**Status (2026-11-22): done.** All of the above is NumPy: `PointCloudField.field`, `PointCloud.points`/`colors`
(`current_count` a `Count` that still reads as `[None]`), `FluidSystem` without its Taichi mirror (`grid` a
`CellGrid`), `spatial_hash.py` deleted, `PolyHexGrid.count_voxels()`/`extract_visualization_lines()` return arrays,
`SceneVoxelizer.show()` a still preview, `RasterisedLoads.solver_arrays()`, and the baked tables of the
grid-backed primitives, sections and references. `controls/canvas.py` keeps only `DrawList` and band binning.

### 8. Scene state off Taichi fields — done (`feature/v0.4.0`)

Lights, slices, skylight, HDRI, theme, uniforms, field-tab state: Python attributes
(the WGSL side already reads them into Python each poll, at 2-15 ms per field on
Metal). This also removes the 2-second polling in `viewer.py`.

**Status (2026-11-22): done.** Scene state is plain attributes (no `[None]` reads), `scene.lights[i]` a
`SceneLight`, `scene.slices[i]` a `SceneSlice`, `hdri_image`, the grid in a NumPy `GridStore`; `uniforms` and
`max_objects` are gone; the camera is a plain `CameraState`. The viewer's 2 s poll is gone (it checks on input,
on a dirty flag or every 0.25 s).

### 9. The public API and the dependency — done (`feature/v0.4.0`, decision 4)

43 of 45 examples write `center=ti.Vector([...])`. Accept plain tuples and NumPy
arrays everywhere (most constructors already convert), update the examples and docs, and
keep accepting `ti.Vector` while Taichi is importable. Then delete `taichi_lower.py`,
`_runtime.ensure_init`, `fluidform.init()`, and `taichi` from `setup.cfg`. Slang stays
as the export path.

**Status (2026-11-22): done.** `Vec`/`vec3`/`vec4`/`as_vec` are the vector type; every example and doc passes
tuples; `taichi_lower.py` is deleted and `taichi` is out of `setup.cfg`. `fluidform.init()` and
`Scene.set_render_tier` stay one release as warn-only no-ops (decision 4).

## Epics and PRs to 0.4.0 (2026-11-22)

Each epic lands as **one PR**. The full CI suite takes about 75 minutes per PR on the
single runner, so related work goes on one branch rather than a PR per module. Open the
PR as a draft early (drafts skip the suites; run the touched suites locally), and mark
it ready once the epic is done. Split an epic only if a piece must ship on its own (a
regression fix, a release blocker).

| Epic | Steps | PR | Contents |
|---|---|---|---|
| 1. Scene SDFs off Taichi | 5 | #287 (merged) | IR-only evaluation; the type-id dispatch, BVH upload and `.SDF` closures deleted |
| 2. Data off Taichi | 7 (all but the canvas) | `feature/v0.4.0` (one PR) | `field.py` RBF splat, `point_cloud`, `spatial_hash`, `voxelizer`, `poly_hex_grid`, `marching_cubes`, `physics/loads`, `evolving_section` station tables, `references` textures, `mesh_object` grid |
| 3. Scene state off Taichi | 8, plus `controls/canvas.py` | `feature/v0.4.0` (one PR) | lights, slices, skylight, HDRI, theme, uniforms and field-tab state as Python attributes; drop the 2-second polling in `viewer.py`; the GGUI raster goes with the Taichi window |
| 4. Drop the dependency | 9 | `feature/v0.4.0` (one PR) | tuples/NumPy everywhere; the 40 examples off `ti.Vector` and `example_polyhex_meshing` off `ti.func`/`ti.field`; delete `taichi_lower.py`, `_runtime.ensure_init`, `fluidform.init()`, `set_render_tier`; `taichi` out of `setup.cfg`. Needs step 9's decision first |

Epics 2 and 3 touch different files and can run in parallel; epic 4 waits for both.

## Decisions (2026-11-12)

1. **0.2.0 waits for step 1**: the printability overlays are ported before #243 merges.
2. **`direct_sdf` replacement: option A**, a `Custom` IR node (WGSL text plus a NumPy
   function, optional bounds and Lipschitz constant). The 13 example classes are ported to
   it or to compositions over several PRs, largest last; the bake stays until the last
   one is ported.
3. **Release cadence** (proposed, not yet confirmed): 0.3.0 after step 4, 0.4.0 after step 9.
   (As it happened: 0.3.0 after step 4, 0.4.0 after step 9.)

## Decisions (2026-11-22)

4. **Step 9's decision: Taichi is removed fully.** `taichi` leaves `setup.cfg` and the package
   imports and works with Taichi absent (`sys.modules['taichi'] = None`). A `ti.Vector` passed by
   user code is still accepted by duck typing (anything indexable or with `to_numpy()`), without
   FluidForm ever importing Taichi. `fluidform.init()` and `Scene.set_render_tier` are warn-only
   no-ops for one release, then removed. The epics landed as one PR at the user's request.

## Risks

- Coverage: retiring 20-odd Taichi pipeline suites can drop assertions nobody has mapped.
  Step 3c's per-suite mapping is the guard.
- GPU contention on the shared Mac: Taichi Metal kernels starve and WGSL compiles slow
  down while another process holds the GPU at 100% (seen 2026-11-12: a CI timeout,
  45 s first compiles). Removing Taichi removes half of it; CI should not share the GPU
  with long renders.
- Hosted CI without a GPU: wgpu needs an adapter. The self-hosted Mac covers it now; a
  software adapter (lavapipe) or the NumPy evaluator is the fallback for Linux runners.
