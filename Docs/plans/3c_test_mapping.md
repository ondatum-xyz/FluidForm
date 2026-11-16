# Step 3c — retirement map for the Taichi render suites

Status: 2026-11-13; the re-point and retire groups are done (see the end); gaps 1, 2, 4, 5, 7, 8, 9 closed the same day (see "Gaps: status"). Companion to `after_0.2.0.md` step 3c: "list each one's
assertions and confirm a WGSL suite covers the behaviour before deleting. Write the
mapping into the PR."

**How this was made.** From each suite's module docstring, test names and docstrings,
plus targeted greps of the WGSL suites. I did not read every assertion body. Rows
marked *verify* rest on a docstring or a name alone and need a closer read before the
delete. Nothing here has been run.

**Legend.** *Covered* = a WGSL suite already asserts the same behaviour. *Taichi-only* =
tests a Taichi mechanism (buffers, kernels, compile caches) with no WGSL counterpart
to keep. *Gap* = behaviour a user can see, not asserted anywhere on WGSL.

## Coverage the WGSL side already offers

| Suite | What it pins |
|---|---|
| `goldens` (40 scenes) | every primitive, 6 infills, CSG, surface/tile modifiers, twist+shear, mesh, fluid, composite, 6 grid edits; WGSL 128 samples, seed 0 |
| `wgsl_path` P1–P5 | background, seeds and the 1/√N noise fall, GI bounces, goldens unbiased, clearcoat |
| `wgsl_progressive` R1–R4 | the schedule, passes, converged image, restart on camera move |
| `wgsl_viewer` V1–V8 | SceneSync edits, a frame, input, picking, resize, backend choice, `render_image` |
| `sdf_ir_wgsl_scene` M1–M15 | layout and BVH, field vs NumPy, brute-force march (with and without culling), sharing and edits, shading vs NumPy, shadows vs analytic occlusion, relaxed tracing vs brute force, glass (Fresnel, ior 1, over emissive), every node family, stacked-twist guard |
| `sdf_ir_wgsl` W1–W4 | emitter, evaluation vs NumPy, pipeline sharing, tracing vs brute force |
| `wgsl_bake` B1–B8 | baked `direct_sdf` parts, bake overlap and glass tint |

## Gaps: status

Decisions of 2026-11-13 are recorded in `after_0.2.0.md` step 3c.

| # | Gap | Status |
|---|---|---|
| 1 | Build-plate floor and frame in a render | **Closed.** The WGSL editor overlay draws them (E3/E4, against Taichi's overlay, which 3c must replace). `wgsl_path` P7 adds the check through `Scene.render_image`: the plate is drawn below the horizon only, darker than the floor behind it, hidden by an object in front, and absent when the flags are off. P7 asserts structure, not a blend formula: the plate is lit, not a flat blend |
| 2 | Roughened surface vs a brute-force march | **Closed.** `wgsl_march` G1: 0 of 1433 pixels step through or miss; every hit lies on the exact surface (p99 0.005); about 1.5% of pixels are grazing rays that touch a bump and stop short, which the march (a sign change) does not count. Confirmed the check can fail: `max_steps=12` misses all hits, `eps=0.2` flags them all |
| 3 | Relaxed tracing skips intersect/subtract objects | **Was never a gap.** My first pass missed it: M10 asserts the unrelaxable flags and that Box ∩ Gyroid steps equal the unrelaxed kernel's |
| 4 | ACES clamp and NaN/Inf in the path tracer | **Closed.** `wgsl_path` P6: an emissivity-1000 emitter, a mirror, a rough metal and glass under a sun and a point light: finite, in [0, 1], the emitter saturates at 1.0 |
| 5 | Dense gyroid at a close camera | **Closed.** `wgsl_march` G3: Box ∩ Gyroid filling the frame, relaxed and not: 0 through or missed of 3992 hits, no rays out of steps, no radial band under 98% |
| 6 | A WGSL compile-time guard | **Open.** Needs design: a first-frame budget on a cold pipeline cache, as a ratio to a reference pipeline |
| 7 | Every theme renders | **Closed.** `wgsl_path` P8: Dark, Classic, Golden Hour through `render_image`, finite and in [0, 1], the sphere distinct from the background |
| 8 | Certificates (`set_sdf_bounds`) | **Closed.** The WGSL bake falls back to the declared world box when a class has no `grid_min`/`grid_max` (those win). `wgsl_bake` B9: unbounded without it, baked to the sphere's field within a cell with it, a lower bound outside, dropped when the object moves or its SDF is replaced. The Taichi-BVH half of `test_certified_bounds` still retires at step 4 |
| 9 | Thread golden | **Closed.** `thread_external` (M8, 9 long) and `thread_internal` (a tapped boss cut away on the camera side). Only the two new PNGs were added; the 40 existing goldens are unchanged and all 42 pass |

Features Taichi had that WGSL lacks (denoiser, NEE, MIS, wireframe, tier): decided, see the plan.

**Found while making the thread goldens.** An internal `Thread` (`external=False`) has a field that is
solid *outside* the bore: a nut of unbounded radius and finite axial length
(`numpy_eval._thread`: `r_surf - r`, capped by `|h| - half_len`). `flange.subtraction(tap)`, the
example in `Thread`'s docstring, therefore removes that whole slab and keeps only the threaded plug,
not a tapped hole. `flange.intersection(tap)` gives the tapped hole, and `thread_internal` uses it.
The docstring (and `wiki/Primitives.md`, which says `external=False` "cuts an internal pocket")
describe the opposite. No example in the repo uses an internal thread. Library code is unchanged;
the docs are corrected (2026-11-13: the `Thread` docstring and `wiki/Primitives.md` now say to subtract an external thread, or intersect with the internal form); the field is unchanged.

## Per suite — retire with the kernels

### `Renderer/test_mode_switching` (11)
| Check | Verdict |
|---|---|
| set_render_mode stores 0/1, resets counters; `_rt_compiled` lifecycle | Taichi-only |
| Standard and RT differ; Standard unchanged after RT toggle; accumulation resets on switch; mid-accumulation switch | Restart behaviour covered by R1/R4. "Differ" is implied by goldens. Standard≡Direct is Taichi-only |
| Every theme renders (standard, RT) | Covered (P8) |
| 5-object scene finite | Covered (goldens, M3) |
| ControlsWindow slider labels | Not a render test. Move to the controls tests |

### `Renderer/test_regression_fixes` (12)
| Check | Verdict |
|---|---|
| Default mode Standard; `_rt_compiled` False after init; `precompile()` has no RT step; LOD removed | Taichi-only |
| Floor under a build volume (standard and RT) | Covered (E3/E4, P7) |
| RT rays start at the AABB, no step-budget stripes | Covered (M3, M10, brute force) |
| Glass sphere (alpha≈0) transmits the background | Covered (M9, `issue101`, B8) |
| Standard deterministic, pixel range, no NaN | Covered by P2 (seed fixes the image). Range/NaN is Covered (P6) |

### `Renderer/test_rt_convergence` (15) and `test_raytrace_mode` (15, near-duplicate)
| Check | Verdict |
|---|---|
| `_rt_clear`, sample counts = N, accum non-zero, `_rt_tonemap` buffers | Taichi-only. R2/R4 count passes on `PathSession` |
| Tonemap range, no NaN/Inf, ACES clamps emissive spikes | Covered (P6) |
| RT primary rays agree with the visibility pass | Covered (M3, M5-style trace) |
| Variance falls with samples; spatial variance uniform; background converges to `bg_color` | Covered (P2, P1). Uniformity: *verify*, minor |
| Object brighter than background; diffuse ≠ metallic | Covered (M6, goldens) |
| Floor visible in RT | Covered (E3/E4, P7) |
| Glass brighter than a dark opaque sphere | Covered (M9) |
| `set_render_mode(1)` resets frame count | Taichi-only |

Keep one of the two files' unique checks if any survive the read; they overlap on
14 of 15.

### `test_render_modes_integration` (9)
Raster↔RT switching, wireframe themes, PNG side by side. State-machine checks are
Taichi-only. Wireframe is a feature question (see above). Mode switch mid-accumulation
is R4. Retire unless wireframe is ported.

### `test_render_quality_tiers` (4)
Default tier Direct, `set_render_tier` levels, tiers render cleanly, SDF-cache default
off. *Verify* whether `set_render_tier` survives step 4. If so, re-point its first two
checks at the viewer. The cache default is Taichi-only (the grid cache is a Taichi
optimisation). Otherwise retire.

### `test_rt_quality` (9, source-level)
L1–L9 assert Taichi kernels exist (`_rt_tonemap_ema`, `_lambert_pdf`, `_ggx_pdf`,
`_mis_power_weight`) and their wiring. Taichi-only. The features are the question above.

### `test_shading_pass` (9)
Lit > background; light side > shadow side; metallic highlight; alpha 0.5 blends;
emissive always bright; background matches; two colours; no NaN; range. Covered by M6
(NumPy shading formulas, metal reflects, emission adds, point-light falloff), M8
(shadows) and the goldens. Range/NaN is Covered (P6).

### `test_visibility_pass` (11)
Hit at centre, miss gives -1, depth plausible, nearest wins, off-centre, G-buffer
fully written, box hit, large coverage: covered by M3/M5 (`trace` hit ids and depths
vs brute force). The three #81 checks (`_needs_visibility`, `pick_object_at` self-heal,
stale buffer after a camera move) are Taichi G-buffer mechanisms. Picking itself is V4;
*verify* V4 covers a pick after the camera has moved.

### `test_shading_compile_perf` (13) + `_compile_reference.py`
Cold/warm budgets, first-frame ratio, glass adds no kernel instance, picking-scene
cold compile, heavy-scene scaling, source checks (static unroll, kernel param count,
hoisted flag, visibility gate): Taichi-only. Pixel regression: goldens. The *intent*
(watch compile cost) is **Gap 6, open**. Keep `_compile_reference.py` until Gap 6 is
done: it is the model for the ratio.

### `test_sphere_tracer_lod` (10)
A1 (intersection SDF values): NumPy evaluator suites. B1/C1/D1/F1/G1 (step budget,
radial uniformity, near vs far, normal variation, benchmark depth std): covered in kind
by the infill goldens and M3/M10. E1/H (exhaustion rate, ring artifact at a close
camera): Covered (G3). Phase-10 checks (LOD removed, `BAKEABLE_MIN_PERIOD` 4 mm):
Taichi-only (Taichi's grid bake). *Verify* that WGSL does not reuse the 4 mm rule.

### `test_issue77_overlay_compile` (3)
Taichi cold compile of the slice contour block. Retire. Its second check (contour
rings land where the gradient maths says) must live on WGSL: *verify* in the overlay
suites (`feature/wgsl-overlays`) and `issue26_slice_contour_gradient`.

### `test_issue67_relaxed_tracing` (30, parametrised)
| Check | Verdict |
|---|---|
| Off equals plain tracing (source-text); `relaxed_tracing` property round-trip | Taichi-only. WGSL's equivalent is "capped at omega 1" in M10 |
| Step count drops; worst-case steps do not regress; hit ids and depths agree | Covered (M10) |
| `last_d` stores the raw SDF | Taichi-only. *Verify* WGSL derives its hit epsilon from the raw d (line ~1022) |
| CSG intersection/subtraction steps unrelaxed | Covered (M10) |

### `test_issue127_132_march_overshoot` (3)
Direct on a roughened sphere; RT on the same; exact scenes unchanged. Covered (G1)
(roughened); "exact unchanged" is covered by the goldens.

### `test_issue143_direct_sdf_cache` (3)
Cache on vs off same image; edit after the first frame draws; offset draws the grown
box. Grid edits are the goldens (`grid_offset_box`, `grid_shell_cut`, `sdf_cache_composite`)
and `wgsl_grid`. *Verify* that `wgsl_grid` redraws an edit made after the first frame.

### `test_sdf_ir_render` (58)
| Section | Verdict |
|---|---|
| P1 bounds certificates | Covered in kind by M1 (boxes contain children) and `sdf_ir_*` analysis tests. See the certificates decision |
| P2, P3, P7, P7b step guard, no tunnelling, per-point and stacked-twist guard | Covered (M3, M15, `test_twist_stack`/`test_twist_chain`, W4) |
| P4 rerouting (CSG then warp, chains, composed operands) | Covered (M2 field vs NumPy, goldens `warp_twist_shear`, `csg_*`). The "composed after collection keeps the old encoding" warning is Taichi-only |
| P5, P8 live edits, shared dispatch, no recompile | Covered (M4, W3, V1) |
| P6 SDF-cache bake unguarded | Taichi-only. *Verify* WGSL's grid ops read distances the same way (M12/M13) |

### `test_certified_bounds` (9 tests, 37 cases)
Tests `GeometryObject.set_sdf_bounds` / `sdf_bounds_hint` against the Taichi BVH:
a stale certificate never prunes; unbounded primaries still hit outside the root box;
edits (placement, orientation, booleans) invalidate it; malformed boxes are rejected;
smooth union includes the blend. The BVH checks are Taichi-only. The Python-side
invalidation and validation do not need Taichi. **Decision:** `scene_renderer.py` is
the only consumer outside `geometry_object.py` (two uses), and WGSL derives bounds from
the IR and the bake (B2). If step 4 deletes the consumer, delete the API and these
tests together. If WGSL gains a consumer, keep the pure-Python checks and port the
BVH ones to M1.

### `test_thread_primitive_render` (4) — *the plan's claim is wrong*
The plan says "thread rendering: goldens". There is no thread golden. The scenes list
has no Thread, and the only match for "thread" in `Tests/goldens/scenes.py` is a comment
about GPU thread scheduling. What does cover it: the IR node exists
(`ir/from_objects.py`), and `test_sdf_ir_nodes` / M11 check it against NumPy.
T2 (an internal tapped thread is a pocket) and T3 (analytic matches `Thread.SDF`
for ISO, internal, Whitworth, tapered): *verify* those variants are in M11. Otherwise
add a `thread_*` golden (one external, one internal cut from a cylinder).

### Unregistered `bench_*` files (10) and `_compile_reference.py`
`bench_issue67_relaxed_tracing`, `bench_ray_bvh`, `bench_profile_renderer`,
`bench_phase0_grid_dispatch`, `bench_issue86_gpu_voxelize`, `bench_risc_voxel_path`,
`bench_sdf_ir`, `bench_sdf_ir_guard`, `bench_sdf_ir_render`: they measure Taichi kernels
and import Taichi. `bench_sdf_ir_wgsl` is the only WGSL one. Retire the rest, except
`bench_issue86_gpu_voxelize` and `bench_risc_voxel_path`, which are about the voxelizer
and may stay if the voxelizer does. *Verify* before deleting.

## Re-point group: done

Each suite was read for where it called Taichi's render path.

| Suite | Result |
|---|---|
| `refimage_srgb` T3 | renders through WGSL; the bound separates the decoded grey (0.346 of white 0.955) from an undecoded one (0.776) |
| `scene_undo` | pixel checks use a seeded `render_image` of a dark sphere: undo restores the original picture exactly, redo matches the mutated one |
| `scene_object_helpers` | the added box shows in the picture after `add_object` |
| `issue101_glass_see_through` | rewritten on WGSL: the red box shows through the glass slab and is gone without it; the same slab made opaque hides it. The Direct-tier and kernel-instance checks were Taichi-only and are gone |
| `issue26_slice_contour_gradient` | the Python tests stay. The smoke test runs the Show SDF overlay on WGSL (finite, in [0, 1], changes the picture). The source-text test of `render_overlays` goes with the kernel at step 4 |
| `fluid_sdf` H5 | WGSL `trace` gives the fluid's id (508 pixels) in place of `render_visibility` |
| `issue135_overhang_colour_bar` | test 2 checks the WGSL tint against `overhang_ramp` over a same-seed base (mean 0.02, 97% within 0.1). The ramp itself still comes from Taichi's `_overhang_tint`, which goes at step 4 with the overlay, so the ramp will need a NumPy source then |
| `issue130_plate_overhang`, `issue208_min_feature_check` | the Taichi overlay-kernel checks are dropped: `wgsl_printability` R1 and R3 make the same checks. The analyser, ramp and tab checks stay |
| `issue98_printability_controls` | P8 renders on WGSL: a printed sphere is tinted, an unprinted one is the base picture |
| `issue153_live_loading` | no Taichi render call (`loading.render` is the CPU boot screen). No change |
| `issue89_references_render` | R5 already renders through `frame_image` (WGSL by default). R4 (`Scene.ray_cast`) and R6 (a Taichi material probe) test Taichi evaluation, not its renderer. Left until step 4 decides whether `ray_cast` stays |

Still on Taichi's render modes, for step 4 and the `set_render_tier` shim: the `render_mode[None]` and
`set_render_tier` calls in `issue98_printability_controls` and `issue208_min_feature_check` (Build tab behaviour).

## Retire group: deleted

Rows marked *verify* above, settled:

- `Tests/test_sphere_tracer_lod.py`: WGSL does not use the 4 mm `BAKEABLE_MIN_PERIOD` rule (no match under `fluidform/ir`).
- `test_visibility_pass`: V4 did not pick after the camera moved. A check for it is added to `wgsl_viewer` V4.
- `test_issue143_direct_sdf_cache`: `wgsl_grid` W6 re-renders an edit made after the first frame.
- `test_issue67_relaxed_tracing` `last_d`: Taichi's mechanism. The WGSL equivalent is checked by its effect: M10 matches a brute-force march at the CSG cases.
- `test_thread_primitive_render` (unregistered): T1/T2 are the `thread_external` and `thread_internal` goldens; T3's Whitworth variant was the one case no IR test had, so `sdf_ir_nodes` gains a `Thread (Whitworth G1/4 BSP)` case.
- Benches: `bench_sdf_ir_guard` traces on the WGSL scene, so the list above was wrong about it. It stays, with `bench_sdf_ir_wgsl`, `bench_issue86_gpu_voxelize` and `bench_risc_voxel_path`.

Deleted suites: `renderer_mode_switching`, `renderer_regression`, `renderer_rt_convergence` (the `Tests/Renderer/` folder),
`raytrace_mode`, `render_modes_integration`, `render_quality_tiers`, `rt_quality`, `shading_pass`, `visibility_pass`,
`shading_compile_perf`, `sphere_tracer_lod`, `issue77_overlay_compile`, `issue67_relaxed_tracing`,
`issue127_132_march_overshoot`, `issue143_direct_sdf_cache`, `sdf_ir_render`, `thread_primitive_render`; and the benches
`bench_issue67_relaxed_tracing`, `bench_ray_bvh`, `bench_profile_renderer`, `bench_phase0_grid_dispatch`, `bench_sdf_ir`,
`bench_sdf_ir_render`.

Kept on purpose: `test_certified_bounds` (its Taichi-BVH half retires at step 4, with the `set_sdf_bounds` decision) and
`_compile_reference.py` (the model for gap 6). The "Controls window labels" check in `renderer_mode_switching` was a
source-text check of the Direct/Ray Traced tier labels and goes with the tiers. Docs that cite the deleted suites
(`Docs/SDF_IR.md`, `Docs/ROADMAP.md`, `Docs/archive/DIRECT_GLASS_PERFORMANCE.md`) are records of measurements made when those
suites existed; they are left as written.

## Suggested order

1. Done: gaps 1, 2, 4, 5, 7 (this branch). Decisions on the certificates and the feature list are in the plan.
2. Next: the thread goldens (gap 9), the `set_sdf_bounds` bake change (gap 8), then the WGSL compile
   budget (gap 6), which needs design.
3. Done (2026-11-13, branch `feature/wgsl-drop-taichi-refs`): the Taichi references in `wgsl_editor` E3, `wgsl_grid` W5,
   `wgsl_hdri` H2, `wgsl_path` P5, `wgsl_refs` R2/R3, `wgsl_viewer` V7, `wgsl_bake` B7, `wgsl_printability` R2,
   `sdf_ir_wgsl` W4, `sdf_ir_wgsl_scene` M5/M7/M9/M11-M14, `wgsl_field` F1/F6 (a NumPy reference from the field's raw
   samples, replacing `Scene.rendered_sdf`), and `renderer="taichi"` in the golden harness. Still open: `wgsl_headless`
   H1 / `wgsl_viewer` V6 test the Taichi backend switch (both go at step 4). Merged as PR 248.
4. Done (PR 249): the re-point group and the retire group, above. Step 4 (branch `feature/wgsl-step4`) also retired
   `ibl`, `ray_bvh`, `nee_mis`, `issue61_precompile_ir_dedup`, `direct_surface_normals`, the shadow half of
   `shadow_grid_fallback` (now `ray_cast`), the Taichi BVH half of `certified_bounds`, `issue89` R6, and the
   `wgsl_headless` H1 / `wgsl_viewer` V6 Taichi-backend checks. Open: gap 6 (the WGSL compile-time guard).
