# Leaving Taichi: staged plan (2026-11-09)

Starting point: every library operator and object is an IR tree (`fluidform/ir/`), with NumPy, Taichi, WGSL and Slang backends. The WGSL/Slang scene tracer already does BVH, leaf lists, relaxed tracing, shading, hard shadows and glass without Taichi. This plan lists what still needs Taichi and the order to remove it.

## Where Taichi is still used (`@ti.kernel`/`@ti.func` counts)

| module | kernels/funcs | role |
|---|---|---|
| `scene_renderer.py` | 144 | deferred pipeline, RT path tracer, BVH uploads, G-buffer, tonemap, display |
| `geometry_object.py` | 52 | `.SDF` closures (the `FLUIDFORM_IR=0` path), grid bakes |
| `evolving_section.py` | 33 | section tables, `local_sdf` |
| `primitives.py` | 30 | per-primitive `.SDF` (IR nodes already reimplement them) |
| `infills.py` | 22 | TPMS `.SDF` (IR nodes exist) |
| `references.py`, `fractal_manifold.py`, `poly_hex_grid.py` | 25 | IR-covered except hex grid |
| `mesh_object.py`, `voxelizer.py`, `marching_cubes.py`, `printability.py` | 11 | voxel/mesh pipelines, no IR form |
| `fluid_system.py`, `spatial_hash.py`, `field.py`, `point_cloud.py` | 29 | simulation + point fields |
| `controls/canvas.py` | 4 | panel raster/present via Taichi GGUI `set_image` |
| `physics/loads.py` | 1 | FEA loads |

## Stages

1. **Evaluation off Taichi.** `.SDF` is a `@ti.func`, called inside Taichi kernels, so it can't be re-pointed at the IR in place. Step 1a (done): `GeometryObject.evaluate(points, backend="numpy"|"wgsl")` samples any non-Native object through the IR, tested against `.SDF`. Step 1b: move the remaining Taichi-scope consumers of `.SDF` onto the IR or off Taichi: `fluid_system.py` obstacle collision (6 calls), `scene_renderer.py` grid bakes and the type_id=33 grid dispatch (a few calls), and the tests that call `.SDF` directly (10 files). Only then can the closures in `primitives.py`, `infills.py` and `geometry_object.py` be deleted. User `direct_sdf` classes stay Taichi-only until ported (`Docs/DIRECT_SDF_TO_IR.md`).
2. **Utility kernels.** Port voxelizer, marching cubes, printability, `mesh_object` voxelisation, `spatial_hash`, `field`, `point_cloud` and `physics/loads` to NumPy/SciPy (small grids) or WGSL compute via `wgsl_run`. Independent of each other, so they can land one at a time. Gate: parity with the Taichi version on the existing tests; timing within 2x on the 256³ cases.
3. **Renderer parity.** Close the documented gaps in `wgsl_scene`: diffuse GI, pixel jitter, the grid-backed (baked) objects path, fluid metaballs, HDRI environment, slice plane, build-volume overlay, selection/outline buffer. Gate: `Tests/test_goldens.py` passes on the new backend within the current tolerance, and the scene benchmarks are no slower on Metal.
4. **Presentation and controls.** Taichi GGUI is the window, camera input and image-present path (`controls/canvas.py`, `window.py`, camera). Pick a replacement and re-point the custom-drawn panel's DrawList raster. Gate: the panel stays bit-identical outside its own region.
5. **Fluids.** `FluidSystem` simulation and metaball rendering need a compute port. Last, as it is the least IR-shaped.
6. **Flip the default, then delete.** Make the WGSL renderer the default `Scene` backend, keep Taichi behind a flag for one release, then remove `taichi_lower.py`, the `ti.init` path and the `taichi` dependency.

## Decisions needed before stages 3 and 4

- **Compute/graphics target:** wgpu (WGSL, cross-platform, already runs the scene tracer) vs Slang (a translation of the WGSL, run on Metal only so far). Recommendation: wgpu as the product backend, Slang kept as an export path.
- **Windowing:** glfw + wgpu surface vs `rendercanvas`. Needs a spike for the panel's input events (GGUI has no wheel events, so this may be a gain).
- **CPU-only CI:** Taichi's CPU arch serves headless CI today. wgpu needs a software adapter on CI, or the NumPy path for tests.

## Status (2026-11-09)

Done: `GeometryObject.evaluate()` (1a); `scene_sampling` for mesh export, printability, voxelizer and grid-edit sampling; `physics.loads.region_distance`; mesh import voxelisation (WGSL/NumPy, GPU distance transform); the panel composite verified bit-exact on lavapipe and within 1 level on Metal; a rendercanvas/glfw window spike (`Docs/plans/spikes/window_spike.py`). Decisions: wgpu; rendercanvas (glfw backend) recommended. Deferred: fluids, `field`, `point_cloud` (Taichi fields read by Taichi render kernels, part of stage 5 with renderer parity). Grid-edit operations (`grid_ops`: offset, shell, GPU jump-flood redistance, booleans, filters) done. Still on Taichi: the grid storage itself (`sdf_grid`, read by the render kernels) and `sdf_scratch`. Stage 3 started: the WGSL path tracer (`WgslScene.path_trace`: jitter, diffuse GI, metal/glass scatter, RR, shadows, skylight) matches the Taichi goldens without bias on plain-solid scenes. Remaining for parity: the baked-grid path, fluid metaballs, HDRI, slice plane, build-volume overlay, selection buffer, hit refinement, clearcoat, per-tile primary lists, then the temporal denoiser. `Docs/plans/spikes/window_path.py` shows the session in the rendercanvas window (one shared wgpu device, the fragment shader reads `PathSession.display` in place, the real panel blended over it, orbit restarts and refines, the Exposure slider edits the skylight): per frame the session costs 1.7 ms and the Taichi panel raster plus upload 4.6 ms at 960x600; the window itself ran at 26 fps in both spikes (the original stand-in scene too), so that cap is the window loop, not the renderer, and is unexplained. The interactive loop itself (`PathSession`: progressive passes, camera-move restart, adaptive tiles) is done. Fluids follow.

## Suggested first step

Stage 1: route array calls of `Primitive.SDF`/`Infill.SDF`/operators through the IR evaluators behind a flag, and run the equivalence suites with the Taichi closures disabled. No rendering risk, and it shows how much of the 52+30+22 closures is dead weight.
