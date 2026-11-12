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

## Status (2026-11-11)

Done:
- **Stage 1a:** `GeometryObject.evaluate()`.
- **Stage 2 (mostly):** `scene_sampling` for mesh export, printability, voxelizer and grid-edit sampling; `physics.loads.region_distance`; mesh import voxelisation (WGSL/NumPy, GPU distance transform); grid-edit operations (`grid_ops`: offset, shell, GPU jump-flood re-distancing with a SciPy fallback, booleans, filters). Deferred to stage 5: `spatial_hash`, `field`, `point_cloud` (Taichi fields read by Taichi render kernels).
- **Decisions:** wgpu; rendercanvas (glfw backend).
- **Stage 3 (started):** the WGSL path tracer (`WgslScene.path_trace`: jitter, diffuse GI, metal/glass scatter, RR, shadows, skylight) matches the Taichi goldens without bias on plain-solid scenes. The interactive loop is done: `PathSession` (GPU-resident accumulation, progressive stride passes, camera-move restart with any camera change, adaptive 8x8 tile skipping, per-tile primary-ray lists, a frame governor `budget_ms` that picks the moving-frame stride, a smooth stop transition that fades the last moving frame into the accumulation, `resize`).
- **Stage 4 (spike):** `Docs/plans/spikes/window_path.py` runs the session in the rendercanvas window on one shared wgpu device, with the real panel blended over it, orbit/wheel input and window resizing. The old 26 fps cap was rendercanvas's default `max_fps=30`. Metal, vsync off: 960x600 mixed scene 62 fps moving / 98 still; 1920x1080 over 64 objects 93-97 fps moving with a 14 ms budget, still refinement about 35-40 fps.
- **CI:** `Tests/ci_local.sh` runs `ci.yml`'s jobs (and optionally the minimum versions and `gpu-metal.yml`) locally, for when GitHub Actions is unavailable.

Done for stage 3 since: the baked-grid path (`baked_grid_wgsl.md`: `GridStore`, the grid in `WgslScene`, six WGSL-rendered grid goldens; Taichi's own grid render is off its analytic one, so those goldens are WGSL's). Then the editor's view (`wgsl_scene.Editor`: slice and build-volume cuts, the frame/floor/slice overlay, the picked object's tint). Then the HDRI, hit refinement and clearcoat. Then hidden objects and the reference objects' paints (Gizmo, RefImage). Remaining for stage 3: fluid metaballs (stage 5), then the temporal denoiser. The thin-occluder goldens (`warp_twist_shear`, `infill_gyroid`) differ because Taichi's coarse shadow march misses thin ribbons; they need regenerating at the flip, or the Taichi march matching. Not mirrored on purpose: MIS (off by default).

**Stage 4 and the window half of stage 6 (2026-11-12, release 0.2.0):** `fluidform/viewer.py`. A windowed `Scene` opens a rendercanvas/glfw window on the WGSL device by default (`backend=`, `FLUIDFORM_BACKEND`); `Camera.update` and the controls panel read it through GGUI's surface, the panel rasterises on wgpu (`WgpuOverlay`), `SceneSync` follows edits, Ctrl+click picks through a WGSL trace, wheel zoom and resizing work. Scenes with a field or a `direct_sdf` part fall back to the GGUI window; point clouds draw (re-read on `PointCloud.version`).

**Stage 5, fluids (same release):** `FluidSystem` simulates on NumPy (obstacles through the IR); its Taichi fields are a mirror (`taichi_mirror`) for the Taichi renderer. The WGSL window steps and draws fluids (`FluidSet`). Left on Taichi: the mirror itself, `spatial_hash` (the mirror's cell lists), and the step for an obstacle with a Taichi-only SDF.

**Headless (same release):** `Scene.render_image()` / `save_image()` path-trace through WGSL where it can draw the scene, and every golden is a WGSL render. Scenes are still built on Taichi (fields, grid edits), and some suites still test Taichi's render kernels directly.

**`direct_sdf` parts in the WGSL renderer (after 0.2.0):** `ir/bake.py` swaps each Native leaf for a `GridSDF` of its field, sampled once by Taichi at the vertices of a grid over the leaf's box (its bounds, else the object's grid/bounds attributes), tightened to the surface by a coarse pass, 8M samples by default; outside the box it is the box distance plus the smallest face sample, still a lower bound. The window and `render_image` use it. All 13 `direct_sdf` examples render this way, with cells of 0.28-0.45 units on the largest (rocket engine, CPU cooler). It is an approximation to a cell: porting a class to IR (`Docs/DIRECT_SDF_TO_IR.md`) still gives the exact field.

**Next:** `after_0.2.0.md` is the detailed plan from here (it supersedes the list below, and adds the printability overlays the WGSL window still lacks).

Still on Taichi, in the order to remove it:
**Fields (after 0.2.0):** `FieldThickness` / `FieldBlend` nodes for field-driven lattices, the scene's field injected while its influence is on (`ir/scene_field.py`), the Field tab followed live, Show Volumetric in the editor overlay. With that, every example scene opens the WGSL window; the Taichi window remains only for a `direct_sdf` part with no box. (Taichi's own path tracer drew a field-driven lattice inside CSG without the field, through its IR entries; WGSL follows `rendered_sdf`.)

1. **Taichi's render kernels.** Point the `CaseStudies` render scripts at `render_image`, move the suites that test Taichi's render kernels onto WGSL or retire them, then drop those kernels (deferred pipeline, RT path tracer, BVH uploads, G-buffer, tonemap) from `scene_renderer.py`.
2. **Stage 1b:** the `.SDF` closures' remaining Taichi-scope callers (fluid obstacle collision, the grid bake, tests), then the closures themselves. User `direct_sdf` classes need porting to IR nodes.
3. **Stage 5, the rest:** `field`, `point_cloud`'s storage (still Taichi fields, read back on each change), `spatial_hash` and the grid storage (`sdf_grid`).
4. **Scene state off Taichi fields.** Lights, slices, skylight, HDRI and the uniforms are Taichi fields that the window reads back (2-15 ms each on Metal); keep them as Python state once nothing Taichi reads them.
5. Remove `taichi_lower.py`, `ti.init`, `controls/canvas.py`'s Taichi raster and the `taichi` dependency. Also removes the macOS "GLFW class implemented in both" warning (Taichi's wheel bundles GLFW).

Open: HiDPI renders at the logical size and stretches (pixel ratio 2 shows it); after a resize the picture restarts from coarse passes; the panel's UI scale is fixed at the first window height. One Taichi Metal kernel launch in `Scene.__init__` hung once (waitUntilCompleted) while another process held the GPU at 100%; not reproduced. The NumPy re-distancing fallback (used without wgpu, as on the hosted runners) differs from the GPU jump flood by up to about 0.07 and is about 2.4x slower in the grid-edit example.
