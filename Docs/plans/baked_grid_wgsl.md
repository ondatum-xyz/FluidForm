# The baked-grid path on WGSL: design note (2026-11-11)

Stage 3 of `taichi_removal.md`. What the WGSL renderer needs to draw what Taichi draws from the scene's baked SDF grid (grid-edited scenes, `sdf_cache=True`, objects with no IR form). Line numbers are as of `144de38`.

Progress: step 1 done, `GridStore` (`fluidform/grid_store.py`, `Scene.grid_store`) and the WGSL sampler `wgsl_scene.SCENE_GRID_FN`, tested in `Tests/test_grid_store.py`. As built, the Taichi field is written through on every edit rather than filled lazily: the Taichi render kernels still read it every frame. Step 2 done: the grid as object `len(trees)` of `WgslScene` (`grid=`, `grid_store=`, `grid_store.scene_grid`), both cache modes, the owner query over the objects' own tree, grid normals, explicit device limits; `Tests/test_wgsl_grid.py`. As built: outside its box the grid object is the box distance plus a voxel (Taichi's + 0.1 overshoots a surface near the face from a ray stepped to the box's entry). Step 3 done: six grid goldens (`grid_offset_box`, `grid_shell_cut`, `grid_fillet_plate`, `grid_bool_two_material`, `sdf_cache_composite`, `grid_analytic_layer`), `SceneSpec.edit`/`sdf_cache`, `from_scene.wgsl_inputs`. Their goldens are WGSL renders (`SceneSpec.renderer = "wgsl"`, 128 spp, seed 0), not Taichi's: Taichi's grid render is off its own analytic render of the same geometry (a cached, unedited composite is MAE 0.030 off `composite_three`: pale metal, grain, stripes), and fixing Taichi was ruled out. `test_wgsl_path` anchors them: the WGSL `sdf_cache_composite` against Taichi's `composite_three` golden (MAE 0.0051, signed +6e-4). The preview also found a WGSL bug, fixed: the path tracer's `|d|` march stepped through a grid solid when a step overshot (a sign change is now a hit).

## 1. How Taichi does it today

**Storage.**
- `sdf_grid` is a dense `ti.field(f32, (256,256,256))`, 64 MiB (`scene_renderer.py:1638-1641`). `sdf_scratch` is a second field of the same size.
- The bounds `grid_bounds_min/max/size` are 0-d `Vector` fields (`:1561-1563`).
- `use_sdf_cache` and `has_analytic_layer` are 0-d `i32` fields (`:1610`, `:1631`). `_sdf_cache_pref` is the persistent Python preference (`:1617`).
- `sync_objects_to_gpu` re-derives `use_sdf_cache` from it (`:2823`) and sets `has_analytic_layer` from `has_analytic_objects` (`:2811`, `:2420-2426`).

**Bake.**
- `_bake_dense_pass` (`:1712-1724`) runs `scene_sdf_with_id_bvh(pos, 0, 0)` at each node `gmin + ijk/(res-1)*size`. That covers every object in the BVH, the non-bakeable ones included, at their bake-time state.
- `bake_sdf_grid` (`:1726-1740`) runs with `_ir_guard_on=False`, so the grid holds the raw, unguarded distance. The offset and fillet maths rely on that.
- `_update_grid_bounds` (`:1742-1794`) sets the box to the BVH root AABB, plus 2 voxels, plus `pad`, clamped to the build volume widened by `room`.
- `_ensure_grid_clean` (`:1796-1811`) bakes only when `_grid_dirty and use_sdf_cache`.
- Every `sync_objects_to_gpu` sets `_grid_dirty` (`:2489`). Any object edit therefore rebakes and drops the grid edits (`_grid_edits`, `:1624`).

**Edits.**
- `_require_grid` (`:2035-2064`) forces the cache preference on, refits the box with growth room and bakes.
- `_grid_edit` (`:2086-2088`) round-trips `sdf_grid.to_numpy()` through `grid_ops.*` and back with `from_numpy`.
- Booleans read `other.sdf_grid.to_numpy()` (`:2232`).
- `_grid_cover` and `_grid_resample` (`:2194-2223`) rewrite the bounds fields.

**Sampling** (`sample_sdf_grid`, `:1975-2024`).
- Inside the closed box (`<=` at both ends) it samples on vertices, not cell centres: `grid_pos = (p-gmin)/size*(res-1)`.
- The weights are smoothstep-trilinear, `frac*frac*(3-2*frac)` (`:1997`).
- `_safe_grid_fetch` (`:1964-1973`) returns 100.0 for an index out of range.
- Outside the box it returns `length(max(|p-c|-e,0)) + 0.1` (`:2018-2023`).
- The NumPy twin is `scene_sampling.grid_values` (`scene_sampling.py:37-70`), already a faithful oracle.
- `MeshObject.SDF` (`mesh_object.py:629-678`) differs: plain trilinear, `clamp(base, 0, res-2)`, and `+ padding_min`. That is `GridSDF` mode 2.

**Grid versus analytic.** The same rule holds in every march loop: `render_visibility` (`:6744-6752`), `_trace_primary_hit` (`:6486-6524`), `_ray_cast_kernel` (`:2326-2337`) and `rendered_sdf` (`:8157-8171`).
- **Cache on, `has_analytic==0`:** the march reads the grid only.
- **Cache on, `has_analytic==1`:** the march takes `min(grid, scene_sdf_with_id_bvh over ALL objects)`. The analytic layer includes the bakeable objects too, so the unedited originals override the grid edits. This is why `scene_sampling.py:87` returns None for such scenes.
- **Cache off:** analytic only.

**Hit owner, normal, material.**
- **Owner:** a grid-only hit has `last_obj_id == -1`. One extra loop trip (`resolving=1`, `:6484-6534`, `:6551-6554`) runs a point query (`RAY_BVH_POINT_QUERY`) over the analytic BVH, and the nearest object by its own SDF owns the hit. A grid surface can lie outside every object's box (#143).
- **Normal:** grid hits use 6 grid taps, central differences, with `tap = max(size/(res-1))`, about one voxel (`:6404-6423`, `:6544`, `:6576`). Analytic hits use 3 forward taps at 0.0005.
- **Material:** `obj_buffer[owner].material` (`get_object_material`, `:5701-5726`). For type 33, a `ti.static` unroll calls `grid_objects[gi].get_material(p)` only for objects that override it (Gizmo).

**type_id 33.**
- `_is_grid_backed` (`:63-121`) is true for 6 class names, `direct_sdf`, `_ir_rerouted` objects and closure-wrapped `SDF` (not CSG).
- `sync_objects_to_gpu` assigns `a_type_id=33` with `params.x` as an index into `grid_objects` (`:2684-2688`).
- `evaluate_primitive` (`:5552-5600`) either runs a live IR group (`_ir_groups`) or calls the object's own `.SDF(p)`.
- `_collect_grid_objects` (`:297-332`) warns past 32 objects. The Metal tree cap is at `:342-346`.

## 2. How WgslScene handles grids today

**Per-object IR grids.**
- `n.GridSDF` (`ir/nodes.py:244-262`) has modes 0, 1 and 2. Its placement is PARAMs `gmin, gscale, gmax, margin`.
- `pack_grids` (`wgsl_emit.py:469-499`) appends each grid's samples, once each, to the tail of `P` after the param slots.
- The emitted code (`wgsl_emit.py:708-737`) reads them through `ir_trilinear`/`ir_grid_at` (`:29-37`), with plain linear weights.
- `MeshObject` already maps to mode 2 (`from_objects.py:155-162`). `Polyhedron`, `Spline`, `Sweep`, `LineSegments` and `RevolutionSolid` map to `GridSDF` via `_grid_node`.
- `test_sdf_ir_wgsl_scene.py::test_grid_nodes` covers them. So meshes and the grid-backed primitives already render. The gaps are the scene-level grid and `Native` objects.

**Why that machinery can't hold the scene grid as is.**
1. **Sampling differs:** linear weights instead of smoothstep, `+margin` outside instead of `+0.1`, and no 100.0 out-of-range fetch. `GridSDF` is also a per-object tree node, not a scene-level grid.
2. **Re-upload cost:** 64 MiB in `P` is bad. `WgslScene._upload` (`wgsl_run.py:213-218`) recreates `b_params`, `b_obj`, `b_nodes` and `b_unb` from NumPy on every `set_tree` or `refresh`, so every parameter drag would re-upload the grid.

**Device limits.**
- `_get_device` (`wgsl_run.py:38-45`) calls `request_device_sync()` without asking for limits. On the M4 (wgpu 0.31) the device reports 31 storage buffers per stage, a binding size of about 4 GiB and a buffer size of about 20 GB, so 64 MiB fits easily here.
- 64 MiB is still within the WebGPU spec's default binding size (128 MiB), but 8 storage buffers per stage is the spec default.
- The path kernel already binds 9 (P, OBJ, NODES, UNB, C, ACC, MAT, M2, TL; `wgsl_run.py:598-601`). The comment at `wgsl_scene.py:317` is stale.
- A GRID buffer makes 10 in the path kernel. `trace` binds 7, so the grid takes it to 8.

## 3. Proposed design

**Data ownership.**
- **`GridStore` on `Scene`:** holds
  - a C-order `np.float32 (256,256,256)` array, the source of truth;
  - `lo`, `hi` in float32, matching the field's precision;
  - a `version` counter that bumps on bake, edit or resample;
  - an optional cached `wgpu.Buffer`.
- **`sdf_grid`:** stays as a compatibility property for the Taichi kernels that still read it (until stage 5). It is filled lazily with `from_numpy` only when one of them runs.
- **Edits:** `_grid_edit` becomes `store.array = fn(store.array)`, which drops the 64 MiB `to_numpy`/`from_numpy` pair.
- **Readers:** booleans, `edge_inside_count`, `scene_sampling.grid_values`, the voxelizer and marching cubes read `store.array`. `grid_bounds()` reads the store.
- **Bake:** keep Taichi's `_bake_dense_pass` for now, then copy into the store with one `to_numpy`.
  - A WGSL bake for scenes that need no Taichi would be a new raw-min kernel: the unguarded `eval_obj_raw`, an exact min over all objects.
  - It can't be `WgslScene.evaluate`, whose box-distance pruning reports 0 inside overlapping solids (comment at `scene_sampling.py:105-107`).

**GPU residency.**
- **Buffer:** one persistent storage buffer `GRID` (`array<f32>`, 256³) at the next free binding, declared only in pipelines of scenes that have a grid.
- **Upload:** `queue.write_buffer` runs only when `store.version` changes, so it costs 64 MiB per edit, never per frame.
- **Grid params:** the grid's box and normal tap go in a small param slot, so `_upload` stays cheap and edits never touch `P`.
- **Device limits:** request them explicitly in `_get_device`.
- **Later:** let `grid_ops._redistance_wgsl` (`grid_ops.py:262`) take and return the resident buffer; today a fillet makes 3 redistance round trips. Merge buffers (UNB into NODES, say) if the binding count becomes a problem.

**WGSL sampling.** A `sample_scene_grid(p)` that mirrors `sample_sdf_grid` exactly:
- the inclusive test `p>=gmin && p<=gmax`;
- `gp=(p-gmin)/size*255`;
- `base=floor`, smoothstep weights `f=f*f*(3-2f)`;
- `fetch(i)` returning 100.0 for any index outside `[0,256)`;
- the 8 corners mixed in x, then y, then z;
- outside the box, `length(max(abs(p-c)-e,0)) + 0.1`.

**Leaf and BVH integration.**
- **Grid leaf:** a pseudo-object appended to `SceneLayout`. It is a reserved group whose `eval_obj` case is `sample_scene_grid`, with AABB `[lo,hi]`. Ray-aware culling works unchanged: the entry distance is a valid bound, and outside the box Taichi's value is only a marching aid.
- **Modes:** Taichi's three modes become an OBJ-table flag.
  - **Cache off:** no grid leaf.
  - **Cache on, no analytic layer:** the grid leaf only. The real leaves stay in the BVH flagged "resolve-only"; the tile and ray list builders skip them and `scene_field` ignores them while marching.
  - **Cache on with an analytic layer:** the grid leaf plus all real leaves.

**Hit owner and material.**
- **Owner:** a hit on the grid leaf runs one `resolve_owner(p)`, a point query over the real leaves that skips the grid leaf. It mirrors Taichi's `RAY_BVH_POINT_QUERY` trip.
- **Compile size:** implement it as a runtime flag on `scene_field`, not as a second walk. Taichi showed that two textual call sites double the compile cost (`:6424-6434`).
- **Material:** the material rows are then the owner's `MAT` rows. Per-point `get_material` (Gizmo) is out of scope.

**Normals.** `surface_normal` (`wgsl_scene.py:737`) uses `h=0.001` against `eval_obj_raw(owner, ...)`. Grid hits need central differences on the grid sampler with `h = max(size)/255`, as at `:6414-6423`. The tap goes in `OBJ[i].w` as f32 bits.

**Edit triggers.**
- `store.version` bumps from `_ensure_grid_clean`, `_grid_edit`, `_grid_cover` and `_grid_resample`.
- A change in the box, the flags or `has_analytic` goes through `WgslScene.set_grid(store)`. It rewrites the pseudo-object's AABB and rebuilds the BVH, without a recompile.
- Turning the cache on or off is a structural bit and recompiles once, like Taichi's `grid_on` (`:6493-6498`).

**What becomes renderable.**
- **Grid-edited scenes:** offset, shell, fillet, smoothen, booleans and filters.
- **`sdf_cache=True` scenes** (#59).
- **Mixed scenes:** a mesh or a fluid together with grid edits.
- **Objects with no IR form:** `Native`, `direct_sdf` and closure objects render once Taichi has baked them; `SceneLayout` raises `NotImplementedError` for them today (`wgsl_scene.py:121-124`). This is transitional.
- Meshes and the grid-backed primitives already render without any of this.

## 4. Parity test plan

**Existing tests that exercise grids.** All run on Taichi and none compares WGSL:
- grid edits: `test_grid_ops.py`, `test_issue139_grid_bool_align.py`, `test_issue140_fillet_smoothen.py`, `test_issue174_grid_plate.py`, `test_issue99_grid_edit_export.py`;
- `test_issue143_direct_sdf_cache.py` (cache on vs off; `offset(2.0)` draws a grown box);
- the cache: `test_shadow_grid_fallback.py`, `test_issue59_sdf_cache_sah.py`;
- `test_scene_sampling.py` (`grid_values`, `test_grid_edits`) and `test_issue86_mesh_import_sdf.py`;
- `test_sdf_ir_wgsl_scene.py::test_grid_nodes` (per-object `GridSDF`).

No golden exercises the baked grid: `mesh_bunny` (`goldens/scenes.py:277`) renders with the cache off, and `test_wgsl_path.py::test_goldens` (`:110-147`) uses 10 plain scenes.

**New tests.**
1. **Sampler:** `sample_scene_grid` vs `scene_sampling.grid_values` at random points inside, outside, on the box faces and near `gmax` (index 256 gives 100.0). Bit-level, or 1e-6.
2. **`GridStore` vs the old field:** after `offset`, `shell`, `fillet` and `bool_*`, `store.array` equals the old `sdf_grid.to_numpy()`.
3. **Goldens with the cache on:** `grid_offset_box`, `grid_shell_sphere`, `grid_fillet_plate`, `grid_bool_subtract`, `sdf_cache_composite`, and `grid_plus_mesh` (analytic layer on). Append them last, so earlier scenes keep their random-stream positions.
4. **Path trace:** the WGSL path trace vs Taichi RT with per-scene MAE tolerances, as in `test_wgsl_path`. Include a sharp-edged box, which exercises the smoothstep weights.
5. **Owner resolution:** a shelled box whose hit surface lies outside the original object's box (check the material colour), and a two-material scene with a boolean surface between two objects.
6. **Normals:** central-difference normals vs Taichi's `_ray_cast_kernel` normal.
7. **Mode matrix:** analytic layer on and off, cache on and off: `rendered_sdf` against the WGSL scene field.
8. **No recompile on edit:** pipeline cache keys are unchanged after `offset` and after `sync_objects_to_gpu`.
9. **Device limits:** an explicit limits assertion, and a fallback when the binding size is below 64 MiB (`res=128`).

## 5. Risks and open questions, ranked

1. **Owner resolution semantics.** The material comes from the nearest real object by its own analytic SDF, so a boolean edit can give a surface the wrong object's material. This is Taichi's behaviour, to be matched. It costs a second BVH query per grid hit on every path-tracer bounce: measure it, and mind the compile size.
2. **The analytic layer's min-with-all-objects rule.** Any non-bakeable object present lets the unedited originals override the grid edits (`:2331`, `:6511`). Arguably a bug. Decided (2026-11-11): reproduce it on WGSL for parity; a fix, if any, comes later on both sides at once.
3. **Bake parity.** The grid must be the unguarded min (`_ir_guard_on=False`, `:1736`), and `WgslScene.evaluate`'s pruning isn't exact inside overlapping solids. `Native` objects keep a Taichi bake, so they keep the Taichi dependency.
4. **Buffer count.** The path kernel already binds 9 storage buffers, over the spec default of 8, and the grid adds a 10th. This only works because `request_device_sync()` hands out the adapter's limits (31 on the M4). Other adapters need explicit limits or merged buffers. A grid larger than 256³ would also pass the 128 MiB default binding size.
5. **Re-upload cost.** About 64 MiB per edit, 3 round trips for fillet and smoothen: fine at edit time. But `sync_objects_to_gpu` sets `_grid_dirty` on every object change and rebakes. Dragging an object in an `sdf_cache` scene would rebake and re-upload every frame. Taichi rebakes too, but check how it behaves.
6. **Per-point materials.** `get_material` (Gizmo, `_grid_objects_have_custom_material`) has no WGSL form, because the `MAT` table is per object.
7. **`sdf_grid` compatibility.** The Taichi kernels still reading it (voxelizer, marching cubes) would pay a 64 MiB `from_numpy` whenever one runs after an edit.
8. **Precision.** The grid box is f32 on the GPU, while `grid_values` computes in float64. Positions near the box faces can flip inside/outside, so tolerances must allow for it.
