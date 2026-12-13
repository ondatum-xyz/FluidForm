# Consumer map: who reads the formula, who reads a grid

Read-only study, question 1. Line numbers are from the integration worktree
(`.claude/worktrees/next-steps-integ`, origin/main 43ab1ae + open perf PRs #345-#351 merged locally).
Paths are relative to `fluidform/` unless they start with `Docs/`, `Tests/`, `Examples/` or `wiki/`.

**How this was gathered, and its gaps.** Files were read directly. The machine's disk filled part-way
through (ENOSPC on the temp volume), so the shell was unavailable for much of the run:

- No probes were run; nothing here is measured, only read.
- I did not diff the integration worktree against pure origin/main. Which behaviour comes from an unmerged
  PR is **inferred** from the merge log and the changelog's Unreleased section: threaded NumPy sampling
  (`cpu_parallel.map_rows` in `scene_sampling.py:120-131`), the STL writer and `process=False`
  (`marching_cubes.py:85-137`), simplify's 1% stop (`mesh_simplify.py:43-65`), GPU work buffers
  (`ir/wgsl_run.py:189+`), FEA multigrid coarse solve, heat-exchanger island relief.
- `Examples/Features/` and `Examples/Basic/` were not read. `Examples/Advanced/` (six files), ROADMAP
  phases and changelog text come from a helper agent that read them with line numbers; I did not re-check
  those quotes.
- "Inferred" is marked where I reasoned rather than read.

Conventions common to every producer: negative inside, float32 values, C order with index (i, j, k) = (x, y, z), Y up.

---

## 1. Consumer map

"Formula" = evaluates the IR at points (NumPy `ir/numpy_eval.py` or WGSL `ir/wgsl_run.py`).
"Grid" = reads an array sampled earlier. "Own sample" = takes a private sample that nothing else reuses.

### 1.1 The three sampling entry points

| Function | What it does | Ref |
|---|---|---|
| `scene_sampling.sample_grid(scene, origin, step, shape, backend, with_ids, rendered, only)` | Union of the scene's objects on `origin + ijk*step`, float32. `rendered=True` and grid edits pending: `min(objects, baked grid lookup)`, or the grid lookup alone when there are no non-bakeable objects | `scene_sampling.py:180-227` |
| `scene_sampling.sample_points(scene, points, ...)` | Same union at arbitrary points | `scene_sampling.py:171-177` |
| `GeometryObject.evaluate(points, backend)` | One object's tree at points (NumPy threaded, or WGSL) | `geometry_object.py:331-345` |

Everything below goes through one of these, or bypasses them with its own `meshgrid` + per-object evaluate (marked **bypass**).

### 1.2 Meshing and export

| Consumer | Reads | Function | Points / resolution | Shares? | Ref |
|---|---|---|---|---|---|
| `MarchingCubes.mesh_scene` | Formula (grid lookup when grid edits pending) | `sample_grid(..., rendered=True)` via `_mesh_fields` | Vertex samples, cubic cells, `resolution` (default 128) along the longest axis or `voxel` mm; box = scene AABB clipped to build volume + 5% (the baked grid's box with grid edits) | Own sample; discarded after meshing | `marching_cubes.py:27-76, 334-347` |
| Block meshing (> 256 cells on an axis) | Formula | `_mesh_fields`: one coarse pass at `step*128`, then each 128-cell block sampled separately | Blocks are `hi-lo+1` samples, so each seam plane is sampled by both neighbours | Own; per block | `marching_cubes.py:148-151, 207-249` |
| Multi-material STL / 3MF | Formula | `_group_sampler`: one `sample_grid(only=group)` per colour group, plus one `rendered=True` pass when grid edits are pending | Same grid as above, once per group | Groups share origin/step/shape but not values | `marching_cubes.py:305-322, 403-523` |
| `mesh_simplify.simplify` | **Sampled grid** (not the formula) | `distance=_trilinear(grid, origin, step)`: plain trilinear lookup, clamped to the grid, of the same array the mesh was cut from | 5 probe sets per candidate collapse: new vertex, centroid and 3 edge midpoints of each changed triangle | Shares the export's array (per block) | `marching_cubes.py:154-181, 242-245`; `mesh_simplify.py:222-229` |
| STL writer | Mesh only | `_write_stl` | n/a | n/a | `marching_cubes.py:114-145` |
| 3MF `threemf.write_3mf(path, parts, z_up, name)` | Meshes only; no evaluation | | | | `threemf.py:96` |
| STEP analytic `write_scene_step(objects, path, ...)` | Object attributes only (no sampling) | | | | `step_writer.py:550` |
| STEP tessellated `write_mesh_step(mesh, ...)` | Mesh from `MarchingCubes.mesh_scene` | `Scene._export_step` | As `mesh_scene` | Own sample per call | `scene_renderer.py:1880-1934`; `step_writer.py:950` |
| STEP mixed `write_mixed_step(objects, mesh, ...)` | Exact objects + a `mesh_scene` of the rest (exact ones switched off, two scene syncs) | `_export_step_mixed` | As `mesh_scene` | Own | `scene_renderer.py:1936-1949`; `step_writer.py:977` |
| `Scene.freeze_fluid` | Formula, **bypass** | own `np.linspace` grid + `fluid_system.evaluate` | `resolution`^3 vertex samples over particle bounds | Own | `scene_renderer.py:1696-1787` |
| `build_record.rebuild` | Re-runs the export | `_export_files` | As recorded | Own (a full resample) | `build_record.py:249-281` |

### 1.3 Printability, metrics, production

| Consumer | Reads | Function | Points / resolution | Shares? | Ref |
|---|---|---|---|---|---|
| `PrintabilityAnalyser.analyse` (overhangs) | Formula | `_sample_sdf` -> `sample_grid` (no `rendered`, so grid edits are ignored) | **Fixed 64^3**, cell centres, over the whole build volume, non-cubic cells | Own; resampled on every `analyse()` call | `printability.py:148, 163-168, 208-214, 279-316` |
| `optimize_orientation` | Grid (its own) | samples once, then `_report` per direction on the cached normals | 200 directions on one 64^3 sample | Shares within the search only | `printability.py:389-453` |
| `support_pillars` | Grid (its own state from the last `analyse`) | | | | `printability.py:455+` (body not read) |
| `FeatureSizeChecker.check` | Formula via `SceneVoxelizer` | `vox.voxelize()` then `check_grid(solid, gmin, cell)` | N^3 cell centres, N auto = 3 voxels per min feature, 64..256; build-volume box + 5% | Own. `check_grid` accepts a pre-made boolean grid | `printability.py:726-801` |
| `Scene.check_min_feature` | as above, inside `printed_only()` | | | Report mask is then shown by the renderer (`FeatureMask`) | `scene_renderer.py:2585-2611` |
| Viewport overhang tint | Formula on the GPU (hit normal vs build direction in the shader) | `wgsl_scene.Printability` | per pixel | n/a | `ir/wgsl_scene.py:245-262` |
| `SceneVoxelizer.voxelize` | Formula (`rendered=True` when grid edits pending) | `sample_grid(..., with_ids=True)` | N^3 (default 128) cell centres, build volume (or scene AABB) + 5%, non-cubic cells; keeps only `solid`, `obj_ids`, `colors` - **the distances are thrown away** | Own | `voxelizer.py:59-130` |
| `lattice_metrics.analyse_lattice` | Formula (scene: `sample_grid(rendered=True)`; object: **bypass** meshgrid + `target.evaluate`) | `_region_and_sdf` | Cell centres, cubic, `resolution` (128) along the region's longest axis, plus a margin pad (20% default); then EDT local thickness, labelling, and skimage marching cubes on the same array | Own; one array feeds porosity, sizes, area, connectivity | `lattice_metrics.py:258-296, 299-399` |
| `production.check_production` | Formula, **bypass** | `_check_tree` -> `_evaluate(tree, pts)` | n^3 vertex samples (32..160) on a cube **rotated into the finish's build frame**, cell = min limit / 3 | Own; `keep=True` leaves it on `report._state` for the optimiser | `production.py:226-234, 271-320` |
| `optimise_for_production` | Formula | `_check_tree` once per candidate orientation at 64, once at full, once more per repair pass | as above | Each call resamples | `production.py:588-660` (lines 630, 637, 652) |
| `finishes.py`, `textures.py` | Not consumers: they wrap the tree in `Finish` / `Displace` IR nodes; no sampling | | | | `finishes.py` (docstring 27-29) |

### 1.4 Physics

| Consumer | Reads | Function | Points / resolution | Shares? | Ref |
|---|---|---|---|---|---|
| `fea.voxelise(parts, resolution, cell, padding)` | Formula, **bypass** (per object, not `scene_sampling`; grid edits never seen) | `_distance(obj, pts)`: WGSL point evaluation (points uploaded) or NumPy in 1M chunks | Cell centres, cubic, 96 along the longest side of the parts' IR bounds | Own. Returns `VoxelGrid(solid, origin, cell)` + owner; distances discarded | `fea.py:541-584` |
| `fea.analyse` / `prepare_analysis` / `solve` | Grid (`VoxelGrid`) | | | `solve(grid, loads, material)` takes the grid | `fea.py:443, 587-636` |
| `VoxelGrid.from_voxelizer(vox)` | Grid: reuses a `SceneVoxelizer` result | | | The only cross-module reuse of a sample in the library | `loads.py:103-126` |
| `LoadCase.rasterise(grid)` | Grid for the solid; **formula** for each load/support region at boundary-face centres | `region_distance` -> `region.evaluate` | faces of the voxel grid | per region | `loads.py:131-141, 295-377` |
| `topology.optimise_topology` | `voxelise(space)` once (48), then all work on the grid; `keep`/`avoid` regions by formula at centres | | | Own | `topology.py:462-472, 534-545` |
| `TopologyResult.distance / to_object` | Grid -> new grid: density refined (Catmull-Rom), EDT, Gaussian -> `GridSDF` mode 2 | | up to 4x refine, <= ~16M samples | Result re-enters the system as a formula leaf | `topology.py:359-410, 427-455` |
| `lattice.grade_lattice` | `voxelise(part)` then `_distance(part, grid.centres())` **at the same points** for the skin | | | See redundancy R5 | `lattice.py:543-548` |
| `lattice.density_curve`, `_cell_solve`, `fit_lattice` | Formula on one unit cell, n^3 (48) cell centres | `_distance(_local(lattice, t), pts)` | per thickness | Own, per density | `lattice.py:73-100, 170-185` |
| `GradedLattice.ir`, `_mask_sdf` | Grid -> `grids.Volume` (thickness field) and `GridSDF` mode 2 (kept voxels) | | | | `lattice.py:399-461` |
| `view.show_stress` / `field_at` | FEA result grid, trilinear, baked into a `VolumePaint` (64^3-ish) | | | Not an SDF consumer | `physics/view.py:65-127` |
| Structure panel | `prepare_analysis` per part, each voxelised separately | | | Own per part | `physics/panel.py:127-135` |

### 1.5 Renderer and viewer

| Consumer | Reads | Function | Ref |
|---|---|---|---|
| Path tracer / preview (`WgslScene`) | **Formula by default.** `use_sdf_cache` is 0 unless opted in, so each march step evaluates the objects through the BVH | `from_scene.wgsl_inputs`, `SceneSync.update` | `ir/from_scene.py:18-34, 275-304`; `scene_renderer.py:988-994, 1622` |
| ... with `sdf_cache` on, no non-bakeable objects | **Grid only**: one smoothstep-trilinear sample of the 256^3 store per step; the objects are kept only to name the owner of a hit | `SceneGrid.analytic=False` | `ir/wgsl_scene.py:144-170, 494, 1254-1320` |
| ... with `sdf_cache` on and any non-bakeable object | `min(grid, every object)` each step (so unedited originals override grid edits; a known oddity kept for parity) | `SceneGrid.analytic=True` | `Docs/plans/baked_grid_wgsl.md:36-39, 152` |
| Hit normal | Grid hit: central differences on the grid at one voxel (or one brick pitch with detail). Object hit: taps on the object's formula | `SceneGrid.tap/normal_tap` | `ir/wgsl_scene.py:161-170` |
| `progressive.py` | Scheduling only (tiles, strides); no SDF access | | `ir/progressive.py:20-137` |
| `Scene.render_image / save_image` | Builds a fresh `WgslScene` from `wgsl_inputs` each call (bakes the grid first if the cache is on and dirty) | | `scene_renderer.py:2494-2543` |
| Picking `pick_object_at` / `Viewer.pick` | The renderer's primary-ray id; a grid hit is resolved by `_grid_hit_owner` (formula, NumPy, every object, one point) | | `scene_renderer.py:2682-2744, 1488-1501`; `viewer.py:583-595` |
| `Scene.ray_cast` | WGSL sphere trace on a **newly built** `WgslScene` per call, then 6 formula/grid taps for the normal | `ws.trace_ray`, `ws.evaluate` | `scene_renderer.py:1440-1485` |
| `Scene.closest_point`, `surface_normal` | **Formula only**, NumPy, objects only ("grid edits are not included") | `sample_points(..., with_ids=True)`, `_object_normal` | `scene_renderer.py:1503-1554` |
| Slice contours, field heatmap | Shader, same scene field as the march | | `ir/wgsl_scene.py:219-229` |

**`use_sdf_cache` today.** Off by default (`Scene(sdf_cache=False)`, `scene_renderer.py:599, 994`). It is re-derived
from the preference on every `sync_objects_to_gpu` (`:1622`). It is forced on, and pinned, by any grid edit
(`_require_grid`, `:1214-1243`). When on, `_ensure_grid_clean` rebakes the whole 256^3 grid whenever the objects
changed (`:1150-1164`). The docstring gives the reason it is off: trilinear filtering softens sharp edges, which
reflections amplify (`:1167-1187`). Finishes are not shown with the cache on (`finishes.py:27-29`).

### 1.6 Grid edits

| Consumer | Reads | Function | Ref |
|---|---|---|---|
| `Scene.offset/shell/smoothen/fillet/gaussian/mean/median` | **Grid** (the 256^3 store), after one bake from the formula | `_require_grid` -> `_grid_edit(fn)` -> `grid_ops.*` | `scene_renderer.py:1214-1343, 1415-1432`; `grid_ops.py:21-62, 322-332` |
| `bool_add/subtract/intersect` | Two scenes' grids; `other` is resampled at self's node positions with the renderer's lookup | `grid_ops.boolean` -> `sample_into` -> `scene_sampling.grid_values` | `scene_renderer.py:1349-1411`; `grid_ops.py:70-105` |
| Re-distancing | Grid; jump flooding on the GPU (limit 128 MiB / 4 bytes = 33.5M voxels), SciPy EDT fallback | `grid_ops.redistance` | `grid_ops.py:108-332` |
| CSG on objects (`union`, `subtraction`, ...) | Not grid edits: they are IR nodes, evaluated as formula | | |

### 1.7 Other

| Consumer | Reads | Ref |
|---|---|---|
| `FluidSystem._collide` | Formula: `obs.evaluate` at every particle each step, plus 3 forward-difference probes per hit (WGSL above 20k particles) | `fluid_system.py:143-160` |
| `field.PointCloudField` | Not an SDF consumer: a Gaussian density grid (cell centres) that lattices read through `FieldThickness` | `field.py:50-80`; `ir/grids.py:51-97` |
| `medical.ScanObject` | Builds a distance grid from the image volume, stored as `mesh_sdf_grid` (`GridSDF` mode 2); its `.mesh` is skimage marching cubes on that grid | `medical/scan.py:251-360` |
| `ir/bake.paint` | Samples a `get_material` override (not the SDF) on ~64^3 vertices over the part's box | `ir/bake.py:100-132` |
| `scene_io.py` | No sampling. Grid edits, the grid store, `sdf_cache` and `grid_detail` are not saved | (helper agent) |
| `build_record.record_export` | Hashes files and scene; no sampling | `build_record.py` |

### 1.8 Advanced examples

None of the six calls `MarchingCubes`, `export_step`, `analyse_lattice`, printability, the voxeliser, physics,
`check_production`, grid edits, `sdf_cache` or `grid_detail`. Each samples for itself with
`obj.evaluate(P, backend=...)` or its own NumPy formula, and three mesh with skimage directly. (Helper agent's reading.)

| Example | Sampling passes in one run |
|---|---|
| Heat exchanger (`example_heat_exchanger.py`) | Own `sample_grid` helper (L991-1008). Build: seal closed cells at 0.2 mm, up to 3 rounds (L1025-1062); relieve islands at 0.25 mm, up to 3 rounds, housing and wall on the same grid (L1065-1132). `--report`: three more passes at 0.25, 0.25 and 0.4 mm on three different boxes (L1210-1259). No two stages share bounds and pitch |
| Coral vent | 2D section grids at 0.4, 0.25, 0.5 and 0.3 mm; `render()` rebuilds the report, so all repeat (L533-590, 874-947, 1006-1035) |
| Manifold | Columns at 0.5 mm for struts and feet; 200k-point Monte Carlo volume; `--stl`: own meshgrid at 0.5 mm + skimage marching cubes (L633-700, 1353-1357, 1653-1673) |
| Micromixer | `--stl`: own grid at 0.1 mm, slice by slice, skimage marching cubes (L1184-1208) |
| Conformal cooling | `--stl`: own grid at 0.4 mm; `--report`: one 1.0 mm grid reused for every field (the only example that shares one sample across consumers) (L877-894, 1018-1024, 1111-1174) |
| Midsole | 2D plan grid at 1.0 mm (twice in `--compare`), 400k-point Monte Carlo (L353-414) |

---

## 2. Redundant evaluation

"Same array" = the two samples could be one array today (same bounds, pitch, node convention). "Resample" = different lattice.

| # | What is sampled more than once | Resolutions | Same array? |
|---|---|---|---|
| R1 | STL, then 3MF, then STEP of one scene, each calling `mesh_scene` / `_mesh_fields` | identical for the same `resolution`/`voxel` | **Yes**, bit for bit (`_sampling_grid` is deterministic). Single-material 3MF and STL even give the same mesh. Nothing caches it |
| R2 | Export, then `PrintabilityAnalyser`, then `FeatureSizeChecker`, then `analyse_lattice`, then `physics.analyse` | export: vertex, cubic, part box + 5%, 128+; overhang: 64^3 centres over the build volume; feature: 64-256^3 centres over build volume + 5%; lattice: 128 centres over a region + 20%; FEA: 96 centres over IR bounds | No: five lattices, two node conventions, three boxes. One fine sample could serve all by resampling or by picking a shared lattice |
| R3 | Multi-material export: every group sampled separately on the same grid, plus the union again when grid edits are pending | same grid, G+1 passes | Same lattice; `sample_grid(with_ids=True)` already returns owner ids in one pass, which would replace G passes (inferred; the groups' own fields are also used for the edit split at `marching_cubes.py:316-320`) |
| R4 | Block meshing: coarse pass, then each block; seam planes belong to two blocks | coarse = step x 128 | Seam layers are literally duplicated samples (one plane in 129 per axis) |
| R5 | `grade_lattice`: `voxelise(part)` evaluates the part at the cell centres, keeps only the sign, then `_distance(part, grid.centres())` evaluates the same points again | identical | **Yes**, literally (`lattice.py:543, 548`; `fea.py:559-569`) |
| R6 | `SceneVoxelizer` computes distances and keeps only `d < 0`; `FeatureSizeChecker` then rebuilds distances by EDT from the boolean | identical | The EDT is of the voxelised solid, not the SDF, so not a straight swap; but the discarded distances are the same lattice |
| R7 | `optimise_for_production`: one `_check_tree` per candidate orientation (64), then full size, then again after each repair pass | 64, then up to 160 | No: each orientation's grid is rotated into its own build frame. The post-repair resample is of a changed tree |
| R8 | `fit_lattice`: `_cell_solve` evaluates the unit cell once per density, though the distance is linear in thickness (`_thickness_slope` already uses that for `density_curve`) | 48^3 x densities | Yes: two evaluations give every thickness (`lattice.py:78-82` vs `:185`) |
| R9 | Renderer's baked grid vs export grid | render: 256^3 vertex, **anisotropic** cells, scene AABB + 2 voxels; export: cubic cells, AABB + 5% | No. With grid edits the export is already a resample of the render grid (`sample_grid(rendered=True)` -> `grid_values`), so export detail is capped by the 256^3 grid |
| R10 | Detail bake after the grid bake | grid pitch, then pitch / f near the surface | No (finer). Brick corners repeat the grid's own samples, and neighbouring bricks repeat shared faces |
| R11 | `closest_point`, `surface_normal`, `_grid_hit_owner` evaluate the formula per query even when a baked grid exists; `ray_cast` and `render_image` build a new `WgslScene` per call | single points | A grid could answer the distance; owner ids are not stored in the grid |
| R12 | `analyse()` called repeatedly (e.g. per build direction by a user) resamples each time; only `optimize_orientation` caches | 64^3 | Yes |
| R13 | `printed_only()` and `_switched_off()` toggle objects and call `sync_objects_to_gpu` twice, which marks the baked grid dirty: with `sdf_cache` on, an export or a printability check forces two 256^3 rebakes it never reads (inferred from `scene_renderer.py:1593-1622, 1638-1666`) | 256^3 | n/a |
| R14 | Advanced examples: each stage builds its own grid (heat exchanger: up to 6 + 6 + 3 passes at 0.2/0.25/0.4 mm on different boxes); `--stl` grids duplicate what `MarchingCubes` does | see 1.8 | Heat exchanger's housing/wall pair shares a lattice; the rest would need a common pitch and box |
| R15 | `build_record.rebuild` | as recorded | By design (it proves the rebuild) |

---

## 3. The existing grid machinery

### 3.1 `GridStore` (`grid_store.py:139-234`)

| Aspect | Fact |
|---|---|
| Holds | One C-order float32 array of `shape` (lazily zero-filled), an optional `GridDetail`, a `version` counter, a cached wgpu buffer and sampling pipeline. **No bounds**: the box lives on the Scene (`grid_bounds_min/max`, `grid_size`) |
| Resolution | The class takes any shape, but `Scene` hard-codes 256^3 (`scene_renderer.py:1012-1014`), 64 MiB. There is no constructor argument. Practical ceilings: GPU re-distancing stops at 33.5M voxels (~322^3, `grid_ops.py:259`), WebGPU's default binding is 128 MiB, and `SceneGrid.res` defaults to 256 |
| Sampling convention | Vertex samples over the closed box, index i at `gmin + i/(n-1)*size`; cells are not cubic unless the box is |
| Box | Scene AABB + 2 voxels + edit room, clamped to the build volume (`_update_grid_bounds`, `scene_renderer.py:1104-1148`) |
| Lookup | Smoothstep-trilinear inside; 100.0 for a neighbour past the last index; box distance + 0.1 outside. NumPy twin `scene_sampling.grid_values` (`:37-87`), WGSL `SCENE_GRID_FN` (`ir/wgsl_scene.py:1254-1296`), GPU test hook `GridStore.sample_wgsl` |
| Written by | `bake_sdf_grid` (`sample_grid` of the objects, unguarded distances, `scene_renderer.py:1052-1061`), `_grid_edit` (`:1265-1270`), `_grid_cover`/`_grid_resample` |
| Invalidation | `sync_objects_to_gpu` sets `_grid_dirty` on any object change (`:1593-1603`); `_ensure_grid_clean` rebakes **the whole grid** only if `use_sdf_cache` is on (`:1150-1164`). A rebake discards grid edits (`_grid_edits = []`). `set()` bumps `version` and drops the detail layer; the GPU buffer is re-uploaded when `version` changed (`:177-191`). There is no dirty-region or incremental path |
| Readers | The renderer (GRID binding 10, `ir/wgsl_run.py:606-608`), `sample_grid(rendered=True)` (so MarchingCubes, STEP tessellated, the voxeliser and `analyse_lattice`, only while grid edits are pending), the grid edits and booleans. Nothing else: printability, physics, production and `closest_point` never read it |

### 3.2 The detail bake (`grid_store.py:27-136`, `Scene.grid_detail`, `scene_renderer.py:1063-1101`)

- **Problem.** With the cache on, the surface is only as sharp as the grid pitch, and a finer dense grid costs memory with the cube. The detail layer keeps the 256^3 grid and adds finer samples only in cells the surface crosses.
- **Layout.** Two levels. `index`: one float32 per grid cell (255^3, 66 MB), the cell's brick row or -1. `bricks`: `(K, f+1, f+1, f+1)` float32, the vertex samples of one cell at 1/f pitch, corners included. One brick is one coarse cell, not an 8^3 block.
- **Sub-voxel detail** is kept by direct sampling of the formula at the brick's vertices; inside a brick the lookup is plain trilinear (the coarse cell stays smoothstep-trilinear).
- **Which cells get one.** Cells whose corners are within about a cell diagonal of zero, filtered by a 1-point then 8-point test, then kept only if a fine sample is within one fine diagonal of the surface **and** the coarse interpolant misses a fine sample by more than 0.05 fine pitches (`DETAIL_TOL`). Values are divided by the local slope (clamped 0.25..1) so scaled-down fields do not over-select. Assumes the field is a distance bound; where it overstates distance a surface cell can be missed.
- **Memory.** `(f+1)^3 * 4` bytes a brick (500 B at f=4). Caps: 2^24 bricks (the index is float32) and `grid_detail_max_bytes` = 2 GiB, past which the layer is dropped with a warning. Changelog figure: a 2 mm grid with f=4 took 107 MB + 800 MB (1.45M bricks) where a uniform 0.5 mm grid would be 6.9 GB; the detail bake took 150 s after an 8 s grid bake (`Docs/CHANGELOG.md:440-454`). A lattice filling the grid has surface in nearly every cell and blows the cap.
- **Renderer addressing.** One storage buffer: samples, then the index, then the bricks (`GridStore.packed`, `:170-174`). The shader finds the cell, reads `GRID[n_grid + cell]`, and if >= 0 jumps to `n_grid + n_cells + row*(f+1)^3` (`ir/wgsl_scene.py:1275-1285`).
- **Limits.** Render only. Any `GridStore.set` (a rebake or any grid edit) drops it; exports and grid edits read the plain grid; not saved in scene files; `grid_values(detail=)` is the only CPU reader.

### 3.3 `GridSDF` node (`ir/nodes.py:252-271`)

| Aspect | Fact |
|---|---|
| Fields | `gmin`, `gscale` (cells per unit), `gmax`, `margin` as PARAMS; `grid` (a `grids.Grid`, compared by identity) and `mode` STATIC |
| Modes | 0: cell-centre samples, trilinear inside less a half-cell border, box distance + margin outside. 1: as 0 with exact convex-polyhedron planes outside. 2: vertex samples, clamped, box distance + margin outside |
| Interpolation | Plain trilinear (order 1) on both backends. No smoothstep, no higher order |
| NumPy | `_grid_sdf` / `_trilinear` (`ir/numpy_eval.py:179-216`) |
| WGSL | Samples appended to the parameter buffer `P` by `pack_grids` (`ir/wgsl_emit.py:241-293`), read by `ir_trilinear` (`:543-572`). Living in `P` means every parameter upload re-sends the grid, the reason the scene grid got its own buffer (`Docs/plans/baked_grid_wgsl.md:61-63`) |
| Who bakes one | `MeshObject` (`mesh_sdf_grid`, vertex, mode 2, band voxelisation, `mesh_object.py:236-330`); `ScanObject` (`medical/scan.py:317`); `Spline`/`Sweep`/`LineSegments` via `segment_bake.bake` (cell centres, GPU BVH walk or NumPy coarse-to-fine, `segment_bake.py:1-20`, `primitives.py:392-407, 596-600, 722-768, 817-821`); `Polyhedron` (mode 1, `primitives.py:247-298`); `RevolutionSolid` (vertex samples, `primitives.py:884-926`); `TopologyShape` (`physics/topology.py:440-448`); `_mask_sdf` (`physics/lattice.py:434-461`); production leftovers and repair patches (`production.py:131-145, 542-569`). Mapping: `ir/from_objects.py:187-208` (cubic sample counts only) |

### 3.4 `ir/grids.py`, `ir/bake.py`

- `grids.Grid` (`:23-48`): samples + optional planes, by identity; reads a live NumPy array so an in-place re-bake is seen. `grids.Volume` (`:51-71`): a scalar field at cell centres for `FieldThickness`/`FieldBlend`/`Displace`; `sample_volume` (`:74-97`) is smoothstep-trilinear, zero past the edge. `Cloud`, `Particles`: point data, not grids.
- `ir/bake.py` has nothing to do with the SDF: `paint` bakes a `get_material` override to a `VolumePaint` (`:100-132`). `grid_shape` (`:50-54`) is reused by `show_stress`.

### 3.5 `sample_grid` and the GPU grid sampler

| Aspect | Fact | Ref |
|---|---|---|
| Backend choice | GPU when an adapter exists and the grid has >= 200,000 cells; else NumPy | `scene_sampling.py:14, 230-241` |
| GPU path (`wgsl_run.sample_grid_union`) | No points uploaded: each thread derives its point from origin/step (`fma`, bit-equal to the NumPy points where fused). One dispatch per object, the running union and owner id stay on the GPU, read back in chunks of 2^24 cells (64 MiB distance + 64 MiB ids). Refuses >= 2^32 cells. Per object, not the scene BVH, because BVH pruning is not exact inside solids | `ir/wgsl_run.py:140-182, 435-499`; `scene_sampling.py:114-117` |
| NumPy path | Builds the full float64 `(n, 3)` point array (24 bytes a cell: 400 MB at 256^3), then evaluates in chunks on a thread pool (bitwise the same), skipping user code that is not thread safe | `scene_sampling.py:199-204, 120-131` |
| Output | A dense float32 array, plus int32 ids on request. No sparse or banded output | |
| Large grids | Only `_mesh_fields` handles them: > 256 cells meshes in 128-cell blocks, a coarse pass skips blocks no surface can reach (relies on fields being lower bounds), seams welded by k-d tree | `marching_cubes.py:184-278` |
| Measured (changelog, not re-run) | 256^3 0.38 s -> 0.016 s; 512^3 4.2 s -> 0.10 s; `mesh_scene` 512^3 5.9 s -> 1.4 s | `Docs/CHANGELOG.md:348-356` |

I found no "#333" in the changelog text read; I take the entry above to be that PR (inferred).

### 3.6 `Docs/plans/baked_grid_wgsl.md`: planned vs built

Planned (stage 3 of the Taichi removal): a CPU-owned `GridStore` with a version counter; one persistent GPU buffer
uploaded on change; a WGSL sampler matching the Taichi lookup exactly; the grid as one pseudo-object in the scene BVH;
three modes (off / grid only / grid + analytic layer); owner resolution by a point query over the real objects;
grid normals by central differences.

Built: all of it (`:5`). Differences as built: outside its box the grid object returns box distance + one voxel, not
+ 0.1 (`ir/wgsl_scene.py:1299-1303`); goldens are WGSL renders, not Taichi's.

Listed and not done: `grid_ops._redistance_wgsl` still round-trips the grid through the CPU (a fillet is three
round trips, `:91`); per-point materials on grid hits; the "min with all objects" rule is reproduced, not fixed (`:152`).
Not in the plan and added later: the detail layer.

### 3.7 ROADMAP on sparse grids (helper agent's reading of `Docs/ROADMAP.md`)

- **Phase 9, narrow-band sparse grid (L715-768): built, then reverted** in commit `a1a52f8`, April 2026. Design: `ti.root.pointer` 32^3 blocks of 8^3 voxels, a coarse 32^3 pass, a narrow band of 3 blocks (~9 mm on 100 mm), a coarse-grid fallback outside the band to avoid false zero crossings.
- **Why reverted:** Taichi's pointer SNodes were unsupported on Metal and CPU, the two backends shipped. The stated retry condition (L725-727): "a mechanism that works on Metal/CPU (e.g. a coarse dense occupancy mask alongside the dense field, or CPU-side bounds-only baking), not a retry of the same SNode approach."
- **Does the reason still apply?** No. It was a Taichi storage-backend limit, and Taichi is gone. The grid is now a NumPy array plus a flat wgpu buffer, and the detail layer already is an index-plus-bricks structure addressed by hand in WGSL on Metal. (Inferred conclusion; the roadmap has not been updated to say so.)
- **Phase 18 (L1039-1059)** declined to bring sparse back: the only driver was a hypothetical 512^3 grid "with no concrete need". Deferred list L1250-1252 repeats it; L1288-1291 suggests a quantised/CSR encoding of the dense grid as a cheaper first step. **Phase 2 (L601-603)** still lists the sparse grid as open; **L765-768** defers a 512^3 option and a `grid_res` constructor parameter.
- **Phase 19 (L1063-1094):** drop the analytic BVH query that AO and shadows paid on top of the grid lookup when an analytic layer was present. Marked Planned, then superseded: the #37 note (L289-292) says its framing inverted once the grid stopped being the primary path.
- **Phase 21 (L1181-1202), Planned:** coarse-then-fine bake to skip cells far from the surface. The detail bake and block meshing each implement this idea separately; the main 256^3 bake still evaluates every cell.
- **History that matters for voxel-first:** Phase 6 made the grid the unconditional render path (`Docs/ARCHITECTURE.md:429-435`). It was later turned off by default because of softened edges under reflections (`scene_renderer.py:1167-1175`). `grid_detail` and #333 do not appear in the roadmap.

---

## 4. The #309 tolerance guarantee

**What is promised.** "`tolerance` (mm) simplifies the mesh: edges collapse while the surface stays within it of the
sampled SDF" (`marching_cubes.py:342-343`; same wording at `:367-370` and `wiki/Mesh-Import-and-Export.md:86, 121`).

**Reference.** The **sampled grid**, not the analytic formula: the trilinear interpolant of the very array marching
cubes ran on, per block. The wiki says so: "The tolerance is measured against the sampled grid, so it adds to the
grid's own error: marching cubes rounds a sharp edge by up to about a fifth of a cell" (`wiki/...:135`).

**What enforces it.**

| Check | Where |
|---|---|
| Quadric cost: the moved vertex within `tolerance` RMS of the original triangles' planes | `mesh_simplify.py:166-176` |
| Surface probe: `abs(distance(probe)) <= tolerance` at the new vertex and at the centroid and three edge midpoints of every surviving triangle the collapse changes; any failure rejects the collapse | `mesh_simplify.py:222-229` |
| `distance` = plain trilinear lookup of the block's grid, clamped at the grid's edge | `marching_cubes.py:154-174, 177-181, 242-245` |
| Link condition and no-flip test (manifold, genus kept); border and seam vertices never move | `mesh_simplify.py:199-221, 157-159` |
| Tests | X1: sphere, every sampled surface point within 0.012 mm of the **exact** sphere at tolerance 0.01 (`Tests/test_issue309_lattice_export.py:75-87`); X9: every vertex within tolerance of the sampled surface (`:251-252`); X2: volume change <= tolerance x area |

**Caveats (inferred from the code, not stated in the docs).**

1. It is a check at five kinds of probe point, not a bound over the whole triangle. A triangle can bow further between probes.
2. The probe compares the grid's **value** to the tolerance, not a Euclidean distance. For fields that understate distance (TPMS level sets scaled to stay a bound, CSG `max`/`min` lower bounds) a value of `tol` can sit further than `tol` from the surface, so the real deviation can exceed the tolerance. For true distance fields the two agree.
3. With grid edits pending the "sampled SDF" is itself a resample of the 256^3 baked grid.
4. Simplification uses whatever grid the mesh came from, so the guarantee changes with `resolution`/`voxel`.

For a voxel-first design this guarantee carries over unchanged: it is already stated against a grid.

---

## 5. Is there one "domain" object?

**No.** Nothing holds bounds + resolution + sampled distances that more than one consumer accepts. Each consumer
takes `(scene or object, resolution)` and samples privately. The partial candidates:

| Object | Holds | Missing | Ref |
|---|---|---|---|
| `GridStore` | Distances (+ detail) | Bounds (on the Scene), owner ids; resolution fixed at 256^3 by the Scene | `grid_store.py:139` |
| `wgsl_scene.SceneGrid` | Box, size, res, flags | Values | `ir/wgsl_scene.py:144-170` |
| `physics.VoxelGrid` | `solid` (bool), `origin`, `cell`, `density` | Distances; it is the only object several functions accept (`solve`, `rasterise`, `TopologyProblem`, `_region_mask`) | `physics/loads.py:55-126` |
| `SceneVoxelizer` (after `voxelize()`) | `solid`, `obj_ids`, `colors`, `gmin`, `cell` | Distances (computed, discarded) | `voxelizer.py:132-147` |
| `ProductionReport` | `lo`, `n`, `cell`, `axes`, sampled state when `keep=True` | Private, rotated frame | `production.py:85-130` |
| `FeatureSizeReport`, `LatticeReport` | `gmin`/region, `cell`, masks or thickness fields | Result holders only | `printability.py:566+`; `lattice_metrics.py` |
| `GridSDF` + `grids.Grid` | Corner, scale, far corner, values, as an **IR node** | Not a scene-level domain; but because it is a node, every consumer above already accepts it as "formula". Wrapping a baked scene in one object (as `TopologyShape` does) is the cheapest existing route to "everything reads one grid", at trilinear quality | `ir/nodes.py:252-271` |

### Already accept a pre-sampled array

| Function | Takes | Ref |
|---|---|---|
| `FeatureSizeChecker.check_grid(solid, gmin, cell)` | boolean grid | `printability.py:739` |
| `VoxelGrid.from_voxelizer(vox, objects, default)` | voxeliser result | `physics/loads.py:103` |
| `fea.solve(grid, loads, material, ...)`, `LoadCase.rasterise(grid)`, `TopologyProblem(grid, ...)` | `VoxelGrid` | `physics/fea.py:443`; `loads.py:295`; `topology.py:212` |
| `mesh_simplify.simplify(vertices, faces, tolerance, distance=...)` | any distance callable | `mesh_simplify.py:110` |
| `grid_ops.*` (`offset`, `shell`, `boolean`, `resample`, `redistance`, filters) | arrays + boxes | `grid_ops.py` |
| `scene_sampling.grid_values(grid, gmin, gmax, pts, detail)` | array + box | `scene_sampling.py:37` |
| `grid_store.bake_detail(grid, gmin, gmax, factor, evaluate, ...)` | array + box + evaluator | `grid_store.py:58` |
| Private, array-based already: `marching_cubes._mesh_fields(sample, count, origin, step, shape, tolerance)`, `_to_mesh(grid, origin, step)`, `_simplified`, `lattice_metrics._surface_area(sdf, cell)`, `_local_thickness(mask)`, `printability._thin_mask`, `PrintabilityAnalyser._report` (works on `self._sdf`) | | |

### Would need to change, or gain a `grid=`/domain argument

| Signature today | Ref |
|---|---|
| `MarchingCubes.mesh_scene(scene, resolution=128, printed_only=False, tolerance=None, voxel=None)` | `marching_cubes.py:334` |
| `MarchingCubes.export_sdf_to_stl(scene, filename, resolution, printed_only, record, tolerance, voxel)` | `:350` |
| `MarchingCubes.export_multi_material_stl(scene, base_filename, ...)` | `:403` |
| `MarchingCubes.export_3mf(scene, filename, ..., z_up=True)` | `:468` |
| `Scene.export_step(path, resolution=128, analytic=None, record=False, tolerance=None, voxel=None)` | `scene_renderer.py:1791` |
| `Scene.freeze_fluid(fluid_system, filename=None, resolution=128, bounds=None)` | `:1696` |
| `PrintabilityAnalyser(scene, build_volume=None, resolution=64)`; `.analyse(build_direction, printed_only, drop_to_bed)`; `.optimize_orientation(n_candidates, seed)` | `printability.py:150, 279, 389` |
| `FeatureSizeChecker(scene, min_feature_size, resolution=None, ...)`.`check()`; `Scene.check_min_feature(min_feature_size, resolution=None, **kw)` | `printability.py:709, 726`; `scene_renderer.py:2601` |
| `SceneVoxelizer(scene, resolution=128, padding=0.05)`.`voxelize()` | `voxelizer.py:42, 85` |
| `analyse_lattice(target, region=None, resolution=128, margin=0.2, keep_fields=False)` | `lattice_metrics.py:299` |
| `physics.voxelise(parts, resolution=96, cell=None, padding=0.0)`; `analyse(parts, case, material, resolution, cell)`; `prepare_analysis(...)` | `physics/fea.py:541, 587, 617` |
| `optimise_topology(space, case, material, volume_fraction, resolution=48, cell=None, ...)` | `physics/topology.py:487` |
| `grade_lattice(part, lattice, case, material, ..., resolution, cell, ...)` | `physics/lattice.py:507` |
| `check_production(obj, finish=None, cell=None, max_cells=160)`; `optimise_for_production(obj, ...)` | `production.py:271, 588` |
| `Scene.closest_point(point)`, `surface_normal(point)`, `ray_cast(origin, direction, max_dist)` | `scene_renderer.py:1503, 1538, 1440` |
| `Scene.bake_sdf_grid()`, `Scene(…, sdf_cache=False, grid_detail=1)`, the hard-coded `grid_res` | `scene_renderer.py:1052, 599, 1012` |
| `build_record._export_files` and the record schema (`resolution`, `voxel`, `tolerance`) | `build_record.py:257` |
| `FluidSystem.update(dt, obstacle)` / `_collide` (optional: per-step obstacle evaluation) | `fluid_system.py:113, 143` |

A shared domain also has to settle four things the producers disagree on today (see the last list): node vs
cell-centre sampling, cubic vs box-fitted cells, the box (part, build volume, region, rotated frame), and
whether owner ids and per-group fields travel with the distances.

---

## Noticed in passing

1. **`PrintabilityAnalyser(resolution=...)` is ignored.** The grid is fixed at `_RES = 64` (`printability.py:148, 150, 161`); the docstring says "configurable" (`:130, 143-146`).
2. **Overhang analysis ignores grid edits.** `_sample_sdf` calls `sample_grid` without `rendered=True` (`printability.py:212`), unlike the voxeliser, exports and lattice metrics. A shelled or offset part is analysed as its original objects.
3. **Overhang analysis samples the whole build volume at 64^3**, so a small part in a large volume gets a handful of voxels (the exact issue #92 fixed for export in `_sampling_grid`).
4. **Voxeliser bounds with grid edits.** `_compute_bounds` uses the grid's box only when there is **no** build volume (`voxelizer.py:67-73`); with one, an edit that grows the surface past the volume is clipped, while `_sampling_grid` deliberately does not clip (`marching_cubes.py:62-64`).
5. **`grade_lattice` evaluates the part twice at identical points** (`physics/lattice.py:543, 548`).
6. **`physics.voxelise` bypasses `scene_sampling`**: no `sample_grid_union` fast path (it uploads every point), no grid edits, its own chunking (`physics/fea.py:572-584`). `production._evaluate` (`production.py:226-234`) and the object branch of `lattice_metrics._region_and_sdf` (`:290-295`) are further copies of the same "meshgrid + chunked evaluate" logic, as are `Scene.freeze_fluid` and every advanced example.
7. **At least seven trilinear grid lookups** with different edge rules: `scene_sampling.grid_values` (smoothstep, 100 past the edge), `marching_cubes._trilinear` (clamped), `numpy_eval._trilinear` (clamped), `grids.sample_volume` (smoothstep, 0 past the edge), `physics/view.field_at`, WGSL `sample_scene_grid`, WGSL `ir_trilinear`. The simplifier therefore measures against a different interpolant (linear) than the renderer draws (smoothstep) for the same samples.
8. **Three thin-feature implementations**: `printability._thin_mask` (`:636`), `production._thin` (`:256`), `lattice_metrics._local_thickness`.
9. **Node vs cell-centre conventions are mixed**: scene grid, export grid, `MeshObject`, `RevolutionSolid`, production check, `GridSDF` mode 2 are vertex-sampled; voxeliser, printability, lattice metrics, FEA, segment bakes (`GridSDF` mode 0), `PointCloudField` are cell-centred. `gscale` means cells per unit in one mode and (n-1)/size in the other (`ir/from_objects.py:201-208`).
10. **The scene grid's cells are anisotropic** (256 samples on every axis of a non-cubic box), while exports use cubic cells; `fillet`/`offset` distances are in mm but the Gaussian/mean/median filters are in voxels, so they blur by different mm amounts per axis (`scene_renderer.py:1415-1432`).
11. **Outside-the-box value differs between twins**: `grid_values` and `sample_scene_grid` add 0.1; the renderer's grid object adds one voxel (`ir/wgsl_scene.py:1299-1316`). So `sample_grid(rendered=True)` and the picture disagree just outside the grid box.
12. **`grid_ops.OUTSIDE` comment refers to `Scene._safe_grid_fetch`**, a Taichi function that no longer exists (`grid_ops.py:18`). Several comments in `scene_renderer.py` still say "Phase 6: use_sdf_cache is set to 1 whenever the scene contains bakeable objects" (`:1153-1155`), which is no longer true. `optimize_orientation`'s `seed` is unused; `Scene(rt_enabled, cell_lists, verbose, backend)` are accepted and ignored.
13. **`sample_grid` on NumPy materialises all points in float64** (`scene_sampling.py:199-204`): 400 MB at 256^3, 3.2 GB at 512^3, before any evaluation. Only block meshing avoids it.
14. **`ray_cast` and `render_image` rebuild a `WgslScene` on every call** (`scene_renderer.py:1470, 2538`), including the grid upload path when the cache is on.
15. **Grid edits are invisible to scene files and build records** (`rebuildable` false), to `closest_point`/`surface_normal`, to overhang analysis and to physics; and any object change silently discards them (`sync_objects_to_gpu` -> rebake). In a voxel-first design this split between "objects" and "the grid that holds edits" is the main thing that would disappear.
16. **ROADMAP is stale on sparse grids**: Phase 2 still lists the sparse grid as open and Phase 9/18 give a Taichi-only reason; neither mentions the detail layer, which is a sparse brick structure that already ships.
17. **Advanced examples do not use the library's exporters or checkers at all**, so library-level sharing of a sampled domain would not speed them up unless they are ported; the heat exchanger is the heaviest (up to 15 private grid passes in one build + report).
