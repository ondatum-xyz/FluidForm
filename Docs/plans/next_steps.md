# FluidForm: what to do next, and whether to voxelise the domain

*Study of 14 December 2026. Read-and-measure only: no library code was changed. Scripts and raw output are in `Docs/plans/next_steps_evidence/` (see its `README.md`).*

**How the numbers were taken.** Apple M4 Mac mini (4 performance + 6 efficiency cores, 32 GB, Metal), CPython 3.12.11, NumPy 2.2.6, SciPy 1.15.3, wgpu 0.31, `edt` installed. The machine was shared with two unrelated CPU-bound jobs throughout; timed runs were serialised through a lock (`lockrun.py`) that logs the load average, which was 2–7 for almost every run. Every number below is **measured** unless it is marked *(estimate)* or *(read)*, meaning taken from reading the code. Timings are best of 2–3 at 128 and 256 and single runs at 512. Two code states were measured: `origin/main` at 43ab1ae ("main"), and main with open PRs #345–#351 merged locally ("with PRs"); each table says which. PRs #339–#342 and #345–#351 were all still open when checked; #343 and #344 are merged.

**Limits of the evidence.**
- The disk filled part-way through and the measurement agents were restarted. Two of them rebuilt their scene lists, so scenes differ between sections (each section names its scenes). The renderer section did not render the heat exchanger.
- The per-stage pipeline matrix ran on main; I re-ran the stages the open PRs change on the merged tree (section 2).
- Accuracy runs built the heat exchanger without its plug and island-relief passes.
- Scenes with hundreds of objects were measured for rendering and edits only, not for lookup-versus-formula speed.

---

## The answer

### Verdict on the voxel preference

**The evidence goes against a voxel-first architecture, and for a much smaller thing: one shared sampled-domain object that export, checks and physics can pass around, with the formula staying the authority.**

Why not voxel-first:

1. **Re-evaluating the formula is not where the time goes.** With a GPU, SDF evaluation is 0.2–9% of every stage measured. On the CPU it is 37–63% of a plain STL export but 7% of a full export-and-checks workflow, which is dominated by mesh simplification (23–97 s), lattice metrics (104–112 s) and the writers.
2. **A grid lookup is not faster than the formula on these scenes.** On the GPU the formula is 1.7× faster than a grid lookup for simple scenes and equal for the heat exchanger. In NumPy a trilinear lookup costs 100–260 ns per point against 15–80 ns for the formula; only the heat exchanger's formula (310–390 ns) is slower. A shared-grid prototype made the GPU workflow 1.75× *slower* and the CPU workflow 1.8× faster.
3. **A grid loses thin walls.** At 256 samples the heat exchanger's 0.5 mm wall is 0.76 voxel thick and about a fifth of its true surface has no grid surface near it. A sheet needs 1.5 voxels to keep its width and a strut 2–3. Sharp edges stay about 0.8 voxel off at any resolution.
4. **Rendering and interactive edits are better on the formula.** The 256³ grid renders slower than the formula in three of four scenes (it needs 1.4–2.5× more march steps). A parameter edit reaches the next frame in 3–17 ms on the formula against 31–552 ms with a re-bake.
5. **The resolution thin walls need does not fit a dense grid.** 1024³ float32 is exactly 4 GiB, one byte over this GPU's storage-binding limit, and far over the 128 MiB WebGPU default. A sparse structure would be needed, and sparsity helps a lattice only 4–5×.

Where a grid is the right tool (and mostly already is):
- **Grid-native operations**: fillet, smoothen, morphology, distance-transform checks, FEA and topology optimisation. These already run on voxels and should keep doing so.
- **CPU-only export workflows**, where identical grids are sampled two to three times today.
- **One deep CSG part** in the renderer: a part with 28 CSG operations traced 2.6× faster from the grid.
- **Imported data** (meshes, scans, splines), which are already `GridSDF` nodes.

What it would cost to go voxel-first anyway is in section 5: about 6–10 weeks *(estimate)*, every golden render moving, and a stated accuracy loss on thin features, for no measured speed gain on a GPU.

### Recommended next steps, in order

Sizes: S under a day, M a few days, L a week or more.

| # | Step | Size | Benefit | Risk |
|---|---|---|---|---|
| 1 | **Merge #345–#351.** They merge together cleanly apart from `Docs/CHANGELOG.md`. | S | Feature-size check 42 s → 1.2 s (GPU) / 2.6 s (CPU); 3MF at 512: 13.0 → 4.7 s; CPU sampling 133 → 79 ns per point. | Low. #347's early stop did not help this study's scene (simplify stayed 23 s at 256), because it only stops when little is being removed. |
| 2 | **Make the tests honest about the GPU.** A suite that ran zero checks must report SKIP, not PASS; add one CI job with no adapter; fix the six suites that fail there; use or delete the `needs_gpu`, `macos` and `timing` tags (no suite carries them). | M | The CPU path gets tested at all. Today twelve suites "pass" with zero checks when there is no adapter, and no CI job has ever run without one. Prerequisite for trusting any CPU or grid work. | Low. Will turn some green ticks red at first. |
| 3 | **Fix the defects this study found** (list in section 6.1). The ones that matter most: `PrintabilityAnalyser(resolution=)` is ignored; `bakeable` depends on operand order and non-bakeable objects are baked anyway; the renderer and the exporter read the same grid with different interpolants; fillet and smoothen at 512³ fall back silently and run out of memory. | M in total, S each | Correctness. Several are wrong results with no warning. | Low. Two will move goldens (the lookup change and the `bakeable` fix). |
| 4 | **Add one `SampledDomain`** (origin, step, shape, a stated convention, distances, optional owner ids) and a `domain=` argument on the exporters, `SceneVoxelizer`, `FeatureSizeChecker.check`, `analyse_lattice` and `physics.voxelise`. Fold the 12 copies of "build a box of points and evaluate it" (about 490 lines) and the 5 NumPy trilinear lookups into one each. Chunk the CPU sampler's point generation. | L (1–1.5 weeks) | CPU: 1.8× on export + voxelise + printability at 256; STL, 3MF and STEP stop re-sampling the identical grid. Simpler: one convention instead of five lattices, two centrings and three boxes. Robust: grid edits become visible to every consumer. CPU 512³ sampling stops peaking at 13 GB. | Medium. Must not route GPU consumers through a NumPy lookup (measured slower). Reuse a domain only when the consumer's lattice is identical or coarser: resampling a 128 grid for the feature check found 50 thin voxels where its own grid finds 3,598. |
| 5 | **Mesh simplification.** With a tolerance set it is 97–99% of export time (23 s at 256, 97 s at 512) and surface area grows by up to 12% at half-voxel tolerance. Decide between the Rust port sized in the feasibility study (0.3–1 s *estimate*) and an algorithmic fix, and investigate the area growth. Restate the #309 guarantee as "against the sampled grid", and warn when the smallest feature is under 1.5 voxels. | L | The largest single wait in an export. This is where compiled code pays first. | Medium. The guarantee's wording changes; the area growth may be a real quality bug. |
| 6 | **Lattice metrics.** Still 104–112 s and 8–9 GB at 256 with `edt`, and over 14 GB at 512 on either backend. The cost is the local-thickness pass, not sampling (0.06–3.9 s). | M | The second largest wait, and the first stage to run out of memory. | Low. |
| 7 | **Continue E2.3–E2.6 and E3.** Unchanged by the voxel question: they are about one definition per formula. While there, mark `HeatExchangerPart` thread-safe: its CPU sampling is 310 ns per point on one thread, six times the bracket. | L (plan's 5–6 days + 2) | No NumPy/WGSL drift; `CustomSDF` written once. | Low; each PR is checked bitwise. |
| 8 | **Demote E4 (the Rust CPU evaluator) below the simplifier.** If a Rust package is built, the simplifier kernel should be its first tenant, the evaluator its second. | — | See section 4: after #351 a CPU sample costs 0.65–1.9 s at 256³ and 6–15 s at 512³. A 7–13× evaluator saves seconds in workflows that wait minutes elsewhere. | The evaluator still matters for CPU-only interactive use; revisit if that becomes a goal. |
| 9 | **CI time.** Take the Windows software-rasteriser job off the per-PR path (1 h 46 min, *measured from Actions logs*) and replace `advanced_renders` (16–30% of the per-PR test job for 13 attribute assertions). | S | Faster PRs. | Low. |
| 10 | **Do not build a sparse grid now.** Build it only when a real part needs a pitch finer than 512-equivalent for export. Then extend the detail bake's index-plus-bricks layout, which already runs on Metal, so the mesher and checks can read it. | L, deferred | At 1024-equivalent pitch: 100–450 MB in float16 blocks against 4 GiB dense *(computed from measured block counts)*. | High if done early: a large structure with one known customer (the heat exchanger wall). |
| 11 | **Leave the renderer on the formula.** Optionally turn the cache on automatically for a single deep-CSG part. Delete the stale "RISC" third of `Docs/ARCHITECTURE.md` and the stale sparse-grid phases in `Docs/ROADMAP.md`. | S | Docs match the code. | Low. |
| 12 | **Housekeeping** (section 6): port the advanced examples to the library's exporters and samplers, remove what is marked for removal, decide on Slang, settle names before 1.0, prune branches and worktrees (about 22 GB locally). | M | Library improvements reach the examples; less to maintain. | Low. |

---

## 1. What the codebase does with grids today

Full tables with `file:line` references: `next_steps_evidence/consumer_map/map.md` *(read; ten of its claims were spot-checked by a second agent and five by me)*.

### 1.1 Consumer map

| Consumer | Reads | Lattice it samples | Shares its sample? | Reference |
|---|---|---|---|---|
| `MarchingCubes.mesh_scene`, STL / 3MF / tessellated STEP | Formula (the baked grid only while grid edits are pending) | Vertex samples, cubic cells, part box + 5%; 128 default | No; discarded after meshing | `marching_cubes.py:27-76, 334-347` |
| Block meshing (over 256 cells) | Formula | Coarse pass, then 128-cell blocks; seam planes sampled twice (+1.9% at 512, measured) | Per block | `marching_cubes.py:207-249` |
| Multi-material export | Formula, one pass per colour group | Same lattice | Lattice yes, values no | `marching_cubes.py:305-322` |
| `mesh_simplify.simplify` | **Grid**: plain trilinear lookup of the array the mesh was cut from | 5 probe sets per collapse | Yes, with the export | `mesh_simplify.py:222-229` |
| `PrintabilityAnalyser.analyse`, `optimize_orientation` | Formula | Fixed 64³ cell centres over the whole build volume | Re-sampled every call | `printability.py:148, 208-214` |
| `FeatureSizeChecker.check` | Formula, through `SceneVoxelizer` | 64–256³ cell centres, build volume + 5% | No | `printability.py:726-737` |
| `SceneVoxelizer.voxelize` | Formula | N³ cell centres, non-cubic cells | No | `voxelizer.py:85-130` |
| `analyse_lattice` | Formula | Cell centres, cubic, region + 20% each side (2.74× the points) | One array feeds its own metrics | `lattice_metrics.py:258-296` |
| `check_production`, `optimise_for_production` | Formula, own sampler | 32–160³ vertices on a cube rotated into the build frame | Kept on the report | `production.py:281-320` |
| `physics.voxelise` → FEA, topology, graded lattice | Formula, own sampler; never sees grid edits | 96 (48 for topology) cell centres | `VoxelGrid` shared within physics | `physics/fea.py:541-584` |
| Renderer | **Formula by default**; grid only with `sdf_cache=True` or after a grid edit | Per march step | — | `scene_renderer.py:599`; `ir/from_scene.py:18-34` |
| `ray_cast` | WGSL trace on a scene rebuilt per call | — | — | `scene_renderer.py:1440-1485` |
| `closest_point`, `surface_normal` | Formula, NumPy | Single points | — | `scene_renderer.py:1488-1554` |
| Grid edits (`offset`, `shell`, `fillet`, `smoothen`, `bool_*`, filters) | **Grid**: the 256³ baked scene grid | — | Renderer and exports read the result | `grid_ops.py`; `scene_renderer.py:1214-1432` |
| `FluidSystem._collide` | Formula at every particle | — | — | `fluid_system.py:143-160` |
| The six advanced examples | Formula, **their own samplers**; three mesh with scikit-image directly | Various | No | `Examples/Advanced/` |

### 1.2 Where the formula is re-evaluated although a grid exists or could

- **Literally the same array, sampled again:** STL then 3MF then STEP at one resolution; the voxeliser at 256 and the feature-size check (same 256³ grid); every repeated `analyse()`; `grade_lattice`, which evaluates the part twice at identical points (`physics/lattice.py:543, 548`).
- **Same lattice, different values:** one pass per colour group in multi-material export, where one pass with owner ids would do *(read)*.
- **Different lattices, so sharing needs an agreed convention or resampling:** export → overhang → feature size → lattice metrics → FEA use five lattices, two centring conventions and three bounding boxes.
- **Legitimately different:** the production orientation search (each grid is rotated) and the detail bake (finer).

### 1.3 The existing grid machinery

- **`GridStore`** holds a float32 array, an optional detail layer and a cached GPU buffer. It holds no bounds (those live on the `Scene`), the size is hard-coded at 256³, and cells are anisotropic for non-cubic scenes. Any object change invalidates the whole grid and silently discards grid edits. There is no incremental re-bake.
- **The detail bake** is one extra level: a dense index with one entry per coarse cell (as large as the grid itself) plus `(f+1)³` formula samples for each cell the surface crosses. It is renderer-only in practice: any grid edit drops it, exports ignore it, and it is not saved. Capped at 2 GiB.
- **`GridSDF`** is plain trilinear on both backends, and is how meshes, scans, splines, sweeps and topology results enter a scene.
- **Three interpolants on one array** *(read, effect measured in section 3)*: the renderer uses smoothstep-weighted trilinear; the simplifier and `GridSDF` use plain trilinear.
- **Sparse grids:** the Taichi-era block-sparse grid was reverted because Taichi's pointer structures did not work on Metal. That reason is gone; the detail bake is already a hand-addressed index-plus-bricks structure on Metal. `Docs/ROADMAP.md` still gives the old reason.
- **There is no domain object.** Nothing holds bounds, resolution and distances that several consumers accept. `physics.VoxelGrid` (a boolean solid) is the nearest thing.

### 1.4 The #309 tolerance guarantee

The simplifier accepts a collapse only if the new vertex, and the centroid and edge midpoints of every changed triangle, lie within the tolerance of **the sampled grid's trilinear surface** (`mesh_simplify.py:222-229`, `marching_cubes.py:154-181`). It is a guarantee against the grid, not against the formula, checked at probe points, on the field value rather than true distance. The grid's own error (section 3) adds to it and nothing bounds that. `tolerance` defaults to `None`, so no simplification runs unless asked for.

---

## 2. Would a shared voxelised domain be faster? Measurements

### 2.1 One full-grid sample: time and peak memory (with PRs)

Scenes: a bracket (rotated box, cylinder cut, cylinder boss) and a gyroid lattice (8 mm period, clipped by a sphere) in a 50 mm box; the heat exchanger's wall and housing (165 mm long, so 512×284×337 at "512"). Sampled through `scene_sampling.sample_grid`, one process per row. Load 1.9–2.8. Script: `gap_fill/sample3.py`.

| Scene | Size | Points | GPU warm | GPU first call | GPU peak RSS | CPU | CPU ns/point | CPU peak RSS |
|---|---|---|---|---|---|---|---|---|
| Bracket | 128³ | 2.1M | 0.002 s | 0.41 s | 98 MB | 0.11 s | 52 | 436 MB |
| | 256³ | 16.8M | 0.008 s | 0.42 s | 266 MB | 0.87 s | 52 | 1.9 GB |
| | 512³ | 134M | 0.075 s | 0.50 s | 1.2 GB | 7.6 s | 57 | **13.0 GB** |
| Gyroid lattice | 128³ | 2.1M | 0.002 s | 0.40 s | 99 MB | 0.085 s | 40 | 441 MB |
| | 256³ | 16.8M | 0.007 s | 0.42 s | 267 MB | 0.65 s | 39 | 1.9 GB |
| | 512³ | 134M | 0.074 s | 0.50 s | 1.2 GB | 5.9 s | 44 | **13.1 GB** |
| Heat exchanger | 128 | 0.78M | 0.002 s | 0.42 s | 85 MB | 0.24 s | 300 | 280 MB |
| | 256 | 6.2M | 0.009 s | 0.42 s | 147 MB | 1.9 s | 310 | 908 MB |
| | 512 | 49M | 0.049 s | 0.47 s | 515 MB | 15.4 s | 314 | 4.8 GB |

- The grid is float32: 8, 64 and 512 MB at 128³, 256³ and 512³.
- The GPU's first call is 0.4–0.5 s of shader compilation whatever the size.
- **The CPU path peaks at about 97 bytes per point** because it builds the whole point list before evaluating. A 512³ sample needs 13 GB. This is a defect, not a property of the formula.
- The heat exchanger is six times slower per point on the CPU than the bracket: raw-NumPy `CustomSDF`, on one thread.

### 2.2 Per stage, with evaluation accounting

Scene: the library's own grid-sampling benchmark scene (a gyroid-filled box, sphere, cylinder and torus) with a build volume and two colours. "Sampling" is time inside `sample_grid`. Script: `pipeline_bench/bench.py`.

**On main** (CPU / GPU, seconds):

| Stage | 128 | 256 | 512 | Sampling's share |
|---|---|---|---|---|
| Mesh + STL, no tolerance | 0.28 / 0.20 | 1.63 / 0.79 | 9.07 / 3.85 | CPU 37–63%, GPU 2–9% |
| 3MF, two colour groups | 0.83 / 0.77 | 4.05 / 3.09 | 18.7 / 13.0 | small; writer-bound |
| Voxeliser | 0.29 / 0.023 | 2.35 / 0.16 | over 14 GB / 1.35 | CPU most; GPU 10–17% |
| Overhang analysis (fixed 64³) | 0.042 / 0.015 | same | same | — |
| Feature-size check (256³) | — | 42.1 / 41.4 | — | 2.4 s of 42 |
| Lattice metrics | 7.1 / 6.3 | 118 / 116 | over 14 GB on both | 5.4 s of 118 (CPU) |

**With PRs**, the stages they change (CPU / GPU, seconds; `gap_fill/integ_stages.jsonl`):

| Stage | 256 | 512 | Note |
|---|---|---|---|
| Sample (4 objects, 6.2M / 49M points) | 0.49 / 0.005 | 4.1 / 0.17 | CPU 79 ns per point, was 133 |
| Mesh + STL | 1.24 / 0.76 | — | |
| 3MF | 1.69 / 1.14 | 9.1 / 4.7 | was 4.05 / 3.09 and 18.7 / 13.0 |
| Feature-size check | 2.6 / 1.2 | — | was 42 |
| Voxeliser | 1.79 / 0.12 | — | |
| Lattice metrics | 112 / 103 at 256; 5.7 / 5.0 at 128 | — | peak 9.4 / 8.2 GB; `edt` did not move it |

**Export with simplification** (CPU code on either backend; a stated tolerance, since the default is none):

| Size | Faces in | Tolerance | Simplify, main | Simplify, with PRs | Faces out | Surface area change |
|---|---|---|---|---|---|---|
| 128 | 442k | 0.05 mm | 6.9 s | — | 301k | +0.1% |
| 128 | 442k | half a voxel | 5.2 s | — | 41k | **+12.0%** |
| 256 | 1.86M | 0.05 mm | 24.2 s | 22.7 s | 301k | +1.8% |
| 256 | 1.86M | half a voxel | 27.1 s | 26.0 s | 100k | +7.2% |
| 512 | 7.46M | 0.05 mm | 95.4 s | 96.8 s | 400k | +2.4% |
| 512 | 7.46M | half a voxel | 102 s | — | 312k | +3.8% |

Simplification is 97–99% of export time when it runs, about 13 µs per input face. Volume stays within 0.8%; area does not.

### 2.3 The direct test: a shared-grid prototype

One sample on the export grid, with every later `sample_grid` call answered by trilinear lookup from it (main; sample + mesh/STL + voxelise + overhang analysis):

| Size | CPU, separate | CPU, shared | GPU, separate | GPU, shared |
|---|---|---|---|---|
| 256 | 4.02 s | 2.26 s (1.8× faster) | 0.96 s | 1.68 s (1.75× **slower**) |
| 512 | voxeliser could not finish | 14.9 s, 11.9 GB | 5.2 s | 9.3 s |

Agreement with each consumer's own sample:

| Output | From a 128 grid | From 256 | From 512 |
|---|---|---|---|
| Mesh | identical | identical | 4 faces of 7.46M differ |
| Voxel solid volume | +3.0% | +0.98% | +0.28% |
| Overhang voxels (own: 17,064) | 17,029 | 17,032 | 16,905 |
| Thin-solid voxels (own: 3,598) | **50** | 1,449 | 3,125 |
| Lattice porosity (own: 0.478 / 0.477) | 0.436 | 0.467 | — |

A shared grid is safe for export, voxel volume and overhangs. It is not safe for thin-feature or lattice measurements unless it is at least as fine as that consumer's own grid.

### 2.4 Redundancy

For STL + 3MF + voxeliser + overhangs + feature check + lattice metrics, the workflow evaluates **12.6–34×** the points of one export grid (34× at 128 because the feature check is fixed at 256; the 512 figure includes a computed lattice term). Most of that is different boxes and spacings, not duplicates. All sampling together is 11.8 s of 168 s on the CPU (7%) and 0.25 s of 162 s on the GPU (0.16%) at 256, on main.

### 2.5 Renderer, edits, physics, voxeliser (with PRs)

Scenes: `prims` (3 objects), `csg` (one part, 28 CSG operations), `lattice` (gyroid, 8 mm period, 60 mm cube), `many` (216 primitives). 640×360, supported 256³ grid, GPU. Load 4–7 (the first run started at load 31). Scripts: `grid_vs_formula/`.

| Scene | Formula: primary trace | 256³ grid | Grid + detail ×4 | Grid depth error, mean / p99 |
|---|---|---|---|---|
| `prims` | 0.45 ms | 1.33 ms | 2.98 ms | 0.024 / 0.11 mm |
| `csg` | 4.90 ms | **1.88 ms** | 2.65 ms | 0.038 / 0.16 mm |
| `lattice` | 2.19 ms | 3.03 ms | layer dropped after a 38.8 s bake | 0.14 / 4.2 mm |
| `many` | 1.48 ms | 2.07 ms | 3.10 ms (78.9 s bake, +758 MiB) | 0.20 / 6.3 mm |

**Edit to next frame** (960×540, formula / 256³ grid):

| Scene | Parameter edit | Object added or removed |
|---|---|---|
| `prims` | 3.0 / 33.7 ms | 11 / 44 ms |
| `csg` | 12.2 / 46.5 ms | 20 / 61 ms |
| `lattice` | 5.7 / 31.1 ms | 13.5 / 42 ms |
| `many` | 16.7 / 552 ms | 45 / 573 ms |

- A 256³ bake takes 0.013–0.5 s on the GPU and **0.8–59 s on NumPy**; without a GPU the cache is not interactive.
- **Grid edits:** offset and shell 7–16 ms, within 0.12 voxel. `bool_subtract` 1.19 s. Fillet 2.70 s and smoothen 1.7–1.9 s, up to 0.39 voxel off; a one-voxel Gaussian up to 0.79 voxel off and erases plates up to 1.25 voxels thick.
- **Physics:** voxelising the formula is 0.01–0.7% of an FEA or topology run on the GPU and 4.5% on the CPU. `solve()` already accepts a ready-made `VoxelGrid`.
- **Voxeliser:** reading the baked grid instead of the formula is 3–14× slower on the GPU and disagrees on 0.8–9% of surface voxels.

---

## 3. Which grid representation fits

Scenes as in 2.1 plus a 20 mm sphere and the heat exchanger wall alone. Reference: the NumPy float64 formula. Distances are found by searching along the normal for the sign change, out to 2 voxels. Load 4–5. Full tables: `representation/tables.md`.

### 3.1 Accuracy of a dense grid against the formula (plain trilinear)

| Scene | Samples | Pitch | Grid surface → true: mean / p99 / max (mm) | True surface more than 0.5 voxel from the grid's | True surface with no grid surface within 2 voxels |
|---|---|---|---|---|---|
| Sphere | 256 | 0.196 mm | 0.0003 / 0.0005 / 0.0005 | 0% | 0% |
| Bracket | 256 | 0.196 | 0.0008 / 0.024 / 0.165 | 0.17% | 0.02% |
| Bracket | 512 | 0.098 | 0.0002 / 0.0035 / 0.065 | 0.09% | 0.00% |
| Gyroid | 128 | 0.394 | 0.012 / 0.107 / 0.79 | 1.50% | 1.23% |
| Gyroid | 256 | 0.196 | 0.0018 / 0.027 / 0.21 | 0.54% | 0.41% |
| Gyroid | 512 | 0.098 | 0.0005 / 0.0054 / 0.125 | 0.31% | 0.20% |
| Heat exchanger wall | 128 | 1.30 | 0.38 / 2.6 / 2.6 | 77% | 73% |
| Heat exchanger wall | 256 | 0.646 | 0.138 / 1.18 / 1.29 | **25%** | **23%** |
| Heat exchanger wall | 512 | 0.323 | 0.0086 / 0.072 / 0.64 | 0.76% | 0.40% |

- **Smooth surfaces:** second-order error, about 0.002 voxel at 256.
- **Sharp edges:** the worst case stays at 0.7–0.85 voxel at every resolution.
- **Thin features** (synthetic tilted slab and rod, 128 samples): a sheet is fully connected from 1.0 voxel and keeps 99% of its width from 1.5; a strut is connected from 1.5 and keeps 90% of its width at 2.0 and 96% at 3.0. An axis-aligned slab of half a voxel vanishes outright in three of four placements.
- **The renderer's smoothstep lookup is first-order:** 0.058 voxel mean and 0.17 max on a sphere at every resolution from 64 to 512, about 35× the trilinear mean at 256. The simplifier reads the same array with plain trilinear, so the picture and the exported mesh disagree.
- **Normals:** plain trilinear with a one-voxel tap matches the formula on smooth surfaces (0.0005°); smoothstep is 100× worse. On the 0.5 mm wall at 256 the error is 15° mean for grid and formula alike: it comes from the tap size.

### 3.2 The existing detail bake, over a 256 grid

| Scene | Factor | Total memory | Dense grid at the same fine pitch | Bake | True surface with no grid surface within 2 voxels |
|---|---|---|---|---|---|
| Sphere | 2 | 127 MB | 509 MB | 1.1 s | 0% (**0 bricks kept; no effect**) |
| Sphere | 4 | 275 MB | 4.1 GB | 3.9 s | 0% |
| Gyroid | 4 | 908 MB | 4.1 GB | 11 s | 0.06% |
| Gyroid | 8 | 3.9 GB | 32 GB | 46 s | 0.01% (over the 2 GiB default cap, so dropped by default) |
| Heat exchanger | 4 | 399 MB | 1.5 GB | 4.7 s | 0.86% (18% without) |
| Heat exchanger wall | 4 | 259 MB | 857 MB | 2.9 s | 0.08% (23% without) |

It works: because bricks are sampled from the formula, walls the coarse grid lost come back. But it is render-only, slower to trace than both other modes (section 2.5), and factor 2 does nothing on smooth surfaces.

### 3.3 Memory by representation (MB)

Sparse figures are computed from measured block counts: 8³-cell blocks within 3 voxels of the surface, stored as 9³ samples plus a flat index.

| Scene | Samples | Dense float32 | Sparse float32 | Sparse float16 | The mesh itself *(estimate)* |
|---|---|---|---|---|---|
| Sphere | 512 | 512 | 48.5 | 24.7 | 27 |
| Sphere | 1024 | 4,096 | 196 | 102 | 108 |
| Gyroid | 512 | 512 | 179 | 90 | 148 |
| Gyroid | 1024 | 4,096 | 885 | 446 | 593 |
| Heat exchanger | 512 | 187 (its own box) | 62 | 31 | 81 |
| Heat exchanger | 1024 | 1,491 | 391 | 197 | 340 |

Sparse blocks beat dense 21× on a simple solid at 1024 and 4–5× on lattice parts. A narrow-band grid of a lattice is about the size of its mesh.

### 3.4 What the GPU can address (this machine)

- Grids are bound as storage buffers of `f32`, never 3D textures.
- Storage-binding limit 4,294,967,295 bytes; 31 storage buffers per stage; 3D textures up to 2048; `shader-f16` present.
- Bound and read back: 256³, 512³, 768³, 1023³. **1024³ fails** (4 GiB, one byte over).
- At WebGPU's default limits (128 MiB binding) a dense float32 grid tops out at about 322³ *(computed)*, so 512³ does not fit on a weaker GPU.

### 3.5 Lookup speed against formula speed

| | Lookup, 256 grid | Formula |
|---|---|---|
| GPU, points generated on the GPU (ns per point) | 0.89–1.08 | 0.50–0.56 (sphere, bracket, gyroid); 0.99–1.05 (heat exchanger) |
| GPU, points uploaded | 8.3–15 | 3.1–6.7 |
| NumPy | 101–118 (`scipy.ndimage.map_coordinates`), 181–211 (plain trilinear), 232–258 (the scene grid's lookup) | 15 (sphere), 49 (bracket), 37 (gyroid), 388 (heat exchanger) |

### 3.6 Recommendation on representation

1. **The formula stays the authority.** A grid is a derived cache with a declared pitch.
2. **Dense float32, vertex-sampled, cubic cells** for the shared domain in step 4. It is what the exporter, the simplifier and `GridSDF` already use; up to 512-equivalent it fits memory and one GPU binding on this machine.
3. **Size the pitch from the smallest feature, not the box:** at most half the minimum wall, a third for struts. The heat exchanger then needs about 0.16–0.25 mm, which is 1024-equivalent.
4. **Past 512, do not go dense.** If that need becomes real, grow the detail bake's layout into a two-level structure the mesher can read, rather than a new one.
5. **One interpolant.** Give geometric consumers plain trilinear, or make the renderer use it too.

---

## 4. How this interacts with the current plan

**If the grid is sampled once, how much does evaluator speed still matter?**

- **With a GPU: it already does not.** A 512³ sample takes 0.05–0.08 s. Nothing in plan E changes GPU speed.
- **On the CPU, a single sample costs 0.65–1.9 s at 256³ and 6–15 s at 512³** (with PRs). The feasibility study's Rust evaluator (7–13× on all cores for the heat exchanger's formulas) would bring those to roughly 0.1–0.3 s and 1–2 s *(estimate)*.
- **Against that**, the same CPU workflow waits 23–97 s in simplification and 104–112 s in lattice metrics. The evaluator is not the bottleneck of any measured workflow once #351 is in.
- **Voxel-first would raise the evaluator's importance, not lower it**, for interactive use without a GPU: every edit becomes a full re-bake (0.8–59 s on NumPy at 256³).

| Plan item | Effect of the findings |
|---|---|
| **E2.3–E2.6** (remaining traced formulas) | Unchanged. Its value is one definition per formula, which no grid design replaces: the grid is still baked from the formula. |
| **E3** (`CustomSDF` from one function) | Unchanged, slightly stronger: the heat exchanger is the slowest CPU scene at 310 ns per point. A cheaper first move is marking `HeatExchangerPart` thread-safe so it gets #351's threads. |
| **E4** (Rust CPU evaluator) | Weaker than the feasibility study argued. It saves seconds per sample; the simplifier and lattice metrics cost minutes. Do it after them, or not until CPU-only interactive use is a goal. |
| **The simplifier** | Stronger. It is the largest wait in an export, #347 does not help when a mesh simplifies well, and it already reads the grid, so it would gain nothing from a voxel-first design either. |
| **The Rust package** | Still reasonable as an optional package, but the order inside it should be simplifier first, evaluator second, then marching cubes and the 3MF formatter. |
| **A shared domain (step 4)** | Makes the CPU evaluator matter less (fewer samples per workflow) and gives the Rust buffer opcodes for `GridSDF` one array format to target. |

---

## 5. Costs and risks

### The recommended shared domain (step 4)

- **Accuracy:** none lost when a consumer keeps its own lattice. Lost when a coarser domain is reused for thin-feature or porosity measurements (section 2.3), so that reuse must be refused or warned about.
- **Memory:** one float32 array (64 MB at 256³, 512 MB at 512³), plus owner ids if kept.
- **API:** additive. A `domain=` argument on about a dozen entry points (listed in `consumer_map/map.md` section 5); nothing existing has to change signature.
- **Tests that move:** none if each consumer's default lattice is unchanged. If the consumers are moved onto one convention (vertex samples, cubic cells), the feature-size, voxeliser and lattice-metrics tests move, because cell-centred and vertex grids give different voxel counts.
- **Work thrown away:** none.

### Full voxel-first, for comparison *(estimates unless stated)*

- **Accuracy:** a stated loss. Edges about 0.8 voxel off, features under 1.5 voxels partly lost, the heat exchanger wall needing 1024-equivalent pitch (all measured). Mean render depth error 0.02–0.2 mm at 256 (measured).
- **Memory:** 512 MB per 512³ grid; a sparse structure above that.
- **API:** `Scene`'s hard-coded 256³ grid, `bakeable`, every consumer in section 1.1, and the build-record schema.
- **Goldens:** all 42 golden renders would move if the renderer became grid-first (image RMSE against the formula measured at 0.02–0.12). Export goldens would not, since export is already cut from a grid.
- **Work thrown away:** little. #333's GPU sampling and plan E are still needed, because the grid is baked from the formula. What is thrown away is interactive speed and thin-wall fidelity.
- **Effort:** 6–10 weeks for a sparse narrow-band grid with a mesher, edits and a renderer path, against 1–1.5 for step 4.
- **History:** this was tried once. The Taichi-era renderer made the grid its primary path, and the default was later turned back off because trilinear filtering softened sharp edges (`scene_renderer.py:1167-1175`).

---

## 6. Other things to fix or drop

Detail and evidence: `code_health/README.md`.

### 6.1 Defects found (confirmed by running unless marked)

| Defect | Where |
|---|---|
| `PrintabilityAnalyser(resolution=)` is ignored: 32, 64 and 128 give the same 64³ grid and identical results | `printability.py:148-161` |
| `bakeable` depends on operand order: `Box.intersection(Gyroid(period=2))` is baked and renders with 0.64 mm mean depth error; the reverse is not | `infills.py:20, 49-53` |
| Non-bakeable objects are baked into the grid anyway, so their aliased copy stays in the picture | `scene_sampling.py:24-31` |
| The renderer's smoothstep lookup is up to 0.17 voxel off on the same array the simplifier reads with plain trilinear | `scene_sampling.py:35-87`; `ir/wgsl_scene.py:1254-1300` |
| Fillet and smoothen at 512³: GPU re-distancing returns nothing, silently; the SciPy fallback passed 14 GiB within seconds | `grid_ops.py:259, 318` |
| Detail bake at factor 2 keeps no bricks on smooth surfaces | `grid_store.py:124` |
| Detail bake over 2 GiB is dropped after baking (38.8 s wasted on the lattice) | `grid_store.py:128-132` |
| `GridStore.sample_wgsl` fails above 4,194,240 points per call | `grid_store.py` |
| CPU `sample_grid` builds every point up front: 13 GB peak at 512³ | `scene_sampling.py:196-200` |
| Overhang analysis ignores grid edits and samples the whole build volume, not the part *(read)* | `printability.py:212` |
| Heat-exchanger geometry depends on the backend: scan spacing is 0.2/0.25 mm with a GPU and 0.3 without, giving 2 or 5 island erasers (13.6 mm³ of wall differs). Forcing 0.3 on the GPU is bit-identical to NumPy | `example_heat_exchanger.py:1031-1032, 1074-1075` |
| Micromixer STL differs between NumPy and Metal by about 8,300 triangles; cause not investigated | `Examples/Advanced/` |
| Lattice FEA solves stopped at 1,000 iterations without converging; not investigated | `physics/fea.py` |
| Surface area grows up to 12% under simplification | `mesh_simplify.py` |

### 6.2 The two known issues

- **"The heat exchanger and coral vent examples fail their checks without a GPU."** Partly. With no adapter, reports and STL export work on NumPy for five of six advanced examples (heat exchanger report 13.3 s against 3.6 s on Metal). What fails: every `--render`, and only after the scene is built (52 s for the heat exchanger). The **coral vent test suite** fails because its NumPy branch finds 14,708 surface points where it requires over 20,000 (`Tests/test_coral_vent.py:526-529`). The `heat_exchanger` suite exceeded the audit's 150 s limit without an adapter rather than failing.
- **"Five test suites need a GPU but aren't tagged `needs_gpu`."** The real picture is worse: **no suite carries `needs_gpu` at all** (132 suites: 103 untagged, 23 `gpu`, 5 `slow`, 1 both), so CI's `--exclude-tag needs_gpu` excludes nothing. Of the 126 per-PR suites run with every adapter request made to fail: 115 pass, **6 fail** (`export`, `issue99_grid_edit_export`, `issue89_references_render`, `controls_panel`, `light_env`, `coral_vent`), 2 exceeded 150 s, 3 were not run (pytest missing from the audit environment). Twelve of the passes ran zero checks.

### 6.3 Tests and CI

- Across the 27 GPU-related suites, 718 checks run with an adapter and 306 without; the runner reports the difference as passes.
- The three Slang suites skip in every CI job: no workflow installs `slangpy`.
- `sdf_primitives` (177 checks) tests its own Python copy of the formulas and imports nothing from `fluidform`.
- `test_goldens.py` is outside the suite registry. Nothing measures coverage.
- CI wall times *(from Actions logs, 13 December)*: per-PR 41 min; Windows software rasteriser 1 h 46 min on every PR; lavapipe 16 min; Metal 3 min; weekly 30 min. Fifteen of 126 suites take 82% of the per-PR test time.

### 6.4 Duplicated paths

| Duplicate | Copies | Lines |
|---|---|---|
| "Build a box of points and sample it" | 8 | about 430 |
| "Evaluate at points, GPU else NumPy in chunks" | 4 | about 60 |
| NumPy trilinear grid lookup (two interpolants, three edge rules) | 5 | 132 |
| Thin-feature / local thickness | 3 | 79 |
| Advanced examples re-implementing export, sampling and render staging | 3 + 6 | about 260 |

### 6.5 Dead and deprecated code

- Genuinely dead code is small: 13 definitions (40 lines) referenced nowhere.
- Owed a removal: `Scene.sync_uniforms` and `set_render_tier` ("removed in the next release"), `init` / `ensure_init`, `fluidform.api`, the finder for 23 CamelCase module aliases from 0.2.0, `Scene(rt_enabled, cell_lists)`, the `[wgpu]` extra, the `taichi_step5` suite name.
- The Slang backend is 418 lines nothing in the library imports and no CI job exercises. Install it in one job or move it out.

### 6.6 Docs, API and repository

- `Docs/ARCHITECTURE.md`: lines 386–580 describe the Taichi renderer and state the grid is the unconditional render path; line 344 is an orphaned table; lines 315–322 call `fluidform/physics/` "planned". `Docs/BUGS.md` says nothing is outstanding. `Docs/ROADMAP.md` is stale on sparse grids.
- Names: `analyse` / `optimise_*` / `voxelise` beside `optimize_orientation` / `voxelize`; four names for a file argument; four for sampling density (`resolution`, `cell`, `voxel`, `res`) with defaults of 48, 64, 96 and 128.
- Without an adapter, `closest_point` works while `ray_cast` and `precompile` raise.
- The git pack is 247 MB against 24 MB of tracked files; two `.log` files and five result JSONs are tracked under `CaseStudies/`. 35 remote branches (9 merged); locally about 60 branches and 31 worktrees.
- The main checkout's `.venv` is Python 3.10, below the 3.11 floor, and has no wgpu.

---

## Housekeeping from this study

- The study's own measurements used a local-only branch (`origin/main` + #345–#351); it was never pushed and has been removed. `next_steps_evidence/README.md` says how to rebuild it.
- A scratch directory from the 13 December session (about 15 GB, including the Rust feasibility study's uncommitted timing scripts and logs) was deleted, with the owner's approval, to free the full disk.
