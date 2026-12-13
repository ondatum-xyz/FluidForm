# Code-health audit (evidence)

Worktree `.claude/worktrees/next-steps` at `43ab1ae` (origin/main, v0.5.0 + E2.2). Read-only: nothing in
`fluidform/`, `Tests/` or `Examples/` was changed. Paths below are relative to the repository root.
14 December 2026.

## How this was measured, and its limits

- Machine: Apple M4 (10 cores, 32 GB), Metal adapter. Python 3.12.11, NumPy 2.2.6, SciPy 1.15.3, wgpu 0.31.0.
- **"No adapter"** means `nogpu/sitecustomize.py` first on `PYTHONPATH`: it makes every
  `wgpu.gpu.request_adapter_*` call raise, as wgpu does on a machine with no adapter, so
  `fluidform.ir.wgsl_run.available()` is False. wgpu is still installed and importable. A machine where the
  `wgpu` import itself fails was not tried.
- Every timed run went through `../lockrun.py`. Other agents were measuring on the same machine (load average
  between 4 and 178 at lock entry), so **local wall times are rough**: use the ratios, not the seconds.
  CI times are from the Actions logs and are not affected.
- `pytest` is not in the audit venv, so the three pytest-runner suites (`eos_alsi10mg_material`,
  `certified_bounds`, `issue86_mesh_import_sdf`) did not run in 1b. Their "fail" rows are that, not a finding.
- Dead-code results are whole-word searches, not coverage. "Unused" is reliable; "used" may be a string or a comment.
- The consumer map (`../consumer_map/map.md`) was written against the integration worktree. I checked ten of
  its "Noticed in passing" claims against this worktree (section 3): all ten hold; line numbers differ by a few lines.
- 1a and 1b were each run once.

## Files

| File | What |
|---|---|
| `nogpu/sitecustomize.py` | Hides every wgpu adapter |
| `run_1a.sh`, `run_1a_gpu.sh`, `timed.py` | Advanced examples without / with the adapter |
| `examples_cpu.log`, `examples_gpu.log` | Their output (last 25 lines of each run) |
| `run_1b.sh`, `nogpu_suites.py`, `nogpu_candidates.txt`, `nogpu_rest.txt` | The 126 per-PR suites with no adapter |
| `nogpu_candidates.tsv`, `nogpu_rest.tsv`, `nogpu_*.log` | Result per suite (name, status, seconds); logs hold the failure tails |
| `run_checks.sh`, `count_checks.py`, `check_counts.tsv` | PASS lines printed per suite with and without the adapter |
| `dead_code.py/.tsv`, `dead_attrs.py/.tsv`, `unused_params.py/.tsv` | Section 2 |
| `fn_lines.py` | Line spans of named functions (section 3) |
| `test_stats.py/.tsv` | Lines, assertion and skip counts per test file (section 4; the assertion regex misses some helpers) |
| `suites_dump.py`, `suites.tsv` | The suite registry: name, file, timeout, tags, runner |
| `ci_durations.py`, `ci_durations.tsv`, `ci_job_totals.txt` | Suite seconds from five Actions runs (raw logs not kept) |

---

## 1a. Advanced examples with no adapter

Each non-interactive mode of the six `Examples/Advanced` scripts, once without and (reports and STL only) once
with the Metal adapter.

| Example and mode | No adapter | Metal | Note |
|---|---|---|---|
| heat_exchanger `--report` | 13.3 s, ok | 3.6 s | Same table printed |
| conformal_cooling `--report` | 11.6 s, ok | 12.0 s | |
| conformal_cooling `--stl` | 11.2 s, ok | 10.1 s | 1,886,938 triangles, 94.3 MB, identical size both ways |
| micromixer `--report` | 0.7 s, ok | 0.6 s | |
| micromixer `--stl` | 45.8 s, ok | 3.4 s | 13x slower. File sizes differ: 111,646,884 bytes on NumPy, 111,230,284 on Metal (8,332 triangles apart) |
| manifold `--stl` | **over 230 s, killed** | 76.3 s | 29.5 MB on Metal |
| midsole `--compare` | 0.3 s, ok | 0.3 s | No sampling of the scene |
| coral_vent | no report or STL mode | | `render()` builds the report |
| heat_exchanger `--render --quick` | fails after 52.4 s | not run | Builds the whole scene, then `save_image` raises |
| conformal_cooling `--render --quick` | fails after 0.3 s | not run | |
| coral_vent `--render --quick` | fails after 14.7 s | not run | |
| manifold `--render --quick` | fails after 74.9 s | not run | |
| micromixer `--render --quick` | fails after 0.7 s | not run | |
| midsole `--render --quick` | fails after 0.3 s | not run | |

Every render ends with `RuntimeError: the WGSL renderer can't render this scene (no wgpu adapter)` from
`Scene.render_image` (`fluidform/scene_renderer.py:2536`). There is no CPU renderer, and none of the examples
checks for an adapter before doing the expensive build (52 s for the heat exchanger, 75 s for the manifold).

What this says:

1. The engineering output (reports, STL) of five of the six examples works on NumPy. Two are slow: the
   micromixer STL (13x) and the manifold STL (over 3x, not finished).
2. No picture can be made without an adapter. The failure comes after the scene is built (52 s for the heat exchanger).
3. The micromixer STL is not the same mesh on the two backends. Float32 on the GPU against float64 on NumPy
   is the likely cause; I did not investigate further.

## 1b. The per-PR suites with no adapter

All 126 suites that `ci.yml` runs (everything not tagged `slow`), 150 s limit per suite.

| Result | Count |
|---|---|
| Pass | 115 |
| Fail for a real reason | 6 |
| Over 150 s | 2 (`heat_exchanger`: 43 s on CI; `advanced_renders`: 183-410 s on CI, so its timeout says nothing) |
| Not run (pytest missing here) | 3 |

The six failures:

| Suite | Why | Where |
|---|---|---|
| `export` | `Scene.precompile()` raises with no adapter. It is the first call of the first test, so the whole STL/3MF export suite stops, though export itself needs no GPU | `fluidform/scene_renderer.py:2452-2457`, `Tests/test_export.py:79` |
| `issue99_grid_edit_export` | `Scene.render()` raises | `Tests/test_issue99_grid_edit_export.py:248` |
| `issue89_references_render` | `Scene.ray_cast()` raises: it has no NumPy path, while `closest_point` does | `fluidform/scene_renderer.py:1466` |
| `controls_panel` | `WgpuOverlay` asks for a device | `fluidform/ir/wgsl_run.py:103` |
| `light_env` | Its guard tests that `wgpu` imports, not that an adapter exists | `Tests/test_light_env.py:34-40` |
| `coral_vent` | S7's NumPy branch samples 200,000 points and then requires more than 20,000 on the surface; it gets 14,708. The branch cannot pass as written | `Tests/test_coral_vent.py:526-529` |

**No CI job runs this configuration.** The self-hosted Mac has an adapter (the `gpu` suites take the same time in
`ci.yml` as in `gpu-metal.yml`). The only adapter-less job is `fork` in `ci.yml`, and the repository has had no
fork pull request (`gh pr list --state all` shows no cross-repository PR), so it has never run. `setup.cfg:64-65` promises "Without a
GPU adapter the geometry still builds, evaluates and exports on NumPy"; the six failures above are what that
promise currently costs.

**Passing by skipping.** For the 27 suites that are tagged `gpu` or are in the software-GPU job's list, I counted
PASS lines (`check_counts.tsv`):

- With the adapter: 718 checks. Without: 306 (43%).
- Twelve suites report PASS having made **no check at all**: `wgsl_path` (46 checks with the adapter),
  `wgsl_viewer` (48), `wgsl_editor` (36), `wgsl_grid` (17), `wgsl_headless` (16), `wgsl_march` (15),
  `emissive_nee` (15), `wgsl_printability` (12), `wgsl_refs` (11), `wgsl_hdri` (8), `wgpu_overlay` (8),
  `wgsl_thin_wall` (5). `emissive_nee` does not even print the word SKIP.
- Outside that list the same happens to `sdf_ir_wgsl_scene` (83 s on CI, 0.3 s here), `grid_store` (47 s, 2.9 s)
  and `sdf_ir_wgsl` (3.5 s, 0.2 s).
- The runner has a "skipped" count, but a suite that exits 0 after skipping everything is counted as passed
  (`Tests/run_tests.py:933-990`). Every CI summary reads "0 skipped".

## 2. Dead code

Little of it. The library is 37,968 lines in 97 files.

| Kind | Amount | Examples |
|---|---|---|
| Definitions nothing mentions | 13, 40 lines | `ir/formulas.py:56 round_cone`, `:229 death_star` (traced formulas with no node yet), `controls/widgets.py:53 progress_bar`, `vec.py:103 Vec.norm_sqr`, `scene_io.py:58 _list_to_vec`, `fluid_system.py:9 SMOOTH_K` |
| Definitions only tests mention | 14, 115 lines | `controls/loading.py:83 TimingStore` (41 lines), six more traced formulas in `ir/formulas.py` (E2 work in progress, not dead) |
| Definitions only the docs mention | 12, 78 lines | Mostly public material presets and `Thread.print_spec`: public API, keep |
| Attributes written and never read | 7 | `scene_renderer.py:268-269 curr_up, curr_fov`; `:742-743 active_theme_diffuse/specular`; `fluid_system.py:22 num_cells` |
| Parameters the body ignores | 21 (`unused_params.tsv`), of which these matter | `Scene(rt_enabled, cell_lists)`, `PrintabilityAnalyser(resolution)` (the docstring calls it configurable; the grid is fixed at 64), `optimize_orientation(seed)`, `Scene.render(t)`, `Scene.set_render_tier(tier)` |

Compatibility code that is alive but owed a removal:

| What | Where | State |
|---|---|---|
| `Scene.sync_uniforms`, `Scene.set_render_tier` | `scene_renderer.py:2420-2450` | Both docstrings say "Will be removed in the next release" |
| `fluidform.init()`, `ensure_init()` | `_runtime.py` (36 lines) | Deprecated no-ops |
| `fluidform.api`, `fluidform.controls_window` | 12 + 5 lines | Alias modules |
| CamelCase module finder (names from before 0.2.0) | `__init__.py:87-132` | 45 lines on every import |
| `[wgpu]` extra | `setup.cfg` | Same three packages as the core install |
| `rt_tile`, `_rt_tile_res`, `_rt_compiled` | `scene_renderer.py:841-845` | Comment says the WGSL renderer does not read them |
| `window_title.py` | 120 lines | Docstring describes Taichi's GGUI window; still called at `scene_renderer.py:656`. Needs a read to see what it does for the wgpu window |
| Slang backend | `ir/slang_emit.py`, `ir/slang_run.py`, 418 lines | Nothing in the library imports it; its three suites skip everywhere (section 4) |

Taichi is still named in 26 library files (comments and error text), 148 times in the changelog and 28 in the roadmap.

## 3. Duplicated paths

Spot-checks of `../consumer_map/map.md` ("Noticed in passing") against this worktree: items 1, 2, 4, 5, 6, 7, 11,
12, 13 and 14 were read in the source and hold (for 7 I read five of the seven lookups). Line counts below are from `fn_lines.py`.

| Duplicate | Copies | Lines | Differences that matter |
|---|---|---|---|
| "Evaluate this tree at these points: GPU if there is one, else NumPy in 1M chunks" | `physics/fea.py:541-553 _distance` (13), `production.py:226-236 _evaluate` (11), `GeometryObject.evaluate`, `scene_sampling._evaluate_points`; 15 `wgsl_run.available()` branches in the library | ~60 | The first two are the same text. Neither uses the `sample_grid_union` fast path, so both upload every point |
| "Make a box of points and sample it" | `scene_sampling.sample_grid` (49), `marching_cubes._sampling_grid` (50), `SceneVoxelizer._compute_bounds` + `voxelize` (71), `fea.voxelise` (29), `lattice_metrics._region_and_sdf` (39), `production._check_tree` (93), `PrintabilityAnalyser._sample_sdf` (6), `Scene.freeze_fluid` (92) | ~430 | Three boxes, two node conventions, five default resolutions (48, 64, 96, 128, auto). 27 `np.meshgrid`/`np.mgrid` sites in 18 library files |
| Trilinear lookup of a grid (NumPy) | `scene_sampling.grid_values` (53), `marching_cubes._trilinear` (21), `ir/numpy_eval._trilinear` (13), `ir/grids.sample_volume` (24), `physics/view.field_at` (21) | 132 | Two are smoothstep, three linear; edge rule is 100.0, clamp, or 0. Two more copies in WGSL |
| Thin-feature / local thickness | `printability._thin_mask` (30), `production._thin` (13), `lattice_metrics._local_thickness` (36) | 79 | `distance_transform_edt` is called from 10 library files, 9 times in `production.py` |
| Marching cubes call + mesh assembly | `marching_cubes.py:80, 174`, `lattice_metrics.py:241`, `medical/scan.py:141, 238, 348`, `scene_renderer.py:1759` | 7 sites | |
| Examples re-implementing the library | `export_stl` in conformal_cooling (18), manifold (21), micromixer (25); `sample_grid`/`_evaluate`/`_backend` in heat_exchanger (35); `_backend` in coral_vent (7); `render()` in all six (129) | ~260 | None of the six calls `MarchingCubes`. Their STL files have no simplification and no build record. `Tests/test_advanced_renders.py` exists only to check the six `render()` copies agree (section 5) |
| Test scaffolding | 123 test files define their own `_assert`/`check` (four signatures); 31 files carry their own "wgpu unavailable" skip block; 129 script suites, 3 pytest, 4 unittest | roughly 1,000 (estimate) | The skip blocks are where "pass with no checks" comes from |

The traced formulas (`ir/formulas.py`, E2) are already removing the largest old duplicate, the per-primitive NumPy
and WGSL code. The Slang emitter is a third backend outside that work.

## 4. Weak tests

Most suites assert on behaviour and numbers; only 19 assertions in the whole of `Tests/` are "this string is in the
source". The weak spots are structural:

| Weakness | Evidence |
|---|---|
| A suite that skips everything counts as passed | Section 1b: 12 suites, 0 checks, PASS |
| Three suites never run anywhere | `sdf_ir_slang`, `sdf_ir_slang_targets`, `sdf_ir_slang_scene` print SKIP and pass in 0.1 s in every CI job; no workflow installs `slangpy` |
| The NumPy fallback is never run in CI | Section 1b: six failures nobody has seen |
| `sdf_primitives` tests a copy | `Tests/test_sdf_primitives.py`: 750 lines, 177 checks, 0.0 s. Its header: "Each primitive's signed-distance formula is replicated in Python". It imports nothing from `fluidform`; it reads `primitives.py` and `infills.py` as text twice (`:602`, `:644`). The library's formulas can change without it noticing |
| Dearest suite, least checked | `advanced_renders`: 183-410 s per run for 13 assertions, all on staging attributes (resolution, mode, background) with `save_image` stubbed (`Tests/test_advanced_renders.py`) |
| Golden images are outside the registry | `Tests/test_goldens.py` runs only as a separate pytest step in the two GPU workflows; `run_tests.py` does not know it |
| Unused tags | `needs_gpu`, `macos`, `timing` are documented (`Tests/run_tests.py:57-61`, `Docs/TESTING.md`) and passed to every CI job, but no suite carries them. 103 of 132 suites have no tag |
| No coverage number | Nothing measures which library lines the 132 suites reach |
| Names that mislead | `test_taichi_step5.py` (suite `taichi_step5`) tests scene queries without Taichi; `Tests/goldens/sdf/ir_nodes_taichi_reference.npz` is still the reference for `test_sdf_ir_nodes.py` |

## 5. CI durations

From five runs on 13 December (`ci_durations.tsv`, `ci_job_totals.txt`).

| Workflow, job | When | Wall | Suite seconds |
|---|---|---|---|
| `ci.yml` on a PR: package, 2 smoke, tests py3.14, tests py3.11 | every PR push | 41 min, one after another on the one Mac | 1,125 + 1,133 |
| `ci.yml` on main: tests py3.14 | every merge | 23 min | 1,367 |
| `gpu-software.yml`, D3D12 (WARP) | every PR, drafts too | **1 h 46 min** | 3,043 suites + 3,201 goldens |
| `gpu-software.yml`, Vulkan (lavapipe) | every PR | 16 min | 554 + 359 |
| `gpu-metal.yml` | merges, Sundays | 3 min | 109 |
| `weekly.yml`, 4 shards | Sundays | 30 min | 1,674 |

- The slowest check on every PR is the Windows software-rasteriser job, at 90-108 minutes over the last ten runs.
  `issue174_grid_plate` alone is 706 s there (8 s on the Mac), `wgsl_path` 425 s, and the goldens 53 minutes.
- In the per-PR test job, 15 of 126 suites take 82% of the time (1,115 of 1,367 s). Median suite: 1.4 s.

| Suite | Seconds (PR run / main run) | Share of the main run |
|---|---|---|
| `advanced_renders` | 214 / 410 | 30% |
| `issue312_medical` | 54 / 128 | 9% |
| `sdf_ir_wgsl_scene` | 101 / 83 | 6% |
| `coral_vent` | 63 / 59 | 4% |
| `wgsl_finishes` | 68 / 59 | 4% |
| `conformal_cooling`, `grid_store`, `coral_cores`, `issue114_s5_topology`, `heat_exchanger` | 43-50 each | 17% |

- `advanced_renders` and `issue312_medical` doubled on the main run. A push to main also starts `gpu-metal.yml`
  on the same machine, which is the likely cause (not checked).
- A PR runs the full suite twice (py3.11 with minimum versions, py3.14), 38 of the 41 minutes.
- The `gpu`-tagged suites run three times on a merge: in `ci.yml`, in `gpu-metal.yml` and in `gpu-software.yml`.
- The weekly run's longest suite is `manifold` at 542 s (a third of the weekly total).
- The cron for the weekly run is 03:00 UTC; it started at 17:01, queued behind other work on the one runner.

## 6. API consistency

96 public names (82 classes, 13 functions).

| Inconsistency | Detail |
|---|---|
| Spelling | British: `analyse`, `analyse_lattice`, `optimise_for_production`, `optimise_topology`, `voxelise`, `PrintabilityAnalyser`. American: `optimize_orientation`, `SceneVoxelizer.voxelize`, `voxelize_mesh`, `normalized`, `center` (44 parameters), `color`. `physics.voxelise` and `SceneVoxelizer.voxelize` do the same job under two spellings |
| Where exports live | STL and 3MF are static methods of a class (`MarchingCubes.export_sdf_to_stl(scene, filename)`); STEP and images are `Scene` methods (`scene.export_step(path)`, `scene.save_image(path)`); scene files are functions (`scene_io.save_scene`) |
| File argument name | `filename` (3), `path` (9), `file_path` (1), `base_filename` (1) |
| Sampling density | `resolution` (14 signatures), `cell` (10), `voxel` (5), `res` (3). Defaults: 128 export, voxeliser and lattice metrics; 96 FEA; 64 overhangs (and ignored); 48 topology and lattice grading; automatic for feature size. Export takes `resolution` or `voxel`; physics takes `resolution` or `cell` for the same idea |
| Tolerance | `tolerance` (7) and `tol` (2) |
| Return of an export | `export_step` returns bool; `MarchingCubes.export_*` do not |
| Checks | `Scene.check_min_feature`, `PrintabilityAnalyser(scene).analyse()`, `check_production(obj)`, `analyse_lattice(target)`, `physics.analyse(parts, case)`: five entry styles (method, class, function on an object, function on a scene or object, function on parts) |
| No-adapter behaviour | `closest_point` and `surface_normal` work on NumPy; `ray_cast`, `precompile`, `render`, `render_image` raise `RuntimeError`. `precompile` is documented as an optimisation, so a script that calls it cannot run headless on a GPU-less machine |
| Grid edits | Seen by export, the voxeliser and lattice metrics; not by overhang analysis, physics, `closest_point` or scene files (consumer map, item 15) |

## 7. Repository hygiene

| Item | Fact |
|---|---|
| Size | 485 tracked files, 24 MB. The pack is 247 MB: ten times the tree, so history holds large files since removed |
| Largest tracked | `Examples/Models/Stanford_Bunny_sample.stl` 5.6 MB; `Renders/Dark.png` 2.1 MB, `Light.png` 1.7 MB; `CaseStudies/micromixer/images/` 3.9 MB |
| Generated files tracked | `CaseStudies/micromixer/organic/organic_design.log`, `organic_validate.log` and five result `.json` files |
| `.gitignore` | Still lists `imgui.ini` ("Written by Taichi GGUI") and `shader_cache` |
| Root | `main.py` is a 20-line shim that loads the heat exchanger example under the name `main`, kept for `Renders/` and `Tests/` |
| Docs | `Docs/ROADMAP.md` is 1,426 lines and stale on sparse grids (consumer map, item 16); `Docs/plans/` holds finished plans (`taichi_removal.md`, `after_0.2.0.md`, `3c_test_mapping.md`, `0.4.1.md`) beside live ones; `Docs/plans/advanced_examples_review_renders/` is 10 PNGs |
| Stale comments | `grid_ops.py:18` cites `Scene._safe_grid_fetch`, which no longer exists; `scene_renderer.py:1153-1155` describes Phase 6 behaviour that was reversed; `Tests/test_sdf_primitives.py:17` tells the reader to pass `--suite`, a flag the runner does not have |
| Benchmarks | Six `bench_*.py` scripts in `Tests/` and `Tests/bench/`; none runs in CI and none records a baseline |
| `requirements.txt` | A pinned snapshot of one environment, separate from `setup.cfg`; nothing checks they agree |
| Branches | 35 remote branches, 9 already merged; 12 open PRs, 7 of them the `perf/*` set from 13 December. Locally: 60 branches (35 merged) and 31 worktrees under `.claude/worktrees` |
| TODO/FIXME | None in `fluidform/`, `Tests/` or `Examples/` |

---

## Prioritised list

Effort: S = under a day, M = days, L = a week or more. Ordered by value for effort.

| # | Do | Why (evidence) | Effort |
|---|---|---|---|
| 1 | Make a suite that ran no checks report SKIP, and make CI fail if a suite it expected to run skipped | 12 suites pass with 0 checks without an adapter; 3 Slang suites pass with 0 checks everywhere; CI always prints "0 skipped" (1b, 4) | S |
| 2 | Add one no-adapter job (the 126 suites with adapters hidden; about 16 minutes of suite time here under load) and fix the six failures | The documented NumPy fallback has never run in CI; `export` cannot start, `coral_vent` S7 cannot pass (1b) | M |
| 3 | Replace `advanced_renders` with a shared `render()` staging helper for the six examples, checked once | 183-410 s per run, 16-30% of the per-PR test job, for 13 attribute checks; also removes 129 duplicated lines (4, 5, 3) | S |
| 4 | Take the D3D12 (WARP) job off the per-PR path: run it on merge and weekly, or cut it to the grid check and a few suites | 90-108 minutes on every PR against 16 for Vulkan and 41 for the Mac jobs (5) | S |
| 5 | Make `precompile()` return quietly, and give `ray_cast` a NumPy path or a clear early error; let the examples fail before building when there is no adapter | Scripts die on GPU-less machines for a call that is only an optimisation; the heat exchanger builds for 52 s first (1a, 1b, 6) | S |
| 6 | One "evaluate these points" helper and one "sample this box" helper, used by FEA, production, lattice metrics, printability, the voxeliser and `freeze_fluid` | ~490 lines in 12 copies with different boxes, conventions and no shared fast path (3). This is the same step the consumer map needs for a shared domain | M |
| 7 | Port the three example `export_stl` copies to `MarchingCubes`, or state why not | 64 lines; the manifold STL does not finish in 230 s on NumPy and the micromixer STL differs between backends (1a, 3) | M |
| 8 | Point `sdf_primitives` at the library's formulas (the traced ones in `ir/formulas.py`) instead of its own copies | 177 checks that cannot fail when the library changes (4) | S |
| 9 | Remove what is marked for removal: `sync_uniforms`, `set_render_tier`, `init`/`ensure_init`, the ignored `Scene` arguments, the dead `rt_*` state; make `PrintabilityAnalyser(resolution)` work or drop it | Docstrings promise removal "in the next release"; `resolution` is documented and ignored (2) | S |
| 10 | Decide on the Slang backend: install it in one CI job, or move it out of the package | 418 library lines and 3 suites that no job exercises (2, 4) | S |
| 11 | One trilinear lookup with a stated edge rule and interpolation | 5 NumPy copies, 132 lines, 2 interpolants, 3 edge rules; the simplifier and the renderer disagree on the same samples (3) | M |
| 12 | Settle names before 1.0: one spelling, one density argument, one file argument, exports in one place; keep the old names as aliases for a release | Section 6 | M |
| 13 | A shared test helper module (`_assert`, the adapter guard, scene builders); register `test_goldens.py`; drop or use the three unused tags; rename `taichi_step5` | 123 copies of the assert helper and 31 skip blocks (3, 4) | M |
| 14 | Housekeeping: delete merged branches and stale worktrees, archive finished plans, untrack the two `.log` files, prune the roadmap, drop Taichi lines from `.gitignore` | Section 7 | S |
| 15 | Measure coverage once (per-PR suites, with and without the adapter) | Nothing says which library lines the suites reach; the dead-code scan here is by name only (2, 4) | S |

Not recommended now: chasing the 40 lines of truly unused definitions on their own (fold into item 9), and
rewriting history to shrink the 247 MB pack (disruptive for 12 open PRs).
