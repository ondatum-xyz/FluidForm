# Evidence for `Docs/plans/next_steps.md`

Scripts and raw output from the study of 14 December 2026. Nothing here is imported by the library or run by the tests.

**Machine:** Apple M4 Mac mini (4P + 6E cores, 32 GB, Metal), CPython 3.12.11, NumPy 2.2.6, SciPy 1.15.3, scikit-image 0.25.2, wgpu 0.31, `edt`, `psutil`. Two unrelated CPU-bound jobs ran throughout. Each log records the load average before and after every timed run.

| Folder | What | Start with |
|---|---|---|
| `lockrun.py` | Runs a command under a machine-wide lock and logs the load, so timed runs never overlap | — |
| `consumer_map/` | Every consumer of SDF values, formula or grid, with `file:line` (read, not run) | `map.md` |
| `pipeline_bench/` | Sampling, per-stage export and checks with evaluation accounting, the shared-grid prototype, the heat-exchanger GPU/CPU comparison. Run on `origin/main` 43ab1ae | `bench.py`, `results.jsonl`, `summarise.py` |
| `gap_fill/` | Three-scene sampling matrix (time and peak RSS), and the pipeline stages again on main + PRs #345–#351 | `run_all.sh`, `sample3.jsonl`, `integ_stages.jsonl` |
| `grid_vs_formula/` | Renderer, edit loop, grid edits, physics, voxeliser: formula against baked grid | `results/*.jsonl`, `png/` |
| `representation/` | Grid accuracy, thin features, detail bake, occupancy and memory, lookup speed, adapter limits, normals | `tables.md` |
| `code_health/` | No-adapter runs of examples and suites, CI durations, duplicates, dead code | `README.md` |

## To rerun

1. An environment with the project's `requirements.txt` plus `psutil` and `edt`.
2. The "with PRs" tree: a worktree of `origin/main` with `perf/printability`, `perf/gpu-eval-buffers`, `perf/simplify-early-stop`, `perf/multigrid-coarse`, `perf/hx-islands`, `perf/export` and `perf/threaded-numpy` merged (only `Docs/CHANGELOG.md` conflicts; keep both sides). Once those PRs are merged, `main` is that tree.
3. Several scripts carry the study's own paths as defaults: the interpreter (`PY` in the shell scripts) and the merged tree (`REPO` in `representation/rep_lib.py`, `INTEG` in `gap_fill/run_all.sh`, `FF_REPO` for `pipeline_bench/bench.py`). Change those first.
4. To run without a GPU: put `code_health/nogpu` first on `PYTHONPATH` (it makes every adapter request fail), or patch `fluidform.ir.wgsl_run.available` to return `False`, which is what the benchmarks do.

Scripts stop when less than 4 GB of disk is free and kill a run above 14 GB of memory, recording it as a lower bound.
