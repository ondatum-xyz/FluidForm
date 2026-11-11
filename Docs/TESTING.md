# FluidForm — Testing Guide

## Running Tests

```bash
# Run all suites (each in a fresh subprocess)
python Tests/run_tests.py

# Run a specific suite (partial name match)
python Tests/run_tests.py undo_stack
python Tests/run_tests.py pipe_network

# List all registered suites
python Tests/run_tests.py --list

# Stop on first failure
python Tests/run_tests.py --fail-fast

# Show full stdout per suite
python Tests/run_tests.py --verbose
```

New suites must be registered in `Tests/run_tests.py` (`SUITES` list) to appear in `run_tests.py`.
They can always be run directly: `python Tests/test_<name>.py`.

---

## Taichi Initialisation Rules

Every test file that touches GPU kernels must call `ti.init(arch=ti.cpu)` **once at module level**.
Tests that are pure Python (no kernels, no Scene) must **not** call `ti.init` — Taichi 1.7.x raises an error on double-init within the same process.  Pure-Python tests are safe to run with pytest directly.

---

## Current Test Inventory

| Suite name (run_tests.py) | File | What it covers | GPU? |
|--------------------------|------|----------------|------|
| `sdf_primitives` | `test_sdf_primitives.py` | SDF sign + distance for all 28+ primitive types | No (CPU Taichi) |
| `scene_sdf` | `test_scene_sdf.py` | BVH vs. linear scan agreement; CSG composition | CPU |
| `sdf_ir` | `test_sdf_ir.py` | SDF IR prototype: NumPy and Taichi backends vs existing SDFs, compile cache, bounds, Lipschitz | CPU |
| `sdf_ir_routing` | `test_sdf_ir_routing.py` | SDF IR phase 2: operators build IR; IR-routed `.SDF` bit-identical to the closures | CPU |
| `sdf_ir_render` | `test_sdf_ir_render.py` | SDF IR phase 3: IR-certified BVH bounds, twist/shear step guard vs a brute-force march, rerouted CSG compositions, live edits without recompiles | CPU |
| `visibility_pass` | `test_visibility_pass.py` | G-buffer: vis_id, vis_depth after ray march | CPU |
| `shading_pass` | `test_shading_pass.py` | Shading q0 pixel correctness; NaN/Inf guards | CPU |
| `shading_compile_perf` | `test_shading_compile_perf.py` | Cold/warm JIT compile budget | GPU |
| `shading_q1` | `test_shading_q1.py` | Full q1 shading; glass, reflections, shadows | CPU |
| `q1_optimizations` | `test_q1_optimizations.py` | Roughness early-exit, Fresnel skip, glass OR | CPU |
| `raytrace_mode` | `test_raytrace_mode.py` | RT hit/miss/convergence; accumulation | CPU |
| `render_quality_tiers` | `test_render_quality_tiers.py` | Unified raster_quality/RT slider; q0/q1/RT agreement; cache defaults | CPU |
| `render_modes_integration` | `test_render_modes_integration.py` | Mode switching; determinism | CPU |
| `renderer_regression` | `Renderer/test_regression_fixes.py` | Bug-fix regressions | CPU |
| `renderer_rt_convergence` | `Renderer/test_rt_convergence.py` | RT convergence; floor, glass, banding | CPU |
| `renderer_mode_switching` | `Renderer/test_mode_switching.py` | Raster ↔ RT state transitions | CPU |
| `sphere_tracer_lod` | `test_sphere_tracer_lod.py` | LOD diagnostic A–G; radial artifact regression | CPU |
| `undo_stack` | `test_undo_stack.py` | UndoStack: push/eviction/undo/redo/can_undo/can_redo border cases | No |
| `scene_undo` | `test_scene_undo.py` | Undo/redo: geometry, CSG state (BUG-01 regression), material, RT reset, pixel diff | CPU |
| `scene_io` | `test_scene_io.py` | SceneIO round-trip: primitive attrs, CSG, all 8 material fields, skip classes (warn), build volume, camera, lights, unknown-class graceful skip, JSON validity | CPU |
| `export` | `test_export.py` | MarchingCubes/Voxelizer: watertight STL, volume accuracy, multi-material STL, slice PNGs, to_numpy_rgba shape/dtype | CPU |
| `pipe_network` | `test_pipe_network.py` | PipeNetworkBuilder: segment geometry (height/center/orientation), joint placement, `_direction_to_quat`, error paths | No |

**Strong coverage:** rendering pipeline (q0/q1/q2), shadow optimisations, RT convergence, SDF primitive correctness, compilation performance.

---

## CI / Local Automation

| Workflow | Runs on | When | What |
|---|---|---|---|
| `ci.yml` | self-hosted Mac (`ci`) | every PR, pushes to `main` | package build + `twine check`; wheel smoke test on macOS × py3.10/3.13 (`Tests/ci_smoke.py`); suites on py3.10–3.13 and at minimum dependency versions, CPU backend, skipping tags `slow`, `needs_gpu`, `macos`, `timing` |
| `nightly.yml` | self-hosted Mac (`ci`) | 03:00 UTC Sundays, manual | every suite including `slow`, in 4 shards (`--shard K/4`) |
| `gpu-metal.yml` | self-hosted Mac (`metal`) | 02:00 UTC Sundays, pushes to `main`, manual, same-repo PRs labelled `gpu` | suites tagged `gpu`, `needs_gpu`, `timing` on Metal, plus the golden images |

Suite tags live in `SUITES` in `Tests/run_tests.py` (`--tag`, `--exclude-tag`).
A suite that only fails without a GPU gets `needs_gpu`; one that asks for
`ti.gpu`/`ti.metal` gets `gpu` so the Metal job runs it on the real backend.

### Running CI locally

`Tests/ci_local.sh` runs the same jobs on your machine, for when GitHub
Actions can't (or before pushing):

```bash
Tests/ci_local.sh                # package build/checks, then the suites with CI's skip tags
Tests/ci_local.sh --min --gpu    # also the minimum-versions run and gpu-metal.yml (Metal suites + goldens)
Tests/ci_local.sh --head         # test the last commit in a throwaway worktree
Tests/ci_local.sh -- sdf_ir      # only suites matching sdf_ir
```

Each job gets its own venv under `~/.cache/fluidform-ci/local` (override with
`FF_CI_DIR`), with a Taichi kernel cache of its own and one log per job in
`logs/`. The test jobs set `TI_ARCH` to the CPU backend (`arm64` or `x64`), which overrides the arch every
`ti.init` asks for, so they run on the CPU backend as `ci.yml` does.
Not covered: the wheel smoke jobs, and Python 3.13 (it defaults
to the 3.10 framework build; `--python` picks another interpreter).

### Self-hosted runners

Every workflow runs on the maintainer's Mac mini, which has two runners
registered: one labelled `metal` (`~/actions-runner`) for `gpu-metal.yml`,
which needs the real GPU, and one labelled `ci` (`~/actions-runner-ci`) for
`ci.yml` and `nightly.yml`, so PR checks don't queue behind a Metal run that
can take hours. Each runner takes one job at a time. To set one up (use
`--labels ci` and a separate folder for the second):

1. GitHub → repo **Settings → Actions → Runners → New self-hosted runner**,
   macOS / ARM64. Run the download commands it shows, in e.g.
   `~/actions-runner`.
2. Configure with the token it shows, adding the label:
   ```bash
   ./config.sh --url https://github.com/GibbinsJosh/FluidForm --token <TOKEN> --labels metal
   ```
3. Install it as a login service so it starts with your session (a launch
   agent runs in the GUI session, which Metal needs):
   ```bash
   ./svc.sh install && ./svc.sh start
   ```
4. Run the workflow once by hand (**Actions → GPU (Metal, self-hosted) →
   Run workflow**); its first step fails unless Taichi gets the Metal backend.

The job needs the 3.10 framework Python at
`/Library/Frameworks/Python.framework/Versions/3.10/bin/python3` and builds a
throwaway venv per run, so it never touches your own editable install. Jobs
only run while the Mac is awake and online; queued runs wait. Golden images
are machine-specific, which is why they run here and not on hosted runners.

**Before the repo goes public:** self-hosted runners execute workflow code on
your machine. `gpu-metal.yml` already refuses PRs from forks, but `ci.yml`
runs every PR: give its jobs the same fork check (or move them back to hosted
runners) first, and consider restricting the runners to this repository.

---

## Adding a New Test Suite

1. Create `Tests/test_<name>.py`.
2. If it uses Taichi kernels: add `ti.init(arch=ti.cpu)` at module level.
3. Register in `Tests/run_tests.py`:
   ```python
   {
       "name":    "<name>",
       "file":    "test_<name>.py",
       "desc":    "One-line description",
       "timeout": 120,   # seconds
   },
   ```
4. Add the suite to the coverage table above under its appropriate category.
