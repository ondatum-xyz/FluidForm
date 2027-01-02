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

A suite calls `check(name, ok, detail)` from `Tests/_checks.py` for each thing it tests and ends with
`sys.exit(finish())`. A failed check doesn't stop the suite, and it fails the test under plain `pytest` too.

---

## No runtime initialisation

Since 0.4.0 FluidForm has no Taichi and nothing to initialise: a test imports
what it uses and runs. Geometry checks go through NumPy (`obj.evaluate(points)`,
`fluidform.scene_sampling`); anything that renders needs a wgpu adapter (see
"Skips and the GPU" below). No test should import `taichi`; a quick check is
to run a suite with a `sitecustomize.py` on `PYTHONPATH` that sets
`sys.modules['taichi'] = None`.

---

## Test Inventory

The registry is the source of truth: `SUITES` in `Tests/run_tests.py`. Each entry has the suite name, file,
description, timeout and tags (`slow`, `gpu`, `needs_gpu`), so this page does not repeat them.

```bash
python3 Tests/run_tests.py --list     # every suite with its description
```

Naming: `issueNNN_*` suites are regression tests for that GitHub issue; `wgsl_*` and `sdf_ir_*` cover the SDF IR and
the WGSL renderer; `goldens` compares 42 rendered scenes to the PNGs in `Tests/goldens/`.

Benchmarks and profiling scripts are not suites: they live in `Tests/bench/` (run them directly,
`python3 Tests/bench/<script>.py`) and `Tests/bench_sdf_ir_*.py`.

---

## CI / Local Automation

| Workflow | Runs on | When | What |
|---|---|---|---|
| `ci.yml` | self-hosted Mac (`ci`); GitHub-hosted `macos-latest` for fork PRs | every PR, pushes to `main` | package build + `twine check`; wheel smoke test on macOS × py3.11/3.14 (`Tests/ci_smoke.py`); suites on py3.14 at the latest dependency versions, and on `release/*` PRs also on py3.11 at the minimum ones (skipped on draft PRs), less those tagged `slow`, with `--no-skips` (the Mac has an adapter, so nothing may skip); the `no-gpu` job runs the same suites, in two halves at once, on GitHub-hosted `ubuntu-24.04` with no adapter (`FLUIDFORM_NO_GPU=1`), less those tagged `needs_gpu` |
| `weekly.yml` | self-hosted Mac (`ci`) | 03:00 UTC Sundays, manual | every suite including `slow`, in 4 shards (`--shard K/4`); the suites less `slow` on py3.11 at minimum dependency versions |
| `gpu-metal.yml` | self-hosted Mac (`metal`) | 02:00 UTC Sundays, pushes to `main`, manual, same-repo PRs labelled `gpu` | suites tagged `gpu` or `needs_gpu` on Metal (`--no-skips`), plus the golden images |
| `gpu-software.yml` | GitHub-hosted `ubuntu-24.04` and `windows-2022` | every PR (drafts and forks too), pushes to `main`, 03:00 UTC Sundays, manual | the wgpu suites (`python Tests/gpu_adapter_check.py --suites`: tagged `gpu`/`needs_gpu` or named `wgsl_*`/`wgpu_*`, less `slow`) on Vulkan through Mesa's lavapipe and on Direct3D 12 through WARP, both software adapters; `WGPU_BACKEND_TYPE` picks the backend and `Tests/gpu_adapter_check.py` checks it first |

**Fork pull requests never run on the self-hosted Mac.** Every self-hosted job in `ci.yml` is limited to this
repository's own branches, and the `fork` job runs the build and the suites for forks on a GitHub-hosted runner
(py3.12, latest dependencies). A fork can edit the workflow file in its own pull request, so the `if:` guards are
not enough alone: once the repository is public, set **Settings → Actions → General → "Approval for running fork pull
request workflows from contributors"** to require approval for all outside collaborators (the setting is not shown
while the repository is private), and read a fork's changes to `.github/` before approving its run.

Suite tags live in `SUITES` in `Tests/run_tests.py` (`--tag`, `--exclude-tag`):
`slow` (weekly only), `gpu` (should also run on the real GPU, so the Metal job
runs it there) and `needs_gpu` (nothing in it can run without an adapter).

### Skips and the GPU

A suite that could not run is not a pass, and the runner says so:

- **A suite that can do nothing here** (no wgpu adapter, an optional package
  missing) prints a `[SKIP]` line saying why and exits with code 77. The runner
  reports it as SKIP. If the cause is a missing adapter, tag it `needs_gpu`.
- **A suite that runs but leaves a check out** prints a line starting `[SKIP]`
  for each one. The runner reports PASS with the number of skipped checks.
- **`--no-skips`** fails the run if either happened (`--allow-skip NAME` exempts
  a suite). The jobs that have an adapter use it.

Without an adapter the geometry still has to build, evaluate, export and be
checked on NumPy, and the `no-gpu` job holds that. To run a suite that way on
a machine that has a GPU:

```bash
FLUIDFORM_NO_GPU=1 python Tests/run_tests.py --exclude-tag slow --exclude-tag needs_gpu
```

A new check that needs the renderer goes behind `wgsl_run.available()` with a
`[SKIP]` line, so it is counted rather than silently left out.

The software-adapter job checks the two backends the Metal job can't reach:
naga's translation of the WGSL to SPIR-V (Vulkan) and HLSL (Direct3D 12), each
backend's limits, buffer layouts and read-back. It runs no vendor driver, so
it says nothing about NVIDIA, AMD or Intel hardware, or about speed. To run it
by hand on a Linux machine: `sudo apt install mesa-vulkan-drivers`, then
`WGPU_BACKEND_TYPE=Vulkan python Tests/gpu_adapter_check.py Vulkan`.

On a pull request the Direct3D 12 job runs only the adapter check and the grid
check, a few minutes: WARP needs 1 h 45 min to 2 h 20 min for the suites and
the goldens (lavapipe needs 30 min and runs them all). The Direct3D 12 suites
and goldens run on every push to `main`, weekly, and on demand: Actions, "GPU
(Vulkan and Direct3D 12, software)", Run workflow, on the PR's branch. Run it
that way before merging a change to the WGSL the renderer emits.

On Windows the HLSL is compiled by DXC from the runner's Windows SDK
(`wgsl_run._find_dxc`): under FXC, wgpu's default, several shaders lost the
WARP device outright. The golden images run with
`FLUIDFORM_GOLDEN_PIXEL_SLACK=0.001` (0.1% of pixels may pass the per-pixel
limit, each by at most `FLUIDFORM_GOLDEN_PIXEL_SLACK_MAX`, default 0.25; the
mean error is held as usual), because the goldens are Metal's. `wgsl_hdri`'s
sky check is likewise looser (99% of pixels to 2e-3, all to 0.1) only on a
software adapter (`adapter_type` `CPU`); Metal is held to 2e-3 everywhere. The
`gpu_backends` suite checks these and the DXC warning without a GPU.

### Running CI locally

`Tests/ci_local.sh` runs the same jobs on your machine, for when GitHub
Actions can't (or before pushing):

```bash
Tests/ci_local.sh                # package build/checks, then the suites with CI's skip tags
Tests/ci_local.sh --min --gpu    # also the minimum-versions run (Python 3.11) and gpu-metal.yml (Metal suites + goldens)
Tests/ci_local.sh --head         # test the last commit in a throwaway worktree
Tests/ci_local.sh -- sdf_ir      # only suites matching sdf_ir
```

Each job gets its own venv under `~/.cache/fluidform-ci/local` (override with
`FF_CI_DIR`), with one log per job in `logs/`.
The package and tests jobs use the 3.14 framework build, like CI's
latest-dependencies leg (`--python` picks another interpreter). `--min` runs
CI's minimum-versions leg on Python 3.11, the `python_requires` floor, as
`ci.yml` does: the lower-bound pins have no wheels for 3.14. It takes
`--min-python PATH` or `$FF_MIN_PYTHON`, else the 3.11 framework build,
`python3.11` on `PATH` or uv's 3.11, and stops with a message if there is none
(`uv python install 3.11`). Not covered: the wheel smoke jobs, and Python
3.11 unless you pass `--min`.

### Self-hosted runners

Every workflow runs on the maintainer's Mac mini, which has two runners
registered: one labelled `metal` (`~/actions-runner`) for `gpu-metal.yml`,
which needs the real GPU, and one labelled `ci` (`~/actions-runner-ci`) for
`ci.yml` and `weekly.yml`, so PR checks don't queue behind a Metal run that
can take hours. Each runner takes one job at a time. To set one up (use
`--labels ci` and a separate folder for the second):

1. GitHub → repo **Settings → Actions → Runners → New self-hosted runner**,
   macOS / ARM64. Run the download commands it shows, in e.g.
   `~/actions-runner`.
2. Configure with the token it shows, adding the label:
   ```bash
   ./config.sh --url https://github.com/ondatum-xyz/FluidForm --token <TOKEN> --labels metal
   ```
3. Install it as a login service so it starts with your session (a launch
   agent runs in the GUI session, which Metal needs):
   ```bash
   ./svc.sh install && ./svc.sh start
   ```
4. Run the workflow once by hand (**Actions → GPU (Metal, self-hosted) →
   Run workflow**); its first step fails unless the runner can reach the GPU.

The job needs the 3.14 framework Python at
`/Library/Frameworks/Python.framework/Versions/3.14/bin/python3` and builds a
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
2. If nothing in it can run without a wgpu adapter, tag it `needs_gpu` and exit 77 with a `[SKIP]` line when there is none ("Skips and the GPU" above).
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
