# FluidForm — Testing Guide

## Running Tests

```bash
# Run all suites (each in a fresh subprocess)
python Tests/run_tests.py

# Run a specific suite (partial name match)
python Tests/run_tests.py undo_stack
python Tests/run_tests.py physics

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
| `physics` | `test_physics.py` | Analytic formula correctness: isentropic flow, normal shock, Prandtl-Meyer, gas models, pipe friction, orifice, nozzle contour, Bartz | No |
| `ssao` | `test_ssao.py` | SSAO kernel: disabled baseline, darkens-only, background unchanged, strength=0 no-op, contact shadow, no NaN/Inf | CPU |
| `export` | `test_export.py` | MarchingCubes/Voxelizer: watertight STL, volume accuracy, multi-material STL, slice PNGs, to_numpy_rgba shape/dtype | CPU |
| `pipe_network` | `test_pipe_network.py` | PipeNetworkBuilder: segment geometry (height/center/orientation), joint placement, `_direction_to_quat`, error paths | No |

**Strong coverage:** rendering pipeline (q0/q1/q2), shadow optimisations, RT convergence, SDF primitive correctness, compilation performance.

---

## CI / Local Automation

No CI pipeline currently exists (`.github/workflows/` is empty).
A minimal addition to enable automated testing of the pure-Python suites:

```yaml
# .github/workflows/unit-tests.yml
name: Unit Tests
on: [push, pull_request]
jobs:
  unit:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with: { python-version: "3.10" }
      - run: pip install taichi numpy scipy trimesh
      - run: |
          python Tests/test_undo_stack.py
          python Tests/test_physics.py
```

GPU-dependent suites (everything else) remain local-only given the hardware requirement and 60–120 s JIT compile times.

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
