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
| `wireframe_mode` | `test_wireframe_mode.py` | Cel-shading / cartoon mode; theme variants | CPU |
| `raytrace_mode` | `test_raytrace_mode.py` | RT hit/miss/convergence; accumulation | CPU |
| `render_modes_integration` | `test_render_modes_integration.py` | Mode switching; determinism | CPU |
| `renderer_regression` | `Renderer/test_regression_fixes.py` | Bug-fix regressions | CPU |
| `renderer_standard` | `Renderer/test_standard_mode.py` | Standard cel-shading; floor, bbox, glass | CPU |
| `renderer_rt_convergence` | `Renderer/test_rt_convergence.py` | RT convergence; floor, glass, banding | CPU |
| `renderer_mode_switching` | `Renderer/test_mode_switching.py` | Standard ↔ RT state transitions | CPU |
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

## Coverage Gaps and Implementation Queue

Priority order based on correctness risk and implementation effort.

---

### 1. `test_undo_stack.py` — Pure Python, no GPU
**File:** `Tests/test_undo_stack.py`
**Register as:** `undo_stack` in `run_tests.py`, timeout 10s

Instantiate `UndoStack` directly (no `Scene`, no `ti.init`).

| Test case | Assert |
|-----------|--------|
| `push` up to `max_depth` — depth grows correctly | `stack.depth == n` |
| `push` over limit — oldest state evicted, not newest | `stack.depth == max_depth`; state[0] is oldest pushed after eviction |
| `undo` on fresh (single-entry) stack — returns `None` | `stack.undo() is None` |
| `undo` → step back → `redo` → step forward | states match what was pushed |
| `push` after `undo` — redo history truncated | `stack.can_redo == False` after new push |
| `can_undo` / `can_redo` reflect index correctly | border cases: index 0, index max |
| `depth` after eviction | `depth == max_depth` |

---

### 2. `test_physics.py` — Pure Python, no GPU
**File:** `Tests/test_physics.py`
**Register as:** `physics` in `run_tests.py`, timeout 15s

All Physics modules are pure NumPy — no `ti.init` needed.  Import each module directly.

| Module | Test case | Reference value |
|--------|-----------|-----------------|
| `isentropic_flow` | `area_mach_ratio(M=1.0)` = 1.0 | A/A* = 1 at throat |
| `isentropic_flow` | `pressure_ratio(M=2.0, gamma=1.4)` ≈ 0.1278 | Anderson Table A.1 |
| `shock_models` | Normal shock at M=2.0: M2 ≈ 0.5774, p2/p1 ≈ 4.5 | NACA TN 1428 |
| `shock_models` | `prandtl_meyer_angle(M=2.0, gamma=1.4)` ≈ 26.38° | standard tables |
| `gas_models` | `CaloricallyPerfectGas` speed of sound for air at 300 K ≈ 347 m/s | √(γRT) |
| `gas_models` | `VanDerWaals` pressure > ideal at high density | always true |
| `pipe_hydraulics` | Darcy-Weisbach: laminar f = 64/Re at Re=1000 | exact |
| `pipe_hydraulics` | Choked orifice mass-flow monotone in upstream pressure | parametric sweep |
| `nozzle_design` | Rao contour: first point at throat, last point at exit | geometry check |
| `heat_transfer` | Bartz h increases with chamber pressure | parametric check |

---

### 3. `test_scene_undo.py` — Scene integration, CPU Taichi
**File:** `Tests/test_scene_undo.py`
**Register as:** `scene_undo` in `run_tests.py`, timeout 120s

Requires a minimal `Scene` with 1–2 primitives.

| Test case | Assert |
|-----------|--------|
| Snapshot round-trip: `center` + `radius` restored after `undo()` | object attrs match pre-mutation values |
| **CSG state round-trip: `csg_type`, `csg_k`, `csg_other` restored** | CSG fields match pre-mutation values (currently broken — fix first per BUGS.md) |
| Material (color, roughness, metallic) restored after `undo()` | `obj.material.color` etc. match |
| `undo()` with `MeshObject` present — skips None entry gracefully | no exception |
| `_restore_state` resets RT accumulation | `scene._rt_frame_count == 0` |
| `push` → mutate → `undo` → render: pixel differs from mutated pixel | basic sanity |
| `redo()` after `undo()` re-applies mutation | pixel matches mutated baseline |

---

### 4. `test_scene_io.py` — SceneIO round-trip, CPU Taichi
**File:** `Tests/test_scene_io.py`
**Register as:** `scene_io` in `run_tests.py`, timeout 120s

| Test case | Assert |
|-----------|--------|
| `save_scene` + `load_scene`: all primitive attrs match | dict equality after round-trip |
| CSG relationships (`csg_type`, `csg_k`, `csg_other`) survive | same as above |
| All 8 material fields survive | color, alpha, metallic, roughness, ior, diffusivity, emissivity, radiance |
| `MeshObject` / `FluidSystem` emit `UserWarning`, not exception | `pytest.warns(UserWarning)` |
| Build volume, camera, lights survive round-trip | field equality |
| Loaded scene → `sync_objects_to_gpu()` → no crash | smoke test |
| Unknown class name in JSON → graceful skip | no exception; warning emitted |
| Output file is valid JSON | `json.loads(open(path).read())` succeeds |

---

### 5. `test_ssao.py` — SSAO kernel, CPU Taichi
**File:** `Tests/test_ssao.py`
**Register as:** `ssao` in `run_tests.py`, timeout 120s

Use a scene with a sphere near a floor plane (creates an obvious contact shadow).

| Test case | Assert |
|-----------|--------|
| `ssao_enabled=False` → pixels identical to baseline | `np.allclose(pixels_off, baseline)` |
| `ssao_enabled=True` → all pixels ≤ baseline (AO only darkens) | `np.all(pixels_ao <= baseline + 1e-5)` |
| Background pixels (vis_id == −1) unchanged | pixels at sky coords unchanged |
| `ssao_strength=0.0` → pixels identical to SSAO-disabled | `np.allclose` |
| `ssao_strength=1.0`, cavity scene → contact region measurably darker | mean pixel under sphere < mean pixel elsewhere |
| No NaN / Inf in pixels after SSAO pass | `np.all(np.isfinite(pixels))` |

---

### 6. Gyroid ring-artifact regression — extend `test_sphere_tracer_lod.py`

Add **Section H** to the existing LOD diagnostic suite.

| Test | Assert |
|------|--------|
| Gyroid at `period=5`, camera at `z=0.5` (very close): pixel std across radial rings < threshold | radial variance test analogous to Section C |
| Same scene, same camera, compare `last_d`-based epsilon vs. fixed `0.001` baseline from git history | pixel diff shows improvement (lower ring artifact score) |

---

### 7. `test_export.py` — MarchingCubes / Voxelizer, CPU Taichi
**File:** `Tests/test_export.py`
**Register as:** `export` in `run_tests.py`, timeout 180s

| Test case | Assert |
|-----------|--------|
| Sphere res=32 → STL is watertight | `trimesh.load(path).is_watertight` |
| Sphere res=32 → volume ≈ (4/3)πr³ ± 5% | numerical |
| `export_multi_material_stl` with 2 materials → 2 files created | `Path(base + '_mat0.stl').exists()` etc. |
| `to_slice_png` → output dir contains `resolution` PNGs | file count check |
| `to_numpy_rgba` → shape `(N, N, N, 4)`, dtype uint8 | array shape/dtype |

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
