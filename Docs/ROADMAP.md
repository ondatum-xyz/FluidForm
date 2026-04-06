# FluidForm — Roadmap

Features not yet implemented, grouped by theme. See BUGS.md for open defects.
Effort annotations: S = hours, M = days, L = week+.

---

## Fluid Simulation

- **[ ] Interactive fluid controls in GUI** (S)
  Spawn particles at runtime, reset, pause/step buttons in ControlsWindow.
  Physics is already implemented — this is purely UI wiring.

- **[ ] Fluid metaball SDF in ray march pipeline** (M)
  `FluidSystem.SDF()` exists but is not wired into `render_visibility`.
  Currently fluids render as billboards only.
  Main challenge: dynamic particle count changes between frames; BVH rebuild
  strategy needed.

- **[ ] Fluid particle→SDF export for 3D printing** (M)
  Freeze a fluid shape to a static SDF for STL export.
  Needs marching cubes over the metaball field.

---

## Rendering

- **[ ] RT mode: dynamic scene support** (M)
  Any `sync_objects_to_gpu()` call currently clears RT accumulation entirely.
  Approach: `scene_dirty` flag + single low-sample RT frame (1–4 spp, stride=4)
  for immediate feedback, then progressive accumulation while the scene is static.
  For per-frame animations: fixed low budget (4 spp), no reset between frames.
  Long-term: temporal reprojection to reuse samples from the previous frame.

- **[ ] Image-Based Lighting (IBL)** (L)
  Load an HDRI, sample for environment specular/diffuse.
  Requires: texture field, spherical mapping, integration into raster + RT shading paths.

- **[ ] RT mode: Multi-Importance Sampling (MIS)** (L)
  Balance BSDF and light sampling for faster convergence on small/bright lights.

- **[ ] RT mode: volumetric scattering** (L)
  Fog / participating media for glass objects.

- **[ ] RT mode: denoiser** (L)
  OIDN or SVGF temporal denoiser for faster perceptual convergence.

- **[ ] Adaptive LOD for lattice infills** (M)
  Coarser SDF evaluation far from camera, fine near camera.
  `lod_min` min-step partially handles this; a proper version would increase
  effective TPMS period at distance.

---

## Geometry

- **[ ] Displacement map support** (L)
  Sample a field/texture to perturb surface normals.
  Requires texture infrastructure not yet present.

- **[ ] Pipe network builder** (S)
  Python-side utility to auto-connect `Pipe` primitives at joints.
  No GPU work required.

---

## Export

- **[ ] STEP / BREP export investigation** (M)
  Investigate via CadQuery; may require marching cubes as an intermediate step.

---

## Scene Management

- **[ ] Live material editor** (S)
  Sliders in ControlsWindow that write directly to `obj_buffer[i].material` and
  call `sync_objects_to_gpu()`. Straightforward GUI plumbing.

- **[ ] Field.py — expose influence strength in GUI slider** (S)
  Single slider in ControlsWindow for `PointCloudField` influence weight.

---

## Testing / Infrastructure

See TESTING.md for the full test implementation plan and priority queue.

- **[x] `Tests/test_undo_stack.py`** (S) — pure Python UndoStack unit tests
- **[x] `Tests/test_physics.py`** (S) — analytic formula correctness for Physics/
- **[ ] `Tests/test_scene_undo.py`** (M) — Scene-level undo/redo integration (after BUG-01 fix)
- **[ ] `Tests/test_scene_io.py`** (M) — SceneIO round-trip tests
- **[ ] `Tests/test_ssao.py`** (M) — SSAO kernel pixel correctness
- **[ ] `Tests/test_export.py`** (M) — MarchingCubes / Voxelizer export tests
- **[ ] CI workflow** (S) — GitHub Actions for pure-Python suites (no GPU needed)
- **[ ] Gyroid ring-artifact regression in `test_sphere_tracer_lod.py`** (S) — Section H
