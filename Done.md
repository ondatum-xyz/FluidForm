# FluidForm — Completed Work

Items moved here from TODO.txt once merged/verified.

---

## Rust Port — Core Modules
- **geometry/primitives** — all 12 SDF primitives
- **geometry/csg** — union / subtract / intersect + smooth blending
- **geometry/infills** — Gyroid, SchwarzP/D, Lidinoid, Neovius, GridLattice, VariableDensityGyroid
- **geometry/material** — PBR Material struct, all preset materials
- **acceleration/bvh** — BVH build + SDF query + GPU flat layout
- **acceleration/spatial_hash**
- **renderer/camera** — orbit / pan / zoom, GPU uniform upload
- **renderer/gpu_renderer** — wgpu compute sphere-tracing pipeline
- **scene** — SceneObject, ObjectBuilder, Light, JSON serde
- **test suite** — 245 unit tests across all ported modules

## Export Pipeline
- **export/marching_cubes** — uniform grid sampler, 256-entry MC tables, vertex welding; `McParams`, `McResult`
- **export/stl** — binary STL: `write_stl_file` / `read_stl_file`
- **export/mesh_stats** — half-edge census, signed volume (divergence theorem), surface area; `MeshStats`
- Tests: sphere 64³ volume ≤ 2% error, watertight; cube same; STL roundtrip

## Mesh Object Port
- **geometry/mesh** — `MeshSdf`: triangle list + AABB tree, O(log N) SDF, Lorensen sign convention
- Load STL → MeshSdf; tests pass

## Field / Scalar Field
- **geometry/field** — `ScalarField` trait + `DistanceField`, `LinearGradient`, `RadialGradient`, `NoiseField`
- `FieldDrivenInfill` wrapper; tests pass

## Fluid System Port
- **fluid/particle** — `FluidParticle`, `SphKernel` (cubic spline W + ∇W)
- **fluid/system** — `FluidSystem::step(dt)`: neighbour search, density/pressure, Tait EOS, Monaghan viscosity, gravity, boundary reflection
- `metaball_sdf` — smooth-union of particle spheres
- Tests: 11 tests; single particle settles at floor within 2 s

## Scene Helpers
- `Scene::add_gizmo()` — three RGB cylinders along X/Y/Z
- `Scene::add_ref_plane()` — ground plane
- `ObjectBuilder::rotate / rotate_x/y/z`

## CLI
- `fluidform` — windowed renderer (winit + wgpu)
- `fluidform export --stl <path> [--resolution N]` — marching cubes STL export
- `fluidform rocket design --params <json>` — rocket engine design pipeline

## GUI — egui Integration  *(completed 2026-03-17)*
- Added `egui 0.29`, `egui-wgpu 0.29`, `egui-winit 0.29` to Cargo.toml
- **rust/src/ui/mod.rs** — `UiState` + side panel:
  - FPS display
  - Quality presets (Low / Med / High) + individual sliders (max steps, over-relax, shadow steps)
  - Visibility toggles (reference plane, gizmo)
  - Slicing tab (enable, show plane, position, normal X/Y/Z sliders)
  - Export tab (path field + Export STL button → triggers marching cubes)
  - Fluid tab (play/pause/reset, step counter)
- `GpuRenderer::render_frame` refactored to return `SurfaceTexture` (defers `present()`)
- Added `GpuRenderer::device()`, `queue()`, `surface_format()` accessors
- egui rendered on top of sphere-trace blit via `RenderPass::forget_lifetime()`
- `egui_winit::State` wired into winit event loop; events routed through egui before camera

## main.py → Rust Port  *(completed 2026-03-17)*
- `build_example_scene()` in `main.rs` reproduces the Python main.py scene:
  - Ground reference plane at y=0
  - Axis gizmo at origin
  - Gyroid sheet (period=10, t=0.5) as shared CSG target
  - box_1 (−12.5, 25, 0) 25³, red glass, intersected with gyroid sheet
  - box_2 (+12.5, 25, 0) 25³, cyan glass, gyroid sheet subtracted
  - box_3 (0, 25, 0) 25³, copper, box_1 subtracted
  - Build volume outline 100³ at (0, 50, 0), semi-transparent white

## Rocket Engine — Phase 1  *(NozzleContour, Chamber, Cooling, Assembly)*
- **rocket/nozzle.rs** — `NozzleContour` SDF (lathe pattern, 2D polygon SDF), `DivergentProfile` (Conical/Bell/TIC)
- **rocket/chamber.rs** — `CombustionChamber` (L* sizing), `InjectorPlate` (orifice array)
- **rocket/cooling.rs** — `RegenerativeCooling` (exact shell SDF), `CoolingManifold` (torus), `FilmCoolingHoles`
- **rocket/engine.rs** — `RocketEngine` + `EngineParams` (serde JSON), material presets (inconel_718, copper_alloy, ablative_liner)
- Tests: 9 unit tests; all pass

## Rocket Engine — Phase 2 (partial)  *(Geometry Validation & Mesh Export)*
- Throat area check: 360 radial rays, binary search zero-crossing; area ≈ π·r_t² ± 1%
- Flow-path connectivity: seed at inlet + exit centrelines; both inside
- STL export: `fluid_domain.stl` (negated flow-path SDF) + `solid_wall.stl` (shell band SDF)
- `MeshStats` printed for both meshes

## Rocket Engine — Phase 2 (wall thickness monitor)  *(completed 2026-03-17)*
- `EngineParams.min_wall_thickness` field (serde default = 1 mm)
- `wall_thickness_monitor()`: 20 axial stations, binary-search inner/outer wall radii, flags thin spots

## Rocket Engine — Phase 3: OpenFOAM Case Generation  *(completed 2026-03-17)*
- **rocket/openfoam_case.rs** — `OpenFoamCase::write(output_dir)` generates full OF directory tree:
  - `0/p`, `0/U`, `0/T`, `0/k`, `0/omega` — boundary conditions
  - `constant/thermophysicalProperties` — hePsiThermo + perfectGas + Sutherland transport + Cp/R polynomial
  - `constant/turbulenceProperties` — kOmegaSST
  - `system/blockMeshDict` — background hex mesh (AABB + 20%)
  - `system/snappyHexMeshDict` — 4 refinement levels, 5 prism layers, y⁺≈1
  - `system/controlDict` — function objects: residuals, flowRatePatch, exitPatchData
  - `system/fvSchemes`, `system/fvSolution`, `system/decomposeParDict`
- `select_solver()`: isentropic Newton solver for Ma_exit; rhoCentralFoam / rhoSimpleFoam
- `check_openfoam_version()`: validates `$FOAM_API ≥ 2212`
- 6 tests (no OF install needed); all pass

## Easy GUI Launch  *(completed 2026-03-17)*
- **Makefile** (project root): `make gui` (release), `make gui-dev` (debug), `make test`, `make export`, `make rocket`, `make bundle-macos` (.app wrapper for macOS)
- **run.sh**: `./run.sh [--dev] [subcommand args]` — convenience wrapper, auto-sets `RUST_LOG=info`
- **rust/.cargo/config.toml**: cargo aliases `cargo gui`, `cargo gui-dev`, `cargo ff-export`, `cargo ff-rocket-design`

## Rocket Engine — Phase 4: OpenFOAM Runner  *(completed 2026-03-17)*
- **rocket/runner.rs** — `OpenFoamRunner::run()` drives full OF sequence:
  - blockMesh → snappyHexMesh -overwrite → checkMesh → decomposePar -force → mpirun solver -parallel → reconstructPar
- **Live residual parser**: `"Solving for <field>"` line-by-line → `ResidualSnapshot { iter, p, ux, uy, uz, t, k, omega }` via `mpsc::Sender`
- **Convergence watchdog**: kills solver if p hasn't dropped one decade in 500 iterations
- **MeshQuality**: parse `checkMesh` output; abort if non-ortho > 70° or skew > 4
- **Resource guard**: `nProcs = min(cpus, cells/50_000)`; estimates RAM; reads sysctl/proc/meminfo
- 10 tests (no OF install needed); all pass

## Rocket Engine — Phase 5: Post-Processing  *(completed 2026-03-17)*
- **rocket/postprocess.rs** — `compute_results(case_dir, params, converged) -> EngineResults`
- Parses `postProcessing/` plain-text tables: exit patch (p, U, T), inlet m_dot
- Isentropic fallback estimates (Newton solver for Ma_exit) when OF data absent
- Thrust = ṁUe + (pe − pa)Ae; Isp; C_F = F/(pc·At); c* = pc·At/ṁ
- Wall heat flux: trapezoidal integration over `wallHeatFlux_nozzleWall.dat`; ΔT_coolant
- `EngineResults` → serde JSON load/save + `print_summary()` formatted table
- 7 tests (no OF install); all pass

## Reference Engine Example
- `Examples/rocket_engine_1kn.json` — 1 kN GCH₄/LOX reference: r_t=12 mm, ε=20, L*=1.1 m, p_c=2 MPa
