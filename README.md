# FluidForm

<img width="2672" height="1431" alt="FluidForm — Boolean ops with glass and gyroid infill" src="https://github.com/user-attachments/assets/85bbb387-b92e-4d28-a77f-bd7b5c480e0d" />

**GPU-accelerated implicit geometry for 3D printing, engineering design, and visualisation.**

FluidForm represents every shape as a Signed Distance Field (SDF), evaluated in real-time on the GPU via [Taichi](https://taichi-lang.org/). Combine primitives, lattices, and meshes with boolean operations, then render with physically-based ray marching at interactive frame rates — or drive the entire design from first-principles physics.

---

## Architecture Overview

```
fluidform/
├── Core geometry
│   ├── GeometryObject.py      Base SDF node: boolean ops, materials, GPU dispatch
│   ├── Primitives.py          All built-in SDF shapes (see table below)
│   ├── Infills.py             TPMS lattice library (Gyroid, Schwarz P/D, …)
│   ├── MeshObject.py          STL/3MF → voxel SDF bake (via Trimesh)
│   └── MarchingCubes.py       SDF → watertight STL export
│
├── Scene & rendering
│   ├── SceneRenderer.py       Scene, Camera, BuildVolume — ray-march pipeline
│   ├── Field.py               Point-cloud density fields → infill modulation
│   ├── PointCloud.py          GPU point cloud management
│   ├── References.py          Axes, planes, gizmos
│   ├── ControlsWindow.py      Live ImGui controls panel
│   └── Assets/                MaterialsLibrary, Themes
│
├── Print engineering
│   ├── BuildPlate.py          Build-direction-aware geometry optimisation
│   ├── Printability.py        Overhang analysis, support-pillar generation
│   ├── EngineGeometry.py      Physics → mm-scale assembly dimensions
│   └── InjectorPlate.py       Injector orifice & channel SDF primitives
│
└── Physics/                   First-principles propulsion design chain
    ├── combustion.py           Propellant thermochemistry, C* and Isp
    ├── gas_models.py           Calorically perfect, Van der Waals, Peng-Robinson
    ├── isentropic_flow.py      Mach-area relations, nozzle flow
    ├── nozzle_design.py        Rao parabolic bell contour, throat sizing
    ├── heat_transfer.py        Bartz correlation, cooling channel h_c, wall stack
    ├── pipe_hydraulics.py      Darcy-Weisbach, minor losses, orifice sizing
    ├── shock_models.py         Normal shock, oblique shock, Prandtl-Meyer
    ├── optimization.py         Multi-variable differential-evolution engine optimizer
    ├── channel_cfd.py          1-D FVM channel solver (Dean-corrected, helical)
    └── openfoam_export.py      OpenFOAM simpleFoam case generator
```

### Design principles

**Everything is an SDF.** Every geometry object — box, helix, injector plate, TPMS lattice — exposes a single `SDF(p) → float` method compiled to a Taichi GPU kernel. Boolean operations (`union`, `subtraction`, `intersection`, smooth-blend variants) compose SDF trees without copying mesh data.

**Domain repetition for patterns.** Circular hole patterns and cooling channels use `pattern_circular` to fold space into a canonical sector. This gives O(1) SDF evaluation cost regardless of the number of holes or channels — N=30 orifices evaluate identically to N=1.

**Physics drives geometry.** The `Physics/` modules form a complete propulsion design chain. `NozzleDesign` computes a Rao bell contour from thrust and propellant thermochemistry; `EngineOptimizer` finds the Pareto-optimal channel geometry for a chosen wall material and chamber pressure; `EngineGeometry.from_physics()` converts the result into every mm-scale dimension consumed by the SDF builders.

**Build direction is a first-class input.** `BuildPlate` extends `BuildVolume` with a `build_direction` vector and analytical helpers for self-supporting overhang geometry. `optimal_channel_params()` adjusts helical pitch or switches to straight axial channels when the build angle demands it.

---

## Primitive catalogue

| Class | Description |
|-------|-------------|
| `Box` | Axis-aligned box |
| `Sphere` | Sphere |
| `Cylinder` | Finite cylinder |
| `Pipe` | Annular tube (hollow cylinder) |
| `Torus` | Torus |
| `Capsule` | Capsule (cylinder + hemispheres) |
| `Cone` | Truncated cone |
| `Helix` | Helical tube — circular cross-section |
| `RectangularHelix` | Helical channel — rectangular cross-section (ch_radial × ch_axial) |
| `Pyramid` | Square pyramid |
| `Polyhedron` | Arbitrary convex polyhedron from face planes |
| `Spline` | Variable-radius Catmull-Rom spline tube |
| `Sweep` | Arbitrary cross-section swept along a path (BVH-accelerated) |
| `LineSegments` | Thick line-segment skeleton |
| `RevolutionSolid` | Profile curve revolved around Y axis |
| `Thread` | ISO/UNC/UNF screw thread |
| `CircularHolePattern` | N holes on a bolt-circle; optional tilt for doublet orifices |
| `AxialChannelPattern` | N straight axial channels on a bolt-circle |

---

## Features

- **TPMS lattice library** — Gyroid, Schwarz P/D, Lidinoid, Neovius, GridLattice with skeletal and sheet modes; Cartesian, cylindrical, and polar coordinate warping
- **Boolean CSG** — union, intersection, subtraction, smooth-blend variants (`k` parameter)
- **PBR materials** — metallic, roughness, IOR, glass refraction, emissivity, transparency
- **Surface roughening** — procedural fractal displacement for frosted / textured surfaces
- **Mesh import** — STL/3MF → SDF voxel grid (Trimesh + marching cubes bake)
- **Field-driven geometry** — point cloud density fields modulate infill thickness
- **GPU ray marcher** — BVH spatial acceleration, deferred shading, adaptive LOD, TAA
- **Interactive controls** — orbit/pan/zoom, live slice planes, quality presets, video capture
- **STL export** — adaptive-resolution marching cubes; watertight validation with auto-repair
- **Printability analysis** — overhang fraction, best build orientation, support-pillar geometry
- **Propulsion physics** — complete design chain from propellant selection to slicer-ready STL
- **Channel CFD** — 1-D FVM pressure-drop + heat-transfer verification; OpenFOAM case export

---

## Installation

```bash
git clone https://github.com/GibbinsJosh/FluidForm.git
cd FluidForm
pip install -e .
```

**Requirements:** Python 3.9+, a CUDA / Metal / Vulkan-capable GPU.
Taichi will automatically select the best backend at startup.

---

## Quickstart

```python
import taichi as ti
from fluidform.Primitives import Box
from fluidform.Infills import Gyroid
from fluidform.SceneRenderer import Scene, BuildVolume
from fluidform.Assets.Library import MaterialsLibrary

mat = MaterialsLibrary()

box    = Box(center=ti.Vector([0, 25, 0]), bounds=ti.Vector([20, 20, 20]))
gyroid = Gyroid(period=10.0, thickness=0.8, lattice_type='skeletal')
part   = box.intersection(gyroid)
part.material = mat.copper

bv = BuildVolume(center=[0, 25, 0], size=[60, 60, 60])
scene = Scene(name="Hello FluidForm", res=(1280, 720),
              build_volume=bv, show_controls=True, objects=[part])

is_compiled = False
while scene.window.running:
    if not is_compiled:
        scene.precompile()
        is_compiled = True
    else:
        scene.camera.update(scene.window, scene.handle_input)
        scene.render()
        scene.show()
```

---

## Rocket Engine Example

`Examples/advanced_rocket_engine.py` is a comprehensive end-to-end demonstration of the full physics-driven workflow, producing a **slicer-ready STL** of a 1 kN N₂O/Ethanol regeneratively-cooled engine.

```
python Examples/advanced_rocket_engine.py [--no-export] [--no-render]
```

**Settings at the top of the file:**

| Setting | Default | Description |
|---------|---------|-------------|
| `WALL_MATERIAL` | `"CuCrZr"` | Chamber wall alloy — sets T_max and STL colour |
| `PRINT_TECHNOLOGY` | `"FDM"` | Printer type — sets self-supporting angle |
| `BUILD_DIRECTION` | `[0,1,0]` | Build axis vector (nozzle-exit up) |
| `CHANNEL_SHAPE` | `"rectangular"` | `"rectangular"` = `RectangularHelix`; `"circular"` = `Helix` |
| `SPLIT_BODY` | `True` | Split at chamber–nozzle junction if engine > 200 mm tall |
| `RUN_CFD` | `True` | Run 1-D channel pressure-drop verification |
| `EXPORT_OPENFOAM` | `True` | Write `of_channel_case/` for 3-D CFD validation |
| `EXPORT_STL` | `True` | Export full assembly + cutaway + per-material STLs |

**Physics chain:**

```
N₂O/Ethanol thermochemistry  (PropellantThermo)
    ↓  T_c, γ, c*, Cp
Isentropic nozzle sizing      (NozzleDesign)
    ↓  r*, r_e, ṁ, Isp, Rao bell contour [(r,z)]
Multi-variable optimisation   (EngineOptimizer — differential evolution)
    ↓  n_channels, ch_w, ch_h, wall_t, O/F, Pc
Derived dimensions            (EngineGeometry.from_physics)
    ↓  all mm-scale positions, radii, pitch (incl. build-direction adaptation)
SDF assembly                  (Primitives + boolean ops)
    ↓  nozzle wall + throat liner + regen chamber + injector plate
       + flanges + inlet ports + pressure taps
Channel CFD                   (HelicalChannelFlow + CoolingCircuit)
    ↓  P(s), T(s) profiles; ΔP/Pc budget; OpenFOAM case
STL export                    (MarchingCubes — adaptive resolution)
    ↓  full assembly, cutaway, with-supports, 4× per-material files
       + Part A / Part B if SPLIT_BODY
```

**Generated output files:**

| File | Contents |
|------|----------|
| `rocket_engine_1kN.stl` | Full assembly — slicer ready |
| `rocket_engine_1kN_cutaway.stl` | Half-section for inspection |
| `rocket_engine_1kN_supported.stl` | Assembly + auto-generated support pillars |
| `rocket_engine_1kN_<mat>_chamber.stl` | Chamber wall only |
| `rocket_engine_1kN_<mat>_nozzle.stl` | Nozzle bell only |
| `rocket_engine_1kN_injector_plate.stl` | Injector plate only |
| `rocket_engine_1kN_flanges.stl` | Both flanges + inlet ports |
| `rocket_engine_1kN_partA_nozzle.stl` | Split-body Part A (nozzle bell) |
| `rocket_engine_1kN_partB_chamber.stl` | Split-body Part B (chamber body) |
| `of_channel_case/` | OpenFOAM simpleFoam verification case |

---

## Physics modules

### `fluidform.Physics.combustion`
`PropellantThermo` — equilibrium thermochemistry for N₂O/Ethanol and other bipropellants. Returns T_chamber, γ, c*, Cp, Isp at a given O/F ratio and chamber pressure.

### `fluidform.Physics.nozzle_design`
`NozzleDesign` — Rao parabolic bell nozzle. Computes throat radius, exit radius, mass flow, Isp, CF and the full `[(r, z)]` profile from thrust and expansion ratio.

### `fluidform.Physics.heat_transfer`
- `BartzCorrelation` — local hot-gas heat transfer coefficient h_g(z) with σ correction factor
- `CoolingChannel` — Dittus-Boelter coolant h_c, Reynolds number, pressure drop
- `WallConductionStack` — multi-layer 1-D conduction resistance; layer temperature profile
- `AxialHeatProfile` — integrates wall temperature along the nozzle profile

### `fluidform.Physics.optimization`
`EngineOptimizer` — differential-evolution multi-objective optimizer over {n_channels, channel_width, channel_height, wall_thickness, O/F, P_chamber}. Objectives: thermal safety (×3), ΔP/Pc (×0.5), −Isp (×1). Provides sensitivity sweeps and feasibility boundary finding.

### `fluidform.Physics.pipe_hydraulics`
- `PipeLine` — Darcy-Weisbach ΔP with minor losses from a lookup table
- `Orifice` — incompressible and compressible discharge; choked-flow check
- `ShowerheadInjector` — hole diameter sizing and momentum-flux ratio J

### `fluidform.Physics.channel_cfd`
`HelicalChannelFlow` — 1-D FVM solver along the helix arc length. Integrates coupled P(s) and T(s) with:
- **Friction**: Petukhov–Filonenko + Ito/Mishra-Gupta Dean-number correction `f_helix/f_straight = 1 + 0.033(log₁₀ De)⁴`
- **Nusselt**: Gnielinski + Kalb & Seader helical enhancement
- **Manifold losses**: sharp entry K = 0.50, exit K = 1.00, annulus velocity head

`CoolingCircuit` wraps N parallel channels with shared manifolds and produces a formatted `ΔP/Pc` budget table.

### `fluidform.Physics.openfoam_export`
`OpenFOAMExport` — writes a complete `simpleFoam` (steady RANS k-ε) OpenFOAM case directory for a single channel. Includes `blockMeshDict` hex mesh, inlet/wall/outlet boundary conditions with `externalWallHeatFluxTemperature`, transport properties, and a `run.sh` launch script. Install OpenFOAM and run `bash run.sh` to get a 3-D CFD cross-validation of the 1-D result.

### `fluidform.Physics.shock_models`
`NormalShock`, `ObliqueShock`, `PrandtlMeyerExpansion` — supersonic flow relations for nozzle performance and off-design analysis.

---

## Print engineering modules

### `fluidform.BuildPlate`
`BuildPlate` extends `BuildVolume` with a `build_direction` unit vector and technology presets (FDM 45°, SLA 65°, SLM 50°, SLS 55°). Key methods:

| Method | Returns |
|--------|---------|
| `angle_to_engine_axis_deg()` | β — angle between build direction and engine axis |
| `helix_min_pitch_angle_deg()` | α_min for self-supporting helix: `β + (90° − θ_support)` |
| `helix_min_pitch(R)` | Minimum axial pitch (mm) for channel radius R |
| `optimal_channel_params(R, H, N)` | Adjusted pitch or axial-channel fallback dict |
| `summary()` | One-line description for console output |

### `fluidform.Printability`
`PrintabilityAnalyser` voxelises the scene SDF at configurable resolution, classifies surface normals against the build direction, and reports overhang fraction and printability score. `support_pillars()` returns `Cylinder` objects for auto-generated support geometry.

### `fluidform.EngineGeometry`
`EngineGeometry.from_physics(nd, design, d_ox, d_fuel, build_plate=...)` converts raw physics outputs into all assembly dimensions (mm), including build-direction-adapted channel parameters. `check_wall_thickness()` and `print_feature_summary()` report printability pre-checks.

### `fluidform.InjectorPlate`

| Class / Function | Description |
|------------------|-------------|
| `CircularHolePattern` | N holes on a bolt-circle; `tilt_deg` for unlike-doublet orifices |
| `AxialChannelPattern` | N straight axial cooling channels; O(1) via domain repetition |
| `make_injector_plate()` | Full injector plate: ox + fuel orifices, manifold pockets, igniter port, bolt holes |

---

## Gallery

### 1 kN Rocket Engine
*Physics-driven design — optimised geometry from thermochemistry to slicer-ready STL.*

```python
python Examples/advanced_rocket_engine.py --no-render
```

### TPMS Lattice Showcase
*8 lattice types — skeletal and sheet modes, glass and metal materials, cylindrical and polar coordinate warping.*

```python
python Examples/example_lattices.py
```

### Lidinoid Heat Exchanger
*Cutaway housing reveals a Lidinoid TPMS core.*

```python
python Examples/example_heat_exchanger.py
```

### Swept Pipes & Variable-Radius Splines
*Branching pipe with smooth-union fillet; helical variable-radius spline.*

```python
python Examples/example_pipes.py
```

---

## All examples

| File | What it demonstrates |
|------|----------------------|
| `advanced_rocket_engine.py` | Full physics-to-STL engine design workflow |
| `main.py` | Boolean ops — glass + copper + gyroid sheet |
| `example_lattices.py` | All TPMS types, skeletal/sheet, cylindrical/polar |
| `example_heat_exchanger.py` | Lidinoid core in cutaway housing |
| `example_lenses.py` | CSG optical lenses, glass refraction |
| `example_frosted_glass.py` | Surface roughening, frosted glass materials |
| `example_pipes.py` | Straight pipe, sweep branching, helical spline |
| `example_sprawling_tree.py` | Procedural fractal tree, emissive glass |
| `example_field_infill.py` | Point cloud field → variable-density infill |
| `example_mesh_import.py` | STL/3MF import, marching cubes export |
| `example_primitives.py` | All built-in primitives with glass materials |
| `example_grid_variants.py` | GridLattice orthogonal / diagonal / reinforced |
| `example_fluid_system.py` | Particle fluid simulation |
| `example_sweep.py` | Sweep primitive along arbitrary paths |
| `example_spline.py` | Variable-radius spline geometry |
| `example_pointcloud.py` | Point cloud rendering and field sampling |
| `example_threads.py` | ISO/UNC screw thread geometry |

---

## Controls

| Input | Action |
|-------|--------|
| `LMB drag` | Orbit camera |
| `Shift + LMB` / `MMB` | Pan |
| `RMB drag` / scroll | Zoom |
| `R` | Reset camera |
| `O` | Toggle auto-orbit |
| `B` | Cycle out-of-bounds mode |
| `L` / `P` | Toggle bounding box / floor |
| `G` | Toggle reference objects |
| `ESC` | Quit |

The **Controls panel** (opened with `show_controls=True`) provides live access to quality presets, slice planes, SDF cache, and video capture.

---

## Performance

The renderer uses progressive quality: quality 0 (fast preview) while the camera moves, stepping up once it settles. TAA accumulation builds anti-aliased frames at no extra per-frame cost. The BVH spatial structure reduces SDF evaluations from O(N) to O(log N) for complex sweep/spline objects.

| Setting | FPS (1280×720, complex lattice scene) |
|---------|--------------------------------------|
| Quality 0 (moving) | 30–60 FPS |
| Quality 1 | 15–30 FPS |
| Quality 2 | 5–15 FPS |

For STL export, the adaptive resolution algorithm in the rocket engine example ensures the smallest printable feature (orifice Ø, channel wall, land width) is covered by at least 3 voxels, clamped to the [128, 512] range.

---

## License

MIT
