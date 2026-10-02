# FluidForm Examples

Run any example from the project root:

```bash
python Examples/<Basic|Advanced|Features>/<example_name>.py
```

| Folder | What's in it |
|---|---|
| `Basic/` | One building block per script — short, single-concept, fast to start. Start here. |
| `Advanced/` | Engineering-scale scenes: several coordinated parts, derived geometry, presentation-quality rendering. |
| `Features/` | Short demos of one subsystem (point clouds, voxeliser, volume meshing, …). |
| `Benchmark/` | Performance-regression scenes; not written as user examples. |
| `Models/` | Sample mesh assets (`Stanford_Bunny_sample.stl`). |

**Startup times.** The first run of an example compiles its Taichi
kernels; later runs load them from the offline cache. The times below are
first-run (cold) / cached (warm) to the first rendered frame, measured
headlessly on Apple Silicon (Metal). Ray Trace mode compiles separately the
first time you switch to it (R key), which adds roughly a minute.

To smoke-test every example without opening windows:

```bash
python Tests/run_examples_headless.py
```

---

## Suggested learning order

1. `Basic/example_primitives.py` — the shape vocabulary
2. `Basic/example_booleans.py` — combining shapes (and the one-op-per-object rule)
3. `Basic/example_transforms.py` — placing, rotating, warping and repeating
4. `Basic/example_materials.py` — how objects look
5. `Basic/example_lattices.py` — TPMS infills, the reason FluidForm exists
6. `Basic/example_noise.py` — surface noise and coordinate warps
7. `Basic/example_pipes.py`, `Basic/example_mesh_import.py`, `Basic/example_references.py` — routing, imported meshes, construction aids
8. `Advanced/example_conformal_cooling.py` — your first full part built from custom SDFs
9. `Advanced/example_heat_exchanger.py` — the flagship
10. Everything else in `Advanced/` and `Features/` as interest takes you

---

## Basic — building blocks

### `Basic/example_primitives.py`
**Primitive Gallery** — every built-in SDF primitive in a 4×5 grid: core
shapes, rounded/ellipsoidal variants, curves and cuts, plus a few modifier
and CSG combinations. Startup: @@example_primitives@@.

### `Basic/example_booleans.py`
**Boolean Operations** — hard and smooth union, subtraction (notched and
dimpled boxes), intersection (rounded die, lens), a hollow sphere by
subtraction and the same wall made with `thicken()`. Each object carries
exactly one CSG op. Startup: @@example_booleans@@.

### `Basic/example_transforms.py`
**Transforms & Patterns** — `center=` translation, quaternion `orientation=`
rotation, a mirrored pair, `apply_shear`, `apply_twist`, and the
linear/grid/circular patterns and `tile()`. Warps and patterns act about the
world axes, which the docstring explains. Startup: @@example_transforms@@.

### `Basic/example_materials.py`
**Materials** — the same sphere in every material family: dielectric
roughness sweep, metals (presets and raw kwargs), glass (clear, tinted,
frosted, high-IOR) and emitters. Best in Ray Trace mode.
Startup: @@example_materials@@.

### `Basic/example_glass_materials.py`
**Glass & Material Showcase** — a closer look at glass: clear, frosted,
tinted and metallic side by side, with `surface_roughen()` for frosted/iced
glass with no texture maps. Startup: @@example_glass_materials@@.

### `Basic/example_lattices.py`
**TPMS Lattice Showcase** — every built-in TPMS infill (Gyroid, Schwarz P/D,
GridLattice, Fischer–Koch, Split-P, GyroidShell) in a 4×4 grid: skeletal and
sheet variants, novel containers, cylindrical/polar warping, and an explicit
node + beam lattice for comparison. Startup: @@example_lattices@@.

### `Basic/example_noise.py`
**Noise & Deformation** — `surface_roughen` at several scales/magnitudes,
shear and twist domain warps (stacked with roughening), and a Gyroid in
Cartesian, cylindrical and polar coordinates. Startup: @@example_noise@@.

### `Basic/example_pipes.py`
**Pipes, Segments, Splines & Sweeps** — 3×3 gallery of tube/path
primitives: basic pipes, angular segments (`Pipe ∩ Box`), Helix, a branching
`Sweep` with a smooth-union weld, and a variable-radius hollow `Spline`.
Startup: @@example_pipes@@.

### `Basic/example_mesh_import.py`
**Mesh Import Round-Trip** — the Stanford Bunny STL voxelised into a 128³
SDF, smooth-unioned with a sphere, and exported back to STL (press `E`).
Press `H` for the overhang heat-map. Startup: @@example_mesh_import@@.

### `Basic/example_references.py`
**Reference Geometry** — Gizmos, datum planes clipped to the build chamber,
and construction lines. Startup: @@example_references@@.

### `Basic/example_reference_image.py`
**Reference Image Overlay** — a picture-in-picture reference image with
pan/zoom/opacity controls in the "Reference" panel tab, for tracing profiles
or matching materials. Startup: @@example_reference_image@@.

### `Basic/example_dynamic_spheres.py`
**Solid vs Gyroidal Spheres** — two counter-orbiting spheres (solid gold and
Gyroid-infilled) moved every frame by attribute mutation +
`sync_objects_to_gpu()`. The minimal pattern for animated scenes.
Startup: @@example_dynamic_spheres@@.

---

## Advanced — engineering-scale scenes

### `Advanced/example_heat_exchanger.py`
**Gyroid Heat Exchanger** — a counterflow heat exchanger whose core is one
graded gyroid field: hot and cold labyrinths and the wall between them are
thresholds of the same field, so they can never mix. Housing with volute
cold headers, port fittings, a printable cradle and a section cut. Every
part is a custom `direct_sdf` primitive. `main.py` at the repo root is a
shim for this file, used by `Renders/generate_renders.py`.
Startup: @@example_heat_exchanger@@.

### `Advanced/example_conformal_cooling.py`
**Conformal-Cooled Mould Core Insert** — a printed tool-steel core insert
with a spiral cooling channel held at constant depth under the moulding
surface, risers and galleries derived from the spiral, a graded gyroid
interior, brass fittings and dowels, and the ejected moulding.
Quarter-section cutaway. Startup: @@example_conformal_cooling@@.

### `Advanced/example_mechanical_assembly.py`
@@desc_mechanical_assembly@@ Startup: @@example_mechanical_assembly@@.

### `Advanced/example_am_showcase.py`
@@desc_am_showcase@@ Startup: @@example_am_showcase@@.

### `Advanced/example_fluid_gyroid.py`
**Gyroid Packed-Bed Filter** — a recirculating rig: particle fluid from a
nozzle hits a deflector, runs down a funnel, trickles through a gyroid
packed bed in a glass housing and drains into a sump, from which a "pump"
recycles it. The lattice is both rendered geometry and the collision
obstacle; Darcy-style bed drag is a small per-frame Taichi kernel.
Startup: @@example_fluid_gyroid@@.

### `Advanced/advanced_rocket_engine.py`
**Rocket Engine Cutaway** — a small liquid rocket engine from SDF primitives
with a quarter-section cut: a copper chamber and bell nozzle
(`RevolutionSolid`), a tube-wall cooling jacket of `Spline` tubes, and a
coaxial swirl injector. `build_engine()` is reused headlessly by
`Renders/generate_rocket_engine_render.py`.
Startup: @@advanced_rocket_engine@@.

### `Advanced/example_injector_head.py`
**Rocket Injector Head** — the `Thread` primitive across every supported
standard (ISO metric, UNC/UNF, NPT, BSP, AN), CSG-tapped bores, and a full
injector head with propellant inlets, an instrumentation port and mounting
bosses. Startup: @@example_injector_head@@.

---

## Features — single-subsystem demos

### `Features/example_field_infill.py`
**Field-Driven Infill** — a `PointCloudField` bakes a Gaussian RBF density
into a voxel grid that modulates Gyroid thickness: reinforce only where
stress concentrators demand it. Startup: @@example_field_infill@@.

### `Features/example_lenses.py`
**Optical Lenses** — 8 lens profiles from CSG (biconvex, plano-concave,
plano-convex, meniscus, ball, vesica, dome, bowl) in front of a red sphere
so refraction is visible. Startup: @@example_lenses@@.

### `Features/example_pointcloud.py`
**Point Cloud Galaxy** — a procedural spiral galaxy generated in NumPy and
rendered with the `PointCloud` system. Startup: @@example_pointcloud@@.

### `Features/example_voxelizer.py`
**Voxelizer Showcase** — a multi-object scene converted to a solid voxel
grid on the GPU, fill statistics, CSV export, and an interactive rotating
point-cloud viewer. Startup: @@example_voxelizer@@.

### `Features/example_polyhex_meshing.py`
**PolyHex Volume Meshing** — an implicit SDF converted to a hybrid
hex/polyhedral volume mesh, rendered as a wireframe.
Startup: @@example_polyhex_meshing@@.

### `Features/example_procedural_tree.py`
**Procedural Fractal Tree** — a 10-level recursive tree from tapered
`LineSegments`, with emissive glass leaves; BVH acceleration keeps hundreds
of primitives interactive. Startup: @@example_procedural_tree@@.

---

## Benchmarks

`Benchmark/` holds performance-regression and stress scenes. They aren't
maintained as user examples and aren't run by `run_examples_headless.py`.
