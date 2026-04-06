# FluidForm Examples

Curated set of examples showcasing FluidForm's capabilities.
Run any example from the project root:

```bash
python Examples/<example_name>.py
```

---

## Getting Started

### `example_primitives.py`
**Primitive Gallery** — reference scene with every built-in SDF primitive
(Box, Sphere, Torus, Cylinder, Cone, Helix, Pyramid, Polyhedron, Capsule)
each given a distinct material. Start here.

---

## Geometry & Modelling

### `example_lattices.py`
**TPMS Lattice Showcase** — all Triply Periodic Minimal Surface infill types
(Gyroid, Schwarz P, Schwarz D) in skeletal and sheet modes. Ideal for
understanding lattice infill design for 3D printing.

### `example_lenses.py`
**Optical Lenses** — biconvex, biconcave, plano-convex, and meniscus lenses
built entirely from sphere boolean operations. Best in Ray Trace mode.

### `example_pipes.py`
**Pipes, Splines & Sweeps** — hollow tubes (Pipe), variable-radius organic
curves (Spline), and arbitrary profile extrusions (Sweep). Covers typical
engineering routing and fairing workflows.

### `example_mesh_import.py`
**Mesh Import Round-Trip** — loads STL/3MF files, converts to SDF via
voxelisation, applies boolean operations, and exports back to STL via
Marching Cubes. Full implicit-to-mesh pipeline.

---

## Materials & Rendering

### `example_frosted_glass.py`
**Glass & Materials** — full material range: clear glass, frosted glass,
coloured glass, copper, gold, brushed aluminium. Best in Ray Trace mode for
path-traced refraction and reflection.

---

## Engineering Applications

### `example_heat_exchanger.py`
**Heat Exchanger Core** — Lidinoid and Gyroid TPMS lattices as internal
surface structures in a heat exchanger housing. Demonstrates why TPMS is
ideal for high-surface-area thermal devices.

### `example_threads.py`
**Thread Standards** — comprehensive showcase of ISO, UNC, UNF, NPT, BSP,
and AN thread primitives with a practical rocket engine assembly demo.
Includes thread mating, clearance fits, and cross-section views.

---

## Dynamic Scenes

### `example_dynamic_spheres.py`
**Solid vs Gyroidal Spheres** — two spheres orbit a common centre in real time.
One is solid gold; the other is a gyroid-infilled sphere (Gyroid ∩ Sphere).
They counter-rotate so they sweep past each other frame by frame, driven by
direct attribute mutation + `sync_objects_to_gpu()` each frame. A clear
side-by-side showcase of solid vs lattice geometry in motion.

## Simulation

### `example_fluid_gyroid.py`
**Fluid Through a Gyroid** — real-time particle fluid simulation with a
gyroid lattice as both visual geometry and SDF collision obstacle. Physics
steps automatically inside the render loop.

---

## Creative & Procedural

### `example_sprawling_tree.py`
**Procedural Tree** — recursive fractal branching tree built from hundreds
of tapered LineSegment SDFs. Demonstrates BVH scalability on complex scenes.

### `example_pointcloud.py`
**Galaxy Point Cloud** — 100 k+ point spiral galaxy rendered as a live
point cloud. Shows the PointCloud primitive for scientific visualisation.

---

## Tools & Export

### `example_voxelizer.py`
**Voxelizer** — converts a multi-object SDF scene to a solid voxel grid,
prints fill statistics, exports a `x,y,z,r,g,b` CSV, and opens an
interactive rotating 3D point-cloud viewer.

### `example_field_infill.py`
**Field-Driven Infill** — spatially-varying lattice density driven by a
PointCloudField (Gaussian RBF). Thickens the infill near stress
concentrators, thins it elsewhere.

---

---

## ShapeKernel

The `ShapeKernel/` subfolder contains FluidForm recreations of the
[LEAP71 ShapeKernel](https://github.com/leap71/LEAP71_ShapeKernel/tree/main/Examples)
example set — 17 examples covering primitives, surface modulation, lattice infills,
and implicit geometry. See `ShapeKernel/README.md` for the full correspondence table.

```bash
python Examples/ShapeKernel/example_gyroid_sphere.py
python Examples/ShapeKernel/example_smooth_offset.py
```

---

## Benchmarks

The `Benchmark/` subfolder contains performance-regression scenes used by
the test suite — not intended as user examples.

## Archive

The `Archive/` subfolder contains older examples superseded by the above
(grid_variants, sweep, spline, references, image_import, mesh_generation,
mesh_polycore, fluid_system). They still run but are not actively maintained.
