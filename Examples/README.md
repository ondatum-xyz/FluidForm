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
laid out in a 4×5 grid: core shapes (Sphere, Box, Cylinder, Torus, Capsule),
rounded / ellipsoidal variants (Ellipsoid, Octahedron, RoundedBox,
RoundedCylinder, Link), curves and cuts (Cone, Helix, Pyramid, Polyhedron,
CutSphere), and modifier / CSG showcases (SolidAngle, surface_roughen,
hollow via subtraction, smooth union, organic blob from nested smooth
unions). Start here.

---

## Geometry & Modelling

### `example_lattices.py`
**TPMS Lattice Showcase** — every built-in TPMS infill (Gyroid, Schwarz P,
Schwarz D, GridLattice, Fischer–Koch, Split-P, GyroidShell) in a 4×4 grid:
skeletal strut networks, sheet labyrinths, and constant-thickness shell
membranes. Covers novel containers (sphere / torus / pipe ∩ gyroid),
coordinate warping (cylindrical + polar gyroid), and an explicit node +
beam lattice alongside for comparison. Ideal for AM lattice infill design.

### `example_lenses.py`
**Optical Lenses** — 8-lens gallery built from SDF CSG. Row 1: classic
lenses (biconvex, biconcave, plano-convex, meniscus) oriented on a shared
optical axis; Row 2: specialty shapes (ball, vesica piscis, CutSphere dome,
CutHollowSphere bowl). A red background sphere sits behind the gallery so
refraction is visible per lens. Best in Ray Trace mode.

### `example_pipes.py`
**Pipes, Segments, Splines & Sweeps** — 3×3 gallery of every tube / path
primitive. Row 1: basic pipes (straight, tilted, spherical end-cap). Row 2:
angular segments (half-pipe, quarter-pipe, thick-walled quarter) built from
`Pipe ∩ Box`. Row 3: path-based (Helix coil, branching Sweep trunk joined
with a smooth-union weld, variable-radius hollow Spline). Covers typical
engineering routing, welded assemblies, and organic fairing workflows.

### `example_mesh_import.py`
**Mesh Import Round-Trip** — loads the Stanford Bunny STL, voxelises it
into a 128³ SDF grid, demonstrates mesh + primitive CSG (bunny ∪ Sphere
with a k=3 fillet), and exports the combined SDF back to STL via Marching
Cubes (press `E`). Press `H` to toggle an overhang-angle heat-map overlay
(red = faces that would need support structures in FDM/SLM printing).

---

## Dynamic Scenes

### `example_dynamic_spheres.py`
**Solid vs Gyroidal Spheres** — two spheres orbit a common centre in real time.
One is solid gold; the other is a gyroid-infilled sphere (Gyroid ∩ Sphere).
They counter-rotate so they sweep past each other frame by frame, driven by
direct attribute mutation + `sync_objects_to_gpu()` each frame. A clear
side-by-side showcase of solid vs lattice geometry in motion.

---

## Benchmarks

The `Benchmark/` subfolder contains performance-regression scenes used by
the test suite — not intended as user examples.

## Archive

The `Archive/` subfolder contains older / specialised examples that still
run but are not part of the curated gallery: materials (`frosted_glass`),
engineering applications (`heat_exchanger`, `threads`), simulation
(`fluid_gyroid`), creative/procedural (`sprawling_tree`, `pointcloud`),
tools & export (`voxelizer`, `field_infill`, `lod`, `risc_ops`), plus
earlier variants superseded by the curated examples above.
