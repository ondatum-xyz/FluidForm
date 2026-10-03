# FluidForm Examples

Curated set of examples showcasing FluidForm's capabilities, split into two tiers.
Run any example from the project root:

```bash
python Examples/<Basic|Advanced>/<example_name>.py
```

---

## Basic — functionality reference

One script per capability area. Start here to see what FluidForm can do.

### `Basic/example_primitives.py`
**Primitive Gallery** — reference scene with every built-in SDF primitive
laid out in a 4×5 grid: core shapes (Sphere, Box, Cylinder, Torus, Capsule),
rounded / ellipsoidal variants (Ellipsoid, Octahedron, RoundedBox,
RoundedCylinder, Link), curves and cuts (Cone, Helix, Pyramid, Polyhedron,
CutSphere), and modifier / CSG showcases (SolidAngle, surface_roughen,
hollow via subtraction, smooth union, organic blob from nested smooth
unions). Start here.

### `Basic/example_lattices.py`
**TPMS Lattice Showcase** — every built-in TPMS infill (Gyroid, Schwarz P,
Schwarz D, GridLattice, Fischer–Koch, Split-P, GyroidShell) in a 4×4 grid:
skeletal strut networks, sheet labyrinths, and constant-thickness shell
membranes. Covers novel containers (sphere / torus / pipe ∩ gyroid),
coordinate warping (cylindrical + polar gyroid), and an explicit node +
beam lattice alongside for comparison. Ideal for AM lattice infill design.

### `Basic/example_pipes.py`
**Pipes, Segments, Splines & Sweeps** — 3×3 gallery of every tube / path
primitive. Row 1: basic pipes (straight, tilted, spherical end-cap). Row 2:
angular segments (half-pipe, quarter-pipe, thick-walled quarter) built from
`Pipe ∩ Box`. Row 3: path-based (Helix coil, branching Sweep trunk joined
with a smooth-union weld, variable-radius hollow Spline). Covers typical
engineering routing, welded assemblies, and organic fairing workflows.

### `Basic/example_mesh_import.py`
**Mesh Import Round-Trip** — loads the Stanford Bunny STL, voxelises it
into a 128³ SDF grid, demonstrates mesh + primitive CSG (bunny ∪ Sphere
with a k=3 fillet), and exports the combined SDF back to STL via Marching
Cubes (press `E`). Press `H` to toggle an overhang-angle heat-map overlay
(red = faces that would need support structures in FDM/SLM printing).

### `Basic/example_lens_refraction.py`
**Lens Refraction** — a biconvex lens, a plano-concave lens and a ball lens
in front of a test chart (a `RefImage` fixed in the scene: a grid with an
"F" behind each lens), so inversion, magnification and distortion of the
picture read at a glance. Starts in Ray Trace mode, which refraction needs.
Also the per-frame update example: the biconvex lens glides toward the chart
and back (its "F" flips from inverted to upright) by mutating object
attributes and calling `sync_objects_to_gpu()` from a custom loop.

### `Basic/example_references.py`
**Reference Geometry** — Gizmos, reference planes, and reference lines
clipped to the build chamber. Useful for annotating scenes with axes,
datum planes, and dimension lines during engineering design work.

---

## Advanced — engineering design & beauty

Complex, polished showcases — the kind of scenes worth a screenshot.

### `Advanced/example_heat_exchanger.py`
**Cinematic Gyroid Heat Exchanger** — a single Gyroid TPMS field carves one
block into a red-glass hot channel labyrinth, a cyan-glass cool channel
labyrinth, and the copper membrane between them (`Lattice`'s `invert` flag
carves the second, complementary labyrinth of the same surface). Hot flows
through along Z, cool flows through along the perpendicular X — a crossflow
arrangement that gives each fluid its own pair of ports. Product-style
ports, emissive thermal markers, and a dark ray-traced presentation make
the non-mixing dual-domain relationship clear at a glance.

### `Advanced/example_injector_head.py`
**Rocket Injector Head** — Thread primitive across every supported standard
(ISO metric, UNC/UNF, NPT, BSP, AN aerospace), CSG-tapped bores, and a full
rocket engine injector head assembly with fuel/oxidiser inlets, an
instrumentation port, and structural mounting bosses.

### `Advanced/example_procedural_tree.py`
**Procedural Fractal Tree** — a 10-level recursive branching structure built
entirely from tapered `LineSegments` primitives, no mesh required. Emissive
emerald-glass leaves give the canopy a bioluminescent glow. Demonstrates BVH
acceleration holding interactive frame rates across hundreds of primitives.

### `Advanced/example_glass_materials.py`
**Glass & Material Showcase** — clear, frosted, tinted, and metallic
materials side by side. Procedural fractal displacement (`surface_roughen`)
creates frosted/ice-like glass with no texture maps. Best viewed in Ray
Trace mode where refraction and reflection are path-traced with 8 bounces.

### `Advanced/example_lenses.py`
**Optical Lenses** — 8-lens gallery built from SDF CSG. Row 1: classic
lenses (biconvex, plano-concave, plano-convex, meniscus); Row 2: specialty
shapes (ball, vesica piscis, CutSphere dome, CutHollowSphere bowl). A red
background sphere sits behind the gallery so refraction is visible per lens.

### `Advanced/example_field_infill.py`
**Field-Driven Infill** — a `PointCloudField` bakes a Gaussian RBF density
from 3D points into a voxel grid, which then modulates Gyroid infill
thickness — thin near field sources, thick away from them. Practical use:
reinforce printed parts only where stress concentrators demand it.

### `Advanced/example_fluid_system.py`
**Particle Fluid Simulation** — real-time SPH-style fluid poured into a
glass container, with the container acting as an SDF collision boundary.

### `Advanced/example_fluid_gyroid.py`
**Fluid Through a Gyroid** — fluid particles fall through a gyroid-infilled
box under gravity, the gyroid acting as both visual geometry and a physics
obstacle — a striking demo of TPMS surface area and flow characteristics.

### `Advanced/example_pointcloud.py`
**Point Cloud Galaxy** — a 100k-point procedural spiral galaxy rendered via
the `PointCloud` system, showcasing point-based rendering at scale.

### `Advanced/example_voxelizer.py`
**Voxelizer Showcase** — converts a full multi-object scene (gyroid lattice,
sphere, torus column) into a solid-fill voxel grid on the GPU, with an
interactive rotating point-cloud viewer and CSV export.

### `Advanced/example_polyhex_meshing.py`
**PolyHex Volume Meshing** — converts an implicit SDF into a hybrid
hex/polyhedral volume mesh, with hex cells filling the solid core and
boundary voxels classified as poly cells, rendered as a wireframe.

### `Advanced/example_reference_image.py`
**Reference Image Overlay** — loads a reference image as a picture-in-picture
overlay composited into the rendered view, with pan/zoom/opacity controls
in the "Reference" controls tab — useful for tracing profiles or matching
materials against a source image while modelling.

### `Advanced/advanced_rocket_engine.py`
**Rocket Engine Cutaway** — a small liquid rocket engine built entirely from
SDF primitives, shown with a quarter-section cutaway. A copper chamber and
bell nozzle (a `RevolutionSolid` from a closed 2D profile: outer contour plus
reversed inner contour, so the hollow wall costs no CSG operation), a
tube-wall cooling jacket of `Spline` tubes following the nozzle's tapering
exterior, and a coaxial swirl injector (`Pipe` annulus, quaternion-oriented
tangential ports). Self-contained: the dimensions are fixed and plausible,
not computed, since the point is the geometry. `build_engine()` is reused
headlessly by `Renders/generate_rocket_engine_render.py`, which renders on
the raster tier (the scene is all opaque metal, so Ray Traced adds nothing).

---

## Benchmarks

The `Benchmark/` subfolder contains performance-regression scenes used by
the test suite — not intended as user examples.
