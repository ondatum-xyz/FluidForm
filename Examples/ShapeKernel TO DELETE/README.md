# FluidForm — ShapeKernel Examples

Faithful recreations of the [LEAP71 ShapeKernel](https://github.com/leap71/LEAP71_ShapeKernel/tree/main/Examples)
example set, expressed using FluidForm's SDF primitives and GPU renderer.

Run any example from the **project root**:

```bash
python Examples/ShapeKernel/example_sphere.py
```

---

## Correspondence Table

| ShapeKernel (C#) | FluidForm (Python) | Key difference |
|---|---|---|
| `Ex_BaseBoxShowCase` | `example_box.py` | Surface modulation via `surface_roughen` (noise-based) instead of analytic functions |
| `Ex_BaseCylinderShowcase` | `example_cylinder.py` | Radius modulation approximated with CSG and `RoundedCylinder` |
| `Ex_BaseLensShowCase` | `example_lens.py` | `Vesica` + sphere CSG intersections |
| `Ex_BasePipeSegmentShowCase` | `example_pipe_segment.py` | Arc segments via `Pipe` ∩ `Box` CSG |
| `Ex_BasePipeShowCase` | `example_pipe.py` | `Pipe`, `Helix`, `Capsule` |
| `Ex_BaseRingShowCase` | `example_ring.py` | `Torus` + `Link` (chain-link) |
| `Ex_BaseSphereShowCase` | `example_sphere.py` | `Sphere`, `CutSphere`, `CutHollowSphere`, `SolidAngle` |
| `Ex_BasicLattices` | `example_lattices_nodes.py` | Node+beam via union of `Sphere`+`Capsule`; TPMS as alternative |
| `Ex_ImplicitGyroidGenus` | `example_gyroid_genus.py` | `Torus.intersection(Gyroid)` — exact equivalent |
| `Ex_ImplicitGyroidSphere` | `example_gyroid_sphere.py` | `Sphere.intersection(Gyroid)` — exact equivalent |
| `Ex_ImplicitSuperEllipsoid` | `example_superellipsoid.py` | `Octahedron` / `Ellipsoid` / `RoundedBox` family |
| `Ex_LatticeManifoldShowCase` | `example_lattice_manifold.py` | `GyroidShell`, `FischerKoch`, `SplitP` thin-wall surfaces |
| `Ex_LatticePipeShowCase` | `example_lattice_pipe.py` | `Pipe.intersection(Gyroid/SchwarzP/GridLattice)` |
| `Ex_MeshPainterShowCase` | `example_mesh_painter.py` | `MeshObject` + `show_overhang` flag |
| `Ex_MeshTrafoShowCase` | `example_mesh_transform.py` | `MeshObject` with quaternion rotation + CSG union |
| `Ex_OverOffsetShowCase` | `example_smooth_offset.py` | Smooth boolean blend (`k` parameter on union/subtraction) |
| `ExampleSpline` | `example_spline.py` | `Helix` + multiple primitives along curved paths |

---

## Notes on Translation

**Surface modulation:** ShapeKernel allows analytic radius functions (e.g. `r(φ) = r₀ + A·sin(nφ)`).
FluidForm's `surface_roughen(scale, magnitude, octaves)` applies Perlin noise perturbation.
For exact sinusoidal modulation, subclass `GeometryObject` and override `SDF`.

**Lattice nodes/beams:** ShapeKernel builds discrete node-beam lattices; FluidForm's TPMS
infills (Gyroid, GridLattice) provide the equivalent for AM design, with smooth topology
and no sharp junctions.

**Voxel offset/fillet:** ShapeKernel's `PicoGK.Voxels.Offset()` has no direct equivalent.
The `k` blend radius on `union(k=...)` and `subtraction(k=...)` creates smooth fillets.
`RoundedBox` provides explicit corner/edge rounding.

**Mesh operations** (`example_mesh_painter.py`, `example_mesh_transform.py`): These require
an STL file. Place any mesh at `Examples/ShapeKernel/assets/model.stl` or update the path
in the script. A simple test mesh can be exported from any other FluidForm example.
