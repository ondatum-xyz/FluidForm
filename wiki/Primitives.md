# Primitives

All classes below live in `fluidform/primitives.py` and subclass `GeometryObject` (see [Core Concepts](Core-Concepts)). Every constructor accepts `**kwargs` for material params (`color`, `alpha`, `metallic`, `roughness`, `ior`, `diffusivity`, `emissivity`, `radiance`) on top of the geometry params listed. Unless noted, every shape also takes `orientation=<identity quaternion>` for rotation.

See `Examples/Basic/example_primitives.py` for a reference gallery containing every shape below in one scene.

## Core shapes

| Class | Signature | Notes |
|---|---|---|
| `Box` | `(center, bounds, orientation=identity, **kwargs)` | `bounds` = half-extents |
| `Sphere` | `(center, radius, **kwargs)` | No `orientation` — spheres are rotationally symmetric |
| `Cylinder` | `(radius, height, center=(0,0,0), orientation=identity, **kwargs)` | |
| `Torus` | `(center, tx, ty, orientation=identity, **kwargs)` | `tx` = major radius, `ty` = tube radius |
| `Capsule` | `(height, radius, center=(0,0,0), orientation=identity, **kwargs)` | A factory function, not a class — returns a `RoundCone` with equal end radii |
| `RoundCone` | `(center, r1, r2, height, orientation=identity, **kwargs)` | Tapered capsule; `r1` = base radius, `r2` = apex radius |
| `Cone` | `(radius_1, radius_2, height, center=(0,0,0), orientation=identity, **kwargs)` | |
| `Pyramid` | `(height, base_size, center=(0,0,0), orientation=identity, **kwargs)` | Square base `base_size` per side, exact SDF |

## Rounded & faceted variants

| Class | Signature |
|---|---|
| `RoundedBox` | `(center, bounds, radius=1.0, orientation=identity, **kwargs)` |
| `RoundedCylinder` | `(center, radius, rounding, height, orientation=identity, **kwargs)` |
| `Ellipsoid` | `(center, radii, orientation=identity, **kwargs)` — `radii` is a per-axis vector |
| `Octahedron` | `(center, size, orientation=identity, **kwargs)` |
| `HexPrism` | `(center, radius, height, orientation=identity, **kwargs)` |
| `TriangularPrism` | `(center, base_radius, height, orientation=identity, **kwargs)` |
| `Link` | `(center, length, ring_radius, tube_radius, orientation=identity, **kwargs)` — a chain link (bent torus) |

## Cuts & wedges

| Class | Signature |
|---|---|
| `CutSphere` | `(center, radius, cut_height, orientation=identity, **kwargs)` |
| `CutHollowSphere` | `(center, radius, cut_height, thickness, orientation=identity, **kwargs)` |
| `SolidAngle` | `(center, radius, half_angle, orientation=identity, **kwargs)` — a "pac-man" sphere wedge |
| `DeathStar` | `(center, ra, rb, d, orientation=identity, **kwargs)` |
| `Vesica` | `(center, r, d, orientation=identity, **kwargs)` — lens shape, symmetric about Y |

## Tubes, paths & sweeps

| Class | Signature | Notes |
|---|---|---|
| `Pipe` | `(height, radius, thickness, center=(0,0,0), orientation=identity, **kwargs)` | Hollow tube; `radius` is the mean (mid-wall) radius |
| `Helix` | `(radius, height, pitch, thickness, center=(0,0,0), orientation=identity, **kwargs)` | |
| `Spline` | `(points, radius=0.1, radii=None, closed=None, subdivisions=40, grid_res=64, adaptive=False, tolerance=0.01, **kwargs)` | Catmull-Rom spline tube, baked to a `grid_res³` SDF grid via BVH. `radii` overrides `radius` for a variable-radius pipe |
| `Sweep` | `(path_points, primitive, radii=None, closed=None, subdivisions=40, grid_res=64, adaptive=True, tolerance=0.05, **kwargs)` | Subclass of `Spline` — sweeps an arbitrary cross-section (a `Box`/`Sphere`/`Cylinder` instance) along a path, instead of a circular tube |
| `LineSegments` | `(vertices, indices, thickness=0.02, grid_res=128, **kwargs)` | Unlit/flat-shaded by default (good for wireframes, procedural trees — see `example_procedural_tree.py`) |
| `RevolutionSolid` | `(profile, center=None, grid_res=64, orientation=None, **kwargs)` | Revolves a closed 2D `[(r, z)]` polygon around the local Y axis |
| `Polyhedron` | `(points, center=(0,0,0), orientation=identity, grid_res=32, **kwargs)` | Builds a convex hull (Quickhull) from a point set, baked to an SDF grid |
| `EvolvingSection` | `(section, length, band=(None, 0), envelope=True, skin=0, twist=0, center=None, orientation=None, **kwargs)` | In `fluidform.evolving_section`. A solid whose cross-section evolves along its axis: the band `lo <= F <= hi` of a section generator — `SplittingSection` (one channel budding into `arity**levels`, arity 2/3/4, optional symmetric re-merge, pointed 2-way crotches, Murray's-law radii), `MazeSection` (a spanning-tree maze grown tip-first from a hub; exact distance) `DiscSplittingSection` (budding laid out to fill a circle, 2-way pointed splits), `TransitionSection` (that round core's channels glide to a rectangular layout while the envelope morphs round to rectangular; sections may supply an `envelope_dist` shape), `ChainSection` (budding, then a maze in every bud), or `FingeringSection` (a two-fluid interface twisted into nested spirals; each fluid stays one piece). Hot / wall / cold parts are three bands of one generator. `SectionStrip` lays slices at stations side by side. See `example_coral_cores.py` |
| `PlanarFractal` | `(levels=4, width=36, leaf_radius=0.8, branch_angle_deg=40, leaf_length=20, stem_length=0, murray_exponent=3, blend=0.5)` | In `fluidform.fractal_manifold`. A flat fractal tree: a trunk forking in two `levels` times in one plane into `2**levels` parallel leaf channels on a uniform pitch, Murray radii, equal paths. A building block: `channel(q)` with `q = (a, b, c)` (along, across, through the sheet), for a wall panel's channel row or an injector bar's manifold. Tested in `Tests/test_fractal_manifold.py` (P1-P4) |
| `FractalManifold` | `(center=None, orientation=None, spec=None, levels=6, inlet_diameter=12, width=64, branch_angle_deg=45, tube_length=40, inlet_length=20, murray_exponent=3, blend=0.6, mirror=True, **kwargs)` | In `fluidform.fractal_manifold`. An inlet that bifurcates `levels` times into `2**levels` tubes (and, mirrored, back into one outlet): equal path lengths, Murray's-law radii. Analytic, and O(levels) to evaluate however many branches. `spec.summary()` prints the dimensions; `channel(q)` is the local-frame SDF for building walls round it. See `example_fractal_mixer.py` |

## Threads

`Thread(designation, length=None, external=True, center=None, orientation=None, **kwargs)` — an analytic threaded-interface SDF covering ISO metric, UNC/UNF, NPT, BSPP/BSPT, and AN/MS aerospace standards. `designation` is a string like `"M8"`, `"1/4-28 UNF"`, `"1/4 NPT"`, `"G1/4 BSP"`, or `"AN6"`. `length` defaults to 5 full turns if omitted. `external=False` gives the internal (nut) form: its solid is everything outside the bore, so intersect a boss with it to get a tapped hole. To tap a hole by subtraction, subtract the ordinary external `Thread` from the block (`block.subtraction(Thread("M10", length=...))`), as `example_threads.py` does; subtracting an `external=False` thread would remove the whole slab and leave only the plug. Use `list_threads(pattern="")` to enumerate every supported designation, `lookup_thread(designation)` for the raw spec, and `thread.print_spec()` to dump the resolved dimensions. See `Examples/Basic/example_threads.py` for every standard side by side, and `Examples/Advanced/advanced_rocket_engine.py` for threads in their real role (AN and NPT ports on an injector head).

## Building shapes up

Every primitive above is a single `GeometryObject`. To combine them — booleans, smooth blends, twist/bend, tiling, patterns — see [Boolean CSG & Transforms](Boolean-CSG-and-Transforms). To texture a surface, see `surface_roughen()` on the same page. To turn any of the above into printable lattice infill instead of a solid, see [Infills & Lattices](Infills-and-Lattices).
