# Primitives

The built-in shapes. All of them are imported from the top-level package and are `GeometryObject`s (see [Core Concepts](Core-Concepts)).

```python
from fluidform import Box, Camera, Cylinder, Scene, Sphere, Torus

shapes = [
    Box(center=(-9, 2, 0), bounds=(2, 2, 2), color=(0.8, 0.3, 0.2)),
    Sphere(center=(-3, 2, 0), radius=2, color=(0.2, 0.6, 0.8)),
    Cylinder(radius=2, height=4, center=(3, 2, 0), color=(0.3, 0.7, 0.3)),
    Torus(center=(9, 1, 0), tx=2, ty=0.8, color=(0.8, 0.7, 0.2)),
]
scene = Scene(name="Primitives", camera=Camera(pos=(0, 10, 28), target=(0, 2, 0)), objects=shapes)
scene.start()
```

## Conventions

- **Arguments.** The tables give each constructor's arguments in order, with defaults. Arguments without a default are required. Some classes take `center` first and others take the dimensions first, so keyword arguments are the safest way to call them.
- **`center`** is the position in world space. Where it has a default, the default is `(0, 0, 0)`.
- **`orientation`** is a unit quaternion `(x, y, z, w)`. The default `(0, 0, 0, 1)` is no rotation. `Sphere` has no `orientation`.
- **Axis.** Shapes with an axis (cylinder, cone, pipe, helix, thread and so on) lie along their local Y axis unless the table says otherwise. Y is up.
- **`**kwargs`.** Every constructor also accepts the material and label arguments of `GeometryObject`: `color`, `alpha`, `metallic`, `roughness`, `ior`, `diffusivity`, `emissivity`, `radiance`, `name`, `info`.
- **Dimensions are attributes.** After construction they can be read and changed (`sphere.radius = 3`). In a live scene, call `scene.sync_objects_to_gpu()` afterwards.

A helper for orientations:

```python
import math

from fluidform import Cylinder

def quat_axis_angle(axis, degrees):
    """Unit quaternion (x, y, z, w) for a rotation about `axis`."""
    n = math.sqrt(sum(a * a for a in axis))
    s = math.sin(math.radians(degrees) / 2.0) / n
    return (axis[0] * s, axis[1] * s, axis[2] * s, math.cos(math.radians(degrees) / 2.0))

# A cylinder lying along X: its Y axis rotated 90 degrees about Z
rod = Cylinder(radius=1, height=10, center=(0, 1, 0), orientation=quat_axis_angle((0, 0, 1), 90))
```

## Basic solids

| Class | Arguments | Geometry |
|---|---|---|
| `Box` | `center, bounds, orientation=(0, 0, 0, 1)` | `bounds` are the half-extents `(hx, hy, hz)`. The box measures twice that on each axis. |
| `Sphere` | `center, radius` | |
| `Cylinder` | `radius, height, center=(0, 0, 0), orientation=(0, 0, 0, 1)` | `height` is the full length along Y. |
| `Cone` | `radius_1, radius_2, height, center=(0, 0, 0), orientation=(0, 0, 0, 1)` | A truncated cone with flat ends. `radius_1` is the radius at the bottom (`y = -height/2`), `radius_2` at the top. The values are stored as the attributes `r1`, `r2` and `h`. |
| `Torus` | `center, tx, ty, orientation=(0, 0, 0, 1)` | `tx` is the ring radius (centre of the torus to centre of the tube). `ty` is the tube radius. The ring lies in the XZ plane. |
| `Pyramid` | `height, base_size, center=(0, 0, 0), orientation=(0, 0, 0, 1)` | Square base with side `base_size` at `y = -height/2`. Apex at `y = +height/2`. |
| `Ellipsoid` | `center, radii, orientation=(0, 0, 0, 1)` | `radii` is `(rx, ry, rz)`. The distance is approximate away from the surface. |
| `Octahedron` | `center, size, orientation=(0, 0, 0, 1)` | Regular octahedron. `size` is the distance from the centre to each vertex. |

## Rounded solids

| Class | Arguments | Geometry |
|---|---|---|
| `RoundedBox` | `center, bounds, radius=1.0, orientation=(0, 0, 0, 1)` | `bounds` are the outer half-extents. The edges and corners are rounded inwards by `radius`, so the box does not grow. |
| `RoundedCylinder` | `center, radius, rounding, height, orientation=(0, 0, 0, 1)` | `radius` and `height` are the outer dimensions. `rounding` is the edge radius. Keep it no larger than `radius` and `height/2`. |
| `RoundCone` | `center, r1, r2, height, orientation=(0, 0, 0, 1)` | Two spheres joined by a smooth taper. The sphere of radius `r1` is centred at `y = -height/2` and the sphere of radius `r2` at `y = +height/2`. The overall length is `height + r1 + r2`. |
| `Capsule` | `height, radius, center=(0, 0, 0), orientation=(0, 0, 0, 1)` | A function, not a class. It returns a `RoundCone` with both radii equal to `radius`. `height` is the distance between the centres of the two end hemispheres, so the overall length is `height + 2 * radius`. |

## Prisms and rings

| Class | Arguments | Geometry |
|---|---|---|
| `HexPrism` | `center, radius, height, orientation=(0, 0, 0, 1)` | Hexagonal prism along Y. `radius` is the distance from the axis to the middle of each flat face (half the width across flats). `height` is the full length. |
| `TriangularPrism` | `center, base_radius, height, orientation=(0, 0, 0, 1)` | Equilateral triangular prism along **Z**. `base_radius` is the distance from the axis to each vertex. One vertex points along +Y. `height` is the full length along Z. |
| `Pipe` | `height, radius, thickness, center=(0, 0, 0), orientation=(0, 0, 0, 1)` | A hollow tube along Y. `radius` is the mid-wall radius and `thickness` the wall thickness. The outer radius is `radius + thickness/2`. |
| `Link` | `center, length, ring_radius, tube_radius, orientation=(0, 0, 0, 1)` | A chain link in the XY plane, elongated along Y. `length` is half the length of the straight sections. `ring_radius` is the radius of the end bends, measured to the centre of the tube. `tube_radius` is the radius of the tube. |
| `Helix` | `radius, height, pitch, thickness, center=(0, 0, 0), orientation=(0, 0, 0, 1)` | A coil around Y. `radius` is the coil radius, `pitch` the rise per turn, `thickness` the radius of the wire, and `height` the full length. |

## Cut and special shapes

| Class | Arguments | Geometry |
|---|---|---|
| `CutSphere` | `center, radius, cut_height, orientation=(0, 0, 0, 1)` | The part of a sphere above the plane `y = cut_height`. `0` gives a hemisphere, a positive value a smaller cap, a negative value more than a hemisphere. Requires `abs(cut_height) < radius`. |
| `CutHollowSphere` | `center, radius, cut_height, thickness, orientation=(0, 0, 0, 1)` | A spherical shell with an opening at the top, cut at about `y = cut_height`. The wall extends `thickness` either side of `radius`, so it is `2 * thickness` thick. |
| `SolidAngle` | `center, radius, half_angle, orientation=(0, 0, 0, 1)` | A cone-shaped sector of a sphere with its point at `center`, opening towards +Y. `half_angle` is in radians, measured from the Y axis. |
| `DeathStar` | `center, ra, rb, d, orientation=(0, 0, 0, 1)` | A sphere of radius `ra` with a spherical dent. The dent is a sphere of radius `rb` centred `d` along +X. |
| `Vesica` | `center, r, d, orientation=(0, 0, 0, 1)` | A pointed lens, symmetric about Y. It is the overlap of circles of radius `r` whose centres are `2 * d` apart, revolved about Y. The points are at `y = ±sqrt(r² - d²)` and the widest radius is `r - d`. Requires `d < r`. |

## Shapes built from points and paths

These shapes are sampled into a distance grid when they are constructed. `grid_res` sets the resolution of that grid: higher values resolve finer detail, use more memory and take longer to build. Their points are given in world coordinates.

| Class | Arguments | Geometry |
|---|---|---|
| `Spline` | `points, radius=0.1, radii=None, closed=None, subdivisions=40, grid_res=64, adaptive=False, tolerance=0.01` | A round tube along a Catmull-Rom curve through `points`. `radii` gives one tube radius per point and overrides `radius`. `closed=None` closes the curve automatically when the first and last points coincide. `subdivisions` is the number of straight pieces per span. With `adaptive=True` the spans are subdivided to `tolerance` instead. |
| `Sweep` | `path_points, primitive, radii=None, closed=None, subdivisions=40, grid_res=64, adaptive=True, tolerance=0.05` | Sweeps a cross-section along the same kind of curve. The section is the slice of `primitive` through its local XY plane, so place the primitive at the origin. `radii` gives one scale factor per point. |
| `LineSegments` | `vertices, indices, thickness=0.02, grid_res=128` | Round tubes of radius `thickness` between pairs of vertices. `vertices` is an `(N, 3)` array and `indices` an `(M, 2)` array of vertex indices. By default the material is unlit and emits its own colour (white unless `color` is given). |
| `Polyhedron` | `points, center=(0, 0, 0), orientation=(0, 0, 0, 1), grid_res=32` | The convex hull of `points`. The points are relative to `center`. |
| `RevolutionSolid` | `profile, center=None, grid_res=64, orientation=None` | A closed polygon revolved about the Y axis. `profile` is a list of `(r, z)` pairs with `r >= 0`: `r` is the distance from the axis and `z` the height along it. The last point joins the first. |

See [Pipes and Sweeps](Pipes-and-Sweeps) for routing pipework with these.

```python
import numpy as np

from fluidform import Box, LineSegments, Polyhedron, RevolutionSolid, Spline, Sweep

tube = Spline(points=[(-5, 0, 0), (0, 3, 0), (5, 0, 0)], radius=0.6)

rail = Sweep(path_points=[(-5, 0, 4), (0, 3, 4), (5, 0, 4)],
             primitive=Box(center=(0, 0, 0), bounds=(0.5, 0.5, 0.5)))

frame = LineSegments(vertices=np.array([[-4.0, 0, 8], [4, 0, 8], [4, 4, 8]]),
                     indices=np.array([[0, 1], [1, 2]]), thickness=0.3)

tetra = Polyhedron(points=[(-2, -2, -2), (2, -2, -2), (0, 2, 0), (0, -2, 3)], center=(0, 2, -6))

# A tapered ring: inner radius 1, outer radius 3 at the bottom and 2 at the top, 4 high
ring = RevolutionSolid(profile=[(1, -2), (3, -2), (2, 2), (1, 2)], center=(0, 2, -12))

print(tube.evaluate(np.array([[0.0, 3.0, 0.0]])))      # negative: on the centre line of the tube
```

## Threads

`Thread` is a screw thread along the local Y axis, generated from a table of standards.

| Argument | Default | Meaning |
|---|---|---|
| `designation` | required | The thread size as a string, for example `"M8"`, `"M8x1"`, `"1/4-28 UNF"`, `"1/4 NPT"`, `"G1/4 BSP"` or `"AN6"` |
| `length` | `None` | Length along the axis. `None` gives five turns of the thread's pitch. |
| `external` | `True` | `True` for a male thread (a threaded rod). `False` for the internal form described below. |
| `center` | `None` | Position. `None` is the origin. |
| `orientation` | `None` | Rotation. `None` is no rotation. |

The table covers ISO metric coarse and fine, UNC, UNF, NPT, BSPP, BSPT and AN threads. Dimensions are in millimetres. The object exposes `major_r`, `minor_r`, `pitch`, `thread_depth` and `length`, and `print_spec()` prints a summary.

Two helper functions live in `fluidform.primitives` (they are not exported from the top-level package):

| Function | Returns |
|---|---|
| `list_threads(pattern="")` | A sorted list of the designations. `pattern` filters by substring, ignoring case. |
| `lookup_thread(designation)` | The table entry, with the fields `nominal_dia_mm`, `pitch_mm`, `thread_angle_deg`, `taper_rate` and `description`. Raises `KeyError` with suggestions for an unknown designation. |

**Tapping a hole.** Subtract an external thread from the part. Make the thread longer than the part so that the hole breaks through both faces.

```python
from fluidform import Cylinder, Thread
from fluidform.primitives import list_threads, lookup_thread

print(list_threads("M8"))                   # ['M8', 'M8x1']
print(lookup_thread("M10").pitch_mm)        # 1.5

bolt = Thread("M10", length=30.0, center=(0, 15, 0), metallic=1.0, roughness=0.3)
bolt.print_spec()

flange = Cylinder(radius=20, height=12, center=(40, 6, 0))
flange.subtraction(Thread("M10", length=16.0, center=(40, 6, 0)))    # a tapped M10 hole
```

With `external=False` the solid is everything outside the thread, over the thread's length. Intersect a part with it to get the same tapped hole. Do not subtract it: that removes the whole part except a threaded plug.

`Examples/Basic/example_threads.py` shows every standard side by side.

## Every primitive in one script

This script constructs each shape on this page and prints its distance at the origin.

```python
import math

import numpy as np

from fluidform import (
    Box, Capsule, Cone, CutHollowSphere, CutSphere, Cylinder, DeathStar, Ellipsoid, Helix,
    HexPrism, LineSegments, Link, Octahedron, Pipe, Polyhedron, Pyramid, RevolutionSolid,
    RoundCone, RoundedBox, RoundedCylinder, SolidAngle, Sphere, Spline, Sweep, Thread, Torus,
    TriangularPrism, Vesica)

shapes = [
    Box(center=(0, 0, 0), bounds=(1, 2, 3)),
    Sphere(center=(0, 0, 0), radius=2),
    Cylinder(radius=2, height=6),
    Cone(radius_1=4, radius_2=1, height=6),
    Torus(center=(0, 0, 0), tx=5, ty=1),
    Pyramid(height=6, base_size=4),
    Ellipsoid(center=(0, 0, 0), radii=(1, 2, 3)),
    Octahedron(center=(0, 0, 0), size=3),
    RoundedBox(center=(0, 0, 0), bounds=(2, 3, 4), radius=1.0),
    RoundedCylinder(center=(0, 0, 0), radius=3, rounding=0.5, height=6),
    RoundCone(center=(0, 0, 0), r1=3, r2=1, height=6),
    Capsule(height=6, radius=2),
    HexPrism(center=(0, 0, 0), radius=3, height=6),
    TriangularPrism(center=(0, 0, 0), base_radius=3, height=6),
    Pipe(height=6, radius=4, thickness=1),
    Link(center=(0, 0, 0), length=3, ring_radius=2, tube_radius=0.5),
    Helix(radius=4, height=6, pitch=2, thickness=0.6),
    CutSphere(center=(0, 0, 0), radius=4, cut_height=1),
    CutHollowSphere(center=(0, 0, 0), radius=4, cut_height=1, thickness=0.6),
    SolidAngle(center=(0, 0, 0), radius=4, half_angle=math.pi / 4),
    DeathStar(center=(0, 0, 0), ra=4, rb=3, d=4),
    Vesica(center=(0, 0, 0), r=4, d=2),
    Spline(points=[(-5, 0, 0), (0, 3, 0), (5, 0, 0)], radius=0.6),
    Sweep(path_points=[(-5, 0, 0), (0, 3, 0), (5, 0, 0)],
          primitive=Box(center=(0, 0, 0), bounds=(0.5, 0.5, 0.5))),
    LineSegments(vertices=np.array([[-4.0, 0, 0], [4, 0, 0], [4, 4, 0]]),
                 indices=np.array([[0, 1], [1, 2]]), thickness=0.5),
    Polyhedron(points=[(-2, -2, -2), (2, -2, -2), (0, 2, 0), (0, -2, 3)]),
    RevolutionSolid(profile=[(1, -2), (3, -2), (2, 2), (1, 2)]),
    Thread("M8", length=10),
]

origin = np.zeros((1, 3))
for shape in shapes:
    print(f"{type(shape).__name__:16s} {shape.evaluate(origin)[0]:8.3f}")
```

`Examples/Basic/example_primitives.py` shows the shapes in a window.

## Other shape classes

These are also exported from `fluidform` and have their own pages or examples:

| Classes | Where to read |
|---|---|
| `Gyroid`, `SchwarzP`, `SchwarzD`, `GridLattice`, `Lidinoid`, `Neovius`, `FischerKoch`, `SplitP`, `GyroidShell`, `CircularGyroid`, `SphericalGyroid`, `BlendedGyroid` | [Infills and Lattices](Infills-and-Lattices) |
| `MeshObject` | [Mesh Import and Export](Mesh-Import-and-Export) |
| `PipeNetworkBuilder` | [Pipes and Sweeps](Pipes-and-Sweeps) |
| `PointCloud`, `PointCloudField` | [Fields and Point Clouds](Fields-and-Point-Clouds) |
| `FluidSystem` | [Fluid Simulation](Fluid-Simulation) |
| `CustomSDF` | [Custom SDFs](Custom-SDFs) |
| `FractalManifold`, `PlanarFractal`, `EvolvingSection` and its section generators | [Examples](Examples) |

## Next

Combine and deform these shapes with the operators in [Boolean CSG and Transforms](Boolean-CSG-and-Transforms).
