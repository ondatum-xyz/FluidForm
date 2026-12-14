# Boolean CSG and Transforms

The operators on this page are methods of `GeometryObject`, so they work on every shape: primitives, lattices, imported meshes and custom SDFs.

## How operators behave

- **An operator modifies the object it is called on and returns that object.** `a.subtraction(b)` changes `a`. It does not make a copy.
- **Operators chain.** Each call wraps the result of the previous ones, in the order written. There is no limit on the number of operators on one object.
- **Only the result goes into the scene.** In `a.subtraction(b)`, list `a` in `Scene(objects=[...])`. Do not list `b` unless you also want to see it as a separate solid.
- **The result keeps the material of the object the operator was called on.**
- **Dimensions stay live.** A boolean keeps a reference to its operand. If you later change the operand's attributes (its `radius`, its `center`), the result follows. Operators applied to the operand *after* the boolean are not included.

```python
from fluidform import Box, Camera, Cylinder, Scene, Sphere

part = (Box(center=(0, 5, 0), bounds=(5, 5, 5), color=(0.75, 0.75, 0.78), metallic=1.0, roughness=0.3)
        .subtraction(Sphere(center=(5, 10, 5), radius=3))            # a scoop out of one corner
        .subtraction(Cylinder(radius=1.5, height=20, center=(0, 5, 0)), k=0)   # a sharp-edged bore
        .union(Sphere(center=(-5, 5, 0), radius=2.5), k=1.0))        # a boss, blended in

scene = Scene(name="Chained booleans", camera=Camera(pos=(-16, 16, 20), target=(0, 5, 0)), objects=[part])
scene.start()
```

## Booleans

| Method | Result |
|---|---|
| `union(other, k=0.1)` | The object and `other` joined together |
| `subtraction(other, k=0.1)` | The object with `other` cut away |
| `intersection(other, k=0.1)` | Only the region inside both |

`k` is the blend radius in scene units. `k=0` gives a sharp edge where the two surfaces meet. A larger `k` rounds the join: a fillet for a union, a rounded edge for a subtraction or an intersection. The default `0.1` is a small visible fillet.

`other` is the second shape. It can itself be the result of earlier operators.

```python
import numpy as np

from fluidform import Box, Sphere

# In the box only, in both, in the sphere only
points = np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [4.5, 0.0, 0.0]])

joined = Box(center=(0, 0, 0), bounds=(2, 2, 2)).union(Sphere(center=(3, 0, 0), radius=2), k=0)
cut = Box(center=(0, 0, 0), bounds=(2, 2, 2)).subtraction(Sphere(center=(3, 0, 0), radius=2), k=0)
common = Box(center=(0, 0, 0), bounds=(2, 2, 2)).intersection(Sphere(center=(3, 0, 0), radius=2), k=0)

for name, shape in (("union", joined), ("subtraction", cut), ("intersection", common)):
    print(name, shape.evaluate(points) <= 0)       # True where the point is inside the solid
# union        [ True  True  True]
# subtraction  [ True False False]
# intersection [False  True False]
```

The usual way to make a lattice part is an intersection of a bounded shape with a lattice:

```python
from fluidform import Cylinder, Gyroid

core = Cylinder(radius=10, height=30, center=(0, 15, 0)).intersection(Gyroid(period=8.0, thickness=1.0))
```

## Shells

| Method | Result |
|---|---|
| `thicken(thickness)` | A wall of the given total thickness centred on the object's surface: `thickness/2` inside it and `thickness/2` outside |
| `as_surface()` | The surface alone, with no thickness. For visualisation only: it has no inside, so it cannot be printed or exported as a solid. |

`thicken` turns a solid into a hollow shell and gives a zero-thickness surface a printable wall. `as_surface()` followed by `thicken(t)` is the same as `thicken(t)` alone.

`as_surface()` sets the material's `alpha` to `1.0` if it was lower, because glass needs an inside to refract through.

```python
import numpy as np

from fluidform import Box, Sphere

shell = Sphere(center=(0, 0, 0), radius=5).thicken(1.0)           # wall from radius 4.5 to 5.5
print(shell.evaluate(np.array([[0.0, 0, 0], [5.0, 0, 0]])))      # [ 4.5 -0.5]: hollow centre, solid wall

# Cut the shell in half to see inside it
bowl = Sphere(center=(0, 0, 0), radius=5).thicken(1.0).subtraction(
    Box(center=(0, 6, 0), bounds=(6, 6, 6)), k=0)
```

## Surface roughening

`surface_roughen(scale=1.0, magnitude=0.1, octaves=4)` displaces the surface with procedural fractal noise.

| Argument | Default | Meaning |
|---|---|---|
| `scale` | `1.0` | Spatial frequency of the noise. Larger values give finer grain. |
| `magnitude` | `0.1` | Peak displacement in scene units |
| `octaves` | `4` | Number of noise layers. More layers add finer detail. |

```python
from fluidform import Sphere

rock = Sphere(center=(0, 5, 0), radius=5, color=(0.5, 0.45, 0.4), roughness=0.9)
rock.surface_roughen(scale=0.8, magnitude=0.4, octaves=5)
```

`Examples/Basic/example_noise.py` compares settings side by side.

For a designed texture rather than noise, such as a knurl, tiles or lettering, see [Surface Textures](Surface-Textures.md).

## Warps: twist, bend, shear

A warp deforms the whole shape. All three pivot about the object's own `center` and use the world axes, so a warped object can sit anywhere. An object with no `center` attribute is warped about the world origin.

| Method | Effect |
|---|---|
| `apply_twist(k, axis=1)` | Rotates cross-sections progressively along an axis. `k` is the twist rate in radians per unit of length. `axis` is `0` (X), `1` (Y, the default) or `2` (Z). |
| `apply_bend(k)` | Bends a shape that is long in X into an arc in the XY plane. `k` is the curvature (1 / bend radius). For `k > 0` the ends curve towards +Y. `k = 0` leaves the shape straight. Keep the half-length along X below `pi / abs(k)`. |
| `apply_shear(k_xy=0.0, k_xz=0.0, k_yx=0.0, k_yz=0.0, k_zx=0.0, k_zy=0.0)` | Slants the shape. `k_ab` slides the shape along axis `a` in proportion to its coordinate along axis `b`. A positive `k_xy` leans the shape towards -X as Y increases. |

```python
import math

from fluidform import Box

column = Box(center=(-12, 10, 0), bounds=(2, 10, 2)).apply_twist(math.pi / 20)   # half a turn over its height of 20
arch = Box(center=(0, 5, 0), bounds=(8, 0.5, 2)).apply_bend(0.1)                 # bend radius 10
fin = Box(center=(12, 5, 0), bounds=(1, 5, 2)).apply_shear(k_xy=0.3)
```

Warps stretch space, so the distance values of a warped object are no longer exact away from its surface.

## Repetition

These operators repeat a shape by folding space. The cost of evaluating the result does not grow with the number of copies.

All of them fold space about the **world origin**, not about the object. Each copy lives in a cell, and the cell that holds the original is centred on the origin. Place the object so that it fits inside that cell. An object that crosses a cell boundary is cut off there.

### `tile`

`tile(period_x=None, period_y=None, period_z=None, count_x=None, count_y=None, count_z=None)` repeats along the world axes.

| Argument | Meaning |
|---|---|
| `period_x`, `period_y`, `period_z` | Spacing along each axis. `None` means no repetition along that axis. |
| `count_x`, `count_y`, `count_z` | Limits the number of copies along an axis. `None` repeats without end. |

The object must fit within half a period either side of the origin on each tiled axis. Finite tiling makes exactly `count` copies, centred on the original. For an even `count` the extra copy is on the negative side.

### Patterns

| Method | Copies |
|---|---|
| `apply_pattern_linear(direction, spacing, count)` | `count` copies along `direction` (it is normalised), `spacing` apart. The row is centred on the original. For an even `count` the extra copy is on the negative side. |
| `apply_pattern_grid(spacing, count)` | A rectangular grid centred on the original. `spacing` is `(sx, sy, sz)` and `count` is `(nx, ny, nz)`. Use `1` for an axis that should not repeat. For an even count the extra copy is on the negative side. |
| `apply_pattern_circular(count)` | `count` copies equally spaced around the world Y axis. Place the original on the +X side of the axis. |

```python
import numpy as np

from fluidform import Box, Cylinder, Sphere

# Five posts 10 apart along X
posts = Cylinder(radius=1, height=8, center=(0, 4, 0)).apply_pattern_linear((1, 0, 0), spacing=10, count=5)

# A 3 x 1 x 3 grid of pads
pads = Box(center=(0, 0.5, 0), bounds=(2, 0.5, 2)).apply_pattern_grid(spacing=(6, 6, 6), count=(3, 1, 3))

# Eight balls on a circle of radius 12 about the Y axis
balls = Sphere(center=(12, 2, 0), radius=2).apply_pattern_circular(8)

# Three studs in X, repeated without end in Z
studs = Cylinder(radius=0.5, height=2, center=(0, 1, 0)).tile(period_x=4, count_x=3, period_z=4)

x = np.array([[-20.0, 4, 0], [-10, 4, 0], [0, 4, 0], [10, 4, 0], [20, 4, 0], [30, 4, 0]])
print(posts.evaluate(x) <= 0)       # [ True  True  True  True  True False]
```

## Combining operators

Operators apply in the order they are called. A warp applied after a boolean warps the combined shape; a boolean applied after a warp combines the already warped shape with a straight operand.

```python
import math

from fluidform import Box, Camera, Cylinder, Gyroid, Scene, MaterialsLibrary

mat = MaterialsLibrary()

# A twisted, lattice-filled column
column = (Box(center=(0, 15, 0), bounds=(6, 15, 6))
          .intersection(Gyroid(period=6.0, thickness=0.8))
          .apply_twist(math.pi / 60))
column.material = mat.copper

# A sleeve around it: a cylinder shelled to a 1 unit wall, with the top and bottom cut open
sleeve = (Cylinder(radius=10, height=30, center=(0, 15, 0))
          .thicken(1.0)
          .intersection(Box(center=(0, 15, 0), bounds=(12, 14, 12)), k=0))
sleeve.material = mat.clear_glass

scene = Scene(name="Combined operators", camera=Camera(pos=(30, 30, 50), target=(0, 15, 0)),
              objects=[column, sleeve])
scene.start()
```

## Reference

| Method | Signature |
|---|---|
| `union` | `union(other, k=0.1)` |
| `subtraction` | `subtraction(other, k=0.1)` |
| `intersection` | `intersection(other, k=0.1)` |
| `thicken` | `thicken(thickness)` |
| `as_surface` | `as_surface()` |
| `surface_roughen` | `surface_roughen(scale=1.0, magnitude=0.1, octaves=4)` |
| `apply_twist` | `apply_twist(k, axis=1)` |
| `apply_bend` | `apply_bend(k)` |
| `apply_shear` | `apply_shear(k_xy=0.0, k_xz=0.0, k_yx=0.0, k_yz=0.0, k_zx=0.0, k_zy=0.0)` |
| `tile` | `tile(period_x=None, period_y=None, period_z=None, count_x=None, count_y=None, count_z=None)` |
| `apply_pattern_linear` | `apply_pattern_linear(direction, spacing, count)` |
| `apply_pattern_grid` | `apply_pattern_grid(spacing, count)` |
| `apply_pattern_circular` | `apply_pattern_circular(count)` |

Every method returns the object it was called on.

## See also

- [Infills and Lattices](Infills-and-Lattices.md): lattices have further options of their own, such as cylindrical coordinates and field-driven thickness.
- [Grid Edits](Grid-Edits.md): offset, shell, smoothing and fillets applied to the whole scene on a voxel grid.
- `Examples/Basic/example_booleans.py` and `Examples/Basic/example_transforms.py`.
