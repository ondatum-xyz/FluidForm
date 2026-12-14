# Infills and Lattices

A lattice is a `GeometryObject` like any other, but it has no outer boundary: it fills all of space. To use one as an infill, intersect it with the shape it should fill.

All lattice classes are exported at the top level: `from fluidform import Gyroid, GridLattice, ...`.

## A lattice inside a shape

```python
from fluidform import Scene, BuildVolume, Camera, Box, Gyroid, MaterialsLibrary

block = Box(center=(0.0, 10.0, 0.0), bounds=(10.0, 10.0, 10.0))
block.intersection(Gyroid(period=8.0, thickness=0.5, center=(0.0, 10.0, 0.0)), k=0.0)
block.material = MaterialsLibrary().copper

scene = Scene(
    name="Gyroid block",
    build_volume=BuildVolume(center=[0.0, 10.0, 0.0], size=[40.0, 20.0, 40.0]),
    camera=Camera(pos=(30.0, 30.0, 40.0), target=(0.0, 10.0, 0.0)),
    objects=[block],
)
scene.start()
```

`intersection` modifies `block` in place and returns it. `k` is the blend radius in millimetres; `k=0.0` gives a sharp cut where the lattice meets the box faces. See [Boolean CSG and Transforms](Boolean-CSG-and-Transforms.md).

## TPMS lattices

Seven triply periodic minimal surfaces share one signature:

```text
Gyroid(period, thickness, center=(0, 0, 0), orientation=(0, 0, 0, 1), lattice_type='skeletal', **kwargs)
```

| Parameter | Meaning |
|---|---|
| `period` | Edge length of one unit cell, in mm. |
| `thickness` | Level-set offset that sets how much material there is. It is not a wall thickness in mm. See below. |
| `center` | Origin of the pattern. Moving it slides the pattern through the part. |
| `orientation` | Quaternion `(x, y, z, w)` that rotates the pattern. |
| `lattice_type` | `'skeletal'` or `'sheet'`. See below. |
| `invert` | Keyword. `True` negates the surface function before the offset is applied. |
| `**kwargs` | The usual `GeometryObject` material keywords (`color`, `metallic`, `roughness`, `name`, ...). |

| Class | Surface function `f(x, y, z)`, with `x, y, z` scaled by `2π / period` | Range of `f` |
|---|---|---|
| `Gyroid` | `sin x cos y + sin y cos z + sin z cos x` | ±1.5 |
| `SchwarzP` | `cos x + cos y + cos z` | ±3.0 |
| `SchwarzD` | `sin x sin y sin z + sin x cos y cos z + cos x sin y cos z + cos x cos y sin z` | ±1.41 |
| `Neovius` | `3 (cos x + cos y + cos z) + 4 cos x cos y cos z` | ±13 |
| `FischerKoch` | `cos 2x sin y cos z + cos x cos 2y sin z + sin x cos y cos 2z` | ±1.41 |
| `Lidinoid` | Lidinoid approximation | −1.59 to 1.0 |
| `SplitP` | Split-P approximation | ±1.8 |

The ranges were measured by sampling each function. They matter because `thickness` is compared with `f` directly.

### Skeletal and sheet

| `lattice_type` | Solid where | Result |
|---|---|---|
| `'skeletal'` (default) | `abs(f) < thickness` | A wall that follows the minimal surface. It divides space into two separate channel networks. |
| `'sheet'` | `f < thickness` | One of the two volumes the surface separates, filled solid. One channel network remains. |

In both cases the distance returned is the level-set value divided by the spatial frequency and by a per-surface gradient bound, so it is a safe estimate of the true distance, not the exact distance.

### Choosing a thickness

`thickness` is in the units of `f`, so the same number gives different amounts of material on different surfaces. A thickness at or beyond the range of `f` in the table fills space completely.

Measured solid volume fractions for `Gyroid(period=10.0)`:

| `thickness` | `'skeletal'` | `'sheet'` | `GyroidShell` |
|---|---|---|---|
| 0.2 | 0.13 | 0.56 | 0.06 |
| 0.5 | 0.32 | 0.66 | 0.16 |
| 1.0 | 0.66 | 0.83 | 0.32 |

The fraction does not depend on `period`. To find the thickness for a target density on another surface, measure it:

```python
import numpy as np
from fluidform import SchwarzP

lattice = SchwarzP(period=10.0, thickness=0.6)
points = np.random.default_rng(0).uniform(0.0, 10.0, size=(20000, 3))
fraction = float((lattice.evaluate(points) < 0.0).mean())
print(f"solid fraction {fraction:.2f}")
```

`evaluate` returns the signed distance at each point; negative is inside.

## GyroidShell

```text
GyroidShell(period, thickness, center=(0, 0, 0), orientation=(0, 0, 0, 1), **kwargs)
```

A gyroid wall: solid where `abs(f) < thickness / 2`. It is the skeletal gyroid at half the offset. It takes no `lattice_type`, and `invert` and field driving have no effect on it.

## GridLattice

```text
GridLattice(period, thickness, center=(0, 0, 0), orientation=(0, 0, 0, 1), grid_type='orthogonal', **kwargs)
```

A strut lattice of round bars. Here `thickness` is the strut radius in mm, and `period` is the cell edge length.

| `grid_type` | Struts | Solid fraction at `period=5.0, thickness=0.5` |
|---|---|---|
| `'orthogonal'` | Along the three cell axes. | 0.08 |
| `'diagonal'` | Along the four body diagonals of each cell. | 0.18 |
| `'reinforced'` | Both sets. | 0.24 |

`GridLattice` ignores `lattice_type`, `invert` and field driving.

## Cylindrical and spherical coordinates

Any TPMS lattice can be evaluated in another coordinate system. Each method returns the lattice, so calls chain.

| Method | Coordinates fed to the surface function |
|---|---|
| `set_cartesian()` | `(x, y, z)`. The default. |
| `set_cylindrical()` | `(r, θ, y)` about the lattice's local Y axis through `center`. |
| `set_polar()` | `(r, θ, φ)` about `center`. |

The angle `θ` jumps by 2π across the half-plane `x < 0, z = 0` in the lattice's local frame. The pattern is continuous across that plane only when `period` equals `2π / n` for a whole number `n`. With any other period there is a visible seam. If the seam matters, use the curvilinear gyroids below, which have none.

## Curvilinear gyroids

Three gyroids whose cells bend to follow a cylinder or a sphere, with a whole number of cells round the axis so that the pattern closes on itself.

```text
CircularGyroid(period, thickness, center=(0, 0, 0), orientation=(0, 0, 0, 1),
               ref_radius=25.0, n_theta=None, lattice_type='skeletal', **kwargs)
SphericalGyroid(period, thickness, center=(0, 0, 0), orientation=(0, 0, 0, 1),
                ref_radius=25.0, n_theta=None, m_phi=None, lattice_type='skeletal', **kwargs)
BlendedGyroid(period, thickness, weights=(1.0, 0.0, 0.0), center=(0, 0, 0),
              orientation=(0, 0, 0, 1), ref_radius=25.0, lattice_type='skeletal', **kwargs)
```

| Class | Behaviour |
|---|---|
| `CircularGyroid` | Cells wrap round the local Y axis. At `ref_radius` a cell is `period` wide round the circumference. `n_theta` is the number of cells round the axis. The default is the even number nearest to `2π · ref_radius / period`, and at least 2. |
| `SphericalGyroid` | Cells wrap round a sphere, with the pole along local +Y. `m_phi` sets the cell count from pole to pole and defaults from `ref_radius` and `period`. |
| `BlendedGyroid` | A weighted blend of the planar, cylindrical and spherical gyroids. `weights` is `(planar, cylindrical, spherical)` and is normalised. A blend can pinch off closed cavities, so check a blended part before printing it. |

Cells get narrower towards the axis and wider away from it. These classes honour `lattice_type` and `invert`. They ignore `set_cylindrical()`, `set_polar()` and field driving.

```python
from fluidform import Scene, BuildVolume, Camera, Pipe, CircularGyroid

sleeve = Pipe(height=20.0, radius=12.0, thickness=6.0, center=(0.0, 10.0, 0.0))
sleeve.intersection(
    CircularGyroid(period=8.0, thickness=0.5, center=(0.0, 10.0, 0.0), ref_radius=12.0),
    k=0.0,
)

scene = Scene(
    name="Circular gyroid sleeve",
    build_volume=BuildVolume(center=[0.0, 10.0, 0.0], size=[40.0, 20.0, 40.0]),
    camera=Camera(pos=(30.0, 35.0, 40.0), target=(0.0, 10.0, 0.0)),
    objects=[sleeve],
)
scene.start()
```

## Field-driven lattices

A `PointCloudField` attached to the scene can vary a TPMS lattice from place to place. See [Fields and Point Clouds](Fields-and-Point-Clouds.md) for how to build the field.

| Method | Effect |
|---|---|
| `set_field_driven()` | The local thickness is `thickness × m`, where `m = clamp(strength × field value, 0.1, 2.0)`. The lattice is thicker where the field is higher. |
| `set_field_type_driven()` | The field value, clamped to 0..1, blends the lattice from skeletal (0) to sheet (1). |

Scene attributes that control it:

| Attribute | Default | Meaning |
|---|---|---|
| `scene.enable_field_influence` | `1` | Set to `0` to ignore the field. |
| `scene.field_influence_strength` | `1.0` | The `strength` multiplier above. |
| `scene.show_field_volumetric` | `0` | Set to `1` to draw the field as a glow in the viewport. |
| `scene.field_viz_density` | `0.2` | Density of that glow. |

```python
import numpy as np
from fluidform import Scene, BuildVolume, Camera, Box, Gyroid, PointCloudField

# A field that is high near one corner of the block.
rng = np.random.default_rng(0)
points = rng.normal(loc=(6.0, 16.0, 6.0), scale=3.0, size=(200, 3)).astype(np.float32)
field = PointCloudField(res=(32, 32, 32), bounds_min=(-10.0, 0.0, -10.0),
                        bounds_max=(10.0, 20.0, 10.0), sigma=3.0)
field.update_field(points)

lattice = Gyroid(period=8.0, thickness=0.5, center=(0.0, 10.0, 0.0)).set_field_driven()
block = Box(center=(0.0, 10.0, 0.0), bounds=(10.0, 10.0, 10.0))
block.intersection(lattice, k=0.0)

scene = Scene(
    name="Field-driven gyroid",
    build_volume=BuildVolume(center=[0.0, 10.0, 0.0], size=[40.0, 20.0, 40.0]),
    camera=Camera(pos=(30.0, 30.0, 40.0), target=(0.0, 10.0, 0.0)),
    objects=[block],
    field=field,
)
scene.field_influence_strength = 0.5
scene.start()
```

Points to know:

- The field is zero outside its bounds, so the multiplier there is the minimum, 0.1. Make the field bounds cover the part.
- The field belongs to the scene. `lattice.evaluate(points)` on its own has no field and returns the plain lattice. Sampling done through the scene, such as a `MarchingCubes` export, includes the field.
- Call `set_field_driven()` once. Each call advances an internal mode number, so a second call silently switches the lattice to type-driven.
- Field driving applies to the seven TPMS classes only. `GyroidShell`, `GridLattice` and the curvilinear gyroids ignore it without warning.

## Measuring a lattice

```text
analyse_lattice(target, region=None, resolution=128, margin=0.2, keep_fields=False)
```

`analyse_lattice` samples a lattice on a voxel grid and returns a `LatticeReport` with the measures a porous part is specified by. `target` is any geometry object (a lattice on its own, or a lattice intersected with a body) or a `Scene`. A lattice fills all space, so give a `region`, `(min_corner, max_corner)`, for an object; a scene defaults to its own bounds.

```python
from fluidform import Gyroid, analyse_lattice

report = analyse_lattice(Gyroid(period=4.0, thickness=0.6),
                         region=((0, 0, 0), (8, 8, 8)), resolution=96)
report.print_summary()
# Solid fraction  0.390, surface density 1.439 /mm,
# pore size median 1.26 mm, strut thickness median 0.601 mm, 100% of the void open
```

| `LatticeReport` member | Meaning |
|---|---|
| `solid_fraction`, `porosity` | Solid volume over the region's volume, and one minus it. |
| `surface_area` | Area of the solid's surface inside the region, in mm². The region's own faces are not counted. |
| `surface_density` | Surface area per total volume, in 1/mm: the wetted area per volume of a heat exchanger. |
| `specific_surface` | Surface area per solid volume, in 1/mm. |
| `pore_size`, `strut_thickness` | `SizeStats` (`mean`, `min`, `p10`, `median`, `p90`, `max`, in mm) of the local thickness of the void and of the solid: the diameter of the largest sphere that fits inside the phase and covers each voxel, weighted by volume. |
| `interconnectivity` | The share of the void connected to the region's boundary. 1.0 means every pore is open. |
| `n_closed_pores`, `closed_pore_fraction` | Sealed pockets of void, and their volume over the region's. They trap powder or resin. |
| `resolution_ok` | `False` when the median strut or pore is under four voxels across. |
| `to_dict()`, `print_summary()` | The scalars as a dict, and a printed report. |

With `keep_fields=True` the report also holds the per-voxel local-thickness fields, `pore_thickness` and `strut_thickness_field`.

Things to know:

- Put the region inside the lattice. Around a whole part, the air outside counts as pore and the skin as strut.
- `margin` samples past the region (a fraction of its longest axis), so struts and pores cut by its faces are sized whole. Everything else is counted inside the region only.
- Sizes are accurate to one or two voxels. A curved pore whose centre falls between voxel centres reads up to about two voxels small. Aim for ten voxels across the features that matter.
- Pores are found by labelling the void with 6-connectivity (face neighbours only), so pores that touch only at an edge or a corner count as separate. The solid is not labelled.
- The surface is meshed by marching cubes one voxel past the region and clipped at its faces, so no shell of area is lost at the boundary: the gyroid minimal surface measures within 0.2% of Schoen's constant at 32 voxels a period.
- The cost grows with the resolution cubed and with the size of the largest pore in voxels: about three seconds at 96 for the example above, and about a minute and 3 GiB of memory at 256 for three periods of it. The sizes are measured block by block on four threads.

## Fine lattices and the baked grid

A lattice with `period` below 4 mm sets its `bakeable` attribute to `False`. Such a lattice is left out of the scene's baked distance grid, because the grid cannot resolve it, and is evaluated directly instead. The practical effect is that grid edits do not act on it. The same holds for an object built from such a lattice with `union`, `subtraction` or `intersection`, whichever of the two the method was called on. See [Grid Edits](Grid-Edits.md).

## See also

- `Examples/Basic/example_lattices.py`: several lattice types side by side.
- `Examples/Features/example_field_infill.py`: a field-driven infill.
- [Printability](Printability.md) for checking wall thickness and overhangs of a lattice part.
- [Measuring a lattice](#measuring-a-lattice) for porosity, pore size, strut thickness and surface area.
