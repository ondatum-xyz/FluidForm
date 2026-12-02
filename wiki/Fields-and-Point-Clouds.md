# Fields and Point Clouds

Two separate classes work with sets of points:

| Class | What it is |
|---|---|
| `PointCloud` | A geometry object. Each point is drawn as a small sphere and the spheres blend together. |
| `PointCloudField` | A scalar density grid built from points. It is not drawn as geometry. A scene uses it to vary lattice thickness or type. |

Both are exported at the top level. Both hold their data in NumPy arrays.

## PointCloud

```text
PointCloud(max_points, center=(0, 0, 0), theme_color=(1, 1, 1), radius=0.1, **kwargs)
```

| Parameter | Meaning |
|---|---|
| `max_points` | Capacity. `add_points` and `load_from_numpy` keep as many points as fit and drop the rest. |
| `center` | Offset added to points passed to `add_points`. |
| `theme_color` | The cloud's material colour. Use it in place of `color`; passing `color` as well raises a `TypeError`. |
| `radius` | Radius of each point's sphere, in mm. |
| `**kwargs` | Other `GeometryObject` material keywords (`roughness`, `metallic`, `name`, ...). |

| Method or attribute | Meaning |
|---|---|
| `add_points(new_points, new_colors)` | Append points, offset by `center`. |
| `load_from_numpy(np_points, np_colors=None)` | Replace all points. Positions are world coordinates; `center` is not added. |
| `clear()` | Remove all points. |
| `get_active_particles()` | `(points, colors, count)`, or `(None, None, 0)` when empty. |
| `points`, `colors` | The backing arrays, `max_points` rows long. |
| `current_count` | Number of points in use. Read it with `int(cloud.current_count)`. |

```python
import numpy as np
from fluidform import Scene, BuildVolume, Camera, PointCloud

# 400 points on a helix.
t = np.linspace(0.0, 4.0 * np.pi, 400)
points = np.stack([6.0 * np.cos(t), 2.0 + t, 6.0 * np.sin(t)], axis=1).astype(np.float32)

cloud = PointCloud(max_points=1000, radius=0.4, theme_color=(0.9, 0.5, 0.2))
cloud.load_from_numpy(points)
print(int(cloud.current_count), "points")

scene = Scene(
    name="Point cloud",
    build_volume=BuildVolume(center=[0.0, 8.0, 0.0], size=[30.0, 16.0, 30.0]),
    camera=Camera(pos=(25.0, 25.0, 30.0), target=(0.0, 8.0, 0.0)),
    objects=[cloud],
)
scene.start()
```

How it renders:

- The surface is the smooth union of one sphere per point, with a blend radius of half the point radius. Points closer together than about one diameter merge into a continuous shape.
- The whole cloud is drawn in the object's material colour. Per-point colours are stored but the renderer does not use them.
- A point cloud is never baked into the scene's distance grid (`bakeable` is `False`), so [Grid Edits](Grid-Edits.md) do not act on it.
- `cloud.evaluate(points)` on NumPy sums over every point of the cloud for every query point. Keep clouds small when sampling on the CPU.

`add_points`, `load_from_numpy` and `clear` each increase `cloud.version`. The viewer compares that number every frame and redraws the cloud when it changes.

## PointCloudField

```text
PointCloudField(res=(64, 64, 64), bounds_min=(-50, -50, -50), bounds_max=(50, 50, 50), sigma=5.0)
```

| Parameter | Meaning |
|---|---|
| `res` | Grid cells along X, Y, Z. |
| `bounds_min`, `bounds_max` | The box the grid covers, in mm. |
| `sigma` | Width of the Gaussian each point contributes, in mm. |

| Method or attribute | Meaning |
|---|---|
| `update_field(points, count=None)` | Rebuild the grid from an `(N, 3)` array. `count` limits it to the first `count` rows. |
| `sample(p)` | Field value at one point (a float) or at an `(N, 3)` array (an array). Zero outside the bounds. |
| `voxel_to_world(index)` | World position of a cell centre. |
| `field` | The grid, a `float32` array of shape `res`. |

Each point adds `exp(-d² / (2 sigma²))` to nearby cells, where `d` is the distance from the point to the cell centre. Only the 3 × 3 × 3 block of cells round the point's own cell receives a contribution, and only within `3 sigma`. Two consequences:

- Choose `sigma` close to the cell size. A `sigma` much larger than a cell is cut off by the 3 × 3 × 3 block and does not spread further.
- The field value is a sum, so it grows with the number of points near a cell. It is not normalised to 0..1.

```python
import numpy as np
from fluidform import PointCloudField

rng = np.random.default_rng(0)
points = rng.normal(loc=(0.0, 10.0, 0.0), scale=3.0, size=(500, 3)).astype(np.float32)

field = PointCloudField(res=(32, 32, 32), bounds_min=(-10.0, 0.0, -10.0),
                        bounds_max=(10.0, 20.0, 10.0), sigma=1.0)
field.update_field(points)

print("grid shape:", field.field.shape)
print("peak value:", float(field.field.max()))
print("at the centre:", field.sample((0.0, 10.0, 0.0)))
print("outside the box:", field.sample((40.0, 10.0, 0.0)))
```

`sample` interpolates smoothly between cell centres.

### Splat backend

`update_field` runs on the GPU when there are at least 20,000 points and a GPU adapter is available, and on NumPy otherwise. To force one path, set the module variable before calling it:

```python
import fluidform.field as field_module

field_module.BACKEND = "numpy"   # or "wgsl", or "auto" (the default)
```

## Driving a lattice with a field

Pass the field to the scene and mark the lattice as field-driven:

```python
import numpy as np
from fluidform import Scene, BuildVolume, Camera, Box, Gyroid, PointCloudField, MarchingCubes

rng = np.random.default_rng(0)
points = rng.normal(loc=(0.0, 10.0, 0.0), scale=3.0, size=(200, 3)).astype(np.float32)
field = PointCloudField(res=(32, 32, 32), bounds_min=(-10.0, 0.0, -10.0),
                        bounds_max=(10.0, 20.0, 10.0), sigma=3.0)
field.update_field(points)

block = Box(center=(0.0, 10.0, 0.0), bounds=(10.0, 10.0, 10.0))
block.intersection(Gyroid(period=8.0, thickness=0.5, center=(0.0, 10.0, 0.0)).set_field_driven(), k=0.0)

scene = Scene(
    name="Field-driven lattice",
    build_volume=BuildVolume(center=[0.0, 10.0, 0.0], size=[40.0, 20.0, 40.0]),
    camera=Camera(pos=(30.0, 30.0, 40.0), target=(0.0, 10.0, 0.0)),
    objects=[block],
    field=field,
    headless=True,
)

for strength in (1.0, 0.3):
    scene.field_influence_strength = strength
    mesh = MarchingCubes.mesh_scene(scene, resolution=48)
    print(f"strength {strength}: volume {mesh.volume:.0f} mm^3")
```

The lattice is thicker where the field is higher. The rules, the scene attributes and the limits are listed under field-driven lattices in [Infills and Lattices](Infills-and-Lattices.md).

To see the field itself in the viewport, set `scene.show_field_volumetric = 1`. `scene.field_viz_density` (default `0.2`) sets how dense the glow is.

## See also

- `Examples/Basic/example_pointcloud.py`
- `Examples/Features/example_field_infill.py`
