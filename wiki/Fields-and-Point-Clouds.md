# Fields & Point Clouds

## Density fields: `PointCloudField`

`fluidform/field.py` — a scalar density field baked from a set of 3D points, sampled by a spatial-hash-accelerated grid (`SpatialHashGrid`, same file), used to drive variable infill thickness.

```python
from fluidform.field import PointCloudField

pc_field = PointCloudField(res=(64, 64, 64),
                            bounds_min=(-50, -50, -50),
                            bounds_max=(50, 50, 50),
                            sigma=5.0, max_points=1000000)
pc_field.update_field(points, count)
```

- `res` — grid resolution the field is baked at.
- `bounds_min`/`bounds_max` — the region the field covers.
- `sigma` — Gaussian splat radius: how far each point's influence spreads. Smaller `sigma` gives sharp, localized density peaks; larger `sigma` gives smooth, broad gradients.
- `update_field(points, count)` rebuilds the spatial hash grid and resamples the field from scratch — call it whenever the point set changes (or once, for a static field).
- `sample(p)` (a `@ti.func`, called from other Taichi kernels, not directly from Python) does trilinear + smoothstep sampling of the baked field at a point.

### Driving infill thickness from a field

```python
from fluidform.infills import Gyroid

gyroid = Gyroid(period=8.0, thickness=0.5)
gyroid.set_field_driven()   # thickness now multiplied by the field value at each point
obj = container.intersection(gyroid)
```

`set_field_driven()` (inherited from `Lattice`, see [Infills & Lattices](Infills-and-Lattices)) switches the lattice into a mode where its strut/sheet thickness is modulated by the scene's active field — dense regions of the point cloud produce thicker walls, sparse regions thinner ones. This is the mechanism behind "reinforce only where stress concentrators demand it" infill design. See `Examples/Features/example_field_infill.py` for a full worked example, including live slice-plane visualisation of the field itself.

A `Scene` is given a field via its `field=` constructor argument; when present, the **Field** tab appears in the controls panel (see [Controls Panel](Controls-Panel)) with a live density-visualisation toggle and an influence-strength slider.

## Point clouds: `PointCloud`

`fluidform/point_cloud.py` — a `GeometryObject` subclass (`bakeable=False`) for rendering large point sets directly, independent of any field use.

```python
from fluidform.point_cloud import PointCloud

pc = PointCloud(max_points=100000, center=(0,0,0), theme_color=(1,1,1), radius=0.1)
pc.add_points(new_points, new_colors)
```

- `add_points(new_points, new_colors)` — GPU atomic-increment insertion kernel; safe to call incrementally.
- `clear()` — empties the cloud.
- `load_from_numpy(np_points, np_colors=None)` — bulk-load from a numpy array.
- `get_active_particles()` — returns `(points_field, colors_field, count)` for external use.

Like `FluidSystem`, a `PointCloud` is added to a scene simply by including it in `Scene(objects=[...])` — `Scene` filters it out via `isinstance` automatically. `Examples/Features/example_pointcloud.py` renders a procedural spiral galaxy this way.

## Scene → voxel grid: `SceneVoxelizer`

`fluidform/voxelizer.py` — converts an entire multi-object scene (any mix of primitives, lattices, meshes) into a solid-fill voxel grid on the GPU, independent of the field/point-cloud systems above.

```python
from fluidform.voxelizer import SceneVoxelizer

voxelizer = SceneVoxelizer(scene, resolution=128, padding=0.05)
result = voxelizer.voxelize()
```

`SceneVoxelizer(scene, resolution=128, padding=0.05)` — `padding` is a fractional AABB padding around the scene bounds. `voxelize()` runs the GPU pass and populates `self.solid` (bool array), `self.obj_ids` (int32, which object owns each voxel), `self.colors` (float32 RGB), plus `self.gmin`/`self.gmax`/`self.cell`. With grid edits pending (`scene.shell`, `offset`, `bool_*`, filters), it voxelises the edited SDF grid and leaves the edits in place.

Export methods:
- `to_numpy_rgba()` — `(N,N,N,4)` uint8 RGBA array, alpha 255 for solid / 0 for empty.
- `to_csv(path)` — `x,y,z,r,g,b` world-space voxel centers, solid voxels only.
- `to_slice_png(output_dir, axis='z', resolution=None, colormap='material')` — a per-layer PNG stack (requires Pillow).
- `show()` — an interactive rotating point-cloud viewer in its own `ti.ui.Window` (press `Q` or `ESC` to close).

See `Examples/Features/example_voxelizer.py` for a full scene → voxel grid → interactive viewer + CSV export workflow.
