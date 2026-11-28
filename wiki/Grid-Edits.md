# Grid Edits

Most modelling in FluidForm is done on objects: primitives combined with CSG (see [Boolean CSG and Transforms](Boolean-CSG-and-Transforms)). Grid edits are different. They act on the whole scene at once, after it has been sampled into a voxel grid of distances. They are the way to offset, hollow or round a finished shape whatever it was built from.

## The baked grid

A `Scene` can bake its objects into one distance grid:

| Property | Value |
|---|---|
| Resolution | 256 × 256 × 256 cells, fixed. Read it from `scene.grid_res`. |
| Storage | `float32`, about 64 MB. Read-only access through `scene.sdf_grid`. |
| Extent | Fitted to the bounding box of the objects, with a small margin. `scene.grid_bounds()` returns the box. |
| Limit | The grid never extends past the build volume. Without a build volume it is limited to ±50 mm about the origin. |

The resolution is fixed, so the cell size depends on the size of the scene: a 100 mm part has cells of about 0.4 mm, a 20 mm part about 0.08 mm. Detail smaller than a cell cannot survive a grid edit.

Objects that cannot be baked are left out of the grid and evaluated directly beside it: imported meshes, fluids, point clouds and TPMS lattices with a period below 4 mm. Grid edits do not change them.

### `sdf_cache`

By default the renderer evaluates the objects directly and the grid is not used. Three things turn it on:

- `Scene(sdf_cache=True)` at construction.
- `scene.sdf_cache = True` later, or the matching checkbox in the controls panel.
- Any grid edit. An edit sets `sdf_cache` to `True`, because the edited shape exists only in the grid.

With the cache on, the renderer draws the grid, not the objects. Sharp edges come out slightly rounded, at the scale of a cell.

Setting `scene.sdf_cache = False` after an edit makes the renderer draw the unedited objects again. The edits stay in the grid and come back when the cache is turned on again, as long as nothing has caused a rebake in between.

## The edits

Every method returns the scene, so edits chain. Distances are in millimetres unless stated.

| Method | Effect |
|---|---|
| `scene.offset(mm)` | Move the surface outwards by `mm`. Negative values shrink the shape. |
| `scene.shell(thickness)` | Replace the solid with a wall of `thickness`, centred on the old surface: half inside it, half outside. |
| `scene.smoothen(mm)` | Positive: grow by `mm` then shrink by `mm`. Rounds concave edges and closes gaps narrower than about `2 · mm`. Negative: shrink then grow. Rounds convex edges and removes features thinner than about `2 · abs(mm)`. |
| `scene.fillet(radius)` | Rounds both convex and concave edges to about `radius` (shrink by `radius`, grow by twice that, shrink again). Removes anything thinner than `2 · radius`. |
| `scene.bool_add(other)` | Union with another scene's grid. |
| `scene.bool_subtract(other)` | Cut another scene's shape out of this one. |
| `scene.bool_intersect(other)` | Keep only what both scenes share. |
| `scene.gaussian(sigma=1.0)` | Gaussian blur of the grid. `sigma` is in cells, not mm. Needs SciPy. |
| `scene.mean(radius=1)` | Box average. `radius` is in cells. Needs SciPy. |
| `scene.median(radius=1)` | Median filter. `radius` is in cells. Needs SciPy. |

`scene.has_grid_edits` is `True` while the grid holds edits.

The `other` argument of the three booleans is another `Scene`, not an object. Build the cutter as a headless scene with the same build volume. The two grids are matched by world position, so the scenes do not need the same extent.

The first edit bakes the grid, and every edit processes the full 256³ array, so each call takes seconds, not milliseconds.

## Example

In this version the viewer needs two extra calls to show an edit:

1. Call `scene.precompile()` before the edits. The renderer syncs the objects when it starts, and that discards edits made earlier.
2. Call `scene.sync_materials()` after the edits. Grid edits do not tell the renderer that the scene changed; this call does, without marking the grid stale.

Exports do not need either call. See "A rebake discards the edits" below.

```python
from fluidform import Scene, BuildVolume, Camera, Box, Cylinder

# An L-shaped bracket.
base = Box(center=(0.0, 2.0, 0.0), bounds=(12.0, 2.0, 6.0), color=(0.75, 0.75, 0.8))
upright = Box(center=(-10.0, 10.0, 0.0), bounds=(2.0, 10.0, 6.0), color=(0.75, 0.75, 0.8))

build_volume = BuildVolume(center=[0.0, 12.0, 0.0], size=[40.0, 24.0, 24.0])
scene = Scene(
    name="Grid edits",
    build_volume=build_volume,
    camera=Camera(pos=(25.0, 30.0, 45.0), target=(0.0, 8.0, 0.0)),
    objects=[base, upright],
)

# The cutter is a scene of its own. It is only read, never drawn.
holes = Scene(
    objects=[Cylinder(center=(x, 2.0, 0.0), radius=1.5, height=10.0) for x in (0.0, 7.0)],
    build_volume=build_volume,
    headless=True,
)

scene.precompile()
scene.fillet(1.0)            # round every edge
scene.bool_subtract(holes)   # then drill two sharp-edged holes
scene.sync_materials()       # tell the renderer to redraw from the grid
print("edits pending:", scene.has_grid_edits, "cache on:", scene.sdf_cache)
scene.start()
```

Order matters. A fillet after the boolean would round the hole edges as well.

## Exporting an edited scene

While `has_grid_edits` is `True`, the exporters read the edited grid: `MarchingCubes`, `scene.export_step` (always tessellated in this case) and `SceneVoxelizer`. Nothing needs to be rendered first.

```python
from fluidform import Scene, BuildVolume, Box, MarchingCubes

scene = Scene(
    build_volume=BuildVolume(center=[0.0, 10.0, 0.0], size=[40.0, 20.0, 40.0]),
    objects=[Box(center=(0.0, 10.0, 0.0), bounds=(8.0, 6.0, 8.0))],
    headless=True,
)

solid = MarchingCubes.mesh_scene(scene, resolution=48)
scene.shell(1.5)
hollow = MarchingCubes.mesh_scene(scene, resolution=48)
print(f"solid {solid.volume:.0f} mm^3, shelled {hollow.volume:.0f} mm^3")
```

See [Mesh Import and Export](Mesh-Import-and-Export).

## Limits to know

### Edits are clipped at the grid edge

The grid is fitted to the objects before the first edit, with room for that edit to grow the shape and no more. A later edit that grows the surface further can push it past the edge of the grid, where it is cut off flat. The same happens at the build volume, which the grid never crosses.

FluidForm logs a warning when this happens:

```text
[Scene.shell] WARNING: the edited surface reaches the edge of the SDF grid (...) and is clipped there.
The grid is fitted to the objects with room for the first growing edit only (offset/shell);
apply the largest growth first, or before other edits.
```

The warning goes to the `fluidform` logger. Call `enable_console_logging()` to see it in a script.

```python
from fluidform import Scene, BuildVolume, Box, enable_console_logging

enable_console_logging()

scene = Scene(
    build_volume=BuildVolume(center=[0.0, 10.0, 0.0], size=[40.0, 20.0, 40.0]),
    objects=[Box(center=(0.0, 10.0, 0.0), bounds=(5.0, 5.0, 5.0))],
    headless=True,
)
scene.offset(1.0)   # the grid has room for this
scene.shell(1.0)    # grows a further 0.5 mm: reaches the grid edge and warns
```

To avoid it:

- Apply the edit that grows the shape most first.
- Leave room in the build volume round the part.

### A rebake discards the edits

Edits live only in the grid. The objects do not know about them. Whenever the objects change, the grid is marked stale, and the next render bakes it again from the objects. The edits are then gone, without a warning.

These mark the grid stale:

- `add_object`, `remove_object`, `replace_object`, `replace_objects`.
- `sync_objects_to_gpu()`.
- Editing an object in the controls panel.
- `render_image()` and `save_image()`, which sync the objects before rendering.
- The first `render()` of a scene, because the renderer syncs the objects when it starts up. `scene.start()` begins with that first render.

The last two are easy to trip over:

- Make edits after `scene.precompile()`, as in the example above. Edits made before the renderer has started are discarded by the first frame, and the viewer shows the unedited shape.
- `render_image()` and `save_image()` return the unedited scene. To get a picture of an edited scene from a script, call `scene.render()` a number of times and read `scene.frame_image()`.

```python
from fluidform import Scene, BuildVolume, Box

scene = Scene(
    build_volume=BuildVolume(center=[0.0, 10.0, 0.0], size=[40.0, 20.0, 40.0]),
    objects=[Box(center=(0.0, 10.0, 0.0), bounds=(5.0, 5.0, 5.0))],
    headless=True,
    res=(160, 90),
)
scene.precompile()

scene.offset(1.0)
scene.sync_materials()
scene.render()
print("after render:", scene.has_grid_edits)          # True: the edit is kept

scene.add_object(Box(center=(12.0, 10.0, 0.0), bounds=(2.0, 2.0, 2.0)))
print("after add_object:", scene.has_grid_edits)      # True: stale, not yet rebaked
scene.render()
print("after the next render:", scene.has_grid_edits)  # False: rebaked, edit gone
```

Treat grid edits as the last step: finish the objects, call `precompile()`, apply the edits, call `sync_materials()`, then view. For an export, apply the edits and export straight away.

### Other limits

- Grid edits apply to the whole scene. To edit one part only, put it in its own scene, edit it there, and combine the scenes with `bool_add`.
- An edited scene has no per-object identity inside the grid, so `printed = False` cannot leave an object out of an export once edits are pending. FluidForm warns when this applies.
- Edits are not stored in scene files. See [Scene Files](Scene-Files).

## See also

- `Examples/Basic/example_grid_edits.py`
- [Performance](Performance)
