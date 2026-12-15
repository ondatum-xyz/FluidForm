# Core Concepts

This page explains the ideas the rest of the manual relies on: signed distance fields, and the five classes you use in almost every script (`GeometryObject`, `Material`, `Scene`, `BuildVolume`, `Camera`).

## Signed distance fields

FluidForm does not store shapes as triangles. A shape is a function that takes a point in space and returns the distance from that point to the shape's surface. The distance is negative inside the shape, zero on the surface and positive outside. This function is called a signed distance field (SDF). A sphere of radius `r` centred at the origin is `length(p) - r`.

This representation makes some operations simple that are hard on meshes. The union of two shapes is the minimum of their two distances. A subtraction, an intersection, a rounded blend, a wall of constant thickness or a lattice fill are each a short formula on distances, and they cannot produce broken topology. The renderer draws an SDF directly by stepping along each camera ray by the distance the field reports (sphere tracing). Triangles are only made when you export a mesh.

## `GeometryObject`

Every shape is a `GeometryObject`: the primitives ([Primitives](Primitives.md)), the lattices ([Infills and Lattices](Infills-and-Lattices.md)), imported meshes, and shapes you write yourself ([Custom SDFs](Custom-SDFs.md)).

Every constructor passes extra keyword arguments to `GeometryObject.__init__`:

| Argument | Default | Meaning |
|---|---|---|
| `color` | `(0.7, 0.7, 0.7)` | Base colour, RGB in 0 to 1 |
| `alpha` | `1.0` | Opacity. Below 0.99 the object renders as glass |
| `metallic` | `0.0` | 0 for a non-metal, 1 for a metal |
| `roughness` | `0.5` | Surface roughness, 0 (mirror) to 1 (matt) |
| `ior` | `1.45` | Index of refraction, used for glass |
| `diffusivity` | `1.0` | Stored on the material; see [Materials](Materials.md) |
| `emissivity` | `0.0` | Strength of emitted light |
| `radiance` | `(0, 0, 0)` | Colour of emitted light |
| `name` | `None` | A label shown when the object is picked in the window. Defaults to the class name. |
| `info` | `None` | A dictionary of your own key/value data, returned by `describe()` |

The material arguments build the object's `material`. The object also has:

| Attribute or method | Meaning |
|---|---|
| `center` | Position in world space (on shapes that have one) |
| `orientation` | Rotation as a unit quaternion `(x, y, z, w)`. `(0, 0, 0, 1)` is no rotation. |
| `material` | The object's `Material` |
| `enabled`, `enable()`, `disable()` | Hide or show the object without removing it from the scene |
| `evaluate(points)`, `sample(p)` | Query the signed distance; see [Querying distances](#querying-distances) |
| `to_ir()` | The shape as a tree of IR nodes; see [How an object reaches the renderer](#how-an-object-reaches-the-renderer) |
| `union`, `subtraction`, `intersection`, `apply_twist`, `tile`, `thicken`, ... | Operators; see [Boolean CSG and Transforms](Boolean-CSG-and-Transforms.md) |

```python
import math

from fluidform import Box

def quat_axis_angle(axis, degrees):
    """Unit quaternion (x, y, z, w) for a rotation about `axis`."""
    n = math.sqrt(sum(a * a for a in axis))
    s = math.sin(math.radians(degrees) / 2.0) / n
    return (axis[0] * s, axis[1] * s, axis[2] * s, math.cos(math.radians(degrees) / 2.0))

box = Box(center=(0, 5, 0), bounds=(4, 1, 2),
          orientation=quat_axis_angle((0, 1, 0), 45),      # 45 degrees about Y
          color=(0.8, 0.2, 0.2), roughness=0.3, name="Bracket")

print(box.center, box.center.y)     # Vec([0.0, 5.0, 0.0]) 5.0
box.center = (10, 5, 0)             # attributes can be changed after construction
print(box.display_name)             # Bracket
```

### Vectors

Positions, sizes and colours accept a tuple, a list or a NumPy array. They are stored as `fluidform.Vec`, a small NumPy array with `.x`, `.y`, `.z` (and `.w`) components and helpers such as `norm()` and `normalized()`. `vec3(x, y, z)` and `vec4(x, y, z, w)` create one directly. You never need to construct a `Vec` to call the library.

### Operators change the object

An operator such as `a.subtraction(b)` modifies `a` and returns it. It does not create a new object. Operators can be chained to any depth:

```python
from fluidform import Box, Cylinder, Sphere

part = (Box(center=(0, 0, 0), bounds=(5, 5, 5))
        .subtraction(Sphere(center=(5, 5, 5), radius=3))
        .subtraction(Cylinder(radius=1.5, height=20))
        .union(Sphere(center=(-5, 0, 0), radius=2), k=0.5))
```

Only `part` goes into the scene. The spheres and the cylinder are operands and are not listed separately.

## `Material`

A `Material` describes how a surface looks. It is a small Python dataclass with the fields `color`, `alpha`, `metallic`, `roughness`, `ior`, `diffusivity`, `emissivity`, `radiance`, `coat` and `coat_roughness`. Set it in one of three ways:

```python
from fluidform import Box, Material, MaterialsLibrary

a = Box(center=(0, 0, 0), bounds=(1, 1, 1), color=(0.1, 0.4, 0.8), roughness=0.2)   # constructor arguments

b = Box(center=(3, 0, 0), bounds=(1, 1, 1))
b.material = MaterialsLibrary().gold                                                 # a built-in preset

c = Box(center=(6, 0, 0), bounds=(1, 1, 1))
c.material = Material(color=(0.9, 0.9, 0.9), alpha=1.0, roughness=0.8, ior=1.45)     # built by hand
c.material.roughness = 0.4                                                           # fields can be edited
```

[Materials](Materials.md) lists every field and every preset.

## `Scene`

A `Scene` holds the objects, the camera and the lighting, and owns the window and the renderer.

```text
Scene(name="Implicit Engine", res=(1280, 720), camera=None, build_volume=None,
      theme="Classic", lights=None, background_color=None, use_gradient=True,
      show_controls=False, objects=None, field=None, headless=False,
      material_selection=False, enable_slicing=True, sdf_cache=False)
```

| Argument | Default | Meaning |
|---|---|---|
| `name` | `"Implicit Engine"` | Window title |
| `res` | `(1280, 720)` | Window or image size, `(width, height)` |
| `camera` | `None` | A `Camera`. If omitted, one is placed to see the build volume. With no build volume the camera is at `(0, 0, 5)` looking at the origin, which is only suitable for small objects at the origin, so pass a `Camera` or a `BuildVolume`. |
| `build_volume` | `None` | A `BuildVolume` |
| `theme` | `"Classic"` | Colours and lighting: `"Classic"`, `"Dark"` or `"Golden Hour"` |
| `lights` | `None` | Up to three lights that replace the theme's. Each is a dictionary with `pos`, `color`, and optionally `intensity` (default 1.0) and `type` (`"point"`, the default, or `"directional"`). |
| `background_color` | `None` | An RGB colour that overrides the theme's background |
| `use_gradient` | `True` | Draw the background as a gradient between the theme's background and sky colours |
| `show_controls` | `False` | Open the [Controls Panel](Controls-Panel.md) |
| `objects` | `None` | The list of objects to draw |
| `field` | `None` | A point-cloud field; see [Fields and Point Clouds](Fields-and-Point-Clouds.md) |
| `headless` | `False` | Create no window. Use this for scripts that only render images or export. |
| `material_selection` | `False` | Allow `Ctrl`+click picking of objects and editing of their materials in the panel |
| `enable_slicing` | `True` | Enable the slice planes; see [Rendering Modes](Rendering-Modes.md) |
| `sdf_cache` | `False` | Render from a baked voxel grid of the scene; see [Performance](Performance.md) |

The constructor also accepts `rt_enabled`, `cell_lists`, `verbose` and `backend`. They are kept so that older scripts still run and have no effect in this version (`backend` accepts only `"wgsl"`). Passing `rt_enabled` or `cell_lists` raises a `DeprecationWarning`: they will be removed.

The methods used most often:

| Method | Purpose |
|---|---|
| `start()` | Run the window loop until the window closes |
| `precompile()` | Compile the scene's shaders now |
| `render()`, `show()` | Draw one frame; present it in the window |
| `render_image(...)`, `save_image(path, ...)` | Path-trace to an array or a file; works headless |
| `add_object(obj)`, `remove_object(index)`, `replace_object(index, obj)`, `replace_objects(list)` | Change the object list |
| `sync_objects_to_gpu()` | Tell the scene that objects' attributes changed |
| `closest_point(point)`, `surface_normal(point)`, `ray_cast(origin, direction)` | Query the whole scene; see below |

[Quickstart](Quickstart.md) shows `start()`, the manual loop and `render_image` in use.

A complete scene with its own camera and lights:

```python
from fluidform import Box, BuildVolume, Camera, Scene, Sphere

floor = Box(center=(0, 0.5, 0), bounds=(15, 0.5, 15), color=(0.85, 0.85, 0.85))
ball = Sphere(center=(0, 6, 0), radius=5, color=(0.2, 0.5, 0.9), roughness=0.2)

scene = Scene(
    name="Core concepts",
    res=(1280, 720),
    build_volume=BuildVolume(center=(0, 15, 0), size=(40, 30, 40)),
    camera=Camera(pos=(30, 25, 45), target=(0, 5, 0)),
    theme="Dark",
    lights=[{"pos": (20, 40, 20), "color": (1.0, 0.95, 0.9), "intensity": 2.0}],
    objects=[floor, ball],
)
scene.start()
```

## `BuildVolume`

A `BuildVolume` describes the working volume of a printer. The scene draws it as a frame and a floor, uses it to place the default camera, and marks geometry that lies outside it. The printability checks ([Printability](Printability.md)) read its build direction, overhang angle and layer height.

| Argument | Default | Meaning |
|---|---|---|
| `center` | required | Centre of the volume in world space |
| `size` | required | Full extents `(width, height, depth)` |
| `shape` | `'box'` | `'box'` or `'cylinder'` |
| `build_direction` | `(0, 1, 0)` | The direction in which layers stack. It is normalised. |
| `self_supporting_angle_deg` | `45.0` | The largest overhang, measured from vertical, that prints without support |
| `layer_height` | `0.2` | Nominal layer height in scene units |

`build_volume.plate_height()` returns the height of the build plate along the build direction. For the default direction this is the Y coordinate of the bottom face.

A scene does not need a build volume.

## `Camera`

`Camera(pos=(0, 0, 5), target=(0, 0, 0))` is an orbit camera: a position and the point it looks at. Y is up and the field of view is 60 degrees.

| Member | Meaning |
|---|---|
| `pos`, `target` | The position and the look-at point. Both can be read and assigned. |
| `set_view(name)` | Jump to a preset direction, keeping the target and the distance. The names are the keys of `Camera.VIEWS`. |
| `reset_camera()` | Return to the position and target given at construction |
| `update(window, event_callback)` | Apply one frame of mouse and keyboard input. `Scene.start()` calls this. |

```python
from fluidform import Camera

cam = Camera(pos=(30, 20, 40), target=(0, 5, 0))
cam.set_view("Top")
print(sorted(Camera.VIEWS))
print(cam.pos, cam.target)
```

[Camera and Keyboard](Camera-and-Keyboard.md) lists the mouse and key bindings.

## How an object reaches the renderer

You do not need this section to use the library, but it explains some of its behaviour.

1. **Each object describes itself as a tree.** `obj.to_ir()` returns a tree of small nodes from `fluidform.ir`: a node for the base shape, wrapped by one node for each operator you applied (a `Subtract`, a `Twist`, a `Shell`, and so on). This tree is the SDF intermediate representation (IR).
2. **The tree runs in two places.** A NumPy evaluator runs it on the CPU. This is what `evaluate()`, voxelisation and mesh export use. A code generator turns the same tree into WGSL shader code for the GPU. This is what the renderer uses.
3. **The scene compiles one shader for all its objects.** This happens when the scene first renders. The numbers in the tree (positions, radii, thicknesses, blend radii) are passed to the shader as data, so changing one of them and calling `scene.sync_objects_to_gpu()` does not recompile anything. Adding an object or applying another operator changes the tree's structure, and the shader is rebuilt.
4. **The renderer path-traces the result.** It sphere-traces rays against the scene's distance function and accumulates samples while the view is still.

Two practical consequences follow:

- **Every object in a scene must have an IR form.** All library classes do. A class of your own must be a `CustomSDF` or be composed from library objects; see [Custom SDFs](Custom-SDFs.md). Anything else raises `DirectSDFError` when it enters a scene.
- **A lattice is infinite.** Intersect it with a bounded shape to make a part, as the [Quickstart](Quickstart.md) does.

```python
from fluidform import Box, Sphere

part = Box(center=(0, 0, 0), bounds=(3, 3, 3)).subtraction(Sphere(center=(3, 3, 3), radius=2))
tree = part.to_ir()
print(type(tree).__name__)            # Subtract
print(part.sdf_bounds_hint())         # the world-space box the IR proves for the result
```

## Querying distances

`obj.evaluate(points)` returns the signed distance at each row of an `(N, 3)` array. It runs on NumPy in `float64` and needs no GPU and no scene.

```python
import numpy as np

from fluidform import Box, Sphere

part = Box(center=(0, 0, 0), bounds=(3, 3, 3)).subtraction(Sphere(center=(3, 3, 3), radius=2), k=0)

points = np.array([[0.0, 0.0, 0.0],      # centre of the box
                   [3.0, 0.0, 0.0],      # on a face
                   [5.0, 0.0, 0.0],      # outside
                   [2.5, 2.5, 2.5]])     # inside the removed sphere
d = part.evaluate(points)
print(d)                                 # [-3.  0.  2.  1.1339746]
print(d <= 0)                            # which points are in the solid

print(part.sample((5.0, 0.0, 0.0)))      # one point: 2.0
```

| Call | Returns |
|---|---|
| `obj.evaluate(points)` | `(N,)` array of distances for an `(N, 3)` array of points |
| `obj.evaluate(points, backend="wgsl")` | The same, computed on the GPU through wgpu in single precision |
| `obj.evaluate(points, backend="auto")` | On the GPU when there is an adapter, else on NumPy |
| `obj.sample(p)` | A `float` for one point, or an array for an `(N, 3)` array |

Some distances are exact and some are bounds. A sphere or a box returns the true distance. After a boolean, a warp or a blend, the value still has the right sign and is zero on the surface, but away from the surface it can differ from the true distance.

A `Scene` answers questions about all of its objects together. `closest_point` runs on NumPy. `ray_cast` uses the GPU.

```python
from fluidform import Box, Scene, Sphere

scene = Scene(objects=[Box(center=(0, 0, 0), bounds=(3, 3, 3)),
                       Sphere(center=(10, 0, 0), radius=2)], headless=True)

near = scene.closest_point((6.0, 0.0, 0.0))
print(near["dist"], near["obj_id"], near["point"], near["normal"])

hit = scene.ray_cast(origin=(20.0, 0.0, 0.0), direction=(-1.0, 0.0, 0.0))
print(hit["hit"], hit["obj_id"], hit["depth"], hit["point"])
```

| Method | Returns |
|---|---|
| `closest_point(point)` | A dictionary: `point` (nearest surface point), `normal`, `dist` (signed distance), `obj_id` (index into `scene.objects`) |
| `surface_normal(point)` | The unit normal `(nx, ny, nz)` of the nearest object at `point` |
| `ray_cast(origin, direction, max_dist=5000.0)` | A dictionary: `hit`, `point`, `normal`, `obj_id`, `depth`. On a miss, `hit` is `False` and `obj_id` is `-1`. |
