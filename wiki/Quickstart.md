# Quickstart

This page builds one part, shows it in a window, animates it, and renders it to an image file without a window. It assumes FluidForm is installed (see [Installation](Installation.md)).

## A minimal scene

```python
from fluidform import Box, Gyroid, Scene, BuildVolume, MaterialsLibrary

mat = MaterialsLibrary()

box = Box(center=(0, 25, 0), bounds=(20, 20, 20))           # bounds are half-extents
gyroid = Gyroid(period=10.0, thickness=0.8, lattice_type='skeletal')
part = box.intersection(gyroid)                              # keep the lattice inside the box
part.material = mat.copper

bv = BuildVolume(center=(0, 25, 0), size=(60, 60, 60))
scene = Scene(name="Hello FluidForm", res=(1280, 720),
              build_volume=bv, show_controls=True, objects=[part])
scene.start()
```

What each line does:

| Line | Meaning |
|---|---|
| `Box(...)` | A box centred at `(0, 25, 0)`. `bounds` are half-extents, so it is 40 units on each side. |
| `Gyroid(...)` | A gyroid lattice that fills all of space. `period` is the size of one cell and `thickness` controls how thick the lattice members are. |
| `box.intersection(gyroid)` | Changes `box` into the part of the lattice that lies inside the box, and returns `box`. |
| `part.material = mat.copper` | Assigns one of the built-in materials. |
| `BuildVolume(...)` | The printer's working volume. It is drawn as a frame and a floor, and it positions the default camera. |
| `Scene(...)` | Opens a window and takes the list of objects. `show_controls=True` adds the controls panel. |
| `scene.start()` | Runs the render loop until the window closes. |

Vectors (`center`, `bounds`, `size`, colours) accept any sequence of three numbers: a tuple, a list or a NumPy array. Y is up. Lengths are in scene units. The thread tables and the examples treat one unit as one millimetre.

In the window: drag with the left mouse button to orbit, hold `Shift` and drag (or use the middle button) to pan, and use the wheel or drag with the right button to zoom. `Esc` quits. See [Camera and Keyboard](Camera-and-Keyboard.md) for the full list.

## What `scene.start()` does

`start()` repeats three calls until the window closes:

1. `scene.camera.update(scene.window, scene.handle_input)` reads the mouse and keyboard, moves the camera and passes key presses to the scene.
2. `scene.render()` draws one frame. The first call compiles the scene's shaders behind a loading screen.
3. `scene.show()` draws the controls panel and puts the frame on screen.

The renderer is a progressive path tracer. While the camera is still, each frame adds samples to the image, so it starts noisy and becomes clean. Moving the camera or changing the scene restarts the accumulation. Once the image has converged and nothing is changing, `start()` sleeps between frames.

`start()` raises `RuntimeError` on a scene created with `headless=True`, because there is no window to drive.

## The manual loop

Write the loop yourself when something must change every frame. This example moves a sphere from side to side:

```python
import math
import time

from fluidform import Box, Camera, Scene, Sphere

plate = Box(center=(0, -0.5, 0), bounds=(8, 0.5, 8), color=(0.8, 0.8, 0.8))
ball = Sphere(center=(0, 2, 0), radius=2, color=(0.9, 0.4, 0.1))

scene = Scene(name="Manual loop", res=(1280, 720),
              camera=Camera(pos=(0, 8, 20), target=(0, 2, 0)),
              objects=[plate, ball])
scene.precompile()                     # compile the shaders now, not on the first frame

t0 = time.perf_counter()
while scene.window.running:
    ball.center = (4.0 * math.sin(time.perf_counter() - t0), 2, 0)
    scene.sync_objects_to_gpu()        # tell the scene its objects changed

    scene.camera.update(scene.window, scene.handle_input)
    scene.render()
    scene.show()
```

Points to note:

- `scene.precompile()` is optional. It compiles the shaders immediately. Without it, the first `render()` does the same work.
- After changing an object's attributes, call `scene.sync_objects_to_gpu()`. Every call restarts the image accumulation, so call it only on frames where something changed.
- Changing a number (a centre, a radius, a thickness) does not recompile the shaders. Changing the structure of the scene (adding an object, applying a new operator) does.

`Examples/Features/example_lens_refraction.py` is a complete animated scene written this way.

## Rendering to an image without a window

Create the scene with `headless=True`. No window opens. `render_image` path-traces the scene and returns the picture; `save_image` does the same and writes a file.

```python
from fluidform import Box, Camera, Gyroid, Scene, MaterialsLibrary

mat = MaterialsLibrary()

part = Box(center=(0, 10, 0), bounds=(10, 10, 10)).intersection(
    Gyroid(period=8.0, thickness=0.8))
part.material = mat.copper

scene = Scene(objects=[part], headless=True, res=(640, 360),
              camera=Camera(pos=(25, 28, 40), target=(0, 10, 0)))

image = scene.render_image(samples=32)       # float32 array, shape (360, 640, 3), values 0 to 1
print(image.shape, image.dtype)

scene.save_image("part.png", samples=32)     # the same render, written as an 8-bit PNG
```

| Method | Signature | Returns |
|---|---|---|
| `render_image` | `render_image(samples=64, res=None, camera=None, bounces=None, seed=0)` | `float32` array of shape `(height, width, 3)`, values in 0 to 1, top row first |
| `save_image` | `save_image(path, **kw)` | The same array. Also writes `path`. The file extension selects the format (PNG, JPEG and others that Pillow writes). `**kw` are the `render_image` arguments. |

| Argument | Default | Meaning |
|---|---|---|
| `samples` | `64` | Paths traced per pixel. More samples give less noise and take longer. |
| `res` | the scene's `res` | `(width, height)` of the image |
| `camera` | the scene's camera | A `Camera`, or a `(position, target)` pair of 3-vectors |
| `bounces` | `scene.rt_max_bounces` (3) | Maximum path depth |
| `seed` | `0` | Random seed. The same seed gives the same image. |

Both methods also work on a windowed scene. They need a GPU that wgpu can open and raise `RuntimeError` if there is none.

A headless scene can also be driven frame by frame. Each `scene.render()` call adds samples to an internal image, and `scene.frame_image()` returns what has accumulated so far:

```python
from fluidform import Camera, Scene, Sphere

scene = Scene(objects=[Sphere(center=(0, 0, 0), radius=2)], headless=True, res=(320, 180),
              camera=Camera(pos=(0, 3, 9), target=(0, 0, 0)))
for _ in range(8):
    scene.render()
frame = scene.frame_image()          # float32, shape (180, 320, 3)
print(frame.shape)
```

## Next steps

- [Core Concepts](Core-Concepts.md): what an SDF is and how objects, materials and scenes fit together.
- [Primitives](Primitives.md): every built-in shape.
- [Boolean CSG and Transforms](Boolean-CSG-and-Transforms.md): combining and deforming shapes.
- [Infills and Lattices](Infills-and-Lattices.md): the other lattice types and their options.
- [Materials](Materials.md): the material model and the built-in presets.
- [Custom SDFs](Custom-SDFs.md): writing a shape of your own.
- [Mesh Import and Export](Mesh-Import-and-Export.md): bringing in an STL and writing one out.
- [Controls Panel](Controls-Panel.md): what the panel opened by `show_controls=True` contains.
- [Examples](Examples.md): the scripts in `Examples/`.
