# Camera & Keyboard

This page lists every mouse and key binding in the render window, and the `Camera` calls that do the same from Python.

## Mouse

| Input | Action |
|---|---|
| Left drag | Orbit around the target. |
| Shift + left drag | Pan. |
| Middle drag | Pan. |
| Right drag, up or down | Zoom. |
| Wheel | Zoom. Over the controls panel it scrolls the panel. |
| Hold `O` + wheel | Auto-orbit speed: up is faster, down slower, from 0.1× to 10×. Starts the orbit if it is off. |
| Ctrl + left click | Pick the object under the pointer. Needs `Scene(material_selection=True)`. |

The camera ignores the mouse while the pointer is over the controls panel.

## Keyboard

| Key | Action |
|---|---|
| `Esc` | Close the window. |
| `R` | Reset the camera to its starting position, target and field of view. |
| `O` | Toggle auto-orbit. Hold it and turn the wheel to change the speed. |
| `B` | Cycle how geometry outside the build volume is drawn: Clip, Red, On. |
| `L` | Toggle the build volume outline. |
| `P` | Toggle the floor (build plate). |
| `G` | Toggle reference geometry. |
| `X` | Clear the picked object. |
| `Z` | Undo. |
| `Y` | Redo. |

Notes:

- Letter keys are not case sensitive.
- `Z` and `Y` step through states that the script recorded with `scene.push_undo_state()`. Nothing is recorded automatically. See [Scene Files](Scene-Files.md).
- `L` and `P` have no visible effect without a build volume.
- Some examples add keys of their own. Their docstrings list them.

### Keys in the controls panel

| Input | Action |
|---|---|
| Shift + drag a slider | Fine adjustment. |
| Left / Right while hovering a slider | Nudge the value. |
| Click a slider's number | Type a value. Enter accepts, Esc cancels. Every key goes to the panel until then, so `Esc` does not close the window. |
| Up / Down with the pointer over the panel | Scroll the panel. |

See [Controls Panel](Controls-Panel.md).

## The Camera object

A scene makes its own camera unless you pass one.

| Situation | Default camera |
|---|---|
| No build volume | Position `(0, 0, 5)`, looking at the origin. |
| With a build volume | Looking at the volume's centre from above and in front of it: one longest side up and two back along +Z. |

```python
from fluidform import Scene, Camera, Sphere

camera = Camera(pos=(0, 20, 60), target=(0, 10, 0))
scene = Scene(camera=camera, objects=[Sphere(center=(0, 10, 0), radius=8)])

camera.set_view("Iso")            # Front, Back, Left, Right, Top, Bottom or Iso
print(camera.current_view())      # "Iso"
camera.cam.fov = 45               # vertical field of view in degrees
camera.orbit_mode = True          # same as pressing O
print(camera.pos, camera.target)
scene.start()
```

| Member | Meaning |
|---|---|
| `Camera(pos=(0, 0, 5), target=(0, 0, 0))` | Constructor. |
| `camera.pos`, `camera.target` | Current position and look-at point. |
| `camera.cam.fov` | Field of view in degrees. Default 60. |
| `camera.set_view(name)` | Snap to a preset view around the current target, keeping the distance. Turns auto-orbit off. |
| `camera.current_view()` | Name of the preset the camera is at, or `None`. |
| `Camera.VIEWS` | The presets: Front, Back, Left, Right, Top, Bottom, Iso. |
| `camera.orbit_mode` | `True` while auto-orbit is on. |
| `camera.orbit_speed` | Auto-orbit speed as a multiple of the default. Default 1.0. |
| `camera.reset_camera()` | Same as `R`. |
| `camera.update(window, event_callback=None)` | Reads the mouse and keyboard for one frame. `start()` calls it for you. |

The scene is Y-up. The build plate is the bottom face of the build volume.

Moving the camera restarts the image. See [Rendering](Rendering-Modes.md) for what is drawn while it moves.

## Adding your own keys

`Camera.update` handles `Esc`, `R`, `O` and Ctrl+click itself and passes every other press to a callback. `start()` passes `scene.handle_input`, which handles the rest of the table above. To add keys, write the loop yourself and pass your own callback:

```python
from fluidform import Scene, Sphere

ball = Sphere(center=(0, 0, 0), radius=1.0)
scene = Scene(objects=[ball])

def on_key(event):
    scene.handle_input(event)                 # keep the built-in keys
    if event.key == "k":
        ball.radius = 1.5 if ball.radius < 1.5 else 1.0
        scene.sync_objects_to_gpu()

scene.precompile()
while scene.window.running:
    scene.camera.update(scene.window, on_key)
    scene.render()
    scene.show()
```

`event.key` is a lower-case letter for letter keys.
