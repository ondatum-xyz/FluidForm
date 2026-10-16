# Camera & Keyboard

## `Camera`

```python
from fluidform.scene_renderer import Camera
camera = Camera(pos=(0, 0, 5), target=(0, 0, 0))
```

A thin wrapper around Taichi's own `ti.ui.Camera()`. Up is hardcoded to `(0, 1, 0)` — Y is always up. Pass a `Camera` instance into `Scene(camera=camera, ...)`, or let `Scene` create a default one.

`camera.update(window, event_callback=None)` is called once per frame (`Scene.start()` does this for you) and drives all mouse/keyboard input for the camera itself. If you're driving the render loop manually, call it yourself before `scene.render()`. `event_callback` — normally `scene.handle_input` — receives events the camera doesn't consume itself (see below).

## Mouse controls

| Input | Action |
|---|---|
| `LMB` drag | Orbit |
| `Shift + LMB` drag, or `MMB` drag | Pan |
| `RMB` drag, or scroll wheel | Zoom |
| `Ctrl + LMB` click | Object pick (fires `pick_callback`, wired to `Scene.pick_object_at` — only active when `material_selection=True`) |

## Keyboard controls

Handled directly by `Camera.update()`:

| Key | Action |
|---|---|
| `R` | Reset camera to its initial position/target |
| `O` | Toggle auto-orbit mode |
| `ESC` | Quit (`window.running = False`) |

Handled by `Scene.handle_input()` (passed in as `Camera.update()`'s `event_callback` — this is what `show_controls`/`renderer.start()`-style scenes wire up by default):

| Key | Action |
|---|---|
| `B` | Cycle out-of-bounds visualisation mode (Clip → Red → On) |
| `V` | Toggle Show Overlap |
| `L` | Toggle bounding-box display |
| `P` | Toggle floor display |
| `G` | Toggle reference-object display |
| `X` | Clear the current object pick |
| `Z` | Undo (`scene.undo()`) |
| `Y` | Redo (`scene.redo()`) |

## Undo/redo

`Scene.push_undo_state()` / `undo()` / `redo()` back the `Z`/`Y` keys above — call `push_undo_state()` yourself after a programmatic edit if you want that edit to be undoable, the same way the controls panel does after slider changes.

## See also

- [Controls Panel](Controls-Panel) — the GGUI panel that sits alongside camera/keyboard input, including a Reset Camera button and Auto-Orbit checkbox duplicating `R`/`O`.
- [Core Concepts](Core-Concepts) — `Scene`/`Camera`/`BuildVolume` constructor reference.
