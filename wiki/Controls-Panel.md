# Controls Panel

The controls panel is a set of tabs drawn inside the render window. It changes render settings, lights, slices and materials while the scene is running, and it holds the printability checks and the export buttons.

## Turning it on

```python
from fluidform import Scene, BuildVolume, Box, Gyroid

box = Box(center=(0, 15, 0), bounds=(20, 20, 20), name="Block")
part = box.intersection(Gyroid(period=10.0, thickness=0.8))
part.name = "Lattice block"

scene = Scene(name="Panel demo", res=(1280, 720),
              build_volume=BuildVolume(center=(0, 15, 0), size=(60, 30, 60)),
              objects=[part],
              show_controls=True,          # the panel
              material_selection=True)     # Ctrl+click picking, Material tab, selection card
scene.start()
```

| `Scene` argument | Default | Effect |
|---|---|---|
| `show_controls` | `False` | Draw the panel. |
| `material_selection` | `False` | Allow picking with Ctrl+click. Adds the Material tab and the selection card. |
| `enable_slicing` | `True` | `False` turns slice planes off. |

`scene.set_control_window(False)` hides the panel and `scene.set_control_window(True)` shows it again.

The panel opens at the top left of the window. Its header shows the frame rate and the samples per pixel accumulated so far. It scales with the window height, in quarter steps, and is at its base size at 720 lines.

On macOS and Windows the panel is light or dark to match the system, and changes with it while the window is open. The scene's background and lights are separate: set those with [Theme](#lighting) in the Lighting tab.

## Using the widgets

| Action | Effect |
|---|---|
| Drag a slider | Change the value. |
| Shift + drag a slider | Fine adjustment. |
| Hover a slider, then Left / Right | Nudge the value. |
| Click a slider's number | Type a value. Enter accepts, Esc cancels. While you type, every key goes to the panel. |
| Mouse wheel over the panel | Scroll the panel. |
| Up / Down with the pointer over the panel | Scroll the panel. |
| Click a section title | Collapse or expand the section. |
| Click the chevron in the panel header | Collapse or expand the whole panel. |

The camera does not move while the pointer is over the panel.

## Tabs

| Tab | Shown when |
|---|---|
| Render | Always |
| Build | Always |
| Lighting | Always |
| Slicing | Always |
| Object | Always |
| Reference | Always |
| Field | The scene was built with `field=` |
| Material | `material_selection=True` |
| Fluid | The scene holds a `FluidSystem` |

### Render

| Section | Control | Notes |
|---|---|---|
| Render Quality | Look | Full or Low. Sets `scene.render_mode`; see [Rendering](Rendering-Modes.md#low-resolution-mode). |
| | Samples | Read-out of the samples per pixel so far. |
| | Bounces | 1 to 8. Sets `scene.rt_max_bounces`. Hidden while the look is Low. |
| | Denoise | Sets `scene.rt_denoise`; see [Denoising](Rendering-Modes.md#denoising). Without the `denoise` extra, a note with the install line takes its place. Hidden while the look is Low. |
| OOB & Visibility | Mode: Clip / Red / On | How geometry outside the build volume is drawn. Clip hides it, Red tints it, On draws it normally. Same as the `B` key. |
| | Show BBox | Build volume outline. No effect without a build volume. |
| | Show Floor | Build plate. No effect without a build volume. |
| | Show References | Reference geometry (gizmos, datum planes, construction lines). |
| SDF Cache (collapsed) | Enabled | Sets `scene.sdf_cache`. See [Performance](Performance.md). |
| Camera | Front, Back, Left, Right, Top, Bottom, Iso | Preset views. |
| | Auto-Orbit | Same as the `O` key. |
| | Orbit Speed | Shown while auto-orbit is on. Same as holding `O` and turning the wheel. |
| | Reset Camera | Same as the `R` key. |
| Shortcuts (collapsed) | | A list of the key bindings. |

### Build

The printability tools need a build volume. See [Printability](Printability.md) for what the numbers mean.

| Section | Control | Notes |
|---|---|---|
| Printability | Show Overhangs | Colours surfaces by overhang angle. A colour bar appears while it is on. |
| | Max Overhang | 20 to 70 degrees. |
| | Opacity | 0.1 to 1.0. |
| | Build Direction | +Y, -Y, +X, -X, +Z, -Z. |
| | Analyse | Runs `PrintabilityAnalyser` and shows Needs Support (%), Worst Overhang and Part Height. The figures come from a 64 x 64 x 64 sample grid and are approximate. |
| Minimum Feature (collapsed) | Min Size | 0.1 to 5.0 mm, default 0.4. |
| | Check | Runs the check. |
| | Show Flagged Features | Thin walls are tinted magenta, narrow gaps cyan. |
| Printed Objects (collapsed) | One toggle per object | Whether the object counts as printed material in the checks and exports. |
| Export (collapsed) | Resolution | 128, 256, 384 or 512. Default 256. |
| | Export STL | One mesh of the printed objects. |
| | Export Material STLs | One STL per material. |
| | Export STEP | Shown only when every printed object is a plain `Box`, `Sphere` or `Cylinder` and the scene has no grid edits. |
| | Save Scene | Writes a scene file. See below. |

Files go to an `exports/` folder in the working directory. They are named from the scene name: `exports/<name>.stl`, `exports/<name>.step`, `exports/<name>.json`, and `exports/<name>_mat*.stl` for the material STLs.

### Lighting

| Section | Control | Notes |
|---|---|---|
| Theme | One button per theme | Switching resets the lights and the skylight to the theme's. |
| Key Light | Color, Intensity (0 to 10), Type (Point / Directional) | Edits light 0. Lights 1 and 2 are set from Python. |
| Ambient | Enabled, Intensity (0 to 2) | The skylight. |
| Exposure | 0.1 to 4.0 | `scene.exposure`. |
| HDRI | Enabled, Exposure (0 to 4) | Shown only after `scene.load_hdri()`. |

See [Rendering](Rendering-Modes.md) for the Python calls behind these.

### Slicing

A scene has 6 slice planes. The tab edits one at a time.

| Control | Notes |
|---|---|
| Index | 0 to 5. Picks the slice to edit. |
| State: Off / Normal / Reverse / Cut | Normal and Reverse hide one side of the plane. Cut removes it from the solid. |
| Show Plane | Draw the cut face. |
| Show SDF | Draw the distance field on the plane. |
| Show Field | Draw the scene's field on the plane. Shown only with `field=`. |
| SDF Density | Spacing of the distance bands. |
| Position | Offset of the plane along its normal, in mm. |
| Normal Direction | X, Y and Z buttons snap to an axis. Three sliders (-1 to 1) set any direction; it is normalised. |
| Reset Slice | Back to the defaults. |

### Object

One row per object: its name and an Enabled toggle. A disabled object is not drawn. With `material_selection=True`, clicking a name selects that object.

### Reference

Controls for the window overlay loaded with `scene.import_reference_image(path)`. Without an image the tab is empty of controls.

| Control | Range |
|---|---|
| Show Overlay | on / off |
| Scale | 0.2 to 3.0 |
| Opacity | 0 to 1 |
| Pan X, Pan Y | 0 to the window width and height, in pixels |
| Reset Placement | |
| Clear Image | |

### Field

| Section | Control | Range |
|---|---|---|
| Visualization | Show Volumetric | on / off |
| | Density | 0.01 to 2.0 |
| Geometry Influence | Enabled | on / off |
| | Strength | 0 to 2 |

See [Fields & Point Clouds](Fields-and-Point-Clouds.md).

### Material

Edits the material of the picked object. Pick with Ctrl+click in the view or by clicking a name in the Object tab.

| Control | Range |
|---|---|
| Color | RGB |
| Alpha | 0 to 1 |
| Metallic | 0 to 1 |
| Roughness | 0 to 1 |
| IOR | 1 to 3 |
| Emissivity | 0 to 1 |
| Radiance | RGB |

The tab has no clear coat controls; a material's `coat` and `coat_roughness` are kept when you edit its other fields here. See [Materials](Materials.md).

### Fluid

| Section | Control | Range |
|---|---|---|
| Physics | Paused | on / off |
| | Step | One step. Shown while paused. |
| | Speed | 0.1 to 3.0 |
| Spawn Controls | Count | 50 to 1000 |
| | Height | 1 to 15 mm |
| | Size | 0.5 to 5 mm |
| | Spawn Particles | |
| | Reset Particles | |

See [Fluid Simulation](Fluid-Simulation.md).

## The selection card

With `material_selection=True`, a card appears at the top right of the window while an object is picked. It does not need `show_controls`.

It shows the object's index and name, its type, whether it is enabled, and up to 12 of the values from `obj.describe()`.

| Action | Effect |
|---|---|
| Ctrl + left click on an object | Pick it. |
| `X` | Clear the pick. |

The same from Python:

```python
from fluidform import Scene, Sphere

scene = Scene(objects=[Sphere(center=(0, 0, 0), radius=1.0, name="Ball")],
              show_controls=True, material_selection=True)
scene.set_control_window(False)            # hide the panel
scene.set_control_window(True)             # show it again

scene.pick_object_at(0.5, 0.5)             # same as Ctrl+click at the window centre
print(scene.picked_object_id, scene.picked_object)
scene.clear_pick()                         # same as the X key
scene.start()
```

`pick_object_at(x, y)` takes window coordinates from 0 to 1.

## Saving a scene from the panel

Build tab, Export section, Save Scene. It writes `exports/<name>.json` with `save_scene`.

- The button appears only when at least one object can be saved.
- When some objects cannot be saved, a note under the button says how many of them the file will hold.
- The panel has no Load button. Load a file from Python with `load_scene`.

[Scene Files](Scene-Files.md) lists what a file holds and what it leaves out.
