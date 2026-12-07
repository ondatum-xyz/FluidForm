# Scene Files

A scene file is a JSON file that holds a scene's objects, materials, camera, build volume and lights. Save one to keep a design and load it later to carry on. This page also covers undo and redo, which use the same snapshot of an object.

## Saving and loading

The functions are in `fluidform.scene_io`. They are not top-level names.

```python
import warnings
from fluidform import Scene, BuildVolume, Box, Sphere, Cylinder, Gyroid, CustomSDF
from fluidform.scene_io import save_scene, load_scene, can_save

body = Box(center=(0, 10, 0), bounds=(20, 20, 20), name="Body")
part = (body.subtraction(Sphere(center=(0, 20, 0), radius=8))
            .subtraction(Cylinder(radius=3, height=30, center=(0, 10, 0)))
            .intersection(Gyroid(period=8.0, thickness=0.8)))
part.name = "Bracket"


class Blob(CustomSDF):                     # a custom type: not savable
    WGSL = "return length(p) - k[0];"
    def sdf_params(self):
        return (2.0,)
    def sdf_numpy(self, p, k):
        import numpy as np
        return np.linalg.norm(p, axis=1) - k[0]
    def sdf_bounds(self):
        return (-2, -2, -2), (2, 2, 2)


blob = Blob()
print(can_save(part), can_save(blob))      # True False

scene = Scene(name="Bracket", headless=True,
              build_volume=BuildVolume(center=(0, 10, 0), size=(40, 20, 40)),
              objects=[part, blob])

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    save_scene(scene, "exports/bracket.json")
for w in caught:
    print(w.message)                       # [SceneIO] Blob skipped: unknown primitive class 'Blob'.

restored = load_scene("exports/bracket.json", show_controls=True)
print(len(restored.objects), restored.objects[0].name)   # 1 Bracket
restored.start()
```

| Function | Does |
|---|---|
| `save_scene(scene, path)` | Writes the file. Creates the folder if needed. |
| `load_scene(path, show_controls=False, headless=False)` | Builds and returns a new `Scene`. |
| `can_save(obj)` | `True` when a file can hold the object. |

An object that cannot be saved is left out, with a `[SceneIO]` warning that names it. The rest of the scene is still written. Loading works the same way: an entry that cannot be rebuilt is skipped with a warning.

### From the controls panel

The Build tab's Export section has a Save Scene button. It writes `exports/<scene name>.json` in the working directory. The button appears when at least one object can be saved, and a note says how many objects the file will hold when some cannot.

The panel has no Load button. Load a file with `load_scene`. See [Controls Panel](Controls-Panel.md).

## What a file holds

| Saved | Detail |
|---|---|
| Scene name and resolution | |
| Build volume | Centre, size, shape, build direction, self-supporting angle, layer height. |
| Camera | Position and target. |
| Theme | Name and `use_gradient`. `background_color` only when the script set one. |
| Lights | All three: position, colour, intensity, type. |
| Objects | Class, constructor attributes, `name`, `enabled`, `printed`, material (clear coat included) and the operator chain. |

### Object types

| Family | Classes |
|---|---|
| Primitives | `Box`, `Sphere`, `Cylinder`, `Torus`, `Capsule`, `Cone`, `Helix`, `Pipe`, `Pyramid`, `RoundedBox`, `Ellipsoid`, `HexPrism`, `Octahedron`, `RoundedCylinder`, `Link`, `TriangularPrism`, `CutSphere`, `CutHollowSphere`, `SolidAngle`, `RoundCone`, `DeathStar`, `Vesica` |
| Lattices | `Gyroid`, `SchwarzP`, `SchwarzD`, `Lidinoid`, `Neovius`, `FischerKoch`, `SplitP`, `GyroidShell`, `GridLattice` |

`Capsule(...)` builds a `RoundCone` with equal radii and is saved as one.

Lattices keep their lattice type, coordinate system (`set_cylindrical`, `set_polar`) and inversion.

### Operators

Every operator applied to an object is saved, in order, and replayed on load.

| Group | Operators |
|---|---|
| CSG | `union`, `subtraction`, `intersection`. The other operand is saved inside the entry, with its own chain. |
| Deformations | `apply_twist`, `apply_bend`, `apply_shear`, `surface_roughen`, `displace` (patterns, text and image files; not array height maps) |
| Patterns | `tile`, `apply_pattern_linear`, `apply_pattern_grid`, `apply_pattern_circular` |
| Shells | `as_surface`, `thicken` |

An object is skipped when its chain uses an operator outside this list, or when a CSG operand cannot be saved.

## What a file leaves out

| Not saved | What happens on load |
|---|---|
| `MeshObject`, `FluidSystem`, `PointCloud` | Skipped with a warning. Add them again after loading. |
| `CustomSDF` subclasses and other classes of your own | Skipped with a warning. |
| Library shapes outside the tables above: `Polyhedron`, `Spline`, `Sweep`, `LineSegments`, `RevolutionSolid`, `Thread`, `CircularGyroid`, `SphericalGyroid`, `BlendedGyroid`, the evolving sections, fractal manifolds, reference geometry | Skipped with a warning. |
| Grid edits (`offset`, `shell`, `smoothen`, `fillet`, grid booleans) | The scene loads without them. |
| The `sdf_cache` setting | Off. |
| Slice planes | Defaults. |
| Exposure, skylight and `set_light_env` changes | The theme's values. |
| HDRI and reference image | Not loaded. |
| The scene's `field` | None. |
| `material_selection` and other `Scene` arguments | Defaults. Pass `show_controls` and `headless` to `load_scene`. |

To keep a design that uses unsavable parts, keep the script that builds it.

## Format versions

Each file records `format_version` and the FluidForm version that wrote it.

| Version | Holds |
|---|---|
| 1 | An older layout that records only the last CSG operation of each object. |
| 2 | The whole operator chain. Current. |

- Version 1 files still load.
- Version 2 files also write the version 1 fields.
- A file from a newer format loads as far as it can, after this warning:

```
[SceneIO] 'scene.json' is scene format 3, newer than this FluidForm reads (2); some of it may not load.
```

## Undo and redo

A scene keeps a stack of up to 32 snapshots. The first is taken when the scene is created.

| Call | Key | Does |
|---|---|---|
| `scene.push_undo_state()` | | Records the scene as it is now. |
| `scene.undo()` | `Z` | Goes back one snapshot. Returns `False` when there is none. |
| `scene.redo()` | `Y` | Goes forward one snapshot. Returns `False` when there is none. |

Nothing records a snapshot for you. Edits made in the controls panel are not recorded either. Call `push_undo_state()` after each change you want to be able to step back to:

```python
from fluidform import Scene, Sphere

ball = Sphere(center=(0, 0, 0), radius=1.0)
scene = Scene(headless=True, objects=[ball])

ball.radius = 2.0
scene.sync_objects_to_gpu()
scene.push_undo_state()        # record the scene as it is now

ball.radius = 3.0
scene.sync_objects_to_gpu()
scene.push_undo_state()

print(scene.undo(), ball.radius)   # True 2.0
print(scene.undo(), ball.radius)   # True 1.0
print(scene.undo(), ball.radius)   # False 1.0  (nothing older)
print(scene.redo(), ball.radius)   # True 2.0
print(scene.redo(), ball.radius)   # True 3.0
print(scene.redo(), ball.radius)   # False 3.0  (nothing newer)
```

Limits:

- A snapshot covers the same object types as a scene file: attributes, material and operator chain. Other objects are left as they are.
- Snapshots are matched to objects by position in `scene.objects`. Undo does not add back a removed object or remove an added one.
- Camera, lights and scene settings are not part of a snapshot.
- Pushing a snapshot after an undo discards the states that redo would have reached.
