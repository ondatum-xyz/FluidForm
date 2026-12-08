# Materials

Every object has a `material` that tells the renderer how its surface looks. This page lists the fields of `Material`, the ways to set one, and the presets in `MaterialsLibrary`.

```python
from fluidform import Box, Camera, Scene, Sphere, MaterialsLibrary

mat = MaterialsLibrary()

floor = Box(center=(0, -0.5, 0), bounds=(14, 0.5, 8))
floor.material = mat.matte_white

metal = Sphere(center=(-8, 3, 0), radius=3)
metal.material = mat.gold

glass = Sphere(center=(0, 3, 0), radius=3)
glass.material = mat.blue_glass

plastic = Sphere(center=(8, 3, 0), radius=3, color=(0.8, 0.15, 0.1), roughness=0.4)

scene = Scene(name="Materials", camera=Camera(pos=(0, 10, 28), target=(0, 2, 0)),
              objects=[floor, metal, glass, plastic])
scene.start()
```

## The `Material` fields

`Material` is a Python dataclass, importable as `from fluidform import Material`.

| Field | Type | Meaning |
|---|---|---|
| `color` | RGB, 0 to 1 | Base colour. For a metal it is the colour of the reflection. For glass it is the tint of light passing through. |
| `alpha` | float | Opacity. At `0.99` and above the surface is opaque. Below `0.99` the object is rendered as glass: light is refracted through it. |
| `metallic` | float | Above `0.5` the surface is rendered as a metal. Otherwise it is a non-metal (plastic, ceramic, paint). |
| `roughness` | float, 0 to 1 | `0` is a mirror finish. `1` is fully matt. |
| `ior` | float | Index of refraction of glass. About 1.5 for glass and 1.33 for water. |
| `emissivity` | float | Strength of light emitted by the surface. `0` emits nothing. |
| `radiance` | RGB | Colour of the emitted light. The emission is `radiance` scaled by `emissivity`. |
| `coat` | float, 0 to 1 | Weight of a clear glossy layer over the base, such as a glaze or lacquer. `0` is off. It applies to opaque non-metals only. |
| `coat_roughness` | float, 0 to 1 | Roughness of the clear coat |
| `attenuation_distance` | float, mm | Glass only. How far light goes before only `color` of it is left (Beer-Lambert absorption), so thick parts are deeper in colour than thin ones. `0` tints once, on the way out. See [Coloured and cloudy glass](#coloured-and-cloudy-glass). |
| `scatter` | float, per mm | Glass only. How often light scatters inside the object: about 1 over the distance it goes between scatterings. `0` is clear. |
| `anisotropy` | float, -0.99 to 0.99 | Glass only. Where scattered light goes: `0` every way, above `0` mostly onward (milk, smoke), below `0` mostly back. |
| `diffusivity` | float | Stored on the material and saved in scene files. The current renderer does not read it. |

`color` and `radiance` accept any sequence of three numbers and are stored as `Vec`.

There are two sets of defaults, depending on how the material is created:

| Field | Object constructor (`Box(...)`, `Sphere(...)`, ...) | `Material()` on its own |
|---|---|---|
| `color` | `(0.7, 0.7, 0.7)` | `(0, 0, 0)` |
| `alpha` | `1.0` | `0.0` |
| `metallic` | `0.0` | `0.0` |
| `roughness` | `0.5` | `0.0` |
| `ior` | `1.45` | `0.0` |
| `diffusivity` | `1.0` | `0.0` |
| `emissivity` | `0.0` | `0.0` |
| `radiance` | `(0, 0, 0)` | `(0, 0, 0)` |
| `coat` | not a constructor argument | `0.0` |
| `coat_roughness` | not a constructor argument | `0.0` |
| `attenuation_distance`, `scatter`, `anisotropy` | not constructor arguments (`set_medium`) | `0.0` |

A bare `Material()` has every field at zero, including `alpha` and `ior`. When you construct one by hand, set at least `color`, `alpha` and `ior`.

## Setting a material

```python
from fluidform import Box, Material, MaterialsLibrary

# 1. Constructor keyword arguments
a = Box(center=(0, 1, 0), bounds=(1, 1, 1), color=(0.1, 0.4, 0.8), roughness=0.2)

# 2. A preset
b = Box(center=(3, 1, 0), bounds=(1, 1, 1))
b.material = MaterialsLibrary().stainless_steel

# 3. A Material built by hand
c = Box(center=(6, 1, 0), bounds=(1, 1, 1))
c.material = Material(color=(0.9, 0.9, 0.85), alpha=1.0, roughness=0.6, ior=1.45,
                      coat=1.0, coat_roughness=0.05)          # glazed ceramic

# 4. Editing fields in place
a.material.roughness = 0.05
a.material.coat = 0.5

# Copying, so that two objects do not share one Material
d = Box(center=(9, 1, 0), bounds=(1, 1, 1))
d.material = c.material.copy()
d.material.color = (0.2, 0.6, 0.3)

print(c.material == d.material)      # False
```

A running scene checks its objects' materials regularly and picks up edits made from a script. Call `scene.sync_materials()` to apply an edit on the next frame.

## Recipes

| Look | Settings |
|---|---|
| Matt plastic | `color=...`, `roughness=0.8` |
| Glossy plastic | `color=...`, `roughness=0.1` |
| Glazed or lacquered | A non-metal with `coat=1.0`, `coat_roughness=0.05` |
| Polished metal | `metallic=1.0`, `roughness=0.1`, `color` set to the metal's colour |
| Brushed or cast metal | `metallic=1.0`, `roughness=0.5` |
| Clear glass | `alpha=0.1`, `ior=1.5`, `roughness=0.0`, a near-white `color` |
| Tinted glass | `alpha=0.3`, `ior=1.5`, a saturated `color` |
| Water | `alpha=0.3`, `ior=1.33` |
| Light source | `emissivity=1.0`, `radiance=(1.0, 0.9, 0.7)` |

```python
from fluidform import Box, Camera, Scene, Sphere

floor = Box(center=(0, -0.5, 0), bounds=(12, 0.5, 8), color=(0.8, 0.8, 0.8), roughness=0.9)
lamp = Sphere(center=(-6, 2, 0), radius=2, color=(1.0, 0.9, 0.7), emissivity=1.0, radiance=(1.0, 0.9, 0.7))
lens = Sphere(center=(0, 2, 0), radius=2, color=(0.95, 0.95, 0.95), alpha=0.1, ior=1.5, roughness=0.0)
chrome = Sphere(center=(6, 2, 0), radius=2, color=(0.9, 0.9, 0.9), metallic=1.0, roughness=0.05)

scene = Scene(name="Material recipes", camera=Camera(pos=(0, 8, 22), target=(0, 2, 0)),
              objects=[floor, lamp, lens, chrome])
scene.start()
```

## Lamps

An object with `emissivity` above 0 glows. In the path tracer (`render_mode = "full"`) it also lights the scene: every diffuse surface aims one ray at a lamp each sample, besides its random bounce, and weighs the two so the light is counted once. A small lamp therefore lights a room cleanly in a few dozen samples, with no scene lights at all:

```python
from fluidform import Box, Scene, Sphere

floor = Box(center=(0, -0.5, 0), bounds=(30, 0.5, 20), color=(0.75, 0.75, 0.78), roughness=0.8)
lamp = Sphere(center=(1, 10, 4), radius=0.8, emissivity=6.0, radiance=(1.0, 0.8, 0.55))
strip = Box(center=(-14, 7, -4), bounds=(0.3, 5, 0.3), emissivity=2.0, radiance=(0.6, 0.8, 1.0))

scene = Scene(objects=[floor, lamp, strip], background_color=(0, 0, 0), use_gradient=False)
scene.render_mode = "full"
for light in scene.lights:
    light.intensity = 0.0
scene.set_skylight(enabled=False)
scene.set_light_env(0.0)
scene.start()
```

- A lamp is aimed at through its bounding box, so a lamp that fills its box (a sphere, a bar, a panel) works best. A thin ring or a lattice still lights the scene correctly, but takes more samples.
- Lamps are picked in proportion to their brightness times the area of their box.
- Glass that glows (`alpha` below 0.99) and objects with no finite bounds still glow and light the scene, but only through random bounces, so they are noisier.
- Metals and the coat of a coated surface pick up a lamp's light through their own reflections, as before.
- `render_mode = "low"` shows lamps glowing, but they don't light their neighbours there.

`Examples/Features/example_lamps.py` lights a gyroid block and a glazed ball with a lamp and a strip light alone.

## Coloured and cloudy glass

A glass object's `color` is applied once by default, as light leaves it, so a thin part and a thick one look the same. `set_medium` fills the object with a medium instead, and returns the object:

```python
from fluidform import Sphere, Box

# Resin: deeper in colour the thicker it is (absorbs to `color` every 6 mm)
part = Box(center=(0, 5, 0), bounds=(4, 4, 4), color=(0.95, 0.55, 0.15), alpha=0.3, ior=1.5)
part.set_medium(attenuation_distance=6.0)

# Opal: light scatters inside it
opal = Sphere(center=(10, 5, 0), radius=5, color=(0.85, 0.92, 0.98), alpha=0.1, ior=1.45)
opal.set_medium(attenuation_distance=25.0, scatter=0.8, anisotropy=0.2)
```

| Argument | Meaning |
|---|---|
| `attenuation_distance` | mm after which the light left is `color`. `None` or `0`: no absorption along the way. |
| `scatter` | Scatterings per mm. `0.05` is a light haze through a 20 mm part; `1` is milky. |
| `anisotropy` | `-0.99` to `0.99`, the Henyey-Greenstein `g`: `0` scatters every way, `0.7` mostly onward. |
| `color` | Sets `material.color` too, when given. |

`set_medium` makes an opaque object glass (`alpha` 0.5). Scattered light is lit by the scene's lights and sun (each light's shadow ray leaves the object along a straight line, without bending at its surface) and by the sky. The [path tracer](Rendering-Modes.md) (`render_mode = "full"`) renders media; in `"low"` mode glass is drawn opaque. Media are saved in [scene files](Scene-Files.md). Media that overlap are not mixed: a ray is in the medium of the last glass object with a medium that it went into, and leaving any glass object with a medium leaves it. Plain glass (no medium) inside a medium doesn't change it. Objects inside glass (a core in a glass block) are not yet drawn reliably: a ray inside glass can step past the near side of an object within it.

Scattered light is lit along a straight line out of the medium's own object, so an opaque object inside the medium doesn't shade the medium around it (its shadow starts where the light leaves the glass). Scattering has its own bounce budget, apart from `rt_max_bounces`: up to 64 scatterings per path. A path that runs out of bounces while still inside a medium adds nothing, so very few bounces read slightly dark rather than too bright.

`Examples/Features/example_glass_media.py` shows tinted glass, absorbing resin, opal and smoky quartz side by side.

## Presets: `MaterialsLibrary`

`MaterialsLibrary()` takes no arguments. Each preset is a property that returns a new `Material` every time it is read, so editing the material of one object never affects another.

There are 19 presets.

**Glass**

| Preset | `color` | `alpha` | `roughness` | `ior` |
|---|---|---|---|---|
| `clear_glass` | `(0.95, 0.95, 0.95)` | 0.1 | 0.0 | 1.5 |
| `red_glass` | `(0.8, 0.05, 0.05)` | 0.3 | 0.0 | 1.5 |
| `orange_glass` | `(0.9, 0.5, 0.1)` | 0.3 | 0.0 | 1.5 |
| `yellow_glass` | `(0.9, 0.9, 0.1)` | 0.4 | 0.0 | 1.5 |
| `green_glass` | `(0.1, 0.8, 0.2)` | 0.3 | 0.0 | 1.5 |
| `cyan_glass` | `(0.1, 0.9, 0.95)` | 0.3 | 0.02 | 1.33 |
| `blue_glass` | `(0.1, 0.2, 0.9)` | 0.3 | 0.05 | 1.5 |
| `purple_glass` | `(0.6, 0.1, 0.8)` | 0.3 | 0.0 | 1.5 |
| `vapor` | `(0.9, 0.95, 1.0)` | 0.05 | 0.5 | 1.01 |

**Metal**

| Preset | `color` | `metallic` | `roughness` |
|---|---|---|---|
| `aluminum` | `(0.8, 0.82, 0.85)` | 1.0 | 0.28 |
| `printed_aluminum` | `(0.28, 0.285, 0.29)` | 1.0 | 0.75 |
| `stainless_steel` | `(0.75, 0.75, 0.75)` | 1.0 | 0.22 |
| `platinum` | `(0.85, 0.85, 0.88)` | 1.0 | 0.12 |
| `gold` | `(1.0, 0.78, 0.34)` | 1.0 | 0.22 |
| `copper` | `(0.78, 0.50, 0.36)` | 1.0 | 0.55 |
| `bronze` | `(0.72, 0.48, 0.22)` | 1.0 | 0.50 |
| `black_anodized` | `(0.05, 0.05, 0.05)` | 0.9 | 0.35 |

**Opaque non-metal**

| Preset | `color` | `roughness` |
|---|---|---|
| `matte_white` | `(0.9, 0.9, 0.9)` | 1.0 |
| `default_grey` | `(0.7, 0.7, 0.7)` | 0.0 |

The opaque presets have `alpha=1.0` and `ior=1.45`. Fields not listed are zero.

The spelling is American for `aluminum`, `printed_aluminum`, `black_anodized` and `default_grey`.

To list the presets from code:

```python
from fluidform import MaterialsLibrary

mat = MaterialsLibrary()
names = [n for n in dir(mat) if not n.startswith("_")]
print(len(names))            # 19
for name in names:
    m = getattr(mat, name)
    print(f"{name:18s} color={m.color.to_list()} alpha={m.alpha} metallic={m.metallic} roughness={m.roughness}")
```

## A material that varies over a part

Override `get_material(p)` in a subclass of a library shape to give each point of the surface its own material. The method receives an `(N, 3)` NumPy array of world points. It returns one `Material` whose fields are either single values or arrays with one entry per point: shape `(N,)` for numbers and `(N, 3)` for `color` and `radiance`.

```python
import numpy as np

from fluidform import Box, Camera, Material, Scene

class StripedBox(Box):
    """A box with stripes 2 units wide along X."""

    def get_material(self, p):
        stripe = (np.floor(p[:, 0] / 2.0) % 2 == 0)[:, None]
        color = np.where(stripe, (0.9, 0.2, 0.1), (0.95, 0.95, 0.9))
        return Material(color=color, alpha=1.0, roughness=0.4, ior=1.45)

box = StripedBox(center=(0, 3, 0), bounds=(8, 3, 3))
scene = Scene(name="Striped box", camera=Camera(pos=(10, 12, 20), target=(0, 3, 0)), objects=[box])
scene.start()
```

The subclass must not replace the shape itself, only `get_material`.

## Editing materials in the window

Create the scene with `material_selection=True`. Then `Ctrl`+click an object in the window to select it, and edit its material in the controls panel. See [Controls Panel](Controls-Panel.md).

## Related

- `surface_roughen()` adds geometric texture to a surface. With a glass material it gives a frosted look. See [Boolean CSG and Transforms](Boolean-CSG-and-Transforms.md).
- [Rendering Modes](Rendering-Modes.md) covers lighting, themes and HDRI environments.
- `Examples/Basic/example_materials.py` shows the presets in one scene.
