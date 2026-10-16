# Materials

## The model

`Material` (`fluidform/geometry_object.py`) is a Taichi struct — GPU-resident, not a plain Python object. Fields:

| Field | Type | Meaning |
|---|---|---|
| `color` | vec3 | Base albedo. For metals (`metallic=1`), this doubles as the Fresnel F0 reflectance color |
| `alpha` | f32 | Opacity. `1.0` = fully opaque, `0.0` = fully transparent. There is no separate "transparency" field — `alpha` is it |
| `metallic` | f32 | `0` = dielectric (plastic/glass-like), `1` = conductor (metal-like specular response) |
| `roughness` | f32 | Microfacet roughness — `0` mirror-sharp, `1` fully diffuse-looking specular |
| `ior` | f32 | Index of refraction, used when `alpha < 1` (glass) to bend rays through the surface |
| `diffusivity` | f32 | Weight of the Lambertian (diffuse) lighting term |
| `emissivity` | f32 | Self-illumination weight |
| `radiance` | vec3 | Emitted color, used when `emissivity > 0` |

`GeometryObject.__init__` accepts all of these as kwargs with defaults `color=(0.7,0.7,0.7), alpha=1.0, metallic=0.0, roughness=0.5, ior=1.45, diffusivity=1.0, emissivity=0.0, radiance=(0,0,0)` — so the common path is setting them at construction time:

```python
Box(center=..., bounds=..., color=(0.8, 0.1, 0.1), alpha=0.3, ior=1.5, roughness=0.05)
```

or after the fact:

```python
obj.material = mat.copper
```

## Built-in presets — `MaterialsLibrary`

```python
from fluidform.assets.library import MaterialsLibrary
mat = MaterialsLibrary()
obj.material = mat.copper
```

No-arg constructor; each preset is a Python `@property` that returns a fresh `Material`, so mutating one instance never affects another object using the "same" preset. The full list (18 presets):

**Glass** — `red_glass`, `cyan_glass`, `green_glass`, `blue_glass`, `yellow_glass`, `purple_glass`, `orange_glass`, `clear_glass`

**Metal** — `copper`, `stainless_steel`, `platinum`, `black_anodized`, `gold`, `aluminum`, `bronze`

**Other** — `matte_white`, `default_grey`, `vapor`

> Only these 18 attribute names exist on `MaterialsLibrary`. Names like `stainless_316` or `Inconel_625` that occasionally appear in docstring examples elsewhere in the codebase are illustrative, not real presets — check `fluidform/assets/library.py` directly if you're unsure.

## Live editing

If a `Scene` is constructed with `material_selection=True`, Ctrl+Click any object in the viewport to select it, then use the **Material** tab in the controls panel to edit color/alpha/metallic/roughness/IOR/diffusivity/emissivity/radiance live and see the result immediately — see [Controls Panel](Controls-Panel).

## Texturing without textures

`obj.surface_roughen(scale=1.0, magnitude=0.1, octaves=4)` (see [Boolean CSG & Transforms](Boolean-CSG-and-Transforms)) procedurally displaces the surface with fractal noise — combined with a glass material and a slight color tint, this is how frosted/etched/iced glass looks are produced without any texture maps (`Examples/Basic/example_noise.py` shows the roughen settings; `Examples/Basic/example_materials.py` the glass presets).

## Rendering fidelity note

Glass (`alpha < 1`) and reflections read most accurately in **Ray Trace** mode, which path-traces refraction/reflection with multiple bounces, rather than the faster raster mode — see [Rendering Modes](Rendering-Modes).
