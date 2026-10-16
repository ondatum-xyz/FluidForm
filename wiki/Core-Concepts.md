# Core Concepts

Three classes underpin everything in FluidForm: `GeometryObject`, `Material`, and `Scene`.

## `GeometryObject`

Every shape (`fluidform/primitives.py`), lattice (`fluidform/infills.py`), mesh (`MeshObject`), and even the fluid/point-cloud systems subclass `GeometryObject` (`fluidform/geometry_object.py`). It represents one thing: a function from a 3D point to a signed distance — negative inside the surface, positive outside, zero on it. Constructing one sets up:

- `self.position`, `self.orientation` (a quaternion, `xyzw`)
- `self.material` — a `Material` struct (see below)
- `self.bakeable` — whether this object can be baked into the GPU SDF cache grid (`True` for analytic primitives/lattices; `False` for meshes, fluids, point clouds — they're always evaluated live)
- `self.enabled` — toggled by `enable()`/`disable()`, or from the **Object** tab in the controls panel

All primitive/lattice constructors accept `**kwargs` that are forwarded straight into `GeometryObject.__init__`, so you can pass material params (`color`, `alpha`, `metallic`, …) directly at construction time instead of setting `.material` afterward:

```python
Box(center=..., bounds=..., color=(0.8, 0.2, 0.2), roughness=0.1, metallic=1.0)
```

### The one-CSG-op-per-object rule

This is the single most important constraint to understand. The GPU scene buffer (`obj_buffer`) stores each object as one base primitive + one auxiliary operand + one CSG mode — there is no tree of operations, just one op. `union()`, `subtraction()`, and `intersection()` (see [Boolean CSG & Transforms](Boolean-CSG-and-Transforms)) mutate the object in place and return `self`, but calling a **second** CSG op on an object that's already composed — or passing an already-composed object as the *other* operand — raises `ValueError`.

```python
part = box.intersection(gyroid)   # OK
part = part.union(sphere)         # ValueError — box.intersection(gyroid) is already composed
```

If you need three-way logic, restructure the scene so each object carries exactly one op (e.g. split material regions into separate objects rather than one chained CSG tree — `Examples/Basic/example_booleans.py` gives each operation its own object), or use `Sweep`/`Spline`'s own smooth-union-based path blending where applicable.

### Transforms and modifiers

`GeometryObject` also provides `surface_roughen()`, `tile()`, `apply_twist()`/`apply_bend()`/`apply_shear()`, `apply_pattern_linear()`/`apply_pattern_grid()`/`apply_pattern_circular()`, `as_surface()`, and `thicken()` — all covered in [Boolean CSG & Transforms](Boolean-CSG-and-Transforms).

## `Material`

A Taichi struct (`ti.types.struct`), not a plain Python class — it lives on the GPU. Fields:

| Field | Meaning |
|---|---|
| `color` (vec3) | Base albedo |
| `alpha` | Opacity — `1.0` opaque, `0.0` fully transparent (this **is** the transparency channel; there's no separate "transparency" field) |
| `metallic` | 0 = dielectric, 1 = conductor (uses `color` as F0 for Fresnel) |
| `roughness` | Microfacet roughness |
| `ior` | Index of refraction, used for glass (`alpha < 1`) refraction |
| `diffusivity` | Lambertian contribution weight |
| `emissivity` | Self-illumination weight |
| `radiance` (vec3) | Emitted color when `emissivity > 0` |

You rarely construct a `Material` from scratch — either pass material kwargs into a primitive's constructor, or pull a ready-made preset from `MaterialsLibrary` (18 presets: glasses, metals, matte — see [Materials](Materials)).

## `Scene`

`fluidform/scene_renderer.py` — the renderer, owner of the GPU buffers, and the thing whose `objects=[...]` list you populate. Key constructor args:

```python
Scene(name="Implicit Engine", res=(1280, 720), camera=None, build_volume=None,
      theme="Classic", lights=None, background_color=None, use_gradient=False,
      show_controls=False, objects=None, field=None, headless=False,
      rt_enabled=False, material_selection=False, enable_slicing=True)
```

- **`objects`** is a flat Python list. `Scene` sorts subclasses out for you by `isinstance` check — put a `FluidSystem` or `PointCloud` in the same list as your primitives and it's automatically stepped/rendered each frame; no separate "add" call.
- **`material_selection=True`** enables Ctrl+Click object picking in the viewport and adds the **Material** tab to the controls panel, so you can live-edit a picked object's material.
- **`show_controls=True`** turns on the built-in GGUI panel — see [Controls Panel](Controls-Panel).
- **`rt_enabled=True`** starts the scene already in Ray Trace mode — see [Rendering Modes](Rendering-Modes).
- **`headless=True`** skips window/canvas creation entirely (no `ti.ui.Window`) — useful for offscreen rendering or tests; `start()` raises `RuntimeError` if called on a headless scene, since there's no window loop to run.

Per-frame, three methods matter: `precompile()` (call once, warms GPU kernels behind a loading screen), `render(t=0.0, camera=None)` (does the work — rebuilds the BVH/SDF cache if the scene is dirty, steps any fluid systems, ray-marches), and `show()` (blits to the canvas, draws particles/overlays, polls the controls panel, caps FPS, calls `window.show()`). `start()` is just those three in a loop.

`BuildVolume(center, size, shape='box', build_direction=(0,1,0), self_supporting_angle_deg=45.0, layer_height=0.2)` defines the printable/visible chamber (box or cylinder) and clips the slice plane (see [Rendering Modes](Rendering-Modes)) when present.

`Camera(pos=(0,0,5), target=(0,0,0))` wraps Taichi's own camera — see [Camera & Keyboard](Camera-and-Keyboard) for the full input map.
