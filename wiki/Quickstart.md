# Quickstart

## The five pieces of every scene

1. **Geometry** — one or more `GeometryObject` subclasses (a `Box`, a `Gyroid`, an imported mesh, …).
2. **Materials** — assign a `Material` (or a preset from `MaterialsLibrary`) to `obj.material`.
3. **A `BuildVolume`** (optional) — the printable/visible bounding chamber.
4. **A `Camera`** (optional — `Scene` creates a default one if you don't pass one).
5. **A `Scene`** — holds everything and drives the render loop.

## Minimal example

```python
import taichi as ti
from fluidform.primitives import Box
from fluidform.infills import Gyroid
from fluidform.scene_renderer import Scene, BuildVolume
from fluidform.assets.library import MaterialsLibrary

mat = MaterialsLibrary()

box    = Box(center=ti.Vector([0, 25, 0]), bounds=ti.Vector([20, 20, 20]))
gyroid = Gyroid(period=10.0, thickness=0.8, lattice_type='skeletal')
part   = box.intersection(gyroid)      # CSG: keep only where both overlap
part.material = mat.copper

bv = BuildVolume(center=[0, 25, 0], size=[60, 60, 60])
scene = Scene(name="Hello FluidForm", res=(1280, 720),
              build_volume=bv, show_controls=True, objects=[part])
scene.start()
```

`Scene.start()` is a convenience loop: it calls `precompile()` once (warms the GPU kernels behind a loading screen), then repeatedly calls `camera.update()` → `render()` → `show()` until the window closes.

## The manual loop (what `start()` does)

Useful if you want to hook in your own per-frame logic (animating a parameter, for example — see `Examples/Features/example_lens_refraction.py`, which moves a lens by mutating its attributes and calling `scene.sync_objects_to_gpu()`):

```python
is_compiled = False
while scene.window.running:
    if not is_compiled:
        scene.precompile()
        is_compiled = True
    else:
        scene.camera.update(scene.window, scene.handle_input)
        scene.render()
        scene.show()
```

## Next steps

- Add more shapes and combine them — see [Boolean CSG & Transforms](Boolean-CSG-and-Transforms).
- Swap the Gyroid for another TPMS surface — see [Infills & Lattices](Infills-and-Lattices).
- Pick from 18 built-in materials or build your own — see [Materials](Materials).
- Turn on the built-in UI panel (`show_controls=True`, already on above) — see [Controls Panel](Controls-Panel).
- Import your own STL instead of a primitive — see [Mesh Import & Export](Mesh-Import-and-Export).
- Browse 20+ ready-made scenes — see [Examples](Examples).
