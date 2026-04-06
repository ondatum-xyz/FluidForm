"""
ShapeKernel — Implicit Gyroid Genus
=====================================
FluidForm equivalent of Ex_ImplicitGyroidGenus.cs

A "genus" shape in topology is a surface with one or more holes — a torus is genus-1.
ShapeKernel intersects an implicit genus shape (defined by a polynomial SDF) with a Gyroid.

FluidForm's exact equivalent: Torus.intersection(Gyroid).
The torus is a genus-1 surface; the Gyroid intersection creates a latticed torus.

Three variations:
  1. Torus with fine Gyroid (skeletal struts, short period)
  2. Torus with coarse Gyroid (skeletal, longer period — fewer struts)
  3. Fat torus with Gyroid sheet mode (creates a thin-walled channelled structure)

Best viewed in Ray Trace mode.

Run:
    python Examples/ShapeKernel/example_gyroid_genus.py
"""

import taichi as ti

from fluidform.Primitives import Torus
from fluidform.Infills import Gyroid
from fluidform.SceneRenderer import Scene, BuildVolume, Camera
from fluidform.Assets.Library import MaterialsLibrary

mat = MaterialsLibrary()

# 1. Fine-period Gyroid skeletal in a slender torus
pos_1 = ti.Vector([-25.0, 5.0, 0.0])
torus_1 = Torus(center=pos_1, tx=6.0, ty=2.0)
gyroid_1 = Gyroid(period=5.0, thickness=0.8, center=pos_1, lattice_type='skeletal')
genus_1 = torus_1.intersection(gyroid_1)
genus_1.material = mat.copper

# 2. Coarse-period Gyroid skeletal — fewer, thicker struts
pos_2 = ti.Vector([0.0, 5.0, 0.0])
torus_2 = Torus(center=pos_2, tx=6.0, ty=2.0)
gyroid_2 = Gyroid(period=9.0, thickness=1.2, center=pos_2, lattice_type='skeletal')
genus_2 = torus_2.intersection(gyroid_2)
genus_2.material = mat.stainless_steel

# 3. Fat torus with Gyroid sheet (thin-walled channels through the torus body)
pos_3 = ti.Vector([25.0, 5.0, 0.0])
torus_3 = Torus(center=pos_3, tx=5.0, ty=3.0)
gyroid_3 = Gyroid(period=6.0, thickness=0.5, center=pos_3, lattice_type='sheet')
genus_3 = torus_3.intersection(gyroid_3)
genus_3.material = mat.gold

bv = BuildVolume(center=[0.0, 6.0, 0.0], size=[70.0, 20.0, 20.0], shape='box')
camera = Camera(pos=(0, 22, 55), target=(0, 5, 0))

scene = Scene(
    name="ShapeKernel — Gyroid Genus",
    res=(1280, 720),
    build_volume=bv,
    camera=camera,
    show_controls=True,
    objects=[genus_1, genus_2, genus_3],
)

is_compiled = False
while scene.window.running:
    if not is_compiled:
        scene.precompile()
        is_compiled = True
    else:
        scene.camera.update(scene.window, scene.handle_input)
        scene.render()
        scene.show()
