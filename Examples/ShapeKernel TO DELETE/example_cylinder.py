"""
ShapeKernel — Base Cylinder Showcase
======================================
FluidForm equivalent of Ex_BaseCylinderShowcase.cs

Four cylinder variants:
  1. Basic cylinder
  2. RoundedCylinder — edge rounding approximates ShapeKernel's radius modulation
  3. Hollow cylinder — cylinder subtracted from cylinder (annular cross-section)
  4. Capsule — cylinder with hemispherical end caps

Run:
    python Examples/ShapeKernel/example_cylinder.py
"""

import taichi as ti

from fluidform.Primitives import Cylinder, RoundedCylinder, Capsule
from fluidform.SceneRenderer import Scene, BuildVolume, Camera
from fluidform.Assets.Library import MaterialsLibrary

mat = MaterialsLibrary()

# 1. Basic cylinder
cyl_1 = Cylinder(radius=4.0, height=12.0, center=ti.Vector([-30.0, 6.0, 0.0]))
cyl_1.material = mat.stainless_steel

# 2. Rounded cylinder (radius=corner rounding)
cyl_2 = RoundedCylinder(
    radius=4.0, rounding=1.0, height=12.0,
    center=ti.Vector([-10.0, 6.0, 0.0])
)
cyl_2.material = mat.copper

# 3. Hollow cylinder: outer shell minus inner bore
pos_3 = ti.Vector([10.0, 6.0, 0.0])
outer = Cylinder(radius=4.5, height=12.0, center=pos_3)
inner = Cylinder(radius=3.0, height=14.0, center=pos_3)  # taller to ensure clean cut
hollow = outer.subtraction(inner)
hollow.material = mat.gold

# 4. Capsule (cylinder + hemispherical caps)
capsule = Capsule(height=10.0, radius=3.5, center=ti.Vector([30.0, 6.0, 0.0]))
capsule.material = mat.aluminum

bv = BuildVolume(center=[0.0, 7.0, 0.0], size=[80.0, 25.0, 20.0], shape='box')
camera = Camera(pos=(0, 22, 60), target=(0, 6, 0))

scene = Scene(
    name="ShapeKernel — Cylinder",
    res=(1280, 720),
    build_volume=bv,
    camera=camera,
    show_controls=True,
    objects=[cyl_1, cyl_2, hollow, capsule],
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
