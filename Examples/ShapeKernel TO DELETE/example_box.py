"""
ShapeKernel — Base Box Showcase
================================
FluidForm equivalent of Ex_BaseBoxShowCase.cs

Three Box variations arranged left-to-right:
  1. Basic axis-aligned box
  2. Surface-roughened box (noise modulation — ShapeKernel uses analytic width/depth functions)
  3. Compound box: smooth boolean union of two overlapping boxes (creates a fillet at the join)

Run:
    python Examples/ShapeKernel/example_box.py
"""

import taichi as ti

from fluidform.Primitives import Box
from fluidform.SceneRenderer import Scene, BuildVolume, Camera
from fluidform.Assets.Library import MaterialsLibrary

mat = MaterialsLibrary()

# 1. Basic box
pos_1 = ti.Vector([-20.0, 6.0, 0.0])
box_1 = Box(center=pos_1, bounds=ti.Vector([5.0, 6.0, 5.0]))
box_1.material = mat.stainless_steel

# 2. Noise-modulated box (approximates ShapeKernel's width/depth modulation)
pos_2 = ti.Vector([0.0, 6.0, 0.0])
box_2 = Box(center=pos_2, bounds=ti.Vector([5.0, 6.0, 5.0]))
box_2 = box_2.surface_roughen(scale=0.15, magnitude=0.4, octaves=3)
box_2.material = mat.copper

# 3. Compound box: large base + smaller upright, smooth-blended (k=2.5 fillet)
pos_3a = ti.Vector([20.0, 3.5, 0.0])
pos_3b = ti.Vector([20.0, 10.0, 0.0])
box_3a = Box(center=pos_3a, bounds=ti.Vector([7.0, 3.5, 5.0]))
box_3b = Box(center=pos_3b, bounds=ti.Vector([3.0, 3.0, 3.0]))
box_3 = box_3a.union(box_3b, k=2.5)
box_3.material = mat.gold

bv = BuildVolume(center=[0.0, 7.0, 0.0], size=[60.0, 25.0, 20.0], shape='box')
camera = Camera(pos=(0, 20, 55), target=(0, 6, 0))

scene = Scene(
    name="ShapeKernel — Box",
    res=(1280, 720),
    build_volume=bv,
    camera=camera,
    show_controls=True,
    objects=[box_1, box_2, box_3],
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
