"""
ShapeKernel — Over-Offset / Smooth Offset Showcase
====================================================
FluidForm equivalent of Ex_OverOffsetShowCase.cs

ShapeKernel applies voxel-based offset (inflate), fillet, and smoothen operations
to composite box geometries. These are spatial dilations of the voxel field.

FluidForm's SDF-native equivalents:
  - Offset/inflate      → RoundedBox (explicit corner/edge rounding as part of the SDF)
  - Fillet at joints    → smooth union with blend radius k
  - Global smoothing    → surface_roughen with small magnitude, or smooth boolean ops

Four variants demonstrating increasing smoothness:
  1. Sharp union of two boxes (k=0) — reference
  2. Smooth-blended union (k=3) — fillet at the intersection joint
  3. RoundedBox compound — offset/inflation baked into corner rounding
  4. Fully organic blob — nested smooth unions with large k

Run:
    python Examples/ShapeKernel/example_smooth_offset.py
"""

import taichi as ti

from fluidform.Primitives import Box, RoundedBox, Sphere
from fluidform.SceneRenderer import Scene, BuildVolume, Camera
from fluidform.Assets.Library import MaterialsLibrary

mat = MaterialsLibrary()

# 1. Sharp union: two boxes, k=0 (hard crease at junction)
pos_1a = ti.Vector([-30.0, 4.0, 0.0])
pos_1b = ti.Vector([-30.0, 9.0, 0.0])
box_1a = Box(center=pos_1a, bounds=ti.Vector([5.0, 4.0, 3.0]))
box_1b = Box(center=pos_1b, bounds=ti.Vector([3.0, 2.0, 3.0]))
sharp = box_1a.union(box_1b, k=0.0)
sharp.material = mat.stainless_steel

# 2. Smooth-blended union: same geometry, k=3 → rounded fillet at joint
pos_2a = ti.Vector([-10.0, 4.0, 0.0])
pos_2b = ti.Vector([-10.0, 9.0, 0.0])
box_2a = Box(center=pos_2a, bounds=ti.Vector([5.0, 4.0, 3.0]))
box_2b = Box(center=pos_2b, bounds=ti.Vector([3.0, 2.0, 3.0]))
blended = box_2a.union(box_2b, k=3.0)
blended.material = mat.copper

# 3. RoundedBox compound: explicit corner/edge rounding (offset-equivalent)
pos_3a = ti.Vector([10.0, 4.0, 0.0])
pos_3b = ti.Vector([10.0, 9.5, 0.0])
rbox_3a = RoundedBox(center=pos_3a, bounds=ti.Vector([5.0, 4.0, 3.0]), radius=1.2)
rbox_3b = RoundedBox(center=pos_3b, bounds=ti.Vector([3.0, 2.5, 3.0]), radius=1.0)
rounded = rbox_3a.union(rbox_3b, k=2.0)
rounded.material = mat.gold

# 4. Organic blob: three primitives with large smooth union (k=5)
pos_4 = ti.Vector([30.0, 5.0, 0.0])
blob_a = Sphere(center=pos_4, radius=4.5)
blob_b = Sphere(center=pos_4 + ti.Vector([3.0, 4.0, 0.0]), radius=3.0)
blob_c = Sphere(center=pos_4 + ti.Vector([-3.0, 3.5, 1.0]), radius=2.5)
blob = blob_a.union(blob_b, k=5.0).union(blob_c, k=5.0)
blob.material = mat.bronze

bv = BuildVolume(center=[0.0, 7.0, 0.0], size=[80.0, 22.0, 18.0], shape='box')
camera = Camera(pos=(0, 22, 60), target=(0, 6, 0))

scene = Scene(
    name="ShapeKernel — Smooth Offset",
    res=(1280, 720),
    build_volume=bv,
    camera=camera,
    show_controls=True,
    objects=[sharp, blended, rounded, blob],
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
