"""
ShapeKernel — Mesh Transform Showcase
=======================================
FluidForm equivalent of Ex_MeshTrafoShowCase.cs

ShapeKernel's MeshTrafo demonstrates mirroring and rotation of voxel meshes.
FluidForm applies transforms to MeshObject via quaternion orientation, and
supports CSG union of mesh SDFs with primitive SDFs.

Two transformed variants of the same mesh:
  1. Original mesh (reference)
  2. Mesh rotated 90° around Y axis via orientation quaternion
  3. Mesh union with a Sphere primitive (boolean add-on)

SETUP: Place any STL file at Examples/ShapeKernel/assets/model.stl

Run:
    python Examples/ShapeKernel/example_mesh_transform.py
"""

import os
import math
import taichi as ti

from fluidform.MeshObject import MeshObject
from fluidform.Primitives import Sphere
from fluidform.SceneRenderer import Scene, BuildVolume, Camera
from fluidform.Assets.Library import MaterialsLibrary

MESH_PATH = os.path.join(os.path.dirname(__file__), "assets", "model.stl")

if not os.path.exists(MESH_PATH):
    raise FileNotFoundError(
        f"Mesh file not found: {MESH_PATH}\n"
        "See example_mesh_painter.py for export instructions."
    )

mat = MaterialsLibrary()

# 1. Original mesh
mesh_1 = MeshObject(path=MESH_PATH, center=ti.Vector([-20.0, 0.0, 0.0]), grid_res=64)
mesh_1.material = mat.stainless_steel

# 2. Rotated 90° around Y axis
# Quaternion for 90° Y rotation: [0, sin(45°), 0, cos(45°)]
rot_y90 = ti.Vector([0.0, math.sin(math.radians(45)), 0.0, math.cos(math.radians(45))])
mesh_2 = MeshObject(
    path=MESH_PATH,
    center=ti.Vector([0.0, 0.0, 0.0]),
    grid_res=64,
    orientation=rot_y90,
)
mesh_2.material = mat.copper

# 3. Mesh + Sphere union (smooth blend, k=2)
mesh_3 = MeshObject(path=MESH_PATH, center=ti.Vector([20.0, 0.0, 0.0]), grid_res=64)
sphere_addon = Sphere(center=ti.Vector([20.0, 8.0, 0.0]), radius=4.0)
mesh_3 = mesh_3.union(sphere_addon, k=2.0)
mesh_3.material = mat.gold

bv = BuildVolume(center=[0.0, 8.0, 0.0], size=[55.0, 30.0, 25.0], shape='box')
camera = Camera(pos=(0, 22, 55), target=(0, 8, 0))

scene = Scene(
    name="ShapeKernel — Mesh Transform",
    res=(1280, 720),
    build_volume=bv,
    camera=camera,
    show_controls=True,
    objects=[mesh_1, mesh_2, mesh_3],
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
