"""
ShapeKernel — Base Pipe Showcase
==================================
FluidForm equivalent of Ex_BasePipeShowCase.cs

Four pipe/tube variants:
  1. Basic Pipe (hollow cylinder shell)
  2. Pipe with orientation — tilted 45° around Z axis
  3. Helix — helical tube (spring/coil), approximates a spline-path pipe
  4. Pipe with smooth-union cap — pipe body joined to a domed end-cap

Run:
    python Examples/ShapeKernel/example_pipe.py
"""

import taichi as ti
import math

from fluidform.Primitives import Pipe, Helix, Sphere, Capsule
from fluidform.SceneRenderer import Scene, BuildVolume, Camera
from fluidform.Assets.Library import MaterialsLibrary

mat = MaterialsLibrary()

# 1. Basic upright pipe
pipe_1 = Pipe(
    center=ti.Vector([-30.0, 6.0, 0.0]),
    height=12.0,
    radius=4.0,
    thickness=0.8,
)
pipe_1.material = mat.stainless_steel

# 2. Tilted pipe — 45° rotation around Z axis
# Quaternion for 45° around Z: [0, 0, sin(22.5°), cos(22.5°)]
rot_z45 = ti.Vector([0.0, 0.0, math.sin(math.radians(22.5)), math.cos(math.radians(22.5))])
pipe_2 = Pipe(
    center=ti.Vector([-10.0, 6.0, 0.0]),
    height=12.0,
    radius=4.0,
    thickness=0.8,
    orientation=rot_z45,
)
pipe_2.material = mat.copper

# 3. Helix — helical tube, approximates ShapeKernel's spline-path pipe
helix = Helix(
    center=ti.Vector([10.0, 6.0, 0.0]),
    radius=3.5,
    height=12.0,
    pitch=3.0,
    thickness=0.6,
)
helix.material = mat.gold

# 4. Pipe with domed end-cap: Pipe union Sphere (smooth blend)
pos_4 = ti.Vector([30.0, 6.0, 0.0])
pipe_body = Pipe(center=pos_4, height=10.0, radius=4.0, thickness=0.8)
dome = Sphere(center=pos_4 + ti.Vector([0.0, 5.0, 0.0]), radius=4.0)
pipe_domed = pipe_body.union(dome, k=1.5)
pipe_domed.material = mat.aluminum

bv = BuildVolume(center=[0.0, 7.0, 0.0], size=[80.0, 25.0, 20.0], shape='box')
camera = Camera(pos=(0, 22, 60), target=(0, 6, 0))

scene = Scene(
    name="ShapeKernel — Pipe",
    res=(1280, 720),
    build_volume=bv,
    camera=camera,
    show_controls=True,
    objects=[pipe_1, pipe_2, helix, pipe_domed],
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
