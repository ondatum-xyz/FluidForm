"""
ShapeKernel — Spline / Curved Path Showcase
=============================================
FluidForm equivalent of ExampleSpline.cs

ShapeKernel's ExampleSpline implements a B-spline from control points and sweeps
geometry along the path. FluidForm's `Helix` is a first-class curved-path primitive;
arbitrary swept paths are handled by the `Spline` primitive (variable-radius swept spline).

Three curved-path variants:
  1. Helix (tight coil) — short pitch, 3 full turns (spring)
  2. Helix (loose coil) — long pitch, 1.5 turns (structural coil)
  3. Torus as circular path — a torus is mathematically a tube swept along a circle,
     exactly equivalent to a closed-loop B-spline pipe

Run:
    python Examples/ShapeKernel/example_spline.py
"""

import taichi as ti

from fluidform.Primitives import Helix, Torus, Capsule
from fluidform.SceneRenderer import Scene, BuildVolume, Camera
from fluidform.Assets.Library import MaterialsLibrary

mat = MaterialsLibrary()

# 1. Tight coil — spring (short pitch, multiple turns)
helix_spring = Helix(
    center=ti.Vector([-25.0, 6.0, 0.0]),
    radius=3.5,
    height=12.0,
    pitch=2.0,      # small pitch → many tight turns
    thickness=0.5,
)
helix_spring.material = mat.stainless_steel

# 2. Loose coil — structural helix (long pitch, ~1.5 turns over height)
helix_loose = Helix(
    center=ti.Vector([0.0, 6.0, 0.0]),
    radius=4.0,
    height=12.0,
    pitch=8.0,      # large pitch → gentle, widely-spaced turns
    thickness=0.8,
)
helix_loose.material = mat.copper

# 3. Torus — closed circular path (B-spline loop equivalent)
#    A Torus is exactly a tube of radius ty swept along a circle of radius tx.
torus_path = Torus(
    center=ti.Vector([25.0, 5.0, 0.0]),
    tx=6.0,
    ty=1.2,
)
torus_path.material = mat.gold

bv = BuildVolume(center=[0.0, 7.0, 0.0], size=[70.0, 22.0, 18.0], shape='box')
camera = Camera(pos=(0, 22, 55), target=(0, 6, 0))

scene = Scene(
    name="ShapeKernel — Spline / Curved Paths",
    res=(1280, 720),
    build_volume=bv,
    camera=camera,
    show_controls=True,
    objects=[helix_spring, helix_loose, torus_path],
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
