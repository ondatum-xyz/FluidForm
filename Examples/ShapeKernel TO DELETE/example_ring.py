"""
ShapeKernel — Base Ring Showcase
==================================
FluidForm equivalent of Ex_BaseRingShowCase.cs

ShapeKernel's BaseRing supports phi- and alpha-dependent surface modulation.
FluidForm provides Torus (major/tube radii) and Link (chain-link cross-section).

Four ring variants:
  1. Slender torus — thin tube, large ring (like a bracelet)
  2. Fat torus — thick tube relative to major radius (like a doughnut)
  3. Surface-roughened torus (noise modulation approximates phi-dependent waviness)
  4. Link — chain-link primitive (rectangular cross-section ring)

Run:
    python Examples/ShapeKernel/example_ring.py
"""

import taichi as ti

from fluidform.Primitives import Torus, Link
from fluidform.SceneRenderer import Scene, BuildVolume, Camera
from fluidform.Assets.Library import MaterialsLibrary

mat = MaterialsLibrary()

# 1. Slender torus (bracelet-like)
torus_1 = Torus(
    center=ti.Vector([-30.0, 5.0, 0.0]),
    tx=6.0,   # major radius
    ty=0.8,   # tube radius
)
torus_1.material = mat.gold

# 2. Fat torus (doughnut-like)
torus_2 = Torus(
    center=ti.Vector([-10.0, 5.0, 0.0]),
    tx=5.0,
    ty=2.5,
)
torus_2.material = mat.copper

# 3. Noise-modulated torus (approximates ShapeKernel phi-dependent surface modulation)
torus_3 = Torus(
    center=ti.Vector([10.0, 5.0, 0.0]),
    tx=5.5,
    ty=1.2,
)
torus_3 = torus_3.surface_roughen(scale=0.2, magnitude=0.5, octaves=4)
torus_3.material = mat.bronze

# 4. Link — chain-link (rectangular cross-section ring with rounded corners)
link = Link(
    center=ti.Vector([30.0, 5.0, 0.0]),
    length=4.0,         # half-length of the straight section
    ring_radius=3.0,    # ring radius
    tube_radius=0.8,    # tube cross-section radius
)
link.material = mat.stainless_steel

bv = BuildVolume(center=[0.0, 6.0, 0.0], size=[80.0, 20.0, 20.0], shape='box')
camera = Camera(pos=(0, 20, 55), target=(0, 5, 0))

scene = Scene(
    name="ShapeKernel — Ring",
    res=(1280, 720),
    build_volume=bv,
    camera=camera,
    show_controls=True,
    objects=[torus_1, torus_2, torus_3, link],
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
