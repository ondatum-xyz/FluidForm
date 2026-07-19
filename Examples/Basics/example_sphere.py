"""
ShapeKernel — Base Sphere Showcase
=====================================
FluidForm equivalent of Ex_BaseSphereShowCase.cs

ShapeKernel's BaseSphere modulates radius as a function of spherical coordinates (θ, φ).
FluidForm offers a family of sphere-derived primitives and noise-based surface modulation.

Four sphere variants:
  1. Basic sphere
  2. Surface-roughened sphere (noise modulation — approximates theta/phi radius variation)
  3. CutSphere — sphere with a flat base (useful for objects sitting on a build plate)
  4. SolidAngle — cone-capped sphere sector (wedge/sector of a sphere)

Run:
    python Examples/ShapeKernel/example_sphere.py
"""

import taichi as ti
import math

from fluidform.Primitives import Sphere, CutSphere, SolidAngle
from fluidform.SceneRenderer import Scene, BuildVolume, Camera
from fluidform.Assets.Library import MaterialsLibrary

mat = MaterialsLibrary()

# 1. Basic sphere
sphere_1 = Sphere(center=ti.Vector([-30.0, 6.0, 0.0]), radius=5.5)
sphere_1.material = mat.stainless_steel

# 2. Noise-modulated sphere (approximates ShapeKernel's theta/phi radius modulation)
sphere_2 = Sphere(center=ti.Vector([-10.0, 6.0, 0.0]), radius=5.0)
sphere_2 = sphere_2.surface_roughen(scale=0.25, magnitude=0.6, octaves=3)
sphere_2.material = mat.copper

# 3. CutSphere — flat-based sphere, sits flush on build plate
#    cut_height = how far from centre the flat plane sits (positive = cuts from bottom)
cut = CutSphere(
    center=ti.Vector([10.0, 4.5, 0.0]),
    radius=5.5,
    cut_height=-1.5,   # flat plane 1.5 units below centre
)
cut.material = mat.gold

# 4. SolidAngle — sphere sector defined by a half-angle cone
#    half_angle in radians: pi/4 = 45° cone → quarter-sphere sector
solid_angle = SolidAngle(
    center=ti.Vector([30.0, 4.0, 0.0]),
    radius=7.0,
    half_angle=math.radians(50),
)
solid_angle.material = mat.platinum

bv = BuildVolume(center=[0.0, 7.0, 0.0], size=[80.0, 22.0, 20.0], shape='box')
camera = Camera(pos=(0, 20, 58), target=(0, 6, 0))

scene = Scene(
    name="ShapeKernel — Sphere",
    res=(1280, 720),
    build_volume=bv,
    camera=camera,
    show_controls=True,
    objects=[sphere_1, sphere_2, cut, solid_angle],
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
