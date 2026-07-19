"""
ShapeKernel — Base Lens Showcase
==================================
FluidForm equivalent of Ex_BaseLensShowCase.cs

Four lens/surface variants:
  1. Vesica piscis — exact lens from two overlapping spheres (built-in primitive)
  2. Biconvex lens — sphere CSG intersection, wider aspect
  3. CutSphere — sphere with flat base (plano-convex profile)
  4. CutHollowSphere — thin bowl / shell (concave lens profile)

Note: ShapeKernel's BaseLens uses explicit analytic surface functions.
FluidForm achieves the same shapes via SDF boolean operations.

Best viewed in Ray Trace mode (glass refraction).

Run:
    python Examples/ShapeKernel/example_lens.py
"""

import taichi as ti

from fluidform.Primitives import Sphere, CutSphere, CutHollowSphere
from fluidform.SceneRenderer import Scene, BuildVolume, Camera
from fluidform.Assets.Library import MaterialsLibrary

mat = MaterialsLibrary()

# 1. Vesica piscis — lens shape from two sphere SDFs
#    r = sphere radius, d = half-distance between sphere centres
#    Using sphere intersection manually (Vesica primitive: r=6, d=3 → ~thin lens)
pos_1 = ti.Vector([-30.0, 5.0, 0.0])
sphere_a = Sphere(center=pos_1 + ti.Vector([0.0, 0.0, -3.0]), radius=6.0)
sphere_b = Sphere(center=pos_1 + ti.Vector([0.0, 0.0,  3.0]), radius=6.0)
lens_1 = sphere_a.intersection(sphere_b)
lens_1.material = mat.clear_glass

# 2. Biconvex lens (wider): tighter overlap, larger radius
pos_2 = ti.Vector([-10.0, 5.0, 0.0])
sphere_c = Sphere(center=pos_2 + ti.Vector([0.0, 0.0, -1.5]), radius=8.0)
sphere_d = Sphere(center=pos_2 + ti.Vector([0.0, 0.0,  1.5]), radius=8.0)
lens_2 = sphere_c.intersection(sphere_d)
lens_2.material = mat.cyan_glass

# 3. Plano-convex lens — CutSphere (flat bottom, spherical top)
cut_sphere = CutSphere(
    center=ti.Vector([10.0, 5.0, 0.0]),
    radius=6.0,
    cut_height=2.0,       # height of the flat-base cut from the bottom
)
cut_sphere.material = mat.blue_glass

# 4. CutHollowSphere — thin bowl / concave shell
bowl = CutHollowSphere(
    center=ti.Vector([30.0, 5.0, 0.0]),
    radius=6.0,
    cut_height=1.0,
    thickness=0.5,
)
bowl.material = mat.orange_glass

bv = BuildVolume(center=[0.0, 5.0, 0.0], size=[80.0, 20.0, 20.0], shape='box')
camera = Camera(pos=(0, 18, 55), target=(0, 5, 0))

scene = Scene(
    name="ShapeKernel — Lens",
    res=(1280, 720),
    build_volume=bv,
    camera=camera,
    show_controls=True,
    objects=[lens_1, lens_2, cut_sphere, bowl],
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
