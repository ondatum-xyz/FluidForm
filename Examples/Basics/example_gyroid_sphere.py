"""
ShapeKernel — Implicit Gyroid Sphere
======================================
FluidForm equivalent of Ex_ImplicitGyroidSphere.cs

A sphere intersected with a Gyroid TPMS — the canonical implicit AM showcase.
The Gyroid creates a network of interconnected channels through the sphere volume.

Three variations exploring period, thickness, and coordinate mapping:
  1. Skeletal Gyroid in sphere (Cartesian) — thickened strut network
  2. Sheet Gyroid in sphere — thin-walled labyrinthine channels
  3. Polar Gyroid in sphere — Gyroid periods follow spherical coordinates
     (concentric shells of varying density; onion-like cross-section)

This example is a direct functional equivalent of Ex_ImplicitGyroidSphere.cs —
sphere-gyroid intersection is a native FluidForm operation.

Best viewed in Ray Trace mode with a glass-like material.

Run:
    python Examples/ShapeKernel/example_gyroid_sphere.py
"""

import taichi as ti

from fluidform.Primitives import Sphere
from fluidform.Infills import Gyroid
from fluidform.SceneRenderer import Scene, BuildVolume, Camera
from fluidform.Assets.Library import MaterialsLibrary

mat = MaterialsLibrary()

# 1. Skeletal Gyroid — thickened strut network inside sphere
pos_1 = ti.Vector([-25.0, 6.0, 0.0])
sphere_1 = Sphere(center=pos_1, radius=7.0)
gyroid_skel = Gyroid(period=8.0, thickness=1.0, center=pos_1, lattice_type='skeletal')
gyroid_sphere_1 = sphere_1.intersection(gyroid_skel)
gyroid_sphere_1.material = mat.copper

# 2. Sheet Gyroid — thin-walled labyrinthine channels (two interpenetrating volumes)
pos_2 = ti.Vector([0.0, 6.0, 0.0])
sphere_2 = Sphere(center=pos_2, radius=7.0)
gyroid_sheet = Gyroid(period=8.0, thickness=0.4, center=pos_2, lattice_type='sheet')
gyroid_sphere_2 = sphere_2.intersection(gyroid_sheet)
gyroid_sphere_2.material = mat.cyan_glass

# 3. Polar Gyroid — Gyroid mapped to spherical coordinates
#    Period drives the angular/radial frequency → concentric shell-like pattern
pos_3 = ti.Vector([25.0, 6.0, 0.0])
sphere_3 = Sphere(center=pos_3, radius=7.0)
gyroid_polar = Gyroid(period=4.0, thickness=0.8, center=pos_3,
                      lattice_type='skeletal').set_polar()
gyroid_sphere_3 = sphere_3.intersection(gyroid_polar)
gyroid_sphere_3.material = mat.gold

bv = BuildVolume(center=[0.0, 7.0, 0.0], size=[70.0, 22.0, 22.0], shape='box')
camera = Camera(pos=(0, 22, 58), target=(0, 6, 0))

scene = Scene(
    name="ShapeKernel — Gyroid Sphere",
    res=(1280, 720),
    build_volume=bv,
    camera=camera,
    show_controls=True,
    objects=[gyroid_sphere_1, gyroid_sphere_2, gyroid_sphere_3],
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
