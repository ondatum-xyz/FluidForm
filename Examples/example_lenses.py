"""
Optical Lenses — CSG Boolean Operations
========================================
Showcases SDF boolean operations (intersection, subtraction) by constructing
realistic optical lens profiles entirely from sphere primitives.

Lens types demonstrated:
  Biconvex      — intersection of two spheres (converging)
  Biconcave     — box minus two spheres (diverging)
  Plano-convex  — one flat face, one curved (single sphere intersection)
  Meniscus      — convex front / concave rear (two offset spheres)

All lenses use clear glass (IOR 1.52, roughness 0.0). Switch to Ray Trace
mode to see physically correct refraction paths through each lens type.

Run:
    python Examples/example_lenses.py
"""

import taichi as ti

from fluidform.Primitives import Sphere, Box, Cylinder
from fluidform.SceneRenderer import Scene, BuildVolume
from fluidform.Assets.Library import MaterialsLibrary

mat_lib = MaterialsLibrary()
glass_mat = mat_lib.clear_glass
glass_mat.roughness = 0.0 # Make it perfectly smooth for clear refraction

# --- 1. Biconvex Lens ---
# Created by the intersection of two spheres.
convex_center = ti.Vector([-30.0, 10.0, 0.0])
sphere1 = Sphere(center=convex_center + ti.Vector([0.0, 0.0, -8.0]), radius=15.0)
sphere2 = Sphere(center=convex_center + ti.Vector([0.0, 0.0, 8.0]), radius=15.0)

convex_lens = sphere1.intersection(sphere2)
convex_lens.material = glass_mat

# --- 2. Biconcave Lens ---
# Created by subtracting two spheres from a cylinder.
concave_center = ti.Vector([0.0, 10.0, 0.0])
# Rotate cylinder 90 deg around X to align with Z-axis (Optical Axis)
# Quaternion (x,y,z,w) for 90 deg X: (sin(45), 0, 0, cos(45)) -> (0.707, 0.0, 0.0, 0.707)
lens_body = Cylinder(radius=8.0, height=10.0, center=concave_center, orientation=ti.Vector([0.707, 0.0, 0.0, 0.707]))

# Spheres to cut out the concave shape
# Offset must be > radius to leave material in the center (16 - 15 = 1.0 gap per side)
cutter1 = Sphere(center=concave_center + ti.Vector([0.0, 0.0, -16.0]), radius=15.0)
cutter2 = Sphere(center=concave_center + ti.Vector([0.0, 0.0, 16.0]), radius=15.0)

concave_lens = lens_body.subtraction(cutter1).subtraction(cutter2)
concave_lens.material = glass_mat

# --- 3. Plano-Convex Lens ---
# Created by intersecting a sphere with a box (plane).
plano_center = ti.Vector([30.0, 10.0, 0.0])
sphere_plano = Sphere(center=plano_center + ti.Vector([0.0, 0.0, -5.0]), radius=15.0)
plane_cutter = Box(center=plano_center + ti.Vector([0.0, 0.0, 7.5]), bounds=ti.Vector([10.0, 10.0, 7.5]))

plano_convex_lens = sphere_plano.intersection(plane_cutter)
plano_convex_lens.material = glass_mat

# --- 4. Background Sphere ---
# A red sphere placed behind the lenses to demonstrate refraction.
bg_sphere = Sphere(center=ti.Vector([0.0, 10.0, -40.0]), radius=10.0)
bg_sphere.material = mat_lib.default_grey
bg_sphere.material.color = ti.Vector([0.9, 0.1, 0.1]) # Bright Red
bg_sphere.material.roughness = 0.2

# --- Setup Scene ---
bv = BuildVolume(center=[0.0, 10.0, 0.0], size=[100.0, 75.0, 75.0])

renderer = Scene(
    name="Glass Lenses Showcase",
    res=(1280, 720),
    build_volume=bv,
    show_controls=True,
    objects=[convex_lens, concave_lens, plano_convex_lens, bg_sphere],
    theme="Classic"
)

# Boilerplate for the execution loop
# --- Setup ---
is_compiled = False

while renderer.window.running:
    if not is_compiled:
        renderer.precompile()
        is_compiled = True
    else:
        # 3. Normal high-speed rendering
        renderer.camera.update(renderer.window, renderer.handle_input)
        renderer.render()
        renderer.show()
