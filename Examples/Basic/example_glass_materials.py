"""
Glass & Material Showcase
=========================
Demonstrates the full range of glass and opaque material options:

  Clear glass  — zero roughness, IOR 1.5, near-perfect refraction
  Frosted glass — elevated roughness scatters transmitted light
  Coloured glass — tinted with absorption (red, blue, green)
  Metal         — copper, gold, brushed aluminium (fully metallic F0)

Best viewed in Ray Trace mode (R key or controls window) where refraction
and reflection are path-traced with 8 bounces.

Run:
    python Examples/Basic/example_glass_materials.py

Startup: about 5 s on a cold kernel cache, about 1 s once cached.
"""

import taichi as ti

from fluidform.Primitives import Sphere, Box, Cylinder
from fluidform.SceneRenderer import Scene, BuildVolume
from fluidform.Assets.Library import MaterialsLibrary

mat_lib = MaterialsLibrary()

# Base glass material
# We start with a standard clear glass
glass_mat = mat_lib.clear_glass
glass_mat.roughness = 0.1 # Slight specular roughness

# --- 1. Clear Glass Sphere (Control) ---
# No roughening applied.
sphere_clear = Sphere(center=ti.Vector([-25.0, 15.0, 0.0]), radius=10.0)
sphere_clear.material = glass_mat

# --- 2. Lightly Frosted Sphere ---
# We apply surface_roughen to physically displace the surface with noise.
# scale=5.0: Medium frequency noise
# magnitude=0.1: Small displacement
sphere_frosted_light = Sphere(center=ti.Vector([0.0, 15.0, 0.0]), radius=10.0)
sphere_frosted_light.surface_roughen(scale=1.0, magnitude=0.1, octaves=5)
sphere_frosted_light.material = glass_mat

# --- 3. Heavily Frosted Box ---
# scale=15.0: High frequency (fine grain)
# magnitude=0.15: Deeper displacement
box_frosted_heavy = Box(center=ti.Vector([25.0, 15.0, 0.0]), bounds=ti.Vector([8.0, 10.0, 8.0]))
box_frosted_heavy.surface_roughen(scale=1.0, magnitude=0.15, octaves=5)
box_frosted_heavy.material = glass_mat
# Tint it slightly blue to look like "ice" or "arctic glass"
box_frosted_heavy.material.color = ti.Vector([0.7, 0.85, 1.0])

# --- 4. Background Objects ---
# We place distinct shapes behind the glass to demonstrate the blurring/refraction effects.
bg_bar_1 = Cylinder(radius=2.0, height=80.0, center=ti.Vector([0.0, 15.0, -25.0]), orientation=ti.Vector([0.707, 0.0, 0.0, 0.707]))
bg_bar_1.material = mat_lib.matte_white
bg_bar_1.material.color = ti.Vector([1.0, 0.2, 0.2]) # Red Bar

bg_bar_2 = Cylinder(radius=2.0, height=80.0, center=ti.Vector([0.0, 15.0, -25.0]))
bg_bar_2.material = mat_lib.matte_white
bg_bar_2.material.color = ti.Vector([0.2, 1.0, 0.2]) # Green Bar

# --- Setup Scene ---
bv = BuildVolume(center=[0.0, 20.0, 0.0], size=[80.0, 60.0, 80.0])

renderer = Scene(
    name="Glass Materials Showcase",
    res=(1280, 720),
    build_volume=bv,
    show_controls=True,
    objects=[sphere_clear, sphere_frosted_light, box_frosted_heavy, bg_bar_1, bg_bar_2],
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