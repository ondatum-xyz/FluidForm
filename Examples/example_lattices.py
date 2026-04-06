"""
TPMS Lattice Showcase
=====================
Demonstrates all Triply Periodic Minimal Surface (TPMS) infill types in both
skeletal (strut network) and sheet (solid volume) modes:

  Row 1 — Skeletal TPMS  : Gyroid · Schwarz P · Schwarz D
  Row 2 — Sheet TPMS     : Gyroid · Schwarz P · Schwarz D · Grid

Each lattice is intersected with a box or cylinder and given a distinct
material. Switch to Ray Trace mode to see full PBR reflections and refractions.

Run:
    python Examples/example_lattices.py
"""

import taichi as ti

from fluidform.Infills import Gyroid, SchwarzP, SchwarzD, GridLattice
from fluidform.Primitives import Box, Cylinder, Sphere
from fluidform.SceneRenderer import Scene, BuildVolume
from fluidform.Assets.Library import MaterialsLibrary

# Initialize Materials
mat_lib = MaterialsLibrary()

# --- Row 1: Skeletal TPMS (Thickened Struts) ---
# 1. Gyroid Skeletal
pos_1 = ti.Vector([-25.0, 5.0, -20.0])
box_1 = Box(center=pos_1, bounds=ti.Vector([8.0, 8.0, 8.0]))
gyroid_1 = Gyroid(period=10.0, thickness=1.5, center=pos_1, lattice_type='skeletal')
obj_1 = box_1.intersection(gyroid_1)
obj_1.material = mat_lib.copper

# 2. Schwarz P Skeletal
pos_2 = ti.Vector([0.0, 5.0, -20.0])
box_2 = Box(center=pos_2, bounds=ti.Vector([8.0, 8.0, 8.0]))
schwarz_p_1 = SchwarzP(period=10.0, thickness=1.5, center=pos_2, lattice_type='skeletal')
obj_2 = box_2.intersection(schwarz_p_1)
obj_2.material = mat_lib.stainless_steel

# 3. Schwarz D Skeletal
pos_3 = ti.Vector([25.0, 5.0, -20.0])
box_3 = Box(center=pos_3, bounds=ti.Vector([8.0, 8.0, 8.0]))
schwarz_d_1 = SchwarzD(period=10.0, thickness=1.5, center=pos_3, lattice_type='skeletal')
obj_3 = box_3.intersection(schwarz_d_1)
obj_3.material = mat_lib.gold

# --- Row 2: Sheet TPMS (Solid Volumes) & Grid ---
# 4. Gyroid Sheet (Divides space)
pos_4 = ti.Vector([-25.0, 5.0, 5.0])
box_4 = Box(center=pos_4, bounds=ti.Vector([8.0, 8.0, 8.0]))
gyroid_2 = Gyroid(period=12.0, thickness=0.5, center=pos_4, lattice_type='sheet')
obj_4 = box_4.intersection(gyroid_2)
obj_4.material = mat_lib.red_glass

# 5. Grid Lattice (Struts)
pos_5 = ti.Vector([0.0, 5.0, 5.0])
box_5 = Box(center=pos_5, bounds=ti.Vector([8.0, 8.0, 8.0]))
grid_1 = GridLattice(period=5.0, thickness=0.5, center=pos_5)
obj_5 = box_5.intersection(grid_1)
obj_5.material = mat_lib.matte_white

# 6. Schwarz D Sheet
pos_6 = ti.Vector([25.0, 5.0, 5.0])
box_6 = Box(center=pos_6, bounds=ti.Vector([8.0, 8.0, 8.0]))
schwarz_d_2 = SchwarzD(period=12.0, thickness=0.5, center=pos_6, lattice_type='sheet')
obj_6 = box_6.intersection(schwarz_d_2)
obj_6.material = mat_lib.blue_glass

# --- Row 3: Coordinate Warping ---
# 7. Cylindrical Gyroid
pos_7 = ti.Vector([-15.0, 5.0, 30.0])
cyl_container = Cylinder(radius=8.0, height=16.0, center=pos_7)
# Period in cylindrical: x=radius, y=angle, z=height
gyroid_cyl = Gyroid(period=4.0, thickness=1.0, center=pos_7).set_cylindrical()
obj_7 = cyl_container.intersection(gyroid_cyl)
obj_7.material = mat_lib.orange_glass

# 8. Polar (Spherical) Gyroid
pos_8 = ti.Vector([15.0, 5.0, 30.0])
sph_container = Sphere(radius=8.0, center=pos_8)
gyroid_sph = Gyroid(period=3.0, thickness=1.0, center=pos_8).set_polar()
obj_8 = sph_container.intersection(gyroid_sph)
obj_8.material = mat_lib.cyan_glass

# Define Build Volume
bv = BuildVolume(center=[0.0, 20.0, 0.0], size=[80.0, 60.0, 80.0], shape='box')

all_objects = [obj_1, obj_2, obj_3, obj_4, obj_5, obj_6, obj_7, obj_8]

renderer = Scene(
    name="Lattice Showcase", 
    res=(1280, 720), 
    build_volume=bv, 
    show_controls=True,
    objects=all_objects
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