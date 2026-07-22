"""
Heat Exchanger — TPMS Lattice Core
====================================
Models an additively-manufactured heat exchanger using Lidinoid and Gyroid
TPMS lattices as the internal surface structures.

TPMS lattices are ideal for heat exchangers: they maximise surface area,
distribute flow uniformly, and can be printed without support in metal.
This example shows the geometry design step of that workflow.

Scene layout:
  Centre — Lidinoid skeletal core (copper, high SA/volume ratio)
  Left   — Gyroid sheet section (stainless steel, closed-channel flow path)
  Right  — Solid outer housing cylinder with cutaway

Switch to Ray Trace mode to appreciate the copper specularity.

Run:
    python Examples/Advanced/example_heat_exchanger.py
"""

import taichi as ti

from fluidform.Infills import Lidinoid, Gyroid
from fluidform.Primitives import Box, Cylinder
from fluidform.SceneRenderer import Scene, BuildVolume
from fluidform.Assets.Library import MaterialsLibrary

mat_lib = MaterialsLibrary()

# --- Heat Exchanger Core ---
# We use a Lidinoid lattice because it has excellent surface area properties
# and complex flow paths suitable for heat transfer.

# 1. Define the bounding volume of the core
core_bounds = ti.Vector([15.0, 20.0, 15.0])
core_box = Box(center=ti.Vector([0.0, 20.0, 0.0]), bounds=core_bounds)

# 2. Define the Lattice Structure
# 'skeletal' creates a solid wall separating two domains.
# Thickness 0.5 creates a thin wall.
lattice = Lidinoid(period=8.0, thickness=0.5, center=ti.Vector([0.0, 20.0, 0.0]), lattice_type='skeletal')

# 3. Intersect to confine the lattice to the box
exchanger_core = core_box.intersection(lattice)
exchanger_core.material = mat_lib.copper # Copper is standard for heat exchangers

# --- Housing / Cutaway ---
# Create a housing box with a cutaway corner that reveals the inside.
# The scene format only stores one CSG operation per object (see
# GeometryObject._check_csg_chain_depth), so the interior cavity and the
# corner cutaway can't be two separate subtractions chained together. Instead
# a single cavity box does both jobs at once: it keeps a 1-unit wall on the
# "far" side of each axis (matching the original hollow shell) but is
# oversized on the "near" (+X, +Y, +Z) side so it pokes straight through the
# outer shell there, opening up that corner in one subtraction.
housing_outer = Box(center=ti.Vector([0.0, 20.0, 0.0]), bounds=core_bounds + ti.Vector([1.0, 1.0, 1.0]))

_wall = 1.0
_notch = 6.0  # how far the cavity pokes past the outer shell at the open corner
_outer_bounds = core_bounds + ti.Vector([1.0, 1.0, 1.0])
_outer_min = ti.Vector([0.0, 20.0, 0.0]) - _outer_bounds
_outer_max = ti.Vector([0.0, 20.0, 0.0]) + _outer_bounds
_cavity_min = _outer_min + ti.Vector([_wall, _wall, _wall])
_cavity_max = _outer_max + ti.Vector([_notch, _notch, _notch])
housing_cavity = Box(center=(_cavity_min + _cavity_max) / 2.0, bounds=(_cavity_max - _cavity_min) / 2.0)

housing = housing_outer.subtraction(housing_cavity)
housing.material = mat_lib.stainless_steel

# --- Setup Scene ---
bv = BuildVolume(center=[0.0, 20.0, 0.0], size=[50.0, 60.0, 50.0])

renderer = Scene(
    name="Lidinoid Heat Exchanger",
    res=(1280, 720),
    build_volume=bv,
    show_controls=True,
    objects=[exchanger_core, housing]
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