"""
Reference Geometry
==================
Construction aids that render alongside real geometry but are not part of
the printed part: Gizmo axis triads, RefPlane datum planes clipped to the
build chamber, and RefLine dimension/construction lines.

Key parameters:
  Gizmo     size / thickness — triad arm length and stroke width
  RefPlane  normal, clip_center / clip_size — plane is trimmed to the chamber
  RefLine   start / end / thickness

Run:
    python Examples/Basic/example_references.py

Startup: seconds — no lattices or baked grids.
"""

import taichi as ti

from fluidform.SceneRenderer import Scene, BuildVolume
from fluidform.Assets.Library import MaterialsLibrary
from fluidform.References import Gizmo, RefPlane, RefLine

# Instantiate Library
mat = MaterialsLibrary()

# Define Build Volume
chamber = BuildVolume(center=[0.0, 50.0, 0.0], size=[100.0, 100.0, 100.0], shape='box')

# Create Reference Objects
gizmo_main = Gizmo(center=ti.Vector([0.0, 0.0, 0.0]), size=8.0, thickness=0.08)
gizmo_float = Gizmo(center=ti.Vector([30.0, 40.0, -20.0]), size=4.0, thickness=0.05)
plane_ground = RefPlane(center=ti.Vector([0.0, 10.0, 0.0]), normal=ti.Vector([0.0, 1.0, 0.0]), thickness=0.02, clip_center=chamber.center_val, clip_size=chamber.size_val)
plane_ground.material = mat.default_grey
plane_angle = RefPlane(center=ti.Vector([0.0, 40.0, 0.0]), normal=ti.Vector([1.0, 1.0, 0.0]), thickness=0.02, clip_center=chamber.center_val, clip_size=chamber.size_val)
plane_angle.material = mat.blue_glass
line_diag = RefLine(start=ti.Vector([0.0, 0.0, 0.0]), end=ti.Vector([30.0, 40.0, -20.0]), thickness=0.15)
line_diag.material = mat.yellow_glass
line_vert = RefLine(start=ti.Vector([-40.0, 0.0, 40.0]), end=ti.Vector([-40.0, 80.0, 40.0]), thickness=0.2)
line_vert.material = mat.red_glass

all_objects = [gizmo_main, gizmo_float, plane_ground, plane_angle, line_diag, line_vert]

# Initialize Scene
renderer = Scene(
    name="Reference Objects Demo",
    res=(1280, 720),
    build_volume=chamber,
    show_controls=True,
    objects=all_objects
)

# Default execution loop
renderer.start()