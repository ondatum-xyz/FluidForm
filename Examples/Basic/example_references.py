"""
Reference Objects & Reference Image
===================================
Non-printing guides for locating geometry in space — the CAD "datum" toolkit —
laid out as one small worked example instead of scattered props:

  World origin     Gizmo at (0, 0, 0): the X (red) / Y (green) / Z (blue) frame
  Datum A          RefPlane on the build plate (y = 0), clipped to the chamber
  Located point P  Gizmo at (30, 25, -20) — e.g. a part origin or feature
  Dimension chain  Three RefLines from the world origin to P, one per axis
                   (30 along X, -20 along Z, 25 along Y), each coloured like
                   its axis, so P's coordinates read straight off the scene
  Position vector  Thin yellow RefLine straight from the origin to P
  Datum B          Light blue translucent RefPlane through P (z = -20), a
                   vertical section plane clipped to a patch around P
  Height ruler     Vertical orange RefLine at the back-left corner, 0 to 80,
                   with a small Gizmo marking its base

  Reference image  RefImage — a checkerboard swatch standing at the back-left
                   of the chamber, facing the viewer. It is a real object with a
                   world position and orientation, so it stays put as you
                   orbit (in the style of a drawing pinned behind the part).

  Screen overlay   Scene.import_reference_image(): the same picture pinned to
                   the bottom-left corner of the window instead of to a place
                   in the scene, so it stays put while the view moves. The
                   controls panel's Reference tab pans, zooms and fades it.

Run:
    python Examples/Basic/example_references.py

Startup: about 11 s on a cold kernel cache, about 1 s once cached.
"""

import os

import taichi as ti

from fluidform.scene_renderer import Scene, BuildVolume
from fluidform.geometry_object import Material
from fluidform.assets.library import MaterialsLibrary
from fluidform.references import Gizmo, RefPlane, RefLine, RefImage

mat = MaterialsLibrary()


def solid(r, g, b):
    """Opaque matte colour — thin guide lines read better solid than glassy."""
    return Material(color=ti.Vector([r, g, b]), alpha=1.0, metallic=0.0,
                    roughness=0.6, ior=1.5)


def tinted_glass(r, g, b, alpha=0.12):
    """Very light translucent sheet so planes don't hide what's behind them."""
    return Material(color=ti.Vector([r, g, b]), alpha=alpha, metallic=0.0,
                    roughness=0.0, ior=1.5)

# ── Build volume ────────────────────────────────────────────────────────────
chamber = BuildVolume(center=[0.0, 50.0, 0.0], size=[100.0, 100.0, 100.0], shape='box')

# The located point P and its coordinates, relative to the world origin.
PX, PY, PZ = 30.0, 25.0, -20.0
ORIGIN = ti.Vector([0.0, 0.0, 0.0])
P = ti.Vector([PX, PY, PZ])

# ── World origin ────────────────────────────────────────────────────────────
gizmo_origin = Gizmo(center=ORIGIN, size=18.0, thickness=0.45)

# ── Datum A: the build plate ────────────────────────────────────────────────
plane_plate = RefPlane(center=ORIGIN, normal=ti.Vector([0.0, 1.0, 0.0]), thickness=0.02,
                       clip_center=chamber.center_val, clip_size=chamber.size_val)
plane_plate.material = mat.default_grey

# ── Located point P + dimension chain ───────────────────────────────────────
gizmo_p = Gizmo(center=P, size=7.0, thickness=0.22)

# Walk the three axes: X to (PX, 0, 0), then Z to (PX, 0, PZ), then Y up to P.
leg_x = RefLine(start=ORIGIN, end=ti.Vector([PX, 0.0, 0.0]), thickness=0.4)
leg_x.material = solid(0.85, 0.12, 0.12)
leg_z = RefLine(start=ti.Vector([PX, 0.0, 0.0]), end=ti.Vector([PX, 0.0, PZ]), thickness=0.4)
leg_z.material = solid(0.15, 0.2, 0.9)
leg_y = RefLine(start=ti.Vector([PX, 0.0, PZ]), end=P, thickness=0.4)
leg_y.material = solid(0.12, 0.7, 0.15)

# Position vector straight from the origin to P.
line_vector = RefLine(start=ORIGIN, end=P, thickness=0.2)
line_vector.material = solid(0.95, 0.8, 0.1)

# ── Datum B: a vertical section plane through P (z = PZ) ────────────────────
# Clipped to a patch around P (rather than the whole chamber) so it frames the
# point instead of covering the dimension chain. The vertical leg lies in this
# plane; the X and Z legs meet it at right angles.
plane_section = RefPlane(center=P, normal=ti.Vector([0.0, 0.0, 1.0]), thickness=0.02,
                         clip_center=P, clip_size=ti.Vector([40.0, 40.0, 40.0]))
plane_section.material = tinted_glass(0.2, 0.4, 0.95)

# ── Height ruler, back-left corner ──────────────────────────────────────────
ruler_base = ti.Vector([-40.0, 0.0, 40.0])
ruler = RefLine(start=ruler_base, end=ti.Vector([-40.0, 80.0, 40.0]), thickness=0.45)
ruler.material = solid(0.95, 0.5, 0.1)
gizmo_ruler = Gizmo(center=ruler_base, size=5.0, thickness=0.18)

# ── Reference image, pinned to a place in the scene ─────────────────────────
# Stands against the back wall (z = -45), facing +Z toward the default camera.
image_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                          "Library", "Images", "Checkerboard_pattern.png")
ref_image = RefImage(image_path, center=ti.Vector([-22.0, 24.0, -45.0]), width=40.0,
                     normal=ti.Vector([0.0, 0.0, 1.0]), up=ti.Vector([0.0, 1.0, 0.0]))

all_objects = [
    gizmo_origin, plane_plate, ref_image,
    gizmo_p, leg_x, leg_z, leg_y, line_vector, plane_section,
    ruler, gizmo_ruler,
]

# ── Scene ───────────────────────────────────────────────────────────────────
renderer = Scene(
    name="Reference Objects Demo",
    res=(1280, 720),
    build_volume=chamber,
    show_controls=True,
    objects=all_objects,
)

# ── Reference image, pinned to the window ────────────────────────────────────
# A picture-in-picture overlay for tracing a drawing or matching a sample:
# it's drawn over the frame, not placed in the scene, so it ignores the
# camera. Hide it with renderer.show_ref_image = False.
renderer.import_reference_image(image_path)

renderer.start()
