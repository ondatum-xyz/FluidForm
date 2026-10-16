"""
TPMS Lattices
=============
Triply periodic minimal surfaces (TPMS): the lattice infills FluidForm is
built around. A lattice is infinite, so each one here is clipped to a shape
with `container.intersection(lattice)`.

Layout (3 rows x 4, back to front):

  Row 1 — Skeletal:  Gyroid · SchwarzP · SchwarzD · GridLattice
  Row 2 — Sheet:     Gyroid · SchwarzD · FischerKoch · SplitP
  Row 3 — Shells, containers and warps:
                     GyroidShell in a box · Gyroid sheet in a sphere
                     · Gyroid wrapped round a cylinder (set_cylindrical)
                     · Gyroid in spherical shells (set_polar)

Three ways to turn the surface into a solid:

  lattice_type='skeletal'  a network of struts either side of the surface
                           (|value| < thickness): an open, airy lattice
  lattice_type='sheet'     one side of the surface (value < thickness): a
                           solid labyrinth, the other side left open
  GyroidShell              a wall of constant thickness on the surface

`period` is the size of one cell (mm). `thickness` is in the surface's own
units, not mm: it must stay below the surface's amplitude (about 1.5 for a
Gyroid, 1.4 SchwarzD, 3.0 SchwarzP), or the carve never opens and the box
comes out solid.

Run:
    python Examples/Basic/example_lattices.py

Startup: about 9 s on a cold kernel cache, about 1 s once cached.
"""

import taichi as ti

from fluidform.primitives import Box, Cylinder, Sphere
from fluidform.infills import (
    Gyroid, SchwarzP, SchwarzD, GridLattice, FischerKoch, SplitP, GyroidShell,
)
from fluidform.scene_renderer import Scene, BuildVolume, Camera
from fluidform.assets.library import MaterialsLibrary

mat = MaterialsLibrary()

XS = [-33.0, -11.0, 11.0, 33.0]   # columns
ZS = [-25.0, 0.0, 25.0]           # rows, back to front
S = 7.0                           # half-size of every container
Y = S                             # containers rest on the plate


def cell(col, row):
    return ti.Vector([XS[col], Y, ZS[row]])


def in_box(col, row, lattice, material):
    """Clip `lattice` to a cube at grid cell (col, row)."""
    box = Box(center=cell(col, row), bounds=ti.Vector([S, S, S]))
    box.intersection(lattice)
    box.material = material
    return box


# ── Row 1 — Skeletal: struts either side of the surface ─────────────────────
row1 = [
    in_box(0, 0, Gyroid(period=10.0, thickness=0.6, center=cell(0, 0), lattice_type='skeletal'), mat.copper),
    in_box(1, 0, SchwarzP(period=10.0, thickness=0.7, center=cell(1, 0), lattice_type='skeletal'), mat.stainless_steel),
    in_box(2, 0, SchwarzD(period=10.0, thickness=0.5, center=cell(2, 0), lattice_type='skeletal'), mat.gold),
    # GridLattice is a plain cubic strut grid, not a TPMS: the classic infill.
    in_box(3, 0, GridLattice(period=5.0, thickness=0.5, center=cell(3, 0)), mat.bronze),
]

# ── Row 2 — Sheet: one side of the surface, a solid labyrinth ───────────────
row2 = [
    in_box(0, 1, Gyroid(period=12.0, thickness=0.5, center=cell(0, 1), lattice_type='sheet'), mat.gold),
    in_box(1, 1, SchwarzD(period=12.0, thickness=0.5, center=cell(1, 1), lattice_type='sheet'), mat.copper),
    # FischerKoch's sheet form fills most of the cube; skeletal reads better.
    in_box(2, 1, FischerKoch(period=10.0, thickness=0.3, center=cell(2, 1), lattice_type='skeletal'), mat.aluminum),
    in_box(3, 1, SplitP(period=10.0, thickness=0.5, center=cell(3, 1), lattice_type='sheet'), mat.bronze),
]

# ── Row 3 — Shells, other containers, coordinate warps ──────────────────────
shell = in_box(0, 2, GyroidShell(period=8.0, thickness=0.5, center=cell(0, 2)), mat.stainless_steel)

# Any shape can be the container: a sphere holding a gyroid sheet.
ball = Sphere(center=cell(1, 2), radius=S)
ball.intersection(Gyroid(period=8.0, thickness=0.4, center=cell(1, 2), lattice_type='sheet'))
ball.material = mat.aluminum

# set_cylindrical() maps the lattice's axes to (radius, angle, height), so
# cells wrap round the axis: the lattice follows the cylinder's wall.
tube = Cylinder(center=cell(2, 2), radius=S, height=2 * S)
tube.intersection(Gyroid(period=4.0, thickness=0.5, center=cell(2, 2)).set_cylindrical())
tube.material = mat.gold

# set_polar() maps them to (radius, angle, elevation): concentric shells.
onion = Sphere(center=cell(3, 2), radius=S)
onion.intersection(Gyroid(period=3.0, thickness=0.5, center=cell(3, 2)).set_polar())
onion.material = mat.copper
row3 = [shell, ball, tube, onion]

# ── Scene ───────────────────────────────────────────────────────────────────
scene = Scene(
    name="TPMS Lattices",
    res=(1280, 720),
    build_volume=BuildVolume(center=[0.0, 10.0, 0.0], size=[90.0, 20.0, 72.0], shape='box'),
    camera=Camera(pos=(0.0, 92.0, 78.0), target=(0.0, 0.0, 4.0)),
    show_controls=True,
    objects=row1 + row2 + row3,
)

scene.start()
