"""
Primitive Gallery
=================
The built-in shapes, one of each, standing on the build plate. Every one is
an exact signed distance function: no mesh, no tessellation, any size.

Layout (4 rows x 5, back to front):

  Row 1 — Basic solids:     Sphere · Box · Cylinder · Cone · Pyramid
  Row 2 — Rounded:          Capsule · RoundedBox · RoundedCylinder
                            · Ellipsoid · RoundCone
  Row 3 — Rings & prisms:   Torus · Link · HexPrism · TriangularPrism
                            · Octahedron
  Row 4 — Cut & special:    CutSphere · CutHollowSphere · SolidAngle
                            · DeathStar · Polyhedron (here a tetrahedron)

Every primitive takes `center=` (a position) and an optional `orientation=`
(a rotation quaternion); the other arguments are its own dimensions. Pipe,
Helix and Spline are in example_pipes.py, Thread in example_threads.py.
Next: example_booleans.py combines shapes, example_transforms.py moves and
repeats them.

This is the recommended starting point for new users.

Run:
    python Examples/Basic/example_primitives.py

Startup: about 6 s on a cold kernel cache, about 1 s once cached.
"""

import math

import taichi as ti

from fluidform.primitives import (
    Sphere, Box, Cylinder, Cone, Pyramid,
    Capsule, RoundedBox, RoundedCylinder, Ellipsoid, RoundCone,
    Torus, Link, HexPrism, TriangularPrism, Octahedron,
    CutSphere, CutHollowSphere, SolidAngle, DeathStar, Polyhedron,
)
from fluidform.scene_renderer import Scene, BuildVolume, Camera

XS = [-32.0, -16.0, 0.0, 16.0, 32.0]      # columns
ZS = [-24.0, -8.0, 8.0, 24.0]             # rows, back to front


def at(col, row, y):
    """Position of grid cell (col, row), `y` above the plate."""
    return ti.Vector([XS[col], y, ZS[row]])


# One colour per row, as matte plastic, so the shapes are easy to tell apart.
ROW_COLOR = [(0.85, 0.35, 0.25), (0.95, 0.70, 0.25), (0.30, 0.65, 0.55), (0.35, 0.50, 0.85)]


def plastic(row):
    return dict(color=ROW_COLOR[row], metallic=0.0, roughness=0.45)


# ── Row 1 — Basic solids ────────────────────────────────────────────────────
row1 = [
    Sphere(center=at(0, 0, 4.0), radius=4.0, **plastic(0)),
    Box(center=at(1, 0, 3.5), bounds=ti.Vector([3.5, 3.5, 3.5]), **plastic(0)),   # bounds = half-extents
    Cylinder(center=at(2, 0, 4.0), radius=3.5, height=8.0, **plastic(0)),
    Cone(center=at(3, 0, 4.0), radius_1=4.0, radius_2=0.0, height=8.0, **plastic(0)),
    Pyramid(center=at(4, 0, 4.0), height=8.0, base_size=4.0, **plastic(0)),
]

# ── Row 2 — Rounded ─────────────────────────────────────────────────────────
row2 = [
    Capsule(center=at(0, 1, 5.0), height=6.0, radius=2.5, **plastic(1)),
    RoundedBox(center=at(1, 1, 3.5), bounds=ti.Vector([3.5, 3.5, 3.5]), radius=1.2, **plastic(1)),
    RoundedCylinder(center=at(2, 1, 4.0), radius=3.0, rounding=1.0, height=8.0, **plastic(1)),
    Ellipsoid(center=at(3, 1, 5.0), radii=ti.Vector([3.0, 5.0, 3.0]), **plastic(1)),
    RoundCone(center=at(4, 1, 3.0), r1=3.0, r2=1.2, height=6.0, **plastic(1)),
]

# ── Row 3 — Rings & prisms ──────────────────────────────────────────────────
row3 = [
    Torus(center=at(0, 2, 1.2), tx=3.5, ty=1.2, **plastic(2)),       # lies flat: tx ring, ty tube
    Link(center=at(1, 2, 4.0), length=2.0, ring_radius=2.2, tube_radius=0.8, **plastic(2)),
    HexPrism(center=at(2, 2, 3.0), radius=4.0, height=6.0, **plastic(2)),
    TriangularPrism(center=at(3, 2, 3.0), base_radius=4.0, height=6.0, **plastic(2)),
    Octahedron(center=at(4, 2, 5.0), size=5.0, **plastic(2)),
]

# ── Row 4 — Cut & special ───────────────────────────────────────────────────
# A tetrahedron standing on one face: three base corners on the plate, one apex.
tetrahedron = [[4.0, 0.0, -2.3], [-4.0, 0.0, -2.3], [0.0, 0.0, 4.6], [0.0, 6.5, 0.0]]
on_side = ti.Vector([math.sin(-math.pi / 4), 0.0, 0.0, math.cos(-math.pi / 4)])   # -90 deg about X
row4 = [
    CutSphere(center=at(0, 3, 2.0), radius=4.0, cut_height=-2.0, **plastic(3)),     # flat-bottomed
    CutHollowSphere(center=at(1, 3, 4.0), radius=4.0, cut_height=2.0, thickness=0.5, **plastic(3)),  # a bowl
    SolidAngle(center=at(2, 3, 3.5), radius=6.0, half_angle=math.radians(35.0),       # an ice-cream cone,
               orientation=on_side, **plastic(3)),                                     # lying on its side
    DeathStar(center=at(3, 3, 4.0), ra=4.0, rb=2.5, d=4.0,                            # sphere with a spherical bite,
              orientation=ti.Vector([0.0, math.sin(-math.pi / 4), 0.0, math.cos(-math.pi / 4)]),  # turned to face you
              **plastic(3)),
    Polyhedron(center=at(4, 3, 0.0), points=tetrahedron, **plastic(3)),             # convex hull of the points
]

# ── Scene ───────────────────────────────────────────────────────────────────
scene = Scene(
    name="Primitive Gallery",
    res=(1280, 720),
    build_volume=BuildVolume(center=[0.0, 10.0, 0.0], size=[84.0, 20.0, 64.0], shape='box'),
    camera=Camera(pos=(0.0, 70.0, 64.0), target=(0.0, 0.0, 3.0)),
    show_controls=True,
    objects=row1 + row2 + row3 + row4,
)

scene.start()
