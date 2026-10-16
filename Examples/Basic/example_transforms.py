"""
Transforms, Deformations & Patterns
===================================
Where an object sits, which way it faces, how space is warped around it,
and how to repeat it — all without changing the primitive itself.

  center=       translation (world-space position)
  orientation=  rotation, as a unit quaternion (x, y, z, w)
  apply_twist / apply_bend / apply_shear      deform space
  apply_pattern_linear / _grid / _circular    finite copies
  tile(...)                                   axis-aligned domain repetition

There is no scale or mirror call: scale by changing the size parameters
(radius, bounds, height), and mirror by placing a copy at the reflected
center with the reflected rotation (row 1, right).

Twist, bend and shear pivot about the object's own `center`, along the
world axes, so a deformed object can sit anywhere. Patterns are different:
they repeat about the WORLD origin (circular copies orbit the world Y axis,
grid and linear copies are counted out from the origin), so those objects
are placed relative to the origin on purpose.

Layout (back to front, y up, floor at y = 0):

  Row 1 — Placement (z=-35):  translated · rotated 45° about Y
                              · rotated 30° about Z · mirrored taper pair
  Row 2 — Deform (z=-20):     bend · shear (twist is the centre column)
  Centre (origin):            grid-pattern plinth · twisted column
                              · circular colonnade
  Row 3 — Repeat:             linear pattern along X (z=24)
                              · tile along Z (x=38)

Run:
    python Examples/Basic/example_transforms.py

Startup: about 5 s on a cold kernel cache, under 1 s once cached.
"""

import math

import taichi as ti

from fluidform.primitives import Box, Sphere, Cylinder, RoundCone
from fluidform.scene_renderer import Scene, BuildVolume, Camera
from fluidform.assets.library import MaterialsLibrary

mat = MaterialsLibrary()


def quat_axis_angle(axis, deg):
    """Unit quaternion (x, y, z, w) rotating `deg` degrees about `axis`."""
    n = math.sqrt(sum(a * a for a in axis))
    s = math.sin(math.radians(deg) / 2.0) / n
    return ti.Vector([axis[0] * s, axis[1] * s, axis[2] * s,
                      math.cos(math.radians(deg) / 2.0)])


CUBE = ti.Vector([3.0, 3.0, 3.0])

# ── Row 1 — Placement: translation, rotation, mirroring ──────────────────────
moved = Box(center=ti.Vector([-36.0, 3.0, -35.0]), bounds=CUBE)
moved.material = mat.matte_white

yawed = Box(center=ti.Vector([-20.0, 3.0, -35.0]), bounds=CUBE,
            orientation=quat_axis_angle([0, 1, 0], 45))
yawed.material = mat.aluminum

rolled = Box(center=ti.Vector([-4.0, 4.5, -35.0]), bounds=CUBE,
             orientation=quat_axis_angle([0, 0, 1], 30))
rolled.material = mat.stainless_steel

# Mirror across the plane x = 24: negate the x offset and the Z rotation
taper_r = RoundCone(r1=2.2, r2=0.8, height=6.0,
                   center=ti.Vector([24.0 + 6.0, 5.0, -35.0]),
                   orientation=quat_axis_angle([0, 0, 1], 30))
taper_l = RoundCone(r1=2.2, r2=0.8, height=6.0,
                   center=ti.Vector([24.0 - 6.0, 5.0, -35.0]),
                   orientation=quat_axis_angle([0, 0, 1], -30))
taper_r.material = mat.copper
taper_l.material = mat.copper

# ── Row 2 — Bend and shear ────────────────────────────────────────────────────
# apply_bend(k): a bar along X curves into an arc of radius 1/k, ends up
bent = Box(center=ti.Vector([-14.0, 1.2, -20.0]), bounds=ti.Vector([8.0, 1.0, 1.5]))
bent.apply_bend(0.12)
bent.material = mat.copper

# k_xy = 0.4: x shifts by 0.4 x (height above the block's centre), so the
# block leans about its middle
sheared = Box(center=ti.Vector([14.0, 5.0, -20.0]), bounds=ti.Vector([2.0, 5.0, 2.0]))
sheared.apply_shear(k_xy=0.4)
sheared.material = mat.aluminum

# ── Centre — Grid, twist, circular (all about the Y axis) ────────────────────
# 3 x 3 grid of pads in XZ; count 1 along Y means no repetition there
plinth = Box(center=ti.Vector([0.0, 0.5, 0.0]), bounds=ti.Vector([2.0, 0.5, 2.0]))
plinth.apply_pattern_grid(spacing=(6.0, 1.0, 6.0), count=(3, 1, 3))
plinth.material = mat.matte_white

# Twist rate is radians per unit height: 0.3 rad/unit = about 200° over 12
column = Box(center=ti.Vector([0.0, 7.0, 0.0]), bounds=ti.Vector([1.8, 6.0, 1.8]))
column.apply_twist(0.3, axis=1)
column.material = mat.gold

# Circular copies orbit the Y axis; the base must sit on +X (angle 0)
colonnade = Cylinder(radius=1.0, height=8.0, center=ti.Vector([13.0, 4.0, 0.0]))
colonnade.apply_pattern_circular(12)
colonnade.material = mat.platinum

# ── Row 3 — Repetition ───────────────────────────────────────────────────────
# Linear pattern: 7 copies along a direction vector, centred on x = 0
row = Sphere(center=ti.Vector([0.0, 1.8, 24.0]), radius=1.8)
row.apply_pattern_linear(direction=(1.0, 0.0, 0.0), spacing=5.0, count=7)
row.material = mat.copper

# tile(): domain repetition per axis; drop count_z to repeat forever
studs = Cylinder(radius=1.0, height=3.0, center=ti.Vector([38.0, 1.5, 0.0]))
studs.tile(period_z=5.0, count_z=9)
studs.material = mat.bronze

# ── Scene ────────────────────────────────────────────────────────────────────
bv = BuildVolume(center=[0.0, 10.0, -2.0], size=[100.0, 20.0, 84.0], shape='box')

objects = [
    moved, yawed, rolled, taper_r, taper_l,
    bent, sheared,
    plinth, column, colonnade,
    row, studs,
]

renderer = Scene(
    name="Transforms & Patterns",
    res=(1280, 720),
    build_volume=bv,
    camera=Camera(pos=(10.0, 62.0, 78.0), target=(0.0, 2.0, -3.0)),
    show_controls=True,
    objects=objects,
)

renderer.start()
