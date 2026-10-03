"""
Noise & Deformation
===================
SDF modifiers that change a shape without building new geometry: they warp
the point `p` before the shape's distance function sees it (domain warps),
or nudge the returned distance afterwards (displacement). Each call wraps
the object's SDF in place and returns the object, so modifiers can be
stacked — unlike CSG, which allows only one op per object.

Layout (3 rows, back to front):

  Row 1 — surface_roughen:  plain · gentle · deep · fine-grain · 1 octave
  Row 2 — Domain warps:     shear in X · twist about Y · shear in Z
  Row 3 — Coordinate warps: Gyroid in Cartesian · cylindrical · polar
                            coordinates, each clipped to a shape

Warps are evaluated in *world* coordinates, about the world axes — twist
spins space around the world Y axis, shear offsets by world height. That's
why the twisted pillar sits at the origin, and sheared boxes lean away from
their base (where y = 0 leaves them unchanged).

Strong warps stretch space, so the SDF stops being an exact distance and
the ray marcher can overstep; keep twist/shear rates and roughen
magnitudes moderate.

Run:
    python Examples/Basic/example_noise.py

Startup: ~30 s on first run (each warped SDF compiles), about 2 s once cached.
"""

import taichi as ti

from fluidform.Primitives import Box, Sphere, Cylinder
from fluidform.Infills import Gyroid
from fluidform.SceneRenderer import Scene, BuildVolume
from fluidform.Assets.Library import MaterialsLibrary

mat = MaterialsLibrary()

# ── Row 1 — surface_roughen(scale, magnitude, octaves) ──────────────────────
# Adds fractal (fBm) noise to the distance. scale = noise frequency (higher
# = finer grain), magnitude = displacement depth in mm, octaves = layers of
# progressively finer detail. The noise is always positive, so roughening
# also shrinks the shape slightly.
Z1, R = -25.0, 5.0
roughen_settings = [
    None,                                         # untouched reference
    dict(scale=0.4, magnitude=0.4, octaves=4),    # gentle, broad bumps
    dict(scale=0.4, magnitude=1.2, octaves=4),    # same pattern, deeper
    dict(scale=1.5, magnitude=0.3, octaves=4),    # fine grain (cast/sandblasted)
    dict(scale=0.4, magnitude=1.2, octaves=1),    # one octave: smooth lumps only
]
row1 = []
for x, settings in zip([-32.0, -16.0, 0.0, 16.0, 32.0], roughen_settings):
    s = Sphere(center=ti.Vector([x, R, Z1]), radius=R)
    if settings:
        s.surface_roughen(**settings)
    s.material = mat.copper
    row1.append(s)

# ── Row 2 — Domain warps: shear and twist ───────────────────────────────────
# apply_shear(k_ab=...) offsets axis a by k_ab * coordinate b. k_xy=0.4
# leans the box 0.4 mm in -X for every mm of height.
shear_x = Box(center=ti.Vector([-25.0, 8.0, 0.0]), bounds=ti.Vector([3.0, 8.0, 3.0]))
shear_x.apply_shear(k_xy=0.4)
shear_x.material = mat.gold

# apply_twist(k, axis) rotates space k radians per mm along the axis:
# 0.15 rad/mm over 16 mm of height is ~140 degrees of twist.
twist = Box(center=ti.Vector([0.0, 8.0, 0.0]), bounds=ti.Vector([3.0, 8.0, 3.0]))
twist.apply_twist(0.15, axis=1)
twist.material = mat.stainless_steel

# Modifiers stack: shear in Z (leans toward the viewer), then roughen it.
shear_z = Box(center=ti.Vector([25.0, 8.0, 0.0]), bounds=ti.Vector([3.0, 8.0, 3.0]))
shear_z.apply_shear(k_zy=-0.3).surface_roughen(scale=0.8, magnitude=0.3)
shear_z.material = mat.bronze
row2 = [shear_x, twist, shear_z]

# ── Row 3 — Coordinate warps on an infill ───────────────────────────────────
# A Gyroid is infinite, so each is clipped to a container with
# container.intersection(gyroid). set_cylindrical() maps the lattice axes to
# (radius, angle, height) — cells wrap around the axis; set_polar() maps to
# (radius, angle, elevation) — concentric shells. Periods >= 4 mm get baked
# into the SDF grid and render fastest.
Z3 = 25.0

c = ti.Vector([-25.0, 7.0, Z3])
cartesian = Cylinder(center=c, radius=7.0, height=14.0)
cartesian.intersection(Gyroid(period=5.0, thickness=0.5, center=c), k=0)
cartesian.material = mat.matte_white

c = ti.Vector([0.0, 7.0, Z3])
cylindrical = Cylinder(center=c, radius=7.0, height=14.0)
cylindrical.intersection(Gyroid(period=4.0, thickness=0.5, center=c).set_cylindrical(), k=0)
cylindrical.material = mat.matte_white

c = ti.Vector([25.0, 7.0, Z3])
polar = Sphere(center=c, radius=7.0)
polar.intersection(Gyroid(period=4.0, thickness=0.5, center=c).set_polar(), k=0)
polar.material = mat.matte_white
row3 = [cartesian, cylindrical, polar]

# ── Scene ────────────────────────────────────────────────────────────────────
bv = BuildVolume(center=[0.0, 20.0, 0.0], size=[90.0, 40.0, 80.0], shape='box')

renderer = Scene(
    name="Noise & Deformation",
    res=(1280, 720),
    build_volume=bv,
    show_controls=True,
    objects=row1 + row2 + row3,
)

renderer.start()
