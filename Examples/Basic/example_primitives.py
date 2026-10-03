"""
Primitive Gallery
=================
A reference gallery of every built-in SDF primitive, plus the most common
modifier and CSG combinations, each shown with a distinct material so the
geometry and shading are easy to tell apart.

Layout (4 rows x 5 columns, back to front):

  Row 1 — Core:       Sphere · Box · Cylinder · Torus · Capsule
  Row 2 — Rounded:    Ellipsoid · Octahedron · RoundedBox · RoundedCylinder · Link
  Row 3 — Curves:     Cone · Helix · Pyramid · Polyhedron · CutSphere
  Row 4 — Modifiers:  SolidAngle · surface_roughen · hollow (subtraction)
                      · smooth union · organic blob (nested smooth unions)

All primitives support arbitrary position and orientation (quaternion),
CSG boolean operations (union / subtraction / intersection, optionally with
a smooth blend radius `k`), and full PBR materials in Ray Trace mode.

This is the recommended starting point for new users.

Run:
    python Examples/Basic/example_primitives.py

Startup: about 20 s on a cold kernel cache, about 1 s once cached.
"""

import math

import taichi as ti

from fluidform.GeometryObject import GeometryObject
from fluidform.Primitives import (
    Box, Sphere, Torus, Cylinder, Cone, Helix, Pyramid, Polyhedron, Capsule,
    Ellipsoid, Octahedron, RoundedBox, RoundedCylinder, Link,
    CutSphere, SolidAngle,
)
from fluidform.SceneRenderer import Scene, BuildVolume
from fluidform.Assets.Library import MaterialsLibrary

geo = GeometryObject()
mat = MaterialsLibrary()

# Grid: x ∈ {-40, -20, 0, 20, 40}, z ∈ {-30, -10, 10, 30}, y = 5
Y = 5.0

# ── Row 1 — Core primitives (glass materials) ────────────────────────────────
sphere   = Sphere  (center=ti.Vector([-40.0, Y, -30.0]), radius=4.0)
sphere.material = mat.red_glass

box      = Box     (center=ti.Vector([-20.0, Y, -30.0]), bounds=ti.Vector([3.5, 3.5, 3.5]))
box.material = mat.green_glass

cylinder = Cylinder(center=ti.Vector([  0.0, Y, -30.0]), radius=3.0, height=8.0)
cylinder.material = mat.yellow_glass

torus    = Torus   (center=ti.Vector([ 20.0, Y, -30.0]), tx=3.0, ty=1.0)
torus.material = mat.blue_glass

capsule  = Capsule (center=ti.Vector([ 40.0, Y, -30.0]), height=6.0, radius=2.0)
capsule.material = mat.matte_white

# ── Row 2 — Rounded / ellipsoidal variants ───────────────────────────────────
ellipsoid = Ellipsoid(
    center=ti.Vector([-40.0, Y, -10.0]),
    radii=ti.Vector([3.0, 5.0, 3.0]),   # stretched vertically
)
ellipsoid.material = mat.copper

octahedron = Octahedron(
    center=ti.Vector([-20.0, Y, -10.0]),
    size=5.0,
)
octahedron.material = mat.stainless_steel

rounded_box = RoundedBox(
    center=ti.Vector([  0.0, Y, -10.0]),
    bounds=ti.Vector([3.5, 3.5, 3.5]),
    radius=1.2,                           # edge/corner rounding
)
rounded_box.material = mat.gold

rounded_cyl = RoundedCylinder(
    center=ti.Vector([ 20.0, Y, -10.0]),
    radius=3.0,
    height=8.0,
    rounding=1.0,                         # radius of the edge fillet
)
rounded_cyl.material = mat.bronze

link = Link(
    center=ti.Vector([ 40.0, Y, -10.0]),
    length=2.5,                           # half-length of the straight section
    ring_radius=2.5,                      # major radius
    tube_radius=0.8,                      # cross-section radius
)
link.material = mat.stainless_steel

# ── Row 3 — Curves, polyhedra, cuts ──────────────────────────────────────────
cone = Cone(
    center=ti.Vector([-40.0, Y, 10.0]),
    radius_1=0.0, radius_2=4.0, height=8.0,
)
cone.material = mat.purple_glass

helix = Helix(
    center=ti.Vector([-20.0, Y, 10.0]),
    radius=3.0, height=8.0, pitch=2.0, thickness=0.5,
)
helix.material = mat.cyan_glass

pyramid = Pyramid(
    center=ti.Vector([  0.0, Y, 10.0]),
    height=8.0, base_size=4.0,
)
pyramid.material = mat.orange_glass

# Tetrahedron via Polyhedron (explicit vertices)
_tet_pts = [
    [ 2.0,  2.0,  2.0],
    [-2.0, -2.0,  2.0],
    [-2.0,  2.0, -2.0],
    [ 2.0, -2.0, -2.0],
]
poly = Polyhedron(center=ti.Vector([ 20.0, Y, 10.0]), points=_tet_pts)
poly.material = mat.clear_glass

# CutSphere — sphere with a flat slice removed
cut_sphere = CutSphere(
    center=ti.Vector([ 40.0, Y, 10.0]),
    radius=4.0,
    cut_height=-1.5,                      # plane position; negative = cut below equator
)
cut_sphere.material = mat.gold

# ── Row 4 — Modifiers & CSG showcases (metals) ───────────────────────────────

# SolidAngle — a spherical wedge (cone of a sphere)
solid_angle = SolidAngle(
    center=ti.Vector([-40.0, Y, 30.0]),
    radius=5.0,
    half_angle=math.radians(50.0),
)
solid_angle.material = mat.platinum

# surface_roughen — procedural noise pushed into a sphere's surface
roughened = Sphere(center=ti.Vector([-20.0, Y, 30.0]), radius=4.0)
roughened = roughened.surface_roughen(scale=0.25, magnitude=0.6, octaves=3)
roughened.material = mat.copper

# Hollow cylinder — outer − inner via CSG subtraction. Inner is slightly
# taller than outer so the caps cut cleanly without a thin film on top/bottom.
_hollow_outer = Cylinder(center=ti.Vector([0.0, Y, 30.0]), radius=3.0, height=8.0)
_hollow_inner = Cylinder(center=ti.Vector([0.0, Y, 30.0]), radius=2.0, height=9.0)
hollow = _hollow_outer.subtraction(_hollow_inner)
hollow.material = mat.stainless_steel

# Smooth union — two boxes joined with a blend radius k (k=0 is a hard crease)
_blend_a = Box(center=ti.Vector([20.0, Y - 1.5, 30.0]), bounds=ti.Vector([3.5, 2.5, 2.5]))
_blend_b = Box(center=ti.Vector([20.0, Y + 2.5, 30.0]), bounds=ti.Vector([2.0, 1.8, 2.0]))
smooth_union = _blend_a.union(_blend_b, k=2.5)
smooth_union.material = mat.gold

# Organic blob — three spheres with a large smooth-union blend radius.
# The GPU scene format stores only one CSG op per object (see
# GeometryObject._check_csg_chain_depth), so a third smooth-union can't
# chain onto the first. The two closest spheres get the one smooth-union op;
# the third is added as its own scene object and joined by the renderer's
# ordinary hard union across objects — it overlaps heavily with the blended
# pair, so the seam reads as part of the same organic mass.
_blob_c  = ti.Vector([40.0, Y + 1.0, 30.0])
_blob_a  = Sphere(center=_blob_c,                                     radius=3.5)
_blob_b  = Sphere(center=_blob_c + ti.Vector([ 2.5,  3.0, 0.0]),      radius=2.3)
_blob_cc = Sphere(center=_blob_c + ti.Vector([-2.5,  2.6, 0.8]),      radius=2.0)
blob = _blob_a.union(_blob_b, k=4.0)
blob.material = mat.bronze
blob_cc = _blob_cc
blob_cc.material = mat.bronze

# ── Scene ────────────────────────────────────────────────────────────────────
bv = BuildVolume(center=[0.0, 25.0, 0.0], size=[100.0, 50.0, 80.0], shape='box')

objects = [
    sphere, box, cylinder, torus, capsule,
    ellipsoid, octahedron, rounded_box, rounded_cyl, link,
    cone, helix, pyramid, poly, cut_sphere,
    solid_angle, roughened, hollow, smooth_union, blob, blob_cc,
]

renderer = Scene(
    name="Primitives Showcase",
    res=(1280, 720),
    build_volume=bv,
    show_controls=True,
    objects=objects,
)

renderer.start()
