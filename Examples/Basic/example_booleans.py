"""
Boolean (CSG) Operations
========================
Constructive solid geometry on signed distance fields: combine two shapes
with union, subtraction or intersection. Every op takes a blend radius `k`:
k=0 gives a hard, machined crease; k>0 fillets the seam smoothly.

    a.union(b, k)          a ∪ b
    a.subtraction(b, k)    a − b
    a.intersection(b, k)   a ∩ b

Each op modifies `a` in place and returns it. An object holds ONE CSG op —
to combine more shapes, add further objects to the scene (objects in a
scene are already unioned together by the renderer).

Layout (2 rows x 4 columns, back to front):

  Row 1 — Union & subtraction:  hard union · smooth union
                                · hard subtraction (notch) · smooth subtraction
  Row 2 — Intersection & walls: hard intersection (die) · smooth intersection (lens)
                                · hollow sphere (subtraction) · shell (thicken)

The two glass spheres in row 2 have the same 0.8 wall made two ways:
switch to Ray Trace mode to see the cavity through the glass (the default
Direct mode draws glass almost opaque).

Run:
    python Examples/Basic/example_booleans.py

Startup: about 4 s on a cold kernel cache, under 1 s once cached.
"""

import taichi as ti

from fluidform.primitives import Box, Sphere
from fluidform.scene_renderer import Scene, BuildVolume, Camera
from fluidform.assets.library import MaterialsLibrary

mat = MaterialsLibrary()

# Grid: x ∈ {-30, -10, 10, 30}, z ∈ {-12, 12}, y = 5
Y = 5.0


def at(x, z, dy=0.0):
    return ti.Vector([x, Y + dy, z])


# ── Row 1 — Unions & subtractions ────────────────────────────────────────────
hard_union = Box(center=at(-30, -12, -1.5), bounds=ti.Vector([3.5, 2.0, 3.5]))
hard_union.union(Sphere(center=at(-30, -12, 1.5), radius=2.8), k=0.0)   # k=0: sharp crease
hard_union.material = mat.stainless_steel

smooth_union = Box(center=at(-10, -12, -1.5), bounds=ti.Vector([3.5, 2.0, 3.5]))
smooth_union.union(Sphere(center=at(-10, -12, 1.5), radius=2.8), k=2.0)  # k=2: wide fillet
smooth_union.material = mat.gold

# Notched block: a smaller box cut from one top edge
hard_sub = Box(center=at(10, -12), bounds=ti.Vector([3.5, 3.5, 3.5]))
hard_sub.subtraction(Box(center=at(12, -12, 2.0), bounds=ti.Vector([2.5, 2.5, 4.0])), k=0.0)
hard_sub.material = mat.aluminum

# Same idea with a sphere and a blend: the dimple's rim is rounded over
smooth_sub = Box(center=at(30, -12), bounds=ti.Vector([3.5, 3.5, 3.5]))
smooth_sub.subtraction(Sphere(center=at(30, -12, 3.5), radius=3.0), k=1.0)
smooth_sub.material = mat.copper

# ── Row 2 — Intersections & hollow walls ─────────────────────────────────────
# Rounded die: cube ∩ sphere keeps the faces but trims the corners
die = Box(center=at(-30, 12), bounds=ti.Vector([3.5, 3.5, 3.5]))
die.intersection(Sphere(center=at(-30, 12), radius=4.6), k=0.0)
die.material = mat.matte_white

# Lens: two offset spheres, only the overlap survives; k softens the rim
lens = Sphere(center=at(-12, 12), radius=5.0)
lens.intersection(Sphere(center=at(-8, 12), radius=5.0), k=0.5)
lens.material = mat.bronze

# Hollow sphere: outer r=4.0 minus inner r=3.2 → 0.8 wall
hollow = Sphere(center=at(10, 12), radius=4.0)
hollow.subtraction(Sphere(center=at(10, 12), radius=3.2), k=0.0)
hollow.material = mat.blue_glass

# Shell: thicken(t) turns the surface into a wall of thickness t centred on
# it, so r=3.6 ± 0.4 gives the same 4.0 / 3.2 radii without a second shape
shell = Sphere(center=at(30, 12), radius=3.6).thicken(0.8)
shell.material = mat.green_glass

# ── Scene ────────────────────────────────────────────────────────────────────
bv = BuildVolume(center=[0.0, 15.0, 0.0], size=[80.0, 30.0, 50.0], shape='box')

objects = [
    hard_union, smooth_union, hard_sub, smooth_sub,
    die, lens, hollow, shell,
]

renderer = Scene(
    name="Boolean Operations",
    res=(1280, 720),
    build_volume=bv,
    camera=Camera(pos=(0.0, 50.0, 80.0), target=(0.0, 2.0, 2.0)),
    show_controls=True,
    objects=objects,
)

renderer.start()
