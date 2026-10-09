"""
Grid Edits: Fillet, Boolean and Shell
=====================================
Bake the whole scene into a voxel grid of distances, then edit that grid
directly. Grid edits act on everything in the scene at once, so they do
what one object's CSG can't:

  scene.fillet(r)          round every edge, convex and concave, to radius r,
                           including where separate objects meet. It works by
                           shrinking by r, growing by 2r and shrinking by r
                           again, so anything thinner than 2r disappears
  scene.offset(mm)         grow (+) or shrink (-) the whole surface
  scene.smoothen(mm)       close gaps and round inside corners (+), or open
                           and round outside corners (-)
  scene.shell(t)           hollow to a wall of thickness t
  scene.bool_subtract(s)   carve another scene out of this one (also
                           bool_add, bool_intersect)

Each edit returns the scene, so they chain:  scene.fillet(1.5).shell(1.2)

Here: an L-bracket made of three separate boxes (base, upright, gusset) has
its edges and joints filleted, two bolt holes carved with a grid boolean,
and is then shelled to a 1.2 mm wall. Slice 0 cuts it in half lengthwise so
the wall and the hollow inside show.

The grid is 256 cells a side, fitted to the parts and kept inside the build
volume, so edits are as fine as one cell (here about 0.2 mm) and need room
inside the build volume to grow into. The analytic objects stay as they were; the
grid is what's drawn and exported (MarchingCubes / export_step mesh it).

Run:
    python Examples/Basic/example_grid_edits.py

Startup: about 9 s on a cold kernel cache, about 1.6 s once cached (the
grid is baked and edited on every run).
"""

import time

import taichi as ti

from fluidform.Primitives import Box, Cylinder
from fluidform.SceneRenderer import Scene, BuildVolume, Camera
from fluidform.Assets.Library import MaterialsLibrary

FILLET = 1.5      # mm, every edge and joint
WALL = 1.2        # mm, shell thickness
HOLE_R = 2.5      # mm, bolt holes
BOLTS_X = [-14.0, -4.0]
Y0 = 3.0          # mm, the bracket's lift off the plate (see build_bracket)


def build_bracket():
    """The bracket as three overlapping boxes: no CSG between them."""
    mat = MaterialsLibrary()
    # Lifted Y0 off the plate. The grid lives inside the build volume, whose
    # floor is the plate, and fillet() briefly grows the surface by its
    # radius: a part sitting on the plate has no room below it and its
    # underside comes out wrong (the library warns "clipped").
    base = Box(center=ti.Vector([-4.0, Y0 + 2.0, 0.0]), bounds=ti.Vector([18.0, 2.0, 8.0]))
    upright = Box(center=ti.Vector([12.0, Y0 + 12.0, 0.0]), bounds=ti.Vector([2.0, 12.0, 8.0]))
    # A brace across the inside corner, at 45 degrees (a rotation about Z).
    # 5 mm thick: fillet() erases anything thinner than twice its radius.
    gusset = Box(center=ti.Vector([6.0, Y0 + 8.0, 0.0]), bounds=ti.Vector([5.6, 2.5, 3.0]),
                 orientation=ti.Vector([0.0, 0.0, 0.3827, 0.9239]))
    for part in (base, upright, gusset):
        part.material = mat.aluminum
    return [base, upright, gusset]


def build_holes():
    """The cutter for the grid boolean: two vertical cylinders through the base."""
    return [Cylinder(center=ti.Vector([x, Y0 + 2.0, 0.0]), radius=HOLE_R, height=10.0) for x in BOLTS_X]


def build_scene(headless=False, res=(1280, 720)):
    # Room above the parts: an edit that grows the surface is clipped to the build volume.
    bv = BuildVolume(center=[0.0, 16.0, 0.0], size=[48.0, 32.0, 24.0], shape="box")
    scene = Scene(name="Grid Edits", res=res, build_volume=bv, objects=build_bracket(),
                  camera=Camera(pos=(-24.0, 40.0, 64.0), target=(0.0, 11.0, 0.0)),
                  show_controls=not headless, headless=headless)

    # The cutter is a scene of its own; it is only ever read, never drawn.
    holes = Scene(name="Holes", res=(64, 36), objects=build_holes(), build_volume=bv, headless=True)

    t0 = time.perf_counter()
    scene.fillet(FILLET)          # bakes the grid first, then rounds every edge
    scene.bool_subtract(holes)    # sharp-edged holes, cut after the fillet
    scene.shell(WALL)             # hollow it last, so the holes get a wall too
    print(f"[Grid edits] fillet {FILLET} mm, 2 holes, shell {WALL} mm: {time.perf_counter() - t0:.1f} s")

    # Slice 0, Normal: keep z <= 0, so the near half is cut away.
    scene.slices[0].data = ti.Vector([0.0, 0.0, 1.0, 0.0])
    scene.slices[0].state = 1
    scene.slices[0].visuals = 0
    return scene


if __name__ == "__main__":
    build_scene().start()
