"""
Slice Planes
============
Cut the scene open to see inside it. A scene has six slice planes; each is
a plane (a normal and a position along it) and a state:

  state 0  Off
  state 1  Normal   keep the side the normal points away from (n . p <= pos)
  state 2  Reverse  keep the other side
  state 3  Cut      keep only a thin slab on the plane: a cross-section

and visuals, added together: 1 draws the plane, 2 paints the whole plane
as a map of the distance field: solid in orange, empty space in blue with
contour rings (close together = near a surface). Slices only change
what's drawn; the objects and exports are untouched. The controls panel's Slicing tab does all of this live, so drag
the position there to sweep the cut through the part.

Here: a printed ball with a 1.5 mm skin round a gyroid core. Slice 0 cuts
the front half away, so the skin and the lattice inside it show. Set its
visuals to 2 (below, or in the Slicing tab) to see the cut as a distance
map instead.

Run:
    python Examples/Basic/example_slicing.py

Startup: about 4.5 s on a cold kernel cache, under 1 s once cached.
"""

import taichi as ti

from fluidform.primitives import Sphere
from fluidform.infills import Gyroid
from fluidform.scene_renderer import Scene, BuildVolume, Camera
from fluidform.assets.library import MaterialsLibrary

R, SKIN = 14.0, 1.5          # mm
C = ti.Vector([0.0, R, 0.0])  # resting on the plate


def build_ball():
    mat = MaterialsLibrary()
    skin = Sphere(center=C, radius=R)
    skin.subtraction(Sphere(center=C, radius=R - SKIN), k=0.0)       # hollow ball
    core = Sphere(center=C, radius=R - SKIN + 0.2)                   # overlaps the skin
    core.intersection(Gyroid(period=7.0, thickness=0.5, center=C, lattice_type='skeletal'))
    skin.material, core.material = mat.copper, mat.copper
    return [skin, core]


def set_slice(scene, i, normal, pos, state=1, visuals=0):
    """Configure slice `i`: plane normal (x, y, z), position along it, state, visuals."""
    scene.slices[i].data = ti.Vector([float(normal[0]), float(normal[1]), float(normal[2]), float(pos)])
    scene.slices[i].state = state
    scene.slices[i].visuals = visuals


def build_scene(headless=False, res=(1280, 720)):
    bv = BuildVolume(center=[0.0, R, 0.0], size=[40.0, 2 * R + 4.0, 40.0], shape='box')
    scene = Scene(name="Slice Planes", res=res, build_volume=bv, objects=build_ball(),
                  camera=Camera(pos=(22.0, 34.0, 46.0), target=(0.0, R - 2.0, 0.0)),
                  show_controls=not headless, headless=headless)
    # Normal on z: keep z <= 0, i.e. cut away the half facing the camera.
    # visuals=2 would paint the plane with the distance map instead.
    set_slice(scene, 0, normal=(0, 0, 1), pos=0.0, state=1, visuals=0)
    # Try instead: state=3 for a thin cross-section, or state=2 to keep the
    # front half. Several slices combine: all their kept regions overlap.
    return scene


if __name__ == "__main__":
    build_scene().start()
