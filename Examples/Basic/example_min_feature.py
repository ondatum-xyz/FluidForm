"""
Printability: Minimum Feature Size
==================================
A printer can't make a wall or a gap smaller than its nozzle or beam, and a
voxel export loses what falls between its samples. Check a part before you
print it:

  scene.check_min_feature(0.8)            flag walls and gaps under 0.8 mm
                                          and tint them in the viewport
  FeatureSizeChecker(scene, 0.8).check()  the same check as a report: masks,
                                          regions, a summary, a CSV

Magenta marks a wall thinner than the minimum, cyan a gap narrower than it.
The part is a base with two blocks on it and a 0.3 mm slot between them, a
0.4 mm fin on one block and a 0.5 mm pin on the other. Thick blocks, their
edges and corners are left alone. The Build tab's Minimum Feature section
does the same from the controls.

Run:
    python Examples/Basic/example_min_feature.py
"""

import taichi as ti

from fluidform.primitives import Box, Cylinder
from fluidform.scene_renderer import Scene, BuildVolume, Camera
from fluidform.assets.library import MaterialsLibrary

MIN_FEATURE = 0.8        # mm: the smallest wall or gap the printer can make


def build_part():
    mat = MaterialsLibrary()
    parts = [
        Box(center=ti.Vector([0.0, 0.5, 0.0]), bounds=ti.Vector([17.0, 0.5, 6.0])),       # base
        Box(center=ti.Vector([-9.15, 4.0, 0.0]), bounds=ti.Vector([7.85, 3.0, 5.0])),    # left block
        Box(center=ti.Vector([8.15, 4.0, 0.0]), bounds=ti.Vector([8.85, 3.0, 5.0])),     # right block
        Box(center=ti.Vector([10.0, 11.0, 0.0]), bounds=ti.Vector([0.2, 4.0, 4.0])),     # 0.4 mm fin
        Cylinder(radius=0.25, height=8.0, center=ti.Vector([-9.0, 11.0, 0.0])),          # 0.5 mm pin
    ]
    for p in parts:
        p.material = mat.matte_white
    return parts


def build_scene(headless=False, res=(1280, 720)):
    bv = BuildVolume(center=[0.0, 10.0, 0.0], size=[44.0, 24.0, 24.0], shape='box')
    scene = Scene(name="Minimum Feature", res=res, build_volume=bv, objects=build_part(),
                  camera=Camera(pos=(-14.0, 26.0, 34.0), target=(0.0, 7.0, 0.0)),
                  show_controls=not headless, headless=headless)
    scene.sync_objects_to_gpu()

    report = scene.check_min_feature(MIN_FEATURE)      # also turns the overlay on
    report.print_summary()
    return scene


if __name__ == "__main__":
    build_scene().start()
