"""
Printability: Overhangs and Supports
====================================
Check a part for 3D printing before you print it. A printer builds layer on
layer, so a surface facing down needs something under it unless it slopes
steeply enough to rest on the layer below. The steepest it can lean is the
self-supporting angle, set on the BuildVolume (measured from vertical; 45
degrees is typical for FDM and metal).

  BuildVolume(..., self_supporting_angle_deg=45)   the printer's limit
  scene.show_overhang = True                       the viewport overlay:
                                                   red where support is needed
  PrintabilityAnalyser(scene).analyse()            the same check as numbers
  analyser.optimize_orientation()                  the build direction that
                                                   needs the least support
  analyser.support_pillars()                       Cylinders from the plate up
                                                   to every overhang

The part is the classic overhang test: a column with four arms that leave
it at 60, 50 and 35 degrees above horizontal, and flat. With a 45 degree
limit the first two print as they are; the 35 degree and flat arms need
support, and the overlay shows where (red, on their undersides: the camera
looks up at them).

Run:
    python Examples/Basic/example_printability.py

Startup: about 7 s, cached or not: the 60-direction orientation search
runs on every start (drop it to start in about 1.5 s once cached).
"""

import math

import taichi as ti

from fluidform.primitives import Box
from fluidform.scene_renderer import Scene, BuildVolume, Camera
from fluidform.printability import PrintabilityAnalyser
from fluidform.assets.library import MaterialsLibrary

SELF_SUPPORTING_DEG = 45.0       # from vertical, as BuildVolume takes it
ARMS = [                         # (degrees above horizontal, direction it leaves in)
    (60.0, (1.0, 0.0)),
    (50.0, (0.0, -1.0)),
    (35.0, (-1.0, 0.0)),            # the two that need support face the camera
    (0.0, (0.0, 1.0)),
]
ARM_LEN, ARM_W, ARM_T = 12.0, 3.0, 2.0     # mm
COL_H = 34.0


def quat(axis, deg):
    """Unit quaternion (x, y, z, w) for a rotation of `deg` about `axis`."""
    s = math.sin(math.radians(deg) / 2.0)
    return ti.Vector([axis[0] * s, axis[1] * s, axis[2] * s, math.cos(math.radians(deg) / 2.0)])


def build_part():
    """The column and its four arms, as plain boxes."""
    mat = MaterialsLibrary()
    column = Box(center=ti.Vector([0.0, COL_H / 2, 0.0]), bounds=ti.Vector([3.0, COL_H / 2, 3.0]))
    parts = [column]
    for i, (rise, (dx, dz)) in enumerate(ARMS):
        r = math.radians(rise)
        y = 8.0 + 7.0 * i                       # stagger the arms up the column
        # Arm along +x before rotating; tilt it up by `rise`, then turn it to face (dx, dz).
        mid = ARM_LEN / 2 * math.cos(r) + 2.0
        center = ti.Vector([dx * mid, y + ARM_LEN / 2 * math.sin(r), dz * mid])
        heading = math.degrees(math.atan2(-dz, dx))   # rotation about Y that points +x at (dx, dz)
        tilt, turn = quat((0, 0, 1), rise), quat((0, 1, 0), heading)
        # orientation = turn * tilt (tilt first, then turn)
        q = ti.Vector([
            turn[3] * tilt[0] + turn[0] * tilt[3] + turn[1] * tilt[2] - turn[2] * tilt[1],
            turn[3] * tilt[1] - turn[0] * tilt[2] + turn[1] * tilt[3] + turn[2] * tilt[0],
            turn[3] * tilt[2] + turn[0] * tilt[1] - turn[1] * tilt[0] + turn[2] * tilt[3],
            turn[3] * tilt[3] - turn[0] * tilt[0] - turn[1] * tilt[1] - turn[2] * tilt[2],
        ])
        parts.append(Box(center=center, bounds=ti.Vector([ARM_LEN / 2, ARM_T / 2, ARM_W / 2]), orientation=q))
    for p in parts:
        p.material = mat.matte_white
    return parts


def build_scene(headless=False, res=(1280, 720)):
    bv = BuildVolume(center=[0.0, 20.0, 0.0], size=[44.0, 40.0, 44.0], shape='box',
                     self_supporting_angle_deg=SELF_SUPPORTING_DEG, layer_height=0.2)
    scene = Scene(name="Printability", res=res, build_volume=bv, objects=build_part(),
                  camera=Camera(pos=(-30.0, 4.0, 52.0), target=(0.0, 19.0, 0.0)),   # low: undersides show
                  show_controls=not headless, headless=headless)
    scene.sync_objects_to_gpu()

    analyser = PrintabilityAnalyser(scene)
    print("As modelled, printed upright:")
    analyser.analyse().print_summary()      # a report: overhang fraction, worst angle, ...

    upright = analyser.analyse()
    best_dir, best = analyser.optimize_orientation(n_candidates=60)
    if best.overhang_fraction < 0.9 * upright.overhang_fraction:     # a real gain, not noise
        print(f"Least support: build along {tuple(round(float(v), 2) for v in best_dir)}: "
              f"{best.overhang_fraction * 100:.1f}% overhanging against "
              f"{upright.overhang_fraction * 100:.1f}% upright. (It only reports; "
              f"turning the part is up to you.)")
    else:
        print(f"Upright is as good as any of the 60 directions tried "
              f"({upright.overhang_fraction * 100:.1f}% overhanging).")

    # Vertical pillars from the plate up to every overhang, as Cylinders.
    # There are a lot of them, so this only counts them; to see them, add
    # them to the scene (printed = False keeps them out of later checks):
    #     for p in pillars: p.printed = False
    #     scene.objects.extend(pillars); scene.sync_objects_to_gpu()
    pillars = analyser.support_pillars()
    print(f"support_pillars(): {len(pillars)} pillars would hold up the overhangs")

    scene.show_overhang = True          # red where the surface needs support
    return scene


if __name__ == "__main__":
    build_scene().start()
