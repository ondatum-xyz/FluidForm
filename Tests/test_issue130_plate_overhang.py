#!/usr/bin/env python3
"""
test_issue130_plate_overhang.py — Issue #130: the build plate isn't an overhang
==========================================================================
A downward face resting on the build plate (the build volume's lowest face
along the build direction) is the first layer, not an overhang. The
printability overlay used to paint it red and the analyser measured "the
bed" from the part's lowest point, so a part floating in the volume
reported no overhang.

1  BuildVolume.plate_height follows the build direction
2  PrintabilityAnalyser: a box on the plate reports no overhang; the same
   box raised off it has its bottom face counted (worst angle a flat
   ceiling); raised by less than a layer it still rests on the plate;
   drop_to_bed (optimize_orientation's rule) treats the raised box as
   dropped onto the bed, its bottom face no longer counted
3  The overlay (real headless render, seen from below): the bottom of a
   box on the plate isn't painted as an overhang; raised, it is

Run:
    python Tests/run_tests.py issue130_plate_overhang
    python Tests/test_issue130_plate_overhang.py
"""

import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import taichi as ti

ti.init(arch=ti.cpu, offline_cache=False)

import numpy as np

from fluidform.primitives import Box
from fluidform.scene_renderer import Scene, BuildVolume
from fluidform.printability import PrintabilityAnalyser

PASS = "\033[32mPASS\033[0m"
FAIL = "\033[31mFAIL\033[0m"
_failures = 0


def _assert(cond, label, detail=""):
    global _failures
    if cond:
        print(f"  {PASS} {label}")
    else:
        _failures += 1
        print(f"  {FAIL} {label}  {detail}")


def _bv():
    return BuildVolume(center=[0, 0, 0], size=[100, 100, 100],
                       self_supporting_angle_deg=45.0, layer_height=0.2)


def test_plate_height():
    print("\n1  BuildVolume.plate_height")
    bv = BuildVolume(center=[1, 2, 3], size=[10, 20, 30])
    _assert(abs(bv.plate_height() - (2 - 10)) < 1e-6, "+Y: the volume's bottom", f"{bv.plate_height()}")
    _assert(abs(bv.plate_height((0, -1, 0)) - (-2 - 10)) < 1e-6, "-Y: its top, as heights along -Y",
            f"{bv.plate_height((0, -1, 0))}")
    _assert(abs(bv.plate_height((1, 0, 0)) - (1 - 5)) < 1e-6, "+X: its -X side",
            f"{bv.plate_height((1, 0, 0))}")


# One scene, the box moved between cases (each Scene costs SNode trees).
_BOX = Box(center=ti.Vector([0.0, -40.0, 0.0]), bounds=ti.Vector([15.0, 10.0, 20.0]))  # bottom at y = -50
_SCENE = Scene(name="test_issue130", res=(64, 64), headless=True, build_volume=_bv(), objects=[_BOX])
_SCENE.show_floor = False
_SCENE.show_bbox = False


def _place(bottom_y):
    _BOX.center = ti.Vector([0.0, bottom_y + 10.0, 0.0])
    _SCENE.sync_objects_to_gpu()


def test_analyser():
    print("\n2  PrintabilityAnalyser")
    a = PrintabilityAnalyser(_SCENE)

    _place(-50.0)
    on = a.analyse()
    _assert(on.n_surface_voxels > 0, "finds the box's surface")
    _assert(on.n_overhang_voxels == 0 and on.max_overhang_angle_deg == 0.0,
            "a box on the plate reports no overhang",
            f"{on.n_overhang_voxels} voxels, worst {on.max_overhang_angle_deg:.1f}°")

    _place(-40.0)
    raised = a.analyse()
    # The bottom face is 30 x 40 of the box's 2(30·20 + 30·40 + 20·40) = 5200.
    _assert(0.15 < raised.overhang_fraction < 0.35, "raised 10 off it, the bottom face counts (≈23%)",
            f"{raised.overhang_fraction:.3f}")
    _assert(raised.max_overhang_angle_deg > 40.0, "as a flat ceiling, ~45° past the limit",
            f"{raised.max_overhang_angle_deg:.1f}°")

    # Off a cell boundary, a few corner voxels' sampled normals still come
    # out diagonal just above the bed (was 448 voxels, ~10%, before the bed
    # height came from the projected surface rather than voxel centres).
    dropped = a.analyse(drop_to_bed=True)
    _assert(dropped.overhang_fraction < 0.02, "drop_to_bed: the raised box is dropped onto the bed",
            f"{dropped.overhang_fraction:.3f}")

    _place(-49.9)
    within_layer = a.analyse()
    _assert(within_layer.n_overhang_voxels == 0, "0.1 off the plate (under a 0.2 layer) still rests on it",
            f"{within_layer.n_overhang_voxels} voxels")
    _place(-50.0)


def _overlay_red_pixels(bottom_y):
    """Render the box from below with the overlay at full opacity, and count
    its pixels painted the overhang colour (yellow → red: r ≥ 0.95, b ≈ 0.1)."""
    _place(bottom_y)
    r = _SCENE
    cam_pos = ti.Vector([0.0, bottom_y - 40.0, 70.0])
    cam_target = ti.Vector([0.0, bottom_y, 0.0])
    r.show_overhang = True
    r.render_raster(cam_pos, cam_target, 1)
    bv = r.build_volume
    r.apply_overhang_overlay(cam_pos, cam_target, bv.build_direction, float(bv.self_supporting_angle),
                             1.0, 1, float(bv.plate_height()), r._plate_tolerance())
    px = r.pixels_accum.to_numpy()
    hit = r.vis_id.to_numpy() == 0
    red = hit & (px[..., 0] >= 0.94) & (px[..., 2] <= 0.11)
    return int(hit.sum()), int(red.sum())


def test_overlay():
    print("\n3  Overlay, seen from below")
    hit, red = _overlay_red_pixels(-50.0)
    _assert(hit > 200, "the box is in view", f"{hit} pixels")
    _assert(red == 0, "on the plate, its bottom isn't painted as an overhang", f"{red} of {hit} pixels")
    hit, red = _overlay_red_pixels(-40.0)
    _assert(red > 0.2 * hit, "raised 10 off it, the bottom is", f"{red} of {hit} pixels")
    _SCENE.show_overhang = False
    _place(-50.0)


def main() -> int:
    test_plate_height()
    test_analyser()
    test_overlay()
    print(f"\n{'All passed' if _failures == 0 else f'{_failures} failed'}")
    return 1 if _failures else 0


if __name__ == "__main__":
    sys.exit(main())
