#!/usr/bin/env python3
"""
test_printability_resolution.py: the overhang analyser's grid
=============================================================
``PrintabilityAnalyser(resolution=)`` used to be ignored (every value gave the
same 64-cell grid), and the analyser sampled the objects' formulas, so a part
that had been offset or shelled on the grid was analysed as it was before
the edit.

1  resolution sets the grid: 32, 64 and 128 give grids of that size, the
   surface voxel count grows about fourfold per doubling, the build height
   is within a cell of the box's; bad values raise
2  the default (64) gives what it gave before: a raised box's bottom face
3  grid edits are analysed: after ``offset(3)`` the build height and
   footprint are the grown part's

Run:
    python Tests/run_tests.py printability_resolution
    python Tests/test_printability_resolution.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from fluidform.vec import as_vec
from fluidform.primitives import Box
from fluidform.scene_renderer import Scene, BuildVolume
from fluidform.printability import PrintabilityAnalyser

PASS = "\033[32mPASS\033[0m"
FAIL = "\033[31mFAIL\033[0m"
_failures = 0


def _assert(cond, label, detail=""):
    global _failures
    if cond:
        print(f"  {PASS} {label}  {detail}")
    else:
        _failures += 1
        print(f"  {FAIL} {label}  {detail}")


def _scene(name):
    # A 30 x 20 x 40 box, its bottom 10 above the plate (y = -50).
    box = Box(center=as_vec([0.0, -30.0, 0.0]), bounds=as_vec([15.0, 10.0, 20.0]))
    bv = BuildVolume(center=[0, 0, 0], size=[100, 100, 100], self_supporting_angle_deg=45.0, layer_height=0.2)
    s = Scene(name=name, res=(64, 64), headless=True, build_volume=bv, objects=[box])
    s.show_floor = False
    s.show_bbox = False
    s.sync_objects_to_gpu()
    return s


def test_resolution():
    print("\n1  resolution sets the grid")
    s = _scene("printability_resolution")
    reports = {}
    for n in (32, 64, 128):
        a = PrintabilityAnalyser(s, resolution=n)
        reports[n] = a.analyse()
        _assert(a._sdf.shape == (n, n, n) and a._state.shape == (n, n, n), f"resolution={n}: an {n}-cell grid",
                f"{a._sdf.shape}")
    n32, n64, n128 = (reports[n].n_surface_voxels for n in (32, 64, 128))
    _assert(3.0 < n64 / n32 < 5.5 and 3.0 < n128 / n64 < 5.5, "surface voxels grow about 4x per doubling",
            f"{n32}, {n64}, {n128}")
    _assert(all(abs(reports[n].build_height - 20.0) < 100.0 / n for n in reports),
            "the build height is within a cell (100 / n) of the box's 20",
            ", ".join(f"{n}: {reports[n].build_height:.2f}" for n in reports))
    for bad in (0, 3, -64, 64.5, True, None, "64"):
        try:
            PrintabilityAnalyser(s, resolution=bad)
            _assert(False, f"resolution={bad!r} raises")
        except (ValueError, TypeError):
            _assert(True, f"resolution={bad!r} raises")

    print("\n2  the default is 64")
    a = PrintabilityAnalyser(s)
    r = a.analyse()
    _assert(a._sdf.shape == (64, 64, 64), "a 64-cell grid", f"{a._sdf.shape}")
    _assert(r.n_surface_voxels == n64 and r.n_overhang_voxels == reports[64].n_overhang_voxels,
            "the same report as resolution=64", f"{r.n_surface_voxels} surface, {r.n_overhang_voxels} overhang")
    # The bottom face is 30 x 40 of the box's 5200 of surface.
    _assert(0.15 < r.overhang_fraction < 0.35, "the raised box's bottom face counts (about 23%)",
            f"{r.overhang_fraction:.3f}")


def test_grid_edits():
    print("\n3  grid edits are analysed")
    s = _scene("printability_edits")
    a = PrintabilityAnalyser(s, resolution=96)
    before = a.analyse()
    s.offset(3.0)
    _assert(s.has_grid_edits, "the scene has a pending grid edit")
    after = a.analyse()
    _assert(abs(before.build_height - 20.0) < 1.1, "before: the box's height", f"{before.build_height:.2f}")
    _assert(abs(after.build_height - 26.0) < 1.1, "after offset(3): 3 more at the top and the bottom",
            f"{after.build_height:.2f}")
    _assert(abs(before.build_footprint_area - 30 * 40) < 150 and abs(after.build_footprint_area - 36 * 46) < 200,
            "and the footprint is the grown part's (30 x 40, then 36 x 46)",
            f"{before.build_footprint_area:.0f}, {after.build_footprint_area:.0f}")
    _assert(after.n_surface_voxels > before.n_surface_voxels, "with more surface",
            f"{before.n_surface_voxels} -> {after.n_surface_voxels}")


def main() -> int:
    test_resolution()
    test_grid_edits()
    print(f"\n{'All passed' if _failures == 0 else f'{_failures} failed'}")
    return 1 if _failures else 0


if __name__ == "__main__":
    sys.exit(main())
