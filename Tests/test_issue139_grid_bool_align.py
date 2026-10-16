#!/usr/bin/env python3
"""
test_issue139_grid_bool_align.py — Issue #139: grid booleans line up
==========================================================================
bool_add/subtract/intersect combined the two scenes' grids index by
index, but each scene fits its grid to its own geometry, so voxel I was a
different world point in each. `other` is now sampled at the world
position of self's voxel, and bool_add grows self's grid to cover it.

1  A cube minus a small off-centre sphere: the hole's centre and radius
   are the sphere's
2  A cube intersected with a sphere on its face: only the overlap is left
3  A cube plus a sphere outside it: the grid grows to take the sphere in,
   and both are solid
4  The same union after an offset (grid already edited): the grid is
   resampled, so the offset survives and the sphere is added

Run:
    python Tests/run_tests.py issue139_grid_bool_align
    python Tests/test_issue139_grid_bool_align.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import taichi as ti

ti.init(arch=ti.cpu, offline_cache=False)

import numpy as np

from fluidform.primitives import Box, Sphere
from fluidform.scene_renderer import Scene

PASS = "\033[32mPASS\033[0m"
FAIL = "\033[31mFAIL\033[0m"
_failures = 0
TOL = 0.1  # mm; voxels are ~0.05 mm here


def _assert(cond, label, detail=""):
    global _failures
    if cond:
        print(f"  {PASS} {label}")
    else:
        _failures += 1
        print(f"  {FAIL} {label}  {detail}")


def _cube_scene(name):
    return Scene(name=name, headless=True,
                 objects=[Box(center=ti.Vector([0.0, 0.0, 0.0]), bounds=ti.Vector([5.0, 5.0, 5.0]))])


def _sphere_scene(name, center, radius):
    return Scene(name=name, headless=True,
                 objects=[Sphere(center=ti.Vector(list(center)), radius=radius)])


def _at(scene, p):
    """Grid value at the voxel nearest world point p (nan outside the grid)."""
    lo, hi = scene.grid_bounds()
    if np.any(np.asarray(p) < lo) or np.any(np.asarray(p) > hi):
        return float("nan")
    n = scene.grid_res
    idx = tuple(int(round((p[a] - lo[a]) / (hi[a] - lo[a]) * (n[a] - 1))) for a in range(3))
    return float(scene.sdf_grid[idx])


def _near(value, want):
    return abs(value - want) < TOL


def test_subtract():
    print("\n1  Cube minus an off-centre sphere")
    c = (2.0, 1.0, 0.0)
    a = _cube_scene("test_issue139_sub_a")
    b = _sphere_scene("test_issue139_sub_b", c, 2.0)
    a.bool_subtract(b)
    _assert(_near(_at(a, c), 2.0), "the hole's centre is the sphere's (2 mm from its wall)",
            f"{_at(a, c):.3f}")
    _assert(_at(a, (2.0, 1.0, 1.7)) > 0.0 > _at(a, (2.0, 1.0, 2.3)),
            "the hole's radius is the sphere's (wall between z=1.7 and 2.3)",
            f"{_at(a, (2.0, 1.0, 1.7)):.3f}, {_at(a, (2.0, 1.0, 2.3)):.3f}")
    _assert(_at(a, (-3.0, 0.0, 0.0)) < 0.0, "the rest of the cube is still solid",
            f"{_at(a, (-3.0, 0.0, 0.0)):.3f}")


def test_intersect():
    print("\n2  Cube intersected with a sphere on its face")
    a = _cube_scene("test_issue139_int_a")
    b = _sphere_scene("test_issue139_int_b", (5.0, 0.0, 0.0), 2.0)
    a.bool_intersect(b)
    _assert(_at(a, (4.0, 0.0, 0.0)) < 0.0, "the overlap is solid", f"{_at(a, (4.0, 0.0, 0.0)):.3f}")
    _assert(_at(a, (0.0, 0.0, 0.0)) > 0.0, "the cube away from the sphere is gone",
            f"{_at(a, (0.0, 0.0, 0.0)):.3f}")
    _assert(_at(a, (4.0, 0.0, 1.0)) < 0.0 < _at(a, (4.0, 0.0, 1.9)),
            "the cap's edge is the sphere's", f"{_at(a, (4.0, 0.0, 1.0)):.3f}, {_at(a, (4.0, 0.0, 1.9)):.3f}")


def test_union_grows():
    print("\n3  Cube plus a sphere outside it")
    a = _cube_scene("test_issue139_add_a")
    b = _sphere_scene("test_issue139_add_b", (9.0, 0.0, 0.0), 2.0)
    a.bool_add(b)
    lo, hi = a.grid_bounds()
    _assert(hi[0] >= 11.0, "the grid grows to take the sphere in", f"hi.x={hi[0]:.2f}")
    _assert(_near(_at(a, (9.0, 0.0, 0.0)), -2.0), "the sphere is solid, centre 2 mm deep",
            f"{_at(a, (9.0, 0.0, 0.0)):.3f}")
    _assert(_near(_at(a, (0.0, 0.0, 0.0)), -5.0), "the cube is solid, centre 5 mm deep",
            f"{_at(a, (0.0, 0.0, 0.0)):.3f}")
    _assert(_at(a, (6.0, 0.0, 0.0)) > 0.0, "the gap between them is empty", f"{_at(a, (6.0, 0.0, 0.0)):.3f}")


def test_union_after_edit():
    print("\n4  Union after an offset keeps the offset")
    a = _cube_scene("test_issue139_edit_a")
    b = _sphere_scene("test_issue139_edit_b", (9.0, 0.0, 0.0), 2.0)
    a.offset(-1.0)
    a.bool_add(b)
    _assert(_near(_at(a, (0.0, 0.0, 0.0)), -4.0), "the shrunk cube is still shrunk (centre 4 mm deep)",
            f"{_at(a, (0.0, 0.0, 0.0)):.3f}")
    _assert(_at(a, (4.5, 0.0, 0.0)) > 0.0, "its old face is outside now", f"{_at(a, (4.5, 0.0, 0.0)):.3f}")
    _assert(_near(_at(a, (9.0, 0.0, 0.0)), -2.0), "the sphere is added", f"{_at(a, (9.0, 0.0, 0.0)):.3f}")
    _assert(a._grid_edits == ["offset", "bool_add"], "both edits recorded", f"{a._grid_edits}")


if __name__ == "__main__":
    test_subtract()
    test_intersect()
    test_union_grows()
    test_union_after_edit()
    print(f"\n{'All passed' if _failures == 0 else f'{_failures} failure(s)'}")
    sys.exit(1 if _failures else 0)
