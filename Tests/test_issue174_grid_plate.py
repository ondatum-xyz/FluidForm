#!/usr/bin/env python3
"""
test_issue174_grid_plate.py — Issue #174 regression: grid edits on a part
resting on the build plate.

Background
----------
The SDF grid was clamped to the build volume, whose floor is the plate, so
a part on the plate had no grid below it. Edits that grow the surface
(fillet = offset -r, +2r, -r; offset+; shell; smoothen+) ran into the grid's
bottom face and corrupted the underside. The issue's repro, a fillet(1.5)
on a box resting 1 mm above the plate, read about -2.6 ("inside") for
y = 0-1 below it. example_grid_edits.py lifted its bracket 3 mm off the
plate to dodge this.

The grid's build-volume clamp is now widened by the edit's growth, so the
grid extends below the plate as far as the edit needs.

Checks
------
1  fillet(1.5) on the issue's box: positive below it, zero at its bottom
   face, no clipping warning
2  fillet then shell on a box sitting ON the plate: the bottom wall is
   there (solid, then hollow above it)
3  offset(+1) on a box on the plate: the grown surface is 1 below the plate
4  the shelled part exports as a closed STL whose bottom is below the plate

Usage
-----
    python Tests/test_issue174_grid_plate.py
"""

import contextlib
import io
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import taichi as ti

ti.init(arch=ti.gpu, offline_cache=True, log_level=ti.ERROR)

from fluidform.marching_cubes import MarchingCubes
from fluidform.primitives import Box
from fluidform.scene_renderer import BuildVolume, Scene

PASS = "\033[32mPASS\033[0m"
FAIL = "\033[31mFAIL\033[0m"

_failures: list[str] = []


def _assert(cond: bool, name: str, detail: str = "") -> None:
    if cond:
        print(f"  {PASS}  {name}")
    else:
        msg = f"{name}: {detail}" if detail else name
        print(f"  {FAIL}  {msg}")
        _failures.append(msg)


@ti.kernel
def _probe(s: ti.template(), pts: ti.types.ndarray(dtype=ti.math.vec3, ndim=1),
           out: ti.types.ndarray(dtype=ti.f32, ndim=1)):
    for i in pts:
        out[i] = s.sample_sdf_grid(pts[i])


def _column(s, x, z, ys):
    pts = np.array([[x, y, z] for y in ys], np.float32)
    out = np.zeros(len(pts), np.float32)
    _probe(s, pts, out)
    return out


def _scene(center_y):
    # Box bounds are half-extents: 36 x 4 x 16, bottom face at center_y - 2.
    s = Scene(headless=True, res=(32, 32),
              build_volume=BuildVolume(center=[0, 15, 0], size=[48, 30, 24]),
              objects=[Box(center=ti.Vector([-4.0, center_y, 0.0]), bounds=ti.Vector([18.0, 2.0, 8.0]))])
    s.sync_objects_to_gpu()
    return s


def _edit(fn):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        fn()
    return buf.getvalue()


def test_fillet_issue_repro():
    print("\n[1 fillet(1.5), box 1 mm above the plate (the issue's repro)]")
    s = _scene(3.0)                       # bottom face at y = 1
    log = _edit(lambda: s.fillet(1.5))
    _assert("clipped" not in log, "no clipping warning", log.strip())
    ys = np.array([-0.5, 0.0, 0.5, 1.0, 1.5])
    d = _column(s, -9.0, -4.0, ys)
    _assert(np.all(d[:3] > 0), "below the box is outside (was ~ -2.6)", f"{d.round(3)}")
    _assert(abs(d[3]) < 0.05, "surface at the bottom face (y = 1)", f"{d[3]:.3f}")
    _assert(np.allclose(d, 1.0 - ys, atol=0.05), "distances along the column are true distances",
            f"{d.round(3)} vs {(1.0 - ys).round(3)}")


def test_fillet_then_shell_on_plate():
    print("\n[2 fillet(1.5) then shell(1.2), box ON the plate]")
    s = _scene(2.0)                       # bottom face at y = 0
    log = _edit(lambda: (s.fillet(1.5), s.shell(1.2)))
    _assert("clipped" not in log, "no clipping warning", log.strip())
    lo, _ = s.grid_bounds()
    _assert(lo[1] <= -1.5 + 1e-3, "the grid reaches below the plate by the edit's growth",
            f"grid min y {lo[1]:.3f}")
    ys = np.arange(-1.0, 5.0, 0.1)
    d = _column(s, -9.0, -4.0, ys)
    inside = d < 0
    runs = int(np.count_nonzero(inside[1:] & ~inside[:-1]) + inside[0])
    _assert(runs == 2, "two walls (bottom and top) along a vertical line", f"{runs} solid runs")
    _assert(d[np.argmin(np.abs(ys))] < 0, "bottom wall solid at the plate",
            f"{d[np.argmin(np.abs(ys))]:.3f}")
    _assert(d[np.argmin(np.abs(ys - 2.0))] > 0, "hollow in the middle")


def test_offset_on_plate():
    print("\n[3 offset(+1), box ON the plate]")
    s = _scene(2.0)
    log = _edit(lambda: s.offset(1.0))
    _assert("clipped" not in log, "no clipping warning", log.strip())
    d = _column(s, -9.0, -4.0, np.array([-1.5, -1.0, -0.5]))
    _assert(d[0] > 0 and abs(d[1]) < 0.05 and d[2] < 0, "grown surface 1 below the plate",
            f"{d.round(3)}")


def test_shell_stl_closed():
    print("\n[4 shelled part on the plate exports closed]")
    s = _scene(2.0)
    _edit(lambda: s.shell(1.2))
    path = os.path.join(tempfile.mkdtemp(), "shell.stl")
    mesh = MarchingCubes.export_sdf_to_stl(s, path, resolution=128)
    _assert(mesh is not None, "a mesh is written")
    if mesh is None:
        return
    _assert(mesh.is_watertight, "watertight")
    _assert(mesh.body_count == 2, "outside and void surfaces", f"{mesh.body_count} bodies")
    _assert(abs(mesh.bounds[0][1] + 0.6) < 0.1, "bottom of the wall is 0.6 below the plate",
            f"min y {mesh.bounds[0][1]:.3f}")


def main() -> int:
    test_fillet_issue_repro()
    test_fillet_then_shell_on_plate()
    test_offset_on_plate()
    test_shell_stl_closed()
    print()
    if _failures:
        print(f"FAILED: {len(_failures)} test(s) failed:")
        for f in _failures:
            print(f"  - {f}")
        return 1
    print("All tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
