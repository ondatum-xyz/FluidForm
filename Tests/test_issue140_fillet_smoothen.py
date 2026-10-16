#!/usr/bin/env python3
"""
test_issue140_fillet_smoothen.py — Issue #140: fillet/smoothen do something
==========================================================================
Scene.smoothen() and fillet() chain grid offsets. _grid_offset subtracts a
constant, so the offsets cancelled exactly and the grid was left as it
was. They now re-distance the grid (jump flooding) between offsets.

1  Re-distancing a baked cube keeps it (the field near the surface is
   unchanged)
2  fillet(2) on a 10 mm cube gives the rounded box: grid matches the
   analytic rounded-box SDF near the surface, the corner is cut back
3  smoothen(-1.5) (opening) removes a 1 mm fin standing on a cube and
   keeps the cube
4  smoothen(+1.5) (closing) fills a 1 mm slot between two blocks

Run:
    python Tests/run_tests.py issue140_fillet_smoothen
    python Tests/test_issue140_fillet_smoothen.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import taichi as ti

ti.init(arch=ti.cpu, offline_cache=False)

import numpy as np

from fluidform.primitives import Box
from fluidform.scene_renderer import Scene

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


def _box(center, half):
    return Box(center=ti.Vector(list(center)), bounds=ti.Vector(list(half)))


def _grid(scene):
    """The grid and each voxel's world position."""
    lo, hi = scene.grid_bounds()
    n = scene.grid_res
    axes = [np.linspace(lo[a], hi[a], n[a]) for a in range(3)]
    return scene.sdf_grid.to_numpy(), axes


def _at(scene, p):
    """Grid value at the voxel nearest world point p."""
    g, axes = _grid(scene)
    idx = tuple(int(np.argmin(np.abs(axes[a] - p[a]))) for a in range(3))
    return float(g[idx])


def _box_sdf(P, half):
    q = np.abs(P) - half
    return (np.linalg.norm(np.maximum(q, 0.0), axis=-1)
            + np.minimum(q.max(axis=-1), 0.0))


def _band_error(scene, want_fn, band=1.5):
    g, axes = _grid(scene)
    X, Y, Z = np.meshgrid(*axes, indexing="ij")
    want = want_fn(np.stack([X, Y, Z], axis=-1))
    m = np.abs(want) < band
    return float(np.abs(g[m] - want[m]).max())


def _ready(scene):
    scene._require_grid()


def test_redistance_keeps_cube():
    print("\n1  Re-distancing keeps a cube")
    s = Scene(name="test_issue140_redist", headless=True, objects=[_box((0, 0, 0), (5, 5, 5))])
    _ready(s)
    s._grid_redistance()
    err = _band_error(s, lambda P: _box_sdf(P, 5.0))
    voxel = float(np.max(np.subtract(*s.grid_bounds()[::-1]))) / (s.grid_res[0] - 1)
    _assert(err < 1.5 * voxel, f"field near the surface matches the box (max err < {1.5 * voxel:.3f})",
            f"{err:.4f}")


def test_fillet():
    print("\n2  fillet(2) rounds a cube's edges")
    s = Scene(name="test_issue140_fillet", headless=True, objects=[_box((0, 0, 0), (5, 5, 5))])
    _ready(s)
    before = _at(s, (4.8, 4.8, 4.8))
    s.fillet(2.0)
    after = _at(s, (4.8, 4.8, 4.8))
    _assert(before < 0.0 < after, "the corner is cut back: inside before, outside after",
            f"before={before:.3f} after={after:.3f}")
    _assert(abs(after - (np.sqrt(3) * 1.8 - 2.0)) < 0.1, "corner distance matches a 2 mm round",
            f"{after:.3f} vs {np.sqrt(3) * 1.8 - 2.0:.3f}")
    err = _band_error(s, lambda P: _box_sdf(P, 3.0) - 2.0)
    _assert(err < 0.15, "grid matches the rounded-box SDF near the surface", f"max err {err:.3f}")
    _assert(abs(_at(s, (0, 0, 5.0))) < 0.1, "flat faces stay put", f"{_at(s, (0, 0, 5.0)):.3f}")
    _assert(s._grid_edits == ["fillet"], "recorded as a grid edit", f"{s._grid_edits}")


def test_open_removes_fin():
    print("\n3  smoothen(-1.5) removes a thin fin")
    s = Scene(name="test_issue140_open", headless=True,
              objects=[_box((0, 0, 0), (5, 5, 5)), _box((0, 0, 8), (0.5, 4, 3))])  # 1 mm fin on top
    _ready(s)
    _assert(_at(s, (0, 0, 8)) < 0.0, "before: the fin is solid")
    s.smoothen(-1.5)
    _assert(_at(s, (0, 0, 8)) > 0.0, "after: the fin is gone", f"{_at(s, (0, 0, 8)):.3f}")
    _assert(_at(s, (0, 0, 0)) < -4.0, "the cube stays", f"{_at(s, (0, 0, 0)):.3f}")


def test_close_fills_slot():
    print("\n4  smoothen(+1.5) fills a narrow slot")
    s = Scene(name="test_issue140_close", headless=True,
              objects=[_box((-3, 0, 0), (2.5, 5, 5)), _box((3, 0, 0), (2.5, 5, 5))])  # 1 mm slot at x=0
    _ready(s)
    _assert(_at(s, (0, 0, 0)) > 0.0, "before: the slot is open")
    s.smoothen(1.5)
    _assert(_at(s, (0, 0, 0)) < 0.0, "after: the slot is filled", f"{_at(s, (0, 0, 0)):.3f}")
    _assert(_at(s, (-8.0, 0, 0)) > 0.0, "outside stays outside", f"{_at(s, (-8.0, 0, 0)):.3f}")


if __name__ == "__main__":
    test_redistance_keeps_cube()
    test_fillet()
    test_open_removes_fin()
    test_close_fills_slot()
    print(f"\n{'All passed' if _failures == 0 else f'{_failures} failure(s)'}")
    sys.exit(1 if _failures else 0)
