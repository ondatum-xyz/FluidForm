#!/usr/bin/env python3
"""
test_issue143_direct_sdf_cache.py — Issue #143: Direct mode with the SDF grid
==========================================================================
Direct (render_raster → render_raytrace_motion) drew sdf_cache scenes
wrong, and never drew grid edits made after the first frame:

- a grid-only hit took its object id from the ray-culled BVH query, which
  only sees boxes ahead when the grid surface lies just outside the
  object's box (or well outside it, after offset/shell): background;
- its normal came from the analytic object against the grid's d_hit, and
  from taps 0.0005 apart on a field whose smoothstep interpolation is flat
  at every voxel corner: black faces and moiré;
- the grid sample was gated on ti.static(self._sdf_cache_pref), so a
  kernel compiled with the cache off never saw a later grid edit.

1  Box + sphere, cache on vs off: the same image (within a small tolerance)
2  A grid edit made after the first frame shows on the next one
3  offset(+2) on a cube draws the grown, rounded box, matching an
   analytic RoundedBox of the same size

Run:
    python Tests/run_tests.py issue143_direct_sdf_cache
    python Tests/test_issue143_direct_sdf_cache.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import taichi as ti

ti.init(arch=ti.cpu, offline_cache=False)

import numpy as np

from fluidform.primitives import Box, RoundedBox, Sphere
from fluidform.scene_renderer import Scene

PASS = "\033[32mPASS\033[0m"
FAIL = "\033[31mFAIL\033[0m"
_failures = 0
RES = (160, 120)
EYE, LOOK = ti.Vector([10., 16., 36.]), ti.Vector([1., 0., 0.])


def _assert(cond, label, detail=""):
    global _failures
    if cond:
        print(f"  {PASS} {label}")
    else:
        _failures += 1
        print(f"  {FAIL} {label}  {detail}")


def _box_and_sphere():
    return [Box(center=ti.Vector([-6., 0., 0.]), bounds=ti.Vector([5., 5., 5.])),
            Sphere(center=ti.Vector([8., 0., 0.]), radius=5.)]


def _frame(scene):
    scene.render_raster(EYE, LOOK, 1)
    return scene.pixels_accum.to_numpy().copy()


def _differs(a, b, tol=0.15):
    """Fraction of pixels whose largest channel difference exceeds tol."""
    return float((np.abs(a - b).max(axis=-1) > tol).mean())


def test_cache_matches_analytic():
    print("\n1  Cache on vs off: the same image")
    off = _frame(Scene(name="test_issue143_off", res=RES, headless=True, sdf_cache=False,
                       objects=_box_and_sphere()))
    on = _frame(Scene(name="test_issue143_on", res=RES, headless=True, sdf_cache=True,
                      objects=_box_and_sphere()))
    frac = _differs(on, off)
    _assert(frac < 0.01, "under 1% of pixels differ by more than 0.15 (was ~9-16%)", f"{100 * frac:.1f}%")


def test_edit_after_first_frame():
    print("\n2  A grid edit after the first frame shows")
    s = Scene(name="test_issue143_edit", res=RES, headless=True, objects=_box_and_sphere())
    before = _frame(s)
    s.offset(1.5)
    after = _frame(s)
    frac = _differs(after, before)
    _assert(frac > 0.02, "the grown objects change the image", f"{100 * frac:.1f}% changed")


def test_offset_draws_grown_box():
    print("\n3  offset(+2) draws the grown, rounded box")
    s = Scene(name="test_issue143_offset", res=RES, headless=True,
              objects=[Box(center=ti.Vector([0., 0., 0.]), bounds=ti.Vector([5., 5., 5.]))])
    s.offset(2.0)
    grown = _frame(s)
    ref = _frame(Scene(name="test_issue143_ref", res=RES, headless=True,
                       objects=[RoundedBox(center=ti.Vector([0., 0., 0.]),
                                           bounds=ti.Vector([7., 7., 7.]), radius=2.0)]))
    bg = ref[0, 0]
    covered = float((np.abs(ref - bg).max(axis=-1) > 0.05).mean())
    drawn = float((np.abs(grown - bg).max(axis=-1) > 0.05).mean())
    _assert(drawn > 0.2, "the box is drawn (it used to be blank)", f"{100 * drawn:.1f}% of pixels")
    _assert(abs(drawn - covered) < 0.01, "same silhouette as a RoundedBox of the grown size",
            f"{100 * drawn:.1f}% vs {100 * covered:.1f}%")
    frac = _differs(grown, ref)
    _assert(frac < 0.02, "and shaded the same", f"{100 * frac:.1f}% differ")


if __name__ == "__main__":
    test_cache_matches_analytic()
    test_edit_after_first_frame()
    test_offset_draws_grown_box()
    print(f"\n{'All passed' if _failures == 0 else f'{_failures} failure(s)'}")
    sys.exit(1 if _failures else 0)
