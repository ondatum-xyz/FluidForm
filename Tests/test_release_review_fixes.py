#!/usr/bin/env python3
"""
test_release_review_fixes.py — fixes from the pre-release review
================================================================
1  tile(count_*=n) and apply_pattern_grid make exactly n copies for odd and
   even n (an even count made n + 1), and the IR bounds hold every copy
2  A disabled object is still disabled after save_scene / load_scene
3  PointCloud(color=...) is accepted and means the same as theme_color=
4  lookup_thread and list_threads import from the top-level package
5  HexPrism and Vesica aabb_hint contain the solid
6  push_undo_state() after a change: undo() steps back, redo() forward

Run:
    python Tests/run_tests.py release_review_fixes
    python Tests/test_release_review_fixes.py
"""

import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np

import fluidform
from fluidform import Scene, Sphere, HexPrism, Vesica, PointCloud
from fluidform.scene_io import save_scene, load_scene
from fluidform.ir import analysis

PASS, FAIL = "\033[32mPASS\033[0m", "\033[31mFAIL\033[0m"
_failures = 0


def _assert(cond, label, detail=""):
    global _failures
    if cond:
        print(f"  {PASS} {label}")
    else:
        _failures += 1
        print(f"  {FAIL} {label}  {detail}")


def _copies_along_x(obj, span=30.0, n=6001):
    """Number of separate solid runs along the X axis, and their extent."""
    x = np.linspace(-span, span, n)
    pts = np.stack([x, np.zeros_like(x), np.zeros_like(x)], axis=-1)
    inside = np.asarray(obj.evaluate(pts)).ravel() <= 0.0
    runs = int(np.count_nonzero(inside[1:] & ~inside[:-1]) + (1 if inside[0] else 0))
    xs = x[inside]
    return runs, (float(xs.min()), float(xs.max()))


def test_repeat_counts():
    print("\n1  tile / apply_pattern_grid make exactly `count` copies")
    for count in (1, 2, 3, 4, 5):
        tiled = Sphere((0, 0, 0), 1.0).tile(period_x=4.0, count_x=count)
        runs, (lo, hi) = _copies_along_x(tiled)
        _assert(runs == count, f"tile(count_x={count}) makes {count}", f"got {runs}")
        box = analysis.bounds(tiled._ir_snapshot()())
        _assert(box[0][0] <= lo + 1e-3 and box[1][0] >= hi - 1e-3,
                f"tile(count_x={count}) bounds hold every copy",
                f"solid {lo:.2f}..{hi:.2f}, bounds {box[0][0]:.2f}..{box[1][0]:.2f}")

        grid = Sphere((0, 0, 0), 1.0).apply_pattern_grid((4.0, 4.0, 4.0), (count, 1, 1))
        runs, (lo, hi) = _copies_along_x(grid)
        _assert(runs == count, f"apply_pattern_grid(count={count}) makes {count}", f"got {runs}")
        box = analysis.bounds(grid._ir_snapshot()())
        _assert(box[0][0] <= lo + 1e-3 and box[1][0] >= hi - 1e-3,
                f"apply_pattern_grid(count={count}) bounds hold every copy",
                f"solid {lo:.2f}..{hi:.2f}, bounds {box[0][0]:.2f}..{box[1][0]:.2f}")


def test_enabled_roundtrip():
    print("\n2  Disabled objects stay disabled through a scene file")
    on, off = Sphere((0, 0, 0), 1.0), Sphere((3, 0, 0), 1.0)
    off.enabled = False
    scene = Scene(objects=[on, off], headless=True)
    path = os.path.join(tempfile.mkdtemp(prefix="ff_review_"), "scene.json")
    save_scene(scene, path)
    loaded = load_scene(path, headless=True)
    states = [bool(o.enabled) for o in loaded.objects]
    _assert(states == [True, False], "enabled flags reload as saved", f"got {states}")


def test_point_cloud_color():
    print("\n3  PointCloud(color=...)")
    try:
        cloud = PointCloud(16, color=(0.2, 0.4, 0.6))
        got = tuple(round(float(c), 3) for c in cloud.material.color)
        _assert(got == (0.2, 0.4, 0.6), "color= sets the material colour", f"got {got}")
    except TypeError as exc:
        _assert(False, "color= is accepted", str(exc))
    themed = PointCloud(16, theme_color=(0.9, 0.1, 0.1))
    got = tuple(round(float(c), 3) for c in themed.material.color)
    _assert(got == (0.9, 0.1, 0.1), "theme_color= still works", f"got {got}")


def test_thread_helpers_exported():
    print("\n4  Thread tables from the top-level package")
    from fluidform import lookup_thread, list_threads
    _assert("lookup_thread" in fluidform.__all__ and "list_threads" in fluidform.__all__,
            "both are in fluidform.__all__")
    _assert(lookup_thread("M10") is not None and len(list_threads()) > 0,
            "lookup_thread('M10') and list_threads() answer")


def _solid_extent(obj, span=3.0, n=121):
    g = np.linspace(-span, span, n)
    pts = np.stack(np.meshgrid(g, g, g, indexing="ij"), axis=-1).reshape(-1, 3)
    inside = pts[np.asarray(obj.evaluate(pts)).ravel() <= 0.0]
    return inside.min(axis=0), inside.max(axis=0)


def test_aabb_hints():
    print("\n5  aabb_hint contains the solid")
    for obj in (HexPrism((0, 0, 0), 1.0, 1.0), Vesica((0, 0, 0), 1.0, 0.5)):
        lo, hi = _solid_extent(obj)
        hlo, hhi = obj.aabb_hint()
        ok = bool(np.all(np.asarray(hlo) <= lo + 1e-6) and np.all(np.asarray(hhi) >= hi - 1e-6))
        _assert(ok, f"{type(obj).__name__}", f"solid {lo}..{hi}, hint {hlo}..{hhi}")


def test_undo_redo():
    print("\n6  push_undo_state() after a change")
    ball = Sphere((0, 0, 0), 1.0)
    scene = Scene(objects=[ball], headless=True)
    ball.center = (2.0, 0.0, 0.0)
    scene.sync_objects_to_gpu()
    scene.push_undo_state()
    _assert(scene.undo() and abs(float(ball.center[0])) < 1e-6, "undo() restores the first position",
            f"x = {float(ball.center[0])}")
    _assert(scene.redo() and abs(float(ball.center[0]) - 2.0) < 1e-6, "redo() re-applies the move",
            f"x = {float(ball.center[0])}")


def main():
    test_repeat_counts()
    test_enabled_roundtrip()
    test_point_cloud_color()
    test_thread_helpers_exported()
    test_aabb_hints()
    test_undo_redo()
    print(f"\n{'All passed' if _failures == 0 else f'{_failures} failed'}")
    return 1 if _failures else 0


if __name__ == "__main__":
    sys.exit(main())
