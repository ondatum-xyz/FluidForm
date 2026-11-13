#!/usr/bin/env python3
"""
test_scene_object_helpers.py — Scene.add_object / remove_object / replace_object.

Covers GitHub issue #9: add_object/remove_object/replace_object helpers
that wrap sync_objects_to_gpu() (and therefore the BVH-dirty / RT
accumulation-restart machinery already driven by _scene_dirty) so callers
don't have to remember to call sync_objects_to_gpu() manually.

Usage
-----
    python Tests/test_scene_object_helpers.py
    python -m pytest Tests/test_scene_object_helpers.py -v
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import taichi as ti

ti.init(arch=ti.cpu, offline_cache=False)

from fluidform.primitives import Sphere, Box
from fluidform.scene_renderer import Scene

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


def _make_scene(objects: list) -> Scene:
    return Scene(
        name="test_scene_object_helpers",
        res=(64, 64),
        objects=objects,
        headless=True,
    )


def test_add_object():
    print("\n[test_add_object]")
    sphere = Sphere(radius=1.0, center=[0.0, 0.0, 0.0])
    scene = _make_scene([sphere])

    box = Box(center=[3.0, 0.0, 0.0], bounds=ti.Vector([1.0, 1.0, 1.0]))
    scene.add_object(box)

    _assert(len(scene.objects) == 2, "object appended", f"got {len(scene.objects)}")
    _assert(scene.objects[1] is box, "new object is at the end")
    _assert(scene.num_objects[None] == 2, "num_objects synced to GPU", f"got {scene.num_objects[None]}")
    _assert(scene._bvh_dirty, "sync_objects_to_gpu() marks BVH dirty so it rebuilds next render")


def test_add_object_at_capacity_raises():
    print("\n[test_add_object_at_capacity_raises]")
    sphere = Sphere(radius=1.0, center=[0.0, 0.0, 0.0])
    scene = _make_scene([sphere])
    scene.max_objects = 1  # shrink capacity for the test

    raised = False
    try:
        scene.add_object(Box(center=[0.0, 0.0, 0.0], bounds=ti.Vector([1.0, 1.0, 1.0])))
    except ValueError:
        raised = True
    _assert(raised, "add_object raises ValueError when scene is full")
    _assert(len(scene.objects) == 1, "object list unchanged after failed add")


def test_remove_object():
    print("\n[test_remove_object]")
    a = Sphere(radius=1.0, center=[0.0, 0.0, 0.0])
    b = Sphere(radius=1.0, center=[1.0, 0.0, 0.0])
    c = Sphere(radius=1.0, center=[2.0, 0.0, 0.0])
    scene = _make_scene([a, b, c])

    scene.remove_object(1)

    _assert(len(scene.objects) == 2, "object removed", f"got {len(scene.objects)}")
    _assert(scene.objects == [a, c], "remaining objects in order")
    _assert(scene.num_objects[None] == 2, "num_objects synced to GPU", f"got {scene.num_objects[None]}")


def test_remove_object_adjusts_picked_id():
    print("\n[test_remove_object_adjusts_picked_id]")
    a = Sphere(radius=1.0, center=[0.0, 0.0, 0.0])
    b = Sphere(radius=1.0, center=[1.0, 0.0, 0.0])
    c = Sphere(radius=1.0, center=[2.0, 0.0, 0.0])

    # Removing the picked object clears the selection.
    scene = _make_scene([a, b, c])
    scene.picked_object_id = 1
    scene.picked_object = b
    scene.remove_object(1)
    _assert(scene.picked_object_id == -1, "picked_object_id cleared when picked object removed")
    _assert(scene.picked_object is None, "picked_object cleared when picked object removed")

    # Removing an object before the picked index shifts it down.
    scene2 = _make_scene([a, b, c])
    scene2.picked_object_id = 2
    scene2.picked_object = c
    scene2.remove_object(0)
    _assert(scene2.picked_object_id == 1, "picked_object_id decremented", f"got {scene2.picked_object_id}")
    _assert(scene2.objects[scene2.picked_object_id] is c, "picked_object_id still points at the picked object")


def test_replace_object():
    print("\n[test_replace_object]")
    a = Sphere(radius=1.0, center=[0.0, 0.0, 0.0])
    b = Sphere(radius=1.0, center=[1.0, 0.0, 0.0])
    scene = _make_scene([a, b])

    box = Box(center=[1.0, 0.0, 0.0], bounds=ti.Vector([1.0, 1.0, 1.0]))
    scene.replace_object(1, box)

    _assert(len(scene.objects) == 2, "object count unchanged")
    _assert(scene.objects[0] is a, "untouched object left in place")
    _assert(scene.objects[1] is box, "object at index replaced")
    _assert(scene.num_objects[None] == 2, "num_objects synced to GPU", f"got {scene.num_objects[None]}")


def test_add_then_render_no_crash():
    """add_object followed by a render shouldn't crash or leave a stale scene: the new box is drawn."""
    print("\n[test_add_then_render_no_crash]")
    try:
        from fluidform.ir import wgsl_run
        if not wgsl_run.available():
            raise ImportError
    except Exception:
        print("  [SKIP] wgpu unavailable")
        return
    sphere = Sphere(radius=1.0, center=[0.0, 0.0, 0.0])
    scene = _make_scene([sphere])
    cam = ((0.0, 0.0, -15.0), (0.0, 0.0, 0.0))
    before = scene.render_image(samples=4, seed=0, backend="wgsl", camera=cam)

    box = Box(center=[3.0, 0.0, 0.0], bounds=ti.Vector([1.0, 1.0, 1.0]))
    scene.add_object(box)

    ok, detail = True, ""
    try:
        after = scene.render_image(samples=4, seed=0, backend="wgsl", camera=cam)
    except Exception as e:
        ok, detail = False, str(e)
    _assert(ok, "render succeeds after add_object", detail)
    if ok:
        changed = float((np.abs(after - before).max(axis=2) > 0.02).mean())
        _assert(changed > 0.01, "the added box is in the picture", f"{100 * changed:.1f}% of pixels changed")


def main() -> int:
    test_add_object()
    test_add_object_at_capacity_raises()
    test_remove_object()
    test_remove_object_adjusts_picked_id()
    test_replace_object()
    test_add_then_render_no_crash()

    print()
    if _failures:
        print(f"FAILED: {len(_failures)} test(s) failed:")
        for f in _failures:
            print(f"  - {f}")
        return 1
    else:
        print("All tests passed.")
        return 0


if __name__ == "__main__":
    sys.exit(main())
