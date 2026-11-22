#!/usr/bin/env python3
"""
test_csg_sync_hazard.py — deep CSG chains compose, evaluate and render whole.

union()/subtraction()/intersection() once raised as soon as a second op was
chained onto a composed object (the GPU obj_buffer held one base + one aux +
one op per object), then deferred that error to Scene sync. Since plan step 5
every object renders through its IR, so a chain of any depth, or a composed
operand, composes, evaluates correctly and builds a Scene.

Usage
-----
    python Tests/test_csg_sync_hazard.py
    python -m pytest Tests/test_csg_sync_hazard.py -v
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import taichi as ti

ti.init(arch=ti.cpu, offline_cache=False)

import numpy as np

from fluidform import scene_sampling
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


def test_deep_chain_composition_does_not_raise():
    """Chaining union() three-deep must not raise at composition time."""
    print("\n[test_deep_chain_composition_does_not_raise]")
    a = Sphere(radius=1.0, center=[0.0, 0.0, 0.0])
    b = Sphere(radius=1.0, center=[1.5, 0.0, 0.0])
    c = Sphere(radius=1.0, center=[3.0, 0.0, 0.0])
    d = Sphere(radius=1.0, center=[4.5, 0.0, 0.0])

    try:
        a.union(b, 0.1).union(c, 0.1).union(d, 0.1)
        _assert(True, "3-deep union() chain composes without raising")
    except ValueError as e:
        _assert(False, "3-deep union() chain composes without raising", str(e))
        return


def test_deep_chain_sdf_samples_correctly():
    """The composed object evaluates correctly through its IR."""
    print("\n[test_deep_chain_sdf_samples_correctly]")
    a = Sphere(radius=1.0, center=[0.0, 0.0, 0.0])
    b = Sphere(radius=1.0, center=[1.5, 0.0, 0.0])
    c = Sphere(radius=1.0, center=[3.0, 0.0, 0.0])
    chain = a.union(b, 0.1).union(c, 0.1)

    vals = chain.evaluate(np.array([[0.0, 0.0, 0.0],      # inside a
                                    [3.0, 0.0, 0.0],      # inside c
                                    [100.0, 0.0, 0.0]]))  # far outside all
    _assert(vals[0] < 0.0, "point inside first sphere reads negative (inside)", f"got {vals[0]}")
    _assert(vals[1] < 0.0, "point inside third sphere reads negative (inside)", f"got {vals[1]}")
    _assert(vals[2] > 0.0, "far point reads positive (outside)", f"got {vals[2]}")


def test_composed_operand_composition_does_not_raise():
    """Passing an already-composed object as the operand must not raise
    at composition time either (the other half of the old guard)."""
    print("\n[test_composed_operand_composition_does_not_raise]")
    a = Sphere(radius=1.0, center=[0.0, 0.0, 0.0])
    b = Sphere(radius=1.0, center=[1.5, 0.0, 0.0])
    composed_operand = a.union(b, 0.1)

    fresh = Box(center=[0.0, 0.0, 0.0], bounds=ti.Vector([0.5, 0.5, 0.5]))
    try:
        fresh.subtraction(composed_operand, 0.1)
        _assert(True, "subtraction() with a composed operand composes without raising")
    except ValueError as e:
        _assert(False, "subtraction() with a composed operand composes without raising", str(e))
        return


def _renders_whole_tree(name, make):
    """The composition renders through its whole IR: the scene field has
    the same sign as the object's own evaluate everywhere it's clearly
    nonzero."""
    obj = make()
    try:
        scene = Scene(name=name, res=(32, 32), objects=[obj], headless=True,
                      build_volume=None, sdf_cache=False)
    except ValueError as e:
        _assert(False, f"{name}: Scene construction succeeds", str(e))
        return
    pts = np.random.default_rng(0).uniform(-3, 4, (4000, 3))
    got = scene_sampling.sample_points(scene, pts, backend="numpy")
    want = obj.evaluate(pts)
    far = np.abs(want) > 1e-3
    bad = int((np.sign(got[far]) != np.sign(want[far])).sum())
    _assert(bad == 0, f"{name}: renders the whole composition", f"{bad} sign mismatches")


def _chain():
    a = Sphere(radius=1.0, center=[0.0, 0.0, 0.0])
    b = Sphere(radius=1.0, center=[1.5, 0.0, 0.0])
    c = Sphere(radius=1.0, center=[3.0, 0.0, 0.0])
    return a.union(b, 0.1).union(c, 0.1)


def _composed_operand():
    a = Sphere(radius=1.0, center=[0.0, 0.0, 0.0])
    b = Sphere(radius=1.0, center=[1.5, 0.0, 0.0])
    fresh = Box(center=[0.0, 0.0, 0.0], bounds=ti.Vector([0.5, 0.5, 0.5]))
    return fresh.subtraction(a.union(b, 0.1), 0.1)


def test_chained_object_renders_whole():
    """A chained object used to be rejected at sync (the obj_buffer held
    one op). It now renders whole."""
    print("\n[test_chained_object_renders_whole]")
    _renders_whole_tree("chained", _chain)


def test_composed_operand_renders_whole():
    """Same as above, for the composed-operand case."""
    print("\n[test_composed_operand_renders_whole]")
    _renders_whole_tree("composed operand", _composed_operand)


def test_single_op_object_syncs_fine():
    """Sanity check: an object with exactly one CSG op is unaffected and
    builds a Scene cleanly."""
    print("\n[test_single_op_object_syncs_fine]")
    a = Sphere(radius=1.0, center=[0.0, 0.0, 0.0])
    b = Sphere(radius=1.0, center=[1.5, 0.0, 0.0])
    single = a.union(b, 0.1)

    try:
        Scene(name="test_csg_sync_hazard_single_op", res=(32, 32), objects=[single], headless=True)
        _assert(True, "Scene construction succeeds for a single-op object")
    except ValueError as e:
        _assert(False, "Scene construction succeeds for a single-op object", str(e))


def main():
    test_deep_chain_composition_does_not_raise()
    test_deep_chain_sdf_samples_correctly()
    test_composed_operand_composition_does_not_raise()
    test_chained_object_renders_whole()
    test_composed_operand_renders_whole()
    test_single_op_object_syncs_fine()

    print()
    if _failures:
        print(f"{FAIL} {len(_failures)} failure(s):")
        for f in _failures:
            print(f"  - {f}")
        sys.exit(1)
    print(f"{PASS} all tests passed")
    sys.exit(0)


if __name__ == "__main__":
    main()
