#!/usr/bin/env python3
"""
test_csg_sync_hazard.py — deep CSG chains stay valid for direct .SDF
sampling, and are only rejected once actually synced to a GPU Scene.

Covers the guard relocation in GeometryObject._record_csg_sync_hazard /
SceneRenderer.sync_objects_to_gpu: union()/subtraction()/intersection()
used to raise immediately the moment a second op was chained onto an
already-composed object, or an already-composed operand was passed in —
even for callers (e.g. Lander's cad/fluidform port) that only ever sample
the composed .SDF closure directly and never add the object to a Scene.
That's too strict: the .SDF composition itself is correct to arbitrary
depth, only the GPU obj_buffer encoding (one base + one aux + one op per
object) can't represent it. The guard now defers to sync time.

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
        chain = a.union(b, 0.1).union(c, 0.1).union(d, 0.1)
        _assert(True, "3-deep union() chain composes without raising")
    except ValueError as e:
        _assert(False, "3-deep union() chain composes without raising", str(e))
        return

    _assert(getattr(chain, "_csg_sync_error", None) is not None,
            "chained object is flagged with a pending _csg_sync_error")


def test_deep_chain_sdf_samples_correctly():
    """The composed .SDF closure must still be sampleable and correct."""
    print("\n[test_deep_chain_sdf_samples_correctly]")
    a = Sphere(radius=1.0, center=[0.0, 0.0, 0.0])
    b = Sphere(radius=1.0, center=[1.5, 0.0, 0.0])
    c = Sphere(radius=1.0, center=[3.0, 0.0, 0.0])
    chain = a.union(b, 0.1).union(c, 0.1)

    field = ti.field(dtype=ti.f32, shape=(3,))

    @ti.kernel
    def sample():
        field[0] = chain.SDF(ti.Vector([0.0, 0.0, 0.0]))    # inside a
        field[1] = chain.SDF(ti.Vector([3.0, 0.0, 0.0]))    # inside c
        field[2] = chain.SDF(ti.Vector([100.0, 0.0, 0.0]))  # far outside all

    sample()
    vals = field.to_numpy()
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
        result = fresh.subtraction(composed_operand, 0.1)
        _assert(True, "subtraction() with a composed operand composes without raising")
    except ValueError as e:
        _assert(False, "subtraction() with a composed operand composes without raising", str(e))
        return

    _assert(getattr(result, "_csg_sync_error", None) is not None,
            "object composed with a composed operand is flagged with a pending _csg_sync_error")


def test_chained_object_raises_on_scene_sync():
    """Adding a chained object to a Scene must raise once it's actually
    synced to the GPU — this is where the old composition-time guard's
    protection now lives."""
    print("\n[test_chained_object_raises_on_scene_sync]")
    a = Sphere(radius=1.0, center=[0.0, 0.0, 0.0])
    b = Sphere(radius=1.0, center=[1.5, 0.0, 0.0])
    c = Sphere(radius=1.0, center=[3.0, 0.0, 0.0])
    chain = a.union(b, 0.1).union(c, 0.1)

    try:
        Scene(name="test_csg_sync_hazard", res=(32, 32), objects=[chain], headless=True)
    except ValueError as e:
        _assert("GPU scene" in str(e) or "sync" in str(e).lower(),
                "Scene construction (which syncs) raises ValueError for a chained object",
                str(e))
        return
    _assert(False, "Scene construction (which syncs) raises ValueError for a chained object",
            "no exception was raised")


def test_composed_operand_raises_on_scene_sync():
    """Same as above, for the composed-operand case."""
    print("\n[test_composed_operand_raises_on_scene_sync]")
    a = Sphere(radius=1.0, center=[0.0, 0.0, 0.0])
    b = Sphere(radius=1.0, center=[1.5, 0.0, 0.0])
    composed_operand = a.union(b, 0.1)
    fresh = Box(center=[0.0, 0.0, 0.0], bounds=ti.Vector([0.5, 0.5, 0.5]))
    result = fresh.subtraction(composed_operand, 0.1)

    try:
        Scene(name="test_csg_sync_hazard_operand", res=(32, 32), objects=[result], headless=True)
    except ValueError as e:
        _assert("GPU scene" in str(e) or "sync" in str(e).lower(),
                "Scene construction raises ValueError for a composed-operand object",
                str(e))
        return
    _assert(False, "Scene construction raises ValueError for a composed-operand object",
            "no exception was raised")


def test_single_op_object_syncs_fine():
    """Sanity check: an object with exactly one CSG op is unaffected and
    still syncs cleanly (no false positives from the relocated guard)."""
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
    test_chained_object_raises_on_scene_sync()
    test_composed_operand_raises_on_scene_sync()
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
