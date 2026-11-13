#!/usr/bin/env python3
"""
test_issue59_sdf_cache_sah.py — Issue #59 regressions: persistent SDF-cache
preference + cost-weighted SAH BVH build.

Background
----------
Issue #59: scenes of many spatially-overlapping loop-based custom primitives
rendered at ~0.3 fps because (1) sync_objects_to_gpu() unconditionally forced
use_sdf_cache back to 0 — there was no way to opt in to the O(1)-per-step
grid path, and even the controls-panel toggle was silently stomped by the
next scene edit or render-tier switch; and (2) the BVH's axis-median split
had no notion of split quality or per-object evaluation cost.

Covers:
  A — Scene(sdf_cache=True) kwarg / scene.sdf_cache property persistence
      across sync_objects_to_gpu(), replace_objects() and set_render_tier().
  B — voxel ops (_require_grid) pin the preference so grid-only geometry
      isn't silently dropped by a later sync.
  C — SAH BVH structural invariants: every object reachable exactly once,
      child AABBs contained in parents, and tree depth ≤ 15 (the GPU
      traversal stack in scene_sdf_with_id_bvh is 16 deep and silently
      drops the far child on overflow) — including on the issue's
      pathological fully-overlapping-AABB scenes and at max_objects.
  D — near-equal-cost splits tie-break toward balance (fully-overlapping
      scenes must not degrade into a 1-vs-(n-1) chain).
  E — _estimate_sdf_cost: sdf_cost_hint respected, grid-backed and fluid
      defaults above standard primitives.
  F — _collect_grid_objects warns past 32 entries (ti.static unroll
      compile-time blow-up, issue #59 finding 5).

Usage
-----
    python Tests/test_issue59_sdf_cache_sah.py
    python -m pytest Tests/test_issue59_sdf_cache_sah.py -v
"""

import math
import random
import sys
import os
import warnings

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import taichi as ti

ti.init(arch=ti.cpu, offline_cache=False)

from fluidform.primitives import Box, Sphere, Cylinder
from fluidform.scene_renderer import (
    Scene,
    _collect_grid_objects,
    _estimate_sdf_cost,
)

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


def _walk_bvh(scene):
    """Return (sorted leaf ids, max depth) while asserting containment."""
    nodes = scene.temp_nodes
    root = scene.root_idx[None]
    leaves, max_depth = [], 0
    stack = [(root, 0)]
    visited = set()
    while stack:
        idx, d = stack.pop()
        assert idx not in visited, f"cycle at node {idx}"
        visited.add(idx)
        max_depth = max(max_depth, d)
        node = nodes[idx]
        if node['id'] >= 0:
            leaves.append(node['id'])
        else:
            stack.append((node['left'], d + 1))
            stack.append((node['right'], d + 1))
        for c in (node['left'], node['right']):
            if c >= 0:
                ch = nodes[c]
                for k in range(3):
                    assert ch['min'][k] >= node['min'][k] - 1e-4, "child min escapes parent"
                    assert ch['max'][k] <= node['max'][k] + 1e-4, "child max escapes parent"
    return sorted(leaves), max_depth


# ---------------------------------------------------------------------------
# Section A — sdf_cache preference persistence
# ---------------------------------------------------------------------------
def test_a_sdf_cache_persistence():
    print("\n[A] sdf_cache preference persistence")

    s = Scene(objects=[Sphere(center=(0.0, 0.0, 0.0), radius=2.0)],
              headless=True, sdf_cache=True)
    _assert(s.use_sdf_cache[None] == 1, "A1 Scene(sdf_cache=True) enables the GPU flag")
    _assert(s.sdf_cache is True, "A2 property getter reflects the preference")

    s.add_object(Box(center=(3.0, 0.0, 0.0), bounds=(1.0, 1.0, 1.0)))
    _assert(s.use_sdf_cache[None] == 1, "A3 opt-in survives add_object/sync_objects_to_gpu")

    s.set_render_mode(1)
    _assert(s.use_sdf_cache[None] == 1, "A4 opt-in survives a render-mode switch")
    s.set_render_mode(0)

    s._scene_dirty = False
    s.sdf_cache = False
    _assert(s.use_sdf_cache[None] == 0, "A5 property setter disables the GPU flag")
    _assert(s._scene_dirty, "A6 toggling resets RT accumulation (_scene_dirty)")

    s.add_object(Sphere(center=(-3.0, 0.0, 0.0), radius=1.0))
    _assert(s.use_sdf_cache[None] == 0, "A7 off preference is sticky across sync")

    s2 = Scene(objects=[Sphere(center=(0.0, 0.0, 0.0), radius=2.0)], headless=True)
    _assert(s2.use_sdf_cache[None] == 0 and s2.sdf_cache is False,
            "A8 default stays off (crisp analytic path preserved)")
    s2.sdf_cache = True
    s2.replace_objects(s2.objects + [Box(center=(2.0, 0.0, 0.0), bounds=(1.0, 1.0, 1.0))])
    _assert(s2.use_sdf_cache[None] == 1, "A9 property opt-in survives replace_objects")


# ---------------------------------------------------------------------------
# Section B — voxel ops pin the preference
# ---------------------------------------------------------------------------
def test_b_require_grid_pins_pref():
    print("\n[B] _require_grid pins the preference")
    s = Scene(objects=[Sphere(center=(0.0, 0.0, 0.0), radius=2.0)], headless=True)
    _assert(s.use_sdf_cache[None] == 0, "B1 cache off before voxel op")
    s.offset(0.1)
    _assert(s.use_sdf_cache[None] == 1, "B2 voxel op enables the cache")
    s.sync_objects_to_gpu()
    _assert(s.use_sdf_cache[None] == 1,
            "B3 sync after voxel op keeps the cache on (grid is source of truth)")


# ---------------------------------------------------------------------------
# Section C — SAH BVH structural invariants
# ---------------------------------------------------------------------------
def test_c_bvh_invariants():
    print("\n[C] SAH BVH structural invariants")

    # C1: the issue's pathological case — fully-overlapping AABBs.
    s = Scene(objects=[Sphere(center=(0.0, 0.0, 0.0), radius=5.0) for _ in range(18)],
              headless=True)
    leaves, depth = _walk_bvh(s)
    _assert(leaves == list(range(18)), "C1 fully-overlapping: every object is a leaf exactly once")
    _assert(depth <= 15, "C2 fully-overlapping: depth within GPU stack", f"depth={depth}")

    # C3: mixed random scene.
    random.seed(42)
    objs = []
    for i in range(60):
        c = (random.uniform(-20, 20), random.uniform(-20, 20), random.uniform(-20, 20))
        if i % 3 == 0:
            objs.append(Box(center=c, bounds=(random.uniform(0.5, 8),) * 3))
        elif i % 3 == 1:
            objs.append(Sphere(center=c, radius=random.uniform(0.5, 8)))
        else:
            objs.append(Cylinder(radius=random.uniform(0.5, 4),
                                 height=random.uniform(1, 8), center=c))
    s2 = Scene(objects=objs, headless=True)
    leaves2, depth2 = _walk_bvh(s2)
    _assert(leaves2 == list(range(60)), "C3 mixed scene: every object is a leaf exactly once")
    _assert(depth2 <= 15, "C4 mixed scene: depth within GPU stack", f"depth={depth2}")

    # C5: nested boxes (chain bait for a greedy SAH) at max_objects.
    s3 = Scene(objects=[Box(center=(0.0, 0.0, 0.0), bounds=(1.1 ** i,) * 3)
                        for i in range(128)], headless=True)
    leaves3, depth3 = _walk_bvh(s3)
    _assert(leaves3 == list(range(128)), "C5 128 nested boxes: every object is a leaf exactly once")
    _assert(depth3 <= 15, "C6 128 nested boxes: depth within GPU stack", f"depth={depth3}")


# ---------------------------------------------------------------------------
# Section D — tie-break toward balance
# ---------------------------------------------------------------------------
def test_d_tiebreak_balance():
    print("\n[D] equal-cost splits stay balanced")
    n = 32
    s = Scene(objects=[Sphere(center=(0.0, 0.0, 0.0), radius=4.0) for _ in range(n)],
              headless=True)
    _, depth = _walk_bvh(s)
    balanced = math.ceil(math.log2(n))
    _assert(depth <= balanced + 1,
            "D1 fully-overlapping scene keeps ~median-balanced depth",
            f"depth={depth}, balanced={balanced}")


# ---------------------------------------------------------------------------
# Section E — per-object cost estimates
# ---------------------------------------------------------------------------
def test_e_cost_estimates():
    print("\n[E] _estimate_sdf_cost")
    sphere = Sphere(center=(0.0, 0.0, 0.0), radius=1.0)
    _assert(_estimate_sdf_cost(sphere) == 1.0, "E1 standard primitive costs 1")

    hinted = Sphere(center=(0.0, 0.0, 0.0), radius=1.0)
    hinted.sdf_cost_hint = 86
    _assert(_estimate_sdf_cost(hinted) == 86.0, "E2 sdf_cost_hint respected")

    class _FakeLoopPrimitive:
        direct_sdf = True
    _assert(_estimate_sdf_cost(_FakeLoopPrimitive()) > 1.0,
            "E3 direct_sdf objects weighted above standard primitives")


# ---------------------------------------------------------------------------
# Section F — grid-object unroll warning
# ---------------------------------------------------------------------------
def test_f_unroll_warning():
    print("\n[F] >32 grid-backed objects warns")

    class _FakeDirect:
        direct_sdf = True

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _collect_grid_objects([_FakeDirect() for _ in range(32)])
        _assert(len(caught) == 0, "F1 32 grid-backed objects: no warning")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _collect_grid_objects([_FakeDirect() for _ in range(33)])
        _assert(len(caught) == 1 and "compile time" in str(caught[0].message),
                "F2 33 grid-backed objects: compile-time warning emitted")


def main() -> int:
    test_a_sdf_cache_persistence()
    test_b_require_grid_pins_pref()
    test_c_bvh_invariants()
    test_d_tiebreak_balance()
    test_e_cost_estimates()
    test_f_unroll_warning()
    print()
    if _failures:
        print(f"{len(_failures)} FAILURE(S)")
        return 1
    print("ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
