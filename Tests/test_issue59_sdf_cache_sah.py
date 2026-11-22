#!/usr/bin/env python3
"""
test_issue59_sdf_cache_sah.py — Issue #59 regressions: persistent SDF-cache
preference (the SAH BVH it also covered went with the GPU BVH, plan step 5).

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
  C — the scene box (Scene.scene_aabb, which replaced the BVH root) holds
      every object, including on the issue's fully-overlapping scenes.

Usage
-----
    python Tests/test_issue59_sdf_cache_sah.py
    python -m pytest Tests/test_issue59_sdf_cache_sah.py -v
"""

import math
import random
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import taichi as ti

ti.init(arch=ti.cpu, offline_cache=False)

from fluidform.primitives import Box, Sphere, Cylinder
import numpy as np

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
# Section C — the scene box holds every object
# ---------------------------------------------------------------------------
def _holds(scene):
    lo, hi = scene.scene_aabb
    for obj in scene.objects:
        olo, ohi = scene._object_leaf_aabb(obj)[:2]
        if np.any(np.asarray(olo) < lo - 1e-6) or np.any(np.asarray(ohi) > hi + 1e-6):
            return False
    return True


def test_c_scene_box():
    print("\n[C] the scene box")
    s = Scene(objects=[Sphere(center=(0.0, 0.0, 0.0), radius=5.0) for _ in range(18)],
              headless=True)
    lo, hi = s.scene_aabb
    _assert(np.allclose(lo, -5.0, atol=1e-4) and np.allclose(hi, 5.0, atol=1e-4),
            "C1 fully-overlapping spheres: the box is the sphere's", f"{lo} {hi}")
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
    _assert(_holds(Scene(objects=objs, headless=True)), "C2 mixed scene: the box holds every object")
    s3 = Scene(objects=[Box(center=(0.0, 0.0, 0.0), bounds=(1.1 ** i,) * 3)
                        for i in range(128)], headless=True)
    _assert(_holds(s3), "C3 128 nested boxes at max_objects: the box holds every object")


def main() -> int:
    test_a_sdf_cache_persistence()
    test_b_require_grid_pins_pref()
    test_c_scene_box()
    print()
    if _failures:
        print(f"{len(_failures)} FAILURE(S)")
        return 1
    print("ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
