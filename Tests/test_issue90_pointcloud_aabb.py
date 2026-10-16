#!/usr/bin/env python3
"""
test_issue90_pointcloud_aabb.py — Issue #90 regression: PointCloud's BVH
AABB no longer double-counts `center`.

Background
----------
PointCloud has a `center` attribute, but unlike Polyhedron/RevolutionSolid
(the grid-backed classes whose SDF actually applies center/orientation at
eval time) its SDF queries world-space points directly -- center is baked
into `self.points` at insertion (add_points) or expected already-baked
(load_from_numpy). `_build_bvh`'s grid-backed branch uses "has a `center`
attribute" as its signal for "bounds_min/bounds_max are local, re-offset by
center"; PointCloud used to store bounds in WORLD space while having
`center`, so _build_bvh added center a second time. For a PointCloud whose
`center` is far from the origin, every point ended up outside its own BVH
leaf -- not just a loose bound, but one that fails to contain the geometry
it's supposed to cull for.

This test drives the real `_build_bvh` via a headless Scene and checks the
actual leaf AABB contains every loaded point, for both load_from_numpy (CPU
path) and add_points (GPU path), at a center far from the origin.

Usage
-----
    python Tests/test_issue90_pointcloud_aabb.py
    python -m pytest Tests/test_issue90_pointcloud_aabb.py -v
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import taichi as ti

ti.init(arch=ti.cpu, offline_cache=False)

import numpy as np

from fluidform.scene_renderer import Scene
from fluidform.point_cloud import PointCloud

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


# Far from the origin -- the double-count bug is invisible near (0,0,0)
# (adding center twice barely moves a box already near the origin), so the
# repro needs a center whose magnitude would expose it.
_CENTER = (10.0, 0.0, 0.0)
_POINTS = np.array(
    [[10.0, 0.0, 0.0], [10.5, 0.2, 0.0], [9.6, -0.3, 0.4]], dtype=np.float32
)


def _leaf_aabb(scene, obj):
    idx = scene.objects.index(obj)
    for n in range(scene.num_bvh_nodes):
        node = scene.bvh_nodes[n]
        if int(node.obj_id) == idx:
            lo = np.array([float(node.min[0]), float(node.min[1]), float(node.min[2])])
            hi = np.array([float(node.max[0]), float(node.max[1]), float(node.max[2])])
            return lo, hi
    return None


def _points_inside(pts, lo, hi, tol=1e-4):
    return bool(np.all((pts >= lo - tol) & (pts <= hi + tol)))


def test_load_from_numpy_bounds_are_local():
    print("\n[test_load_from_numpy_bounds_are_local]")
    pc = PointCloud(max_points=64, center=_CENTER, radius=0.5)
    pc.load_from_numpy(_POINTS)

    # The stored hint itself must be local (small numbers near the origin,
    # not offset by center=(10,0,0)) -- this is the actual fix.
    bmin = np.array([float(v) for v in pc.bounds_min])
    bmax = np.array([float(v) for v in pc.bounds_max])
    _assert(np.all(np.abs(bmin) < 2.0) and np.all(np.abs(bmax) < 2.0),
            "bounds_min/bounds_max are local (small, not offset by center)",
            f"bounds_min={bmin}, bounds_max={bmax}")

    scene = Scene(name="test_issue90_load", res=(64, 64), objects=[pc], headless=True)
    leaf = _leaf_aabb(scene, pc)
    _assert(leaf is not None, "PointCloud has a BVH leaf")
    if leaf is not None:
        lo, hi = leaf
        _assert(_points_inside(_POINTS, lo, hi),
                "every loaded point falls inside its own BVH leaf AABB",
                f"points={_POINTS.tolist()}, leaf=({lo.tolist()}, {hi.tolist()})")
        # The leaf must be centered near `center`, not near 2*center (the
        # double-count's signature) or near the origin (bounds ignored).
        leaf_mid = (lo + hi) * 0.5
        _assert(np.linalg.norm(leaf_mid - np.array(_CENTER)) < 1.0,
                "BVH leaf is centered near `center`, not double-offset",
                f"leaf_mid={leaf_mid}, center={_CENTER}")


def test_add_points_gpu_path_bounds_are_local():
    print("\n[test_add_points_gpu_path_bounds_are_local]")
    # add_points() is the interactive GPU-insertion path (distinct from
    # load_from_numpy) -- it does not tighten bounds_min/max at all, so this
    # exercises the __init__ default (now local ±radius) rather than the
    # load_from_numpy tightening path exercised above.
    pc = PointCloud(max_points=64, center=_CENTER, radius=0.5)
    local_offsets = ti.Vector.field(3, dtype=ti.f32, shape=3)
    local_offsets.from_numpy(np.array([[0.0, 0.0, 0.0], [0.3, 0.1, 0.0], [-0.2, 0.0, 0.1]], dtype=np.float32))
    colors = ti.Vector.field(3, dtype=ti.f32, shape=3)
    colors.fill(1.0)
    pc.add_points(local_offsets, colors)

    scene = Scene(name="test_issue90_add", res=(64, 64), objects=[pc], headless=True)
    leaf = _leaf_aabb(scene, pc)
    _assert(leaf is not None, "PointCloud has a BVH leaf")
    if leaf is not None:
        lo, hi = leaf
        world_pts = local_offsets.to_numpy() + np.array(_CENTER)
        _assert(_points_inside(world_pts, lo, hi),
                "every GPU-inserted point falls inside its own BVH leaf AABB",
                f"points={world_pts.tolist()}, leaf=({lo.tolist()}, {hi.tolist()})")


def main() -> int:
    test_load_from_numpy_bounds_are_local()
    test_add_points_gpu_path_bounds_are_local()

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
