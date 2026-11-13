"""
test_ray_cast.py — ``Scene.ray_cast`` (sphere-traced on the WGSL renderer's scene).

Issue #37: ``ray_cast`` once sampled only the SDF cache grid, which is never baked in normal
use, so it false-hit at t ~= 0.005 on every call. It runs on the WGSL scene now (the Taichi
shadow and march kernels this file also pinned went with Taichi's renderer, plan step 4).

  1  a ray at a sphere hits its near surface: depth, point on the surface, the normal
     facing the origin, the object's index
  2  a ray at empty space misses (obj_id -1)
  3  a ray along an axis (straight down, straight up) hits: the WGSL camera frame is built from
     world up, so ``trace_ray`` has its own
  4  the nearer of two objects along a ray is the one reported
  5  with the SDF cache baked (a voxel op, via ``_require_grid``) the answers are the same

Needs wgpu (skips without it). Usage:
    python Tests/test_ray_cast.py
    python -m pytest Tests/test_ray_cast.py -v
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import taichi as ti

ti.init(arch=ti.cpu, offline_cache=False)

from fluidform.primitives import Box, Sphere
from fluidform.scene_renderer import Scene

PASS = "\033[32mPASS\033[0m"
FAIL = "\033[31mFAIL\033[0m"
_failures: list = []


def _assert(cond: bool, name: str, detail: str = "") -> None:
    if cond:
        print(f"  {PASS}  {name}")
    else:
        msg = f"{name}: {detail}" if detail else name
        print(f"  {FAIL}  {msg}")
        _failures.append(msg)


def _wgpu() -> bool:
    try:
        from fluidform.ir import wgsl_run
        return wgsl_run.available()
    except Exception:
        return False


# Box occupies y in [3, 7], x/z in [-2, 2], overhead of the origin; the sphere sits off to
# the side so neither occludes the other's rays.
BOX_CENTER, BOX_BOUNDS = (0.0, 5.0, 0.0), (2.0, 2.0, 2.0)
SPHERE_CENTER, SPHERE_RADIUS = (20.0, 20.0, 20.0), 1.0


def _make_scene() -> Scene:
    box = Box(bounds=list(BOX_BOUNDS), center=list(BOX_CENTER))
    sphere = Sphere(radius=SPHERE_RADIUS, center=list(SPHERE_CENTER))
    return Scene(name="test_ray_cast", res=(64, 64), objects=[box, sphere], headless=True)


def test_hits_sphere_near_surface():
    print("\n[1 a ray at a sphere]")
    scene = _make_scene()
    origin = (SPHERE_CENTER[0], SPHERE_CENTER[1], SPHERE_CENTER[2] - 15.0)
    result = scene.ray_cast(origin, (0.0, 0.0, 1.0), max_dist=100.0)
    _assert(bool(result['hit']), "hits something", f"result={result}")
    if not result['hit']:
        return
    _assert(abs(result['depth'] - (15.0 - SPHERE_RADIUS)) < 0.01, "depth is the near surface (not t~=0.005)",
            f"got {result['depth']:.4f}, expected {15.0 - SPHERE_RADIUS:.4f}")
    p = np.array(result['point'])
    _assert(abs(np.linalg.norm(p - SPHERE_CENTER) - SPHERE_RADIUS) < 0.01, "the point lies on the sphere",
            f"{np.linalg.norm(p - SPHERE_CENTER):.4f}")
    _assert(np.allclose(result['normal'], (0.0, 0.0, -1.0), atol=0.02), "the normal faces the ray", f"{result['normal']}")
    _assert(result['obj_id'] == 1, "obj_id is the sphere's index", f"{result['obj_id']}")


def test_misses_empty_space():
    print("\n[2 a ray at empty space]")
    scene = _make_scene()
    result = scene.ray_cast((-100.0, -100.0, -100.0), (-1.0, -1.0, -1.0), max_dist=200.0)
    _assert(not bool(result['hit']), "misses", f"result={result}")
    _assert(result['obj_id'] == -1, "obj_id is -1", f"{result['obj_id']}")


def test_axis_aligned_rays():
    print("\n[3 straight up and straight down]")
    scene = _make_scene()
    up = scene.ray_cast((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), max_dist=100.0)
    _assert(bool(up['hit']) and abs(up['depth'] - 3.0) < 0.01 and up['obj_id'] == 0,
            "straight up from the origin hits the box's underside at 3", f"{up}")
    down = scene.ray_cast((0.0, 20.0, 0.0), (0.0, -1.0, 0.0), max_dist=100.0)
    _assert(bool(down['hit']) and abs(down['depth'] - 13.0) < 0.01 and np.allclose(down['normal'], (0, 1, 0), atol=0.02),
            "straight down onto the box's top face at 13, normal +y", f"{down}")


def test_nearer_object_wins():
    print("\n[4 the nearer of two objects]")
    scene = _make_scene()
    # along +y from below the box, then on through to nothing: the box is first
    r = scene.ray_cast((0.0, -10.0, 0.0), (0.0, 1.0, 0.0), max_dist=100.0)
    _assert(bool(r['hit']) and r['obj_id'] == 0 and abs(r['depth'] - 13.0) < 0.01, "the box", f"{r}")
    # along the diagonal from the origin towards the sphere: it clears the box and reaches the sphere
    d = np.array(SPHERE_CENTER) - np.array((6.0, 0.0, 6.0))
    r = scene.ray_cast((6.0, 0.0, 6.0), d, max_dist=100.0)
    _assert(bool(r['hit']) and r['obj_id'] == 1, "the sphere, clear of the box", f"{r}")


def test_same_with_the_grid_baked():
    print("\n[5 the SDF cache baked]")
    scene = _make_scene()
    before = scene.ray_cast((0.0, 20.0, 0.0), (0.0, -1.0, 0.0), max_dist=100.0)
    scene._require_grid()
    _assert(int(scene.use_sdf_cache[None]) == 1, "grid forced on via _require_grid")
    after = scene.ray_cast((0.0, 20.0, 0.0), (0.0, -1.0, 0.0), max_dist=100.0)
    _assert(bool(after['hit']) and after['obj_id'] == before['obj_id'] and abs(after['depth'] - before['depth']) < 0.05,
            "the same hit", f"{before['depth']:.3f} vs {after['depth']:.3f}")


def main() -> int:
    print("=" * 60)
    print("test_ray_cast.py")
    print("=" * 60)
    if not _wgpu():
        print("  [SKIP] wgpu unavailable")
        return 0
    test_hits_sphere_near_surface()
    test_misses_empty_space()
    test_axis_aligned_rays()
    test_nearer_object_wins()
    test_same_with_the_grid_baked()
    print()
    print("─" * 60)
    print(f"Results: {len(_failures)} failures")
    for f in _failures:
        print(f"  • {f}")
    print("─" * 60)
    return 1 if _failures else 0


if __name__ == "__main__":
    sys.exit(main())
