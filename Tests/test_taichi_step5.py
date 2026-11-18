"""
test_taichi_step5.py — scene queries and the grid bake without Taichi kernels
(step 5 of Docs/plans/after_0.2.0.md).

  1  ``closest_point`` / ``surface_normal`` on a scene of IR objects: the signed distance,
     the owning object, the surface point and the normal match the analytic shapes
  2  ``scene_sampling.sample_grid`` in chunks equals one pass (the 256^3 bake is chunked)
  3  ``bake_sdf_grid`` fills the grid from the IR: it equals ``sample_grid`` on the same lattice
  4  ``overhang_ramp``: the three regions, and the weights, on NumPy

Usage:
    python Tests/test_taichi_step5.py
    python -m pytest Tests/test_taichi_step5.py -v
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import taichi as ti

ti.init(arch=ti.cpu, offline_cache=False)

from fluidform import scene_sampling
from fluidform.primitives import Box, Sphere
from fluidform.scene_renderer import (OVERHANG_NEAR, OVERHANG_OK, OVERHANG_OVER, Scene,
                                      overhang_ramp)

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


def _scene() -> Scene:
    sphere = Sphere(radius=3.0, center=[0.0, 10.0, 0.0])
    box = Box(bounds=[2.0, 1.5, 2.5], center=[8.0, 5.0, 1.0])
    return Scene(name="test_step5", res=(64, 64), objects=[sphere, box], headless=True)


def test_closest_point_and_normal():
    print("\n[1 closest_point / surface_normal]")
    s = _scene()
    r = s.closest_point((0.0, 15.0, 0.0))
    _assert(abs(r['dist'] - 2.0) < 1e-3 and r['obj_id'] == 0, "outside the sphere: distance 2, object 0", str(r))
    _assert(np.allclose(r['normal'], (0, 1, 0), atol=1e-3), "its normal points away from the centre", str(r['normal']))
    _assert(np.allclose(r['point'], (0, 13, 0), atol=1e-3), "the surface point is on the sphere", str(r['point']))
    r = s.closest_point((8.0, 5.0, 1.0))
    _assert(r['obj_id'] == 1 and r['dist'] < 0, "inside the box: negative distance, object 1", str(r))
    n = s.surface_normal((8.0, 8.0, 1.0))
    _assert(np.allclose(n, (0, 1, 0), atol=1e-3), "the normal above the box's top face is +y", str(n))
    n = s.surface_normal((50.0, 50.0, 50.0))
    _assert(np.isclose(np.linalg.norm(n), 1.0, atol=1e-5), "a far point still gets a unit normal", str(n))


def test_chunked_sampling():
    print("\n[2 chunked sample_grid]")
    s = _scene()
    args = (np.array([-5.0, 0.0, -5.0]), np.array([0.7, 0.7, 0.7]), (20, 18, 16))
    one = scene_sampling.sample_grid(s, *args, backend="numpy", with_ids=True)
    old = scene_sampling._CHUNK
    scene_sampling._CHUNK = 1000
    try:
        many = scene_sampling.sample_grid(s, *args, backend="numpy", with_ids=True)
    finally:
        scene_sampling._CHUNK = old
    _assert(np.array_equal(one[0], many[0]), "distances equal across chunk sizes")
    _assert(np.array_equal(one[1], many[1]), "owner ids equal across chunk sizes")
    _assert(one[0].shape == (20, 18, 16), "shape kept", str(one[0].shape))


def test_bake_from_ir():
    print("\n[3 bake_sdf_grid]")
    s = _scene()
    s.sync_objects_to_gpu()
    s._build_bvh()
    s._update_grid_bounds()
    s.bake_sdf_grid()
    grid = s.grid_store.array
    gmin = s.grid_bounds_min[None].to_numpy().astype(np.float64)
    gsize = s.grid_size[None].to_numpy().astype(np.float64)
    res = np.array(s.grid_res)
    ref = scene_sampling.sample_grid(s, gmin, gsize / (res - 1.0), tuple(res), backend="numpy")
    _assert(grid.shape == ref.shape, "grid shape is the scene's grid_res", str(grid.shape))
    _assert(np.abs(grid - ref).max() < 1e-3, "grid equals the IR sampled on the same lattice",
            f"max diff {np.abs(grid - ref).max():.2e}")
    _assert(np.abs(s.sdf_grid.to_numpy() - grid).max() == 0, "the Taichi field carries the same values")
    _assert(grid.min() < 0 < grid.max(), "the grid has an inside and an outside")


def test_overhang_ramp():
    print("\n[4 overhang_ramp]")
    theta = np.radians(45.0)
    n = 91
    ramp = overhang_ramp(n, theta)
    _assert(ramp.shape == (n, 4) and ramp.dtype == np.float32, "shape (n, 4) float32", str(ramp.shape))
    _assert(np.allclose(ramp[0, :3], OVERHANG_OK, atol=1e-6) and np.isclose(ramp[0, 3], 0.25), "a wall: OK green, 0.25")
    _assert(np.allclose(ramp[-1, :3], OVERHANG_OVER, atol=1e-6) and np.isclose(ramp[-1, 3], 1.0), "a ceiling: red, 1.0")
    k = int(np.argmin(np.abs(np.degrees(np.arange(n) / (n - 1) * np.pi / 2) - 30.0)))   # 30 deg: within the limit
    w = ramp[k, 3]
    _assert(np.isclose(w, 0.25) or np.isclose(w, 0.5), "below the threshold the weight is 0.25 or 0.5", str(w))
    _assert(ramp[:, 3].min() >= 0.25 and ramp[:, 3].max() <= 1.0, "weights in [0.25, 1]")
    _assert(np.allclose(overhang_ramp(1, theta)[0, :3], OVERHANG_OK, atol=1e-6), "n = 1 does not divide by zero")


def test_all():
    test_closest_point_and_normal()
    test_chunked_sampling()
    test_bake_from_ir()
    test_overhang_ramp()
    assert not _failures, _failures


if __name__ == "__main__":
    test_all()
    print("\nFAILED" if _failures else "\nAll passed")
    sys.exit(1 if _failures else 0)
