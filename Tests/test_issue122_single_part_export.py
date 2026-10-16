#!/usr/bin/env python3
"""
test_issue122_single_part_export.py — exporting one part of a scene samples
that part's bounds, not the whole scene's.

Background
----------
Exporting a part on its own (printed_only(), or every other object set to
printed = False) used the BVH root's box, which still holds the disabled
objects. The parts in a wide scene (example_mesh_lattice_mould.py) then got
a fraction of the resolution, because the grid spanned the row.

Checks
------
  S1  with a far-away second box disabled, the sampling grid is the near
      box's size, not the pair's
  S2  with nothing disabled, the grid still covers both
  S3  a 10 mm sphere beside a far box exports with the volume accuracy of
      the sphere alone (2% at resolution 32)

Usage
-----
    python Tests/test_issue122_single_part_export.py
"""

import math
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import taichi as ti

ti.init(arch=ti.cpu, offline_cache=False)

from fluidform.marching_cubes import MarchingCubes, _sampling_grid
from fluidform.primitives import Box, Sphere
from fluidform.scene_renderer import Scene

PASS = "\033[32mPASS\033[0m"
FAIL = "\033[31mFAIL\033[0m"
_failures: list[str] = []


def _assert(cond, name, detail=""):
    if cond:
        print(f"  {PASS}  {name}")
    else:
        msg = f"{name}: {detail}" if detail else name
        print(f"  {FAIL}  {msg}")
        _failures.append(msg)


def _span(origin, step, shape):
    return float(step[0]) * (shape[0] - 1)


def test_grid_follows_enabled_objects():
    print("\n[S1/S2] sampling grid bounds")
    near = Box(center=[0.0, 0.0, 0.0], bounds=[5.0, 5.0, 5.0])
    far = Box(center=[200.0, 0.0, 0.0], bounds=[5.0, 5.0, 5.0])
    scene = Scene(name="test_issue122_s1", res=(64, 64), objects=[near, far], headless=True)
    both = _span(*_sampling_grid(scene, 64))
    far.printed = False
    with scene.printed_only():
        one = _span(*_sampling_grid(scene, 64))
    _assert(both > 200.0, "both objects: grid spans the pair", f"span {both:.1f}")
    _assert(one < 20.0, "far box disabled: grid fits the near box", f"span {one:.1f}")


def test_sphere_beside_far_box_volume():
    print("\n[S3] part volume is unaffected by a far-away neighbour")
    radius = 5.0
    sphere = Sphere(center=[0.0, 0.0, 0.0], radius=radius)
    far = Box(center=[300.0, 0.0, 0.0], bounds=[5.0, 5.0, 5.0])
    far.printed = False
    scene = Scene(name="test_issue122_s3", res=(64, 64), objects=[sphere, far], headless=True)
    fd, path = tempfile.mkstemp(suffix=".stl")
    os.close(fd)
    try:
        mesh = MarchingCubes.export_sdf_to_stl(scene, path, resolution=32, printed_only=True)
        _assert(mesh is not None, "mesh returned")
        if mesh is None:
            return
        analytic = (4.0 / 3.0) * math.pi * radius ** 3
        err = abs(abs(mesh.volume) - analytic) / analytic
        _assert(err < 0.02, "sphere volume within 2%", f"rel_err {err:.4f}")
    finally:
        os.unlink(path)


if __name__ == "__main__":
    test_grid_follows_enabled_objects()
    test_sphere_beside_far_box_volume()
    print()
    if _failures:
        print(f"{len(_failures)} failure(s)")
        sys.exit(1)
    print("all passed")
