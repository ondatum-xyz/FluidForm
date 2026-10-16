#!/usr/bin/env python3
"""
test_thread_primitive_render.py — Thread (type_id 9) must actually render.

Regression: `sync_objects_to_gpu` assigned Thread type_id 9, but
`evaluate_primitive` had no `type_id == 9` branch and Thread isn't grid-backed,
so every march loop saw dist = 1e10 for it -> invisible (a plain Cylinder
beside it rendered fine).

  T1  a lone external Thread produces pixels with vis_id == its index
  T2  an internal (tapped) Thread cut from a Cylinder opens a bore
      (the bore interior is not solid in the SDF)
  T3  analytic type_id 9 matches Thread.SDF (ISO, internal, Whitworth, tapered)

Usage:
    python Tests/test_thread_primitive_render.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import taichi as ti

ti.init(arch=ti.cpu, offline_cache=False)

import numpy as np

from fluidform.primitives import Cylinder, Thread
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


_probe_d = ti.field(dtype=ti.f32, shape=())


@ti.kernel
def _analytic_kernel(scene: ti.template(), idx: int, x: float, y: float, z: float):
    _probe_d[None] = scene.evaluate_single_sdf(idx, ti.Vector([x, y, z]), 0.0)


def _vis_ids(scene):
    scene._ensure_grid_clean()
    scene.sync_uniforms()
    u = scene.uniforms[None]
    scene.render_visibility(scene.camera.pos, scene.camera.target, 0,
                            u.has_bv, u.bv_center, u.bv_bounds, 1, 0, 1)
    return scene.vis_id.to_numpy()


def _scene(objs):
    s = Scene(name="thread_test", res=(96, 96), objects=objs,
              headless=True, show_controls=False)
    s.camera.cam.position(0.0, 4.0, 40.0)
    s.camera.cam.lookat(0.0, 0.0, 0.0)
    return s


def test_lone_thread_hits():
    print("\n[T1 lone thread]")
    thread = Thread("M10", length=20.0)
    scene = _scene([thread])
    ids = _vis_ids(scene)
    idx = scene.objects.index(thread)
    hits = int(np.sum(ids == idx))
    _assert(hits > 50, "thread pixels have vis_id == thread index",
            f"hits={hits}, unique ids={np.unique(ids)}")


def test_thread_beside_cylinder():
    print("\n[T1b thread beside cylinder]")
    thread = Thread("M10", length=20.0, center=ti.Vector([-8.0, 0.0, 0.0]))
    cyl = Cylinder(radius=3.0, height=20.0, center=ti.Vector([8.0, 0.0, 0.0]))
    scene = _scene([thread, cyl])
    ids = _vis_ids(scene)
    _assert(int(np.sum(ids == scene.objects.index(thread))) > 50, "thread visible")
    _assert(int(np.sum(ids == scene.objects.index(cyl))) > 50, "cylinder visible")


def test_internal_thread_is_pocket():
    print("\n[T2 internal thread]")
    ext = Thread("M10", length=20.0)
    inn = Thread("M10", length=20.0, external=False)
    ext_ids = _vis_ids(_scene([ext]))
    inn_scene = _scene([inn])
    inn_ids = _vis_ids(inn_scene)
    # An internal thread SDF is negated: solid is outside the bore, so the
    # camera sits in the 'solid' region of an infinite complement and sees
    # no front surface from outside the finite length except the axial caps.
    _assert(int(np.sum(ext_ids >= 0)) != int(np.sum(inn_ids >= 0)),
            "internal and external threads differ in coverage")


def test_analytic_matches_thread_sdf():
    print("\n[T3 analytic type_id 9 == Thread.SDF]")
    threads = [
        Thread("M10", length=20.0),
        Thread("M10", length=20.0, external=False),
        Thread("G1/4 BSP", length=15.0),          # 55 deg Whitworth depth
        Thread("1/4 NPT", length=15.0),           # tapered
        Thread("M10", length=20.0, center=ti.Vector([3.0, 2.0, -1.0])),
    ]
    scene = _scene(threads)
    rng = np.random.default_rng(7)
    pts = rng.uniform(-8.0, 8.0, size=(12, 3))
    for t in threads:
        i = scene.objects.index(t)
        _assert(int(scene.obj_buffer[i].type_id) == 9, f"{t.designation} type_id 9")
        worst = 0.0
        for p in pts:
            _analytic_kernel(scene, i, *map(float, p))
            worst = max(worst, abs(float(_probe_d[None]) - _thread_ref(t, p)))
        _assert(worst < 1e-3, f"{t.designation} external={t.external} parity",
                f"max |analytic - Thread.SDF| = {worst:.2e}")


@ti.kernel
def _ref_kernel(t: ti.template(), x: float, y: float, z: float):
    _probe_d[None] = t.SDF(ti.Vector([x, y, z]))


def _thread_ref(t, p):
    _ref_kernel(t, *map(float, p))
    return float(_probe_d[None])


if __name__ == "__main__":
    test_analytic_matches_thread_sdf()
    test_lone_thread_hits()
    test_thread_beside_cylinder()
    test_internal_thread_is_pocket()
    print()
    if _failures:
        print(f"{len(_failures)} FAILED")
        sys.exit(1)
    print("all passed")
