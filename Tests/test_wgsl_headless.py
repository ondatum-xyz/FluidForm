"""
Tests/test_wgsl_headless.py
===========================
Headless scenes on the WGSL renderer: ``Scene(headless=True)`` renders through a
``Viewer`` on a ``viewer.HeadlessWindow`` (no OS window), made on the first
``render()``, ``precompile()`` or pick.

  H1  the backend: "wgsl" always; ``backend="taichi"`` raises, ``FLUIDFORM_BACKEND=taichi``
      is ignored with a warning; nothing touches the GPU until the first render
  H2  ``render()`` accumulates: ``frame_image`` converges on ``render_image``; no Taichi
      render kernel runs
  H3  a script's edits land on the next frame: an object moved, a material recoloured;
      setting ``res`` resizes the render
  H4  picking, ``show()`` (nothing to present) and ``start()`` (no loop) on a headless scene
  H5  a scene the WGSL renderer can't render (an unbounded direct_sdf part) is built (it can
      be exported) and raises, naming the part, on its first render

Needs wgpu (skips without it). Run standalone:
    python Tests/test_wgsl_headless.py
"""
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import taichi as ti

ti.init(arch=ti.gpu, offline_cache=True, log_level=ti.ERROR)

from fluidform.geometry_object import GeometryObject, Material
from fluidform.primitives import Box, Sphere
from fluidform.scene_renderer import Camera, Scene

_results = []
V = lambda *a: ti.Vector([float(x) for x in a])
RES = (96, 64)


def check(name, ok, detail=""):
    _results.append(bool(ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def _wgpu():
    try:
        from fluidform.ir import wgsl_run
        return wgsl_run.available()
    except Exception:
        return False


def _mat(*rgb):
    return Material(color=V(*rgb), metallic=0.0, roughness=0.6, alpha=1.0)


def _scene(objs=None, **kw):
    if objs is None:
        s = Sphere(center=V(0, 0, 0), radius=10.0)
        s.material = _mat(0.8, 0.3, 0.2)
        objs = [s]
    sc = Scene(name="h", res=RES, objects=objs, headless=True, camera=Camera((0, 8, 40), (0, 0, 0)), **kw)
    sc.show_bbox = sc.show_floor = False
    return sc


@ti.data_oriented
class Blob(GeometryObject):
    """A direct_sdf part with no box to bake it over."""
    direct_sdf = True

    @ti.func
    def SDF(self, p):
        return p.norm() - 1.0


def test_backend():
    print("H1 the backend")
    sc = _scene()
    check("headless: wgsl by default", sc.backend == "wgsl", sc.backend)
    check("no viewer until a render", sc._viewer is None)
    old = os.environ.get("FLUIDFORM_BACKEND")
    try:
        os.environ["FLUIDFORM_BACKEND"] = "taichi"
        check("FLUIDFORM_BACKEND=taichi is ignored: still wgsl", _scene().backend == "wgsl")
    finally:
        os.environ.pop("FLUIDFORM_BACKEND", None)
        if old is not None:
            os.environ["FLUIDFORM_BACKEND"] = old
    try:
        _scene(backend="taichi")
        check("backend='taichi' raises", False)
    except ValueError as e:
        check("backend='taichi' raises", "removed" in str(e), str(e))
    sc = _scene(backend="wgsl")
    sc.render()
    check("backend='wgsl' renders on WGSL", sc._viewer is not None and sc.frame_image().shape == (RES[1], RES[0], 3))


def test_accumulate():
    print("H2 render() accumulates")
    sc = _scene()
    calls = []
    for k in ("render_visibility", "render_raytrace_sample", "render_raster", "render_raytrace_motion"):
        orig = getattr(sc, k)
        setattr(sc, k, lambda *a, _k=k, _o=orig, **kw: (calls.append(_k), _o(*a, **kw))[1])
    sc.precompile()
    check("precompile makes the viewer", sc._viewer is not None and sc._viewer.session is not None)
    first = None
    for i in range(40):
        sc.render()
        if i == 0:
            first = sc.frame_image()
    img = sc.frame_image()
    ref = sc.render_image(samples=64)
    err0, err = float(np.abs(first - ref).mean()), float(np.abs(img - ref).mean())
    check("frame_image is (H, W, 3) float32", img.shape == (RES[1], RES[0], 3) and img.dtype == np.float32)
    check("the frames converge on render_image", err < 0.01 and err <= err0,
          f"first {err0:.4f}, after 40 {err:.4f}, {sc._rt_frame_count} spp")
    check("the sphere is drawn, top row first", img[RES[1] // 2, RES[0] // 2, 0] > img[2, 2, 0] - 0.5
          and np.abs(img[RES[1] // 2, RES[0] // 2] - img[2, 2]).max() > 0.1)
    check("no Taichi render kernel ran", not calls, f"{calls}")


def test_edits():
    print("H3 a script's edits")
    sc = _scene()
    for _ in range(4):
        sc.render()
    before = sc.frame_image()
    s = sc.objects[0]
    s.center = V(12, 0, 0)
    sc.sync_objects_to_gpu()
    for _ in range(4):
        sc.render()
    moved = sc.frame_image()
    ref = sc.render_image(samples=16)
    check("a move shows on the next frames", float(np.abs(moved - before).mean()) > 0.01
          and float(np.abs(moved - ref).mean()) < 0.03,
          f"changed {float(np.abs(moved - before).mean()):.3f}, vs render_image {float(np.abs(moved - ref).mean()):.3f}")
    s.material = _mat(0.1, 0.3, 0.9)
    sc.render()
    blue = sc.frame_image()
    ref = sc.render_image(samples=16)
    check("a recolour shows on the next frame", float(np.abs(blue - ref).mean()) < 0.03,
          f"{float(np.abs(blue - ref).mean()):.3f}")
    sc.res = (48, 32)
    sc.render()
    check("setting res resizes the render", sc.frame_image().shape == (32, 48, 3) and sc._viewer.session.res == (48, 32))


def test_window_calls():
    print("H4 picking, show and start")
    sc = _scene()
    sc.material_selection = True
    sc.render()
    sc.show()
    W, H = RES
    obj = sc.pick_object_at(0.5, 0.5)
    check("picking the centre gets the sphere", sc.picked_object_id == 0, f"{sc.picked_object_id} {obj!r}")
    sc.pick_object_at(0.02, 0.98)
    check("the corner is background", sc.picked_object_id == -1, f"{sc.picked_object_id}")
    try:
        sc.start()
        check("start() raises on a headless scene", False)
    except RuntimeError:
        check("start() raises on a headless scene", True)


def test_fallback():
    print("H5 a scene it can't render")
    sc = _scene([Blob()])
    check("built, wgsl until the first render", sc.backend == "wgsl")
    try:
        sc.render()
        check("the first render raises, naming the part", False)
    except RuntimeError as e:
        check("the first render raises, naming the part", "Blob" in str(e), str(e))
    try:
        _scene([Blob()]).render_image(samples=1)
        check("render_image raises too", False)
    except RuntimeError as e:
        check("render_image raises too", "Blob" in str(e), str(e))


if __name__ == "__main__":
    if not _wgpu():
        print("  [SKIP] wgpu unavailable")
        sys.exit(0)
    test_backend()
    test_accumulate()
    test_edits()
    test_window_calls()
    test_fallback()
    failed = _results.count(False)
    print(f"\n{len(_results) - failed}/{len(_results)} checks passed")
    sys.exit(1 if failed else 0)
