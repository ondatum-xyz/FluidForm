"""
Tests/test_wgsl_refs.py
=======================
Visibility and the reference objects' own colours in the WGSL renderer.

  R1  hidden objects: a disabled object (``enabled = False``) and, with
      ``show_references`` off, every reference object leave the field and
      the image as if they were not there; showing them again needs no new
      kernel
  R2  the Gizmo's axes: each part takes its own colour (red X, green Y, blue
      Z, white origin) as ``Gizmo.get_material`` picks it, against Taichi's
      path tracer
  R3  a RefImage shows its texture (bilinear, sRGB-decoded, alpha times its
      opacity; a translucent corner goes the glass way) against Taichi's path tracer

Needs wgpu (skips without it). Run standalone:
    python Tests/test_wgsl_refs.py
"""
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import taichi as ti

ti.init(arch=ti.gpu, offline_cache=True, log_level=ti.ERROR, random_seed=0)

from fluidform.primitives import Box, Sphere
from fluidform.references import Gizmo, RefImage
from fluidform.scene_renderer import Scene

_results = []


def check(name, ok, detail=""):
    _results.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


V = lambda *a: ti.Vector([float(x) for x in a])


def _taichi(sc, cam, tgt, samples):
    sc.sync_objects_to_gpu()
    sc.sync_uniforms()
    sc._rt_clear()
    for k in range(samples):
        sc.render_raytrace_sample(V(*cam), V(*tgt), k, 1, 3)
    sc._rt_tonemap()
    return sc.pixels_accum.to_numpy().astype(np.float32)


def test_hidden(wgsl_run):
    print("R1 hidden objects")
    from fluidform.ir.from_scene import wgsl_inputs
    cam, tgt, res = (4.0, 3.0, -8.0), (0.0, 0.5, 0.0), (64, 48)
    objs = [Sphere(center=V(-1.2, 0.8, 0), radius=1.0), Box(center=V(1.4, 0.6, 0), bounds=V(0.8, 0.8, 0.8)),
            Gizmo(center=V(0, 0, -1.5), size=2.0, thickness=0.08)]
    sc = Scene(name="v", res=res, objects=objs, headless=True)
    sc.sync_objects_to_gpu()
    ws, mats, L, env = wgsl_inputs(sc)
    all_on = ws.path_trace(cam, tgt, mats, L, env, res, samples=16)
    pipes = set(ws._pipelines)
    objs[1].enabled = False
    sc.show_references[None] = 0
    ws2, mats2, L2, env2 = wgsl_inputs(sc)
    check("from_scene hides the disabled object and the reference",
          list(ws2.layout.hidden) == [0, 1, 1], f"{list(ws2.layout.hidden)}")
    hid = ws2.path_trace(cam, tgt, mats2, L2, env2, res, samples=16)
    alone = wgsl_run.WgslScene([objs[0].to_ir()]).path_trace(cam, tgt, mats2[:1], L2, env2, res, samples=16)
    check("the image is the sphere's alone", np.abs(hid - alone).max() < 1e-5, f"{np.abs(hid - alone).max():.2e}")
    pts = np.array([[1.4, 0.6, 0.0], [0.5, 0.0, -1.5]], np.float32)
    check("the field ignores them", (ws2.evaluate(pts)[0] > 0.3).all(), f"{ws2.evaluate(pts)[0]}")
    ws.set_hidden([0, 1, 1])
    ws.set_hidden([0, 0, 0])
    again = ws.path_trace(cam, tgt, mats, L, env, res, samples=16)
    check("shown again: the same image, no new kernel", np.abs(again - all_on).max() < 1e-6
          and set(ws._pipelines) == pipes)


def test_gizmo(wgsl_run):
    print("R2 the Gizmo's axes")
    from fluidform.ir.from_scene import wgsl_inputs
    cam, tgt, res = (3.0, 2.6, -4.0), (0.7, 0.6, 0.6), (96, 72)
    sc = Scene(name="g", res=res, objects=[Gizmo(center=V(0, 0, 0), size=1.5, thickness=0.06)], headless=True,
               background_color=[0.2, 0.2, 0.22])
    a = _taichi(sc, cam, tgt, 64)
    ws, mats, L, env = wgsl_inputs(sc)
    check("from_scene gives it the axes paint", isinstance(mats[0].paint, wgsl_run_scene().AxesPaint))
    b = ws.path_trace(cam, tgt, mats, L, env, res, samples=128)
    d = b - a
    check("matches Taichi's render", np.abs(d).mean() < 0.006 and abs(d.mean()) < 0.003,
          f"MAE {np.abs(d).mean():.4f}, signed {d.mean():+.4f}")
    hit = ws.trace(cam, tgt, res=res, t_max=50)[1] >= 0
    red = (b[..., 0] > b[..., 1] + 0.15) & (b[..., 0] > b[..., 2] + 0.15) & hit
    green = (b[..., 1] > b[..., 0] + 0.15) & (b[..., 1] > b[..., 2] + 0.15) & hit
    blue = (b[..., 2] > b[..., 0] + 0.15) & (b[..., 2] > b[..., 1] + 0.1) & hit
    check("red, green and blue axes all show", red.sum() > 20 and green.sum() > 20 and blue.sum() > 20,
          f"{red.sum()} {green.sum()} {blue.sum()}")


def wgsl_run_scene():
    from fluidform.ir import wgsl_scene
    return wgsl_scene


def test_image(wgsl_run):
    print("R3 a RefImage")
    from PIL import Image
    from fluidform.ir.from_scene import wgsl_inputs
    yy, xx = np.mgrid[0:48, 0:64]
    img = np.zeros((48, 64, 4), np.uint8)
    img[..., 0] = (xx * 4).astype(np.uint8)
    img[..., 1] = (yy * 5).astype(np.uint8)
    img[..., 2] = np.where((xx // 8 + yy // 8) % 2 == 0, 220, 30)
    img[..., 3] = 255
    img[:12, :16, 3] = 90                       # a translucent corner
    path = Path(tempfile.mkdtemp()) / "ref.png"
    Image.fromarray(img, "RGBA").save(path)
    cam, tgt, res = (0.5, 0.3, -9.0), (0.0, 0.0, 0.0), (96, 72)
    ref = RefImage(str(path), center=V(0, 0, 0), width=6.0, normal=V(0, 0, -1), opacity=1.0)
    sc = Scene(name="i", res=res, objects=[ref, Box(center=V(0, 0, 3), bounds=V(5, 4, 0.2))], headless=True,
               background_color=[0.3, 0.3, 0.32])
    a = _taichi(sc, cam, tgt, 96)
    ws, mats, L, env = wgsl_inputs(sc)
    W = wgsl_run_scene()
    check("from_scene gives it the image paint", isinstance(mats[0].paint, W.ImagePaint)
          and mats[0].paint.image.shape == (48, 64, 4))
    b = ws.path_trace(cam, tgt, mats, L, env, res, samples=192)
    d = b - a
    check("matches Taichi's render", np.abs(d).mean() < 0.008 and abs(d.mean()) < 0.003,
          f"MAE {np.abs(d).mean():.4f}, signed {d.mean():+.4f}")


if __name__ == "__main__":
    try:
        from fluidform.ir import wgsl_run
        if not wgsl_run.available():
            raise RuntimeError("no wgpu adapter")
    except Exception as e:
        print(f"  [SKIP] wgpu unavailable ({e})")
        sys.exit(0)
    test_hidden(wgsl_run)
    test_gizmo(wgsl_run)
    test_image(wgsl_run)
    failed = _results.count(False)
    print(f"\n{len(_results) - failed}/{len(_results)} checks passed")
    sys.exit(1 if failed else 0)
