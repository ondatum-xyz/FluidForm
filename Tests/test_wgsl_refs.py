"""
Tests/test_wgsl_refs.py
=======================
Visibility and the reference objects' own colours in the WGSL renderer.

  R1  hidden objects: a disabled object (``enabled = False``) and, with
      ``show_references`` off, every reference object leave the field and
      the image as if they were not there; showing them again needs no new
      kernel
  R2  the Gizmo's axes: each part takes its own colour (red X, green Y, blue
      Z, white origin) as ``Gizmo.get_material`` picks it: every interior pixel of the
      ``render`` kernel against the part's colour shaded in NumPy
  R3  a RefImage shows its texture (bilinear, sRGB-decoded, alpha times its
      opacity; a translucent corner goes the glass way): every opaque interior pixel
      against ``RefImage.get_material``'s lookup in NumPy, shaded in NumPy

Needs wgpu (skips without it). Run standalone:
    python Tests/test_wgsl_refs.py
"""
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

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


def _interior(d, ids, res, cross=False):
    """Hit pixels whose 3x3 neighbourhood (or, with `cross`, the four pixels beside it) all hit the
    same object: no silhouettes or seams."""
    key = np.where(d >= 0, ids, -1)
    ok = key >= 0
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            if cross and dx and dy:
                continue
            ok &= np.roll(np.roll(key, dx, 0), dy, 1) == key
    ok[0, :] = ok[-1, :] = ok[:, 0] = ok[:, -1] = False
    return ok


def _normal(tree, p):
    from fluidform.ir import numpy_eval
    e = np.eye(3) * 1e-3
    g = np.stack([numpy_eval.evaluate(tree, (p + k)[None])[0] - numpy_eval.evaluate(tree, (p - k)[None])[0]
                  for k in e])
    return g / np.linalg.norm(g)


def _sd_arrow(q, axis, base, h, r):
    """Gizmo.sd_arrow in NumPy for one point."""
    qp = {0: (q[1], q[0] - base, q[2]), 1: (q[0], q[1] - base, q[2]), 2: (q[0], q[2] - base, q[1])}[axis]
    qx, qy = np.hypot(qp[0], qp[2]), qp[1]
    k = np.array([-r, h])
    w = np.array([qx - r, qy])
    t = np.clip(w @ k / (k @ k), 0.0, 1.0)
    d = np.linalg.norm(np.array([qx, qy]) - (np.array([r, 0.0]) + k * t))
    if qy < 0.0:
        d = -qy if qx < r else np.hypot(qx - r, qy)
    return d


def _gizmo_albedo(q, size, thickness):
    """The colour Gizmo.SDF_with_material picks at a point (relative to its centre)."""
    arrow_h, arrow_r = thickness * 10.0, thickness * 2.5
    ds = []
    for ax in range(3):
        line = q - np.eye(3)[ax] * np.clip(q[ax], 0.0, size)
        ds.append(min(np.linalg.norm(line) - thickness, _sd_arrow(q, ax, size, arrow_h, arrow_r)))
    colors = [(0.8, 0.1, 0.1), (0.1, 0.8, 0.1), (0.1, 0.1, 0.9)]
    best = int(np.argmin(ds))
    if np.linalg.norm(q) - thickness * 2.0 < ds[best]:
        return np.array([0.9, 0.9, 0.9]), 3
    return np.array(colors[best]), best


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
    from test_sdf_ir_wgsl_scene import _aces_gamma, _rays, _shade_np
    from fluidform.ir.wgsl_scene import Environment, Light, Material
    cam, tgt, res = np.array([3.0, 2.6, -4.0]), np.array([0.7, 0.6, 0.6]), (96, 72)
    giz = Gizmo(center=V(0, 0, 0), size=1.5, thickness=0.06)
    sc = Scene(name="g", res=res, objects=[giz], headless=True, background_color=[0.2, 0.2, 0.22])
    ws, mats, _, _ = wgsl_inputs(sc)
    check("from_scene gives it the axes paint", isinstance(mats[0].paint, wgsl_run_scene().AxesPaint))
    env = Environment((0.2, 0.2, 0.22), (0, 0, 0), False, True, (0.55, 0.62, 0.72), 0.4)
    sun = Light(pos=(0.3, 1.0, -0.6), color=(1.0, 0.95, 0.9), intensity=2.5, type=1)
    img = ws.render(cam, tgt, mats, [sun], env, res, t_max=50)
    d, ids, _ = ws.trace(cam, tgt, res, t_max=50)
    rd = _rays(res, cam, tgt).reshape(*res, 3)
    tree = giz.to_ir()
    inner = _interior(d, ids, res, cross=True)     # the axes are a few pixels wide
    err, parts = [], []
    for i, j in zip(*np.nonzero(d >= 0)):
        p = cam + d[i, j] * rd[i, j]
        alb, part = _gizmo_albedo(p, 1.5, 0.06)
        parts.append(part)
        if not inner[i, j]:
            continue
        m = Material(color=tuple(alb), metallic=0.0, roughness=0.5)
        ref = _aces_gamma(_shade_np(p, rd[i, j], _normal(tree, p), m, [sun], env))
        err.append(np.abs(img[i, j] - ref).max())
    err, parts = np.array(err), np.array(parts)
    check("every interior pixel is the part's colour shaded in NumPy (mean < 2e-3, p99 < 0.03)",
          float(err.mean()) < 2e-3 and float(np.percentile(err, 99)) < 0.03,
          f"mean {err.mean():.1e}, p99 {np.percentile(err, 99):.1e} over {len(err)} pixels")
    n = [int((parts == k).sum()) for k in range(3)]
    check("red, green and blue axes all show", min(n) > 20, f"{n}")


def wgsl_run_scene():
    from fluidform.ir import wgsl_scene
    return wgsl_scene


def test_image(wgsl_run):
    print("R3 a RefImage")
    from PIL import Image
    from fluidform.ir.from_scene import wgsl_inputs
    from fluidform.ir.wgsl_scene import Environment, Light, Material
    from test_sdf_ir_wgsl_scene import _aces_gamma, _rays, _shade_np
    yy, xx = np.mgrid[0:48, 0:64]
    img = np.zeros((48, 64, 4), np.uint8)
    img[..., 0] = (xx * 4).astype(np.uint8)
    img[..., 1] = (yy * 5).astype(np.uint8)
    img[..., 2] = np.where((xx // 8 + yy // 8) % 2 == 0, 220, 30)
    img[..., 3] = 255
    img[:12, :16, 3] = 90                       # a translucent corner
    path = Path(tempfile.mkdtemp()) / "ref.png"
    Image.fromarray(img, "RGBA").save(path)
    cam, tgt, res = np.array([0.5, 0.3, -9.0]), np.zeros(3), (96, 72)
    ref = RefImage(str(path), center=V(0, 0, 0), width=6.0, normal=V(0, 0, -1), opacity=1.0)
    sc = Scene(name="i", res=res, objects=[ref, Box(center=V(0, 0, 3), bounds=V(5, 4, 0.2))], headless=True,
               background_color=[0.3, 0.3, 0.32])
    ws, mats, _, _ = wgsl_inputs(sc)
    W = wgsl_run_scene()
    check("from_scene gives it the image paint", isinstance(mats[0].paint, W.ImagePaint)
          and mats[0].paint.image.shape == (48, 64, 4))
    env = Environment((0.3, 0.3, 0.32), (0, 0, 0), False, True, (0.55, 0.62, 0.72), 0.4)
    sun = Light(pos=(0.3, 1.0, -0.6), color=(1.0, 0.95, 0.9), intensity=2.5, type=1)
    out = ws.render(cam, tgt, mats, [sun], env, res, t_max=50)
    d, ids, _ = ws.trace(cam, tgt, res, t_max=50)
    rd = _rays(res, cam, tgt).reshape(*res, 3)
    tex, c0 = ref.texture_image, np.array([0.0, 0.0, 0.0])
    br, bu = np.asarray(ref.basis_r, np.float64), np.asarray(ref.basis_u, np.float64)

    def lookup(p):
        """RefImage.get_material in NumPy: bilinear, row 0 the top edge, texel-centred."""
        q = p - c0
        u = np.clip(q @ br / ref.width + 0.5, 0.0, 1.0)
        v = np.clip(0.5 - q @ bu / ref.height, 0.0, 1.0)
        xf, yf = u * (ref.tex_w - 1), v * (ref.tex_h - 1)
        x0 = max(min(int(np.floor(xf)), ref.tex_w - 2), 0)
        y0 = max(min(int(np.floor(yf)), ref.tex_h - 2), 0)
        fx, fy = xf - x0, yf - y0
        top = tex[y0, x0] * (1 - fx) + tex[y0, x0 + 1] * fx
        bot = tex[y0 + 1, x0] * (1 - fx) + tex[y0 + 1, x0 + 1] * fx
        return top * (1 - fy) + bot * fy

    tree = ref.to_ir()
    inner = _interior(d, ids, res) & (ids == 0)
    err, alphas, pos = [], [], []
    for i, j in zip(*np.nonzero(inner)):
        p = cam + d[i, j] * rd[i, j]
        c = lookup(p)
        alphas.append(c[3] * ref.opacity)
        pos.append((i, j))
        m = Material(color=tuple(c[:3]), metallic=0.0, roughness=1.0)
        err.append(np.abs(out[i, j] - _aces_gamma(_shade_np(p, rd[i, j], _normal(tree, p), m, [sun], env))).max())
    err, alphas = np.array(err), np.array(alphas)
    opaque = alphas >= 0.99
    check("every opaque interior pixel is the texture's lookup shaded in NumPy (mean < 2e-3, p99 < 0.03)",
          float(err[opaque].mean()) < 2e-3 and float(np.percentile(err[opaque], 99)) < 0.03 and opaque.sum() > 500,
          f"mean {err[opaque].mean():.1e}, p99 {np.percentile(err[opaque], 99):.1e} over {int(opaque.sum())} pixels")
    check("the translucent corner is there to test", (~opaque).sum() > 20, f"{int((~opaque).sum())} pixels")
    # a translucent texel goes the glass way: with glass on, the wall behind shows through
    glass = ws.render(cam, tgt, mats, [sun], env, res, t_max=50, glass=True)
    corner = np.array(pos)[~opaque]
    ci, cj = corner[:, 0], corner[:, 1]
    solid = out[ci, cj]
    seen = glass[ci, cj]
    behind = wgsl_run.WgslScene([sc.objects[1].to_ir()]).render(cam, tgt, mats[1:], [sun], env, res, t_max=50)[ci, cj]
    check("... and the translucent corner shows the wall behind it (glass is nearer the wall than opaque is)",
          float(np.abs(seen - behind).mean()) < float(np.abs(solid - behind).mean()),
          f"{np.abs(seen - behind).mean():.3f} vs {np.abs(solid - behind).mean():.3f}")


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
