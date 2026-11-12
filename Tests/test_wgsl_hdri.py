"""
Tests/test_wgsl_hdri.py
=======================
The HDRI environment in the WGSL renderer (``Environment.hdri``, from
``Scene.load_hdri``'s ``hdri_pixels`` via ``from_scene.wgsl_inputs``).

  H1  the sky: an escaped camera ray shows the HDRI as Scene.sample_hdri
      looks it up (equirectangular, bilinear), times the exposure
  H2  path tracing with an HDRI matches Taichi's RT render: the sky, a
      metal sphere reflecting it, a diffuse box lit by its ambient term
  H3  the interactive session takes an HDRI through update(), and drops it
      again (a separate kernel each way)

Needs wgpu (skips without it). Run standalone:
    python Tests/test_wgsl_hdri.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import taichi as ti

ti.init(arch=ti.gpu, offline_cache=True, log_level=ti.ERROR, random_seed=0)

from fluidform.primitives import Box, Sphere
from fluidform.scene_renderer import Scene

_results = []


def check(name, ok, detail=""):
    _results.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


V = lambda *a: ti.Vector([float(x) for x in a])
CAM, TGT = (0.0, 3.0, -12.0), (0.0, 0.5, 0.0)
RES = (96, 64)


def _hdri(h=512, w=1024):
    """A sky with structure in both axes: a warm band at the horizon, a blue zenith, a bright patch."""
    v = (np.arange(h) + 0.5)[:, None] / h            # 0 up .. 1 down
    u = (np.arange(w) + 0.5)[None, :] / w
    img = np.zeros((h, w, 3), np.float32)
    img[..., 0] = 0.3 + 1.2 * np.exp(-((v - 0.5) / 0.08) ** 2) + 0.2 * np.sin(6.283 * u)
    img[..., 1] = 0.35 + 0.5 * np.exp(-((v - 0.5) / 0.1) ** 2)
    img[..., 2] = 0.9 * (1.0 - v) + 0.1
    img[(np.abs(v - 0.3) < 0.04) & (np.abs(u - 0.62) < 0.03)] = (6.0, 5.5, 4.5)
    return img


def _sample_np(img, rd):
    """Scene.sample_hdri in NumPy."""
    h, w = img.shape[:2]
    theta = np.arccos(np.clip(rd[:, 1], -1, 1))
    phi = np.arctan2(rd[:, 2], rd[:, 0])
    fx = np.clip((phi + np.pi) / (2 * np.pi) * (w - 1), 0, w - 1)
    fy = np.clip(theta / np.pi * (h - 1), 0, h - 1)
    x0, y0 = np.floor(fx).astype(int), np.floor(fy).astype(int)
    x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
    tx, ty = (fx - x0)[:, None], (fy - y0)[:, None]
    return (img[y0, x0] * (1 - tx) + img[y0, x1] * tx) * (1 - ty) + (img[y1, x0] * (1 - tx) + img[y1, x1] * tx) * ty


def _aces_gamma(x):
    x = np.clip((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0)
    return np.power(np.maximum(x, 0.0), 1.0 / 2.2)


def _rays(cam, tgt, res):
    cam, tgt = np.asarray(cam, np.float64), np.asarray(tgt, np.float64)
    fwd = (tgt - cam) / np.linalg.norm(tgt - cam)
    right = np.cross(fwd, [0, 1, 0]); right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    i, j = np.meshgrid(np.arange(res[0]), np.arange(res[1]), indexing="ij")
    u = (i - 0.5 * res[0]) / res[1]
    v = (j - 0.5 * res[1]) / res[1]
    rd = u[..., None] * right + v[..., None] * up + 1.5 * fwd
    return (rd / np.linalg.norm(rd, axis=-1, keepdims=True)).reshape(-1, 3)


def test_sky(wgsl_run, W):
    print("H1 the sky")
    img = _hdri()
    ws = wgsl_run.WgslScene([Sphere(center=V(0, -50, 0), radius=1.0).to_ir()])     # out of view
    env = W.Environment((0, 0, 0), (0, 0, 0), False, False, hdri=img, hdri_exposure=0.7)
    cam, tgt = (0.0, 0.0, 0.0), (0.4, 0.5, 1.0)
    got = ws.render(cam, tgt, [W.Material()], [], env, res=RES, t_max=10)
    want = _aces_gamma(_sample_np(img, _rays(cam, tgt, RES)) * 0.7).reshape(RES[0], RES[1], 3)
    d = np.abs(got - want)
    check("background = sample_hdri * exposure", d.max() < 2e-3, f"max {d.max():.2e}")
    flat = ws.render(cam, tgt, [W.Material()], [], W.Environment((0.2, 0.3, 0.4), (0, 0, 0), False, False),
                     res=RES, t_max=10)
    check("without it, the flat colour", np.abs(flat - _aces_gamma(np.array([0.2, 0.3, 0.4]))).max() < 2e-3)


def test_vs_taichi(wgsl_run, W):
    print("H2 path tracing vs Taichi")
    from fluidform.ir.from_scene import wgsl_inputs
    objs = [Sphere(center=V(-1.6, 1.0, 0), radius=1.2), Box(center=V(1.8, 0.8, 0.5), bounds=V(1.0, 0.8, 1.0)),
            Box(center=V(0, -0.6, 0), bounds=V(6.0, 0.4, 4.0))]
    objs[0].material.metallic, objs[0].material.roughness, objs[0].material.color = 1.0, 0.05, V(0.95, 0.95, 0.95)
    objs[1].material.color = V(0.8, 0.5, 0.3)
    sc = Scene(name="h", res=RES, objects=objs, headless=True, background_color=[0.1, 0.1, 0.1])
    img = _hdri()
    sc.hdri_pixels.from_numpy(np.ascontiguousarray(img.transpose(1, 0, 2)))
    sc.hdri_enabled[None] = 1
    sc._hdri_loaded = True
    sc.hdri_exposure[None] = 0.8
    sc.sync_objects_to_gpu()
    sc.sync_uniforms()
    sc._rt_clear()
    for k in range(96):
        sc.render_raytrace_sample(V(*CAM), V(*TGT), k, 1, 3)
    sc._rt_tonemap()
    a = sc.pixels_accum.to_numpy().astype(np.float32)
    ws, mats, lights, env = wgsl_inputs(sc)
    check("from_scene reads the HDRI", env.hdri is not None and np.array_equal(env.hdri, img)
          and abs(env.hdri_exposure - 0.8) < 1e-6)
    b = ws.path_trace(CAM, TGT, mats, lights, env, RES, samples=256, max_bounces=3, seed=0)
    d = np.abs(a - b)
    check("matches Taichi's render", d.mean() < 0.012 and abs((b - a).mean()) < 0.004,
          f"MAE {d.mean():.4f}, signed {(b - a).mean():+.4f}")
    env0 = W.Environment(*[getattr(env, f) for f in ("bg_color", "sky_zenith_color", "use_gradient",
                                                     "skylight_enabled", "skylight_color", "skylight_intensity")])
    c = ws.path_trace(CAM, TGT, mats, lights, env0, RES, samples=32, max_bounces=3, seed=0)
    check("and differs from the render without it", np.abs(c - b).mean() > 0.05, f"{np.abs(c - b).mean():.3f}")


def test_session(wgsl_run, W):
    print("H3 the session")
    ws = wgsl_run.WgslScene([Sphere(center=V(0, 0, 0), radius=1.0).to_ir()])
    m = [W.Material((0.9, 0.9, 0.9), metallic=1.0, roughness=0.05)]
    sess = ws.session((48, 32), m, [])
    for _ in range(3):
        sess.frame((0, 0, -4), (0, 0, 0))
    plain = sess.image()
    sess.update(env=W.Environment(hdri=_hdri(64, 128), hdri_exposure=1.0))
    for _ in range(3):
        sess.frame((0, 0, -4), (0, 0, 0))
    lit = sess.image()
    check("an HDRI through update() changes the image", np.abs(lit - plain).mean() > 0.05,
          f"{np.abs(lit - plain).mean():.3f}")
    sess.update(env=W.Environment())
    for _ in range(3):
        sess.frame((0, 0, -4), (0, 0, 0))
    check("and dropping it restores it", np.abs(sess.image() - plain).max() < 1e-5)
    check("one kernel with it, one without", sum(1 for k in sess._pipes if k[0] == "path") == 2,
          f"{[k for k in sess._pipes]}")


if __name__ == "__main__":
    try:
        from fluidform.ir import wgsl_run
        if not wgsl_run.available():
            raise RuntimeError("no wgpu adapter")
    except Exception as e:
        print(f"  [SKIP] wgpu unavailable ({e})")
        sys.exit(0)
    from fluidform.ir import wgsl_scene as W
    test_sky(wgsl_run, W)
    test_vs_taichi(wgsl_run, W)
    test_session(wgsl_run, W)
    failed = _results.count(False)
    print(f"\n{len(_results) - failed}/{len(_results)} checks passed")
    sys.exit(1 if failed else 0)
