"""
Tests/test_wgsl_hdri.py
=======================
The HDRI environment in the WGSL renderer (``Environment.hdri``, from
``Scene.load_hdri``'s ``hdri_pixels`` via ``from_scene.wgsl_inputs``).

  H1  the sky: an escaped camera ray shows the HDRI as Scene.sample_hdri
      looks it up (equirectangular, bilinear), times the exposure
  H2  path tracing with an HDRI matches the formulas in NumPy: an isolated metal sphere
      reflecting the sky, and a diffuse one lit by it (one bounce, every ray escapes)
  H3  the interactive session takes an HDRI through update(), and drops it
      again (a separate kernel each way)

Needs wgpu (skips without it). Run standalone:
    python Tests/test_wgsl_hdri.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fluidform.vec import Vec
from fluidform import ir
from fluidform.primitives import Sphere

_results = []


def check(name, ok, detail=""):
    _results.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


V = lambda *a: Vec([float(x) for x in a])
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
    # WGSL's acos and atan2 may be approximate (Vulkan allows thousands of ULP:
    # lavapipe's are), and at the bright patch's sharp edge a few 1e-4 rad move
    # a lookup a fraction of a texel, which is a large step there. So on a
    # software adapter (lavapipe, WARP: adapter_type CPU) the bulk is held to
    # 2e-3 and the edge pixels to 0.1; a GPU (Metal) meets 2e-3 everywhere.
    software = dict(wgsl_run._get_device().adapter.info).get("adapter_type") == "CPU"
    px = d.max(axis=-1)
    if software:
        p99 = float(np.quantile(px, 0.99))
        check("background = sample_hdri * exposure (software adapter: 99% to 2e-3, all to 0.1)",
              p99 < 2e-3 and d.max() < 0.1, f"99th percentile {p99:.2e}, max {d.max():.2e}")
    else:
        check("background = sample_hdri * exposure", d.max() < 2e-3, f"max {d.max():.2e}")
    flat = ws.render(cam, tgt, [W.Material()], [], W.Environment((0.2, 0.3, 0.4), (0, 0, 0), False, False),
                     res=RES, t_max=10)
    check("without it, the flat colour", np.abs(flat - _aces_gamma(np.array([0.2, 0.3, 0.4]))).max() < 2e-3)


def _fib_cosine(k):
    """k cosine-weighted directions about +z (Fibonacci-stratified: a fixed, low-variance quadrature)."""
    u1 = (np.arange(k) + 0.5) / k
    th = 2 * np.pi * ((np.arange(k) * 0.6180339887498949) % 1.0)
    r = np.sqrt(u1)
    return np.stack([r * np.cos(th), r * np.sin(th), np.sqrt(1.0 - u1)], -1)


def _about(nrm, local):
    """`local` (k, 3) directions, z along each normal in `nrm` (m, 3): (m, k, 3)."""
    a = np.where(np.abs(nrm[:, :1]) < 0.9, [[1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0]])
    t = np.cross(nrm, a)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    bt = np.cross(nrm, t)
    return local[None, :, 0:1] * t[:, None] + local[None, :, 1:2] * bt[:, None] + local[None, :, 2:3] * nrm[:, None]


def test_path_lit(wgsl_run, W):
    print("H2 path tracing under an HDRI, against the formulas in NumPy")
    img = _hdri()
    exposure, sky = 0.8, np.array([0.55, 0.62, 0.72]) * 0.4
    env = W.Environment((0.1, 0.1, 0.1), (0, 0, 0), False, True, (0.55, 0.62, 0.72), 0.4, hdri=img,
                        hdri_exposure=exposure)
    bg = lambda d: _sample_np(img, d.reshape(-1, 3)).reshape(d.shape) * exposure + sky
    rd = _rays(CAM, TGT, RES)
    ro = np.asarray(CAM, np.float64)
    c, r = np.zeros(3), 2.5                       # an isolated sphere: every bounce escapes to the sky
    b = np.einsum("ij,j->i", rd, ro - c)
    disc = b * b - ((ro - c) @ (ro - c) - r * r)
    hit = disc > 0
    t = -b - np.sqrt(np.maximum(disc, 0.0))
    p = ro + t[:, None] * rd
    n = (p - c) / r
    # interior pixels only: the path tracer jitters each sample inside the pixel
    inner = hit & (disc > 0.05 * np.max(disc))
    idx = np.nonzero(inner)[0]
    nn, dd, pp = n[idx], rd[idx], p[idx]
    ndv = np.maximum(np.einsum("ij,ij->i", nn, -dd), 1e-4)
    schlick = lambda f0: f0 + (1.0 - f0) * np.maximum(1.0 - ndv, 0.0)[:, None] ** 5
    k = 1536
    cos = _fib_cosine(k)
    # diffuse: the direct ambient term of shade_surface, then one bounce to the sky
    alb = np.array([0.8, 0.5, 0.3])
    ibl = bg(nn)
    f_d = schlick(np.full(3, 0.04))
    diffuse = ibl * alb * (1.0 - f_d) * 0.15 + alb * bg(_about(nn, cos)).mean(axis=1)
    # metal (roughness 0.05): the mirror direction blended 5% towards a cosine-weighted one
    mcol, rough = np.array([0.95, 0.95, 0.95]), 0.05
    refl = dd - 2.0 * np.einsum("ij,ij->i", nn, dd)[:, None] * nn
    mix = refl[:, None] * (1 - rough) + rough * _about(nn, cos)
    mix /= np.linalg.norm(mix, axis=-1, keepdims=True)
    f_m = schlick(mcol)
    spec_dir = 2.0 * ndv[:, None] * nn - (-dd)
    spec_dir /= np.linalg.norm(spec_dir, axis=1, keepdims=True)
    metal = (_sample_np(img, spec_dir) * exposure + 0.5 * sky) * f_m * 0.15 + f_m * bg(mix).mean(axis=1)
    got = {}
    for name, mat, want in (("diffuse", W.Material(tuple(alb)), diffuse),
                            ("metal", W.Material(tuple(mcol), metallic=1.0, roughness=rough), metal)):
        ws = wgsl_run.WgslScene([ir.Sphere(r).at(tuple(c))])
        out = ws.path_trace(CAM, TGT, [mat], [], env, RES, samples=512, max_bounces=3, seed=0)
        got[name] = out.reshape(-1, 3)[idx]
        ref = _aces_gamma(want)
        e = np.abs(got[name] - ref)
        check(f"a {name} sphere under the HDRI: NumPy formulas (mean error < 0.006, signed < 0.003)",
              float(e.mean()) < 0.006 and abs(float((got[name] - ref).mean())) < 0.003 and len(idx) > 400,
              f"MAE {e.mean():.4f}, signed {(got[name] - ref).mean():+.4f} over {len(idx)} pixels")
    # the sky is in the picture: without the HDRI the same spheres differ
    env0 = W.Environment((0.1, 0.1, 0.1), (0, 0, 0), False, True, (0.55, 0.62, 0.72), 0.4)
    ws = wgsl_run.WgslScene([ir.Sphere(r).at(tuple(c))])
    m = W.Material(tuple(mcol), metallic=1.0, roughness=rough)
    plain = ws.path_trace(CAM, TGT, [m], [], env0, RES, samples=64, max_bounces=3, seed=0).reshape(-1, 3)[idx]
    check("and differs from the render without it", np.abs(plain - got["metal"]).mean() > 0.05,
          f"{np.abs(plain - got['metal']).mean():.3f}")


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
        sys.exit(77)   # run_tests.py reports SKIP
    from fluidform.ir import wgsl_scene as W
    test_sky(wgsl_run, W)
    test_path_lit(wgsl_run, W)
    test_session(wgsl_run, W)
    failed = _results.count(False)
    print(f"\n{len(_results) - failed}/{len(_results)} checks passed")
    sys.exit(1 if failed else 0)
