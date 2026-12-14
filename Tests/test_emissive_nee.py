"""
Tests/test_emissive_nee.py
==========================
Emissive objects as lights in the WGSL path tracer: at each diffuse hit one ray is
aimed at a point in an emitter's bounding box, weighed against the BSDF's own ray by
the power heuristic (``WgslScene._emitter_rows``, ``wgsl_scene._PATH_MAIN``).

  E1  the emitter rows: only opaque, emissive, drawn, bounded objects; their bounding
      boxes; pick probabilities in proportion to brightness times box area (summing
      to 1); MAT row 4.w numbers each emitter
  E2  irradiance: a floor under a small emissive sphere is lit by pi L (r / d)^2
      cos(alpha), the closed form for a sphere above the horizon
  E3  unbiased: the converged image equals the one with light sampling off (BSDF
      rays alone), on a floor, a coated ball and the emitter, in linear radiance
  E4  less noise: at 16 samples the floor's error is under half that of BSDF rays alone
  E5  the session follows the scene: moving the emitter (``set_tree``) or hiding it
      moves or removes its light at the next restart; no emitters means the same
      image as before (no random numbers drawn)

Needs the optional `wgpu` package.

Run standalone:
    python Tests/test_emissive_nee.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

_results = []


def check(name, ok, detail=""):
    _results.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


CAM, TGT = np.array([0.0, 2.0, -5.0]), np.zeros(3)
RES = (64, 48)


def _dark():
    from fluidform.ir.wgsl_scene import Environment
    return Environment(bg_color=(0, 0, 0), sky_zenith_color=(0, 0, 0), skylight_enabled=False)


def _linear(sess):
    """The session's accumulated mean radiance, (w, h, 3), before tone mapping."""
    acc = np.frombuffer(sess.device.queue.read_buffer(sess.b_acc), np.float32).reshape(sess.res[0], sess.res[1], 4)
    return acc[..., :3] / np.maximum(acc[..., 3:], 1.0)


def _render(ws, mats, samples, nee=True, seed=0, bounces=4, res=RES, cam=CAM, tgt=TGT):
    orig = ws._emitter_rows
    if not nee:
        ws._emitter_rows = lambda m: np.zeros((0, 4), np.float32)
    try:
        sess = ws.session(res, mats, [], _dark(), max_bounces=bounces, seed=seed)
        sess.set_camera(cam, tgt)
        sess._build_tiles()
        for k in range(samples):
            sess.sample(k)
        return _linear(sess)
    finally:
        ws._emitter_rows = orig


def _scene(wgsl_run):
    from fluidform.ir.wgsl_scene import Material
    from fluidform.primitives import Box, Sphere
    objs = [Box(center=[0, -1.0, 0], bounds=[4, 0.1, 4]), Sphere(radius=0.3, center=[0.0, 0.6, 0.0]),
            Sphere(radius=0.5, center=[1.2, -0.4, 0.3])]
    mats = [Material((0.7, 0.7, 0.7)), Material((0, 0, 0), emissivity=1.0, radiance=(1.0, 0.8, 0.6)),
            Material((0.8, 0.3, 0.3), coat=0.6, coat_roughness=0.1)]
    return wgsl_run.WgslScene([o.to_ir() for o in objs]), mats, objs


def test_rows(wgsl_run):
    print("E1 emitter rows")
    from fluidform.ir.wgsl_scene import Material, Environment
    from fluidform.primitives import Box, Sphere
    objs = [Box(center=[0, -1, 0], bounds=[4, 0.1, 4]), Sphere(radius=0.5, center=[1, 1, 0]),
            Sphere(radius=1.0, center=[-2, 1, 0]), Sphere(radius=0.4, center=[0, 2, 0]),
            Sphere(radius=0.4, center=[0, 3, 0])]
    mats = [Material((0.5, 0.5, 0.5)), Material(emissivity=1.0, radiance=(1.0, 0.5, 0.5)),
            Material(emissivity=0.5, radiance=(0.2, 1.0, 0.2)),
            Material(emissivity=1.0, radiance=(1, 1, 1), alpha=0.5),      # glass: not sampled
            Material(emissivity=1.0, radiance=(1, 1, 1))]                 # hidden below
    ws = wgsl_run.WgslScene([o.to_ir() for o in objs])
    ws.set_hidden([0, 0, 0, 0, 1])
    rows = ws._emitter_rows(mats)
    check("two emitters, two rows each", rows.shape == (4, 4), str(rows.shape))
    objs_in = [int(rows[k, 3]) for k in (0, 2)]
    check("the opaque, drawn emissive objects", objs_in == [1, 2], str(objs_in))
    lo, hi = (np.asarray(b) for b in ws.layout.bounds[1])
    check("each one's bounding box", np.allclose(rows[0, :3], lo) and np.allclose(rows[1, :3], hi), f"{rows[:2]}")
    area = lambda r: 2 * ((r[1, 0] - r[0, 0]) * (r[1, 1] - r[0, 1]) + (r[1, 1] - r[0, 1]) * (r[1, 2] - r[0, 2])
                          + (r[1, 0] - r[0, 0]) * (r[1, 2] - r[0, 2]))
    p1, p2 = 10.0 * area(rows[0:2]), 5.0 * area(rows[2:4])
    check("picked in proportion to brightness x box area, summing to 1",
          np.allclose([rows[1, 3], rows[3, 3]], [p1 / (p1 + p2), p2 / (p1 + p2)], atol=1e-5), f"{rows[1, 3]:.4f}")
    mat, e = ws._shade_inputs(mats, [], Environment())
    R = 5
    check("MAT row 4.w numbers the emitters", [mat[R * k + 4, 3] for k in range(5)] == [0, 1, 2, 0, 0],
          str([mat[R * k + 4, 3] for k in range(5)]))
    first = int(e[4, 3])
    check("env(4) holds their count and first row", e[4, 2] == 2 and np.array_equal(e[first:first + 4], rows))
    check("none: no rows", ws._emitter_rows([Material()] * 5).shape == (0, 4)
          and ws._shade_inputs([Material()] * 5, [], Environment())[1][4, 2] == 0)


def test_irradiance(wgsl_run):
    print("E2 irradiance under a sphere")
    from fluidform.ir.wgsl_scene import Material
    from fluidform.primitives import Box, Sphere
    S = 4.0     # big against the fixed hit epsilon and ray offset (1e-3, 5e-3)
    r, h, L, alb = 0.25 * S, 1.5 * S, 3.0, 0.8
    objs = [Box(center=[0, -0.1 * S, 0], bounds=[6 * S, 0.1 * S, 6 * S]), Sphere(radius=r, center=[0.0, h, 0.0])]
    mats = [Material((alb, alb, alb)), Material((0, 0, 0), emissivity=L / 10.0, radiance=(1, 1, 1))]
    ws = wgsl_run.WgslScene([o.to_ir() for o in objs])
    cam, tgt = np.array([0.0, 3.0, -4.0]) * S, np.zeros(3)
    res = (48, 36)
    img = _render(ws, mats, 2048, bounces=2, res=res, cam=cam, tgt=tgt)
    # every pixel that sees the floor within 2 radii of the axis (not the sphere): albedo / pi times
    # the irradiance of a sphere wholly above the horizon, pi L (r / d)^2 cos(alpha)
    c = np.array([0.0, h, 0.0])
    got, want = [], []
    for i in range(res[0]):
        for j in range(res[1]):
            o, d = wgsl_run.WgslScene.pixel_ray(cam, tgt, res, i, j)
            oc = o - c
            if np.dot(oc, d) ** 2 - (np.dot(oc, oc) - r * r) > 0:
                continue
            q = o + (-o[1] / d[1]) * d
            if np.hypot(q[0], q[2]) > 2 * r:
                continue
            dist = np.linalg.norm(c - q)
            got.append(img[i, j].mean())
            want.append(alb * L * (r / dist) ** 2 * (h / dist))
    ratio = float(np.mean(got) / np.mean(want))
    check("radiance albedo L (r/d)^2 cos(alpha) round the axis", abs(ratio - 1.0) < 0.02,
          f"ratio {ratio:.4f} over {len(got)} pixels")


def test_unbiased(wgsl_run):
    print("E3 unbiased")
    ws, mats, _ = _scene(wgsl_run)
    a = _render(ws, mats, 1024, nee=True, seed=1)
    b = _render(ws, mats, 4096, nee=False, seed=2)
    lit = b.mean(axis=2) > 1e-3
    check("the same mean radiance", abs(a.mean() - b.mean()) < 0.01 * b.mean(), f"{a.mean():.5f} vs {b.mean():.5f}")
    # per 8x8 block, so per-pixel noise in the reference averages out
    blk = lambda x: x.reshape(RES[0] // 8, 8, RES[1] // 8, 8, 3).mean(axis=(1, 3))
    ba, bb = blk(a), blk(b)
    rel = np.abs(ba - bb).max() / max(bb.max(), 1e-6)
    check("block means agree within 3% of the brightest", rel < 0.03, f"{rel:.4f}, {int(lit.sum())} lit pixels")


def test_noise(wgsl_run):
    print("E4 less noise")
    ws, mats, _ = _scene(wgsl_run)
    ref = _render(ws, mats, 2048, nee=True, seed=9)
    # the floor (the emitter's own silhouette is as noisy either way: pixel jitter)
    floor = ws.trace(CAM, TGT, RES)[1] == 0
    err = lambda x: float(np.sqrt(((x - ref)[floor] ** 2).mean()))
    e_nee = np.mean([err(_render(ws, mats, 16, nee=True, seed=s)) for s in (11, 12)])
    e_bsdf = np.mean([err(_render(ws, mats, 16, nee=False, seed=s)) for s in (11, 12)])
    check("16 samples on the floor: under half the error of BSDF rays alone", e_nee < 0.5 * e_bsdf,
          f"rmse {e_nee:.4f} vs {e_bsdf:.4f}")


def test_session(wgsl_run):
    print("E5 the session follows the scene")
    from fluidform.ir.wgsl_scene import Material
    from fluidform.primitives import Sphere
    ws, mats, objs = _scene(wgsl_run)
    sess = ws.session(RES, mats, [], _dark(), max_bounces=2)
    for _ in range(3):
        sess.frame(CAM, TGT)
    lit = _linear(sess)
    left = Sphere(radius=0.3, center=[-1.5, 0.6, 0.0])
    ws.set_tree(1, left.to_ir())
    sess.mark_scene_dirty()
    sess.frame(CAM, TGT)
    rows = ws._emitter_rows(mats)
    check("the emitter rows follow set_tree", np.allclose(sess._rows[-2:], rows) and rows[1, 0] < -1.0,
          f"{sess._rows[-2]}")
    for _ in range(3):
        sess.frame(CAM, TGT)
    moved = _linear(sess)
    half = RES[0] // 2
    # the camera's right is -x, so x < 0 is the right half of the image
    check("the light moves with it", moved[half:].mean() > lit[half:].mean() and moved[:half].mean() < lit[:half].mean(),
          f"right {lit[half:].mean():.4f} -> {moved[half:].mean():.4f}")
    ws.set_hidden([0, 1, 0])
    sess.mark_scene_dirty()
    for _ in range(3):
        sess.frame(CAM, TGT)
    check("a hidden emitter lights nothing", float(_linear(sess).max()) < 1e-6 and sess._rows[sess._mat_rows + 4, 2] == 0,
          f"max {float(_linear(sess).max()):.2e}")
    # no emitters: the stream of random numbers, so the image, is as before
    plain = [Material((0.7, 0.7, 0.7)), Material((0.2, 0.4, 0.9)), Material((0.8, 0.3, 0.3), coat=0.6)]
    ws2 = wgsl_run.WgslScene([o.to_ir() for o in objs])
    from fluidform.ir.wgsl_scene import Environment, Light
    env = Environment(skylight_enabled=True)
    a = ws2.path_trace(CAM, TGT, plain, [Light(pos=(0, 3, -2), intensity=30.0, type=0)], env, RES, samples=4)
    check("no emitters: deterministic and finite", bool(np.isfinite(a).all()) and np.array_equal(
        a, ws2.path_trace(CAM, TGT, plain, [Light(pos=(0, 3, -2), intensity=30.0, type=0)], env, RES, samples=4)))


if __name__ == "__main__":
    from fluidform.ir import wgsl_run
    if not wgsl_run.available():
        print("  [SKIP] wgpu unavailable")
        sys.exit(77)   # run_tests.py reports SKIP
    test_rows(wgsl_run)
    test_irradiance(wgsl_run)
    test_unbiased(wgsl_run)
    test_noise(wgsl_run)
    test_session(wgsl_run)
    failed = _results.count(False)
    print(f"\n{len(_results) - failed}/{len(_results)} checks passed")
    sys.exit(1 if failed else 0)
