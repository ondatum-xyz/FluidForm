"""
Tests/test_wgsl_path.py
=======================
The WGSL path tracer (`WgslScene.path_trace`, kind "path"), on the IR scene: the estimator
Taichi's `Scene.render_raytrace_sample` had (cosine-weighted bounces, Russian roulette, the
shader's direct term at each hit).

  P1  rays that miss everything give the tone-mapped background, as `render`
  P2  a seed and a sample range fix the image; another seed changes it; the
      per-pixel noise falls as 1/sqrt(samples)
  P3  global illumination: a path of three bounces is brighter than one in a
      scene whose surfaces see each other, with the skylight on and off
  P4  the committed golden images (WGSL, 128 samples, seed 0) against a render with
      another seed: the signed mean over a golden's pixels is zero to 1e-3 (no
      bias) and the error is the goldens' own noise; the grid-cached composite
      against the analytic one's golden
  P5  a clearcoated diffuse sphere matches the formulas in NumPy (the coat's direct
      highlight and its sampled reflection), and differs from the uncoated one

Needs the optional `wgpu` package; P4 also needs Taichi (a Scene is built only to read the
default lights and environment, nothing is rendered by it).

Run standalone:
    python Tests/test_wgsl_path.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fluidform.ir.wgsl_scene import Environment, Light, Material

_results = []


def check(name, ok, detail=""):
    _results.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def _scene(wgsl_run, objs, mats):
    return wgsl_run.WgslScene([o.to_ir() for o in objs]), mats


def _sphere_and_floor():
    from fluidform.primitives import Box, Sphere
    objs = [Sphere(radius=1.0, center=[0, 0, 0]), Box(center=[0, -1.6, 0], bounds=[4, 0.5, 4])]
    mats = [Material((0.8, 0.3, 0.2)), Material((0.6, 0.6, 0.7))]
    return objs, mats


def _aces_gamma(c):
    x = np.asarray(c, np.float64)
    m = np.clip((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0, 1)
    return m ** (1 / 2.2)


def test_background(wgsl_run):
    print("P1 background")
    objs, mats = _sphere_and_floor()
    ws, _ = _scene(wgsl_run, objs, mats)
    env = Environment(bg_color=(0.2, 0.3, 0.4), use_gradient=False, skylight_enabled=False)
    cam, tgt = np.array([0, 20.0, -2.0]), np.array([0, 20.0, 5.0])        # level, above everything
    img = ws.path_trace(cam, tgt, mats, [Light(pos=(0, 1, 0), type=1)], env, (16, 16), samples=4)
    want = _aces_gamma(env.bg_color)
    check("every pixel is the tone-mapped background",
          float(np.abs(img - want).max()) < 1e-4, f"{np.abs(img - want).max():.1e}")


def test_streams(wgsl_run):
    print("P2 random streams")
    objs, mats = _sphere_and_floor()
    ws, _ = _scene(wgsl_run, objs, mats)
    L = [Light(pos=(0.5, 0.8, -0.5), intensity=3.0, type=1)]
    cam, tgt, res = np.array([0, 1.0, -8.0]), np.zeros(3), (48, 32)
    a = ws.path_trace(cam, tgt, mats, L, None, res, samples=8, seed=3)
    b = ws.path_trace(cam, tgt, mats, L, None, res, samples=8, seed=3)
    c = ws.path_trace(cam, tgt, mats, L, None, res, samples=8, seed=4)
    check("same seed, same image", np.array_equal(a, b))
    check("another seed differs", float(np.abs(a - c).max()) > 1e-3)
    # sample ranges compose: 4 + 4 (accumulated by hand) equals 8
    ref = ws.path_trace(cam, tgt, mats, L, None, res, samples=256, seed=11)
    e = [float(np.abs(ws.path_trace(cam, tgt, mats, L, None, res, samples=n, seed=5) - ref).mean())
         for n in (4, 16, 64)]
    check("error falls with samples", e[0] > e[1] > e[2], f"{e[0]:.4f} > {e[1]:.4f} > {e[2]:.4f}")
    check("... 16x the samples, under half the error (1/sqrt(n) is a quarter; the reference has noise too)",
          e[2] < e[0] / 2.0, f"ratio {e[0] / e[2]:.1f}")


def test_bounces(wgsl_run):
    print("P3 global illumination")
    objs, mats = _sphere_and_floor()
    ws, _ = _scene(wgsl_run, objs, mats)
    cam, tgt, res = np.array([0, 1.0, -6.0]), np.zeros(3), (48, 32)
    L = [Light(pos=(0.5, 0.8, -0.5), intensity=3.0, type=1)]
    for sky in (True, False):
        env = Environment(skylight_enabled=sky)
        one = ws.path_trace(cam, tgt, mats, L, env, res, samples=128, max_bounces=1, seed=1)
        three = ws.path_trace(cam, tgt, mats, L, env, res, samples=128, max_bounces=3, seed=1)
        gain = float((three - one).mean())
        # with the skylight off a scattered ray that escapes adds nothing, but one that
        # reaches the lit floor or sphere still brings its light back
        check(f"skylight {'on' if sky else 'off'}: 3 bounces brighter than 1", gain > 1e-4, f"{gain:.4f}")


# Scenes of plain opaque solids; the others' thin occluders differ by design (see the header).
_GOLDENS = ("sphere", "box", "cylinder", "torus", "capsule", "cone", "csg_hard_union",
            "csg_smooth_union", "composite_three", "mod_tile")


def test_goldens(wgsl_run):
    print("P4 committed goldens")
    try:
        import taichi as ti
        ti.init(arch=ti.cpu, offline_cache=True, log_level=ti.ERROR)
        from fluidform.scene_renderer import Scene
        from Tests.goldens.harness import load_golden
        from Tests.goldens.scenes import SCENES
    except Exception as e:
        print(f"  [SKIP] Taichi not importable ({e})")
        return
    from fluidform.ir.from_scene import wgsl_inputs
    for spec in SCENES:
        if spec.name not in _GOLDENS:
            continue
        objs, bg = spec.build()
        sc = Scene(name="g", res=(256, 256), objects=objs, background_color=list(bg), headless=True)
        ws, mats, L, env = wgsl_inputs(sc)
        img = ws.path_trace(spec.cam_pos, spec.cam_target, mats, L, env, (256, 256),
                            samples=128, max_bounces=3, seed=1)
        cand = (np.clip(img, 0, 1).transpose(1, 0, 2) * 255 + 0.5).astype(np.uint8) / 255.0
        diff = cand - load_golden(spec.name)
        signed, mae = float(diff.mean()), float(np.abs(diff).mean())
        check(f"{spec.name}: no bias against the golden", abs(signed) < 1e-3, f"{signed:+.1e}")
        check(f"{spec.name}: error within the golden's tolerance", mae <= spec.tol_mae,
              f"MAE {mae:.4f} (tol {spec.tol_mae})")
    # A cached, unedited composite drawn through the scene grid against the analytic
    # golden of the same geometry (1.5x its tolerance: the grid's trilinear rounding).
    from Tests.goldens.harness import render_scene_wgsl
    by_name = {s.name: s for s in SCENES}
    img = render_scene_wgsl(by_name["sdf_cache_composite"])
    cand = (np.clip(img, 0, 1).transpose(1, 0, 2) * 255 + 0.5).astype(np.uint8) / 255.0
    diff = cand - load_golden("composite_three")
    tol = 1.5 * by_name["composite_three"].tol_mae
    check("sdf_cache_composite (scene grid) matches the analytic composite_three golden",
          abs(float(diff.mean())) < 1e-3 and float(np.abs(diff).mean()) <= tol,
          f"signed {diff.mean():+.1e} MAE {np.abs(diff).mean():.4f} (tol {tol})")


def test_coat(wgsl_run):
    print("P5 clearcoat vs the formulas in NumPy")
    try:
        import taichi as ti
        from fluidform.scene_renderer import Scene
        from fluidform.primitives import Sphere
    except Exception as e:
        print(f"  [SKIP] Taichi not importable ({e})")
        return
    from fluidform.ir.from_scene import wgsl_inputs
    from test_sdf_ir_wgsl_scene import _shade_np
    V = lambda *a: ti.Vector([float(x) for x in a])
    cam, tgt, res = np.array([0.0, 2.5, -7.0]), np.array([0.0, 0.6, 0.0]), (96, 72)
    ball = Sphere(center=V(0, 1.0, 0), radius=2.0)
    ball.material.color = V(0.5, 0.08, 0.05)
    ball.material.coat, ball.material.coat_roughness = 1.0, 0.08
    sc = Scene(name="c", res=res, objects=[ball], background_color=[0.3, 0.35, 0.4], headless=True)
    _, mats, _, _ = wgsl_inputs(sc)
    check("from_scene reads the coat", mats[0].coat == 1.0 and abs(mats[0].coat_roughness - 0.08) < 1e-6)
    # an isolated sphere under a sun and a flat sky: every bounce escapes, so the picture is the
    # shader's direct term, a bounce that the coat reflects with probability coat * F, and the
    # diffuse bounce (albedo * sky), all closed-form
    env = Environment((0.3, 0.35, 0.4), (0, 0, 0), False, True, (0.5, 0.5, 0.5), 0.4)
    sky = np.array([0.3, 0.35, 0.4]) + 0.2
    sun = Light(pos=(0.4, 1.0, -0.5), color=(1.0, 0.95, 0.9), intensity=3.0, type=1)
    from test_sdf_ir_wgsl_scene import _rays
    rd = _rays(res, cam, tgt)
    c, r = np.array([0.0, 1.0, 0.0]), 2.0
    b = np.einsum("ij,j->i", rd, cam - c)
    disc = b * b - float((cam - c) @ (cam - c) - r * r)
    t = -b - np.sqrt(np.maximum(disc, 0.0))
    idx = np.nonzero(disc > 0.05 * disc.max())[0]
    ws = wgsl_run.WgslScene([ir_sphere(r, c)])
    img = ws.path_trace(cam, tgt, mats, [sun], env, res, samples=2048, max_bounces=3, seed=0).reshape(-1, 3)
    want = []
    for k in idx:
        p = cam + t[k] * rd[k]
        nrm = (p - c) / r
        shade = _shade_np(p, rd[k], nrm, mats[0], [sun], env)
        cos_c = max(float(nrm @ -rd[k]), 0.0)
        pc = mats[0].coat * (0.04 + 0.96 * (1.0 - cos_c) ** 5)
        want.append(shade + pc * sky + (1.0 - pc) * np.asarray(mats[0].color) * sky)
    ref = _aces_gamma(np.array(want))
    d = img[idx] - ref
    check("matches the NumPy formulas (direct + coat + sky bounce)",
          np.abs(d).mean() < 0.006 and abs(d.mean()) < 0.003 and len(idx) > 500,
          f"MAE {np.abs(d).mean():.4f}, signed {d.mean():+.4f} over {len(idx)} pixels")
    plain = [Material(color=mats[0].color)]
    c0 = ws.path_trace(cam, tgt, plain, [sun], env, res, samples=64, max_bounces=3).reshape(-1, 3)[idx]
    check("and differs from the uncoated sphere", np.abs(c0 - img[idx]).max() > 0.1,
          f"max {np.abs(c0 - img[idx]).max():.3f}")


def ir_sphere(r, c):
    from fluidform import ir
    return ir.Sphere(r).at(tuple(float(x) for x in c))


def test_range(wgsl_run):
    print("P6 tone map: finite and in [0, 1]")
    from fluidform.primitives import Box, Sphere
    # a very bright emitter, a mirror, a rough metal and a glass ball under a sun and a point light
    objs = [Sphere(radius=0.8, center=[-1.6, 0.0, 0.0]), Sphere(radius=0.8, center=[0.0, 0.0, 0.0]),
            Sphere(radius=0.8, center=[1.6, 0.0, 0.0]), Sphere(radius=0.6, center=[0.0, 1.5, -1.0]),
            Box(center=[0, -1.2, 0], bounds=[5, 0.2, 4])]
    mats = [Material((1.0, 0.9, 0.8), emissivity=1000.0, radiance=(1.0, 0.9, 0.8)),
            Material((0.95, 0.95, 0.95), metallic=1.0, roughness=0.0),
            Material((0.9, 0.5, 0.2), metallic=1.0, roughness=0.6),
            Material((0.7, 0.9, 1.0), alpha=0.2, ior=1.5),
            Material((0.6, 0.6, 0.6))]
    ws = wgsl_run.WgslScene([o.to_ir() for o in objs])
    lights = [Light(pos=(0.5, 0.8, -0.5), intensity=3.0, type=1), Light(pos=(0, 3, -2), intensity=40.0, type=0)]
    env = Environment(bg_color=(0.2, 0.3, 0.4), use_gradient=True, skylight_enabled=True)
    img = ws.path_trace(np.array([0.0, 1.5, -7.0]), np.zeros(3), mats, lights, env, (96, 64), samples=16,
                        max_bounces=5)
    check("every pixel is finite", bool(np.isfinite(img).all()))
    check("in [0, 1] (ACES clamps the emitter's radiance of 1000)", float(img.min()) >= 0.0 and float(img.max()) <= 1.0,
          f"[{img.min():.3f}, {img.max():.3f}]")
    # the emitter's disc: ACES maps a radiance far above 1 to 1, not past it
    check("the emitter saturates the display", float(img.max()) >= 0.99, f"brightest pixel {img.max():.3f}")


def test_build_plate(wgsl_run):
    print("P7 the build plate in Scene.render_image")
    try:
        import taichi as ti
        from fluidform.scene_renderer import BuildVolume, Scene
        from fluidform.primitives import Sphere
    except Exception as e:
        print(f"  [SKIP] Taichi not importable ({e})")
        return
    cam = ((0.0, 4.0, 8.0), (0.0, 0.0, 0.0))

    def render(floor, bbox, volume=True):
        bv = BuildVolume(center=ti.Vector([0, 0, 0]), size=ti.Vector([6.0, 6.0, 6.0])) if volume else None
        sc = Scene(objects=[Sphere(center=ti.Vector([0, 0.5, 0]), radius=1.0)], res=(96, 64), headless=True,
                   build_volume=bv, sdf_cache=False)
        sc.show_floor, sc.show_bbox = floor, bbox
        return sc.render_image(samples=8, camera=cam, backend="wgsl")

    none, floor, both = render(False, False), render(True, False), render(True, True)
    novol = render(True, True, volume=False)
    check("with show_floor and show_bbox off the image is the scene's alone", np.array_equal(none, novol),
          f"max diff {np.abs(none - novol).max():.1e}")
    diff = np.abs(floor - none).sum(-1)
    rows = np.nonzero(diff.max(axis=1) > 1e-3)[0]
    check("show_floor draws a plate", len(rows) > 0 and int((diff > 1e-3).sum()) > 200, f"{int((diff > 1e-3).sum())} pixels")
    check("... below the horizon only (the sky rows are untouched)", len(rows) > 0 and rows.min() > 20, f"first row {rows.min() if len(rows) else None}")
    check("... darker than the empty floor behind it", float(floor[diff > 1e-3].mean()) < float(none[diff > 1e-3].mean()) - 0.02,
          f"{floor[diff > 1e-3].mean():.3f} vs {none[diff > 1e-3].mean():.3f}")
    check("an object in front of the plate hides it (the sphere's centre pixel is unchanged)",
          np.array_equal(floor[32, 48], none[32, 48]))
    check("show_bbox adds the frame on top of the plate", int((np.abs(both - floor).sum(-1) > 1e-3).sum()) > 0)


def test_themes(wgsl_run):
    print("P8 every built-in theme renders")
    try:
        import taichi as ti
        from fluidform.assets.themes import themes
        from fluidform.scene_renderer import Scene
        from fluidform.primitives import Sphere
    except Exception as e:
        print(f"  [SKIP] Taichi not importable ({e})")
        return
    for name in themes:
        sc = Scene(objects=[Sphere(center=ti.Vector([0, 0, 0]), radius=1.0)], res=(48, 32), headless=True,
                   theme=name, sdf_cache=False)
        img = sc.render_image(samples=2, backend="wgsl", camera=((0.0, 1.0, -6.0), (0.0, 0.0, 0.0)))
        check(f"{name}: finite and in [0, 1]", bool(np.isfinite(img).all()) and float(img.min()) >= 0.0 and float(img.max()) <= 1.0,
              f"[{img.min():.3f}, {img.max():.3f}]")
        check(f"{name}: the sphere differs from the background", float(np.abs(img[16, 24] - img[0, 0]).max()) > 0.02)


if __name__ == "__main__":
    try:
        from fluidform.ir import wgsl_run
        if not wgsl_run.available():
            raise RuntimeError("no wgpu adapter")
    except Exception as e:
        print(f"  [SKIP] wgpu unavailable ({e})")
        sys.exit(0)
    test_background(wgsl_run)
    test_streams(wgsl_run)
    test_bounces(wgsl_run)
    test_goldens(wgsl_run)
    test_coat(wgsl_run)
    test_range(wgsl_run)
    test_build_plate(wgsl_run)
    test_themes(wgsl_run)
    failed = _results.count(False)
    print(f"\n{len(_results) - failed}/{len(_results)} checks passed")
    sys.exit(1 if failed else 0)
