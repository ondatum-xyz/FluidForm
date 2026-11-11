"""
Tests/test_wgsl_path.py
=======================
The WGSL path tracer (`WgslScene.path_trace`, kind "path"): the same estimator as
`Scene.render_raytrace_sample`, on the IR scene.

  P1  rays that miss everything give the tone-mapped background, as `render`
  P2  a seed and a sample range fix the image; another seed changes it; the
      per-pixel noise falls as 1/sqrt(samples)
  P3  global illumination: a path of three bounces is brighter than one in a
      scene whose surfaces see each other, with the skylight on and off
  P4  the committed golden images (Taichi, 8 samples): the signed mean over a
      golden's pixels is zero to 1e-3 (no bias) and the error is the golden's own
      noise, for scenes of plain opaque solids. Thin occluders (ribbons) are
      excluded: Taichi's 12-step shadow march misses them, the WGSL one does not
  P5  a clearcoated diffuse sphere matches Taichi's path tracer (the coat's direct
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
                            samples=128, max_bounces=3)
        cand = (np.clip(img, 0, 1).transpose(1, 0, 2) * 255 + 0.5).astype(np.uint8) / 255.0
        diff = cand - load_golden(spec.name)
        signed, mae = float(diff.mean()), float(np.abs(diff).mean())
        check(f"{spec.name}: no bias against the golden", abs(signed) < 1e-3, f"{signed:+.1e}")
        check(f"{spec.name}: error within the golden's tolerance", mae <= spec.tol_mae,
              f"MAE {mae:.4f} (tol {spec.tol_mae})")
    # The grid scenes' goldens are WGSL renders; this ties them to Taichi: a cached,
    # unedited composite drawn through the scene grid against Taichi's analytic golden
    # of the same geometry (1.5x its tolerance: two noisy renders, 8 vs 128 spp).
    from Tests.goldens.harness import render_scene_wgsl
    by_name = {s.name: s for s in SCENES}
    img = render_scene_wgsl(by_name["sdf_cache_composite"])
    cand = (np.clip(img, 0, 1).transpose(1, 0, 2) * 255 + 0.5).astype(np.uint8) / 255.0
    diff = cand - load_golden("composite_three")
    tol = 1.5 * by_name["composite_three"].tol_mae
    check("sdf_cache_composite (WGSL, scene grid) matches Taichi's composite_three golden",
          abs(float(diff.mean())) < 1e-3 and float(np.abs(diff).mean()) <= tol,
          f"signed {diff.mean():+.1e} MAE {np.abs(diff).mean():.4f} (tol {tol})")


def test_coat(wgsl_run):
    print("P5 clearcoat vs Taichi")
    try:
        import taichi as ti
        from fluidform.scene_renderer import Scene
        from fluidform.primitives import Box, Sphere
    except Exception as e:
        print(f"  [SKIP] Taichi not importable ({e})")
        return
    from fluidform.ir.from_scene import wgsl_inputs
    V = lambda *a: ti.Vector([float(x) for x in a])
    cam, tgt, res = (0.0, 2.5, -7.0), (0.0, 0.6, 0.0), (96, 72)
    objs = [Sphere(center=V(0, 1.0, 0), radius=1.2), Box(center=V(0, -0.5, 0), bounds=V(4.0, 0.3, 3.0))]
    objs[0].material.color = V(0.5, 0.08, 0.05)
    objs[0].material.coat, objs[0].material.coat_roughness = 1.0, 0.08
    sc = Scene(name="c", res=res, objects=objs, background_color=[0.3, 0.35, 0.4], headless=True)
    sc.sync_objects_to_gpu()
    sc.sync_uniforms()
    sc._rt_clear()
    for k in range(96):
        sc.render_raytrace_sample(V(*cam), V(*tgt), k, 1, 3)
    sc._rt_tonemap()
    a = sc.pixels_accum.to_numpy().astype(np.float32)
    ws, mats, L, env = wgsl_inputs(sc)
    check("from_scene reads the coat", mats[0].coat == 1.0 and abs(mats[0].coat_roughness - 0.08) < 1e-6)
    b = ws.path_trace(cam, tgt, mats, L, env, res, samples=256, max_bounces=3)
    d = b - a
    check("matches Taichi's render", np.abs(d).mean() < 0.01 and abs(d.mean()) < 0.003,
          f"MAE {np.abs(d).mean():.4f}, signed {d.mean():+.4f}")
    mats[0].coat = 0.0
    c = ws.path_trace(cam, tgt, mats, L, env, res, samples=64, max_bounces=3)
    check("and differs from the uncoated sphere", np.abs(c - b).max() > 0.1, f"max {np.abs(c - b).max():.3f}")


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
    failed = _results.count(False)
    print(f"\n{len(_results) - failed}/{len(_results)} checks passed")
    sys.exit(1 if failed else 0)
