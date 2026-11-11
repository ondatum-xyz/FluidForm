"""
Tests/test_sdf_ir_slang_scene.py
================================
SDF IR: the Slang scene tracer. `slang_run.SlangScene` is `wgsl_run.WgslScene`
with its kernels translated from the WGSL, so each check here runs the same
scene both ways and compares: the WGSL result is the reference (it is itself
checked against Taichi and brute-force marches in test_sdf_ir_wgsl_scene).

  S1  the scene field (distance, object id) at random points
  S2  primary rays: BVH walk, tile leaf lists, ray-aware off, relaxed
  S3  shading: the unshadowed image, hard shadows
  S4  glass: Fresnel-split reflection and refraction, with and without lists
  S5  an edit (set_tree) and a point-cloud refresh show with no recompile

Needs `slangpy` with a target compiler and `wgpu` (the reference); without
either the suite skips.

Run standalone:
    python Tests/test_sdf_ir_slang_scene.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import taichi as ti

ti.init(arch=ti.cpu, offline_cache=False, log_level=ti.ERROR)

from fluidform import ir
from fluidform.ir.wgsl_scene import Environment, Light, Material

_results = []


def check(name, ok, detail=""):
    _results.append(bool(ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def ribbon(y, k=1.2):
    import test_sdf_ir_wgsl_scene as T
    return T.ribbon(y, k)


def pair(trees):
    from fluidform.ir import slang_run, wgsl_run
    return wgsl_run.WgslScene(trees), slang_run.SlangScene(trees)


def test_field():
    print("S1 scene field")
    rs = [ribbon(0.8 + 0.5 * k) for k in range(6)] + [ir.Sphere(0.6).at((2.5, 0.0, 0.0))]
    w, s = pair(rs)
    pts = np.random.default_rng(3).uniform(-3.5, 3.5, (4000, 3))
    dw, iw = w.evaluate(pts)
    ds, is_ = s.evaluate(pts)
    check("distance agrees with WGSL", float(np.abs(dw - ds).max()) < 2e-4, f"{np.abs(dw - ds).max():.1e}")
    check("object ids agree with WGSL", float((iw == is_).mean()) > 0.999, f"{(iw == is_).mean():.4f}")


def _agree(a, b):
    """Fraction of rays with the same object, and the worst hit-distance gap
    among rays that hit in both."""
    both = (a[1] >= 0) & (b[1] >= 0)
    gap = float(np.abs(a[0] - b[0])[both].max()) if both.any() else 0.0
    return float((a[1] == b[1]).mean()), gap, int(both.sum())


def test_trace():
    print("S2 primary rays")
    objs = [ribbon(0.5 + 0.4 * k) for k in range(8)] + [ir.Sphere(0.7).at((0.0, 4.5, 0.0))]
    w, s = pair(objs)
    cam, tgt, res = (0.0, 2.0, 9.0), (0.0, 1.8, 0.0), (96, 64)
    for label, kw in (("leaf lists (default)", {}), ("BVH walk", {"leaf_lists": False}),
                      ("not ray-aware", {"ray_aware": False, "leaf_lists": False}),
                      ("relaxed", {"relaxed": True})):
        a, b = w.trace(cam, tgt, res, **kw), s.trace(cam, tgt, res, **kw)
        same, gap, nb = _agree(a, b)
        check(f"{label}: same hits as WGSL", same > 0.999 and gap < 2e-3 and nb > 500,
              f"ids {same:.4f}, depth gap {gap:.1e}, {nb} hits")


def _scene():
    floor = ir.Box((15.0, 0.1, 15.0)).at((0, -0.1, 0))
    ball = ir.Sphere(0.7).at((0, 0.7, 0))
    rib = [ribbon(1.6 + 0.4 * k) for k in range(2)]
    objs = [floor, ball] + rib
    mats = [Material(color=(0.8, 0.8, 0.8)), Material(color=(0.9, 0.3, 0.2), metallic=1.0, roughness=0.3)] \
        + [Material(color=(0.2, 0.6, 0.9))] * len(rib)
    return objs, mats


def test_shading():
    print("S3 shading and shadows")
    objs, mats = _scene()
    w, s = pair(objs)
    cam, tgt, res = (0.0, 4.0, -6.0), (0.0, 0.8, 0.0), (96, 64)
    env = Environment(bg_color=(0.1, 0.12, 0.2), sky_zenith_color=(0.3, 0.4, 0.7), use_gradient=True,
                      skylight_enabled=True, skylight_color=(0.6, 0.6, 0.6), skylight_intensity=0.5)
    lights = [Light(pos=(0.6, 1.0, -0.4), intensity=3.0, type=1), Light(pos=(1.5, 3.0, -1.0), intensity=30.0, type=0)]
    for label, kw in (("unshadowed", {}), ("hard shadows", {"shadows": True})):
        a = w.render(cam, tgt, mats, lights, env, res, **kw)
        b = s.render(cam, tgt, mats, lights, env, res, **kw)
        err = np.abs(a - b)
        check(f"{label}: image matches WGSL", float(err.max()) < 5e-3 and float((err > 1e-3).mean()) < 0.01,
              f"max {err.max():.1e}, {(err > 1e-3).mean():.4f} of values over 1e-3")
    dark = s.render(cam, tgt, mats, lights[:1], env, res, shadows=True).mean(-1)
    lit = s.render(cam, tgt, mats, lights[:1], env, res, shadows=False).mean(-1)
    check("shadows darken some pixels and never brighten any", float((lit - dark).max()) > 0.05
          and float((dark - lit).max()) < 1e-3)


def test_glass():
    print("S4 glass")
    cam, tgt, res = (0.0, 0.0, -5.0), (0.0, 0.0, 0.0), (48, 48)
    env = Environment(bg_color=(0.2, 0.3, 0.4), use_gradient=False, skylight_enabled=True,
                      skylight_color=(0.6, 0.6, 0.6), skylight_intensity=0.5)
    ball = ir.Sphere(1.0)
    floor = ir.Box((15.0, 0.1, 15.0)).at((0, -1.2, 0))
    cols = [ir.Sphere(0.15).at((0.0, 0.0, 2.0 + 0.5 * k)) for k in range(24)]
    objs = [ball, floor] + cols
    mats = [Material(color=(0.9, 1.0, 0.8), alpha=0.2, ior=1.5), Material(color=(0.7, 0.7, 0.7))] \
        + [Material(color=(0.9, 0.3, 0.2))] * len(cols)
    sun = Light(pos=(0.3, 1.0, -0.6), intensity=3.0, type=1)
    w, s = pair(objs)
    for label, kw in (("lists", {"glass_lists": True}), ("BVH walk", {"glass_lists": False})):
        a = w.render(cam, tgt, mats, [sun], env, res, 64.0, glass=True, shadows=True, max_bounces=4, **kw)
        b = s.render(cam, tgt, mats, [sun], env, res, 64.0, glass=True, shadows=True, max_bounces=4, **kw)
        err = np.abs(a - b)
        check(f"glass, {label}: image matches WGSL", float(err.max()) < 1e-2 and float((err > 2e-3).mean()) < 0.01,
              f"max {err.max():.1e}, {(err > 2e-3).mean():.4f} of values over 2e-3")


def test_edit():
    print("S5 edits")
    import test_sdf_ir_pointcloud as C
    pc = C.cloud(20, radius=0.5, capacity=64)
    w, s = pair([pc.to_ir(), ir.Sphere(0.5).at((6.0, 0.0, 0.0))])
    del w
    pts = np.random.default_rng(9).uniform(-8, 8, (2000, 3))
    n0 = len(s._pipelines)
    s.evaluate(pts)
    n1 = len(s._pipelines)
    pc.load_from_numpy(np.random.default_rng(10).normal(-1.0, 2.0, (40, 3)))
    truth = pair([pc.to_ir(), ir.Sphere(0.5).at((6.0, 0.0, 0.0))])[0].evaluate(pts)[0]
    stale = np.abs(s.evaluate(pts)[0] - truth).max()
    s.refresh()
    d = np.abs(s.evaluate(pts)[0] - truth).max()
    check("a point-cloud edit shows after refresh, not before; no recompile",
          stale > 1e-2 and d < 2e-4 and len(s._pipelines) == n1, f"stale {stale:.1e}, refreshed {d:.1e}")
    t2 = ir.Sphere(0.9).at((6.0, 0.0, 0.0))
    s.set_tree(1, t2)
    d2 = np.abs(s.evaluate(pts)[0] - pair([pc.to_ir(), t2])[0].evaluate(pts)[0]).max()
    check("set_tree shows, same kernel", d2 < 2e-4 and len(s._pipelines) == n1 and n1 == n0 + 1, f"{d2:.1e}")


if __name__ == "__main__":
    try:
        from fluidform.ir import slang_run, wgsl_run
        if not slang_run.available() or not wgsl_run.available():
            raise RuntimeError("no working slangpy or wgpu device")
    except Exception as e:
        print(f"  [SKIP] needs slangpy (with a target compiler) and wgpu ({type(e).__name__}: {e})")
        sys.exit(0)
    test_field()
    test_trace()
    test_shading()
    test_glass()
    test_edit()
    failed = _results.count(False)
    print(f"\n{len(_results) - failed}/{len(_results)} checks passed")
    sys.exit(1 if failed else 0)
