"""
Tests/test_wgsl_thin_wall.py
============================
Rays and light through thin walls on the WGSL renderer (issue #286). Its T1 (a baked direct_sdf
shell kept by bake.keep_thin) went with the direct_sdf bake (after_0.2.0 step 5).

  T2  shadow rays converge: the infill_gyroid and composite_three goldens' scenes
      path-trace as with a 1024-step shadow march (SHADOW_STEPS was 48 and a ray
      out of steps counted as lit: light leaked through the lattice)
  T3  the trace kernel's hits on an over-estimating field (the scene grid's
      smoothstep-trilinear samples) lie on the surface: a sample under it after
      one over it is closed in on by secant steps, not taken where it landed

Needs wgpu (skips without it). Run standalone:
    python Tests/test_wgsl_thin_wall.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import taichi as ti

ti.init(arch=ti.gpu, offline_cache=True, log_level=ti.ERROR)

from fluidform.ir import wgsl_scene as ws

_results = []


def check(name, ok, detail=""):
    _results.append(bool(ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


CAM, TGT = (0.0, 1.6, -3.2), (0.0, -0.2, 0.0)


def _golden(name, steps=None, min_step=None):
    from Tests.goldens.harness import render_scene
    from Tests.goldens.scenes import SCENES
    old = ws.SHADOW_STEPS, ws.SHADOW_MIN_STEP
    try:
        if steps:
            ws.SHADOW_STEPS, ws.SHADOW_MIN_STEP = steps, min_step
        return render_scene(next(s for s in SCENES if s.name == name))
    finally:
        ws.SHADOW_STEPS, ws.SHADOW_MIN_STEP = old


def test_shadow_convergence(wgsl_run):
    print("T2 shadow rays converge on the lattice goldens")
    check("a ray out of steps counts as shadowed", ws.SHADOW_EXHAUSTED == 0.0, f"{ws.SHADOW_EXHAUSTED}")
    for name in ("infill_gyroid", "composite_three"):
        a, ref = _golden(name), _golden(name, 1024, 0.0005)
        d = np.abs(a - ref).max(-1)
        n_px = int((d > 2 / 255).sum())
        check(f"{name}: as a 1024-step shadow march (<= 20 pixels over 2/255)", n_px <= 20,
              f"{n_px} pixels, max {d.max():.3f}")


def test_trace_refine(wgsl_run):
    print("T3 trace hits on an over-estimating field")
    from fluidform.grid_store import scene_grid
    from fluidform.ir.from_scene import wgsl_inputs
    from fluidform.primitives import Box, Sphere
    from fluidform.scene_renderer import Scene
    from fluidform.scene_sampling import grid_values
    V = lambda *a: ti.Vector([float(x) for x in a])
    objs = [Box(center=V(0, 0, 0), bounds=V(1.0, 0.6, 0.8)), Sphere(center=V(1.2, 0.4, 0.0), radius=0.5)]
    sc = Scene(name="t", res=(64, 64), objects=objs, headless=True, sdf_cache=True)
    sc.sync_objects_to_gpu()
    sc._ensure_grid_clean()
    w, *_ = wgsl_inputs(sc)
    gr = scene_grid(sc)
    res = (200, 150)
    for relaxed in (False, True):
        depth, ids, _ = w.trace(CAM, TGT, res=res, t_max=20.0, relaxed=relaxed)
        hit = np.argwhere(ids >= 0)
        pts = np.array([o + depth[i, j] * d for (i, j) in hit for o, d in [w.pixel_ray(CAM, TGT, res, i, j)]])
        f = np.abs(np.asarray(grid_values(sc.grid_store.array, gr.lo, gr.hi, pts)))
        check(f"relaxed={relaxed}: every hit within the hit tolerance of the surface (|f| <= 0.0011)",
              len(hit) > 1000 and f.max() <= 0.0011, f"{len(hit)} hits, max |f| {f.max():.5f}")


if __name__ == "__main__":
    try:
        from fluidform.ir import wgsl_run
        if not wgsl_run.available():
            raise RuntimeError("no wgpu adapter")
    except Exception as e:
        print(f"  [SKIP] wgpu unavailable ({e})")
        sys.exit(0)
    test_shadow_convergence(wgsl_run)
    test_trace_refine(wgsl_run)
    failed = _results.count(False)
    print(f"\n{len(_results) - failed}/{len(_results)} checks passed")
    sys.exit(1 if failed else 0)
