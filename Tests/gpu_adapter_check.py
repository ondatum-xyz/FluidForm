"""
Tests/gpu_adapter_check.py
==========================
Helpers for the GPU jobs (.github/workflows/gpu-software.yml, gpu-metal.yml).

    python Tests/gpu_adapter_check.py Vulkan   # FluidForm's adapter is on Vulkan, or exit 1
    python Tests/gpu_adapter_check.py --grid   # the scene grid: bake, lookup and render, a step at a time
    python Tests/gpu_adapter_check.py --suites # the suites that run on wgpu, for run_tests.py

The check opens the device the way the renderer does (``wgsl_run._get_device``),
prints the adapter and its limits, and runs one small evaluation and one small
render, so a backend that can't build the pipelines fails here first.
"""
from __future__ import annotations

import os
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "Tests"))

# Suites that render or evaluate on wgpu but carry no gpu tag.
_WGSL_PREFIXES = ("wgsl_", "wgpu_")
_SKIP_TAGS = {"slow", "macos", "timing"}


def gpu_suites() -> list[str]:
    import run_tests
    out = []
    for s in run_tests.SUITES:
        tags = set(s.get("tags", ()))
        if tags & _SKIP_TAGS:
            continue
        if tags & {"gpu", "needs_gpu"} or s["name"].startswith(_WGSL_PREFIXES):
            out.append(s["name"])
    return out


def check(backend: str) -> int:
    import numpy as np
    from fluidform.ir import wgsl_run

    dev = wgsl_run._get_device()
    info = dict(dev.adapter.info)
    print("adapter:", info)
    keys = ("max-storage-buffers-per-shader-stage", "max-storage-buffer-binding-size",
            "max-buffer-size", "max-compute-workgroup-size-x", "max-compute-invocations-per-workgroup")
    print("limits: ", {k: dev.limits[k] for k in keys if k in dev.limits})
    if info.get("backend_type") != backend:
        print(f"FAIL: wanted {backend}, got {info.get('backend_type')}")
        return 1

    from fluidform import Box, Camera, Gyroid, Scene, Sphere
    s = Sphere(center=(0.0, 0.0, 0.0), radius=10.0)
    pts = np.array([[0, 0, 0], [10, 0, 0], [20, 0, 0]], dtype=np.float32)
    got = np.asarray(wgsl_run.compile(s.to_ir()).evaluate(pts))
    print("sphere at 0, 10, 20 mm:", np.round(got, 4))
    if not np.allclose(got, [-10, 0, 10], atol=1e-3):
        print("FAIL: wrong distances")
        return 1

    # A sphere traced with per-tile leaf lists: under FXC (wgpu's default
    # Direct3D 12 compiler) this lost the WARP device; wgsl_run uses DXC.
    from fluidform import ir
    d, _, _ = wgsl_run.WgslScene([ir.Sphere(2.0)]).trace(np.array([0.0, 1.0, -9.0]), np.zeros(3), (80, 50), 24.0)
    print("traced sphere:", int((d >= 0).sum()), "hits")
    if not 800 < int((d >= 0).sum()) < 1000:
        print("FAIL: traced sphere")
        return 1

    part = Box(center=(0.0, 0.0, 0.0), bounds=(8.0, 8.0, 8.0))
    part.intersection(Gyroid(period=6.0, thickness=0.5), k=0.0)
    scene = Scene(name="check", res=(64, 64), objects=[part], headless=True,
                  camera=Camera((20.0, 16.0, 24.0), (0.0, 0.0, 0.0)))
    img = np.asarray(scene.render_image(samples=4, res=(64, 64)))
    print("render:", img.shape, img.dtype, "mean", float(img.mean()))
    if not np.isfinite(img).all() or float(img.std()) == 0.0:
        print("FAIL: blank or non-finite render")
        return 1
    print("OK")
    return 0


def check_grid(wgsl_run) -> int:
    """The scene's baked grid, a step at a time: the bake (WGSL vs NumPy), the
    WGSL lookup vs scene_sampling.grid_values, and a cached render vs the
    analytic one."""
    import numpy as np
    from fluidform import Box, Scene, Sphere
    from fluidform.ir.from_scene import wgsl_inputs
    from fluidform.scene_sampling import grid_values, sample_grid
    from fluidform.grid_store import scene_grid

    objs = [Box(center=(0.0, 0.0, 0.0), bounds=(1.0, 0.6, 0.8)), Sphere(center=(1.2, 0.4, 0.0), radius=0.5)]
    sc = Scene(name="grid", res=(64, 48), objects=objs, headless=True, sdf_cache=True)
    sc.sync_objects_to_gpu()
    sc._ensure_grid_clean()
    g = sc.grid_store.array
    lo, hi = sc.grid_bounds()
    gmin = np.asarray(sc.grid_bounds_min, np.float64)
    step = np.asarray(sc.grid_size, np.float64) / (np.array(g.shape) - 1.0)
    ref = sample_grid(sc, gmin, step, g.shape, backend="numpy")
    e_bake = float(np.abs(g - ref).max())
    print(f"grid: {g.shape}, bake vs NumPy max {e_bake:.2e}")

    rng = np.random.default_rng(1)
    lo, hi = np.asarray(lo, np.float32), np.asarray(hi, np.float32)
    pts = (lo + rng.random((4000, 3)) * (hi - lo)).astype(np.float32)
    got = sc.grid_store.sample_wgsl(pts, lo, hi)
    want = grid_values(g, lo, hi, pts)
    e_look = float(np.abs(got - want).max())
    print(f"grid: WGSL lookup vs NumPy max {e_look:.2e}")

    gr = scene_grid(sc)
    trees = [o.to_ir() for o in objs]
    ws = wgsl_run.WgslScene(trees, grid=gr, grid_store=sc.grid_store)
    plain = wgsl_run.WgslScene(trees)
    e_eval = e_trace = float("inf")
    try:
        d, ids = ws.evaluate(pts)
        e_eval = float(np.abs(d - want).max())
        print(f"grid: scene field vs NumPy max {e_eval:.2e}, ids {sorted(set(ids.tolist()))}")
    except Exception:
        traceback.print_exc()
    cam, tgt = (3.0, 2.2, -4.5), (0.3, 0.0, 0.0)
    try:
        da, ia, _ = ws.trace(cam, tgt, res=(64, 48))
        db, ib, _ = plain.trace(cam, tgt, res=(64, 48))
        e_trace = float(((ia >= 0) != (ib >= 0)).mean())
        print(f"grid: traced hits {int((ia >= 0).sum())} vs analytic {int((ib >= 0).sum())}"
              f" ({e_trace:.1%} disagree)")
    except Exception:
        traceback.print_exc()
    _, mats, lights, env = wgsl_inputs(sc)
    a = ws.path_trace(cam, tgt, mats, lights, env, (64, 48), samples=16)
    b = plain.path_trace(cam, tgt, mats, lights, env, (64, 48), samples=16)
    e_img = float(np.abs(a - b).mean())
    print(f"grid: cached render vs analytic MAE {e_img:.4f}"
          f" (cached: mean {float(np.nanmean(a)):.3f}, nan {int(np.isnan(a).sum())};"
          f" analytic: mean {float(b.mean()):.3f})")
    out = os.environ.get("FLUIDFORM_CHECK_OUT")
    if out:
        os.makedirs(out, exist_ok=True)
        np.save(os.path.join(out, "grid_cached.npy"), a)
        np.save(os.path.join(out, "grid_analytic.npy"), b)
    bad = [n for n, ok in (("bake", e_bake < 1e-3), ("lookup", e_look < 1e-4), ("field", e_eval < 1e-4),
                           ("trace", e_trace < 0.02), ("render", e_img < 0.02)) if not ok]
    if bad:
        print("FAIL: grid " + ", ".join(bad))
        return 1
    print("OK")
    return 0


if __name__ == "__main__":
    if sys.argv[1:] == ["--suites"]:
        print(" ".join(gpu_suites()))
        sys.exit(0)
    if sys.argv[1:] == ["--grid"]:
        from fluidform.ir import wgsl_run
        print("adapter:", dict(wgsl_run._get_device().adapter.info)["backend_type"])
        sys.exit(check_grid(wgsl_run))
    sys.exit(check(sys.argv[1]))
