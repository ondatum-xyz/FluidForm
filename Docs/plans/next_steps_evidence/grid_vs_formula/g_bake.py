"""Bake cost: the scene's 256^3 grid from the formula, GPU (auto) and NumPy, and other sizes
(128, 512: unsupported configurations, the Scene hard-codes 256).  usage: g_bake.py <scene> <n,n,...>"""
import sys, time
import numpy as np
import common as C
name = sys.argv[1]
C.open_results("g_bake")
from fluidform import scene_sampling
for n in [int(x) for x in sys.argv[2].split(",")]:
    sc = C.make_scene(name, sdf_cache=True, grid_n=n)
    sc._update_grid_bounds()
    gmin = np.asarray(sc.grid_bounds_min, np.float64); gsize = np.asarray(sc.grid_size, np.float64)
    res = tuple(sc.grid_res); step = gsize / (np.array(res) - 1.0)
    rec = dict(scene=name, grid_n=n, supported=(n == 256), n_objects=len(sc.objects), grid_mib=round(4 * n ** 3 / 2**20, 1))
    for backend in (("auto", "numpy") if C.gpu_on() else ("numpy",)):
        try:
            t0 = time.perf_counter(); a = scene_sampling.sample_grid(sc, gmin, step, res, backend=backend); first = time.perf_counter() - t0
            best, _, a = C.timed(lambda: scene_sampling.sample_grid(sc, gmin, step, res, backend=backend), 2 if backend == "auto" else 1); best = min(best, first) if backend == "numpy" else best
            rec[f"bake_{backend}_first_s"] = round(first, 3); rec[f"bake_{backend}_s"] = round(best, 3)
            if backend == "auto": ga = a
            else:
                if "bake_auto_s" in rec:
                    rec["gpu_vs_numpy_max_abs_diff"] = float(np.abs(ga - a).max()); del ga
            del a
        except Exception as e:
            rec[f"bake_{backend}_error"] = f"{type(e).__name__}: {e}"[:200]
    t0 = time.perf_counter(); sc.bake_sdf_grid(); rec["scene_bake_sdf_grid_s"] = round(time.perf_counter() - t0, 3)
    C.emit("g_bake", rec)
    del sc
