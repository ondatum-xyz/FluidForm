"""
Tests/bench_sdf_ir_wgsl.py
==========================
Visibility pass, 640x400: the Taichi renderer vs the WGSL scene (wgpu), the
latter with and without ray-aware culling. Interleaved runs, median ms.
The Taichi time is `render_visibility` plus a sync. A single WGSL trace()
also builds its buffers and reads the 4 MB result back, which costs several
ms by itself (see the "overhead" line), so the WGSL rows time REPEAT
dispatches in one submission and divide: the shader without that set-up.

    python Tests/bench_sdf_ir_wgsl.py [runs]
"""
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import taichi as ti

ti.init(arch=ti.gpu, offline_cache=False, log_level=ti.WARN)

from fluidform.primitives import Box, Sphere
from fluidform.scene_renderer import Scene
from fluidform.ir import wgsl_run
from fluidform.ir.wgsl_scene import Environment, Light, Material

V = lambda *a: ti.Vector([float(x) for x in a])
RES = (640, 400)
REPEAT = 20
T_MAX = 64.0  # past the farthest object; trace()'s default of 16 would clip the 64-object grid


def ribbons8():
    ys = [-0.9 + 1.8 * i / 7 for i in range(8)]
    objs = [Box(center=V(0, y, 0), bounds=V(3.0, 0.03, 1.2)).apply_twist(1.2, axis=0) for y in ys]
    return objs, np.array([2.5, 1.5, -7.0])


def mixed64():
    objs = []
    for i in range(4):
        for j in range(4):
            for k in range(4):
                c = V(2.2 * (i - 1.5), 2.2 * (j - 1.5), 2.2 * (k - 1.5))
                m = (i + j + k) % 3
                if m == 0:
                    objs.append(Sphere(center=c, radius=0.8))
                elif m == 1:
                    objs.append(Box(center=c, bounds=V(0.6, 0.6, 0.6)).apply_twist(0.5, axis=1))
                else:
                    objs.append(Box(center=c, bounds=V(0.6, 0.5, 0.7)).apply_shear(k_xy=0.3))
    return objs, np.array([9.0, 7.0, -14.0])


def timed(f, n):
    f()
    ts = []
    for _ in range(n):
        t = time.perf_counter()
        f()
        ts.append((time.perf_counter() - t) * 1e3)
    return statistics.median(ts), min(ts), max(ts)


def main(runs):
    tgt = np.zeros(3)
    for name, make in (("ribbons x8", ribbons8), ("mixed x64", mixed64)):
        objs, cam = make()
        sc = Scene(objects=objs, res=RES, headless=True, build_volume=None, sdf_cache=False)
        sc._build_bvh()
        sc.sync_uniforms()
        u = sc.uniforms[None]
        sc.taa_jitter[None] = ti.Vector([0.0, 0.0])

        def taichi():
            sc.render_visibility(V(*cam), V(*tgt), sc.oob_mode, u.has_bv, u.bv_center,
                                 u.bv_bounds, 1, 0, 1)
            ti.sync()

        w = wgsl_run.WgslScene([o.to_ir() for o in objs])
        res = {}
        t0 = time.perf_counter()
        w.trace(cam, tgt, RES, T_MAX, ray_aware=False, leaf_lists=False)
        w.trace(cam, tgt, RES, T_MAX, ray_aware=True, leaf_lists=False)
        w.trace(cam, tgt, RES, T_MAX, leaf_lists=True)
        w.trace(cam, tgt, RES, T_MAX, ray_aware=False, leaf_lists=False, relaxed=True)
        w.trace(cam, tgt, RES, T_MAX, relaxed=True)
        cold = time.perf_counter() - t0
        cases = {"taichi": taichi,
                 "wgsl": lambda: w.trace(cam, tgt, RES, T_MAX, ray_aware=False, repeat=REPEAT,
                                         leaf_lists=False),
                 "wgsl ray-aware": lambda: w.trace(cam, tgt, RES, T_MAX, ray_aware=True, repeat=REPEAT,
                                                   leaf_lists=False),
                 "wgsl leaf lists": lambda: w.trace(cam, tgt, RES, T_MAX, repeat=REPEAT,
                                                    leaf_lists=True),
                 "wgsl relaxed": lambda: w.trace(cam, tgt, RES, T_MAX, ray_aware=False, repeat=REPEAT,
                                                 leaf_lists=False, relaxed=True),
                 "wgsl relaxed+lists": lambda: w.trace(cam, tgt, RES, T_MAX, repeat=REPEAT, relaxed=True)}
        for rep in range(runs):  # interleave the variants
            for label, f in cases.items():
                ms = timed(f, 5)[0]
                res.setdefault(label, []).append(ms / REPEAT if label != "taichi" else ms)
        d0, _, st0 = w.trace(cam, tgt, RES, T_MAX, ray_aware=False, leaf_lists=False)
        d1, _, st1 = w.trace(cam, tgt, RES, T_MAX, ray_aware=True, leaf_lists=False)
        print(f"\n{name}: {len(objs)} objects, {w.n_groups} share groups, "
              f"WGSL cold build of the pipelines {cold:.2f} s")
        for label, v in res.items():
            print(f"  {label:15s} median {statistics.median(v):6.2f} ms  (min {min(v):.2f}, max {max(v):.2f})")
        one = timed(lambda: w.trace(cam, tgt, RES, T_MAX, max_steps=1), 9)[0]
        print(f"  overhead of one trace() call (max_steps=1): {one:.2f} ms")
        # Shaded frame: Taichi's motion-preview tier + tonemap against trace + shade
        # (one render() call, so it includes the buffer set-up and readback).
        def taichi_shaded():
            sc.render_raytrace_motion(V(*cam), V(*tgt), 1, False)
            sc._rt_tonemap()
            ti.sync()

        L = [Light((5, 8, -6), (1, 0.95, 0.9), 2.0, 1), Light((-4, 4, -3), (0.6, 0.7, 1.0), 15.0, 0)]
        mats = [Material() for _ in objs]
        shaded = {"taichi": taichi_shaded,
                  "wgsl": lambda: w.render(cam, tgt, mats, L, Environment(), RES, T_MAX, repeat=REPEAT),
                  "wgsl+shadows": lambda: w.render(cam, tgt, mats, L, Environment(), RES, T_MAX,
                                                   repeat=REPEAT, shadows=True)}
        sres = {k: [] for k in shaded}
        for k, f in shaded.items():
            f()  # compile
        for rep in range(runs):
            for k, f in shaded.items():
                sres[k].append(timed(f, 5)[0] / (REPEAT if k.startswith("wgsl") else 1))
        print("  shaded frame (trace + shade; WGSL: REPEAT frames per submission, divided):")
        for k, v in sres.items():
            print(f"    {k:15s} median {statistics.median(v):6.2f} ms  (min {min(v):.2f}, max {max(v):.2f})")
        print(f"  hits: wgsl {(d0 >= 0).sum()}, ray-aware {(d1 >= 0).sum()}, "
              f"taichi {(sc.vis_id.to_numpy() >= 0).sum()};  mean steps {st0.mean():.1f} -> {st1.mean():.1f}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 5)
