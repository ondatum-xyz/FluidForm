"""
Tests/bench_sdf_ir_guard.py
===========================
What does the step guard cost? Ribbon scenes traced through the WGSL scene
with the guard as shipped, with the constant guard forced (no per-point
guard), and with no guard at all (the floor: it tunnels, so read its step
count as a lower bound only). Mean steps are exact; times are medians of
interleaved runs, so on a loaded machine read them as an ordering.

    python Tests/bench_sdf_ir_guard.py [runs]
"""
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import taichi as ti

ti.init(arch=ti.cpu, offline_cache=False, log_level=ti.WARN)

from fluidform.primitives import Box, Sphere
from fluidform.ir import wgsl_run, wgsl_scene

V = lambda *a: ti.Vector([float(x) for x in a])
RES = (640, 400)
REPEAT = 20
T_MAX = 64.0
YS = [-0.9 + 1.8 * i / 7 for i in range(8)]
CAM = np.array([2.5, 1.5, -7.0])


def ribbon(y):
    return Box(center=V(0, y, 0), bounds=V(3.0, 0.03, 1.2))


def same_axis():
    return [ribbon(y).apply_twist(1.2, axis=0) for y in YS]


def stacked_same_axis():
    return [ribbon(y).apply_twist(0.8, axis=0).apply_twist(0.4, axis=0) for y in YS]


def different_axes():
    return [ribbon(y).apply_twist(0.8, axis=0).apply_twist(0.5, axis=1) for y in YS]


def under_csg():
    return [ribbon(y).apply_twist(1.2, axis=0).subtraction(Sphere(center=V(0.4, y, 0), radius=0.5), k=0.0)
            for y in YS]


SCENES = (("same axis (per-point guard)", same_axis),
          ("two twists, same axis", stacked_same_axis),
          ("two twists, different axes", different_axes),
          ("twist under CSG", under_csg))


def variant(mode):
    real = (wgsl_scene._guarded, wgsl_scene._twist_point)
    if mode == "constant":
        wgsl_scene._twist_point = lambda tree, guarded: False
    elif mode == "none":
        wgsl_scene._guarded = lambda tree: False
        wgsl_scene._twist_point = lambda tree, guarded: False
    return real


def build(make, mode):
    real = variant(mode)
    try:
        return wgsl_run.WgslScene([o.to_ir() for o in make()])
    finally:
        wgsl_scene._guarded, wgsl_scene._twist_point = real


def main(runs):
    tgt = np.zeros(3)
    for name, make in SCENES:
        scenes = {m: build(make, m) for m in ("shipped", "constant", "none")}
        times = {m: [] for m in scenes}
        kw = dict(ray_aware=False, leaf_lists=False)
        for w in scenes.values():
            w.trace(CAM, tgt, RES, T_MAX, **kw)
            w.trace(CAM, tgt, RES, T_MAX, repeat=REPEAT, **kw)
        for _ in range(runs):
            for m, w in scenes.items():
                ts = []
                for _ in range(3):
                    t = time.perf_counter()
                    w.trace(CAM, tgt, RES, T_MAX, repeat=REPEAT, **kw)
                    ts.append((time.perf_counter() - t) * 1e3 / REPEAT)
                times[m].append(min(ts))
        print(f"\n{name}")
        ref = scenes["shipped"].trace(CAM, tgt, RES, T_MAX, **kw)
        for m, w in scenes.items():
            d, _, st = w.trace(CAM, tgt, RES, T_MAX, **kw)
            both = (d >= 0) & (ref[0] >= 0)
            err = np.abs(d[both] - ref[0][both]).max() if both.any() else 0.0
            print(f"  {m:8s} mean steps {st.mean():5.1f}  hits {int((d >= 0).sum()):6d}"
                  f"  max |depth - shipped| {err:6.3f}  median {statistics.median(times[m]):6.2f} ms")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 5)
