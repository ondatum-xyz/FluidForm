"""
Tests/bench_sdf_ir.py
=====================
SDF IR prototype vs the existing closure API, on one shape: a Box ∩ Gyroid,
smooth-intersected and twisted (the kind of part type_id 33 dispatches).

Measures, per path:
  cold   first kernel compile + first evaluation
  edit   change the twist rate and evaluate again (existing: rebuild the
         objects, which re-traces and recompiles; IR: rewrite the param field)
  eval   warm evaluation of the same points (median of 5)

"IR spec" is the IR compiled with specialize=True: values baked in as
constants, like the closures, so edits recompile but evaluation can fold.

Kernel caches are off, so "cold" is a real compile. Not a CI suite: timing.

    python Tests/bench_sdf_ir.py [--arch cpu|gpu] [--points N]
"""
import argparse
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import taichi as ti

ap = argparse.ArgumentParser()
ap.add_argument("--arch", default="cpu", choices=["cpu", "gpu"])
ap.add_argument("--points", type=int, default=2_000_000)
args = ap.parse_args()
ti.init(arch=getattr(ti, args.arch), offline_cache=False, log_level=ti.WARN)

import fluidform as ff
from fluidform import ir
from fluidform.ir import taichi_lower

C = (0.5, -0.25, 0.75)
PTS = (np.random.default_rng(0).uniform(-4, 4, (args.points, 3)) + C).astype(np.float32)


def existing(k_twist):
    b = ff.Box(center=ti.Vector(list(C)), bounds=ti.Vector([2.0, 3.0, 1.5]))
    g = ff.Gyroid(period=1.7, thickness=0.25, center=ti.Vector(list(C)))
    b.intersection(g, k=0.15)
    b.apply_twist(k_twist, axis=1)

    @ti.kernel
    def run(p: ti.types.ndarray(dtype=ti.math.vec3, ndim=1),
            out: ti.types.ndarray(dtype=ti.f32, ndim=1)):
        for i in range(p.shape[0]):
            out[i] = b.SDF(p[i])

    def evaluate():
        out = np.empty(len(PTS), dtype=np.float32)
        run(PTS, out)
        return out
    return evaluate


def tree(k_twist):
    return (ir.Box((2.0, 3.0, 1.5)).at(C)
            .intersect(ir.Gyroid(1.7, 0.25).at(C), k=0.15)
            .twist(k_twist, axis=1, pivot=C))


def timed(fn):
    t = time.perf_counter()
    out = fn()
    ti.sync()
    return time.perf_counter() - t, out


def warm(fn):
    return statistics.median(timed(fn)[0] for _ in range(5))


# Pay Taichi's one-off JIT start-up before anything is timed, so "cold"
# is only that path's own compile.
taichi_lower.compile(ir.Sphere(1.0)).evaluate(PTS[:10])

cold_old, ref = timed(lambda: existing(0.4)())
ev = existing(0.4)  # a fresh closure chain is a fresh kernel
timed(ev)
edit_old, _ = timed(lambda: existing(0.7)())
eval_old = warm(ev)

cold_new, got = timed(lambda: taichi_lower.compile(tree(0.4)).evaluate(PTS))
edit_new, _ = timed(lambda: taichi_lower.compile(tree(0.7)).evaluate(PTS))
prog = taichi_lower.compile(tree(0.4))
eval_new = warm(lambda: prog.evaluate(PTS))
assert prog.compile_count == 1
err = float(np.abs(prog.evaluate(PTS) - ref).max())

cold_spec, _ = timed(lambda: taichi_lower.compile(tree(0.4), specialize=True).evaluate(PTS))
edit_spec, _ = timed(lambda: taichi_lower.compile(tree(0.7), specialize=True).evaluate(PTS))
spec = taichi_lower.compile(tree(0.4), specialize=True)
eval_spec = warm(lambda: spec.evaluate(PTS))
err = max(err, float(np.abs(spec.evaluate(PTS) - ref).max()))

print(f"arch={args.arch}, {args.points:,} points, max |IR - existing| = {err:.2e}\n")
print(f"{'':10}{'existing':>12}{'IR':>12}{'IR spec':>12}")
for name, *ts in [("cold", cold_old, cold_new, cold_spec), ("edit", edit_old, edit_new, edit_spec),
                  ("eval", eval_old, eval_new, eval_spec)]:
    print(f"{name:10}" + "".join(f"{t * 1e3:10.1f}ms" for t in ts))
