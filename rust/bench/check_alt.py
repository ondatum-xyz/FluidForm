"""Bitwise check of the alternatives against numpy_eval (same points as check_rs.py)."""
import time, numpy as np
from fluidform.ir import numpy_eval, tape as T
from scenes import SCENES
import alt

def cmp(ref, got):
    fin = np.isfinite(ref) & np.isfinite(got)
    neq = np.count_nonzero(~((ref == got) | (np.isnan(ref) & np.isnan(got))))
    ul = np.max(np.abs(ref[fin].view(np.int64) - got[fin].view(np.int64))) if fin.any() else 0
    return f"max_ulps={ul} mismatches={neq} nan ref/got={np.isnan(ref).sum()}/{np.isnan(got).sum()}"

rng = np.random.default_rng(42)
p = rng.uniform(-2.5, 2.5, (500_000, 3))
p[:5] = [[0,0,0],[1e-300,0,0],[0,5,0],[np.inf,0,0],[np.nan,1,1]]
for name, f in SCENES.items():
    node = f(); tp = T.build(node)
    ref = numpy_eval.evaluate(node, p)
    t0 = time.perf_counter(); ne_t = alt.NumexprTape(tp); tne = time.perf_counter() - t0
    print(f"{name:8s} numexpr  ({len(ne_t.steps)} exprs, build {tne:.2f}s)", cmp(ref, ne_t.eval(p)), "| blocked", cmp(ref, ne_t.eval(p, block=65536)))
    t0 = time.perf_counter(); ni = alt.NumbaInterp(tp); ni.eval(p[:10]); tni = time.perf_counter() - t0
    print(f"{name:8s} nb-interp (first call {tni:.2f}s)", cmp(ref, ni.eval(p)))
    t0 = time.perf_counter(); ng = alt.NumbaCodegen(tp); ng.compile(p); tng = time.perf_counter() - t0
    print(f"{name:8s} nb-codegen (compile {tng:.2f}s)", cmp(ref, ng.eval(p)), flush=True)
