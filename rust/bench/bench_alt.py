"""Rust tape interpreter vs existing packages (numexpr, numba) on the same tape.
usage: python bench_alt.py [scene ...]   env: SETS=rand2M,grid256  CODEGEN=0/1  NUMPY=0/1"""
import os, sys, time, resource, subprocess
import numpy as np, numba, numexpr as ne
from fluidform.ir import numpy_eval, tape as T
from scenes import SCENES
from rs import compile
import alt

def cpu():
    r = resource.getrusage(resource.RUSAGE_SELF); return r.ru_utime + r.ru_stime

def timeit(fn, reps):
    best = None
    for _ in range(reps):
        c0, t0 = cpu(), time.perf_counter(); fn(); w = time.perf_counter() - t0; c = cpu() - c0
        if best is None or w < best[0]: best = (w, c)
    return best

def threads(n):
    numba.set_num_threads(n); ne.set_num_threads(n)

print("load:", subprocess.check_output(["uptime"]).decode().strip(), "| numba", numba.__version__, numba.threading_layer() if False else "", "numexpr", ne.__version__, flush=True)
rng = np.random.default_rng(0)
sets = {}
want = os.environ.get("SETS", "rand2M,grid256").split(",")
if "rand2M" in want: sets["rand2M"] = rng.uniform(-2, 2, (2_000_000, 3))
if "grid256" in want:
    g = np.linspace(-2, 2, 256)
    sets["grid256"] = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3).copy()
which = sys.argv[1:] or list(SCENES)
NT = numba.config.NUMBA_NUM_THREADS
for name in which:
    node = SCENES[name](); rt, tp = compile(node)
    t0 = time.perf_counter(); nt = alt.NumexprTape(tp); tb_ne = time.perf_counter() - t0
    ni = alt.NumbaInterp(tp); t0 = time.perf_counter(); ni.eval(sets[next(iter(sets))][:10]); tc_ni = time.perf_counter() - t0
    meth = {
        "rust": (lambda p: rt.eval(p, threads=1), lambda p: rt.eval(p, threads=0)),
        "numexpr": (lambda p: nt.eval(p), lambda p: nt.eval(p)),
        "numexpr-blk64k": (lambda p: nt.eval(p, block=65536), lambda p: nt.eval(p, block=65536)),
        "numba-interp": (ni.eval, ni.eval),
    }
    if os.environ.get("CODEGEN", "1") == "1":
        t0 = time.perf_counter(); ng = alt.NumbaCodegen(tp); ng.compile(sets[next(iter(sets))]); tc_ng = time.perf_counter() - t0
        meth["numba-codegen"] = (ng.eval, ng.eval)
        print(f"# {name}: numba codegen compile (first call) {tc_ng:.1f}s for {len(tp)} instrs", flush=True)
    print(f"# {name}: {len(tp)} instrs; numexpr {len(nt.steps)} exprs built in {tb_ne:.2f}s; numba interp first call {tc_ni:.2f}s", flush=True)
    for pname, p in sets.items():
        res = {}
        if os.environ.get("NUMPY", "1") == "1":
            res[("numpy", 1)] = timeit(lambda: numpy_eval.evaluate(node, p), 1)
        for rnd in range(2):
            for m, (f1, fa) in meth.items():
                threads(1); r1 = timeit(lambda: f1(p), 1 if name != "sphere" else 3)
                threads(NT); ra = timeit(lambda: fa(p), 3)
                for k, r in (((m, 1), r1), ((m, NT), ra)):
                    if k not in res or r[0] < res[k][0]: res[k] = r
        base = res[("rust", NT)][0]
        for (m, th), (w, c) in res.items():
            print(f"{name:8s} {pname:8s} {m:15s} {'1T' if th == 1 else 'allT':4s} wall {w:8.4f}s cpu {c:7.2f}s  x{w / base:6.1f} vs rust-allT", flush=True)
print("load:", subprocess.check_output(["uptime"]).decode().strip())
