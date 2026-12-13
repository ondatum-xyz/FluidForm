"""Counterfactual for the Rust feasibility study: plain NumPy evaluation over a
ThreadPoolExecutor (ufuncs release the GIL) vs NumPy single call vs Rust tape.

usage: python threaded_numpy.py bench [rand2M|grid256] [reps]
       python threaded_numpy.py mem <scene> <set> <workers|0=single> <chunk>
"""
import os, sys, time, resource, subprocess
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import fluidform
from fluidform.ir import numpy_eval
from scenes import SCENES
from rs import compile

HERE = os.path.dirname(os.path.abspath(__file__))
assert fluidform.__file__.startswith(os.path.dirname(os.path.dirname(HERE))), fluidform.__file__

def points(name):
    if name == "rand2M":
        return np.random.default_rng(0).uniform(-2, 2, (2_000_000, 3))
    g = np.linspace(-2, 2, 256)
    out = np.empty((256 ** 3, 3))
    slab = 256 * 256
    yy, zz = np.meshgrid(g, g, indexing="ij")
    for i, x in enumerate(g):              # build in x-slabs
        s = out[i * slab:(i + 1) * slab]
        s[:, 0] = x; s[:, 1] = yy.ravel(); s[:, 2] = zz.ravel()
    return out

def threaded(node, p, workers, chunk, pool):
    out = np.empty(len(p))
    def job(a):
        out[a:a + chunk] = numpy_eval.evaluate(node, p[a:a + chunk])
    list(pool.map(job, range(0, len(p), chunk)))
    return out

def load():
    return subprocess.check_output(["uptime"]).decode().strip()

def best(fn, reps):
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter(); r = fn(); ts.append(time.perf_counter() - t0)
    return min(ts), r

def bench(setname, reps):
    p = points(setname)
    W, C = (4, 8, 10), (65536, 262144, 1048576)
    if os.environ.get("CHUNKS"):           # restrict chunk sweep (grid run is slow)
        C = tuple(int(x) for x in os.environ["CHUNKS"].split(","))
    pools = {w: ThreadPoolExecutor(w) for w in W}
    print(f"== {setname} N={len(p)} reps(best-of)={reps}  numpy {np.__version__}  {fluidform.__file__}")
    for scene in ("union50", "mix120"):
        node = SCENES[scene](); tape, tp = compile(node)
        print(f"-- {scene} [{len(tp)} instr]  load: {load()}", flush=True)
        times = {}
        ref = None
        for rnd in range(reps):            # alternate configs within each round
            t, r = best(lambda: numpy_eval.evaluate(node, p), 1)
            if ref is None: ref = r
            times.setdefault("numpy single", []).append(t)
            for w in W:
                for c in C:
                    t, r = best(lambda: threaded(node, p, w, c, pools[w]), 1)
                    assert np.array_equal(r.view(np.uint64), ref.view(np.uint64)), (scene, w, c)
                    times.setdefault(f"numpy thr w={w:2d} chunk={c//1024}k", []).append(t)
            t, r = best(lambda: tape.eval(p, threads=1), 1)
            times.setdefault("rust 1T", []).append(t)
            t, r = best(lambda: tape.eval(p, threads=0), 3)
            times.setdefault("rust allT", []).append(t)
            print(f"   round {rnd} done  load: {load()}", flush=True)
        b = {k: min(v) for k, v in times.items()}
        npw, raw = b["numpy single"], b["rust allT"]
        print(f"   {'config':28s} {'best s':>8s} {'vs np1':>7s} {'vs rustAll':>10s}   all runs")
        for k, v in b.items():
            print(f"   {k:28s} {v:8.3f} {npw/v:6.2f}x {v/raw:9.2f}x slower   {' '.join(f'{x:.3f}' for x in times[k])}", flush=True)
        print("   threaded results bitwise identical to single call: yes (asserted)")
    print("load:", load())

def mem(scene, setname, workers, chunk):
    p = points(setname); node = SCENES[scene]()
    base = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if workers == 0:
        numpy_eval.evaluate(node, p)
    else:
        with ThreadPoolExecutor(workers) as pool: threaded(node, p, workers, chunk, pool)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss   # bytes on macOS
    print(f"mem {scene} {setname} workers={workers} chunk={chunk//1024}k: peak RSS {peak/2**20:.0f} MiB (after input alloc {base/2**20:.0f} MiB)")

if __name__ == "__main__":
    if sys.argv[1] == "bench":
        bench(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 3)
    else:
        mem(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]))
