import os, sys, time, resource, subprocess
import numpy as np
from fluidform.ir import numpy_eval
from scenes import SCENES
from rs import compile

def cpu():
    r = resource.getrusage(resource.RUSAGE_SELF); return r.ru_utime + r.ru_stime

def timeit(fn, reps):
    walls, cpus = [], []
    for _ in range(reps):
        c0, t0 = cpu(), time.perf_counter(); fn(); walls.append(time.perf_counter() - t0); cpus.append(cpu() - c0)
    i = int(np.argmin(walls)); return walls[i], cpus[i], float(np.median(walls))

print("load:", subprocess.check_output(["uptime"]).decode().strip())
rng = np.random.default_rng(0)
rand = rng.uniform(-2, 2, (2_000_000, 3))
g = np.linspace(-2, 2, 256)
grid = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3).copy()
sets = {"rand2M": rand, "grid256^3": grid}
import os
if os.environ.get("ONLY"): sets = {k: v for k, v in sets.items() if k == os.environ["ONLY"]}
which = sys.argv[1:] or list(SCENES)
print(f"{'scene':8s} {'points':10s} {'numpy wall':>11s} {'np cpu':>7s} | {'rs 1T wall':>10s} {'x':>6s} | {'rs allT wall':>12s} {'cpu':>6s} {'x':>6s}")
for name in which:
    node = SCENES[name](); t, tp = compile(node)
    for pname, p in sets.items():
        reps_np = 3 if name == "sphere" else 2
        res = {"np": [], "r1": [], "ra": []}
        for rnd in range(2):   # alternate
            res["np"].append(timeit(lambda: numpy_eval.evaluate(node, p), reps_np if rnd == 0 else 1))
            res["r1"].append(timeit(lambda: t.eval(p, threads=1), 2))
            res["ra"].append(timeit(lambda: t.eval(p, threads=0), 5))
        best = {k: min(v, key=lambda x: x[0]) for k, v in res.items()}
        npw, npc, _ = best["np"]; r1w, _, _ = best["r1"]; raw, rac, _ = best["ra"]
        print(f"{name:8s} {pname:10s} {npw:10.3f}s {npc:6.2f}s | {r1w:9.3f}s {npw/r1w:5.1f}x | {raw:11.4f}s {rac:5.2f}s {npw/raw:5.1f}x   [{len(tp)} instr]", flush=True)
print("load:", subprocess.check_output(["uptime"]).decode().strip())
