import sys, time, os, numpy as np, json
import fluidform.marching_cubes as mc
from skimage import measure
G = "/private/tmp/claude-501/s/935745381185/scratchpad/grids"
OUT = "/private/tmp/claude-501/s/935745381185/scratchpad/out"; os.makedirs(OUT, exist_ok=True)
T = {}
def timed(name, fn):
    def w(*a, **k):
        t0, c0 = time.perf_counter(), time.process_time()
        r = fn(*a, **k)
        T[name] = [T.get(name, [0,0])[0] + time.perf_counter()-t0, T.get(name,[0,0])[1] + time.process_time()-c0]
        return r
    return w
orig_mc = measure.marching_cubes
mc.measure.marching_cubes = timed("mc", orig_mc)
def run(name, res, tol=None, write=True):
    d = np.load(f"{G}/{name}_{res}.npz"); g, o, st = d["grid"], d["origin"].astype(np.float64), float(d["step"][0])
    def sample(origin, step, shape):
        s = float(np.asarray(step).ravel()[0])
        if abs(s - st) > 1e-9:  # coarse pass
            k = int(round(s / st)); i0 = np.rint((np.asarray(origin) - o) / st).astype(int)
            sub = g[i0[0]::k, i0[1]::k, i0[2]::k]
            pad = [(0, max(0, shape[a] - sub.shape[a])) for a in range(3)]
            sub = np.pad(sub, pad, mode="edge")[:shape[0], :shape[1], :shape[2]]
            return [sub]
        i0 = np.rint((np.asarray(origin) - o) / st).astype(int)
        return [g[i0[0]:i0[0]+shape[0], i0[1]:i0[1]+shape[1], i0[2]:i0[2]+shape[2]]]
    T.clear()
    t0, c0 = time.perf_counter(), time.process_time()
    m = mc._mesh_fields(sample, 1, o, np.full(3, st), g.shape, tol)[0]
    tot = [time.perf_counter()-t0, time.process_time()-c0]
    r = dict(case=f"{name}_{res}", tol=tol, V=len(m.vertices), F=len(m.faces), total=tot, mc=T.get("mc"), simplify=T.get("simp"))
    if write:
        for ext, fn in (("stl", lambda p: m.export(p)), ("3mf", lambda p: __import__("fluidform.threemf", fromlist=["x"]).write_3mf(p, [("p", m, (0.5,0.5,0.5))]))):
            t0, c0 = time.perf_counter(), time.process_time()
            fn(f"{OUT}/{name}_{res}.{ext}")
            r[ext] = [time.perf_counter()-t0, time.process_time()-c0, os.path.getsize(f"{OUT}/{name}_{res}.{ext}")]
        t0 = time.perf_counter(); r["watertight"] = bool(m.is_watertight); r["wt_check_s"] = time.perf_counter()-t0
        np.savez(f"{OUT}/py_{name}_{res}.npz", v=m.vertices, f=m.faces)
    print(json.dumps(r, default=lambda x: round(x, 3) if isinstance(x, float) else x), flush=True)
import fluidform.mesh_simplify as ms
ms.simplify = timed("simp", ms.simplify)
os.system("uptime")
for rep in range(int(sys.argv[1]) if len(sys.argv) > 1 else 1):
    for name in ("smooth", "gyroid"):
        for res in (128, 256, 512):
            run(name, res, write=(rep == 0))
if len(sys.argv) > 2:
    for name in ("smooth", "gyroid"):
        for res in (128, 256):
            d = np.load(f"{G}/{name}_{res}.npz"); run(name, res, tol=float(d["step"][0]) * 0.5, write=False)
os.system("uptime")
