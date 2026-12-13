"""E: a grid lookup against the formula, per point. usage: exp_e.py case"""
import sys, time, numpy as np, rep_lib as R
from scipy import ndimage
from fluidform import grid_store, scene_sampling, cpu_parallel
from fluidform.ir import wgsl_run

name = sys.argv[1]
c = R.cases({name})[name]
rng = np.random.default_rng(5)

def best(fn, reps=3):
    ts = []
    for _ in range(reps):
        t = time.perf_counter(); fn(); ts.append(time.perf_counter() - t)
    return min(ts), float(np.median(ts))

def row(what, n, fn, reps=3, **kw):
    R.guard()
    fn()                                    # warm: compile pipelines, page in
    b, m = best(fn, reps)
    R.emit("e_speed", case=name, what=what, points=n, best_s=b, median_s=m, ns_per_point=b / n * 1e9,
           mpts_per_s=n / b / 1e6, **kw)

n_cpu, n_gpu = 2_000_000, 16_000_000
# GridStore.sample_wgsl dispatches (n + 63) // 64 workgroups on one axis, so one call takes at most 65535 * 64 points
def gl(st, pts, gmin, gmax, step=4_000_000):
    return np.concatenate([st.sample_wgsl(pts[a:a + step], gmin, gmax) for a in range(0, len(pts), step)])
P = (c.lo + rng.random((n_gpu, 3)) * (c.hi - c.lo)).astype(np.float32)
Pc = P[:n_cpu].astype(np.float64)
# near-surface points, as a consumer that walks the surface sees them (coherent in memory terms: sorted by cell)
order = np.lexsort((P[:, 2], P[:, 1], P[:, 0]))
Psorted = P[order]

# formula
row("formula numpy threaded (float64)", n_cpu, lambda: [cpu_parallel.evaluate(t, Pc) for t in c.trees], threads=True)
from fluidform.ir import numpy_eval
row("formula numpy one thread (float64)", 500_000, lambda: [numpy_eval.evaluate(t, Pc[:500_000]) for t in c.trees])
row("formula wgsl, points uploaded", n_gpu, lambda: c.gpu(P))
for N in (256, 512):
    o, h, shape, gmax = c.grid_spec(N)
    tot = int(np.prod(shape))
    row(f"formula wgsl, whole grid N={N} (sample_grid_union)", tot,
        lambda: wgsl_run.sample_grid_union(c.trees, [0] * len(c.trees), o, (h, h, h), shape), shape=list(shape))
for N in (256, 512):
    grid, gmin, h, gmax = c.sample(N)
    row(f"lookup numpy scene_sampling.grid_values (smoothstep) N={N}", n_cpu, lambda: scene_sampling.grid_values(grid, gmin, gmax, Pc))
    row(f"lookup numpy plain trilinear (rep_lib) N={N}", n_cpu, lambda: R.trilinear(grid, gmin, h, Pc))
    co = ((Pc - gmin) / h).T.copy()
    row(f"lookup scipy map_coordinates order=1 (compiled, one thread) N={N}", n_cpu, lambda: ndimage.map_coordinates(grid, co, order=1, mode="nearest"))
    st = grid_store.GridStore(grid.shape); st.set(grid)
    row(f"lookup wgsl GridStore.sample_wgsl random points N={N}", n_gpu, lambda: gl(st, P, gmin, gmax))
    row(f"lookup wgsl GridStore.sample_wgsl sorted points N={N}", n_gpu, lambda: gl(st, Psorted, gmin, gmax))
    if N == 256:
        det = grid_store.bake_detail(grid, gmin, gmax, 4, c.gpu, max_bytes=4 << 30)
        if det is not None:
            st.set_detail(det)
            row("lookup wgsl with detail layer f=4, N=256", n_gpu, lambda: gl(st, P, gmin, gmax), bricks=int(len(det.bricks)))
            row("lookup numpy grid_values with detail layer f=4, N=256", n_cpu, lambda: scene_sampling.grid_values(grid, gmin, gmax, Pc, det))
            st.set_detail(None)
    st._gpu = None
    del grid, st
