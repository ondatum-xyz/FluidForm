"""A (interpolation / surface error), G (normals), and part of B (true surface the grid misses).
usage: exp_a.py case N [N...]"""
import sys, time, numpy as np, rep_lib as R

name, Ns = sys.argv[1], [int(x) for x in sys.argv[2:]]
c = R.cases({name})[name]
rng = np.random.default_rng(1)
NP = 60_000
NS = 30_000
t = time.time()
truth = R.true_surface_points(c, NP, 1.0, rng, band=0.2)
gt = c.grad64(truth)
gtn = np.linalg.norm(gt, axis=1)
print("truth points", len(truth), round(time.time() - t, 1), "s", flush=True)

def ang(a, b):
    a = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-30)
    b = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-30)
    return np.degrees(np.arccos(np.clip((a * b).sum(1), -1, 1)))

def gradient(g, p, tap):
    out = np.empty((len(p), 3))
    for a in range(3):
        d = np.zeros(3); d[a] = tap
        out[:, a] = (g(p + d) - g(p - d)) / (2 * tap)
    return out

def astats(x):
    return {"n": int(len(x)), "mean_deg": float(x.mean()), "p50_deg": float(np.percentile(x, 50)),
            "p95_deg": float(np.percentile(x, 95)), "p99_deg": float(np.percentile(x, 99)), "max_deg": float(x.max())}

for N in Ns:
    R.guard()
    t = time.time()
    grid, gmin, h, gmax = c.sample(N)
    ts = time.time() - t
    cells = None
    for mode in ("tri", "smooth"):
        g = R.lookup(mode, grid, gmin, gmax, h)
        # value error near the surface
        p = c.lo + rng.random((400_000, 3)) * (gmax - c.lo)
        f = c.f64(p); m = np.abs(f) < 2 * h
        ve = np.abs(g(p[m]) - f[m])
        R.emit("a_value", case=name, N=N, shape=list(grid.shape), h=h, mode=mode, **R.stats(ve, h))
        # grid surface -> true surface
        ps, ncross = R.grid_surface_points(g, grid, gmin, h, NP, rng)
        d, gn = R.first_order_distance(c, ps)
        R.emit("a_surface", case=name, N=N, h=h, mode=mode, direction="grid_to_true", crossing_cells=ncross,
               sample_s=ts, **R.stats(d, h))
        # true surface -> grid surface (first order: the lookup's value over the formula's slope)
        d2 = np.abs(g(truth)) / np.maximum(gtn, 0.25)
        R.emit("a_surface", case=name, N=N, h=h, mode=mode, direction="true_to_grid", **R.stats(d2, h))
        # the same two distances by search along the normal (robust where the field is not a distance)
        ng0 = gradient(g, ps, h)
        ds, fs = R.shoot(c.gpu, ps[:NS], ng0[:NS], h)
        R.emit("a_shoot", case=name, N=N, h=h, mode=mode, direction="grid_to_true", **R.shoot_stats(ds, fs, h))
        ok = gtn[:NS] > 1e-6
        ds, fs = R.shoot(g, truth[:NS][ok], gt[:NS][ok], h)
        R.emit("a_shoot", case=name, N=N, h=h, mode=mode, direction="true_to_grid", **R.shoot_stats(ds, fs, h))
        # normals at grid surface points: the lookup's central difference (one-voxel tap) against the formula's gradient
        ng = gradient(g, ps, h)
        a = ang(ng, c.grad64(ps))
        R.emit("g_normals", case=name, N=N, h=h, mode=mode, tap="1 voxel", at="grid surface", **astats(a))
        a = ang(gradient(g, truth, h), gt)
        R.emit("g_normals", case=name, N=N, h=h, mode=mode, tap="1 voxel", at="true surface", **astats(a))
        if mode == "tri":
            a = ang(gradient(g, truth, 0.25 * h), gt)
            R.emit("g_normals", case=name, N=N, h=h, mode=mode, tap="0.25 voxel", at="true surface", **astats(a))
    # the formula's own central-difference normal with a one-voxel tap (what a formula renderer with the same tap gets)
    a = ang(gradient(c.f64, truth, h), gt)
    R.emit("g_normals", case=name, N=N, h=h, mode="formula", tap="1 voxel", at="true surface", **astats(a))
    print("N", N, "done", round(time.time() - t, 1), "s rss", round(R.rss_gb(), 2), flush=True)
    del grid
