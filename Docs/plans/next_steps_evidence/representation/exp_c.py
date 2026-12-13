"""C: the detail layer (grid_store.bake_detail): memory, bake time, surface and normal error.
usage: exp_c.py case N factor [factor...]"""
import sys, time, warnings, numpy as np, rep_lib as R
from fluidform import grid_store
import exp_a_fns as A

name, N, Fs = sys.argv[1], int(sys.argv[2]), [int(x) for x in sys.argv[3:]]
c = R.cases({name})[name]
rng = np.random.default_rng(3)
NP = 40_000
truth = R.true_surface_points(c, NP, 1.0, rng, band=0.2)
gt = c.grad64(truth); gtn = np.linalg.norm(gt, axis=1)
grid, gmin, h, gmax = c.sample(N)
ncross = len(R.crossing_cells(grid))
for f in Fs:
    R.guard()
    t = time.time()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        det = grid_store.bake_detail(grid, gmin, gmax, f, c.gpu, max_bytes=4 << 30)
    dt = time.time() - t
    default_cap = None
    if det is None:
        R.emit("c_detail", case=name, N=N, h=h, factor=f, kept=None, note="over 4 GiB cap: " + str(w[-1].message)[:120],
               bake_s=dt, crossing_cells=ncross, grid_bytes=int(grid.nbytes))
        continue
    K = len(det.bricks)
    row = dict(case=name, N=N, h=h, factor=f, fine_h=h / f, kept_bricks=K, crossing_cells=ncross,
               bricks_per_crossing_cell=K / max(ncross, 1), grid_bytes=int(grid.nbytes), index_bytes=int(det.index.nbytes),
               brick_bytes=int(det.bricks.nbytes), total_bytes=int(grid.nbytes + det.nbytes),
               dense_fine_bytes=int(4 * np.prod([(s - 1) * f + 1 for s in grid.shape])),
               over_default_2GiB=bool(det.bricks.nbytes > grid_store.DETAIL_MAX_BYTES), bake_s=dt, rss_gb=R.rss_gb())
    R.emit("c_detail", **row)
    g = R.lookup("detail", grid, gmin, gmax, h, det)
    ps, _ = R.grid_surface_points(g, grid, gmin, h, NP, rng)
    d, _ = R.first_order_distance(c, ps)
    R.emit("c_surface", case=name, N=N, h=h, factor=f, direction="grid_to_true", **R.stats(d, h))
    d2 = np.abs(g(truth)) / np.maximum(gtn, 0.25)
    R.emit("c_surface", case=name, N=N, h=h, factor=f, direction="true_to_grid", **R.stats(d2, h))
    NS = 20_000
    ds, fs = R.shoot(c.gpu, ps[:NS], A.gradient(g, ps[:NS], h / f), h)
    R.emit("c_shoot", case=name, N=N, h=h, factor=f, direction="grid_to_true", **R.shoot_stats(ds, fs, h))
    ok = gtn[:NS] > 1e-6
    ds, fs = R.shoot(g, truth[:NS][ok], gt[:NS][ok], h)
    R.emit("c_shoot", case=name, N=N, h=h, factor=f, direction="true_to_grid", **R.shoot_stats(ds, fs, h))
    # share of true surface points that fall in a cell with a brick
    cell = np.clip(np.floor((truth - gmin) / h).astype(int), 0, np.array(grid.shape) - 2)
    has = det.index[cell[:, 0], cell[:, 1], cell[:, 2]] >= 0
    R.emit("c_cover", case=name, N=N, factor=f, true_surface_in_brick=float(has.mean()))
    a = A.ang(A.gradient(g, truth, h / f), gt)
    R.emit("c_normals", case=name, N=N, h=h, factor=f, tap="voxel/factor", at="true surface", **A.astats(a))
    del det
