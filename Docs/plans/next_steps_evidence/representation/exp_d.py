"""D: occupancy by resolution, streamed in x slabs (no full grid is held above 512).
usage: exp_d.py case N [N...]"""
import sys, time, math, numpy as np, rep_lib as R
from fluidform.ir import wgsl_run

name, Ns = sys.argv[1], [int(x) for x in sys.argv[2:]]
c = R.cases({name})[name]
for N in Ns:
    R.guard()
    t = time.time()
    o, h, shape, gmax = c.grid_spec(N)
    nx, ny, nz = shape
    S = max(1, min(nx - 1, 12_000_000 // (ny * nz)))
    S = max(8, (S // 8) * 8) if nx > 9 else S
    nb = [int(math.ceil((s - 1) / 8)) for s in shape]
    nb16 = [int(math.ceil((s - 1) / 16)) for s in shape]
    blk_cross = np.zeros(nb, bool); blk_band = np.zeros(nb, bool); blk16_band = np.zeros(nb16, bool)
    n_cross = n_b1 = n_b3 = n_neg = 0
    for a in range(0, nx - 1, S):
        sx = min(S, nx - 1 - a) + 1
        d, _ = wgsl_run.sample_grid_union(c.trees, list(range(len(c.trees))), o + np.array([a * h, 0, 0]), (h, h, h), (sx, ny, nz))
        d = d.reshape(sx, ny, nz)
        own = d[:-1] if a + sx < nx else d           # vertices this slab owns
        n_neg += int((own < 0).sum())
        n_b1 += int((np.abs(own) <= math.sqrt(3) * h).sum())
        b3 = np.abs(own) <= 3 * h
        n_b3 += int(b3.sum())
        idx = np.argwhere(b3)
        if len(idx):
            idx[:, 0] += a
            v = np.minimum(idx // 8, np.array(nb) - 1); blk_band[v[:, 0], v[:, 1], v[:, 2]] = True
            v = np.minimum(idx // 16, np.array(nb16) - 1); blk16_band[v[:, 0], v[:, 1], v[:, 2]] = True
        cc = R.crossing_cells(d)
        n_cross += len(cc)
        if len(cc):
            cc[:, 0] += a
            v = cc // 8; blk_cross[v[:, 0], v[:, 1], v[:, 2]] = True
        del d
    total = nx * ny * nz
    R.emit("d_occupancy", case=name, N=N, h=h, shape=list(shape), vertices=total, cells=(nx - 1) * (ny - 1) * (nz - 1),
           neg_vertices=n_neg, crossing_cells=n_cross, band_1diag_vertices=n_b1, band_3h_vertices=n_b3,
           blocks8_total=int(np.prod(nb)), blocks8_crossing=int(blk_cross.sum()), blocks8_band3h=int(blk_band.sum()),
           blocks16_total=int(np.prod(nb16)), blocks16_band3h=int(blk16_band.sum()),
           seconds=time.time() - t, rss_gb=R.rss_gb())
