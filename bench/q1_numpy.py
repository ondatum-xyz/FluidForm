import os, time
from shapes2 import *
em, k, lo, hi = manifold()
nch = int(k[1]); print("params", len(k), "channels", nch, "nodes", [int(k[20 + 8 * c + 1]) for c in range(nch)], "struts,pads,bosses,bolts", k[2:6], "feet", k[16], "box", lo, hi)
P = lo - 5 + np.random.default_rng(0).random((1_000_000, 3)) * (hi - lo + 10)
for n in (1, 2):
    t = time.perf_counter()
    d = np.concatenate([em.manifold_sdf(P[i:i + 100_000], k) for i in range(0, len(P), 100_000)])
    print("random, 100k chunks", round(time.perf_counter() - t, 2), "load", os.getloadavg()[0])
for ch in (1_000_000, 16_384):
    t = time.perf_counter(); d = np.concatenate([em.manifold_sdf(P[i:i + ch], k) for i in range(0, len(P), ch)]); print("random, chunk", ch, round(time.perf_counter() - t, 2))
np.savez(ROOT / "bench/data/manifold_1m.npz", P=P, d=d)
