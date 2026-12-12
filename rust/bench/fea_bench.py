from common import *
import numpy as np
force_cpu()
from fluidform.physics import PLA, LoadCase, FixedSupport, Force, solve, voxelise
from fluidform.physics import fea
from fluidform.primitives import Box, Cylinder
print("load", os.uname().machine, os.getloadavg(), "ncpu", os.cpu_count())
half = (30.0, 10.0, 10.0); L, H = half[0], half[1]
part = Box(center=(0, 0, 0), bounds=half).subtraction(Cylinder(center=(0, 0, 0), radius=5.0, height=40.0), k=0.0)
case = LoadCase().add(FixedSupport(lambda p: p[:, 0] + L - 0.1),
    Force(lambda p: np.maximum(np.abs(p[:, 0] - L) - 0.1, np.abs(p[:, 1]) - max(0.11 * H, 0.6)), (0, -100, 0)))
grid = voxelise(part, cell=0.5)[0]
loads = case.rasterise(grid)
print("grid", grid.shape, "solid", int(grid.solid.sum()))
# --- operator micro-benchmark, fine level and a coarse (Kel) level
fea._KERNEL = "numpy"
s = fea._System(grid, loads, 0.35, grid.solid.astype(np.float64))
mg = fea._Multigrid(s, grid, grid.solid.astype(np.float64), loads.fixed, 0.35)
import ff_kernels
rng = np.random.default_rng(0)
def bench(fn, n):
    ws, cs = [], []
    for _ in range(3):
        w0, c0 = time.perf_counter(), time.process_time()
        for _ in range(n): fn()
        ws.append((time.perf_counter() - w0) / n * 1e3); cs.append((time.process_time() - c0) / n * 1e3)
    return min(ws), min(cs)
for li, lvl in enumerate(mg.levels[:2]):
    S = lvl.sys
    u = np.where(S.free, rng.standard_normal(S.ndof), 0.0)
    ref = S.apply(u)
    op = ff_kernels.HexOperator(S.dofs, S.scale, S.free, lvl.node_shape[1], lvl.node_shape[2],
                                ke=None if S.Kel is not None else S.Ke, kel=S.Kel)
    for thr in (False, True):
        out = op.apply(u, thr)
        print(f"level{li} ne={len(S.scale)} threaded={thr}: max rel err {np.abs(out-ref).max()/np.abs(ref).max():.2e}")
    n = 20
    print(f"level{li} numpy   : wall/cpu ms per apply %.2f / %.2f" % bench(lambda: S.apply(u), n))
    print(f"level{li} rust 1T : wall/cpu ms per apply %.2f / %.2f" % bench(lambda: op.apply(u, False), n))
    for t in (2, 4, 8):
        opt = ff_kernels.HexOperator(S.dofs, S.scale, S.free, lvl.node_shape[1], lvl.node_shape[2],
                                     ke=None if S.Kel is not None else S.Ke, kel=S.Kel, threads=t)
        print(f"level{li} rust {t}T : wall/cpu ms per apply %.2f / %.2f" % bench(lambda: opt.apply(u, True), n))
# --- end to end solve
import cProfile, pstats
res = {}
for k in ["numpy", "rust1", "rust", "numpy", "rust1", "rust"]:
    fea._KERNEL = k
    calls = [0, 0.0]
    orig = fea._System.apply
    def counted(self, u, _o=orig):
        t = time.perf_counter(); r = _o(self, u); calls[0] += 1; calls[1] += time.perf_counter() - t; return r
    fea._System.apply = counted
    l0 = os.getloadavg()[0]
    w0, c0 = time.perf_counter(), time.process_time()
    r = solve(grid, loads, PLA)
    w, c = time.perf_counter() - w0, time.process_time() - c0
    fea._System.apply = orig
    print(f"solve[{k}] wall {w:.3f}s cpu {c:.3f}s  apply calls {calls[0]} apply wall {calls[1]:.3f}s  iters {r.iterations} maxdisp {r.max_displacement:.9e} load {l0:.1f}")
    res.setdefault(k, []).append(r.max_displacement)
fea._KERNEL = "numpy"
pr = cProfile.Profile(); pr.enable(); solve(grid, loads, PLA); pr.disable()
pstats.Stats(pr).sort_stats("tottime").print_stats(8)
