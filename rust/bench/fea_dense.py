from common import *
import numpy as np
force_cpu()
from fluidform.physics import LoadCase, FixedSupport, Force, voxelise
from fluidform.physics import fea
from fluidform.primitives import Box, Cylinder
half = (30.0, 10.0, 10.0); L, H = half[0], half[1]
part = Box(center=(0, 0, 0), bounds=half).subtraction(Cylinder(center=(0, 0, 0), radius=5.0, height=40.0), k=0.0)
case = LoadCase().add(FixedSupport(lambda p: p[:, 0] + L - 0.1),
    Force(lambda p: np.maximum(np.abs(p[:, 0] - L) - 0.1, np.abs(p[:, 1]) - max(0.11 * H, 0.6)), (0, -100, 0)))
grid = voxelise(part, cell=0.5)[0]; loads = case.rasterise(grid)
st = grid.solid.astype(np.float64)
S = fea._System(grid, loads, 0.35, st)
nx, ny, nz = grid.shape
C = fea._CORNERS
sc = (st * S.active)[..., None]
def dense(u):
    U = u.reshape(nx + 1, ny + 1, nz + 1, 3)
    ue = np.empty((nx, ny, nz, 24))
    for a, (i, j, k) in enumerate(C):
        ue[..., 3*a:3*a+3] = U[i:i+nx, j:j+ny, k:k+nz]
    fe = (ue.reshape(-1, 24) @ S.Ke).reshape(nx, ny, nz, 24) * sc
    O = np.zeros_like(U)
    for a, (i, j, k) in enumerate(C):
        O[i:i+nx, j:j+ny, k:k+nz] += fe[..., 3*a:3*a+3]
    out = O.reshape(-1); out[~S.free] = 0.0
    return out
u = np.where(S.free, np.random.default_rng(0).standard_normal(S.ndof), 0.0)
ref = S.apply(u); print("rel err", np.abs(dense(u) - ref).max() / np.abs(ref).max(), "load", os.getloadavg()[0])
for name, fn in [("bincount", S.apply), ("dense-slices", dense)] * 2:
    w0, c0 = time.perf_counter(), time.process_time()
    for _ in range(20): fn(u)
    print(f"{name} {(time.perf_counter()-w0)/20*1e3:.2f} ms wall {(time.process_time()-c0)/20*1e3:.2f} ms cpu")
