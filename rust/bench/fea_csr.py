from common import *
import numpy as np, scipy.sparse as sp
force_cpu()
from fluidform.physics import LoadCase, FixedSupport, Force, voxelise
from fluidform.physics import fea
from fluidform.primitives import Box, Cylinder
half = (30.0, 10.0, 10.0); L, H = half[0], half[1]
part = Box(center=(0, 0, 0), bounds=half).subtraction(Cylinder(center=(0, 0, 0), radius=5.0, height=40.0), k=0.0)
case = LoadCase().add(FixedSupport(lambda p: p[:, 0] + L - 0.1),
    Force(lambda p: np.maximum(np.abs(p[:, 0] - L) - 0.1, np.abs(p[:, 1]) - max(0.11 * H, 0.6)), (0, -100, 0)))
grid = voxelise(part, cell=0.5)[0]; loads = case.rasterise(grid)
S = fea._System(grid, loads, 0.35, grid.solid.astype(np.float64))
t = time.perf_counter()
rows = np.repeat(S.dofs, 24, axis=1).ravel(); cols = np.tile(S.dofs, (1, 24)).ravel()
vals = (S.scale[:, None, None] * S.Ke[None]).ravel()
K = sp.coo_matrix((vals, (rows, cols)), shape=(S.ndof, S.ndof)).tocsr()
fr = S.free.astype(float); K = sp.diags(fr) @ K @ sp.diags(fr); K = K.tocsr()
print(f"assemble {time.perf_counter()-t:.2f}s nnz {K.nnz} MB {(K.data.nbytes+K.indices.nbytes)/1e6:.0f} load {os.getloadavg()[0]:.1f}")
u = np.where(S.free, np.random.default_rng(0).standard_normal(S.ndof), 0.0)
ref = S.apply(u); print("rel err", np.abs(K @ u - ref).max() / np.abs(ref).max())
for _ in range(2):
    w0 = time.perf_counter()
    for _ in range(20): K @ u
    print(f"csr matvec {(time.perf_counter()-w0)/20*1e3:.2f} ms")
