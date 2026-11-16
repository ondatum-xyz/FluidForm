"""Measure how the gyroid types, and the g blend, differ in the real cooler lattice.

Voxelises the lattice in an annular sector (r 18-42 mm, 50 degrees, y 10-30 mm) at equal solid
fraction and cell size for the planar, cylindrical and spherical types, then reports the wetted
area and an estimate of the permeability radially, axially and tangentially: a resistor network
whose face conductance is R^2 h (Poiseuille: velocity ~ R^2; R = inscribed radius from the
distance transform). Relative numbers only. Checked by similarity, on the planar lattice at equal
solid fraction: g = 0 and g = 1 are the same gyroid at scale 2, so the wetted area must halve
(measured 0.499) and K must rise by 4 (measured 3.4-3.6 at voxels of 0.25 and 0.18 mm: the
estimate is resolution-converged and about 13% low; at 0.4 mm voxels it is not converged).

    python CaseStudies/cpu-cooler/tools/measure_gyroid_type_geometry.py [phi=0.35] [g=0.0]
    TYPES=planar python CaseStudies/cpu-cooler/tools/measure_gyroid_type_geometry.py 0.35 0.5       # one type, one g
    EXPONENT=2 VOXEL=0.25 are the defaults

Results at phi 0.35, L 5 mm, versus planar: cylindrical area 0.97, K 1.02 / 0.99 / 1.10;
spherical area 0.86, K 1.19 / 1.30 / 1.23. The cell-size stretch in
example_cpu_cooler._stretch_basis predicts cylindrical 0.97 / 1.06 and spherical 0.87 / 1.36.
The g blend, before blend_weight: the wetted area stayed at the fine value to g ~ 0.3 and was at
the coarse value from ~0.85; after it, area follows 1 / (1 + g) to within 3%.
"""
import sys, time
sys.path.insert(0, 'Examples/Advanced')
import numpy as np
import scipy.sparse as sp
from scipy.ndimage import distance_transform_edt, label
from scipy.sparse.linalg import cg
import example_cpu_cooler as c

PHI = float(sys.argv[1]) if len(sys.argv) > 1 else 0.35
G = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
import os
EXPONENT = float(os.environ.get('EXPONENT', '2'))        # face conductance ~ R^p h^(3-p): p = 2 for Poiseuille (velocity ~ R^2), 4 was wrong
H = float(os.environ.get('VOXEL', '0.25'))                  # voxel (mm)
R0, R1 = 18.0, 42.0                         # annular sector, mm
Y0, Y1 = 10.0, 30.0
THETA = np.deg2rad(50.0)

sc = c.build_cooler_scene(res=(64, 64), show_controls=False, headless=True, plots=False)
cooler = sc.cooler; cooler.plug_count[None] = 0
n_cells = cooler.nx * cooler.ny * cooler.nz

# voxelise the quadrant box once per type
def voxels(w):
    cooler.set_design(np.full(n_cells, PHI), np.full(n_cells, G), np.tile(np.array(w, float), (n_cells, 1)))
    nx, ny, nz = int(R1 / H) + 1, int((Y1 - Y0) / H), int(R1 / H) + 1
    g = np.zeros((nx, ny, nz), np.uint8)
    cooler._scan(g, 0.0, Y0, 0.0, H)
    return g == 1                           # True = void (pore)

x = (np.arange(int(R1 / H) + 1) + 0.5) * H
X, Z = np.meshgrid(x, x, indexing="ij")
r = np.hypot(X, Z)[:, None, :]
th = np.arctan2(Z, X)[:, None, :]
y = (Y0 + (np.arange(int((Y1 - Y0) / H)) + 0.5) * H)[None, :, None]
region = (r >= R0) & (r <= R1) & (th <= THETA)
region = np.broadcast_to(region, (len(x), y.shape[1], len(x))).copy()

def permeability(void, direction):
    """Relative permeability from a resistor network: conductance between neighbouring pore
    voxels ~ (smaller inscribed radius)^4 / h (Hagen-Poiseuille). Flow between two bands of the sector."""
    pore = void & region
    band = 2.0
    if direction == "radial":
        hi_b, lo_b = r < R0 + band, r > R1 - band
    elif direction == "axial":
        hi_b, lo_b = (y < Y0 + band) & np.ones_like(r, bool), (y > Y1 - band) & np.ones_like(r, bool)
    else:
        hi_b, lo_b = th < np.deg2rad(4.0), th > THETA - np.deg2rad(4.0)
    # keep only the pore space that connects the two bands: dead ends and closed pockets carry no
    # flow and leave zero rows in the matrix
    lab, _ = label(pore)
    keep = np.intersect1d(np.unique(lab[pore & hi_b]), np.unique(lab[pore & lo_b]))
    keep = keep[keep > 0]
    if len(keep) == 0:
        return 0.0, 1.0
    pore = np.isin(lab, keep) & pore
    R = distance_transform_edt(void & region) * H
    idx = -np.ones(pore.shape, np.int64); idx[pore] = np.arange(pore.sum())
    rows, cols, gs = [], [], []
    for ax in range(3):
        a = [slice(None)] * 3; b = [slice(None)] * 3
        a[ax] = slice(0, -1); b[ax] = slice(1, None)
        both = pore[tuple(a)] & pore[tuple(b)]
        ra, rb = R[tuple(a)][both], R[tuple(b)][both]
        gg = np.minimum(ra, rb).clip(0.5 * H) ** EXPONENT * H ** (3 - EXPONENT)
        rows.append(idx[tuple(a)][both]); cols.append(idx[tuple(b)][both]); gs.append(gg)
    rows, cols, gs = map(np.concatenate, (rows, cols, gs))
    n = int(pore.sum())
    L = sp.coo_matrix((np.concatenate([-gs, -gs, gs, gs]), (np.concatenate([rows, cols, rows, cols]), np.concatenate([cols, rows, rows, cols]))), shape=(n, n)).tocsr()
    hi, lo = hi_b, lo_b
    hi = (hi & pore)[pore]; lo = (lo & pore)[pore]
    fixed = hi | lo
    free = ~fixed
    p = np.zeros(n); p[hi] = 1.0
    A = L[free][:, free]; b = -L[free][:, fixed] @ p[fixed]
    sol, info = cg(A, b, rtol=1e-8, maxiter=4000, M=sp.diags(1.0 / A.diagonal()))
    p[free] = sol
    flow = float((L[hi] @ p)[:].sum()) * -1.0                  # net flow leaving the high-pressure band
    return abs(flow), float(info == 0)

out = {}
t0 = time.time()
import os
ONLY = os.environ.get("TYPES")
for name, w in (("planar", [1, 0, 0]), ("cylindrical", [0, 1, 0]), ("spherical", [0, 0, 1])):
    if ONLY and name not in ONLY.split(","):
        continue
    void = voxels(w)
    pore = void & region
    vol = float(region.sum()) * H ** 3
    solid_frac = 1.0 - float(pore.sum()) / float(region.sum())
    # wetted area: pore/solid faces inside the region, staircase estimate (relative only)
    faces = 0
    for ax in range(3):
        a = [slice(None)] * 3; b = [slice(None)] * 3
        a[ax] = slice(0, -1); b[ax] = slice(1, None)
        faces += int(((pore[tuple(a)] ^ pore[tuple(b)]) & region[tuple(a)] & region[tuple(b)]).sum())
    area = faces * H * H / vol
    K = {d: permeability(void, d) for d in ("radial", "axial", "tangential")}
    out[name] = dict(solid=solid_frac, area=area, K={d: K[d][0] for d in K}, ok=all(K[d][1] for d in K))
    print(f"{name:12s} solid fraction {solid_frac:.3f}   wetted area {area:.3f} /mm   "
          + "   ".join(f"K_{d} {K[d][0]:.4g}" for d in K) + f"   converged {out[name]['ok']}   ({time.time() - t0:.0f} s)", flush=True)
base = out.get("planar", next(iter(out.values())))
print("\nrelative to planar (same sector, same phi, same cell size):")
print(f"{'type':12s} {'solid':>7s} {'area':>7s} {'K radial':>9s} {'K axial':>9s} {'K tangential':>13s}   radial/axial")
for name, v in out.items():
    ratios = {d: v["K"][d] / base["K"][d] for d in v["K"]}
    print(f"{name:12s} {v['solid']:7.3f} {v['area'] / base['area']:7.2f} {ratios['radial']:9.2f} {ratios['axial']:9.2f} {ratios['tangential']:13.2f}   {v['K']['radial'] / v['K']['axial']:.2f}")
