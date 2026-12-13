"""B: thin features and topology.
usage: exp_b.py synthetic | exp_b.py topo case N [N...]"""
import sys, time, numpy as np, rep_lib as R
from scipy import ndimage

def synthetic():
    rng = np.random.default_rng(2)
    N = 128
    lo, hi = np.full(3, -25.0), np.full(3, 25.0)
    h = 50.0 / (N - 1)
    for shape in ("slab", "rod"):
        for orient in ("axis", "tilted"):
            q = (0, 0, 0, 1) if orient == "axis" else R.quat((1, 2, 3), 25)
            for ratio in (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0):
                t = ratio * h
                acc = {m: [] for m in ("tri", "smooth")}
                thick = {m: [] for m in ("tri", "smooth")}
                comps = []
                for trial in range(4):
                    ctr = tuple(rng.random(3) * h)
                    if shape == "slab":       # thin along local Y
                        obj = R.Box(ctr, (15.0, t / 2, 15.0), orientation=q)
                    else:                     # rod along local Y
                        obj = R.Cylinder(t / 2, 30.0, center=ctr, orientation=q)
                    c = R.Case("thin", [obj], lo, hi, True)
                    grid, gmin, hh, gmax = c.sample(N)
                    # local frame axes from the formula's gradient: use rotation of unit vectors
                    from scipy.spatial.transform import Rotation
                    Rm = Rotation.from_quat(q).as_matrix()
                    ex, ey, ez = Rm[:, 0], Rm[:, 1], Rm[:, 2]
                    n = 20000
                    if shape == "slab":
                        uv = (rng.random((n, 2)) - 0.5) * 24.0
                        mid = np.asarray(ctr) + uv[:, :1] * ex + uv[:, 1:] * ez
                        nrm = ey
                    else:
                        u = (rng.random((n, 1)) - 0.5) * 24.0
                        mid = np.asarray(ctr) + u * ey
                        nrm = ex
                    # check sanity: formula negative on the mid surface
                    assert (c.f64(mid) < 0).all()
                    s = np.linspace(-2.5, 2.5, 201) * max(t, h)
                    for m in ("tri", "smooth"):
                        g = R.lookup(m, grid, gmin, gmax, hh)
                        acc[m].append(float((g(mid) < 0).mean()))
                        sub = mid[:2000]
                        inside = np.stack([g(sub + si * nrm) < 0 for si in s], 1)
                        thick[m].append(float(inside.sum(1).mean() * (s[1] - s[0]) / t))
                    lab, k = ndimage.label(grid < 0, structure=np.ones((3, 3, 3)))
                    comps.append(int(k))
                    neg = int((grid < 0).sum())
                R.emit("b_synthetic", shape=shape, orient=orient, N=N, h=h, t_over_h=ratio,
                       mid_inside_tri=float(np.mean(acc["tri"])), mid_inside_tri_min=float(np.min(acc["tri"])),
                       mid_inside_smooth=float(np.mean(acc["smooth"])),
                       width_ratio_tri=float(np.mean(thick["tri"])), width_ratio_smooth=float(np.mean(thick["smooth"])),
                       components=comps, neg_vertices_last=neg)

def topo(name, Ns):
    from skimage import measure
    c = R.cases({name})[name]
    for N in Ns:
        R.guard()
        t = time.time()
        grid, gmin, h, gmax = c.sample(N)
        solid = grid < 0
        lab, ks = ndimage.label(solid, structure=np.ones((3, 3, 3)))
        sizes = np.bincount(lab.ravel())[1:]
        del lab
        lab, kv = ndimage.label(~solid)          # 6-connected void
        vs = np.bincount(lab.ravel())[1:]
        del lab
        v, f, _, _ = measure.marching_cubes(grid, 0.0)
        # weld is already done by skimage (shared vertices); chi = V - E + F, E from unique edges
        e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1)
        e = np.unique(e[:, 0].astype(np.int64) * (len(v) + 1) + e[:, 1])
        chi = int(len(v) - len(e) + len(f))
        R.emit("b_topology", case=name, N=N, h=h, shape=list(grid.shape), solid_voxels=int(solid.sum()),
               solid_components=int(ks), solid_largest_frac=float(sizes.max() / sizes.sum()) if ks else 0.0,
               solid_small_components=int((sizes < 0.001 * sizes.sum()).sum()) if ks else 0,
               void_components=int(kv), void_small_components=int((vs < 0.001 * vs.sum()).sum()),
               mesh_vertices=int(len(v)), mesh_faces=int(len(f)), euler_characteristic=chi,
               solid_volume_mm3=float(solid.sum() * h ** 3), seconds=time.time() - t, rss_gb=R.rss_gb())
        del grid, solid, v, f, e

if sys.argv[1] == "synthetic":
    synthetic()
else:
    topo(sys.argv[2], [int(x) for x in sys.argv[3:]])
