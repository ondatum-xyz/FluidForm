"""Where does surface area come from when a mesh is simplified?

For every output triangle, compare its normal with the gradient of the sampled grid at its centroid.
tilt  = sum(A (1 - |cos|)) / A_in : area that is there only because triangles lean off the surface.
proj  = sum(A |cos|) / A_in - 1   : the rest (what would remain if every triangle lay along the surface).
Regions: 'sheet' = centroid over 1.5 voxels from any clip face of the box, 'rim' = the rest."""
import sys
from scenes import *  # noqa: F403
from fluidform import mesh_simplify
import fluidform_core as ff

def study(lo, hi, obj, voxel, frac_list=(0.1, 0.25, 0.5), turns=(60.0,), python=True, label=""):
    sc = Scene(headless=True, objects=[obj])
    origin, step, shape = mc._sampling_grid(sc, 128, voxel)
    o = np.asarray(origin, np.float64); h = float(step[0])
    g = np.asarray(mc.scene_sampling.sample_grid(sc, o, np.full(3, h, np.float32), shape, rendered=True), np.float32)
    m = mc._to_mesh(g, o.astype(np.float32), np.full(3, h, np.float32))
    V, F = np.asarray(m.vertices, np.float64).view(np.ndarray), np.asarray(m.faces, np.int64).view(np.ndarray)
    tri = mc._trilinear(g, o, h)
    def stats(v, f):
        t = v[f]; n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]); a = np.linalg.norm(n, axis=1)
        n /= np.maximum(a, 1e-300)[:, None]; a = a / 2; c = t.mean(1)
        e = np.eye(3) * 0.5 * h
        gr = np.stack([tri(c + e[k]) - tri(c - e[k]) for k in range(3)], 1)
        gr /= np.maximum(np.linalg.norm(gr, axis=1), 1e-300)[:, None]
        cos = np.abs((n * gr).sum(1))
        rim = np.minimum(np.abs(c - lo), np.abs(c - hi)).min(1) < 1.5 * h
        return a, cos, rim
    a0, c0, r0 = stats(V, F); A0 = a0.sum()
    print(f"\n{label} h={h:.4f} faces {len(F)} area {A0:.1f}; input tilt {100 * (a0 * (1 - c0)).sum() / A0:.2f}%")
    for fr in frac_list:
        for turn in turns:
            runs = [("rust", lambda: ff.simplify_mesh(V, F, fr * h, g, tuple(o), h, max_turn_deg=turn))]
            if python: runs.append(("py", lambda: mesh_simplify.simplify(V, F, fr * h, distance=tri, max_turn_deg=turn)))
            for who, run in runs:
                v, f, _ = run(); a, c, r = stats(v, f)
                excess = lambda sel, sel0: 100 * (a[sel].sum() - a0[sel0].sum()) / A0  # noqa: E731
                deg = np.degrees(np.arccos(np.clip(c, 0, 1)))
                print(f"  tol {fr:.2f}h turn {turn:3.0f} {who:4s} faces {len(f):7d} area {100 * (a.sum() / A0 - 1):+6.2f}%  "
                      f"= sheet {excess(~r, ~r0):+6.2f} + rim {excess(r, r0):+5.2f} | extra tilt "
                      f"{100 * ((a * (1 - c)).sum() - (a0 * (1 - c0)).sum()) / A0:+6.2f}% proj {100 * ((a * c).sum() - (a0 * c0).sum()) / A0:+6.2f}% | "
                      f"area tilted >30deg {100 * a[deg > 30].sum() / a.sum():.1f}% (in {100 * a0[c0 < np.cos(np.radians(30))].sum() / A0:.1f}%)", flush=True)

if __name__ == "__main__":
    ev = Box(center=(0, 0, 0), bounds=(20, 20, 20)).intersection(Gyroid(period=6.0, thickness=0.8))
    lo, hi = np.full(3, -20.0), np.full(3, 20.0)
    study(lo, hi, ev, 0.6557, label="evidence lattice (wall 1.2 voxels)")
    study(lo, hi, ev, 0.3278, label="evidence lattice (wall 2.4 voxels)")
    study(lo, hi, ev, 0.16, label="evidence lattice (wall 5 voxels)", python=False)
    study(lo, hi, ev, 0.6557, turns=(60, 30, 15), python=False, label="turn limit")
    study(np.full(3, -99.), np.full(3, 99.), Sphere(center=(0, 0, 0), radius=10), 0.3, label="sphere")
