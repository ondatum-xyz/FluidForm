"""Time the Rust simplifier on the meshes baseline_py.py used, beside its recorded results."""
import json, os, sys, time
from scenes import *  # noqa: F403
import fluidform_core as ff
import trimesh
py = {}
try:
    for l in open(ROOT / "bench/results/part1_python.jsonl"):
        r = json.loads(l); py[r["scene"], r["res"], r["tol"]] = r
except FileNotFoundError:
    pass
only = sys.argv[1:]
for name in ("simple", "lattice"):
    for res in (128, 256):
        if only and f"{name}{res}" not in only: continue
        m, g, o, h = gridded(name, res)
        v0, f0 = np.asarray(m.vertices, np.float64).view(np.ndarray), np.asarray(m.faces, np.int64).view(np.ndarray)
        for tname, tol in (("0.05mm", 0.05), ("half voxel", 0.5 * h)):
            best = 1e9
            for _ in range(3):
                t = time.perf_counter(); v, f, k = ff.simplify_mesh(v0, f0, tol, g, tuple(o), h); best = min(best, time.perf_counter() - t)
            rep = {}; ff.simplify_mesh(v0, f0, tol, g, tuple(o), h, report=rep)
            s = trimesh.Trimesh(v, f, process=False)
            p = py.get((name, res, tname), {})
            print(json.dumps(dict(scene=name, res=res, tol=tname, faces_in=len(f0), faces_out=len(f), kernel_s=round(best, 3),
                area=round(s.area / m.area - 1, 5), vol=round(s.volume / m.volume - 1, 5), load=round(os.getloadavg()[0], 1),
                py_faces=p.get("faces_out"), faces_ratio=round(len(f) / p["faces_out"], 3) if p else None,
                speedup=round(p["kernel_s"] / best, 1) if p else None,
                **{k: rep[k] for k in ("tried", "collapsed", "link", "turn", "sliver", "probe")})), flush=True)
