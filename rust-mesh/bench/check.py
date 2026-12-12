import numpy as np, time, trimesh, sys
from skimage import measure
import fluidform_mesh as fm
G = "/private/tmp/claude-501/s/935745381185/scratchpad/grids"
cases = sys.argv[1:] or ["smooth_128", "gyroid_128", "smooth_256", "gyroid_256"]
for c in cases:
    g = np.load(f"{G}/{c}.npz")["grid"]
    t = time.perf_counter(); v0, f0, n0, _ = measure.marching_cubes(g, level=0.0); ts = time.perf_counter() - t
    for slabs in (1, 0):
        t = time.perf_counter(); v1, f1, n1 = fm.marching_cubes(g, 0.0, slabs); tr = time.perf_counter() - t
        same_shape = v0.shape == v1.shape and f0.shape == f1.shape
        res = dict(case=c, slabs=slabs, V=(len(v0), len(v1)), F=(len(f0), len(f1)), sk=round(ts, 3), rust=round(tr, 3))
        if same_shape:
            res["faces_equal"] = bool(np.array_equal(f0, f1))
            res["max_dv"] = float(np.abs(v0 - v1).max())
            res["max_dn"] = float(np.abs(n0 - n1).max())
        m = trimesh.Trimesh(v1, f1, process=False)
        res["watertight"] = bool(m.is_watertight); res["winding_ok"] = bool(m.is_winding_consistent); res["vol_sign"] = float(np.sign(m.volume))
        print(res, flush=True)
