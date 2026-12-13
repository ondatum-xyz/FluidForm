"""C (thin features). A tilted plate of thickness t in a 60 mm scene (256^3 grid, pitch about 0.24 mm):
how much of the plate's mid-plane is still inside after the bake, and after a grid edit.
The formula has all of it inside at every t.   usage: c2_thin.py [grid_n]"""
import sys, math
import numpy as np
import common as C
grid_n = int(sys.argv[1]) if len(sys.argv) > 1 else 256
C.open_results("c2_thin")
from fluidform import scene_sampling
from fluidform.ir import numpy_eval
from fluidform.primitives import Box, Sphere

a = math.radians(10.0)
q = (0.0, 0.0, math.sin(a / 2), math.cos(a / 2))
R = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
rng = np.random.default_rng(0)
uv = rng.uniform(-18, 18, (200_000, 2))
mid = (np.stack([uv[:, 0], np.zeros(len(uv)), uv[:, 1]], 1) @ R.T) + np.array([0.0, 0.07, 0.0])

for t in (0.1, 0.2, 0.3, 0.5, 1.0):
    for edit in ("bake", "offset+0.2-0.2", "smoothen+0.3", "fillet0.2", "gaussian1"):
        plate = Box(center=(0.0, 0.07, 0.0), bounds=(20.0, t / 2, 20.0), orientation=q)
        objs = [plate, Sphere(center=(-28, -28, -28), radius=2.0), Sphere(center=(28, 28, 28), radius=2.0)]
        sc = C.make_scene("box", sdf_cache=True, objs=objs, grid_n=grid_n)
        rec = dict(thickness_mm=t, edit=edit, grid_n=grid_n, supported=(grid_n == 256))
        try:
            if edit == "bake": sc._require_grid()
            elif edit == "offset+0.2-0.2": sc.offset(0.2); sc.offset(-0.2)
            elif edit == "smoothen+0.3": sc.smoothen(0.3)
            elif edit == "fillet0.2": sc.fillet(0.2)
            else: sc.gaussian(1.0)
            lo, hi = sc.grid_bounds()
            h = (hi - lo) / (np.array(sc.grid_res) - 1.0)
            v = scene_sampling.grid_values(sc.grid_store.array, lo.astype(np.float32), hi.astype(np.float32), mid)
            exact = numpy_eval.evaluate(plate.to_ir(), mid)
            rec.update(voxel_mm=[round(float(x), 4) for x in h], thickness_voxels=round(t / float(h.max()), 2),
                       midplane_inside_grid=round(float((v < 0).mean()), 4),
                       midplane_inside_formula=round(float((np.asarray(exact) < 0).mean()), 4),
                       grid_value_at_midplane_mean=float(v.mean()), exact_value_at_midplane=-t / 2)
        except Exception as e:
            import traceback; traceback.print_exc()
            rec["error"] = f"{type(e).__name__}: {e}"[:300]
        C.emit("c2_thin", rec)
        del sc
