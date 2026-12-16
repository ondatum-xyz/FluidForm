"""Time a whole STL export with the package (run with FLUIDFORM_PATH at the branch) beside baseline_py.py's."""
import json, os, tempfile, time
from scenes import *  # noqa: F403
from fluidform import mesh_simplify
assert mesh_simplify.grid_simplifier(), "the compiled simplifier is not in use"
py = {}
for l in open(ROOT / "bench/results/part1_python.jsonl"):
    r = json.loads(l); py[r["scene"], r["res"], r["tol"]] = r["export_s"]
out = os.path.join(tempfile.mkdtemp(), "a.stl")
MarchingCubes.export_sdf_to_stl(scene("simple"), out, 32, tolerance=0.1)          # first GPU use
for name in SCENES:
    for res in (128, 256):
        h = float(mc._sampling_grid(scene(name), res)[1][0])
        for tname, tol in (("0.05mm", 0.05), ("half voxel", 0.5 * h)):
            best = 1e9
            for _ in range(3):
                sc = scene(name); t = time.perf_counter()
                MarchingCubes.export_sdf_to_stl(sc, out, res, tolerance=tol); best = min(best, time.perf_counter() - t)
            b = py[name, res, tname]
            print(json.dumps(dict(scene=name, res=res, tol=tname, export_before=b, export_after=round(best, 3), speedup=round(b / best, 1), load=round(os.getloadavg()[0], 1))), flush=True)
