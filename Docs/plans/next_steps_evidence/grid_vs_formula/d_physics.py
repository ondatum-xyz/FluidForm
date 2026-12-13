"""D. Physics: how the time of an analysis splits between voxelising the formula and the solve.
usage: d_physics.py <part> <res,res,...>     part: beam | plate | lattice | topology"""
import sys, time
import numpy as np
import common as C

part_name = sys.argv[1]
ress = [int(x) for x in sys.argv[2].split(",")]
C.open_results("d_physics")
from fluidform.primitives import Box
from fluidform.physics import PLA, LoadCase, FixedSupport, Force
from fluidform.physics import fea

if part_name in ("beam", "topology"):
    part = Box(center=(0, 0, 0), bounds=(40, 10, 5)); hx = 40.0
elif part_name == "plate":
    part = C.objects("csg")[0]; hx = 30.0
else:
    part = C.objects("lattice")[0]; hx = 30.0
part.mechanical = PLA
tolx = 0.02 * hx
case = LoadCase().add(FixedSupport(lambda p: p[:, 0] + hx - tolx), Force(lambda p: hx - tolx - p[:, 0], (0, -100.0, 0)))

if part_name == "topology":
    from fluidform.physics.topology import optimise_topology
    for res in ress:
        rec = dict(part="topology_beam", resolution=res)
        best, _, out = C.timed(lambda: fea.voxelise(part, res), 3)
        rec["voxelise_s"] = round(best, 4); rec["shape"] = list(out[0].shape)
        its = 12
        t0 = time.perf_counter()
        r = optimise_topology(part, case, PLA, volume_fraction=0.3, resolution=res, iterations=its)
        tot = time.perf_counter() - t0
        rec.update(iterations=r.iterations, optimise_total_s=round(tot, 2), s_per_iteration=round(tot / max(r.iterations, 1), 3),
                   voxelise_share_of_12_its=round(best / tot, 5), voxelise_share_of_150_its=round(best / (tot / r.iterations * 150), 6))
        t0 = time.perf_counter(); r.distance(); rec["result_to_distance_grid_s"] = round(time.perf_counter() - t0, 3)
        C.emit("d_topology", rec)
    sys.exit(0)

for res in ress:
    rec = dict(part=part_name, resolution=res)
    try:
        t0 = time.perf_counter(); grid, owner, objs = fea.voxelise(part, res); first = time.perf_counter() - t0
        best, _, _ = C.timed(lambda: fea.voxelise(part, res), 2)
        rec.update(shape=list(grid.shape), voxels=int(np.prod(grid.shape)), solid=int(grid.solid.sum()),
                   voxelise_first_s=round(first, 4), voxelise_s=round(best, 4))
        t0 = time.perf_counter(); prep = fea.prepare_analysis(part, case, PLA, res); rec["prepare_s"] = round(time.perf_counter() - t0, 4)
        rec["rasterise_s"] = round(max(rec["prepare_s"] - best, 0.0), 4)
        t0 = time.perf_counter(); r = prep.run(); rec["solve_s"] = round(time.perf_counter() - t0, 3)
        rec["converged"] = bool(getattr(r, "converged", True)); rec["iterations"] = int(getattr(r, "iterations", -1))
        tot = rec["prepare_s"] + rec["solve_s"]
        rec["voxelise_share"] = round(best / tot, 5)
        rec["max_disp_mm"] = float(np.abs(r.displacement).max())
    except Exception as e:
        import traceback; traceback.print_exc()
        rec["error"] = f"{type(e).__name__}: {e}"[:300]
    C.emit("d_physics", rec)
    if rec.get("solve_s", 0) > 150:
        print("stopping: the next resolution would not fit the time limit"); break
