"""Time the Python simplifier and a whole export. One thing at a time; load printed with each."""
import os, sys, time, json, tempfile
from scenes import *  # noqa: F403
from fluidform import mesh_simplify
import trimesh
for name in ("simple", "lattice"):
    for res in (128, 256):
        m, g, o, h = gridded(name, res)
        for tname, tol in (("0.05mm", 0.05), ("half voxel", 0.5 * h)):
            best, n = 1e9, (3 if res == 128 else 1)
            for _ in range(n):
                t = time.perf_counter()
                v, f, k = mesh_simplify.simplify(m.vertices, m.faces, tol, distance=mc._trilinear(g, o, h))
                best = min(best, time.perf_counter() - t)
            s = trimesh.Trimesh(v, f, process=False)
            t = time.perf_counter()
            MarchingCubes.export_sdf_to_stl(scene(name), os.path.join(tempfile.mkdtemp(), "a.stl"), res, tolerance=tol)
            ex = time.perf_counter() - t
            print(json.dumps(dict(scene=name, res=res, h=round(h, 4), tol=tname, faces_in=len(m.faces), faces_out=len(f),
                  kernel_s=round(best, 3), export_s=round(ex, 3), area=round(s.area / m.area - 1, 5),
                  vol=round(s.volume / m.volume - 1, 5), load=round(os.getloadavg()[0], 1))), flush=True)
