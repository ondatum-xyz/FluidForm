"""Triangle counts against Python over more shapes and tolerances."""
import os, sys, json, time
from scenes import *  # noqa: F403
from fluidform import mesh_simplify, Torus
import fluidform_core as ff
CACHE = ROOT / "bench/data/count_py.json"
cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
shapes = {"sphere r10 h.3": ([Sphere(center=(0, 0, 0), radius=10)], 0.3), "sphere r10 h.1": ([Sphere(center=(0, 0, 0), radius=10)], 0.1),
          "torus": ([Torus(center=(0, 0, 0), tx=8, ty=3)], 0.2), "cylinder": ([Cylinder(radius=5, height=20)], 0.2),
          "simple": (simple(), 0.3647), "lattice": (lattice(), 0.1732)}
tot = []
for name, (objs, voxel) in shapes.items():
    sc = Scene(headless=True, objects=objs); origin, step, shape = mc._sampling_grid(sc, 128, voxel)
    o = np.asarray(origin, np.float64); h = float(step[0])
    g = np.asarray(mc.scene_sampling.sample_grid(sc, o, np.full(3, h, np.float32), shape, rendered=True), np.float32)
    m = mc._to_mesh(g, o.astype(np.float32), np.full(3, h, np.float32))
    V, F = np.asarray(m.vertices, np.float64).view(np.ndarray), np.asarray(m.faces, np.int64).view(np.ndarray)
    row = []
    for fr in (0.03, 0.1, 0.25, 0.5):
        key = f"{name} {fr}"
        if key not in cache:
            cache[key] = len(mesh_simplify.simplify(V, F, fr * h, distance=mc._trilinear(g, o, h))[1]); CACHE.write_text(json.dumps(cache))
        n = len(ff.simplify_mesh(V, F, fr * h, g, tuple(o), h)[1]); row.append(f"{fr}h {n}/{cache[key]}={n / cache[key]:.3f}"); tot.append(n / cache[key])
    print(f"{name:15s} {len(F):8d} | " + " | ".join(row), flush=True)
print("worst", round(max(tot), 3), "mean", round(sum(tot) / len(tot), 3))
