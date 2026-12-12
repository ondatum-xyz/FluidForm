import sys, time, numpy as np
from fluidform import Box, Gyroid, Scene, Sphere, Cylinder
from fluidform import marching_cubes as mc, scene_sampling
out = "/private/tmp/claude-501/s/935745381185/scratchpad/grids"
parts = {
 "smooth": lambda: [Box(center=(0,0,0), bounds=(10,6,4)).smooth_union(Sphere(center=(6,4,0), radius=6), k=2) if hasattr(Box,'smooth_union') else Sphere(center=(0,0,0),radius=8)],
 "gyroid": lambda: [Box(center=(0,0,0), bounds=(10,10,10)).intersection(Gyroid(period=4, thickness=0.6), k=0)],
}
for name, mk in parts.items():
    sc = Scene(headless=True, objects=mk())
    for res in (128, 256, 512):
        o, st, shp = mc._sampling_grid(sc, res)
        t = time.perf_counter()
        g = scene_sampling.sample_grid(sc, o, st, shp, rendered=True)
        print(name, res, shp, g.dtype, f"sample {time.perf_counter()-t:.2f}s", flush=True)
        np.savez(f"{out}/{name}_{res}.npz", grid=g, origin=o, step=st)
