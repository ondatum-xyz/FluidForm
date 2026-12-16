import time, sys, os
from scenes import *  # noqa: F403
import fluidform_core as ff
m, g, o, h = gridded("lattice", 128)
v0, f0 = np.asarray(m.vertices, np.float64).view(np.ndarray), np.asarray(m.faces, np.int64).view(np.ndarray)
print("ready", flush=True)
for _ in range(3):
    t = time.perf_counter(); ff.simplify_mesh(v0, f0, 0.05, g, tuple(o), h); print(time.perf_counter() - t, flush=True)
