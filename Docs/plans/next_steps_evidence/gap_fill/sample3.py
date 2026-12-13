"""Gap fill: one full-grid sample through the library's own scene_sampling.sample_grid
for three scenes (bracket, gyroid lattice, heat exchanger wall+housing; definitions in
../representation/rep_lib.py), GPU and CPU-only, at 128/256/512 samples on the longest axis.
One process per measurement so peak RSS is clean. Code under test: the integration tree
(origin/main 43ab1ae + PRs #345-#351), unless FF_REPO points elsewhere.

    python sample3.py <scene> <gpu|cpu> <n>        # appends one JSON line to sample3.jsonl
"""
import json, os, resource, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "representation"))
name, backend, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
import numpy as np
import rep_lib
from fluidform import scene_sampling
from fluidform.scene_renderer import Scene
rss_import = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
case = rep_lib.cases([name])[name]
scene = Scene(objects=case.objects, res=(64, 48), headless=True, sdf_cache=False)
o, h, shape, _ = case.grid_spec(n)
be = "numpy" if backend == "cpu" else "auto"
times = []
reps = 1 if (backend == "cpu" and n >= 512) else 3
for i in range(reps + 1 if backend == "gpu" else reps):
    t = time.perf_counter()
    g = scene_sampling.sample_grid(scene, o, (h, h, h), shape, backend=be)
    g = g[0] if isinstance(g, tuple) else g
    times.append(time.perf_counter() - t)
rec = dict(scene=name, backend=backend, n=n, shape=list(shape), points=int(np.prod(shape)),
           objects=len(case.objects), dtype=str(g.dtype), grid_mb=round(g.nbytes / 2**20, 1),
           first_s=round(times[0], 4), best_s=round(min(times), 4),
           median_s=round(float(np.median(times)), 4), runs=len(times),
           ns_per_pt=round(min(times) / np.prod(shape) * 1e9, 2),
           peak_rss_mb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20),
           import_rss_mb=round(rss_import / 2**20),
           inside_frac=round(float((g < 0).mean()), 4), load=os.getloadavg())
with open(os.path.join(HERE, "sample3.jsonl"), "a") as fh:
    fh.write(json.dumps(rec) + "\n")
print(json.dumps(rec))
