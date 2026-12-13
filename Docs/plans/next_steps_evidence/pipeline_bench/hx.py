"""Does the heat-exchanger example build the same geometry on the GPU and on NumPy?

    python hx.py build gpu|cpu|gpu_h03      -> hx_<variant>.json (plugs, erasers, times)
    python hx.py compare                    -> sign differences of wall and housing between the variants

`build cpu` patches fluidform.ir.wgsl_run.available to False (the example then scans at h=0.3);
`gpu_h03` runs the GPU scans at h=0.3 too, to separate the backend from the scan spacing.
"""
import json
import os
import shutil
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "Examples" / "Advanced"))

if shutil.disk_usage("/System/Volumes/Data").free < 4e9:
    print("low disk")
    sys.exit(3)

import numpy as np      # noqa: E402
import psutil           # noqa: E402

T0 = time.time()


def _watch():
    p = psutil.Process()
    while True:
        if p.memory_info().rss > 14e9 or time.time() - T0 > 450:
            print(json.dumps(dict(status="killed", wall=time.time() - T0, rss=p.memory_info().rss)), flush=True)
            os._exit(9)
        time.sleep(0.5)


threading.Thread(target=_watch, daemon=True).start()
from fluidform.ir import wgsl_run      # noqa: E402

mode = sys.argv[1]
if mode == "build":
    variant = sys.argv[2]
    if variant == "cpu":
        wgsl_run.available = lambda: False
    import example_heat_exchanger as hx
    d = hx.design()
    kw = dict(h=0.3) if variant == "gpu_h03" else {}
    t = time.perf_counter()
    plugs = hx._seal_closed_cells(d, **kw)
    t_seal = time.perf_counter() - t
    t = time.perf_counter()
    erasers = hx._relieve_islands(d, plugs, **kw)
    t_rel = time.perf_counter() - t
    rec = dict(variant=variant, backend=hx._backend(), t_seal=t_seal, t_relieve=t_rel,
               n_plugs=len(plugs), n_erasers=len(erasers), plugs=plugs, erasers=erasers, load=os.getloadavg()[0])
    (HERE / f"hx_{variant}.json").write_text(json.dumps(rec))
    print(json.dumps({k: v for k, v in rec.items() if k not in ("plugs", "erasers")}))
else:
    import example_heat_exchanger as hx
    d = hx.design()
    sets = {v: json.loads((HERE / f"hx_{v}.json").read_text()) for v in ("gpu", "cpu", "gpu_h03")
            if (HERE / f"hx_{v}.json").exists()}
    h = 0.25
    lo, hi = map(np.asarray, hx.HeatExchangerPart(hx._HOUSING, d).sdf_bounds())
    n = np.ceil((hi - lo) / h).astype(int)
    out = dict(compare_h=h, grid=[int(v) for v in n], variants={})
    solid = {}
    for v, rec in sets.items():
        allp = [tuple(p) for p in rec["plugs"]] + [tuple(p) for p in rec["erasers"]]
        house = hx.sample_grid(hx.HeatExchangerPart(hx._HOUSING, d, allp), lo, n, h) <= 0.0
        wall = hx.sample_grid(hx.HeatExchangerPart(hx._WALL, d, allp), lo, n, h) <= 0.0
        solid[v] = (house, wall)
        out["variants"][v] = dict(n_plugs=rec["n_plugs"], n_erasers=rec["n_erasers"], t_seal=rec["t_seal"],
                                  t_relieve=rec["t_relieve"], housing_mm3=float(house.sum() * h ** 3),
                                  wall_mm3=float(wall.sum() * h ** 3))
    names = list(solid)
    out["diffs"] = {}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            dh = solid[a][0] ^ solid[b][0]
            dw = solid[a][1] ^ solid[b][1]
            out["diffs"][f"{a}_vs_{b}"] = dict(housing_diff_voxels=int(dh.sum()), wall_diff_voxels=int(dw.sum()),
                                               housing_diff_mm3=float(dh.sum() * h ** 3),
                                               wall_diff_mm3=float(dw.sum() * h ** 3))
    (HERE / "hx_compare.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
