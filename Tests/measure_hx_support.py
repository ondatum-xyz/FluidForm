#!/usr/bin/env python3
"""
measure_hx_support.py — how much printing support the heat exchanger's housing
carries, in mm³.

Support is everything below the core's equator (local y < 0) that isn't the
housing as a plain round shell with its fittings on its mounting plate: the
teardrop keels, the saddle feet and the rib. The mounting plate (frame,
bosses, gussets) is there to bolt the part down, so it isn't counted. Both the full housing and the
reference shell (HeatExchangerPart(..., ref_shell=True)) are sampled on a
grid; the support is the difference.

    python Tests/measure_hx_support.py [voxel_mm]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import taichi as ti
import numpy as np


@ti.kernel
def _vol(part: ti.template(), lo: ti.types.vector(3, ti.f32), h: ti.f32,
         n: ti.types.vector(3, ti.i32), y0: ti.f32, out: ti.types.ndarray(dtype=ti.i64, ndim=1)):
    for i, j, k in ti.ndrange(n[0], n[1], n[2]):
        p = lo + (ti.Vector([i, j, k], dt=ti.f32) + 0.5) * h + ti.Vector([0.0, y0, 0.0])
        if part.SDF(p) < 0.0:
            ti.atomic_add(out[0], 1)
            if p.y - y0 < 0.0:
                ti.atomic_add(out[1], 1)


def measure(housing, h=0.5):
    lo = np.array(housing.bounds_min, np.float32)
    hi = np.array(housing.bounds_max, np.float32)
    n = np.ceil((hi - lo) / h).astype(int)
    out = np.zeros(2, np.int64)
    _vol(housing, ti.Vector(lo.tolist()), h, ti.Vector(n.tolist()), float(housing.y0), out)
    return out * h ** 3     # total, below the equator


def support_report(hx, h=0.5, **geometry):
    """Volumes (mm³) of `hx`'s housing and its support. `hx` is the
    heat-exchanger module (`main`), imported after ti.init by the caller."""
    full = hx.build_heat_exchanger_objects(cutaway=False, show_wall=False, **geometry)[2]
    ref_shell = hx.HeatExchangerPart(hx._HOUSING, full.spec, ref_shell=True)
    bare = hx.HeatExchangerPart(hx._HOUSING, full.spec, ref_shell=True, mount=False)
    a, b, c = measure(full, h), measure(ref_shell, h), measure(bare, h)
    return {"housing_total": a[0], "housing_below_equator": a[1],
            "shell_below_equator": b[1], "support": a[1] - b[1],
            "mount": b[1] - c[1]}


if __name__ == "__main__":
    ti.init(arch=ti.cpu, offline_cache=False)
    import main as hx
    h = float(sys.argv[1]) if len(sys.argv) > 1 else 0.5
    r = support_report(hx, h)
    for k, v in r.items():
        print(f"{k:24s} {v:10.0f} mm³")
