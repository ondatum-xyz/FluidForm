#!/usr/bin/env python3
"""
measure_hx_support.py — how much printing support the heat exchanger's housing
carries, in mm³.

Support is everything below the core's equator (local y < 0) that isn't the
housing as a plain round shell with its fittings on its mounting plate: the
teardrop keels, the saddle feet and the rib. The mounting plate (frame,
bosses, gussets) is there to bolt the part down, so it isn't counted. Both the full housing and the
reference shell (HeatExchangerPart(..., ref_shell=True)) are sampled on a
grid; the support is the difference. On the GPU (WGSL) when wgpu is there,
NumPy otherwise (much slower); no Taichi.

    python Tests/measure_hx_support.py [voxel_mm]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np


def _evaluator(part):
    try:
        from fluidform.ir import wgsl_run
        if wgsl_run.available():
            return wgsl_run.compile(part.to_ir()).evaluate
    except Exception:
        pass
    return lambda pts: part.evaluate(pts, backend="numpy")


def measure(housing, h=0.5):
    """(total, below the equator) volume of `housing` in mm³, from the
    centres of an h-mm grid over its bounds."""
    lo = np.array(housing.bounds_min, float)
    n = np.ceil((np.array(housing.bounds_max, float) - lo) / h).astype(int)
    run = _evaluator(housing)
    ys = lo[1] + (np.arange(n[1]) + 0.5) * h
    zs = lo[2] + (np.arange(n[2]) + 0.5) * h
    Y, Z = (a.ravel() for a in np.meshgrid(ys, zs, indexing="ij"))
    below = Y < 0.0
    total = under = 0
    step = max(1, (1 << 22) // len(Y))
    for i in range(0, n[0], step):
        xs = lo[0] + (np.arange(i, min(i + step, n[0])) + 0.5) * h
        pts = np.column_stack([np.repeat(xs, len(Y)), np.tile(Y + housing.y0, len(xs)), np.tile(Z, len(xs))])
        solid = (np.asarray(run(pts)) < 0.0).reshape(len(xs), -1)
        total += int(solid.sum())
        under += int(solid[:, below].sum())
    return np.array([total, under], float) * h ** 3


def support_report(hx, h=0.5, **geometry):
    """Volumes (mm³) of `hx`'s housing and its support. `hx` is the
    heat-exchanger module (`main`)."""
    full = hx.build_heat_exchanger_objects(cutaway=False, show_wall=False, **geometry)[2]
    ref_shell = hx.HeatExchangerPart(hx._HOUSING, full.spec, ref_shell=True)
    bare = hx.HeatExchangerPart(hx._HOUSING, full.spec, ref_shell=True, mount=False)
    a, b, c = measure(full, h), measure(ref_shell, h), measure(bare, h)
    return {"housing_total": a[0], "housing_below_equator": a[1],
            "shell_below_equator": b[1], "support": a[1] - b[1],
            "mount": b[1] - c[1]}


if __name__ == "__main__":
    import main as hx
    h = float(sys.argv[1]) if len(sys.argv) > 1 else 0.5
    r = support_report(hx, h)
    for k, v in r.items():
        print(f"{k:24s} {v:10.0f} mm³")
