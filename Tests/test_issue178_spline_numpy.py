#!/usr/bin/env python3
"""
test_issue178_spline_numpy.py — Issue #178 regression: Spline construction
in NumPy must match the old Python-scope ti.Vector construction.

Background
----------
`Spline.__init__` built its Catmull-Rom spine, radii, tangents,
parallel-transport frames and BVH with Python-scope ti.Vector arithmetic and
wrote its fields one element at a time. An 80-point spline at
subdivisions=40 (~3,200 spine points) took ~22 s to construct. #178 ported
the maths to NumPy float64 (the same precision Python-scope ti.Vector uses)
and the field writes to from_numpy().

This suite builds each case with both the new `Spline` and the frozen
pre-#178 `Tests/_spline_reference.LegacySpline`, and compares every field
the kernels read (segments, radii, frames, BVH), the grid bounds, the baked
SDF grid, and `SDF()` sampled at a few thousand points. A `Sweep` (which
reuses Spline's construction with adaptive=True) is checked the same way.

Usage
-----
    python Tests/test_issue178_spline_numpy.py
    python -m pytest Tests/test_issue178_spline_numpy.py -v
"""

import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import taichi as ti

ti.init(arch=ti.cpu, offline_cache=False)

from fluidform.primitives import Sphere, Spline, Sweep
from _spline_reference import LegacySpline

PASS = "\033[32mPASS\033[0m"
FAIL = "\033[31mFAIL\033[0m"

_failures: list[str] = []

GRID_RES = 24
N_SAMPLES = 4096

SEG_FIELDS = ["seg_a", "seg_b", "seg_r_a", "seg_r_b"]
FRAME_FIELDS = ["seg_n_a", "seg_n_b", "seg_b_a", "seg_b_b"]
BVH_FIELDS = ["bvh_min", "bvh_max", "bvh_left", "bvh_right", "bvh_seg"]


def _assert(cond: bool, name: str, detail: str = "") -> None:
    if cond:
        print(f"  {PASS}  {name}")
    else:
        msg = f"{name}: {detail}" if detail else name
        print(f"  {FAIL}  {msg}")
        _failures.append(msg)


def _maxdiff(x, y) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.shape != y.shape:
        return math.inf
    # NaN in the same place on both sides is "equal" (degenerate inputs).
    if not np.array_equal(np.isnan(x), np.isnan(y)):
        return math.inf
    m = ~np.isnan(x)
    return float(np.abs(x[m] - y[m]).max()) if m.any() else 0.0


@ti.kernel
def _sample(obj: ti.template(), pts: ti.types.ndarray(dtype=ti.math.vec3, ndim=1),
            out: ti.types.ndarray(dtype=ti.f32, ndim=1)):
    for i in pts:
        out[i] = obj.SDF(pts[i])


def _sdf_at(obj, pts):
    out = np.zeros(len(pts), dtype=np.float32)
    _sample(obj, pts.astype(np.float32), out)
    return out


def _compare(label, old, new):
    print(f"\n[{label}]")
    _assert(old.num_segments == new.num_segments,
            "same segment count", f"{old.num_segments} vs {new.num_segments}")
    if old.num_segments != new.num_segments:
        return

    for f in SEG_FIELDS:
        d = _maxdiff(getattr(old, f).to_numpy(), getattr(new, f).to_numpy())
        _assert(d <= 1e-6, f"{f} matches", f"max diff {d}")

    # Frames: same orientation convention, no sign flips (a flip is a ~2.0
    # diff, so 1e-6 catches it). Tangent recovered as n x b.
    for f in FRAME_FIELDS:
        d = _maxdiff(getattr(old, f).to_numpy(), getattr(new, f).to_numpy())
        _assert(d <= 1e-6, f"{f} matches", f"max diff {d}")
    t_old = np.cross(old.seg_n_a.to_numpy(), old.seg_b_a.to_numpy())
    t_new = np.cross(new.seg_n_a.to_numpy(), new.seg_b_a.to_numpy())
    d = _maxdiff(t_old, t_new)
    _assert(d <= 1e-6, "tangents (n x b) match", f"max diff {d}")

    for f in BVH_FIELDS:
        d = _maxdiff(getattr(old, f).to_numpy(), getattr(new, f).to_numpy())
        _assert(d <= 1e-6, f"{f} matches", f"max diff {d}")
    _assert(len(old.bvh_nodes) == len(new.bvh_nodes), "same BVH node count")

    for attr in ["grid_min", "grid_max", "grid_size", "inv_grid_size"]:
        d = _maxdiff(list(getattr(old, attr)), list(getattr(new, attr)))
        _assert(d <= 1e-9, f"{attr} matches", f"max diff {d}")
    _assert(old.radius == new.radius and old.grid_res == new.grid_res,
            "radius and grid_res match")

    d = _maxdiff(old.sdf_field.to_numpy(), new.sdf_field.to_numpy())
    _assert(d <= 1e-5, "baked sdf_field matches", f"max diff {d}")

    lo = np.array(list(new.grid_min))
    hi = np.array(list(new.grid_max))
    span = hi - lo
    rng = np.random.default_rng(178)
    pts = lo - 0.1 * span + rng.random((N_SAMPLES, 3)) * 1.2 * span
    d = _maxdiff(_sdf_at(old, pts), _sdf_at(new, pts))
    _assert(d <= 1e-5, f"SDF() at {N_SAMPLES} points matches", f"max diff {d}")


def _wave(n, closed_loop=False):
    if closed_loop:
        return [[3.0 * math.cos(2 * math.pi * i / n), 3.0 * math.sin(2 * math.pi * i / n),
                 0.5 * math.sin(4 * math.pi * i / n)] for i in range(n)]
    return [[math.cos(i * 0.3) * 5.0, math.sin(i * 0.2) * 3.0, i * 0.1] for i in range(n)]


CASES = [
    ("open uniform, constant radius, 6 pts",
     dict(points=_wave(6), radius=0.3, subdivisions=12)),
    ("open uniform, per-point radii, 40 pts",
     dict(points=_wave(40), radii=[0.1 + 0.01 * i for i in range(40)], subdivisions=10)),
    ("open uniform, 2 points",
     dict(points=[[0.0, 0.0, 0.0], [1.0, 2.0, 0.5]], radius=0.2, subdivisions=8)),
    ("closed=True uniform, 8 pts",
     dict(points=_wave(8, True), radius=0.25, closed=True, subdivisions=10)),
    ("auto-closing uniform, per-point radii incl. duplicate end",
     dict(points=_wave(10, True) + [_wave(10, True)[0]],
          radii=[0.2 + 0.02 * i for i in range(10)] + [0.2], subdivisions=6)),
    ("open adaptive, 12 pts",
     dict(points=_wave(12), radius=0.3, adaptive=True, tolerance=0.01)),
    ("closed adaptive, per-point radii",
     dict(points=_wave(9, True), radii=[0.2 + 0.05 * (i % 3) for i in range(9)],
          closed=True, adaptive=True, tolerance=0.02)),
    ("open adaptive, 2 points",
     dict(points=[[0.0, 0.0, 0.0], [0.0, 0.0, 3.0]], radius=0.2, adaptive=True)),
    ("degenerate: collinear along +y (frame 'up' fallback)",
     dict(points=[[0.0, float(i), 0.0] for i in range(5)], radius=0.2, subdivisions=5)),
    ("degenerate: collinear, adaptive",
     dict(points=[[float(i), float(i), 0.0] for i in range(4)], radius=0.2, adaptive=True)),
    ("degenerate: repeated interior point",
     dict(points=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 1.0, 0.0]],
          radius=0.2, subdivisions=6)),
]


def test_spline_cases():
    for label, kw in CASES:
        kw = dict(kw, grid_res=GRID_RES)
        with np.errstate(all="ignore"):
            old = LegacySpline(**kw)
            new = Spline(**kw)
        _compare(label, old, new)


def test_sweep_matches_legacy_spline_construction():
    # Sweep's construction is Spline.__init__ with radius=max_r*max(radii)
    # and adaptive=True; only its bake differs. Build the Sweep, then the
    # legacy Spline with the same arguments, and compare everything but the
    # baked grid/SDF (which is the Sweep's own kernel).
    print("\n[Sweep construction matches legacy Spline]")
    path = _wave(10)
    sw = Sweep(path, Sphere(center=ti.Vector([0.0, 0.0, 0.0]), radius=0.3), radii=[1.0 + 0.1 * i for i in range(10)],
               grid_res=GRID_RES)
    old = LegacySpline(path, radius=sw.radius, radii=[1.0 + 0.1 * i for i in range(10)],
                       adaptive=True, tolerance=0.05, grid_res=GRID_RES)
    _assert(old.num_segments == sw.num_segments, "same segment count")
    for f in SEG_FIELDS + FRAME_FIELDS + BVH_FIELDS:
        d = _maxdiff(getattr(old, f).to_numpy(), getattr(sw, f).to_numpy())
        _assert(d <= 1e-6, f"{f} matches", f"max diff {d}")
    d = _maxdiff(list(old.grid_min), list(sw.grid_min))
    _assert(d <= 1e-9, "grid_min matches", f"max diff {d}")


def main() -> int:
    test_spline_cases()
    test_sweep_matches_legacy_spline_construction()

    print()
    if _failures:
        print(f"FAILED: {len(_failures)} test(s) failed:")
        for f in _failures:
            print(f"  - {f}")
        return 1
    print("All tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
