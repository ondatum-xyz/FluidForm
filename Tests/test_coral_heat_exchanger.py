#!/usr/bin/env python3
"""
test_coral_heat_exchanger.py — the complete coral exchanger (ports and manifolds)
================================================================================
Examples/Advanced/example_coral_heat_exchanger.py, for each of its cores
(maze, labyrinth):

C1  Hot, cold, core wall and end housing never overlap
C2  Each fluid is one connected region in 3D, ports, plenums and core
    together (voxelised): no sealed pockets
C3  Every port is open from its flush face on the bed to the end of its
    top stub, and each fluid's port reaches the other side of the core-to-
    manifold joins (no seam or gap at y = 0 or y = L)
C4  Nothing below the bed; the bottom cap sits flat on it
C5  The housing (core wall + end housing) prints as it stands: every layer
    supported within 45° of the one below (this caught the top stubs
    capped shut by the skin, and ruled out re-merging budding cores)
C6  The cores are long enough that no wall leans past 40° from the axis

Run:
    python Tests/run_tests.py coral_heat_exchanger
    python Tests/test_coral_heat_exchanger.py
"""

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "Examples" / "Advanced"))

import taichi as ti
ti.init(arch=ti.cpu, offline_cache=False)

import numpy as np
from scipy import ndimage

import example_coral_heat_exchanger as hx

PASS = "\033[32mPASS\033[0m"
FAIL = "\033[31mFAIL\033[0m"
_failures: list[str] = []


def _assert(cond: bool, name: str, detail: str = "") -> None:
    if cond:
        print(f"  {PASS}  {name}")
    else:
        msg = f"{name}" + (f": {detail}" if detail else "")
        print(f"  {FAIL}  {msg}")
        _failures.append(msg)


BUILT = {c: hx.build_coral_hx_objects(c) for c in ("maze", "labyrinth")}
_KERNELS = {}


def sample(core, pts) -> np.ndarray:
    """(hot, cold, core wall, ends) SDFs at world points."""
    objs = BUILT[core][0]
    pts = np.ascontiguousarray(np.asarray(pts, np.float32).reshape(-1, 3))
    out = np.zeros((len(pts), 4), np.float32)
    if core not in _KERNELS:
        @ti.kernel
        def run(p: ti.types.ndarray(dtype=ti.math.vec3, ndim=1), o: ti.types.ndarray(dtype=ti.f32, ndim=2)):
            for i in range(p.shape[0]):
                for j in ti.static(range(4)):
                    o[i, j] = objs[j].SDF(p[i])
        _KERNELS[core] = run
    _KERNELS[core](pts, out)
    return out


def _bounds(core):
    geo = BUILT[core][1]
    R = geo.radius + geo.skin + 1.0
    return np.array([-R, -1.0, -R]), np.array([R, geo.top + geo.cap + 1.0, R])


def test_c1_no_overlap():
    for core in BUILT:
        lo, hi = _bounds(core)
        P = lo + (hi - lo) * np.random.default_rng(1).random((250000, 3))
        o = sample(core, P)
        bad = ((o < -0.02).sum(axis=1) > 1).sum()
        _assert(bad == 0, f"C1 {core}: hot, cold, core wall and end housing never overlap", f"{bad} points")


def test_c2_fluids_connected():
    h = 0.3
    for core in BUILT:
        lo, hi = _bounds(core)
        n = np.ceil((hi - lo) / h).astype(int)
        axes = [lo[i] + (np.arange(n[i]) + 0.5) * h for i in range(3)]
        hot = np.zeros(tuple(n), bool)
        cold = np.zeros(tuple(n), bool)
        X, Z = np.meshgrid(axes[0], axes[2], indexing="ij")
        for j, y in enumerate(axes[1]):
            o = sample(core, np.column_stack([X.ravel(), np.full(X.size, y), Z.ravel()]))
            hot[:, j, :] = (o[:, 0] < 0).reshape(X.shape)
            cold[:, j, :] = (o[:, 1] < 0).reshape(X.shape)
        nh, nc = ndimage.label(hot)[1], ndimage.label(cold)[1]
        _assert(nh == 1 and nc == 1, f"C2 {core}: each fluid one connected region in 3D",
                f"hot {nh} pieces, cold {nc}")


def _line(a, b, n=600):
    t = np.linspace(0.0, 1.0, n)[:, None]
    return np.asarray(a) * (1 - t) + np.asarray(b) * t


def test_c3_ports_open():
    for core, (objs, geo) in BUILT.items():
        top = geo.top + geo.cap - 0.2
        for k, (name, port) in enumerate(zip(("hot", "cold"), geo.ports)):
            x = port.ax + (0.5 * (port.r_in + port.r_out) if port.r_in > 0 else 0.0)
            # Through the bottom cap, and from the top of the core up the
            # plenum and stub (in between, the core's pattern crosses the line).
            ys = np.concatenate([np.linspace(0.2, geo.cap, 50), np.linspace(geo.cap + geo.length, top, 400)])
            o = sample(core, np.column_stack([np.full(len(ys), x), ys, np.full(len(ys), port.az)]))
            _assert(np.all(o[:, k] < 0), f"C3 {core}: {name} port open through the cap and up the manifold",
                    f"max {o[:, k].max():.3f}")
        # Across both joins, on each port's axis, the fluid is continuous.
        for k, port in enumerate(geo.ports):
            x = port.ax + (0.5 * (port.r_in + port.r_out) if port.r_in > 0 else 0.0)
            for y in (geo.cap, geo.cap + geo.length):
                o = sample(core, [(x, y + dy, port.az) for dy in np.linspace(-0.6, 0.6, 13)])
                _assert(np.all(o[:, k] < 0), f"C3 {core}: fluid {k} continuous across the join at y = {y:.0f}",
                        f"max {o[:, k].max():.3f}")


def test_c4_bed():
    for core in BUILT:
        lo, hi = _bounds(core)
        xz = lo[[0, 2]] + (hi - lo)[[0, 2]] * np.random.default_rng(2).random((20000, 2))
        below = np.column_stack([xz[:, 0], np.full(len(xz), -0.3), xz[:, 1]])
        _assert(sample(core, below).min() > 0, f"C4 {core}: nothing below the bed")
        geo = BUILT[core][1]
        on = np.column_stack([xz[:, 0], np.full(len(xz), 0.3), xz[:, 1]])
        inside = np.hypot(xz[:, 0], xz[:, 1]) < geo.radius
        o = sample(core, on[inside])
        _assert(np.all(o.min(axis=1) < 0), f"C4 {core}: the bottom cap and its bores fill the footprint")


def test_c5_prints():
    for core in BUILT:
        _c5(core)


def _c5(core):
    h, k = 0.4, 4
    lo, hi = _bounds(core)
    lo[1] = 0.27 * h
    n = np.ceil((hi - lo) / h).astype(int)
    xs, zs = lo[0] + (np.arange(n[0]) + 0.5) * h, lo[2] + (np.arange(n[2]) + 0.5) * h
    X, Z = np.meshgrid(xs, zs, indexing="ij")
    allow = k * h / math.tan(math.radians(45.0)) + 0.75 * h
    layers, bad = [], []
    for j in range(n[1]):
        y = lo[1] + (j + 0.5) * h
        o = sample(core, np.column_stack([X.ravel(), np.full(X.size, y), Z.ravel()]))
        layers.append((o[:, 2:].min(axis=1) < 0).reshape(X.shape))
        if j >= k and layers[j].any():
            dist = ndimage.distance_transform_edt(~layers[j - k]) * h
            for i, kk in zip(*np.nonzero(layers[j] & (dist > allow))):
                bad.append((xs[i], y, zs[kk]))
    _assert(not bad, f"C5 {core}: the housing prints as it stands (every layer within 45°)",
            f"{len(bad)} unsupported voxels, e.g. {np.round(bad[:3], 1).tolist()}")


def test_c6_lean():
    for core, (_, geo) in BUILT.items():
        scale = 100.0 / geo.length         # the report rows were taken at 100 mm
        lean = max(math.degrees(math.atan(math.tan(math.radians(r["lean"])) * scale)) for r in geo.rows)
        _assert(lean <= 40.5, f"C6 {core}: walls lean <= 40° from the axis at {geo.length:.0f} mm", f"{lean:.1f}°")


if __name__ == "__main__":
    print("=" * 60)
    print("Coral heat exchanger tests")
    print("=" * 60)
    test_c1_no_overlap()
    test_c2_fluids_connected()
    test_c3_ports_open()
    test_c4_bed()
    test_c5_prints()
    test_c6_lean()
    print()
    if _failures:
        print(f"FAILED  {len(_failures)} test(s):")
        for f in _failures:
            print(f"  - {f}")
        sys.exit(1)
    print("All coral heat exchanger tests passed.")
    sys.exit(0)
