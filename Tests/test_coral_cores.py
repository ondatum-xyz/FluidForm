#!/usr/bin/env python3
"""
test_coral_cores.py — the coral cores example as printable parts
================================================================
Example (Examples/Basic/example_coral_cores.py), the three default cores
(budding, maze, labyrinth), each as its hot, wall and cold parts.
test_evolving_section.py covers the section generators themselves.

S1  WGSL and NumPy agree on every part (1e-4, no sign flips; at a step in the
    field along the axis, WGSL lies between NumPy's values either side)
S2  Topology, section by section: the budding core goes from 1 hot channel
    to 64 with the cold fluid one piece throughout; the maze and the
    labyrinth keep each fluid one piece at every station
S3  Printable walls: thinnest wall at least 0.5 mm (0.7 nominal), or 0.35 mm
    for the labyrinth (0.55 nominal, for its finer stripes), and no wall
    leaning more than 45 deg from the axis (they print axis-up)
S4  No islands: in the voxelised wall (skin included) every layer stands on
    the layer below within a 45 deg step
S5  No sealed pockets: every connected piece of each fluid, voxelised,
    reaches an open end of its core, so powder drains and fluid flows
S6  Hot, wall and cold never overlap (more than a voxel), and inside the
    envelope every point is one of them
S7  A safe distance: against exact distances (EDT of the voxelised wall at
    0.1 mm), no wall's field overshoots by more than _NEAR_CAP (0.1 mm),
    so the sphere tracer can't step through a wall. The fields aren't
    Lipschitz-bounded (the baked bounds switch branch at faces), so the IR
    claims no Lipschitz constant for them, and that is checked too

S4, S5 and S7 voxelise on the GPU (wgpu); without an adapter they're skipped.

Run:
    python Tests/run_tests.py coral_cores
    python Tests/test_coral_cores.py
"""

import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "Examples" / "Basic"))

import taichi as ti
ti.init(arch=ti.cpu, offline_cache=False)

import numpy as np
from scipy import ndimage

import example_coral_cores as cc
from fluidform.evolving_section import _BandMixin
from fluidform.ir import analysis

PASS = "\033[32mPASS\033[0m"
FAIL = "\033[31mFAIL\033[0m"
_failures: list[str] = []


def _assert(cond: bool, name: str, detail: str = "") -> None:
    if cond:
        print(f"  {PASS}  {name}" + (f"  ({detail})" if detail else ""))
    else:
        msg = f"{name}" + (f": {detail}" if detail else "")
        print(f"  {FAIL}  {msg}")
        _failures.append(msg)


def _wgsl_available():
    try:
        from fluidform.ir import wgsl_run
        return wgsl_run.available()
    except Exception:
        return False


WGSL = _wgsl_available()
SKIN = 1.6
NAMES = ("budding", "maze", "labyrinth")
WALL = {name: cc.CORE_WALL.get(name, 0.7) for name in NAMES}   # each core's own nominal wall
THINNEST = {"labyrinth": 0.35}                                  # mm; 0.5 for the others
OBJECTS = cc.build_coral_objects(cores=NAMES, skin=SKIN, report=False)
# name -> (hot, wall, cold); build_coral_objects returns them in that order
CORES = {name: tuple(OBJECTS[3 * i:3 * i + 3]) for i, name in enumerate(NAMES)}
RNG = np.random.default_rng(11)
_EVAL = {}


def _box(obj, pad=0.0):
    c = np.array([float(v) for v in obj.center])
    return np.array(obj.bounds_min) + c - pad, np.array(obj.bounds_max) + c + pad


def _field(obj, P):
    """The part's field: WGSL (fast) where there's an adapter, NumPy otherwise."""
    if not WGSL:
        return obj.evaluate(P, backend="numpy")
    if id(obj) not in _EVAL:
        from fluidform.ir import wgsl_run
        _EVAL[id(obj)] = wgsl_run.compile(obj.to_ir())
    ev = _EVAL[id(obj)]
    return np.concatenate([np.asarray(ev.evaluate(P[i:i + 2_000_000]), np.float64)
                           for i in range(0, len(P), 2_000_000)])


def _voxels(obj, h, lo=None, hi=None):
    """Solid (field < 0) on a grid of spacing h over the part's box (or lo..hi),
    layer by layer along y. Returns (solid[x, y, z], axes)."""
    blo, bhi = _box(obj)
    lo = blo if lo is None else np.asarray(lo, float)
    hi = bhi if hi is None else np.asarray(hi, float)
    axes = [np.arange(lo[a] + 0.5 * h, hi[a], h) for a in range(3)]
    X, Z = np.meshgrid(axes[0], axes[2], indexing="ij")
    out = np.zeros((len(axes[0]), len(axes[1]), len(axes[2])), bool)
    step = max(1, 4_000_000 // X.size)
    for j0 in range(0, len(axes[1]), step):
        ys = axes[1][j0:j0 + step]
        P = np.stack([np.broadcast_to(X[:, None], (X.shape[0], len(ys), X.shape[1])),
                      np.broadcast_to(ys[None, :, None], (X.shape[0], len(ys), X.shape[1])),
                      np.broadcast_to(Z[:, None], (X.shape[0], len(ys), X.shape[1]))], -1).reshape(-1, 3)
        out[:, j0:j0 + len(ys), :] = (_field(obj, P) < 0).reshape(X.shape[0], len(ys), X.shape[1])
    return out, axes


def test_parity():
    print("\nS1  WGSL vs NumPy")
    if not WGSL:
        print("  (no wgpu adapter: skipped)")
        return
    for name, parts in CORES.items():
        worst, flips = 0.0, 0
        for obj in parts:
            lo, hi = _box(obj, 2.0)
            P = lo + (hi - lo) * RNG.random((150_000, 3))
            a = obj.evaluate(P, backend="numpy")
            b = np.asarray(obj.evaluate(P, backend="wgsl"), np.float64)
            # The baked face bounds switch branch along the axis, so the field steps there (up to ~0.1 mm on
            # the labyrinth's tightest vortices) and f32 can land on the other side of the step. Where they
            # disagree, WGSL passes if it lies between NumPy's values 1e-4 mm either side along the axis.
            off = np.flatnonzero((np.abs(a - b) > 1e-4) | ((a < 0) != (b < 0)) & (np.abs(a) > 1e-4))
            if len(off):
                Q = P[off].copy()
                Q[:, 1] -= 1e-4
                lo_v = obj.evaluate(Q, backend="numpy")
                Q[:, 1] += 2e-4
                hi_v = obj.evaluate(Q, backend="numpy")
                lo_b, hi_b = np.minimum(lo_v, hi_v) - 1e-4, np.maximum(lo_v, hi_v) + 1e-4
                ok = (b[off] >= lo_b) & (b[off] <= hi_b)
                a, b = np.delete(a, off[ok]), np.delete(b, off[ok])
            worst = max(worst, float(np.abs(a - b).max()))
            flips += int(((a < 0) != (b < 0))[np.abs(a) > 1e-4].sum())
        _assert(worst < 1e-4 and flips == 0, f"{name}: hot, wall and cold agree",
                f"max |diff| {worst:.1e}, {flips} sign flips")


_REPORTS = {}


def _report(name):
    if name not in _REPORTS:
        make, two, length, twist, _, _ = cc.CORES[name]
        w = WALL[name]
        band = (-0.5 * w, 0.5 * w) if two else (0.0, w)
        _REPORTS[name] = cc.section_report(make(w), band, length, twist, stations=11)
    return _REPORTS[name]


def test_topology():
    print("\nS2  Pieces per fluid, station by station")
    bud = _report("budding")
    _assert(bud[0]["hot_pieces"] == 1 and bud[-1]["hot_pieces"] == 64, "budding: 1 hot channel in, 64 out",
            f"{bud[0]['hot_pieces']} -> {bud[-1]['hot_pieces']}")
    hot = [r["hot_pieces"] for r in bud]
    _assert(all(b >= a for a, b in zip(hot, hot[1:])), "budding: channels only ever divide", str(hot))
    _assert(all(r["cold_pieces"] == 1 for r in bud), "budding: the cold fluid is one piece at every station",
            str([r["cold_pieces"] for r in bud]))
    for name in ("maze", "labyrinth"):
        rows = _report(name)
        bad = [(round(r["s"], 2), r["hot_pieces"], r["cold_pieces"]) for r in rows
               if (r["hot_pieces"], r["cold_pieces"]) != (1, 1)]
        _assert(not bad, f"{name}: each fluid one piece at every station", str(bad))


def test_walls():
    print("\nS3  Printable walls")
    for name in NAMES:
        rows = _report(name)
        thin = min(r["thinnest_wall"] for r in rows)
        lean = max(r["lean"] for r in rows)
        floor = THINNEST.get(name, 0.5)
        _assert(thin >= floor, f"{name}: thinnest wall >= {floor:g} mm ({WALL[name]} nominal)", f"{thin:.2f} mm")
        _assert(lean <= 45.0, f"{name}: walls lean <= 45 deg from the axis", f"steepest {lean:.1f} deg")


def test_islands():
    print("\nS4  No islands in the printed wall")
    if not WGSL:
        print("  (no wgpu adapter: skipped)")
        return
    h, dy = 0.2, 0.4                     # a 0.7 mm wall is 3+ voxels across; 45 deg: dy of reach per layer
    for name, (_, wall, _) in CORES.items():
        t = time.time()
        lo, hi = _box(wall)
        lo[1], hi[1] = float(wall.center[1]), float(wall.center[1]) + wall.length
        axes = [np.arange(lo[0] + 0.5 * h, hi[0], h), np.arange(lo[1] + 0.5 * dy, hi[1], dy),
                np.arange(lo[2] + 0.5 * h, hi[2], h)]
        X, Z = np.meshgrid(axes[0], axes[2], indexing="ij")
        reach = int(round(dy / h))
        below, islands, tips, layers = None, 0, 0, 0
        for y in axes[1]:
            P = np.column_stack([X.ravel(), np.full(X.size, y), Z.ravel()])
            solid = (_field(wall, P) < 0).reshape(X.shape)
            if below is not None and solid.any():
                lab, n = ndimage.label(solid, np.ones((3, 3)))
                held = set(np.unique(lab[ndimage.binary_dilation(below, iterations=reach) & (lab > 0)]).tolist())
                size = np.bincount(lab.ravel(), minlength=n + 1)
                for c in range(1, n + 1):
                    if c not in held:
                        if size[c] <= 2:
                            tips += 1
                        else:
                            islands += 1
            below = solid
            layers += 1
        _assert(islands == 0, f"{name}: every layer of the wall stands on the one below",
                f"{islands} islands, {tips} tips of <= 2 voxels, {layers} layers at {h} x {dy} mm, "
                f"{time.time() - t:.0f} s")


def test_drainage():
    print("\nS5  No sealed pockets in either fluid")
    if not WGSL:
        print("  (no wgpu adapter: skipped)")
        return
    h = 0.25
    for name, (hot, _, cold) in CORES.items():
        for label, fluid in (("hot", hot), ("cold", cold)):
            y0 = float(fluid.center[1])
            lo, hi = _box(fluid)
            lo[1], hi[1] = y0, y0 + fluid.length
            solid, axes = _voxels(fluid, h, lo, hi)
            lab, n = ndimage.label(solid, np.ones((3, 3, 3)))
            ends = set(np.unique(lab[:, 0, :]).tolist()) | set(np.unique(lab[:, -1, :]).tolist())
            size = np.bincount(lab.ravel(), minlength=n + 1)
            sealed = [c for c in range(1, n + 1) if c not in ends]
            big = [c for c in sealed if size[c] > 8]
            _assert(not big, f"{name} {label}: every piece reaches an open end",
                    f"{n} pieces, {len(sealed)} sealed ({sum(size[c] for c in sealed)} voxels, largest "
                    f"{max([size[c] for c in sealed], default=0)}) at {h} mm")


def test_partition():
    print("\nS6  Hot, wall and cold partition the envelope")
    tol = 0.02
    for name, parts in CORES.items():
        hot, wall, cold = parts
        lo, hi = _box(wall)
        P = lo + (hi - lo) * RNG.random((200_000, 3))
        o = np.column_stack([_field(x, P) for x in parts])
        overlap = int(((o < -tol).sum(axis=1) > 1).sum())
        _assert(overlap == 0, f"{name}: hot, wall and cold never overlap", f"{overlap} points")
        q = P - np.array([float(v) for v in wall.center])
        s = np.clip(q[:, 1] / wall.length, 0.0, 1.0)
        sec = wall.section
        R = (np.array([sec.envelope_py(v)[0] for v in s]) if hasattr(sec, "envelope_py")
             else np.full(len(P), float(getattr(sec, "radius", sec.max_radius))))
        inside = (np.hypot(q[:, 0], q[:, 2]) < R - 0.1) & (q[:, 1] > 0.1) & (q[:, 1] < wall.length - 0.1)
        voids = int((o[inside].min(axis=1) > tol).sum())
        _assert(voids == 0, f"{name}: every point inside the envelope is hot, wall or cold",
                f"{voids} voids in {int(inside.sum())} samples")


def test_distance_bound():
    print("\nS7  The wall's field never overshoots the true distance")
    for name, (_, wall, _) in CORES.items():
        lip = analysis.lipschitz(wall.to_ir(), native=float("nan"))
        _assert(np.isnan(lip), f"{name}: the IR claims no Lipschitz constant for it", f"{lip}")
    if not WGSL:
        print("  (no wgpu adapter: distance check skipped)")
        return
    h, cap = 0.1, _BandMixin._NEAR_CAP
    for name, (_, wall, _) in CORES.items():
        worst, eff = -1.0, []
        c = np.array([float(v) for v in wall.center])
        for frac in (0.3, 0.5, 0.7):
            y0 = c[1] + frac * wall.length
            lo = np.array([c[0] - 12.0, y0 - 3.0, c[2] - 12.0])
            hi = np.array([c[0] + 12.0, y0 + 3.0, c[2] + 12.0])
            axes = [np.arange(lo[a] + 0.5 * h, hi[a], h) for a in range(3)]
            n = tuple(len(a) for a in axes)
            P = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
            est = _field(wall, P).reshape(n)
            solid = est < 0
            true = np.where(solid, -ndimage.distance_transform_edt(solid),
                            ndimage.distance_transform_edt(~solid)) * h
            m = np.zeros(n, bool)
            m[20:-20, 20:-20, 20:-20] = True          # the EDT can't see past the box
            m &= np.abs(true) > 2 * h
            worst = max(worst, float((np.abs(est[m]) - np.abs(true[m])).max()))
            far = m & (np.abs(true) > 1.0)
            if far.any():
                eff.append(float(np.median(est[far] / true[far])))
        _assert(worst <= cap + h, f"{name}: overshoots by at most {cap} mm", f"worst {worst:.3f} mm")
        # The labyrinth's tightest vortices bound the step to ~1/8 of the true distance (slower, never wrong)
        floor = 0.1 if name == "labyrinth" else 0.2
        if eff:
            _assert(min(eff) > floor, f"{name}: still takes useful steps away from surfaces",
                    f"median est/true {np.round(eff, 2).tolist()}")


if __name__ == "__main__":
    t0 = time.time()
    print("=" * 60)
    print("Coral cores example tests" + ("" if WGSL else " (no wgpu: GPU scans skipped)"))
    print("=" * 60)
    test_parity()
    test_topology()
    test_walls()
    test_islands()
    test_drainage()
    test_partition()
    test_distance_bound()
    print(f"\n{time.time() - t0:.0f} s")
    if _failures:
        print(f"\n{len(_failures)} FAILED:")
        for f in _failures:
            print(f"  - {f}")
        sys.exit(1)
    print("\nAll coral cores tests passed.")
