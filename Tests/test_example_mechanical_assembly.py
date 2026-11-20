#!/usr/bin/env python3
"""
test_example_mechanical_assembly.py — the gearbox assembly example
===================================================================
Examples/Advanced/example_mechanical_assembly.py, on NumPy or WGSL (no Taichi):

G1  Every part is a CustomSDF: no Native part, and its NumPy and WGSL forms agree
G2  Every part's SDF is positive outside the bounds it reports
G3  The gears: each has its tooth count round the pitch circle, the pinion
    has a tooth on the line of centres and the wheel a gap there, and the
    two never overlap
G4  No two parts overlap (shafts in bearings in bores, keys in keyways,
    bolts through the flange)
G5  The lid lines up with the housing: the bolt holes go through both
    flanges, and both are cut away over the same quarter; the housing
    stands on the bed
G6  The fasteners part carries the thread of each bolt and the filler plug

Run:
    python Tests/run_tests.py example_mechanical_assembly
    python Tests/test_example_mechanical_assembly.py
"""

import math
import os
import sys

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "Examples", "Advanced"))

import numpy as np

import example_mechanical_assembly as E
from fluidform.custom_sdf import CustomSDF
from fluidform.ir import nodes

PASS = "\033[32mPASS\033[0m"
FAIL = "\033[31mFAIL\033[0m"
_failures = 0


def _assert(cond, label, detail=""):
    global _failures
    if cond:
        print(f"  {PASS} {label}")
    else:
        _failures += 1
        print(f"  {FAIL} {label}  {detail}")


def _backend():
    try:
        from fluidform.ir import wgsl_run
        return "wgsl" if wgsl_run.available() else "numpy"
    except Exception:
        return "numpy"


BACKEND = _backend()
OBJS, G = E.build_gearbox_objects()
BY = {o.name: o for o in OBJS}


def sdf(obj, pts):
    """The part's signed distance at each point, on the GPU (WGSL) or, without wgpu, NumPy."""
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
    return np.asarray(obj.evaluate(pts, backend=BACKEND), dtype=np.float64)


def _box(o):
    lo, hi = (np.array(v, float) for v in o.aabb_hint())
    return lo, hi


def test_custom_and_bounds():
    print("\nG1/G2  CustomSDF parts, NumPy = WGSL, bounds")
    rng = np.random.default_rng(7)
    for o in OBJS:
        _assert(isinstance(o, CustomSDF) and not any(isinstance(n, nodes.Native) for n in nodes.walk(o.to_ir())),
                f"{o.name}: a CustomSDF, no Native part")
        lo, hi = _box(o)
        ext = hi - lo
        pts = rng.uniform(lo - 0.2 * ext, hi + 0.2 * ext, size=(20000, 3))
        near = rng.uniform(lo, hi, size=(200000, 3))
        dn = o.evaluate(near, backend="numpy")
        pts = np.vstack([pts, near[np.argsort(np.abs(dn))[:20000]]])
        if BACKEND == "wgsl":
            a = o.evaluate(pts, backend="numpy")
            w = np.asarray(o.evaluate(pts, backend="wgsl"), float)
            # f32 on the GPU: a few ulps of the value and of the coordinates. The gears and balls are
            # polar: atan2 and the sector fold each round to an ulp of an angle, times a radius of ~55.
            tol = 1e-5 * np.maximum(1.0, np.abs(a)) + 1e-6 * np.abs(pts).max(axis=1)
            err = float(np.max(np.abs(a - w) / tol))
            _assert(err < 1.0, f"{o.name}: NumPy and WGSL agree", f"{err:.2f} of the f32 tolerance")
        out = pts[np.any((pts < lo - 0.01) | (pts > hi + 0.01), axis=1)]
        d = sdf(o, out)
        _assert(np.all(d > 0.0), f"{o.name}: positive outside its bounds", f"min {d.min():.4f}")


def test_gears():
    print("\nG3  Gears")
    for i, name in enumerate(("Pinion", "Wheel")):
        gear = G.gears[i]
        th = np.linspace(0.0, 2.0 * math.pi, 4000, endpoint=False)
        ring = np.column_stack([G.sx[i] + gear["rp"] * np.cos(th), G.ys + gear["rp"] * np.sin(th),
                                np.zeros_like(th)])
        solid = sdf(BY[name], ring) < 0.0
        teeth = int(np.count_nonzero(solid != np.roll(solid, 1))) // 2
        _assert(teeth == gear["n"], f"{name}: {gear['n']} teeth round the pitch circle", f"{teeth}")
    pitch = (G.x_p + G.gears[0]["rp"], G.ys, 0.0)
    dp, dw = sdf(BY["Pinion"], pitch)[0], sdf(BY["Wheel"], pitch)[0]
    _assert(dp < 0.0 and dw > 0.0, "a pinion tooth sits in a wheel gap at the pitch point",
            f"pinion {dp:+.3f}, wheel {dw:+.3f}")
    rng = np.random.default_rng(4)
    m = G.m
    P = rng.uniform((pitch[0] - 3.0 * m, G.ys - 4.0 * m, -0.5 * G.face),
                    (pitch[0] + 3.0 * m, G.ys + 4.0 * m, 0.5 * G.face), size=(400000, 3))
    both = (sdf(BY["Pinion"], P) < 0.0) & (sdf(BY["Wheel"], P) < 0.0)
    _assert(not both.any(), "the teeth mesh without overlapping", f"{int(both.sum())} points")


def test_no_overlap():
    print("\nG4  Parts don't overlap")
    boxes = [_box(o) for o in OBJS]
    lo = np.min([b[0] for b in boxes], axis=0)
    hi = np.max([b[1] for b in boxes], axis=0)
    rng = np.random.default_rng(3)
    P = rng.uniform(lo, hi, size=(1000000, 3))
    # and the busy middle: shafts, bearings, keys and gears
    alo, ahi = _box(BY["Shafts"])
    P = np.vstack([P, rng.uniform(alo, ahi, size=(1000000, 3))])
    d = np.stack([sdf(o, P) for o in OBJS], axis=1)
    inside = d < -0.05
    for a in range(len(OBJS)):
        for b in range(a + 1, len(OBJS)):
            both = inside[:, a] & inside[:, b]
            if both.any():
                _assert(False, f"{OBJS[a].name} and {OBJS[b].name} stay apart",
                        f"{int(both.sum())} points, e.g. {P[both][:1]}")
    _assert(True, f"no two of the {len(OBJS)} parts overlap")
    # The shafts run in their bearings, the bearings sit in the housing's bores.
    for i in range(2):
        x = G.sx[i]
        bz = -G.bearing_z[i]
        s = G.shafts[i]
        d = [sdf(BY["Shafts"], (x, G.ys - 0.5 * s["rs"], bz))[0],
             sdf(BY["Bearings"], (x, G.ys - 0.5 * (s["rs"] + G.shafts[i]["pitch_r"]), bz))[0],
             sdf(BY["Housing"], (x, G.ys - 0.5 * s["D"] - 1.0, bz))[0]]
        _assert(max(d) < 0.0, f"shaft {i}: shaft, bearing and housing in turn round the rear bearing",
                f"{d}")


def test_lid():
    print("\nG5  Lid lines up")
    for bx, bz in G.bolts:
        h = sdf(BY["Housing"], (bx, G.ys - 0.5 * G.flange_t, bz))[0]
        lid = sdf(BY["Lid"], (bx, G.ys + G.explode + 0.5 * G.flange_t, bz))[0]
        _assert(h > 0.0 and lid > 0.0, f"bolt hole at ({bx:.1f}, {bz:.1f}) through both flanges",
                f"housing {h:+.3f}, lid {lid:+.3f}")
    rng = np.random.default_rng(9)
    for o, dy in ((BY["Housing"], 0.0), (BY["Lid"], G.explode)):
        lo, hi = _box(o)
        P = rng.uniform((G.x_p + 0.05, lo[1], 0.05), hi, size=(100000, 3))
        _assert(np.all(sdf(o, P) > 0.0), f"{o.name}: the front-right quarter is cut away")
    lo, hi = _box(BY["Housing"])
    P = rng.uniform((lo[0], -1.0, lo[2]), (hi[0], 0.0, hi[2]), size=(100000, 3))
    _assert(np.all(sdf(BY["Housing"], P) >= 0.0), "the housing stands on the bed: nothing below y = 0")


def test_threads():
    print("\nG6  Threads")
    ir = BY["Fasteners"].to_ir()
    threads = [n for n in nodes.walk(ir) if isinstance(n, nodes.Thread)]
    _assert(len(threads) == len(G.bolts) + 1, "a Thread per bolt, and one for the filler plug",
            f"{len(threads)} for {len(G.bolts)} bolts")
    y = G.ys + G.flange_t + G.explode + G.bolt_lift - 0.5 * G.bolt_len
    bx, bz = G.bolts[0]
    d = sdf(BY["Fasteners"], [(bx, y, bz), (bx + 0.55 * G.bolt_hole_r / 0.55 * 1.2, y, bz)])
    _assert(d[0] < 0.0 and d[1] > 0.0, "the bolt's shank is solid on its axis, clear outside its thread",
            f"axis {d[0]:+.3f}, outside {d[1]:+.3f}")


if __name__ == "__main__":
    test_custom_and_bounds()
    test_gears()
    test_no_overlap()
    test_lid()
    test_threads()
    print(f"\n{'All passed' if _failures == 0 else f'{_failures} failure(s)'}")
    sys.exit(1 if _failures else 0)
