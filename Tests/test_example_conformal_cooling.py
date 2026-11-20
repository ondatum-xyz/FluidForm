#!/usr/bin/env python3
"""
test_example_conformal_cooling.py — the conformal-cooling core insert example
==============================================================================
Examples/Advanced/example_conformal_cooling.py, on NumPy or WGSL (no Taichi):

C1  Every part is a CustomSDF: no Native part, and its NumPy and WGSL forms agree
C2  Every part's SDF is positive outside the bounds it reports
C3  The water is where the circuit is: both risers and galleries carry
    coolant through holes in the steel, and the spiral runs between d - r
    and d + r under the core's surface
C4  Parts don't overlap: water, lattice, steel and brass stay apart, bar the
    lattice's 0.2 mm fusing overlap into the skin
C5  The cutaway removes the +X/+Z quarter of every printed part, and the
    moulding hangs clear above the core

Run:
    python Tests/run_tests.py example_conformal_cooling
    python Tests/test_example_conformal_cooling.py
"""

import os
import sys

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "Examples", "Advanced"))

import numpy as np

import example_conformal_cooling as E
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
OBJS, S = E.build_insert()
BODY, LATTICE, COOLANT, HARDWARE, MOULDING = OBJS


def sdf(obj, pts):
    """The part's signed distance at each point, on the GPU (WGSL) or, without wgpu, NumPy."""
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
    return np.asarray(obj.evaluate(pts, backend=BACKEND), dtype=np.float64)


def _box(o):
    lo, hi = (np.array(v, float) for v in o.aabb_hint())
    c = np.array([float(v) for v in o.center])
    return lo + c, hi + c


def test_custom_and_bounds():
    print("\nC1/C2  CustomSDF parts, NumPy = WGSL, bounds")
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
            tol = 1e-5 * np.maximum(1.0, np.abs(a)) + 4e-7 * np.abs(pts).max(axis=1)
            err = float(np.max(np.abs(a - w) / tol))
            _assert(err < 1.0, f"{o.name}: NumPy and WGSL agree", f"{err:.2f} of the f32 tolerance")
        out = pts[np.any((pts < lo - 0.01) | (pts > hi + 0.01), axis=1)]
        d = sdf(o, out)
        _assert(np.all(d > 0.0), f"{o.name}: positive outside its bounds", f"min {d.min():.4f}")


def test_circuit():
    print("\nC3  The circuit")
    # z = -1: the cutaway's face is the plane z = 0 on the +X side.
    pts = [(S.x_in, 0.5 * (S.y_gal_in + S.y_in), -1.0),         # inlet riser
           (S.x_out, 0.5 * (S.y_gal_out + S.y_out), -1.0),       # outlet riser (in its sleeve through the lattice)
           (0.5 * (S.x_in + S.A), S.y_gal_in, -1.0),             # inlet gallery
           (0.5 * (S.x_out - S.A), S.y_gal_out, -1.0)]           # outlet gallery
    labels = ("inlet riser", "outlet riser", "inlet gallery", "outlet gallery")
    dc, db, dl = sdf(COOLANT, pts), sdf(BODY, pts), sdf(LATTICE, pts)
    for i, what in enumerate(labels):
        _assert(dc[i] < 0.0 and db[i] > 0.0 and dl[i] > 0.0, f"the {what} is water in a hole in the steel",
                f"water {dc[i]:+.3f}, steel {db[i]:+.3f}, lattice {dl[i]:+.3f}")
    for i in range(2):
        u = np.array([(1.0 - 2.0 * i) * (S.A + 15.0), S.y_gal_in if i == 0 else S.y_gal_out, -1.0])
        _assert(sdf(COOLANT, u)[0] < 0.0 and sdf(HARDWARE, u)[0] > 0.0,
                f"the {'inlet' if i == 0 else 'outlet'} fitting is drilled through, water in its bore")
    # The spiral, away from the risers: its water lies d +- r under the surface.
    rng = np.random.default_rng(5)
    P = rng.uniform([-S.a - 2.0, S.H + 2.0, -S.b - 2.0], [S.a + 2.0, S.Ht, S.b + 2.0], size=(800000, 3))
    P = P[(np.hypot(P[:, 0] - S.x_in, P[:, 2]) > S.r + 1.0) & (np.hypot(P[:, 0] - S.x_out, P[:, 2]) > S.r + 1.0)]
    wet = P[sdf(COOLANT, P) < 0.0]
    w = E._round_rect(wet[:, 0], wet[:, 2], S.a, S.b, S.rc)
    n, _ = COOLANT._profile(w, wet[:, 1])
    depth = -n
    _assert(len(wet) > 1000 and depth.min() > S.d - S.r and depth.max() < S.d + S.r,
            f"the spiral runs {S.d - S.r:.1f}..{S.d + S.r:.1f} under the core surface",
            f"{len(wet)} points, depth {depth.min():.3f} .. {depth.max():.3f}")


def test_no_overlap():
    print("\nC4  Parts don't overlap")
    lo = np.min([_box(o)[0] for o in OBJS[:4]], axis=0)
    hi = np.max([_box(o)[1] for o in OBJS[:4]], axis=0)
    P = np.random.default_rng(3).uniform(lo, hi, size=(1000000, 3))
    d = {o.name: sdf(o, P) for o in OBJS}
    pairs = [(BODY, COOLANT, 0.01), (LATTICE, COOLANT, 0.01), (HARDWARE, COOLANT, 0.01),
             (BODY, HARDWARE, 0.01), (LATTICE, HARDWARE, 0.01),
             # The lattice overlaps the skin by 0.2 to fuse to it (its SDF is scaled, so allow a bit more).
             (BODY, LATTICE, 0.3)]
    for a, b, tol in pairs:
        both = (d[a.name] < -tol) & (d[b.name] < -tol)
        _assert(not both.any(), f"{a.name} and {b.name} stay apart",
                f"{int(both.sum())} points, e.g. {P[both][:1]}")


def test_cutaway_and_moulding():
    print("\nC5  Cutaway and moulding")
    rng = np.random.default_rng(9)
    for o in (BODY, LATTICE, COOLANT, HARDWARE, MOULDING):
        lo, hi = _box(o)
        P = rng.uniform(np.maximum(lo, 0.05), hi, size=(100000, 3))
        P[:, 1] = rng.uniform(lo[1], hi[1], size=len(P))
        _assert(np.all(sdf(o, P) > 0.0), f"{o.name}: the +X/+Z quarter is cut away")
    lo, hi = _box(MOULDING)
    _assert(lo[1] > S.Ht + 1.0, "the moulding hangs clear above the core", f"its bottom {lo[1]:.2f}, core top {S.Ht:.2f}")
    top = sdf(MOULDING, [(-0.5 * S.a, S.Ht + S.lift + 0.5 * S.t, -1.0)])[0]
    _assert(top < 0.0, "the moulding's roof is t thick over the core top", f"{top:+.4f}")
    whole = E.build_insert(cutaway=False)[0][0]
    _assert(sdf(whole, [(S.A - 3.0, 0.5 * S.H, S.Bz - 20.0)])[0] < 0.0, "cutaway=False keeps the quarter")


if __name__ == "__main__":
    test_custom_and_bounds()
    test_circuit()
    test_no_overlap()
    test_cutaway_and_moulding()
    print(f"\n{'All passed' if _failures == 0 else f'{_failures} failure(s)'}")
    sys.exit(1 if _failures else 0)
