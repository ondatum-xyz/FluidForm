#!/usr/bin/env python3
"""
test_example_organic_mixer.py — the organic micromixer example
===============================================================
Examples/Advanced/example_organic_mixer.py, on NumPy or WGSL (no Taichi):

P1  Every part is a CustomSDF: no Native part, and its NumPy and WGSL forms agree
P2  Every part's SDF is positive outside the bounds it reports
P3  The fluid is where the design puts it: both ports, each trunk on its own
    layer, every leaf slot at the channel face, the channel and its depth;
    the chip is resin round the fluid and open inside it
P4  The three fluid parts don't overlap
P5  The 17 slots tile the channel edge wall to wall, alternating A and B,
    with a thin wall between neighbours

Run:
    python Tests/run_tests.py example_organic_mixer
    python Tests/test_example_organic_mixer.py
"""

import json
import os
import sys

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "Examples", "Advanced"))

import numpy as np

import example_organic_mixer as E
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
with open(os.path.join(ROOT, "CaseStudies", "micromixer", "organic", "organic_design.json")) as fh:
    DESIGN = json.load(fh)
OBJS, G = E.build_objects(DESIGN, body=True)
A, B, M, CHIP = OBJS


def sdf(obj, pts):
    """The part's signed distance at each point, on the GPU (WGSL) or, without wgpu, NumPy."""
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
    return np.asarray(obj.evaluate(pts, backend=BACKEND), dtype=np.float64)


def _box(o):
    lo, hi = (np.array(v, float) for v in o.aabb_hint())
    return lo, hi


def test_custom_and_bounds():
    print("\nP1/P2  CustomSDF parts, NumPy = WGSL, bounds")
    rng = np.random.default_rng(7)
    for o in OBJS:
        _assert(isinstance(o, CustomSDF) and not any(isinstance(n, nodes.Native) for n in nodes.walk(o.to_ir())),
                f"{o.name}: a CustomSDF, no Native part")
        lo, hi = _box(o)
        ext = hi - lo
        pts = rng.uniform(lo - 0.2 * ext, hi + 0.2 * ext, size=(20000, 3))
        # half the samples near the surface, where the detail is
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


def test_where_the_fluid_is():
    print("\nP3  Ports, layers, slots, channel and chip")
    L = M.L
    for part, label in ((A, "sample"), (B, "reagent")):
        x0 = part.x_root - part.stem_len
        d = sdf(part, [(x0 - 0.5, 0.0, part.side * E.ZS), (part.x_root, part.y_plane, 0.0),
                       (part.x_root, -part.y_plane, 0.0)])
        _assert(d[0] < 0.0, f"{label}: the inlet port is fluid", f"{d[0]:+.4f}")
        _assert(d[1] < 0.0 and d[2] > 0.0, f"{label}: the trunk reaches its own layer (y = {part.y_plane:+.1f})",
                f"own {d[1]:+.4f}, other {d[2]:+.4f}")
        slots = np.array([(-0.02, 0.0, z) for z in part.leaf_z])
        d = sdf(part, slots)
        _assert(np.all(d < 0.0), f"{label}: all {len(part.leaf_z)} slots open at the channel face",
                f"max {d.max():+.4f}")
        d = sdf(part, [(0.05, 0.0, part.leaf_z[0])])
        _assert(d[0] > 0.0, f"{label}: the slots end flush with the face", f"{d[0]:+.4f}")
    d = sdf(M, [(0.5 * L, 0.0, 0.0), (0.5 * L, 0.6 * M.depth, 0.0), (L + E.LO + 0.5, 0.0, 0.0)])
    _assert(d[0] < 0.0 and d[1] > 0.0, "the channel is fluid, and only depth_mm deep",
            f"mid {d[0]:+.4f}, above {d[1]:+.4f}")
    _assert(d[2] < 0.0, "the outlet port is fluid", f"{d[2]:+.4f}")
    d = sdf(CHIP, [(0.5 * L, 0.3, 0.0), (0.5 * L, 0.0, 0.0), (A.x_root, A.y_plane, 0.0)])
    _assert(d[0] < 0.0, "the chip is resin above the channel", f"{d[0]:+.4f}")
    _assert(d[1] > 0.0 and d[2] > 0.0, "the chip is open in the channel and the trees",
            f"channel {d[1]:+.4f}, tree {d[2]:+.4f}")


def test_no_overlap():
    print("\nP4  Parts don't overlap")
    boxes = [_box(o) for o in (A, B, M)]
    lo = np.min([b[0] for b in boxes], axis=0)
    hi = np.max([b[1] for b in boxes], axis=0)
    P = np.random.default_rng(3).uniform(lo, hi, size=(600000, 3))
    d = np.stack([sdf(o, P) for o in (A, B, M)], axis=1)
    both = (d < -0.01).sum(axis=1) > 1
    _assert(not both.any(), "no point is deep inside two parts", f"{int(both.sum())} points, e.g. {P[both][:1]}")


def test_slots():
    print("\nP5  Slots tile the channel edge")
    iv = sorted([(z - h, z + h, "A") for z, h in zip(A.leaf_z, A.leaf_hw)] +
                [(z - h, z + h, "B") for z, h in zip(B.leaf_z, B.leaf_hw)])
    kinds = "".join(k for _, _, k in iv)
    _assert(kinds == "B" + "AB" * 8, "17 slots, B at both walls and A and B alternating", kinds)
    gaps = np.array([iv[i + 1][0] - iv[i][1] for i in range(len(iv) - 1)])
    _assert(np.allclose(gaps, E.WALL, atol=1e-6), "a wall of WALL between neighbours",
            f"{gaps.min():.5f} .. {gaps.max():.5f}")
    W = M.W
    _assert(abs(iv[0][0] + 0.5 * W) < E.WALL and abs(iv[-1][1] - 0.5 * W) < E.WALL,
            "the end slots reach the channel walls", f"{iv[0][0]:.4f} .. {iv[-1][1]:.4f} for W {W:.4f}")


if __name__ == "__main__":
    test_custom_and_bounds()
    test_where_the_fluid_is()
    test_no_overlap()
    test_slots()
    print(f"\n{'All passed' if _failures == 0 else f'{_failures} failure(s)'}")
    sys.exit(1 if _failures else 0)
