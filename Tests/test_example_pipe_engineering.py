#!/usr/bin/env python3
"""
test_example_pipe_engineering.py — the pipe engineering example
================================================================
Examples/Advanced/example_pipe_engineering.py, on NumPy or WGSL (no Taichi):

P1  Every part is a CustomSDF: no Native part, and its NumPy and WGSL forms agree
P2  Every part's SDF is positive outside the bounds it reports
P3  Bores are open and walls solid: the header, drop, branch tee, spool,
    coil, duct riser and vessel nozzle carry air on their axes and metal at
    mid-wall
P4  No point is deep inside two parts
P5  The engineering checks print one line per pipe size and the nozzle

Run:
    python Tests/run_tests.py example_pipe_engineering
    python Tests/test_example_pipe_engineering.py
"""

import os
import sys

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "Examples", "Advanced"))

import numpy as np

import example_pipe_engineering as E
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
OBJS, G = E.build_pipe_objects()
BY = {o.name: o for o in OBJS}


def sdf(obj, pts):
    """The part's signed distance at each point, on the GPU (WGSL) or, without wgpu, NumPy."""
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
    return np.asarray(obj.evaluate(pts, backend=BACKEND), dtype=np.float64)


def _world_box(o):
    lo, hi = (np.array(v, float) for v in o.aabb_hint())
    c = np.array([float(v) for v in o.center])
    return lo + c, hi + c


def test_custom_and_bounds():
    print("\nP1/P2  CustomSDF parts, NumPy = WGSL, bounds")
    rng = np.random.default_rng(7)
    for o in OBJS:
        _assert(isinstance(o, CustomSDF) and not any(isinstance(n, nodes.Native) for n in nodes.walk(o.to_ir())),
                f"{o.name}: a CustomSDF, no Native part")
        lo, hi = _world_box(o)
        pts = rng.uniform(lo - 30.0, hi + 30.0, size=(20000, 3))
        if BACKEND == "wgsl":
            a = o.evaluate(pts, backend="numpy")
            w = np.asarray(o.evaluate(pts, backend="wgsl"), float)
            # f32 on the GPU: a few ulps of the value and of the coordinates (up to ~2 m here).
            tol = 1e-5 * np.maximum(1.0, np.abs(a)) + 4e-7 * np.abs(pts).max(axis=1)
            err = float(np.max(np.abs(a - w) / tol))
            _assert(err < 1.0, f"{o.name}: NumPy and WGSL agree", f"{err:.2f} of the f32 tolerance")
        out = pts[np.any((pts < lo - 0.2) | (pts > hi + 0.2), axis=1)]
        d = sdf(o, out)
        _assert(np.all(d > 0.0), f"{o.name}: positive outside its bounds", f"min {d.min():.3f}")


def test_bores_and_walls():
    print("\nP3  Bores open, walls solid")
    g = G
    mid50 = 0.5 * (g.r50 + g.ri50)
    mid15 = 0.5 * (g.r15 + g.ri15)
    cases = [
        ("Manifold", "header", (g.m_ox + 200.0, g.m_h, 0.0), (g.m_ox + 200.0, g.m_h - mid50, 0.0)),
        # The drop is the elbow straight into the floor flange's hub (no straight run).
        ("Manifold", "drop through the hub", (g.m_ox + g.m_drop_x, 30.0, 0.0),
         (g.m_ox + g.m_drop_x + mid50, 30.0, 0.0)),
        ("Manifold", "branch tee", (g.m_ox + g.m_branches[1], g.m_branch_top - 20.0, 0.0),
         (g.m_ox + g.m_branches[1], g.m_branch_top - 20.0, 0.5 * (g.r25 + g.ri25))),
        ("Flanged spool", "spool", (g.s_ox, g.s_h, 0.0), (g.s_ox, g.s_h + mid50, 0.0)),
        ("Coil", "coil", (g.c_ox + g.c_rc, g.c_y0 + 2.0 * g.c_pitch, 0.0),
         (g.c_ox + g.c_rc + mid15, g.c_y0 + 2.0 * g.c_pitch, 0.0)),
        ("Duct", "riser", (g.d_ox, 50.0, 0.0), (g.d_ox + g.d_a + 0.5 * g.d_wall, 50.0, 0.0)),
        ("Vessel", "nozzle", (g.v_ox, g.v_axis + g.r250 + 40.0, 0.0),
         (g.v_ox + 0.5 * (g.n_r + g.n_ri), g.v_axis + g.r250 + 40.0, 0.0)),
    ]
    for name, what, axis, wall in cases:
        d = sdf(BY[name], [axis, wall])
        _assert(d[0] > 0.0 and d[1] < 0.0, f"{what}: open on its axis, solid at mid-wall",
                f"axis {d[0]:+.2f}, wall {d[1]:+.2f}")


def test_no_overlap():
    print("\nP4  Parts don't overlap")
    boxes = [_world_box(o) for o in OBJS]
    x0, x1 = min(b[0][0] for b in boxes), max(b[1][0] for b in boxes)
    y1, z1 = max(b[1][1] for b in boxes), max(b[1][2] for b in boxes)
    h = 3.0
    X, Y, Z = np.meshgrid(np.arange(x0, x1, h), np.arange(-2.0, y1, h), np.arange(-z1, z1, h), indexing="ij")
    P = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
    d = np.concatenate([np.stack([sdf(o, P[i:i + 500000]) for o in OBJS], axis=1)
                        for i in range(0, len(P), 500000)])
    both = (d < -1.0).sum(axis=1) > 1
    _assert(not both.any(), "no point is deep inside two parts",
            f"{int(both.sum())} points, e.g. {P[both][:1]}")


def test_checks():
    print("\nP5  Engineering checks")
    lines = G.checks()
    _assert(len(lines) == 6 and "Nozzle" in lines[-1], "five pipe sizes and the nozzle", f"{len(lines)} lines")


if __name__ == "__main__":
    test_custom_and_bounds()
    test_bores_and_walls()
    test_no_overlap()
    test_checks()
    print(f"\n{'All passed' if _failures == 0 else f'{_failures} failure(s)'}")
    sys.exit(1 if _failures else 0)
