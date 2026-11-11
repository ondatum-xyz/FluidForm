#!/usr/bin/env python3
"""
test_polyhedron_revolution.py — Polyhedron hull and RevolutionSolid padding
===========================================================================
H1  A cube's hull is six planes and its SDF is right (centre -1, face +1,
    corner direction); an octahedron gives eight planes with inradius 1/sqrt(3)
H2  Interior points and duplicate points don't change the hull
H3  Fewer than four points, or all coplanar, give no planes (no solid)
R1  RevolutionSolid's SDF never overestimates the true distance, inside the
    grid or outside it (the field outside is box distance + the grid padding)
R2  A ray marched with the SDF doesn't tunnel through the solid

Run:
    python Tests/run_tests.py polyhedron_revolution
    python Tests/test_polyhedron_revolution.py
"""

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import taichi as ti

from fluidform import primitives as P
from fluidform._runtime import ensure_init

ensure_init()

PASS = "\033[32mPASS\033[0m"
FAIL = "\033[31mFAIL\033[0m"
_failures: list[str] = []


def _assert(cond, name, detail=""):
    if cond:
        print(f"  {PASS}  {name}")
    else:
        msg = name + (f": {detail}" if detail else "")
        print(f"  {FAIL}  {msg}")
        _failures.append(msg)


def sampler(obj, n):
    """A function evaluating obj.SDF at n points. Fields and kernel are made
    once: each new field adds a Taichi SNode tree, and a process is capped at 512."""
    src = ti.Vector.field(3, ti.f32, shape=n)
    out = ti.field(ti.f32, shape=n)

    @ti.kernel
    def k():
        for i in range(n):
            out[i] = obj.SDF(src[i])

    def sample(pts):
        src.from_numpy(np.asarray(pts, dtype=np.float32))
        k()
        return out.to_numpy().astype(np.float64)

    return sample


def sdf_at(obj, pts):
    return sampler(obj, len(pts))(pts)


CUBE = [(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
OCTA = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]


def test_h1_hull():
    c = P.Polyhedron(CUBE, grid_res=64)
    _assert(c.num_planes == 6, "cube hull has six planes", f"{c.num_planes}")
    d = sdf_at(c, [(0, 0, 0), (2, 0, 0), (0, 0, 3), (0.5, 0.5, 0.5), (3, 3, 0)])
    _assert(abs(d[0] + 1.0) < 5e-2, "cube SDF at the centre is -1", f"{d[0]:.4f}")
    _assert(abs(d[1] - 1.0) < 1e-3 and abs(d[2] - 2.0) < 1e-3, "cube SDF past a face", f"{d[1]:.4f} {d[2]:.4f}")
    _assert(abs(d[3] + 0.5) < 5e-2, "cube SDF inside", f"{d[3]:.4f}")
    _assert(d[4] > 1.9, "cube SDF past an edge is positive", f"{d[4]:.4f}")
    o = P.Polyhedron(OCTA, grid_res=64)
    _assert(o.num_planes == 8, "octahedron hull has eight planes", f"{o.num_planes}")
    d0 = sdf_at(o, [(0, 0, 0)])[0]
    _assert(abs(d0 + 1 / math.sqrt(3)) < 8e-2, "octahedron SDF at the centre is -1/sqrt(3)", f"{d0:.4f}")


def test_h2_interior_points():
    base = P.Polyhedron(CUBE, grid_res=16)
    more = P.Polyhedron(CUBE + [(0, 0, 0), (0.3, -0.2, 0.5), (1, 1, 1)], grid_res=16)
    _assert(more.num_planes == base.num_planes, "interior and duplicate points add no planes",
            f"{more.num_planes} vs {base.num_planes}")


def test_h3_degenerate():
    for name, pts in (("three points", CUBE[:3]), ("coplanar", [(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0), (2, 2, 0)])):
        _assert(P.Polyhedron(pts, grid_res=8).num_planes == 0, f"{name}: no planes")


PROFILE = [(0.3, -1.0), (1.0, -0.5), (1.0, 0.5), (0.3, 1.0)]


def _truth(pts):
    rs = np.array([p[0] for p in PROFILE])
    zs = np.array([p[1] for p in PROFILE])
    return np.array([P._poly2d_sdf(math.hypot(x, z), y, rs, zs) for x, y, z in pts])


def test_r1_lower_bound():
    s = P.RevolutionSolid(PROFILE, grid_res=24)
    rng = np.random.default_rng(3)
    pts = rng.uniform(-4, 4, (3000, 3))
    d, t = sdf_at(s, pts), _truth(pts)
    _assert(float((d - t).max()) < 0.05, "SDF never exceeds the true distance (field-wide)",
            f"max over {float((d - t).max()):.3f}")
    far = np.array([(5.0, 0.0, 0.0), (0.0, 6.0, 0.0), (3.0, 3.0, 3.0)])
    _assert(bool((sdf_at(s, far) <= _truth(far) + 1e-3).all()), "outside the grid it is a lower bound")


def test_r2_no_tunnelling():
    s = P.RevolutionSolid(PROFILE, grid_res=24)
    rng = np.random.default_rng(5)
    n = 200
    o = rng.uniform(-1, 1, (n, 3)) * np.array([0.6, 0.6, 0.0]) + np.array([0.0, 0.0, -8.0])
    sample = sampler(s, n)
    t = np.zeros(n)
    hit = np.zeros(n, bool)
    live = np.ones(n, bool)
    for _ in range(200):  # all rays march together; a ray stops when it hits or passes t = 16
        d = sample(o + np.array([0.0, 0.0, 1.0]) * t[:, None])
        hit |= live & (d < 0.01)
        live &= ~hit & (t <= 16)
        t = np.where(live, t + d, t)
        if not live.any():
            break
    miss = int((~hit).sum())
    _assert(miss == 0, "sphere-traced rays through the solid all hit it", f"{miss}/200 missed")


if __name__ == "__main__":
    print("=" * 60)
    print("Polyhedron hull / RevolutionSolid padding")
    print("=" * 60)
    test_h1_hull()
    test_h2_interior_points()
    test_h3_degenerate()
    test_r1_lower_bound()
    test_r2_no_tunnelling()
    print()
    if _failures:
        print(f"FAILED  {len(_failures)} test(s):")
        for f in _failures:
            print(f"  - {f}")
        sys.exit(1)
    print("All Polyhedron / RevolutionSolid tests passed.")
    sys.exit(0)
