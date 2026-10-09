#!/usr/bin/env python3
"""
test_issue142_radial_engine.py — Issue #142: nine-cylinder radial engine
==========================================================================
A new Advanced example: nine cylinders round a crankcase, each with a
graded gyroid cooling jacket (or fins, or one of each half), and copper
pipework snaking from every head back to a manifold ring. These probe the
geometry at points whose answer follows from the dimensions.

1  Nine cylinders: every barrel is solid on its axis, and the gaps between
   them are open
2  Lattice cooling is graded, denser at the head; fins alternate solid and
   open at the fin pitch; compare puts lattice on one half, fins on the other
3  Pipes: every intake and exhaust centreline is inside the pipe, keeps
   clear of the castings (no pipe through a cylinder) in all nine sectors,
   stays inside its +-15 degree sector, and the intake ends in the ring
4  A handful of objects, and the build volume holds the engine

Run:
    python Tests/run_tests.py issue142_radial_engine
    python Tests/test_issue142_radial_engine.py
"""

import math
import os
import sys

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "Examples", "Advanced"))

import taichi as ti

ti.init(arch=ti.cpu, offline_cache=False)

import numpy as np

import example_radial_engine as E

PASS = "\033[32mPASS\033[0m"
FAIL = "\033[31mFAIL\033[0m"
_failures = 0
CLEARANCE = 0.5      # mm between a pipe's surface and the castings


def _assert(cond, label, detail=""):
    global _failures
    if cond:
        print(f"  {PASS} {label}")
    else:
        _failures += 1
        print(f"  {FAIL} {label}  {detail}")


def sdf(obj, pts):
    pts = np.asarray(pts, dtype=np.float32).reshape(-1, 3)
    out = ti.ndarray(ti.f32, shape=pts.shape[0])
    inp = ti.ndarray(ti.math.vec3, shape=pts.shape[0])
    inp.from_numpy(pts)

    @ti.kernel
    def k(a: ti.types.ndarray(dtype=ti.math.vec3, ndim=1), b: ti.types.ndarray(dtype=ti.f32, ndim=1)):
        for i in range(a.shape[0]):
            b[i] = obj.SDF(a[i])

    k(inp, out)
    return out.to_numpy()


def world(local, sector):
    """Sector-local engine-frame point -> world (inverse of _engine + fold)."""
    a = 2.0 * math.pi * sector / E.N_CYL
    x, y, z = local
    ex, ez = x * math.cos(a) - z * math.sin(a), x * math.sin(a) + z * math.cos(a)
    return (ex, -ez, y)


OBJS = {m: dict((o.name, o) for o in E.build_radial_engine(m)[0]) for m in ("lattice", "fins", "compare")}
CAST = {m: OBJS[m]["Castings"] for m in OBJS}
PIPES = OBJS["lattice"]["Pipework"]


def test_cylinders():
    print("\n1  Nine cylinders")
    mid = 0.5 * (E.BARREL_X[0] + E.BARREL_X[1])
    on_axis = [world((mid, 0.0, 0.0), k) for k in range(E.N_CYL)]
    head = [world((0.5 * (E.HEAD_X[0] + E.HEAD_X[1]), 0.0, 0.0), k) for k in range(E.N_CYL)]
    between = [world((E.HEAD_X[0], 0.0, E.HEAD_X[0] * math.tan(math.radians(E.SECTOR_DEG / 2))), k)
               for k in range(E.N_CYL)]
    d = sdf(CAST["lattice"], on_axis + head + between).reshape(3, -1)
    _assert(np.all(d[0] < 0.0), "every barrel solid on its axis", f"{d[0].max():.3f}")
    _assert(np.all(d[1] < 0.0), "every head solid", f"{d[1].max():.3f}")
    _assert(np.all(d[2] > 0.0), "open between neighbouring heads", f"{d[2].min():.3f}")


def _band_points(x, n=600, sector=0):
    r = 0.5 * (E.BARREL_R + min(E.JACKET_R, x * math.tan(math.radians(E.SECTOR_DEG / 2)) - 1.5))
    pts = []
    for i in range(n):
        a = 2 * math.pi * i / n
        for dx in (-0.9, 0.0, 0.9):
            pts.append(world((x + dx, r * math.cos(a), r * math.sin(a)), sector))
    return pts


def test_cooling():
    print("\n2  Lattice graded, fins pitched, compare split")
    near_head = float(np.mean(sdf(CAST["lattice"], _band_points(E.JACKET_X[1] - 4.0)) < 0))
    near_case = float(np.mean(sdf(CAST["lattice"], _band_points(E.JACKET_X[0] + 5.0)) < 0))
    _assert(0.2 < near_head < 0.95 and 0.05 < near_case < near_head,
            "lattice part solid, denser at the head", f"head {near_head:.2f}, case {near_case:.2f}")

    r = E.BARREL_R + 3.0
    xs = np.linspace(E.JACKET_X[0] + 10.0, E.JACKET_X[1] - 4.0, 400)
    d = sdf(CAST["fins"], [world((x, r, 0.0), 0) for x in xs])
    solid = d < 0.0
    flips = int(np.sum(solid[1:] != solid[:-1]))
    expect = 2 * (xs[-1] - xs[0]) / E.FIN_PITCH
    _assert(abs(flips - expect) <= 3, "fins alternate at the fin pitch", f"{flips} flips, expected ~{expect:.0f}")

    pts = _band_points(70.0, 200, 1) + _band_points(70.0, 200, 7)
    c = sdf(CAST["compare"], pts).reshape(2, -1)
    lat = sdf(CAST["lattice"], pts).reshape(2, -1)
    fin = sdf(CAST["fins"], pts).reshape(2, -1)
    _assert(np.allclose(c[0], lat[0], atol=1e-4) and np.allclose(c[1], fin[1], atol=1e-4),
            "compare: lattice on sector 1, fins on sector 7")


def test_pipes():
    print("\n3  Pipes snake clear of the cylinders")
    paths = {"intake": E.intake_path(), "exhaust": E.exhaust_path()}
    for name, path in paths.items():
        dense = []
        for a, b in zip(path, path[1:]):
            for t in np.linspace(0.0, 1.0, 6, endpoint=False):
                dense.append(tuple(a[i] + t * (b[i] - a[i]) for i in range(3)))
        pts = [world(p, k) for k in range(E.N_CYL) for p in dense]
        dp = sdf(PIPES, pts)
        _assert(np.all(dp < 0.0), f"{name}: centreline inside the pipe", f"{dp.max():.3f}")
        # The pipe's first PORT_LEN mm leave the head port, a joint by design;
        # everything past that must clear the castings.
        PORT_LEN = 5.0
        body = [world(p, k) for k in range(E.N_CYL) for p in dense if math.dist(p, path[0]) > PORT_LEN]
        dc = sdf(CAST["lattice"], body)
        df = sdf(CAST["fins"], body)
        worst = float(min(dc.min(), df.min()))
        _assert(worst > E.PIPE_R + CLEARANCE, f"{name}: clear of the castings in all {E.N_CYL} sectors",
                f"closest {worst:.2f} mm (needs > {E.PIPE_R + CLEARANCE:.1f})")
        ang = max(abs(math.degrees(math.atan2(p[2], p[0]))) for p in path)
        _assert(ang <= E.PIPE_MAX_DEG + 0.5, f"{name}: stays within its sector", f"{ang:.1f} deg")
    end = paths["intake"][-1]
    r_end = math.hypot(end[0], end[2])
    _assert(math.hypot(r_end - E.RING_R, end[1] - E.RING_Y) < E.RING_TUBE, "intake ends inside the ring")


def test_assembly():
    print("\n4  Assembly")
    objs, bv = E.build_radial_engine()
    _assert(len(objs) <= 6, "a handful of objects", f"{len(objs)}")
    c = np.array(bv.center_val, dtype=float)
    h = 0.5 * np.array(bv.size_val, dtype=float)
    tips = [world((E.HEAD_X[1], 0.0, 0.0), k) for k in range(E.N_CYL)]
    inside = all(np.all(np.abs(np.array(t) - c) <= h) for t in tips)
    _assert(inside, "build volume holds every head")


if __name__ == "__main__":
    test_cylinders()
    test_cooling()
    test_pipes()
    test_assembly()
    print(f"\n{'All passed' if _failures == 0 else f'{_failures} failure(s)'}")
    sys.exit(1 if _failures else 0)
