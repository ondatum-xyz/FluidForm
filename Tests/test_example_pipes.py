#!/usr/bin/env python3
"""
test_example_pipes.py — Examples/Basic/example_pipes.py
=======================================================
Probes the pipes example's geometry at points whose answer follows from
its dimensions.

1  Pipe: solid in the wall at the mean radius, open in the bore; the tilted
   pipe's lowest rim is on the plate (y = 0), not under it or floating
2  Hollow Spline: the bore is open along the whole coil, including both
   ends (the inner curve runs past them), and the wall is solid all round
3  Branching Splines: the branch's centreline is solid (the union took),
   and so is the crotch where it leaves the trunk
4  Pipe network: one Pipe per edge and a joint sphere at each node with two
   or more edges (the tee and the elbow), none at the free ends; every
   segment's bore is open midway and its wall solid
5  Startup cost: building the objects takes a few seconds, not tens

Run:
    python Tests/run_tests.py example_pipes
    python Tests/test_example_pipes.py
"""

import math
import os
import sys
import time

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "Examples", "Basic"))

import taichi as ti

ti.init(arch=ti.cpu, offline_cache=False)

import numpy as np

import example_pipes as E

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


def ring(center, axis, r, n=24):
    """n points on a circle of radius r round `center`, normal to `axis`."""
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    u = np.cross(axis, [0.0, 1.0, 0.0] if abs(axis[1]) < 0.9 else [1.0, 0.0, 0.0])
    u /= np.linalg.norm(u)
    v = np.cross(axis, u)
    t = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)[:, None]
    return np.asarray(center, float) + r * (np.cos(t) * u + np.sin(t) * v)


t0 = time.perf_counter()
OBJS = E.build_pipe_objects()
BUILD_S = time.perf_counter() - t0
UPRIGHT, TILTED, COIL, TUBE, TRUNK = OBJS[:5]
SEGMENTS, JOINTS = OBJS[5:5 + len(E.EDGES)], OBJS[5 + len(E.EDGES):]


def test_1_pipes():
    c = [E.XS[0], E.H / 2, E.BACK]
    wall, bore = sdf(UPRIGHT, ring(c, [0, 1, 0], 4.0)), sdf(UPRIGHT, ring(c, [0, 1, 0], 3.0))
    _assert(wall.max() < 0 and bore.min() > 0, "1 upright Pipe: solid at the mean radius, open in the bore",
            f"wall max {wall.max():.2f}, bore min {bore.min():.2f}")
    # Lowest point of the tilted pipe's outer rim: centre - (H/2) cos45 - (r + t/2) sin45.
    s = math.sqrt(0.5)
    low_y = E.H / 2 + 0.7 - (E.H / 2) * s - 3.4 * s
    _assert(abs(low_y) < 0.25, "1 tilted Pipe's lowest rim is on the plate", f"y = {low_y:.2f}")
    xs = np.linspace(E.XS[1] - 10, E.XS[1] + 10, 401)
    floor = sdf(TILTED, np.column_stack([xs, np.full_like(xs, -0.3), np.full_like(xs, E.BACK)]))
    _assert(floor.min() > 0, "1 tilted Pipe doesn't go through the plate", f"min {floor.min():.2f}")


def test_2_hollow_spline():
    P = np.asarray(E.COIL_PATH, float)
    # The bore: every control point on the centreline, ends included, is open.
    bore = sdf(TUBE, P)
    _assert(bore.min() > 0, "2 hollow Spline: bore open at every control point",
            f"min {bore.min():.2f}")
    # The ends: just past each end, inside where a rounded outer cap would
    # be, it's open (the inner curve runs past the ends and cuts them off).
    caps = []
    for end, prev, r in ((P[0], P[1], E.COIL_R[0]), (P[-1], P[-2], E.COIL_R[-1])):
        d = (end - prev) / np.linalg.norm(end - prev)
        caps.append(end + d * (r - E.WALL / 2))
    cap = sdf(TUBE, caps)
    _assert(cap.min() > 0, "2 hollow Spline: both ends open, not capped", f"{cap.round(2)}")
    # The wall: a ring at the middle of the wall round each interior point.
    worst = -1e9
    for i in range(1, len(P) - 1):
        tangent = P[i + 1] - P[i - 1]
        worst = max(worst, sdf(TUBE, ring(P[i], tangent, E.COIL_R[i] - E.WALL / 2)).max())
    _assert(worst < 0, "2 hollow Spline: the wall is solid all round", f"max {worst:.2f}")


def test_3_branch():
    x, z = E.XS[1], E.FRONT
    mid_branch = sdf(TRUNK, [[x + 3.0, 8.5, z + 1.0]])[0]
    crotch = sdf(TRUNK, [[x + 0.9, 5.6, z + 0.2]])[0]
    _assert(mid_branch < 0, "3 the branch is part of the union", f"{mid_branch:.2f}")
    _assert(crotch < 0, "3 the crotch is filled (smooth union)", f"{crotch:.2f}")


def test_4_network():
    deg = [0] * len(E.NODES)
    for a, b in E.EDGES:
        deg[a] += 1
        deg[b] += 1
    joint_nodes = [i for i, d in enumerate(deg) if d >= 2]
    _assert(len(SEGMENTS) == len(E.EDGES) and len(JOINTS) == len(joint_nodes),
            "4 one Pipe per edge, one joint per node with two or more edges",
            f"{len(SEGMENTS)} pipes, {len(JOINTS)} joints")
    at_joints = [min(sdf(j, [E.NODES[i]])[0] for j in JOINTS) for i in joint_nodes]
    _assert(max(at_joints) < 0, "4 a solid joint sits on the tee and on the elbow")
    free = [i for i, d in enumerate(deg) if d == 1]
    clear = [min(sdf(j, [E.NODES[i]])[0] for j in JOINTS) for i in free]
    _assert(min(clear) > 0, "4 no joint on the free ends")
    bad = []
    for seg, (a, b) in zip(SEGMENTS, E.EDGES):
        pa, pb = np.asarray(E.NODES[a]), np.asarray(E.NODES[b])
        mid, axis = 0.5 * (pa + pb), pb - pa
        if sdf(seg, [mid])[0] <= 0 or sdf(seg, ring(mid, axis, 1.0 - 0.125)).max() >= 0:
            bad.append((a, b))
    _assert(not bad, "4 every segment: bore open midway, wall solid", str(bad))


def test_5_build_time():
    _assert(BUILD_S < 15.0, "5 building the objects takes seconds, not tens (was ~45 s)", f"{BUILD_S:.1f} s")


if __name__ == "__main__":
    print("=" * 60)
    print("Basic pipes example")
    print("=" * 60)
    test_1_pipes()
    test_2_hollow_spline()
    test_3_branch()
    test_4_network()
    test_5_build_time()
    print()
    if _failures:
        print(f"FAILED  {_failures} check(s)")
        sys.exit(1)
    print("All pipes example tests passed.")
    sys.exit(0)
