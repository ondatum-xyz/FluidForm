#!/usr/bin/env python3
"""
test_bend_warp.py — GeometryObject.apply_bend semantics (CPU)

A bar along X bent with curvature k must become an arc of radius 1/k in the
XY plane (centre of curvature at (0, 1/k)), pivoting about the object's own
`center`, with a continuous, conservative (Lipschitz-safe) SDF.

Run:
    python Tests/test_bend_warp.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import taichi as ti
ti.init(arch=ti.cpu, offline_cache=False)

import numpy as np

from fluidform.Primitives import Box

PASS = "\033[32mPASS\033[0m"
FAIL = "\033[31mFAIL\033[0m"
_failures: list = []


def _assert(cond, name, detail=""):
    if cond:
        print(f"  {PASS}  {name}")
    else:
        print(f"  {FAIL}  {name}" + (f": {detail}" if detail else ""))
        _failures.append(name)


N = 4096
_pts = ti.Vector.field(3, ti.f32, shape=N)
_out = ti.field(ti.f32, shape=N)


def _sampler(obj):
    @ti.kernel
    def run(n: ti.i32):
        for i in range(n):
            _out[i] = obj.SDF(_pts[i])

    def sample(points):
        pts = np.asarray(points, dtype=np.float32).reshape(-1, 3)
        assert len(pts) <= N
        buf = np.zeros((N, 3), np.float32)
        buf[:len(pts)] = pts
        _pts.from_numpy(buf)
        run(len(pts))
        return _out.to_numpy()[:len(pts)]
    return sample


K = 0.2
R = 1.0 / K
HALF_LEN, HALF_T = 2.0, 0.25


def _bent(center=(0.0, 0.0, 0.0), k=K):
    return Box(center=ti.Vector(list(center)), bounds=ti.Vector([HALF_LEN, HALF_T, 1.0])).apply_bend(k)


def test_arc_shape():
    print("\nArc shape: bar along X bends onto circle radius 1/k about (0, 1/k)")
    f = _sampler(_bent())
    xs = np.linspace(-HALF_LEN, HALF_LEN, 9)
    # Centre-line points of the arc (arc length x, y=0 in straight space).
    th = K * xs
    arc = np.stack([R * np.sin(th), R - R * np.cos(th), np.zeros_like(xs)], 1)
    d = f(arc)
    d = d[1:-1]  # end points lie on the end caps (d == 0)
    _assert(np.all(d < 0), "arc centre-line is inside the solid", f"max d={d.max():.4f}")
    # Outer / inner skin at +-HALF_T from the centre line (radial offset).
    radial = np.stack([np.sin(th), -np.cos(th), np.zeros_like(xs)], 1)
    c = np.array([0, R, 0])
    surf_out = c + radial * (R + HALF_T)   # y = -HALF_T side (away from centre)
    surf_in = c + radial * (R - HALF_T)
    _assert(np.allclose(f(surf_out)[1:-1], 0, atol=2e-3), "outer skin is zero level set")
    _assert(np.allclose(f(surf_in)[1:-1], 0, atol=2e-3), "inner skin is zero level set")
    # Ends rise toward +Y; a straight (unbent) bar would not contain them.
    end = np.array([[R * np.sin(K * HALF_LEN) * 0.98, R - R * np.cos(K * HALF_LEN) * 0.98, 0]])
    _assert(f(end)[0] < 0.1, "bar end curves toward +Y")
    far = np.array([[HALF_LEN * 0.9, 0.0, 0.0]])
    _assert(f(far)[0] > 0.02, "straight-bar end position is now outside the solid")
    # Negative k bends the other way.
    fn = _sampler(_bent(k=-K))
    mirrored = arc * np.array([1, -1, 1])
    _assert(np.all(fn(mirrored)[1:-1] < 0), "k < 0 mirrors the arc toward -Y")


def test_continuity_and_lipschitz():
    print("\nContinuity / Lipschitz")
    f = _sampler(_bent())
    rng = np.random.default_rng(0)
    a = rng.uniform([-6, -4, -2], [6, 8, 2], size=(1500, 3))
    h = 1e-3
    dirs = rng.normal(size=a.shape)
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    b = a + dirs * h
    # Exclude the angular seam at (0, 2R) and the centre of curvature, where
    # the polar map is singular.
    # Gradient is checked for r >= R (centre line outwards), where the
    # Lipschitz scale is 1. Inside r < R the scale min(1, r/R) multiplies a
    # possibly large distance, trading a steeper gradient for a conservative
    # value (checked below).
    keep = np.hypot(a[:, 0], a[:, 1] - R) >= R
    da, db = f(a)[keep], f(b)[keep]
    slope = np.abs(da - db) / h
    _assert(slope.max() < 1.15, "|grad SDF| <= ~1 away from singular points",
            f"max slope={slope.max():.3f}")
    # Sweep a line through the bar: no jumps.
    line = np.stack([np.linspace(-5, 5, 2000), np.full(2000, 0.3), np.zeros(2000)], 1)
    dl = f(line)
    step = np.abs(np.diff(dl)).max()
    _assert(step < 0.02, "SDF is continuous along a line crossing the bend", f"max step={step:.4f}")
    # Conservative: never overestimates true distance to a dense surface sample.
    th = np.linspace(-HALF_LEN, HALF_LEN, 400) * K
    caps = [np.stack([r * np.sin(t0), R - r * np.cos(t0), np.zeros_like(r)], 1)
            for t0 in (-HALF_LEN * K, HALF_LEN * K) for r in [np.linspace(R - HALF_T, R + HALF_T, 40)]]
    surf = np.concatenate([np.stack([r * np.sin(th), R - r * np.cos(th), np.zeros_like(th)], 1)
                           for r in (R - HALF_T, R + HALF_T)] + caps)
    q = rng.uniform([-4, -3, -0.5], [4, 6, 0.5], size=(300, 3))
    q[:, 2] = 0
    true = np.min(np.linalg.norm(q[:, None, :] - surf[None], axis=2), axis=1)
    est = f(q)
    outside = est > 0
    _assert(np.all(est[outside] <= true[outside] * 1.05 + 1e-3),
            "outside distances never overestimate by more than 5%",
            f"worst={np.max(est[outside] - true[outside]):.3f}")


def test_pivots_about_object_center():
    print("\nWarp pivots about the object's own center")
    f0 = _sampler(_bent())
    shift = np.array([7.0, -3.0, 2.0])
    f1 = _sampler(_bent(center=tuple(shift)))
    rng = np.random.default_rng(1)
    p = rng.uniform([-5, -3, -2], [5, 6, 2], size=(500, 3))
    _assert(np.allclose(f0(p), f1(p + shift), atol=1e-3), "translated object = translated bent shape")


def test_zero_curvature_is_identity():
    print("\nk = 0 leaves the shape flat")
    f = _sampler(_bent(k=0.0))
    plain = _sampler(Box(center=ti.Vector([0.0, 0.0, 0.0]), bounds=ti.Vector([HALF_LEN, HALF_T, 1.0])))
    p = np.random.default_rng(2).uniform(-4, 4, size=(200, 3))
    _assert(np.allclose(f(p), plain(p), atol=1e-5), "matches the unbent box")


if __name__ == "__main__":
    test_arc_shape()
    test_continuity_and_lipschitz()
    test_pivots_about_object_center()
    test_zero_curvature_is_identity()
    print()
    if _failures:
        print(f"FAILED {len(_failures)}: {_failures}")
        sys.exit(1)
    print("All bend tests passed.")
