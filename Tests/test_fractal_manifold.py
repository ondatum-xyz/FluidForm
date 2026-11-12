#!/usr/bin/env python3
"""
test_fractal_manifold.py — FractalManifold and PlanarFractal (fluidform/fractal_manifold.py)
==========================================================================================
F1  Murray's law holds at every split: r_parent**n == sum(r_child**n)
F2  2**K tubes on a uniform grid at the reported pitch, and every
    inlet-to-tube path has the same length
F3  The folded SDF (O(levels)) equals a brute-force union of every capsule
    (O(branches)) with blending off: mirrored, unmirrored, 3 and 7 levels
F4  Blended, it stays within the blend band of the exact SDF, and stays
    1-Lipschitz (safe to sphere-trace)
F6  The SDF is positive everywhere outside the reported bounds
F7  min_clearance is the tube-to-tube gap on the default tree, and bad
    parameters raise

PlanarFractal:

P1  With blending off, the folded SDF equals a brute-force union of every
    segment (stem, 2**K - 2 branches, leaves), at 3 and 5 levels
P2  Leaves sit on a uniform pitch; every root-to-leaf path has the same
    length; Murray's law holds at each fork
P3  Blended, it only ever gets smaller than the sharp union (a fillet adds
    material) and by less than the blend allows, and stays 1-Lipschitz
P4  Too dense a tree (channels would collide) is refused

(F5 and E1-E7 tested the fractal heat exchanger example, which was removed.
The fractal mixer example has its own suite. P1-P4 were in the scramjet
example's suite, also removed.)

Run:
    python Tests/run_tests.py fractal_manifold
    python Tests/test_fractal_manifold.py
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

from fluidform.fractal_manifold import FractalManifold, FractalTreeSpec, PlanarFractal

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


_KERNELS = {}


def _eval_sdf(objs, pts) -> np.ndarray:
    """SDFs of `objs` at world points, shape (n, len(objs)). One kernel per
    object set, compiled once."""
    pts = np.ascontiguousarray(np.asarray(pts, np.float32).reshape(-1, 3))
    out = np.zeros((len(pts), len(objs)), np.float32)
    key = tuple(id(o) for o in objs)
    if key not in _KERNELS:
        @ti.kernel
        def run(p: ti.types.ndarray(dtype=ti.math.vec3, ndim=1),
                o: ti.types.ndarray(dtype=ti.f32, ndim=2)):
            for i in range(p.shape[0]):
                for j in ti.static(range(len(objs))):
                    o[i, j] = objs[j].SDF(p[i])

        _KERNELS[key] = (run, objs)  # keep objs alive so ids stay unique
    _KERNELS[key][0](pts, out)
    return out


def _brute(spec: FractalTreeSpec, P: np.ndarray) -> np.ndarray:
    """Union of every capsule, then the flat end faces, in float64."""
    d = np.full(len(P), np.inf)
    for s in spec.segments():
        a, b, r = s["a"], s["b"], s["r"]
        ab = b - a
        h = np.clip(np.einsum("ij,j->i", P - a, ab) / ab.dot(ab), 0.0, 1.0)
        d = np.minimum(d, np.linalg.norm(P - a - h[:, None] * ab, axis=1) - r)
    d = np.maximum(d, np.abs(P[:, 1]) - spec.end_y)
    if not spec.mirror:
        d = np.maximum(d, -P[:, 1])
    return d


def _box_samples(lo, hi, n, pad=0.0, seed=0):
    lo, hi = np.asarray(lo) - pad, np.asarray(hi) + pad
    return lo + (hi - lo) * np.random.default_rng(seed).random((n, 3))


# ---------------------------------------------------------------------------
# FractalManifold
# ---------------------------------------------------------------------------

def test_f1_murray():
    for n in (3.0, 2.0, 7.0 / 3.0):
        s = FractalTreeSpec(murray_exponent=n)
        chain = [s.stem_radius] + s.radii
        err = max(abs(p ** n - 2.0 * c ** n) / p ** n for p, c in zip(chain, chain[1:]))
        _assert(err < 1e-12, f"F1 Murray's law at every split (n = {n:.3g})", f"rel err {err:.2e}")


def test_f2_grid_and_paths():
    s = FractalTreeSpec()
    tubes = s.tube_positions()
    _assert(len(tubes) == 64 and len(np.unique(tubes.round(6), axis=0)) == 64,
            "F2 64 distinct tubes")
    px, pz = s.tube_pitch
    xs, zs = np.unique(tubes[:, 0].round(6)), np.unique(tubes[:, 1].round(6))
    _assert(len(xs) == 8 and len(zs) == 8 and np.allclose(np.diff(xs), px)
            and np.allclose(np.diff(zs), pz), "F2 tubes on a uniform 8 x 8 grid at the reported pitch",
            f"x {np.diff(xs)}, z {np.diff(zs)}")
    _assert(abs(2 * xs.max() - s.width) < 1e-9, "F2 tube grid spans `width` along X")

    # Path length to each leaf, walking the segment list from the root.
    segs = s.segments(collector=False)
    by_start = {}
    for g in segs:
        by_start.setdefault(tuple(g["a"].round(9)), []).append(g)
    lengths = []

    def walk(node, acc):
        kids = [g for g in by_start.get(tuple(node.round(9)), []) if g["level"] >= 0]
        if not kids:
            lengths.append(acc)
        for g in kids:
            if g["level"] == s.levels:
                lengths.append(acc)
            else:
                walk(g["b"], acc + np.linalg.norm(g["b"] - g["a"]))

    walk(np.array([0.0, s.root_y, 0.0]), 0.0)
    lengths = np.array(lengths)
    _assert(len(lengths) == 64 and np.ptp(lengths) < 1e-9,
            "F2 every inlet-to-tube path has the same length", f"spread {np.ptp(lengths):.2e}")


def test_f3_fold_exact():
    for kw in (dict(), dict(levels=3), dict(mirror=False), dict(levels=7, branch_angle_deg=60.0)):
        m = FractalManifold(blend=0.0, **kw)
        P = _box_samples(*m.spec.bounds(), 30000, pad=4.0, seed=1)
        # Also hug the channels, where the fold matters most.
        segs = m.spec.segments()
        rng = np.random.default_rng(2)
        idx = rng.integers(len(segs), size=20000)
        t = rng.random(20000)[:, None]
        near = np.array([segs[i]["a"] for i in idx]) * (1 - t) + np.array([segs[i]["b"] for i in idx]) * t
        near += rng.normal(scale=1.5, size=near.shape)
        P = np.vstack([P, near])
        got = _eval_sdf([m], P)[:, 0]
        err = np.abs(got - _brute(m.spec, P)).max()
        _assert(err < 1e-3, f"F3 folded SDF == brute-force union {kw or '(default)'}",
                f"max |err| {err:.2e} mm over {len(P)} points")


def test_f4_blended_bounded_and_lipschitz():
    m = FractalManifold()  # blend 0.6
    exact = FractalManifold(blend=0.0)
    P = _box_samples(*m.spec.bounds(), 40000, seed=3)
    d = _eval_sdf([m, exact], P)
    band = m.spec.blend * m.spec.stem_radius
    dev = np.abs(d[:, 0] - d[:, 1]).max()
    _assert(dev <= band, "F4 blended SDF within blend * r_stem of the exact one",
            f"max dev {dev:.3f} > {band:.3f}")
    rng = np.random.default_rng(4)
    A = P[:20000]
    B = A + rng.normal(size=A.shape) * 0.5
    dA, dB = _eval_sdf([m], A)[:, 0], _eval_sdf([m], B)[:, 0]
    ratio = (np.abs(dA - dB) / np.linalg.norm(A - B, axis=1)).max()
    _assert(ratio <= 1.01, "F4 blended SDF is 1-Lipschitz", f"max slope {ratio:.3f}")


def test_f6_outside_bounds():
    m = FractalManifold(center=ti.Vector([3.0, 50.0, -2.0]))
    lo, hi = np.array(m.bounds_min), np.array(m.bounds_max)
    c = np.array([3.0, 50.0, -2.0])
    P = _box_samples(lo + c, hi + c, 60000, pad=15.0, seed=5)
    outside = np.any((P < lo + c) | (P > hi + c), axis=1)
    d = _eval_sdf([m], P[outside])[:, 0]
    _assert(d.min() > 0.0, "F6 SDF positive outside the reported bounds", f"min {d.min():.3f}")


def test_f7_clearance_and_validation():
    s = FractalTreeSpec()
    gap = s.tube_pitch[1] - 2 * s.tube_radius
    _assert(abs(s.min_clearance() - gap) < 0.05,
            "F7 default clearance is the tube-to-tube gap", f"{s.min_clearance():.3f} vs {gap:.3f}")
    bad = 0
    for kw in (dict(levels=0), dict(branch_angle_deg=90.0), dict(width=-1.0), dict(murray_exponent=0.0)):
        try:
            FractalTreeSpec(**kw)
        except ValueError:
            bad += 1
    _assert(bad == 4, "F7 invalid parameters raise ValueError")
    try:
        FractalManifold(spec=s, levels=4)
        _assert(False, "F7 spec= and spec keywords together raise")
    except TypeError:
        _assert(True, "F7 spec= and spec keywords together raise")


# ---------------------------------------------------------------------------
# PlanarFractal
# ---------------------------------------------------------------------------

def _tree_sdf(tree, pts) -> np.ndarray:
    pts = np.ascontiguousarray(np.asarray(pts, np.float32).reshape(-1, 3))
    out = np.zeros(len(pts), np.float32)
    key = ("tree", id(tree))
    if key not in _KERNELS:
        @ti.kernel
        def run(p: ti.types.ndarray(dtype=ti.math.vec3, ndim=1), o: ti.types.ndarray(dtype=ti.f32, ndim=1)):
            for i in range(p.shape[0]):
                o[i] = tree.channel(p[i])
        _KERNELS[key] = (run, tree)
    _KERNELS[key][0](pts, out)
    return out


def _brute_planar(tree, P):
    """Union of every segment's capsule, in float64."""
    P = P.astype(np.float64)
    d = np.full(len(P), np.inf)
    for s in tree.segments():
        a, b, r = s["a"], s["b"], s["r"]
        ab = b - a
        h = np.clip(((P - a) @ ab) / ab.dot(ab), 0.0, 1.0)
        d = np.minimum(d, np.linalg.norm(P - a - h[:, None] * ab, axis=1) - r)
    return d


def test_p1_fold_exact():
    rng = np.random.default_rng(1)
    for K in (3, 5):
        t = PlanarFractal(levels=K, width=40.0, leaf_radius=0.5, leaf_length=15, stem_length=5, blend=0.0)
        P = np.column_stack([rng.uniform(-10, t.length + 6, 5000), rng.uniform(-24, 24, 5000),
                             rng.uniform(-5, 5, 5000)])
        err = float(np.abs(_tree_sdf(t, P) - _brute_planar(t, P)).max())
        _assert(err < 1e-4, f"P1 {K} levels: folded SDF == brute-force union", f"max err {err:.2e}")


def test_p2_pitch_paths_murray():
    t = PlanarFractal(levels=4, width=36.0, leaf_radius=0.8, leaf_length=10, stem_length=3)
    leaves = t.leaf_positions()
    pitch = np.diff(leaves)
    _assert(len(leaves) == 16 and np.allclose(pitch, t.pitch, atol=1e-9),
            "P2 16 leaves on a uniform pitch", f"{pitch.min():.4f}-{pitch.max():.4f} vs {t.pitch:.4f}")
    paths = set()
    for bits in range(16):
        node, length = np.zeros(2), 0.0
        for k in range(4):
            sgn = 1.0 if (bits >> k) & 1 else -1.0
            length += math.hypot(t.dx[k], t.dv[k])
            node = node + np.array([t.dx[k], sgn * t.dv[k]])
        paths.add(round(length + t.leaf_length + t.stem_length, 9))
    _assert(len(paths) == 1 and abs(paths.pop() - t.path_length()) < 1e-6, "P2 every root-to-leaf path is the same length")
    n = t.murray_exponent
    r = [t.trunk_radius] + list(t.radii)
    _assert(all(abs(r[k] ** n - 2.0 * r[k + 1] ** n) < 1e-9 for k in range(4)), "P2 Murray's law at every fork")


def test_p3_blend():
    rng = np.random.default_rng(2)
    t = PlanarFractal(levels=4, width=36.0, leaf_radius=0.8, leaf_length=20, stem_length=4, blend=0.5)
    P = np.column_stack([rng.uniform(-6, 50, 6000), rng.uniform(-20, 20, 6000), rng.uniform(-4, 4, 6000)])
    d = _tree_sdf(t, P).astype(np.float64)
    ref = _brute_planar(t, P)
    _assert((d - ref).max() < 1e-4, "P3 blending never adds distance", f"{(d - ref).max():.2e}")
    _assert((ref - d).max() < 0.5 * t.trunk_radius * 0.5 + 1e-6, "P3 blending stays within the fillet", f"{(ref - d).max():.3f}")
    # 1-Lipschitz: nearby points differ by no more than their distance.
    Q = P + rng.normal(0, 0.05, P.shape)
    dq = _tree_sdf(t, Q).astype(np.float64)
    ratio = np.abs(dq - d) / np.maximum(np.linalg.norm(Q - P, axis=1), 1e-9)
    _assert(ratio.max() < 1.02, "P3 blended SDF is 1-Lipschitz", f"{ratio.max():.3f}")


def test_p4_dense_refused():
    try:
        PlanarFractal(levels=6, width=20.0, leaf_radius=0.8)
        _assert(False, "P4 a too-dense tree is refused")
    except ValueError as e:
        _assert("collide" in str(e), "P4 a too-dense tree is refused", str(e)[:60])


if __name__ == "__main__":
    print("=" * 60)
    print("FractalManifold and PlanarFractal tests")
    print("=" * 60)
    test_f1_murray()
    test_f2_grid_and_paths()
    test_f3_fold_exact()
    test_f4_blended_bounded_and_lipschitz()
    test_f6_outside_bounds()
    test_f7_clearance_and_validation()
    test_p1_fold_exact()
    test_p2_pitch_paths_murray()
    test_p3_blend()
    test_p4_dense_refused()
    print()
    if _failures:
        print(f"FAILED  {len(_failures)} test(s):")
        for f in _failures:
            print(f"  - {f}")
        sys.exit(1)
    print("All FractalManifold and PlanarFractal tests passed.")
    sys.exit(0)
