"""
Tests/test_sdf_ir.py
====================
SDF IR prototype (phase 1, Docs/SDF_IR.md).

  I1  structural_key ignores PARAM values, sees node types and STATIC fields
  I0  closed-form NumPy formulas (sphere, rotated box, gyroids, written out
      here as the old hand-written Taichi SDFs had them) match the objects
  I2  the GeometryObject API's evaluate (its to_ir() on NumPy) matches the
      hand-built tree's NumPy reference
  I5  bounds() contains every point with SDF <= 0, incl. twist & smooth blends
  I6  lipschitz() bounds the finite-difference gradient inside bounds()

Run standalone:
    python Tests/test_sdf_ir.py
"""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import fluidform as ff
from fluidform import ir
from fluidform.ir import analysis, numpy_eval

RNG = np.random.default_rng(1234)
N = 20_000
QUAT = (0.0, math.sin(0.35), 0.0, math.cos(0.35))     # 40 deg about Y
QUAT2 = (math.sin(0.2), 0.0, math.sin(0.1), 1.0)
QUAT2 = tuple(np.asarray(QUAT2) / np.linalg.norm(QUAT2))
C = (0.5, -0.25, 0.75)


def _v(t):
    return ff.Vec(list(t))


# --- Each case: (name, IR tree, factory building the same shape with the
# --- existing GeometryObject API, sample half-width) -----------------------

def _existing_box_gyroid_twist():
    b = ff.Box(center=_v(C), bounds=_v((2.0, 3.0, 1.5)))
    g = ff.Gyroid(period=1.7, thickness=0.25, center=_v(C))
    b.intersection(g, k=0.15)
    return b.apply_twist(0.4, axis=1)


CASES = [
    ("sphere", ir.Sphere(1.3).at(C),
     lambda: ff.Sphere(center=_v(C), radius=1.3), 3.0),
    ("rotated box", ir.Box((1.0, 2.0, 0.5)).at(C, QUAT2),
     lambda: ff.Box(center=_v(C), bounds=_v((1.0, 2.0, 0.5)), orientation=_v(QUAT2)), 3.0),
    ("gyroid skeletal", ir.Gyroid(2.0, 0.3).at(C, QUAT),
     lambda: ff.Gyroid(period=2.0, thickness=0.3, center=_v(C), orientation=_v(QUAT)), 4.0),
    ("gyroid sheet inverted", ir.Gyroid(2.0, -0.2, sheet=True, invert=True).at(C),
     lambda: ff.Gyroid(period=2.0, thickness=-0.2, center=_v(C), lattice_type="sheet",
                       invert=True), 4.0),
    ("hard union", ir.Sphere(1.0).at(C).union(ir.Box((0.8, 0.8, 0.8)).at((1.2, 0, 0))),
     lambda: ff.Sphere(center=_v(C), radius=1.0).union(
         ff.Box(center=_v((1.2, 0, 0)), bounds=_v((0.8, 0.8, 0.8))), k=0.0), 3.0),
    ("smooth subtract", ir.Box((1.5, 1.5, 1.5)).at(C).subtract(ir.Sphere(1.2).at(C), k=0.3),
     lambda: ff.Box(center=_v(C), bounds=_v((1.5, 1.5, 1.5))).subtraction(
         ff.Sphere(center=_v(C), radius=1.2), k=0.3), 3.0),
    ("smooth intersect", ir.Sphere(1.8).at(C).intersect(ir.Gyroid(1.5, 0.3).at(C), k=0.2),
     lambda: ff.Sphere(center=_v(C), radius=1.8).intersection(
         ff.Gyroid(period=1.5, thickness=0.3, center=_v(C)), k=0.2), 3.0),
    ("twisted box (x)", ir.Box((2.0, 0.4, 0.6)).at(C).twist(0.8, axis=0, pivot=C),
     lambda: ff.Box(center=_v(C), bounds=_v((2.0, 0.4, 0.6))).apply_twist(0.8, axis=0), 3.0),
    ("twisted box∩gyroid", ir.Box((2.0, 3.0, 1.5)).at(C)
        .intersect(ir.Gyroid(1.7, 0.25).at(C), k=0.15).twist(0.4, axis=1, pivot=C),
     _existing_box_gyroid_twist, 4.0),
]

_results = []


def check(name, ok, detail=""):
    _results.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def _points(half, n=N, center=C):
    return RNG.uniform(-half, half, (n, 3)) + np.asarray(center)


# f32 vs f64: a few ulps of the largest |SDF| in the sample.
def _tol(ref):
    return 2e-6 * max(1.0, float(np.abs(ref).max())) * 8


def _local(pts, center=C, quat=(0.0, 0.0, 0.0, 1.0)):
    """World -> local: inverse-translate then inverse-rotate (quat is x, y, z, w)."""
    x, y, z, w = quat
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    return (pts - np.asarray(center)) @ R          # R^T (p - c), row-wise


def _box(q, b):
    d = np.abs(q) - np.asarray(b)
    return np.linalg.norm(np.maximum(d, 0.0), axis=1) + np.minimum(d.max(axis=1), 0.0)


def _gyroid(q, period, thickness, sheet=False, invert=False):
    freq = 2.0 * math.pi / period
    s = q * freq
    val = (np.sin(s[:, 0]) * np.cos(s[:, 1]) + np.sin(s[:, 1]) * np.cos(s[:, 2])
           + np.sin(s[:, 2]) * np.cos(s[:, 0]))
    if invert:
        val = -val
    d = val - thickness if sheet else np.abs(val) - thickness
    return 0.5 * d / freq


CLOSED = {
    "sphere": lambda p: np.linalg.norm(_local(p), axis=1) - 1.3,
    "rotated box": lambda p: _box(_local(p, quat=QUAT2), (1.0, 2.0, 0.5)),
    "gyroid skeletal": lambda p: _gyroid(_local(p, quat=QUAT), 2.0, 0.3),
    "gyroid sheet inverted": lambda p: _gyroid(_local(p), 2.0, -0.2, sheet=True, invert=True),
}


def test_closed_form():
    print("I0 closed-form formulas vs the objects")
    for name, tree, existing, half in CASES:
        if name not in CLOSED:
            continue
        pts = _points(half)
        want = CLOSED[name](pts)
        e_np = float(np.abs(existing().evaluate(pts) - want).max())
        check(f"I0 {name}: the object == closed form", e_np < 1e-9, f"max err {e_np:.1e}")


def test_structural_key():
    print("I1 structural key")
    a = ir.Sphere(1.0).at((0, 0, 0)).twist(0.1)
    b = ir.Sphere(2.0).at((1, 2, 3)).twist(0.9, pivot=(1, 1, 1))
    check("values ignored", ir.structural_key(a) == ir.structural_key(b))
    check("STATIC axis seen",
          ir.structural_key(a) != ir.structural_key(ir.Sphere(1.0).at((0, 0, 0)).twist(0.1, axis=2)))
    check("STATIC sheet seen",
          ir.structural_key(ir.Gyroid(1, .1)) != ir.structural_key(ir.Gyroid(1, .1, sheet=True)))
    check("node type seen",
          ir.structural_key(ir.Sphere(1).union(ir.Sphere(1)))
          != ir.structural_key(ir.Sphere(1).intersect(ir.Sphere(1))))
    check("param order = slot order",
          ir.param_values(ir.Sphere(5.0).at((1, 2, 3)))
          == [1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0, 5.0])


def test_backends_agree():
    print("I2 the object API vs the hand-built tree's NumPy reference")
    for name, tree, existing, half in CASES:
        pts = _points(half)
        ref = numpy_eval.evaluate(tree, pts)
        old = existing().evaluate(pts)
        e_old = float(np.abs(old - ref).max())
        check(f"I2 {name}: object evaluate == NumPy", e_old <= _tol(ref), f"max err {e_old:.2e}")


def test_bounds():
    print("I5 bounds")
    trees = [(name, tree, half) for name, tree, _, half in CASES]
    trees += [
        # Coincident operands: the blend inflates the sphere by exactly k/4.
        ("smooth union grows by k/4", ir.Sphere(1.0).union(ir.Sphere(1.0), k=1.6), 2.0),
        ("smooth union of flush boxes", ir.Box((1, 1, 1)).at((-1, 0, 0))
         .union(ir.Box((1, 1, 1)).at((1, 0, 0)), k=1.0), 3.0),
        ("union of an intersection",
         ir.Box((2, 0.3, 0.3)).intersect(ir.Box((0.3, 2, 0.3)), k=0.5)
         .union(ir.Sphere(0.4).at((1, 1, 0)), k=0.8), 3.0),
        ("rotated twisted box", ir.Box((0.5, 2.0, 1.2)).at((1, 0, 0), QUAT2)
         .twist(1.1, axis=1, pivot=(0.3, 0, 0)), 4.0),
        # apply_shear pivots about the object's centre; bounds() once mapped
        # the box back through S^-1 without the pivot, so its box missed an
        # off-origin sheared solid entirely.
        ("sheared box, pivot off the origin", ir.Box((1.0, 0.6, 0.5)).at((2, -1.5, 0.5))
         .shear((0.6, 0, 0, 0, -0.4, 0), pivot=(2, -1.5, 0.5)), 5.0),
    ]
    for name, tree, half in trees:
        b = analysis.bounds(tree)
        if b is None:
            check(f"{name}: unbounded (a bare lattice)", isinstance(tree.child, ir.Gyroid))
            continue
        lo, hi = b
        pts = np.concatenate([_points(half, 200_000), RNG.uniform(lo - 0.5, hi + 0.5, (200_000, 3))])
        d = numpy_eval.evaluate(tree, pts)
        solid = pts[d <= 0]
        escaped = int(((solid < lo - 1e-9) | (solid > hi + 1e-9)).any(axis=1).sum())
        check(f"{name}: solid inside bounds", escaped == 0 and len(solid) > 0,
              f"{len(solid)} solid samples, {escaped} outside")


def _grad_norm(tree, pts, h=1e-5):
    g = np.empty((len(pts), 3))
    for i in range(3):
        e = np.zeros(3)
        e[i] = h
        g[:, i] = (numpy_eval.evaluate(tree, pts + e) - numpy_eval.evaluate(tree, pts - e)) / (2 * h)
    return np.linalg.norm(g, axis=1)


def test_lipschitz():
    print("I6 Lipschitz bound")
    for name, tree, _, half in CASES:
        b = analysis.bounds(tree)
        lo, hi = b if b is not None else (np.asarray(C) - half, np.asarray(C) + half)
        pts = RNG.uniform(lo, hi, (50_000, 3))
        L = analysis.lipschitz(tree)
        g = float(_grad_norm(tree, pts).max())
        check(f"{name}: max|grad| {g:.3f} <= L {L:.3f}", g <= L * (1 + 1e-4))
    # A query region larger than the solid: the twist is charged for the
    # region's radius (what the renderer's step guard relies on).
    for name, tree in [("twisted box∩gyroid", CASES[-1][1]),
                       ("sheared box", ir.Box((1.0, 0.5, 0.5)).shear((0.9, 0, 0, 0, -0.4, 0)))]:
        lo, hi = analysis.bounds(tree)
        region = (lo - 1.0, hi + 1.0)
        pts = RNG.uniform(*region, (50_000, 3))
        L = analysis.lipschitz(tree, region)
        g = float(_grad_norm(tree, pts).max())
        check(f"{name}, region +1: max|grad| {g:.3f} <= L {L:.3f}", g <= L * (1 + 1e-4))
    # The finding that motivates the metadata: a twist overestimates distance.
    tree = ir.Box((2.0, 0.4, 0.6)).twist(0.8, axis=0)
    g = float(_grad_norm(tree, RNG.uniform(*analysis.bounds(tree), (50_000, 3))).max())
    check(f"twist overestimates distance: max|grad| {g:.3f} > 1", g > 1.05)


if __name__ == "__main__":
    test_closed_form()
    test_structural_key()
    test_backends_agree()
    test_bounds()
    test_lipschitz()
    failed = _results.count(False)
    print(f"\n{len(_results) - failed}/{len(_results)} checks passed")
    sys.exit(1 if failed else 0)
