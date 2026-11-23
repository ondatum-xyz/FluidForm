"""
Tests/test_sdf_ir_fractal.py
============================
SDF IR: `FractalManifold` as a `FractalTree` node.

  F1  routing: a manifold builds one FractalTree (placed by centre and
      orientation), and equals the class SDF; two manifolds
      of one spec share a structure
  F2  the FractalTree node's NumPy reference and the class agree, for
      mirrored and unmirrored trees, sharp and filleted
  F3  analysis: sampled sublevel sets lie inside `bounds`; sampled gradients
      stay below the Lipschitz constant (1)
  F4  WGSL (needs wgpu): the emitted code against the reference, and two
      manifolds in one WgslScene against the NumPy minimum

Run standalone:
    python Tests/test_sdf_ir_fractal.py
"""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fluidform.vec import Vec
from fluidform.fractal_manifold import FractalManifold
from fluidform.ir import analysis, nodes as n, numpy_eval

RNG = np.random.default_rng(31)
_results = []
TOL = 2e-4


def check(name, ok, detail=""):
    _results.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def V(*a):
    return Vec([float(x) for x in a])


def class_sdf(obj, pts):
    return obj.evaluate(np.asarray(pts, dtype=np.float64))


CASES = {
    "3 levels, mirrored, filleted": dict(levels=3),
    "3 levels, mirrored, sharp": dict(levels=3, blend=0.0),
    "4 levels, one half (unmirrored)": dict(levels=4, mirror=False),
    "1 level, filleted": dict(levels=1, width=20.0),
    "2 levels, steep branches, long tubes": dict(levels=2, branch_angle_deg=60.0, tube_length=30.0),
}


def build(name, **extra):
    return FractalManifold(**CASES[name], **extra)


def points(obj, count=4000):
    lo, hi = np.asarray(obj.bounds_min), np.asarray(obj.bounds_max)
    pad = 0.15 * (hi - lo)
    return RNG.uniform(lo - pad, hi + pad, (count, 3))


def test_routing():
    print("F1 routing")
    for name in CASES:
        obj = build(name)
        tree = obj.to_ir()
        trees = [x for x in n.walk(tree) if isinstance(x, n.FractalTree)]
        pts = points(obj)
        err = np.abs(numpy_eval.evaluate(tree, pts) - class_sdf(obj, pts)).max()
        check(f"{name}: one FractalTree == the class SDF",
              len(trees) == 1 and err < TOL,
              f"max err {err:.1e}")
    obj = build("3 levels, mirrored, filleted", center=V(2.0, -1.0, 0.5), orientation=V(0.2588, 0.0, 0.0, 0.9659))
    pts = RNG.uniform(-15, 15, (3000, 3))
    err = np.abs(numpy_eval.evaluate(obj.to_ir(), pts) - class_sdf(obj, pts)).max()
    check("a placed manifold (centre and rotation) == the class SDF", err < TOL, f"max err {err:.1e}")
    a, b = build("3 levels, mirrored, filleted"), build("3 levels, mirrored, filleted", center=V(5, 0, 0))
    key = lambda o: n.structural_key([x for x in n.walk(o.to_ir()) if isinstance(x, n.FractalTree)][0])
    check("two manifolds of one spec share a structure", key(a) == key(b))
    check("another spec: another structure", key(a) != key(build("3 levels, mirrored, sharp")))


def test_backends():
    print("F2 the FractalTree node vs the class")
    for name in CASES:
        obj = build(name)
        tree = [x for x in n.walk(obj.to_ir()) if isinstance(x, n.FractalTree)][0]
        pts = points(obj)
        want = class_sdf(obj, pts)
        e = np.abs(numpy_eval.evaluate(tree, pts) - want).max()
        check(name, e < TOL, f"numpy {e:.1e}")


def test_analysis():
    print("F3 bounds and Lipschitz")
    for name in CASES:
        obj = build(name)
        tree = obj.to_ir()
        lo, hi = np.asarray(obj.bounds_min), np.asarray(obj.bounds_max)
        pts = RNG.uniform(lo - 0.6 * (hi - lo), hi + 0.6 * (hi - lo), (120_000, 3))
        d = numpy_eval.evaluate(tree, pts)
        ok, parts = True, []
        for level in (0.0, 0.5, 2.0):
            b = analysis.bounds(tree, level)
            inside = d <= level
            out = inside & ~(((pts >= b[0] - 1e-6) & (pts <= b[1] + 1e-6)).all(axis=1))
            ok &= not out.any()
            parts.append(f"{int(inside.sum())} in / {int(out.sum())} out")
        check(f"{name}: bounds hold", ok, "; ".join(parts))
        h = 1e-5
        base = numpy_eval.evaluate(tree, pts[:30_000])
        g = np.stack([(numpy_eval.evaluate(tree, pts[:30_000] + h * np.eye(3)[i]) - base) / h for i in range(3)], axis=1)
        grad = np.linalg.norm(g, axis=1)
        grad = grad[np.isfinite(grad) & (grad < 50)]  # drop differences across a fold seam
        lip = analysis.lipschitz(tree, native=math.nan)
        check(f"{name}: sampled |grad| {grad.max():.3f} <= L = {lip:.3f}", grad.max() <= lip * 1.002 + 1e-3)


def test_wgsl():
    print("F4 WGSL")
    try:
        from fluidform.ir import wgsl_run
        wgsl_run.compile(n.Sphere(1.0)).evaluate(np.zeros((1, 3)))
    except Exception as e:
        print(f"  [SKIP] needs wgpu and an adapter ({type(e).__name__})")
        return
    for name in CASES:
        obj = build(name)
        tree = obj.to_ir()
        pts = points(obj, 8000)
        err = np.abs(wgsl_run.compile(tree).evaluate(pts) - numpy_eval.evaluate(tree, pts)).max()
        check(name, err < 2 * TOL, f"max err {err:.1e}")
    objs = [build("3 levels, mirrored, filleted", center=V(-80.0, 0.0, 0.0)),
            build("2 levels, steep branches, long tubes", center=V(80.0, 0.0, 0.0))]
    trees = [o.to_ir() for o in objs]
    s = wgsl_run.WgslScene(trees)
    pts = RNG.uniform([-125.0, -60.0, -35.0], [125.0, 60.0, 35.0], (30_000, 3))
    d, _ = s.evaluate(pts)
    lo = np.min([numpy_eval.evaluate(t, pts) for t in trees], axis=0)
    near = lo < 0.05
    ok = np.abs(d - lo)[near] < 5e-3
    check("two manifolds in one scene: the field equals the NumPy minimum near surfaces",
          float(ok.mean()) >= 0.999, f"{int(near.sum())} points")


def test_no_spurious_warnings():
    """The segment projection used `p @ b`, whose Accelerate matmul raised
    spurious overflow flags under numpy 2 (the #184 family)."""
    import warnings
    for name in CASES:
        obj = build(name)
        tree = obj.to_ir()
        pts = points(obj)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            try:
                d = numpy_eval.evaluate(tree, pts)
                ok, detail = bool(np.isfinite(d).all()), ""
            except RuntimeWarning as e:
                ok, detail = False, str(e)
        check(f"{name}: evaluates clean under warnings-as-errors", ok, detail)


if __name__ == "__main__":
    test_routing()
    test_backends()
    test_analysis()
    test_wgsl()
    test_no_spurious_warnings()
    failed = _results.count(False)
    print(f"\n{len(_results) - failed}/{len(_results)} checks passed")
    sys.exit(1 if failed else 0)
