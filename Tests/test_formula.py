"""
Tests/test_formula.py
=====================
One definition per SDF formula (`fluidform.ir.formula`, the formulas in
`fluidform.ir.formulas`): a Python function in a WGSL-named vocabulary is the
NumPy evaluator, and traced, the WGSL function the emitter calls.

  F1  tracer basics: the vocabulary on NumPy values (swizzles, hypot for a
      vec2 length, componentwise min/max, select with lazy sides); the traced
      graph (types, hash-consing, scalar splats in min/max, `let`s named after
      the formula's locals, `tN` for other repeated nodes, parentheses only
      where the order of operations needs them)
  F2  Python control flow on a traced value raises TraceError (if, and/or,
      float(), unpacking), as do mixed vector sizes
  F3  every converted node (each leaf, each boolean hard and smooth, each
      point map), NumPy vs WGSL at random points (needs wgpu)
  F4  the generated text of one node, as a readable snapshot

Run standalone:
    python Tests/test_formula.py
"""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fluidform.ir import formula as F
from fluidform.ir import formulas, nodes as n, numpy_eval, wgsl_emit

RNG = np.random.default_rng(17)
_results = []


def check(name, ok, detail=""):
    _results.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def raises(fn, exc, text=""):
    try:
        fn()
    except exc as e:
        return text in str(e)
    return False


def test_basics():
    print("F1 tracer basics")
    p = F.as_vec(RNG.normal(size=(50, 3)))
    xz = p.xz
    check("a swizzle of an NVec is its components", isinstance(xz, F.NVec) and xz.c[1] is p.c[2])
    check("length of a vec2 is np.hypot", np.array_equal(F.length(xz), np.hypot(p.c[0], p.c[2])))
    check("length of a vec3 is np.linalg.norm",
          np.allclose(F.length(p), np.linalg.norm(F.as_array(p), axis=1), rtol=0, atol=1e-15))
    m = F.max(p, 0.0)
    check("max(vec, scalar) is componentwise", np.array_equal(F.as_array(m), np.maximum(F.as_array(p), 0.0)))
    calls = []
    side = lambda v: (lambda: calls.append(v) or v)
    got = F.select(side(1.0), side(2.0), 3.0 > 0.0)
    check("select on a plain bool calls only the side taken", got == 2.0 and calls == [2.0])
    cond = p.x > 0.0
    check("select on an array is np.where", np.array_equal(F.select(-1.0, 1.0, cond), np.where(cond, 1.0, -1.0)))
    check("a formula is callable on NumPy values directly",
          np.array_equal(formulas.torus(p, 1.0, 0.25),
                         np.hypot(np.hypot(p.c[0], p.c[2]) - 1.0, p.c[1]) - 0.25))

    def f(p, r):
        q = abs(p) - r                         # a named local: let q
        s = F.length(p.xz) * F.length(p.xz)    # one node, used twice: let t0
        return F.max(q, 0.0).x - (s - (r - 1.0))
    q_f = F.Formula(f, "t_f", "test", [("p", "vec3"), ("r", "f32")])
    text = F.emit_wgsl(q_f, q_f.arg_types)
    for name, want in [("named locals become lets", ["    let q = abs(p) - r;", "    let s = t0 * t0;"]),
                       ("a repeated unnamed node becomes one let", ["    let t0 = length(p.xz);"]),
                       ("scalars splat in min/max", ["max(q, vec3<f32>(0.0)).x"]),
                       ("parentheses keep the order of operations", [".x - (s - (r - 1.0));"])]:
        ok = all(w in text for w in want)
        check(name, ok, "" if ok else "\n" + text)
    out, args, _, _, _ = F.trace(f, [("p", "vec3"), ("r", "f32")])
    check("the traced result is a scalar", out.ty == "f32" and args[0].ty == "vec3")
    a1, *_ = F.trace(lambda p: F.length(p.xz) + F.length(p.xz), [("p", "vec3")])
    check("hash-consing: one node for a repeated subexpression", a1.args[0] is a1.args[1])
    lib = F.wgsl_library()
    check("every registered function is in the library, helpers first",
          all(f"fn {name}(" in lib for name in F.FUNCTIONS)
          and lib.index("fn ir_box2(") < lib.index("fn ir_sd_cylinder("))
    check("the library is in the emitter's prelude", lib in wgsl_emit.PRELUDE)


def test_errors():
    print("F2 Python control flow on traced values")

    def with_if(p, r):
        if F.length(p) > r:
            return F.length(p)
        return r

    def with_and(p, r):
        return F.select(0.0, 1.0, (p.x > 0.0) and (p.y > 0.0))

    def with_ternary(p, r):
        return r if p.x > 0.0 else -r

    def unpack(p, r):
        x, y, z = p
        return x

    for name, fn, text in [("if", with_if, "select("), ("and", with_and, "`&`"),
                           ("x if c else y", with_ternary, "select("), ("unpacking", unpack, "swizzles")]:
        check(f"{name} on a traced value raises TraceError",
              raises(lambda: F.trace(fn, [("p", "vec3"), ("r", "f32")]), F.TraceError, text))
    check("float() of a traced value raises",
          raises(lambda: F.trace(lambda p: math.sqrt(p.x), [("p", "vec3")]), F.TraceError))
    check("mixed vector sizes raise", raises(lambda: F.trace(lambda p: p.xy + p, [("p", "vec3")]), F.TraceError))
    check("& combines conditions", "p.x > 0.0 && p.y > 0.0" in F.emit_wgsl(
        F.Formula(lambda p: F.select(0.0, 1.0, (p.x > 0.0) & (p.y > 0.0)), "t_and", "test", None),
        [("p", "vec3")]))
    check("a Python if on a parameter value is fine in NumPy",
          np.array_equal(formulas.union(np.array([1.0]), np.array([2.0]), 0.0), [1.0]))


Q = (0.0, math.sin(0.4), 0.0, math.cos(0.4))
#: per converted node class: instances with representative parameters
CASES = {
    n.Torus: [n.Torus(1.0, 0.3)],
    n.Cylinder: [n.Cylinder(0.8, 1.5)],
    n.Pipe: [n.Pipe(1.5, 0.8, 0.2)],
    n.RoundedBox: [n.RoundedBox((0.8, 0.5, 0.6), 0.1)],
    n.Ellipsoid: [n.Ellipsoid((1.0, 0.5, 0.7))],
    n.RoundedCylinder: [n.RoundedCylinder(0.8, 0.1, 1.5)],
    n.Link: [n.Link(0.5, 0.6, 0.15)],
    n.TriangularPrism: [n.TriangularPrism(0.8, 1.2)],
    n.Helix: [n.Helix(0.8, 2.0, 0.5, 0.1)],
    n.SolidAngle: [n.SolidAngle(1.0, 0.6), n.SolidAngle(1.0, 2.2)],
    n.CutHollowSphere: [n.CutHollowSphere(1.0, 0.3, 0.1)],
    n.DeathStar: [n.DeathStar(1.0, 0.8, 0.9)],
    n.Vesica: [n.Vesica(1.0, 0.6)],
    n.Union: [n.Union(n.Sphere(1.0), n.Box((0.5, 1.2, 0.4)), k) for k in (0.0, 0.3)],
    n.Subtract: [n.Subtract(n.Sphere(1.0), n.Box((0.5, 1.2, 0.4)), k) for k in (0.0, 0.3)],
    n.Intersect: [n.Intersect(n.Sphere(1.0), n.Box((0.5, 1.2, 0.4)), k) for k in (0.0, 0.3)],
    n.Transform: [n.Transform(n.Box((0.9, 0.3, 0.5)), (0.3, -0.2, 0.4), Q)],
}


def test_numpy_vs_wgsl():
    print("F3 NumPy vs WGSL, every converted node")
    converted = set(F.LEAVES) | set(F.BLENDS) | set(F.MAPS)
    check("every converted node has a case", converted <= set(CASES), f"{sorted(c.__name__ for c in converted - set(CASES))}")
    try:
        from fluidform.ir import wgsl_run
        wgsl_run.compile(n.Sphere(1.0)).evaluate(np.zeros((1, 3)))
    except Exception as e:  # no wgpu, or no adapter
        print(f"  [SKIP] needs wgpu and an adapter ({type(e).__name__})")
        return
    pts = RNG.uniform(-2.5, 2.5, (40_000, 3))
    for cls in sorted(converted, key=lambda c: c.__name__):
        for node in CASES[cls]:
            want = numpy_eval.evaluate(node, pts)
            got = wgsl_run.compile(node).evaluate(pts)
            err = np.abs(got - want)
            ok = bool(np.isfinite(want).all()) and bool((err <= 2e-4 + 2e-5 * np.abs(want)).all())
            check(f"{cls.__name__}{'' if len(CASES[cls]) == 1 else ' ' + repr(node.k if hasattr(node, 'k') else node.half_angle)}",
                  ok, f"max err {err.max():.1e}")


SNAPSHOT = """\
fn ir_sd_solid_angle(p: vec3<f32>, ra: f32, ang: f32) -> f32 {
    let cx = sin(ang);
    let cy = cos(ang);
    let qx = length(p.xz);
    let l = length(vec2<f32>(qx, p.y)) - ra;
    let dot_qc = clamp(qx * cx + p.y * cy, 0.0, ra);
    let m = length(vec2<f32>(qx - cx * dot_qc, p.y - cy * dot_qc));
    let sgn = select(-1.0, 1.0, cy * qx - cx * p.y > 0.0);
    return max(l, m * sgn);
}
"""


def test_snapshot():
    print("F4 generated text")
    got = F.FUNCTIONS["ir_sd_solid_angle"].wgsl()
    check("ir_sd_solid_angle matches the snapshot", got == SNAPSHOT, "" if got == SNAPSHOT else "\n" + got)


if __name__ == "__main__":
    test_basics()
    test_errors()
    test_numpy_vs_wgsl()
    test_snapshot()
    failed = _results.count(False)
    print(f"\n{len(_results) - failed}/{len(_results)} checks passed")
    sys.exit(1 if failed else 0)
