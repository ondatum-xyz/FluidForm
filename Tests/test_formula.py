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
  F5  static mode (Thread; per-node tracing, the cache, slot offsets, the
      registration and helper checks), the map_scale and unary kinds in both
      modes (on test subclasses of Bend and Shell, bitwise against their
      hand-written NumPy), and acos, fract and ir_round (C rounding, not
      WGSL's round-half-to-even), NumPy vs WGSL where there is wgpu

Run standalone:
    python Tests/test_formula.py
"""
import math
import sys
from dataclasses import dataclass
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
    n.Sphere: [n.Sphere(1.2)],
    n.Box: [n.Box((0.8, 0.5, 1.1))],
    n.Slab: [n.Slab(0.4)],
    n.RoundCone: [n.RoundCone(0.9, 0.3, 1.6)],
    n.Cone: [n.Cone(1.0, 0.4, 1.8)],
    n.Pyramid: [n.Pyramid(1.6, 1.4)],
    n.HexPrism: [n.HexPrism(0.9, 1.4)],
    n.Octahedron: [n.Octahedron(1.3)],
    n.CutSphere: [n.CutSphere(1.2, 0.4)],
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
    n.Thread: [n.Thread(1.0, 1.5, 0.3, 0.02, 0.15, ext) for ext in (True, False)],
    # E2.4: the domain operators (a zero-curvature Bend and a Tile with a free axis included)
    n.Twist: [n.Twist(n.Box((0.9, 0.3, 0.5)), 0.6, (0.1, -0.2, 0.3), axis) for axis in (0, 1, 2)],
    n.Shear: [n.Shear(n.Box((0.9, 0.3, 0.5)), (0.1, -0.2, 0.3, 0.15, -0.25, 0.2), (0.2, 0.1, -0.1))],
    n.Bend: [n.Bend(n.Box((1.5, 0.2, 0.4)), k, (0.1, 0.0, 0.2)) for k in (0.5, -0.4, 0.0)],
    n.Tile: [n.Tile(n.Sphere(0.3), (1.2, 0.0, 0.9), (1.0, -1.0, -1.0)),
             n.Tile(n.Sphere(0.3), (1.0, 1.1, 1.3), (1.5, 0.0, 2.0))],
    n.PatternLinear: [n.PatternLinear(n.Sphere(0.3), (1.0, 2.0, -0.5), 0.9, count) for count in (4.0, 5.0)],
    n.PatternGrid: [n.PatternGrid(n.Sphere(0.3), (0.9, 1.1, 1.3), (3.0, 2.0, 1.0))],
    n.PatternCircular: [n.PatternCircular(n.Transform(n.Sphere(0.3), (1.2, 0.0, 0.0)), count) for count in (1.0, 5.0)],
    n.Shell: [n.Shell(n.Box((0.8, 0.5, 1.1)), 0.05)],
    # E2.5
    n.GizmoAxes: [n.GizmoAxes(1.5, 0.08)],
    # a FractalTree has no parameters, and a tree with none has no buffer to bind: placed, as in use
    n.FractalTree: [n.Transform(n.FractalTree(2, mirror, 0.2, 2.2, 1.9, 0.25, 0.1, 0.5, blend,
                                              ((0.6, 0.4, 0.0), (0.0, 0.4, 0.5)), (0.2, 0.14),
                                              ((-2.0, -2.5, -2.0), (2.0, 2.5, 2.0))), (0.0, 0.0, 0.0))
                    for mirror, blend in ((True, 0.5), (False, 0.0))],
    n.GridLattice: [n.GridLattice(1.4, 0.12, kind, coords) for kind, coords in ((0, 0), (1, 1), (2, 2))],
    n.CurvilinearGyroid: [n.CurvilinearGyroid(1.6, 0.3, 6.0, 5.0, 0.3, 0.3, 0.45, 0.25, mask, sheet, invert)
                          for mask, sheet, invert in ((1, False, False), (2, True, False), (4, False, True),
                                                      (7, False, False))],
}
# The TPMS family: skeletal, sheet and inverted, in each coordinate system.
CASES.update({cls: [cls(1.6, 0.3, sheet, invert, coords)
                    for sheet, invert, coords in ((False, False, 0), (True, False, 1), (False, True, 2))]
              for cls in formulas.TPMS})


def _label(node):
    if isinstance(node, n.Transform) and isinstance(node.child, n.FractalTree):
        return f"mirror {node.child.mirror}, blend {node.child.blend}"
    for field in ("half_angle", "external", "count", "half", "axis", "k"):
        if hasattr(node, field):
            return repr(getattr(node, field))
    if type(node).STATIC:
        return ", ".join(f"{f} {getattr(node, f)!r}" for f in type(node).STATIC)
    return repr(node)


def test_numpy_vs_wgsl():
    print("F3 NumPy vs WGSL, every converted node")
    converted = (set(F.LEAVES) | set(F.BLENDS) | set(F.MAPS) | set(F.SCALE_MAPS) | set(F.UNARIES)
                 | set(F.STATIC_NODES))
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
            check(f"{cls.__name__}{'' if len(CASES[cls]) == 1 else ' ' + _label(node)}",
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


# --- F5: static mode, the map_scale and unary kinds, the new vocabulary ---------------------------

@dataclass(frozen=True, repr=False)
class _Bent(n.Bend):
    """Bend's fields, for a map_scale formula of the test's own in library mode."""


@dataclass(frozen=True, repr=False)
class _BentS(n.Bend):
    """The same with a static field: static mode."""
    mirror: bool = False
    STATIC = ("mirror",)


@dataclass(frozen=True, repr=False)
class _Shelled(n.Shell):
    """Shell's fields, for a unary formula in library mode."""


@dataclass(frozen=True, repr=False)
class _ShelledS(n.Shell):
    signed: bool = False
    STATIC = ("signed",)


@dataclass(frozen=True, repr=False)
class _Vocab(n.Node):
    """A leaf in static mode exercising acos, fract and ir_round (not a distance)."""
    s: float
    mode: int = 0
    STATIC = ("mode",)
    PARAMS = (("s", 1),)


def _bend_map(p, k, pivot):
    """The bend as a formula of the test's own: a lambda per side, so NumPy never divides by k = 0."""
    q = p - pivot
    on = abs(k) > 1e-6

    def bent():
        s = select(-1.0, 1.0, k > 0.0)
        vy = q.y - 1.0 / k
        r = F.sqrt(q.x * q.x + vy * vy)
        return F.vec3(F.atan2(q.x, -s * vy) / abs(k), 1.0 / k - s * r, q.z)

    def fac():
        vy = q.y - 1.0 / k
        return F.clamp(F.sqrt(q.x * q.x + vy * vy) * abs(k), 0.25, 1.0)
    return select(q, bent, on) + pivot, select(1.0, fac, on)


select = F.select


class _Scratch:
    """Register test formulas, then put every registry back."""

    def __enter__(self):
        self.saved = [(d, dict(d)) for d in (F.LEAVES, F.BLENDS, F.MAPS, F.SCALE_MAPS, F.UNARIES,
                                             F.STATIC_NODES, F.FUNCTIONS, numpy_eval._EVAL)]
        return self

    def __exit__(self, *exc):
        for d, saved in self.saved:
            d.clear()
            d.update(saved)


def _register_test_kinds():
    @F.map_scale(_Bent, "t_bent")
    def bent(p, k, pivot):
        return _bend_map(p, k, pivot)

    @F.map_scale(_BentS, "t_bent_s")
    def bent_s(p, k, pivot, mirror):
        if mirror:                       # a Python if on a static field
            p = F.vec3(abs(p.x), p.y, p.z)
        return _bend_map(p, k, pivot)

    @F.unary(_Shelled, "t_shell")
    def shell(d, half):
        return abs(d) - half

    @F.unary(_ShelledS, "t_shell_s")
    def shell_s(d, half, signed):
        return d - half if signed else abs(d) - half

    @F.leaf(_Vocab, "t_vocab")
    def vocab(p, s, mode):
        if mode == 0:
            return F.ir_round(p.x / s) + F.fract(p.y * s) + F.acos(F.clamp(p.z * 0.3, -1.0, 1.0))
        if mode == 2:                         # ir_round alone, so the halves check is exact
            return F.ir_round(p.x / s)
        cell = p - F.ir_round(p / s) * s      # vector ir_round
        return F.length(cell) + F.length(F.fract(p / s)) - 0.1 * s
    return bent, shell


def test_static_and_kinds():
    print("F5 static mode, map_scale and unary, acos / fract / ir_round")
    # -- the vocabulary in NumPy
    x = RNG.uniform(-5.0, 5.0, 10_000)
    x[:6] = [0.5, 1.5, 2.5, -0.5, -2.5, 0.0]
    want = np.sign(x) * np.floor(np.abs(x) + 0.5)        # the hand-written evaluators' rounding
    check("ir_round in NumPy is sign(x) * floor(|x| + 0.5), bit for bit",
          np.array_equal(F.ir_round(x).view(np.uint64), want.view(np.uint64)))
    check("ir_round takes halves away from zero (np.round and WGSL round go to even)",
          list(F.ir_round(x[:6])) == [1.0, 2.0, 3.0, -1.0, -3.0, 0.0] and list(np.round(x[:3])) == [0.0, 2.0, 2.0])
    v = F.as_vec(RNG.uniform(-3, 3, (100, 3)))
    check("ir_round and fract are componentwise on vectors",
          np.array_equal(F.as_array(F.ir_round(v)), F.ir_round(F.as_array(v)))
          and np.array_equal(F.as_array(F.fract(v)), F.as_array(v) - np.floor(F.as_array(v))))
    y = RNG.uniform(-1, 1, 1000)
    check("acos is np.arccos", np.array_equal(F.acos(y), np.arccos(y)))
    text = F.emit_wgsl(F.Formula(lambda p: F.length(F.ir_round(p)) + F.fract(p.x) + F.acos(p.y), "t_v", "test", None),
                       [("p", "vec3")])
    check("traced: ir_round on a vector is a vec of scalar calls; fract and acos are the WGSL builtins",
          "vec3<f32>(ir_round(p.x), ir_round(p.y), ir_round(p.z))" in text and "fract(p.x)" in text
          and "acos(p.y)" in text, text)
    check("ir_round's WGSL is in the prelude once (hand-written: the vocabulary's NATIVE_WGSL)",
          wgsl_emit.PRELUDE.count("fn ir_round(") == 1 and F.NATIVE_WGSL in wgsl_emit.PRELUDE)

    # -- static mode on Thread
    f = F.STATIC_NODES.get(n.Thread)
    check("Thread is in static mode: no library function, not a library leaf",
          f is not None and n.Thread not in F.LEAVES and f.name not in F.FUNCTIONS
          and "ir_sd_thread" not in wgsl_emit.PRELUDE and raises(f.wgsl, TypeError, "static mode"))
    ext, inn = (n.Thread(1.0, 1.5, 0.3, 0.02, 0.15, e) for e in (True, False))
    f._node_cache.clear()
    tree = n.Union(n.Transform(ext, (0.1, 0.0, 0.0), Q), inn, 0.1)
    text = wgsl_emit.emit_nodes(tree, "ir")
    fn_ext = text[text.index("fn ir_n2("):text.index("fn ir_n1(")]
    fn_int = text[text.index("fn ir_n3("):]
    check("each Thread is its own function, the parameters read from its slots",
          all(f"P[b + {k}u]" in fn_ext for k in range(8, 13)) and all(f"P[b + {k}u]" in fn_int for k in range(13, 18)),
          "\n" + text)
    check("the static field picks the code: r - r_surf outside, r_surf - r inside",
          "let d_radial = r - r_surf;" in fn_ext and "let d_radial = r_surf - r;" in fn_int)
    check("traced once per static value (two cache entries for two Threads)", len(f._node_cache) == 2)
    other = n.Union(n.Transform(n.Thread(2.0, 0.5, 0.1, 0.0, 0.05, True), (0.0, 1.0, 0.0), Q),
                    n.Thread(0.5, 1.0, 0.2, 0.1, 0.01, False), 0.0)
    check("same structure, other values: the same text, from the cache",
          wgsl_emit.emit_nodes(other, "ir") == text and len(f._node_cache) == 2)
    check("a static node's NumPy is the formula with the static as a Python value",
          np.array_equal(numpy_eval.evaluate(inn, F.as_array(v)),
                         F.as_array(formulas.thread(v, 1.0, 1.5, 0.3, 0.02, 0.15, False), 100)))

    # -- registration and helper checks
    with _Scratch():
        def wrong_order(p, external, major_r, half_len, pitch, taper, depth):
            return p.x
        check("a static-mode formula must take the static fields last, by name",
              raises(lambda: F.leaf(n.Thread, "t_wrong")(wrong_order), TypeError, "static fields last"))

        @F.helper("t_untyped")
        def untyped(a):
            return a * 2.0

        @F.helper("t_typed", "f32")
        def typed(a):
            return a * 3.0

        @F.leaf(_Vocab, "t_uses_untyped")
        def uses(p, s, mode):
            return untyped(p.x) - s
        check("a helper first typed by a static-mode trace (after the library) raises TraceError",
              raises(lambda: uses.node_wgsl(_Vocab(1.0), "x", 0, []), F.TraceError, "@helper('t_untyped', 'f32')"))
        check("a helper with declared types is in the library", "fn t_typed(a: f32) -> f32" in F.wgsl_library())

    # -- map_scale and unary, both modes
    with _Scratch():
        bent, shell = _register_test_kinds()
        lib = bent.wgsl() + shell.wgsl()
        check("map_scale's library function returns vec4(q, fac)", "fn t_bent(p: vec3<f32>, k: f32, pivot: vec3<f32>) -> vec4<f32>" in lib, lib)
        child = n.Torus(1.0, 0.3)
        node_text = wgsl_emit.emit_nodes(_Bent(child, 0.4, (0.1, 0.2, 0.0)), "ir")
        check("map_scale's node calls its child at m.xyz and scales by m.w",
              "let m = t_bent(p, P[b + 0u], vec3<f32>(P[b + 1u], P[b + 2u], P[b + 3u]));" in node_text
              and "return ir_n1(m.xyz, b) * m.w;" in node_text, node_text)
        shell_text = wgsl_emit.emit_nodes(_Shelled(child, 0.05), "ir")
        check("unary's node passes its child's distance", "return t_shell(ir_n1(p, b), P[b + 0u]);" in shell_text, shell_text)
        st = wgsl_emit.emit_nodes(_BentS(_ShelledS(child, 0.05, True), 0.4, (0.1, 0.2, 0.0), True), "ir")
        check("static map_scale and unary: one function per node, statics baked in, children called by name",
              "let p1 = vec3<f32>(abs(p.x), p.y, p.z);" in st and "return ir_n1(select(" in st
              and "let d = ir_n2(p, b);\n    return d - P[b + 4u];" in st, st)

        pts = RNG.uniform(-2.5, 2.5, (40_000, 3))
        for k in (0.4, -0.7, 0.0):
            a = numpy_eval.evaluate(n.Bend(child, k, (0.1, 0.2, 0.0)), pts)
            b = numpy_eval.evaluate(_Bent(child, k, (0.1, 0.2, 0.0)), pts)
            check(f"map_scale is enough for Bend: bitwise equal to its NumPy, k = {k}",
                  np.array_equal(a.view(np.uint64), b.view(np.uint64)))
        a = numpy_eval.evaluate(n.Shell(child, 0.05), pts)
        b = numpy_eval.evaluate(_Shelled(child, 0.05), pts)
        check("unary is enough for Shell: bitwise equal to its NumPy", np.array_equal(a.view(np.uint64), b.view(np.uint64)))

        try:
            from fluidform.ir import wgsl_run
            wgsl_run.compile(n.Sphere(1.0)).evaluate(np.zeros((1, 3)))
        except Exception as e:  # no wgpu, or no adapter
            print(f"  [SKIP] needs wgpu and an adapter ({type(e).__name__})")
            return

        def gpu(node, at, extra=""):
            prog = wgsl_run.WgslProgram(node)   # not the cache: the test functions are not in the prelude
            prog.eval_source = extra + prog.eval_source
            return prog.evaluate(at)

        pts32 = pts.astype(np.float32).astype(np.float64)   # the GPU's inputs exactly
        halves = np.array([[0.25, 0.0, 0.0], [0.75, 0.0, 0.0], [-0.25, 0.0, 0.0], [-0.75, 0.0, 0.0], [1.25, 0.5, 0.1]])
        cases = [("map_scale, library mode", _Bent(child, 0.4, (0.1, 0.2, 0.0))),
                 ("map_scale, library mode, k = 0", _Bent(child, 0.0, (0.1, 0.2, 0.0))),
                 ("map_scale, static mode", _BentS(child, -0.5, (0.0, 0.1, 0.2), True)),
                 ("unary, library mode", _Shelled(child, 0.05)),
                 ("unary, static mode", _ShelledS(child, 0.05, True)),
                 ("static nodes nested, slots and children in order",
                  n.Union(_ShelledS(n.Thread(1.0, 1.5, 0.3, 0.02, 0.15, False), 0.02, False),
                          _BentS(n.Transform(n.Thread(0.8, 1.0, 0.25, 0.0, 0.1, True), (0.2, 0.0, 0.1), Q),
                                 0.3, (0.0, 0.0, 0.1), False), 0.1)),
                 ("acos, fract, scalar ir_round", _Vocab(0.5, 0)),
                 ("fract, vector ir_round", _Vocab(0.5, 1))]
        for label, node in cases:
            at = np.concatenate([pts32, halves])
            want = numpy_eval.evaluate(node, at)
            got = gpu(node, at, lib)
            err = np.abs(got - want)
            ok = bool(np.isfinite(want).all()) and bool((err <= 2e-4 + 2e-5 * np.abs(want)).all())
            check(f"NumPy vs WGSL: {label}", ok, f"max err {err.max():.1e}")
        # ir_round alone, compared exactly: acos's accuracy varies by adapter (WGSL allows thousands
        # of ulp; WARP's acos(0) is 7e-5 off), so it must not share this check. x / 0.5 is exact in f32.
        got = gpu(_Vocab(0.5, 2), halves, lib)
        want = numpy_eval.evaluate(_Vocab(0.5, 2), halves)
        check("ir_round on the GPU takes halves away from zero, as NumPy does (WGSL round would give 0 and 2)",
              list(got) == list(want) == [1.0, 2.0, -1.0, -2.0, 3.0], f"{got}")


if __name__ == "__main__":
    test_basics()
    test_errors()
    test_numpy_vs_wgsl()
    test_snapshot()
    test_static_and_kinds()
    failed = _results.count(False)
    print(f"\n{len(_results) - failed}/{len(_results)} checks passed")
    sys.exit(1 if failed else 0)
