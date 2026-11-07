"""
Tests/test_sdf_ir_domain.py
===========================
SDF IR: the domain operators that used to be closures -- `apply_bend`,
`tile`, the three `apply_pattern_*` and `surface_roughen` -- as IR nodes
(Bend, Tile, PatternLinear, PatternGrid, PatternCircular, Roughen).

  D1  routing: each operator builds an IR tree with no Native part, and the
      same field as the closure path (routing off)
  D2  NumPy reference and Taichi lowering (live and specialised) agree
  D3  analysis: sampled points of every sublevel set lie inside `bounds`
      (an infinite tile is unbounded); sampled gradients stay below
      `lipschitz` (bend has no proven constant)
  D4  the bend / pattern edge cases: k = 0, even counts, a tile with the
      object off the origin
  D5  WGSL (needs wgpu): the emitted code against the reference

Run standalone:
    python Tests/test_sdf_ir_domain.py
"""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import taichi as ti

ti.init(arch=ti.cpu, offline_cache=False, log_level=ti.ERROR)

import fluidform as ff
from fluidform import ir
from fluidform import primitives as P
from fluidform.ir import analysis, nodes as n, numpy_eval, taichi_lower

RNG = np.random.default_rng(57)
_results = []


def check(name, ok, detail=""):
    _results.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def V(*a):
    return ti.Vector([float(x) for x in a])


C = (0.3, -0.2, 0.4)
PTS = RNG.uniform(-3.6, 3.6, (8_000, 3)).astype(np.float32)


def class_sdf(obj, pts=PTS):
    @ti.kernel
    def run(p: ti.types.ndarray(dtype=ti.math.vec3, ndim=1),
            out: ti.types.ndarray(dtype=ti.f32, ndim=1)):
        for i in range(p.shape[0]):
            out[i] = obj.SDF(p[i])

    out = np.empty(len(pts), dtype=np.float32)
    run(np.ascontiguousarray(pts, dtype=np.float32), out)
    return out


def bar(c=C):
    return ff.Box(center=V(*c), bounds=V(1.2, 0.25, 0.3))


def torus(c=C):
    return P.Torus(V(*c), 0.8, 0.25)


def sphere(c=C, r=0.4):
    return ff.Sphere(center=V(*c), radius=r)


# name -> (builder, node type at the root of the operator, bounded?)
CASES = {
    "bend k=0.6": (lambda: bar().apply_bend(0.6), n.Bend, True),
    "bend k=-0.9": (lambda: bar().apply_bend(-0.9), n.Bend, True),
    "bend k=0 (identity)": (lambda: bar().apply_bend(0.0), n.Bend, True),
    "tile infinite xz": (lambda: sphere().tile(period_x=1.5, period_z=1.3), n.Tile, False),
    "tile finite 3 x 2 (odd, even counts)": (
        lambda: torus((0, 0, 0)).tile(period_x=2.2, count_x=3, period_y=1.6, count_y=2), n.Tile, True),
    "tile finite 4 off-origin": (lambda: sphere().tile(period_x=1.4, count_x=4), n.Tile, True),
    "pattern_linear odd": (lambda: sphere().apply_pattern_linear((1.0, 0.5, 0.0), 1.2, 5), n.PatternLinear, True),
    "pattern_linear even": (lambda: torus().apply_pattern_linear((0.0, 1.0, 1.0), 1.5, 4), n.PatternLinear, True),
    "pattern_grid 3x2x1": (lambda: sphere().apply_pattern_grid((1.4, 1.2, 1.0), (3, 2, 1)), n.PatternGrid, True),
    "pattern_grid even counts": (lambda: torus().apply_pattern_grid((2.0, 1.8, 2.2), (2, 4, 2)), n.PatternGrid, True),
    "pattern_circular 5": (lambda: sphere((1.2, 0.0, 0.3)).apply_pattern_circular(5), n.PatternCircular, True),
    "pattern_circular 6 (torus)": (lambda: torus((1.0, 0.2, 0.0)).apply_pattern_circular(6), n.PatternCircular, True),
    "roughen default": (lambda: sphere((0, 0, 0), 1.0).surface_roughen(), n.Roughen, True),
    "roughen scale 2.3, magnitude -0.08, 3 octaves": (
        lambda: torus().surface_roughen(2.3, -0.08, 3), n.Roughen, True),
    "roughen 1 octave, on a tiled sphere": (
        lambda: sphere().tile(period_x=1.5, period_z=1.3).surface_roughen(1.7, 0.05, 1), n.Roughen, False),
    "roughen after a bend": (lambda: bar().apply_bend(0.5).surface_roughen(3.0, 0.03, 2), n.Roughen, True),
    "twist, then circular pattern, then union": (
        lambda: torus().apply_twist(0.3).apply_pattern_circular(3).union(sphere((0, 0, 0), 0.6), k=0.2),
        n.Union, True),
}


def pair(make, routing):
    ir.set_routing(routing)
    try:
        return make()
    finally:
        ir.set_routing(True)


def frac_close(a, b, tol, frac=0.999):
    """Folds jump at cell and sector edges, where f32 and f64 round a point to
    different copies; everywhere else the fields must agree."""
    err = np.abs(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64))
    ok = err <= tol * max(1.0, float(np.abs(b).max()))
    return float(ok.mean()) >= frac, float(ok.mean()), float(err.max())


def tol_for(name):
    """(tolerance, fraction of points that must meet it). The noise hash is
    steep in f32 (its fract of a ~100-sized number), so rounding differences in
    the argument -- another backend, another code shape -- move the value of a
    few points by more than a rounding error."""
    return (1e-3, 0.985) if "roughen" in name else (2e-5, 0.999)


def test_routing():
    print("D1 routing: IR tree == closure path")
    for name, (make, root, _) in CASES.items():
        new, old = pair(make, True), pair(make, False)
        tree = new.to_ir()
        no_native = not any(isinstance(x, n.Native) for x in n.walk(tree))
        tol, frac = tol_for(name)
        ok, fr, err = frac_close(class_sdf(new), class_sdf(old), tol, frac)
        check(f"{name}: {root.__name__}, no Native part, == closure", ok and no_native and type(tree) is root,
              f"{fr:.4f} within tolerance, max err {err:.1e}")


def test_backends():
    print("D2 NumPy reference vs Taichi lowering")
    for name, (make, _, _) in CASES.items():
        tree = make().to_ir()
        want = numpy_eval.evaluate(tree, PTS.astype(np.float64))
        live = taichi_lower.compile(tree).evaluate(PTS)
        baked = taichi_lower.compile(tree, specialize=True).evaluate(PTS)
        tol, frac = tol_for(name)
        ok1, f1, e1 = frac_close(live, want, tol, frac)
        ok2, f2, e2 = frac_close(baked, want, tol, frac)
        check(name, ok1 and ok2, f"live {f1:.4f}, specialised {f2:.4f}")
    a = n.Bend(n.Box((1.0, 0.2, 0.2)), 0.5)
    prog = taichi_lower.compile(a)
    prog.evaluate(PTS)
    before = prog.compile_count
    b = n.Bend(n.Box((0.4, 0.6, 0.2)), -0.8, (0.1, 0.0, 0.2))
    again = taichi_lower.compile(b)
    got = again.evaluate(PTS)
    ok, fr, _ = frac_close(got, numpy_eval.evaluate(b, PTS.astype(np.float64)), 2e-5)
    check("a value edit reuses the compiled program and takes effect", again.program is prog.program
          and again.compile_count == before and ok)


def sample_gradient(tree, pts, h=1e-6):
    f0 = numpy_eval.evaluate(tree, pts)
    g = np.stack([(numpy_eval.evaluate(tree, pts + h * np.eye(3)[i]) - f0) / h for i in range(3)], axis=1)
    return f0, np.linalg.norm(g, axis=1)


def test_analysis():
    print("D3 bounds and Lipschitz constants")
    pts = RNG.uniform(-7.0, 7.0, (150_000, 3))
    for name, (make, root, bounded) in CASES.items():
        tree = make().to_ir()
        d = numpy_eval.evaluate(tree, pts)
        if not bounded:
            check(f"{name}: unbounded (infinite repetition)", analysis.bounds(tree) is None)
            continue
        ok, parts = True, []
        for level in (0.0, 0.3):
            b = analysis.bounds(tree, level)
            if b is None:
                ok = False
                parts.append(f"level {level}: no bounds")
                continue
            inside = d <= level
            out = inside & ~(((pts >= b[0] - 1e-6) & (pts <= b[1] + 1e-6)).all(axis=1))
            ok &= not out.any()
            parts.append(f"level {level}: {int(inside.sum())} inside, {int(out.sum())} outside the box")
        check(f"{name}: bounds hold", ok, "; ".join(parts))
    for name, (make, root, bounded) in CASES.items():
        tree = make().to_ir()
        lip = analysis.lipschitz(tree, native=math.nan)
        if any(isinstance(x, n.Bend) for x in n.walk(tree)) or math.isnan(lip):
            check(f"{name}: no proven Lipschitz constant (treated like Native)", math.isnan(lip))
            continue
        pts_l = RNG.uniform(-3.5, 3.5, (60_000, 3))
        _, grad = sample_gradient(tree, pts_l)
        grad = grad[np.isfinite(grad)]
        grad = grad[grad < 50]  # drop finite differences that straddle a fold edge
        check(f"{name}: sampled |grad| {grad.max():.3f} <= L = {lip:.3f}", grad.max() <= lip * 1.002 + 1e-4)


def test_edges():
    print("D4 edge cases")
    # k = 0 leaves the shape alone
    flat = numpy_eval.evaluate(bar().apply_bend(0.0).to_ir(), PTS.astype(np.float64))
    plain = numpy_eval.evaluate(bar().to_ir(), PTS.astype(np.float64))
    check("bend with k = 0 is the unbent field", float(np.abs(flat - plain).max()) < 1e-12)
    # the bent bar is an arc: its end curls toward +Y for k > 0
    arc = bar((0, 0, 0)).apply_bend(0.6).to_ir()
    x0 = 1.0
    on_arc = ((1.0 / 0.6) * math.sin(0.6 * x0), (1.0 / 0.6) * (1.0 - math.cos(0.6 * x0)), 0.0)
    d = numpy_eval.evaluate(arc, np.array([on_arc, (on_arc[0], on_arc[1] + 0.6, 0.0)]))
    check("the bar's centre line follows the arc (d = -half thickness there, > 0 off it)",
          abs(d[0] + 0.2) < 1e-6 and d[1] > 0.2, f"{d}")
    # a bend with a child that has no bounds is unbounded
    check("bend of an unbounded child is unbounded", analysis.bounds(n.Bend(n.Gyroid(1.0, 0.1), 0.5)) is None)
    # `count` copies: floor(-(c-1)/2) .. floor((c-1)/2), so an even count has
    # one more on the negative side (c = 4: x = -2..1). The closure used integer
    # `//`, which truncates in Taichi and dropped a copy (c = 4 gave 3).
    t = n.PatternLinear(n.Sphere(0.3), (1.0, 0.0, 0.0), 1.0, 4.0)
    xs = np.array([[x, 0.0, 0.0] for x in (-3.0, -2.0, -1.0, 0.0, 1.0, 2.0)])
    d = numpy_eval.evaluate(t, xs)
    check("pattern_linear count 4 has four copies, at x = -2..1",
          bool((d[1:5] < 0).all()) and d[0] > 0 and d[5] > 0, f"{np.round(d, 2)}")
    b = analysis.bounds(t)
    check("... and its bounds cover exactly those copies", abs(b[0][0] + 2.3) < 1e-9 and abs(b[1][0] - 1.3) < 1e-9, f"{b}")
    for c in (1, 2, 3, 4, 5, 6):
        obj = ff.Sphere(center=V(0, 0, 0), radius=0.3).apply_pattern_linear((1.0, 0.0, 0.0), 1.0, c)
        line = np.array([[x, 0.0, 0.0] for x in range(-6, 7)], dtype=np.float32)
        copies = int((class_sdf(obj, line) < 0).sum())
        check(f"the class closure's pattern_linear count {c} gives {c} copies", copies == c, f"{copies}")
    # an infinite tile of a bounded thing leaves a periodic field
    tl = n.Tile(n.Sphere(0.4), (1.5, 0.0, 0.0))
    d = numpy_eval.evaluate(tl, np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [-7.5, 0.0, 0.0], [0.75, 0.0, 0.0]]))
    check("an infinite tile repeats with its period", d[0] < 0 and d[1] < 0 and d[2] < 0 and d[3] > 0)
    check("... and its Lipschitz constant needs no bounded region", analysis.lipschitz(tl) == 1.0)


def test_wgsl():
    print("D5 WGSL")
    try:
        from fluidform.ir import wgsl_run
        wgsl_run.compile(n.Sphere(1.0)).evaluate(np.zeros((1, 3)))
    except Exception as e:  # no wgpu, or no adapter
        print(f"  [SKIP] needs wgpu and an adapter ({type(e).__name__})")
        return
    pts = RNG.uniform(-3.8, 3.8, (20_000, 3))
    for name, (make, _, _) in CASES.items():
        tree = make().to_ir()
        want = numpy_eval.evaluate(tree, pts)
        got = wgsl_run.compile(tree).evaluate(pts)
        err = np.abs(got - want)
        tol, frac = tol_for(name)
        ok = err <= (tol if "roughen" in name else 2e-4) + 2e-5 * np.abs(want)
        check(name, float(ok.mean()) >= frac, f"{float(ok.mean()):.4f} within tolerance, max err {err.max():.1e}")


if __name__ == "__main__":
    test_routing()
    test_backends()
    test_analysis()
    test_edges()
    test_wgsl()
    failed = _results.count(False)
    print(f"\n{len(_results) - failed}/{len(_results)} checks passed")
    sys.exit(1 if failed else 0)
