"""
Tests/test_sdf_ir_slang.py
==========================
SDF IR: the Slang backend. `slang_emit` rewrites the WGSL the emitter already
produces (so there is one set of rules), and `slang_run` compiles it with
slangpy (to Metal on a Mac) and evaluates it.

  L1  the translation: no WGSL syntax is left in the emitted text, and it
      depends on the tree's structure only
  L2  every kind of tree the other IR suites build -- the closed-form and
      grid-backed primitives, lattices, the domain operators, evolving
      sections and strips, fractal manifolds, point clouds and the reference
      objects -- evaluates on Slang to what NumPy says
  L3  a point cloud edit shows after `refresh`, with the kernel unchanged

Needs `slangpy` and a working target compiler (the Metal Toolchain on a Mac);
without them the suite skips.

Run standalone:
    python Tests/test_sdf_ir_slang.py
"""
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import taichi as ti

ti.init(arch=ti.cpu, offline_cache=False, log_level=ti.ERROR)

from fluidform.ir import nodes as n, numpy_eval, slang_emit, wgsl_emit

RNG = np.random.default_rng(67)
_results = []


def check(name, ok, detail=""):
    _results.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def trees():
    """name -> (tree, tolerance, fraction of points that must meet it, half-width of the sample box)."""
    import test_sdf_ir_domain as D
    import test_sdf_ir_fractal as F
    import test_sdf_ir_nodes as N
    import test_sdf_ir_pointcloud as C
    import test_sdf_ir_references as R
    import test_sdf_ir_sections as S
    from fluidform.ir import sections

    out = {}
    std = (2e-4, 0.999)
    for name, (obj, _) in N.objects().items():
        out[f"node: {name}"] = (obj.to_ir(), std, 3.5)
    for name, (make, _, _) in D.CASES.items():
        tol, frac = D.tol_for(name)
        out[f"domain: {name}"] = (make().to_ir(), (max(tol, 2e-4), frac), 3.6)
    for name in S.CASES:
        obj = S.obj_of(name)
        out[f"section: {name}"] = (n.SectionSolid(sections.spec_for(obj)), (1e-3, 0.999),
                                    obj.section.max_radius + 2.0)
    for name in S.STRIPS:
        obj = S.strip_of(name)
        out[name] = (obj.to_ir(), (1e-3, 0.999), float(max(obj.bounds_max)) + 2.0)
    for name in F.CASES:
        obj = F.build(name)
        out[f"fractal: {name}"] = (obj.to_ir(), std, float(max(obj.bounds_max)) * 1.1)
    for count in (1, 30):
        pc = C.cloud(count, radius=0.6, capacity=100)
        out[f"points: {count}"] = (pc.to_ir(), std, 9.0)
    for name in R.CASES:
        out[f"reference: {name}"] = (R.obj_of(name).to_ir(), std, 7.0)
    return out


def test_translation(all_trees):
    print("L1 the translation")
    leftovers = re.compile(r"\bfn \b|<f32>|<i32>|<u32>|->|\bvec[234]\b|\bf32\b|\bu32\b|\bi32\b|\bmix\(|\bfract\(")
    bad = []
    for name, (tree, _, _) in all_trees.items():
        try:
            grids = wgsl_emit.pack_grids([tree], len(n.param_values(tree)))[0]
            src = slang_emit.emit_sdf(tree, grids)
        except NotImplementedError:
            continue
        m = leftovers.search(src)
        if m:
            bad.append((name, m.group(0)))
    check("no WGSL syntax left in any emitted text", not bad, f"{bad[:3]}" if bad else f"{len(all_trees)} trees")
    check("the text depends on structure only",
          slang_emit.emit_sdf(n.Torus(1, 2)) == slang_emit.emit_sdf(n.Torus(3, 4))
          and slang_emit.emit_sdf(n.GridLattice(1, .1, 0)) != slang_emit.emit_sdf(n.GridLattice(1, .1, 1)))
    check("select swaps to (cond, true, false), mix is lerp, fract frac",
          "select(x < 0.0, -1.0, 1.0)" in slang_emit.translate("fn f(x: f32) -> f32 { return select(1.0, -1.0, x < 0.0); }")
          and "lerp(" in slang_emit.translate("fn f(a: f32) -> f32 { return mix(a, 1.0, 0.5); }")
          and "frac(" in slang_emit.translate("fn f(a: f32) -> f32 { return fract(a); }"))


def test_backends(all_trees):
    print("L2 Slang vs NumPy")
    from fluidform.ir import slang_run
    for name, (tree, (tol, frac), span) in all_trees.items():
        pts = RNG.uniform(-span, span, (4000, 3))
        want = numpy_eval.evaluate(tree, pts)
        got = slang_run.compile(tree).evaluate(pts)
        err = np.abs(got - want)
        fin = np.isfinite(want)
        ok = (err <= tol + 2e-5 * np.abs(want)) | ~fin
        ok &= ~(fin & ~np.isfinite(got))
        check(name, float(ok.mean()) >= frac, f"{float(ok.mean()):.4f} within, max err {np.nanmax(err[fin]):.1e}")


def test_refresh():
    print("L3 refresh")
    import test_sdf_ir_pointcloud as C
    from fluidform.ir import slang_run
    pc = C.cloud(20, radius=0.5, capacity=64)
    tree = pc.to_ir()
    prog = slang_run.compile(tree)
    pts = RNG.uniform(-9, 9, (3000, 3))
    e0 = np.abs(prog.evaluate(pts) - numpy_eval.evaluate(tree, pts)).max()
    pc.load_from_numpy(RNG.normal(-1.0, 2.0, (40, 3)))
    stale = np.abs(prog.evaluate(pts) - numpy_eval.evaluate(tree, pts)).max()
    prog.refresh(tree)
    e1 = np.abs(prog.evaluate(pts) - numpy_eval.evaluate(tree, pts)).max()
    check("an edit shows after refresh, not before", e0 < 1e-3 and stale > 1e-2 and e1 < 1e-3,
          f"before {e0:.1e}, stale {stale:.1e}, refreshed {e1:.1e}")


def test_handles():
    print("L4 per-object values")
    from fluidform import ir
    from fluidform.ir import slang_run
    pts = RNG.uniform(-3, 3, (2000, 3))
    t1 = ir.Box((1.0, 0.5, 0.5)).twist(0.4, axis=0)
    t2 = ir.Box((0.4, 0.9, 0.3)).twist(1.1, axis=0)
    a, b = slang_run.compile(t1), slang_run.compile(t2)
    ok = a.program is b.program
    for h, t in ((a, t1), (b, t2), (a, t1)):
        ok &= np.abs(h.evaluate(pts) - numpy_eval.evaluate(t, pts)).max() < 2e-4
    check("two handles of one structure keep their own values", bool(ok))


if __name__ == "__main__":
    try:
        from fluidform.ir import slang_run
        if not slang_run.available():
            raise RuntimeError("no working slangpy device")
    except Exception as e:
        print(f"  [SKIP] needs slangpy and a target compiler ({type(e).__name__}: {e})")
        sys.exit(0)
    all_trees = trees()
    test_translation(all_trees)
    test_backends(all_trees)
    test_refresh()
    test_handles()
    failed = _results.count(False)
    print(f"\n{len(_results) - failed}/{len(_results)} checks passed")
    sys.exit(1 if failed else 0)
