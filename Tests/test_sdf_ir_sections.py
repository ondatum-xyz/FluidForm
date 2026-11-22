"""
Tests/test_sdf_ir_sections.py
=============================
SDF IR: `EvolvingSection` solids as `SectionSolid` nodes, for every section
generator (Splitting, DiscSplitting, Maze, Transition, Chain, Fingering).

  E1  routing: the solid builds one SectionSolid (placed by its centre and
      orientation), and operators applied to it give the same field on the
      Taichi .SDF (lowered from the IR) as on NumPy
  E2  NumPy reference, the Taichi lowering (live and specialised) and the
      library's own SDF agree
  E3  analysis: sampled points of the sublevel sets lie inside `bounds`
  E4  band, envelope, skin, twist and ends (bands of both faces, one face,
      a fixed radius, a skin, a twisted section)
  E5  WGSL (needs wgpu): the emitted code against the reference
  E6  SectionStrip: a filmstrip of slices of each kind of generator, on the
      same four backends
  E7  an operator or a CSG operand on a section nobody has called `to_ir()` on:
      the tree is first built while a kernel is traced, where the section's
      table can't be read, so it is read when the operator is recorded
  E8  warps (twist, bend, shear) on a section: the Taichi .SDF matches the IR
      reference (issue #224), and a section's own twist is section_twist

Run standalone:
    python Tests/test_sdf_ir_sections.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import taichi as ti

ti.init(arch=ti.cpu, offline_cache=False, log_level=ti.ERROR)

import fluidform as ff
from fluidform import ir
from fluidform.evolving_section import (ChainSection, DiscSplittingSection, EvolvingSection,
                                        FingeringSection, MazeSection, SectionStrip,
                                        SplittingSection, TransitionSection)
from fluidform.ir import analysis, nodes as n, numpy_eval, sections, taichi_lower

RNG = np.random.default_rng(23)
_results = []
TOL = 5e-4  # f32 library vs f64 reference, on distances of order 10


def check(name, ok, detail=""):
    _results.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def V(*a):
    return ti.Vector([float(x) for x in a])


def class_sdf(obj, pts):
    @ti.kernel
    def run(p: ti.types.ndarray(dtype=ti.math.vec3, ndim=1),
            out: ti.types.ndarray(dtype=ti.f32, ndim=1)):
        for i in range(p.shape[0]):
            out[i] = obj.SDF(p[i])

    out = np.empty(len(pts), dtype=np.float32)
    run(np.ascontiguousarray(pts, dtype=np.float32), out)
    return out


def fingering():
    return FingeringSection(radius=14.0, levels=2, branching=3, bake_res=128, bake_stations=41,
                            bake_levels=(-0.35, 0.35))


# name -> (generator, EvolvingSection keyword arguments)
CASES = {
    "splitting 3 levels, hot": (lambda: SplittingSection(levels=3), dict(length=40.0, band=(None, 0.0))),
    "splitting wall": (lambda: SplittingSection(levels=3), dict(length=40.0, band=(0.0, 1.2))),
    "splitting cold, skin": (lambda: SplittingSection(levels=3), dict(length=40.0, band=(1.0, None), skin=0.8)),
    "splitting arity 3, lobed, symmetric, twisted": (
        lambda: SplittingSection(levels=2, arity=3, motif="lobed", symmetric=True, s_end=0.4),
        dict(length=60.0, band=(None, 0.0), twist=0.5)),
    "splitting arity 4, fixed radius": (
        lambda: SplittingSection(levels=2, arity=4), dict(length=50.0, band=(0.0, 1.0), envelope=30.0)),
    "splitting without an envelope": (
        lambda: SplittingSection(levels=2), dict(length=40.0, band=(None, 0.0), envelope=False)),
    "splitting, rounded necks": (
        lambda: SplittingSection(levels=3, arity=2, pointed=False), dict(length=40.0, band=(None, 0.0))),
    "disc 3 levels, hot": (lambda: DiscSplittingSection(levels=3), dict(length=40.0, band=(None, 0.0))),
    "disc 4 levels, wall": (lambda: DiscSplittingSection(levels=4), dict(length=60.0, band=(0.0, 1.0))),
    "disc unpointed, cold, skin": (
        lambda: DiscSplittingSection(levels=3, pointed=False), dict(length=40.0, band=(1.0, None), skin=0.5)),
    "maze, symmetric": (lambda: MazeSection(radius=14.0, cell=3.0, seed=2), dict(length=40.0, band=(None, 0.0))),
    "maze, growing, straight": (
        lambda: MazeSection(radius=14.0, cell=3.0, seed=5, symmetric=False, s_end=0.9, straightness=0.5, grain=0.3),
        dict(length=50.0, band=(0.0, 0.6))),
    "chain, hot": (lambda: ChainSection(SplittingSection(levels=2, width=30.0, s_end=0.3), cell=2.0, seed=3),
                   dict(length=70.0, band=(None, 0.0))),
    "chain, wall": (lambda: ChainSection(SplittingSection(levels=2, width=30.0, s_end=0.3), cell=2.0, seed=4),
                    dict(length=70.0, band=(0.0, 0.7))),
    "transition, hot": (
        lambda: TransitionSection(DiscSplittingSection(levels=3), SplittingSection(levels=3, width=40.0)),
        dict(length=80.0, band=(None, 0.0))),
    "transition, wall, flared start": (
        lambda: TransitionSection(DiscSplittingSection(levels=3), SplittingSection(levels=3, width=40.0),
                                  full_start=False),
        dict(length=80.0, band=(0.0, 1.0))),
    "fingering, wall": (fingering, dict(length=60.0, band=(-0.35, 0.35))),
    "fingering, hot, twisted": (fingering, dict(length=60.0, band=(None, -0.35), twist=0.4)),
}


def build(name):
    gen, kw = CASES[name]
    return EvolvingSection(gen(), **kw)


_OBJS = {}


def obj_of(name):
    if name not in _OBJS:
        _OBJS[name] = build(name)
    return _OBJS[name]


def local_points(obj, count=3000):
    R = obj.section.max_radius + obj.skin + 1.0
    return np.column_stack([RNG.uniform(-R, R, count), RNG.uniform(-4.0, obj.length + 4.0, count),
                            RNG.uniform(-R, R, count)])


def test_routing():
    print("E1 routing")
    for name in CASES:
        obj = obj_of(name)
        tree = obj.to_ir()
        solid = [x for x in n.walk(tree) if isinstance(x, n.SectionSolid)]
        pts = local_points(obj, 1500)
        err = np.abs(numpy_eval.evaluate(tree, pts) - class_sdf(obj, pts)).max()
        check(f"{name}: one SectionSolid, == the class SDF",
              len(solid) == 1 and err < TOL, f"max err {err:.1e}")
    # placement and operators
    obj = EvolvingSection(SplittingSection(levels=2), 30.0, band=(None, 0.0),
                          center=V(2.0, -1.0, 0.5), orientation=V(0.2588, 0.0, 0.0, 0.9659))
    pts = RNG.uniform(-14, 14, (3000, 3))
    err = np.abs(numpy_eval.evaluate(obj.to_ir(), pts) - class_sdf(obj, pts)).max()
    check("a placed solid (centre and rotation) == the class SDF", err < TOL, f"max err {err:.1e}")
    ops = {
        "union with a box": lambda o: o.union(ff.Box(center=V(0, 20, 0), bounds=V(5, 5, 5)), k=0.5),
        "shear": lambda o: o.apply_shear(0.05),
        "subtract a sphere": lambda o: o.subtraction(ff.Sphere(center=V(1, 10, 0), radius=4.0)),
    }
    for oname, op in ops.items():
        def make():
            return op(EvolvingSection(SplittingSection(levels=2), 30.0, band=(None, 0.0)))
        a = make()
        tree = a.to_ir()
        errs = np.abs(class_sdf(a, pts) - numpy_eval.evaluate(tree, pts)).max()
        check(f"{oname}: IR tree has a SectionSolid, Taichi .SDF == NumPy",
              any(isinstance(x, n.SectionSolid) for x in n.walk(tree)) and errs < TOL, f"max err {errs:.1e}")


def test_backends():
    print("E2 NumPy reference vs Taichi lowering vs the library")
    for name in CASES:
        obj = obj_of(name)
        tree = n.SectionSolid(sections.spec_for(obj))
        pts = local_points(obj)
        want = class_sdf(obj, pts)
        got = numpy_eval.evaluate(tree, pts)
        live = taichi_lower.compile(tree).evaluate(pts.astype(np.float32))
        baked = taichi_lower.compile(tree, specialize=True).evaluate(pts.astype(np.float32))
        e = [np.abs(x - want).max() for x in (got, live, baked)]
        check(name, max(e) < TOL, f"numpy {e[0]:.1e}, live {e[1]:.1e}, specialised {e[2]:.1e}")


def test_analysis():
    print("E3 bounds")
    for name in CASES:
        obj = obj_of(name)
        tree = obj.to_ir()
        R = obj.section.max_radius + obj.skin + 8.0
        pts = np.column_stack([RNG.uniform(-R, R, 60_000), RNG.uniform(-8.0, obj.length + 8.0, 60_000),
                               RNG.uniform(-R, R, 60_000)])
        # the bounds are for the placed tree: the solid sits at the origin here
        d = numpy_eval.evaluate(tree, pts)
        ok, parts = True, []
        for level in (0.0, 0.5, 2.0):
            b = analysis.bounds(tree, level)
            if b is None:
                ok = False
                parts.append(f"level {level}: none")
                continue
            inside = d <= level
            out = inside & ~(((pts >= b[0] - 1e-6) & (pts <= b[1] + 1e-6)).all(axis=1))
            ok &= not out.any()
            parts.append(f"{int(inside.sum())} in / {int(out.sum())} out")
        check(f"{name}: bounds hold", ok, "; ".join(parts))
    lip = analysis.lipschitz(obj_of("splitting wall").to_ir(), native=float("nan"))
    check("a section solid has no proven Lipschitz constant", np.isnan(lip))


def test_edges():
    print("E4 structure and caching")
    obj = obj_of("splitting wall")
    s1 = sections.spec_for(obj)
    check("one spec per solid, cached", sections.spec_for(obj) is s1)
    t1, t2 = n.SectionSolid(s1), n.SectionSolid(s1)
    check("same spec: same structure", n.structural_key(t1) == n.structural_key(t2))
    other = build("splitting wall")
    check("another solid: another structure",
          n.structural_key(n.SectionSolid(sections.spec_for(other))) != n.structural_key(t1))
    check("a generator with no IR form has no spec", ir.sections.spec_for(
        EvolvingSection(_NoIR(), 10.0, band=(None, 0.0))) is None)
    check("the band bounds of a table: Fingering's table is the vortices, windows, distances, speeds",
          sections.spec_for(obj_of("fingering, wall")).table.size
          == 4 * obj_of("fingering, wall").section.n + 2 * obj_of("fingering, wall").section.n
          + obj_of("fingering, wall").section._dist.shape[0] * 128 * 128 * 41 + 8 * 8 * 41)


class _NoIR:
    """A user section generator: no IR form."""
    exact = True
    max_radius = 5.0


def test_wgsl():
    print("E5 WGSL")
    try:
        from fluidform.ir import wgsl_run
        wgsl_run.compile(n.Sphere(1.0)).evaluate(np.zeros((1, 3)))
    except Exception as e:  # no wgpu, or no adapter
        print(f"  [SKIP] needs wgpu and an adapter ({type(e).__name__})")
        return
    for name in CASES:
        obj = obj_of(name)
        tree = n.SectionSolid(sections.spec_for(obj))
        pts = local_points(obj, 6000)
        want = numpy_eval.evaluate(tree, pts)
        got = wgsl_run.compile(tree).evaluate(pts)
        err = np.abs(got - want)
        # A baked (inexact) band switches between its cases on f32-sized margins:
        # a point in a thousand may fall on the other side of one.
        check(name, float((err < 2 * TOL).mean()) >= 0.999, f"{float((err < 2 * TOL).mean()):.4f} within, max err {err.max():.1e}")


STRIPS = {
    "strip: splitting wall, 4 slices": (
        lambda: SplittingSection(levels=3), dict(count=4, band=(0.0, 1.2), thickness=1.5)),
    "strip: splitting hot, scaled, skin": (
        lambda: SplittingSection(levels=2), dict(count=5, band=(None, 0.0), scale=0.5, skin=0.6, s_last=0.8)),
    "strip: disc, no envelope": (
        lambda: DiscSplittingSection(levels=3), dict(count=3, band=(0.0, 1.0), envelope=False)),
    "strip: maze": (lambda: MazeSection(radius=14.0, cell=3.0, seed=2), dict(count=4, band=(None, 0.0))),
    "strip: chain": (
        lambda: ChainSection(SplittingSection(levels=2, width=30.0, s_end=0.3), cell=2.0, seed=3),
        dict(count=4, band=(0.0, 0.7), s_first=0.2)),
    "strip: transition (own envelope)": (
        lambda: TransitionSection(DiscSplittingSection(levels=3), SplittingSection(levels=3, width=40.0)),
        dict(count=4, band=(None, 0.0), skin=0.5)),
    "strip: fingering (baked band)": (fingering, dict(count=4, band=(-0.35, 0.35))),
}


def strip_points(obj, count=3000):
    lo, hi = np.asarray(obj.bounds_min), np.asarray(obj.bounds_max)
    pad = 0.1 * (hi - lo) + 1.0
    return RNG.uniform(lo - pad, hi + pad, (count, 3))


_STRIPS = {}


def strip_of(name):
    if name not in _STRIPS:
        gen, kw = STRIPS[name]
        _STRIPS[name] = SectionStrip(gen(), **kw)
    return _STRIPS[name]


def test_strips():
    print("E6 SectionStrip")
    for name in STRIPS:
        obj = strip_of(name)
        tree = obj.to_ir()
        solid = [x for x in n.walk(tree) if isinstance(x, n.SectionSolid)]
        pts = strip_points(obj)
        want = class_sdf(obj, pts)
        got = numpy_eval.evaluate(tree, pts)
        live = taichi_lower.compile(tree).evaluate(pts.astype(np.float32))
        e = [np.abs(got - want).max(), np.abs(live - want).max()]
        check(f"{name}: one SectionSolid, NumPy and Taichi == the class SDF",
              len(solid) == 1 and max(e) < TOL,
              f"numpy {e[0]:.1e}, taichi {e[1]:.1e}")
        ok = True
        for level in (0.0, 0.5):
            b = analysis.bounds(tree, level)
            pp = RNG.uniform(np.asarray(obj.bounds_min) - 6, np.asarray(obj.bounds_max) + 6, (50_000, 3))
            dd = numpy_eval.evaluate(tree, pp)
            inside = dd <= level
            ok &= not (inside & ~(((pp >= b[0] - 1e-6) & (pp <= b[1] + 1e-6)).all(axis=1))).any()
        check(f"{name}: bounds hold", ok)
    try:
        from fluidform.ir import wgsl_run
        wgsl_run.compile(n.Sphere(1.0)).evaluate(np.zeros((1, 3)))
    except Exception as e:
        print(f"  [SKIP] WGSL needs wgpu and an adapter ({type(e).__name__})")
        return
    for name in STRIPS:
        obj = strip_of(name)
        tree = obj.to_ir()
        pts = strip_points(obj, 6000)
        err = np.abs(wgsl_run.compile(tree).evaluate(pts) - numpy_eval.evaluate(tree, pts))
        check(f"{name}: WGSL", float((err < 2 * TOL).mean()) >= 0.999,
              f"{float((err < 2 * TOL).mean()):.4f} within, max err {err.max():.1e}")


def test_first_build_in_kernel():
    print("E7 first built inside a kernel")
    # Fresh objects each time: a to_ir() before the kernel (as the other
    # tests make) caches the section's table and hides the problem.
    def fresh():
        return EvolvingSection(MazeSection(), 4.0)

    def strip():
        return SectionStrip(MazeSection(), count=3)

    def run(obj, pts):
        return class_sdf(obj, pts)

    pts = RNG.uniform(-12, 12, (400, 3))
    cases = {
        "apply_twist": lambda: fresh().apply_twist(0.3),
        "apply_shear": lambda: fresh().apply_shear(0.2),
        "union with a section": lambda: ff.Sphere(center=V(0, 0, 0), radius=5.0).union(fresh(), k=0.5),
        "section union a sphere": lambda: fresh().union(ff.Sphere(center=V(0, 0, 0), radius=5.0), k=0.5),
        "strip, apply_shear": lambda: strip().apply_shear(0.2),
    }
    for name, make in cases.items():
        obj = make()
        try:
            got = run(obj, pts)
            want = numpy_eval.evaluate(obj.to_ir(), pts)
            err = float(np.abs(got - want).max())
            check(f"{name}: the first kernel builds the tree and matches the reference", err < TOL, f"{err:.1e}")
        except Exception as e:  # noqa: BLE001
            check(f"{name}: the first kernel builds the tree", False, f"{type(e).__name__}: {str(e).splitlines()[-1][:90]}")


def test_warps():
    print("E8 warps on a section (issue #224)")
    from fluidform.geometry_object import GeometryObject
    sec = EvolvingSection(MazeSection(), 4.0, twist=0.3)
    check("the section's twist is section_twist; twist is still the warp method",
          sec.section_twist == 0.3 and sec.twist.__func__ is GeometryObject.twist)
    pts = RNG.uniform(-12, 12, (400, 3))
    warps = {"apply_twist": lambda o: o.apply_twist(0.3),
             "apply_bend": lambda o: o.apply_bend(0.02),
             "apply_shear": lambda o: o.apply_shear(0.2)}
    for name, warp in warps.items():
        obj = warp(EvolvingSection(MazeSection(), 4.0, twist=0.3))
        err = float(np.abs(class_sdf(obj, pts) - numpy_eval.evaluate(obj.to_ir(), pts)).max())
        check(f"{name}: the Taichi .SDF matches the IR reference", err < TOL, f"{err:.1e}")


if __name__ == "__main__":
    test_routing()
    test_backends()
    test_analysis()
    test_edges()
    test_wgsl()
    test_strips()
    test_first_build_in_kernel()
    test_warps()
    failed = _results.count(False)
    print(f"\n{len(_results) - failed}/{len(_results)} checks passed")
    sys.exit(1 if failed else 0)
