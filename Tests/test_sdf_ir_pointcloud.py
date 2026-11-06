"""
Tests/test_sdf_ir_pointcloud.py
===============================
SDF IR: `PointCloud` as a `PointSet` node over a live `Cloud`.

  P1  routing: a PointCloud builds one PointSet (no Native) equal to the class
      SDF; an empty cloud is +inf (no surface)
  P2  NumPy reference and the Taichi lowering (live and specialised) agree,
      and follow edits (add_points, load_from_numpy, clear) with no recompile
  P3  analysis: sampled sublevel sets lie inside `bounds` as the cloud
      changes; sampled gradients stay below the Lipschitz constant (1)
  P4  WGSL (needs wgpu): the emitted code against the reference; a refresh
      after an edit takes effect without a recompile, in a program and in a
      scene (field, bounds and trace)

Run standalone:
    python Tests/test_sdf_ir_pointcloud.py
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
from fluidform.ir import analysis, nodes as n, numpy_eval, taichi_lower
from fluidform.point_cloud import PointCloud

RNG = np.random.default_rng(41)
_results = []
TOL = 5e-4


def check(name, ok, detail=""):
    _results.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def class_sdf(obj, pts):
    @ti.kernel
    def run(p: ti.types.ndarray(dtype=ti.math.vec3, ndim=1),
            out: ti.types.ndarray(dtype=ti.f32, ndim=1)):
        for i in range(p.shape[0]):
            out[i] = obj.SDF(p[i])

    out = np.empty(len(pts), dtype=np.float32)
    run(np.ascontiguousarray(pts, dtype=np.float32), out)
    return out


def cloud(count, radius=0.5, spread=3.0, center=(0.0, 0.0, 0.0), capacity=64):
    pc = PointCloud(capacity, radius=radius)
    pc.load_from_numpy(RNG.normal(0.0, spread, (count, 3)) + np.asarray(center))
    return pc


def tree_of(pc):
    return [x for x in n.walk(pc.to_ir()) if isinstance(x, n.PointSet)][0]


def sample(pc, count=3000):
    return RNG.uniform(-9.0, 9.0, (count, 3))


def test_routing():
    print("P1 routing")
    pc = cloud(20)
    tree = pc.to_ir()
    pts = sample(pc)
    err = np.abs(numpy_eval.evaluate(tree, pts) - class_sdf(pc, pts))
    err = err[np.isfinite(err)].max()
    check("a PointCloud: one PointSet, no Native, == the class SDF",
          isinstance(tree, n.PointSet) and not any(isinstance(x, n.Native) for x in n.walk(tree)) and err < TOL,
          f"max err {err:.1e}")
    check("the cloud is cached: one structure per PointCloud", pc.to_ir().cloud is tree.cloud)
    a, b = cloud(10), cloud(10)
    check("another PointCloud: another structure",
          n.structural_key(a.to_ir()) != n.structural_key(b.to_ir()))
    pc.clear()
    d = numpy_eval.evaluate(pc.to_ir(), pts[:50])
    check("an empty cloud has no surface (+inf)", bool(np.isinf(d).all()))


def test_backends():
    print("P2 NumPy and Taichi, with edits")
    pc = cloud(25, radius=0.7)
    tree = pc.to_ir()
    prog = taichi_lower.compile(tree)
    pts = sample(pc)
    want = class_sdf(pc, pts)
    got = numpy_eval.evaluate(tree, pts)
    live = prog.evaluate(pts.astype(np.float32))
    baked = taichi_lower.compile(tree, specialize=True).evaluate(pts.astype(np.float32))
    e = [np.abs(x - want).max() for x in (got, live, baked)]
    check("25 points", max(e) < TOL, f"numpy {e[0]:.1e}, live {e[1]:.1e}, specialised {e[2]:.1e}")
    before = prog.compile_count
    pc.load_from_numpy(RNG.normal(1.0, 2.0, (40, 3)))
    want = class_sdf(pc, pts)
    e = [np.abs(numpy_eval.evaluate(tree, pts) - want).max(), np.abs(prog.evaluate(pts.astype(np.float32)) - want).max()]
    check("load_from_numpy: both backends follow, no recompile",
          max(e) < TOL and prog.compile_count == before, f"numpy {e[0]:.1e}, taichi {e[1]:.1e}")
    newp, newc = ti.Vector.field(3, ti.f32, shape=5), ti.Vector.field(3, ti.f32, shape=5)
    newp.from_numpy(RNG.normal(0.0, 1.0, (5, 3)).astype(np.float32))
    newc.from_numpy(np.ones((5, 3), np.float32))
    pc.add_points(newp, newc)
    want = class_sdf(pc, pts)
    e = [np.abs(numpy_eval.evaluate(tree, pts) - want).max(), np.abs(prog.evaluate(pts.astype(np.float32)) - want).max()]
    check("add_points: both backends follow", max(e) < TOL and prog.compile_count == before,
          f"numpy {e[0]:.1e}, taichi {e[1]:.1e}")
    pc.clear()
    check("clear: Taichi reads +inf", bool(np.isinf(prog.evaluate(pts[:20].astype(np.float32))).all()))
    one = cloud(1, radius=0.4)
    t1 = one.to_ir()
    pts1 = sample(one)
    err = np.abs(numpy_eval.evaluate(t1, pts1) - class_sdf(one, pts1)).max()
    check("a single point is a sphere", err < TOL, f"max err {err:.1e}")


def test_analysis():
    print("P3 bounds and Lipschitz")
    for count in (1, 5, 40):
        pc = cloud(count, radius=0.6, spread=2.5, center=(1.0, -2.0, 0.5))
        tree = pc.to_ir()
        pts = RNG.uniform(-14, 14, (80_000, 3))
        d = numpy_eval.evaluate(tree, pts)
        ok, parts = True, []
        for level in (0.0, 0.5, 2.0):
            b = analysis.bounds(tree, level)
            inside = d <= level
            out = inside & ~(((pts >= b[0] - 1e-6) & (pts <= b[1] + 1e-6)).all(axis=1))
            ok &= not out.any()
            parts.append(f"{int(inside.sum())} in / {int(out.sum())} out")
        check(f"{count} points: bounds hold", ok, "; ".join(parts))
        h = 1e-5
        p0 = pts[:20_000]
        base = numpy_eval.evaluate(tree, p0)
        g = np.stack([(numpy_eval.evaluate(tree, p0 + h * np.eye(3)[i]) - base) / h for i in range(3)], axis=1)
        grad = np.linalg.norm(g, axis=1)
        grad = grad[np.isfinite(grad)]
        lip = analysis.lipschitz(tree, native=math.nan)
        check(f"{count} points: sampled |grad| {grad.max():.3f} <= L = {lip:.3f}", grad.max() <= lip * 1.002 + 1e-3)
    pc = cloud(10)
    b0 = analysis.bounds(pc.to_ir())
    pc.load_from_numpy(RNG.normal(20.0, 1.0, (10, 3)))
    b1 = analysis.bounds(pc.to_ir())
    check("bounds follow the points", b1[0].min() > b0[1].max() - 5.0 and b1[0].mean() > b0[0].mean() + 10.0)
    pc.clear()
    b = analysis.bounds(pc.to_ir())
    check("an empty cloud has an empty box, which finite_bounds refuses",
          analysis.finite_bounds(pc.to_ir()) is None and np.allclose(b[0], b[1]))


def test_wgsl():
    print("P4 WGSL")
    try:
        from fluidform.ir import wgsl_run
        wgsl_run.compile(n.Sphere(1.0)).evaluate(np.zeros((1, 3)))
    except Exception as e:
        print(f"  [SKIP] needs wgpu and an adapter ({type(e).__name__})")
        return
    pc = cloud(30, radius=0.6, capacity=100)
    tree = pc.to_ir()
    pts = sample(pc, 6000)
    prog = wgsl_run.compile(tree)
    err = np.abs(prog.evaluate(pts) - numpy_eval.evaluate(tree, pts)).max()
    check("30 points: WGSL == NumPy", err < 2 * TOL, f"max err {err:.1e}")
    pc.load_from_numpy(RNG.normal(-1.0, 2.0, (55, 3)))
    stale = np.abs(prog.evaluate(pts) - numpy_eval.evaluate(tree, pts)).max()
    prog.refresh(tree)
    err = np.abs(prog.evaluate(pts) - numpy_eval.evaluate(tree, pts)).max()
    check("an edit shows after refresh (55 points), not before", err < 2 * TOL and stale > 1e-2,
          f"stale {stale:.1e}, refreshed {err:.1e}")
    pipe = prog._pipeline_
    pc.clear()
    prog.refresh(tree)
    check("clear then refresh: +inf, same pipeline", bool(np.isinf(prog.evaluate(pts[:50])).all()) and prog._pipeline_ is pipe)
    # a scene: a moving cloud and a box
    pc = cloud(20, radius=0.5, spread=1.0, center=(-6.0, 0.0, 0.0), capacity=64)
    box = ff.Box(center=ti.Vector([6.0, 0.0, 0.0]), bounds=ti.Vector([1.5, 1.5, 1.5]))
    trees = [pc.to_ir(), box.to_ir()]
    s = wgsl_run.WgslScene(trees)
    cam, tgt, res = np.array([0.0, 2.0, -26.0]), np.array([0.0, 0.0, 0.0]), (80, 50)
    d0, id0, _ = s.trace(cam, tgt, res, 60.0)
    pc.load_from_numpy(RNG.normal(0.0, 1.0, (20, 3)) + np.array([6.0, 6.0, 0.0]))
    d_stale, _, _ = s.trace(cam, tgt, res, 60.0)
    pipes = dict(s._pipelines)
    s.refresh()
    d1, id1, _ = s.trace(cam, tgt, res, 60.0)
    check("a scene follows a moved cloud after refresh (new pixels, bounds and BVH), same pipelines",
          bool((d_stale == d0).all()) and bool((id1 == 0).any()) and not np.array_equal(id0, id1)
          and all(s._pipelines[k] is pipes[k] for k in pipes),
          f"{int((id0 == 0).sum())} -> {int((id1 == 0).sum())} cloud pixels")
    pts = RNG.uniform([-12.0, -10.0, -8.0], [12.0, 10.0, 8.0], (20_000, 3))
    d, _ = s.evaluate(pts)
    ref = np.stack([numpy_eval.evaluate(t, pts) for t in trees]).min(axis=0)
    near = np.abs(ref) < 0.05
    ok = np.abs(d - ref)[near] < 5e-3
    check("... and its field equals the NumPy minimum near surfaces", float(ok.mean()) >= 0.999, f"{int(near.sum())} points")


if __name__ == "__main__":
    test_routing()
    test_backends()
    test_analysis()
    test_wgsl()
    failed = _results.count(False)
    print(f"\n{len(_results) - failed}/{len(_results)} checks passed")
    sys.exit(1 if failed else 0)
