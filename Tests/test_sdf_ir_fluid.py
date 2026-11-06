"""
Tests/test_sdf_ir_fluid.py
==========================
SDF IR: `FluidSystem` as a `FluidSet` node over its live particles.

  F1  routing: a FluidSystem builds one FluidSet (no Native) equal to the
      class SDF, quirks included (background 2, order-dependent smooth union,
      neighbour cells only, negative coordinates out of reach); an empty
      fluid is the background
  F2  NumPy reference and the Taichi lowering follow a changing fluid with
      no recompile
  F3  analysis: unbounded (no certified box), Lipschitz unproven
  F4  WGSL and Slang (need wgpu / slangpy): the emitted code against the
      reference; a refresh after the particles move takes effect without a
      recompile, in a program and in a scene

The library's cell lists are built by an atomic scatter, so the order of
particles inside one cell is not fixed on a parallel backend; the suite runs
Taichi on one CPU thread, where it is the particle index, which is the order
`FluidSet` defines.

Run standalone:
    python Tests/test_sdf_ir_fluid.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import taichi as ti

ti.init(arch=ti.cpu, cpu_max_num_threads=1, offline_cache=False, log_level=ti.ERROR)

from fluidform import ir
from fluidform.fluid_system import FluidSystem
from fluidform.ir import analysis, nodes as n, numpy_eval, taichi_lower

RNG = np.random.default_rng(83)
_results = []
TOL = 5e-4
RES = (16, 16, 16)


def check(name, ok, detail=""):
    _results.append(bool(ok))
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


def fluid(count, radius=0.25, lo=1.0, hi=14.0, capacity=400):
    f = FluidSystem(max_particles=capacity, domain_size=RES, radius=radius)
    load(f, RNG.uniform(lo, hi, (count, 3)))
    return f


def load(f, pts):
    """Set the particles and rebuild the library's cell lists (what `update` does)."""
    arr = np.zeros((f.max_particles, 3), np.float32)
    arr[:len(pts)] = pts
    f.pos.from_numpy(arr)
    f.num_particles[None] = len(pts)
    f.grid.build(f.pos, len(pts))


def sample(count=4000, lo=-2.0, hi=18.0):
    return RNG.uniform(lo, hi, (count, 3))


def test_routing():
    print("F1 routing")
    f = fluid(150)
    tree = f.to_ir()
    pts = sample()
    d = class_sdf(f, pts)
    err = np.abs(numpy_eval.evaluate(tree, pts) - d).max()
    check("a FluidSystem: one FluidSet, no Native, == the class SDF",
          isinstance(tree, n.FluidSet) and not any(isinstance(x, n.Native) for x in n.walk(tree)) and err < TOL,
          f"max err {err:.1e}")
    check("the field has both regimes: the background and close-to-surface values",
          float((d == 2.0).mean()) > 0.05 and float((d < 0.5).mean()) > 0.02,
          f"{(d == 2.0).mean():.2f} background, {(d < 0.5).mean():.3f} near")
    check("the particles are cached: one structure per fluid", f.to_ir().particles is tree.particles)
    check("another fluid: another structure", n.structural_key(fluid(5).to_ir()) != n.structural_key(tree))
    # the quirks: a particle at negative coordinates is binned in cell 0, out of reach
    g = fluid(0)
    load(g, np.array([[-3.0, 5.0, 5.0], [5.0, 5.0, 5.0]]))
    q = np.array([[-3.0, 5.0, 5.0], [5.0, 5.0, 5.5], [9.0, 5.0, 5.0]])
    want = class_sdf(g, q)
    got = numpy_eval.evaluate(g.to_ir(), q)
    check("negative coordinates, an isolated particle and the far background match the class",
          np.abs(got - want).max() < TOL and want[0] == 2.0 and want[2] == 2.0 and abs(want[1] - 0.25) < 1e-5,
          f"{want}")
    g.reset()
    check("an empty fluid is the background", bool((numpy_eval.evaluate(g.to_ir(), pts[:50]) == 2.0).all()))


def test_backends():
    print("F2 NumPy and Taichi, with a changing fluid")
    f = fluid(120, radius=0.3)
    tree = f.to_ir()
    prog = taichi_lower.compile(tree)
    pts = sample()
    want = class_sdf(f, pts)
    e = [np.abs(numpy_eval.evaluate(tree, pts) - want).max(), np.abs(prog.evaluate(pts.astype(np.float32)) - want).max()]
    check("120 particles", max(e) < TOL, f"numpy {e[0]:.1e}, taichi {e[1]:.1e}")
    before = prog.compile_count
    load(f, RNG.uniform(2.0, 12.0, (250, 3)))
    want = class_sdf(f, pts)
    e = [np.abs(numpy_eval.evaluate(tree, pts) - want).max(), np.abs(prog.evaluate(pts.astype(np.float32)) - want).max()]
    check("new particles, 250: both follow, no recompile", max(e) < TOL and prog.compile_count == before,
          f"numpy {e[0]:.1e}, taichi {e[1]:.1e}")
    f.radius = 0.5
    t2 = f.to_ir()
    prog.set_params(t2)
    want = class_sdf(f, pts)
    e = np.abs(prog.evaluate(pts.astype(np.float32)) - want).max()
    check("a new radius is a parameter, no recompile", e < TOL and prog.compile_count == before, f"{e:.1e}")


def test_analysis():
    print("F3 analysis")
    f = fluid(40)
    tree = f.to_ir()
    check("no certified bounds, at any level", all(analysis.bounds(tree, lv) is None for lv in (0.0, 0.5, 2.0)))
    check("no Lipschitz constant unless one is assumed for a native field",
          analysis.lipschitz(tree, (np.zeros(3), np.ones(3))) == float("inf")
          and analysis.lipschitz(tree, (np.zeros(3), np.ones(3)), native=1.0) == 1.0)


def test_wgsl(wgsl_run):
    print("F4 WGSL")
    f = fluid(150, radius=0.3)
    tree = f.to_ir()
    pts = sample()
    prog = wgsl_run.compile(tree)
    want = numpy_eval.evaluate(tree, pts)
    err = np.abs(prog.evaluate(pts) - want)
    check("WGSL matches the reference (>= 99.9% within 5e-4)", float((err < TOL).mean()) >= 0.999,
          f"max {err.max():.1e}, {(err >= TOL).sum()} of {len(pts)} off")
    load(f, RNG.uniform(2.0, 12.0, (200, 3)))
    stale = np.abs(prog.evaluate(pts) - numpy_eval.evaluate(tree, pts)).max()
    prog.refresh(tree)
    err = np.abs(prog.evaluate(pts) - numpy_eval.evaluate(tree, pts))
    check("moved particles show after refresh, not before",
          stale > 1e-2 and float((err < TOL).mean()) >= 0.999, f"stale {stale:.1e}, refreshed max {err.max():.1e}")
    # a scene: the fluid (unbounded in the BVH) with a box, refreshed in place
    box = ir.Box((1.0, 1.0, 1.0)).at((8.0, 14.5, 8.0))
    s = wgsl_run.WgslScene([tree, box])
    d, ids = s.evaluate(pts)
    ref = np.minimum(numpy_eval.evaluate(tree, pts), numpy_eval.evaluate(box, pts))
    check("in a scene: the field is the minimum of the objects", float((np.abs(d - ref) < TOL).mean()) >= 0.999)
    load(f, RNG.uniform(2.0, 12.0, (100, 3)))
    s.refresh()
    d, _ = s.evaluate(pts)
    ref = np.minimum(numpy_eval.evaluate(tree, pts), numpy_eval.evaluate(box, pts))
    check("a scene refresh follows the particles", float((np.abs(d - ref) < TOL).mean()) >= 0.999)
    cam, tgt = (8.0, 8.0, -14.0), (8.0, 8.0, 8.0)
    depth, ids, _ = s.trace(cam, tgt, (48, 32), t_max=64.0)
    check("a primary trace hits the fluid", int((ids == 0).sum()) > 20, f"{int((ids == 0).sum())} pixels")
    return s, (cam, tgt)


def test_slang(scene, view):
    print("F4 Slang")
    from fluidform.ir import slang_run
    f = fluid(150, radius=0.3)
    tree = f.to_ir()
    pts = sample()
    prog = slang_run.compile(tree)
    want = numpy_eval.evaluate(tree, pts)
    err = np.abs(prog.evaluate(pts) - want)
    check("Slang matches the reference (>= 99.9% within 5e-4)", float((err < TOL).mean()) >= 0.999,
          f"max {err.max():.1e}, {(err >= TOL).sum()} of {len(pts)} off")
    s = slang_run.SlangScene([tree, ir.Box((1.0, 1.0, 1.0)).at((8.0, 14.5, 8.0))])
    from fluidform.ir import wgsl_run
    w = wgsl_run.WgslScene([tree, ir.Box((1.0, 1.0, 1.0)).at((8.0, 14.5, 8.0))])
    a, b = w.trace(view[0], view[1], (48, 32), t_max=64.0), s.trace(view[0], view[1], (48, 32), t_max=64.0)
    check("a Slang scene traces the same hits as WGSL", float((a[1] == b[1]).mean()) > 0.999,
          f"{(a[1] == b[1]).mean():.4f}")


if __name__ == "__main__":
    test_routing()
    test_backends()
    test_analysis()
    try:
        from fluidform.ir import wgsl_run
        have_wgsl = wgsl_run.available()
    except Exception:
        have_wgsl = False
    if have_wgsl:
        scene, view = test_wgsl(wgsl_run)
        try:
            from fluidform.ir import slang_run
            if slang_run.available():
                test_slang(scene, view)
            else:
                print("  [SKIP] Slang: no working slangpy device")
        except ImportError:
            print("  [SKIP] Slang: slangpy is not installed")
    else:
        print("  [SKIP] WGSL and Slang: no wgpu adapter")
    failed = _results.count(False)
    print(f"\n{len(_results) - failed}/{len(_results)} checks passed")
    sys.exit(1 if failed else 0)
