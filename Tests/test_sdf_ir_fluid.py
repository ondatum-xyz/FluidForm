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
    # the lemma behind the bound: the fold never goes below min(background, every
    # term) - k, whatever the order, count or spacing of the particles
    k = n.FLUID_K
    f = fluid(0)
    worst = np.inf
    for count, spread in ((1, 0.0), (5, 0.1), (60, 0.5), (300, 0.0), (300, 2.0)):
        c = RNG.uniform(3.0, 12.0, 3)
        load(f, c + spread * RNG.normal(size=(count, 3)))
        t = f.to_ir()
        q = c + 3.0 * RNG.normal(size=(2500, 3)) * (spread + 0.3)
        d = numpy_eval.evaluate(t, q)
        pts = f.pos.to_numpy()[:count].astype(np.float64)
        a = np.linalg.norm(q[:, None, :] - pts[None], axis=2).min(axis=1) - t.radius
        worst = min(worst, float((d - (np.minimum(n.FLUID_BACKGROUND, a) - k)).min()))
    check("the fold stays at or above min(background, nearest term) - k", worst >= -1e-9, f"slack {worst:.2e}")
    f = fluid(300, lo=5.0, hi=5.2)  # a clump: the case that approaches the bound
    t = f.to_ir()
    centre = f.pos.to_numpy()[:300].mean(axis=0)[None].astype(np.float64)
    dc = float(numpy_eval.evaluate(t, centre)[0])
    check("a clump gets close to it (-radius - k)", dc < -t.radius - 0.8 * k and dc >= -t.radius - k, f"{dc:.3f}")
    for count in (1, 6, 60):
        f = fluid(count, radius=0.3, lo=3.0, hi=12.0)
        t = f.to_ir()
        pts = RNG.uniform(-6, 22, (120_000, 3))
        d = numpy_eval.evaluate(t, pts)
        ok, parts = True, []
        for level in (-0.1, 0.0, 0.5, 1.2, 1.6):
            b = analysis.bounds(t, level)
            inside = d <= level
            out = inside & ~(((pts >= b[0] - 1e-6) & (pts <= b[1] + 1e-6)).all(axis=1))
            ok &= not out.any()
            parts.append(f"{int(inside.sum())} in / {int(out.sum())} out")
        check(f"{count} particles: sampled sublevel sets lie inside bounds", ok, "; ".join(parts))
    check("from background - k up there is no box (the background satisfies it)",
          analysis.bounds(t, n.FLUID_BACKGROUND - n.FLUID_K) is None and analysis.bounds(t, 2.5) is None)
    f.reset()
    lo, hi = analysis.bounds(f.to_ir(), 0.0)
    check("an empty fluid has an empty box", bool((lo == hi).all()))
    check("no Lipschitz constant unless one is assumed for a native field",
          analysis.lipschitz(t, (np.zeros(3), np.ones(3))) == float("inf")
          and analysis.lipschitz(t, (np.zeros(3), np.ones(3)), native=1.0) == 1.0)


def scene_matches(d, tree, box, pts):
    """The scene's value is the minimum of the fields, except where the BVH
    skipped the fluid because its leaf box is farther than the best other
    object: there it is that object's value (<= the box distance)."""
    from fluidform.ir import wgsl_scene
    lo, hi = analysis.finite_bounds(tree)
    lo, hi = np.asarray(lo) - wgsl_scene._PAD, np.asarray(hi) + wgsl_scene._PAD
    fluid_d, box_d = numpy_eval.evaluate(tree, pts), numpy_eval.evaluate(box, pts)
    boxdist = np.linalg.norm(np.maximum(np.maximum(lo - pts, pts - hi), 0.0), axis=1)
    ok = (np.abs(d - np.minimum(fluid_d, box_d)) < TOL) | ((np.abs(d - box_d) < TOL) & (box_d <= boxdist + TOL))
    return float(ok.mean()), int((np.abs(d - np.minimum(fluid_d, box_d)) >= TOL).sum())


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
    # a scene: the fluid (a BVH leaf, bounds from its particles) with a box, refreshed in place
    box = ir.Box((1.0, 1.0, 1.0)).at((8.0, 14.5, 8.0))
    s = wgsl_run.WgslScene([tree, box])
    d, ids = s.evaluate(pts)
    frac, culled = scene_matches(d, tree, box, pts)
    check("in a scene: the minimum of the objects, the fluid skipped only past its box",
          frac >= 0.999, f"{frac:.4f}; {culled} points differ from the plain minimum (the skipped ones)")
    load(f, RNG.uniform(2.0, 12.0, (100, 3)))
    s.refresh()
    d, _ = s.evaluate(pts)
    frac, culled = scene_matches(d, tree, box, pts)
    check("a scene refresh follows the particles (and the box)", frac >= 0.999, f"{frac:.4f}")
    cam, tgt = (8.37, 8.41, -14.0), (8.13, 8.07, 8.0)  # off the cell planes: the field jumps across them
    depth, ids, _ = s.trace(cam, tgt, (48, 32), t_max=64.0)
    check("a primary trace hits the fluid", int((ids == 0).sum()) > 20, f"{int((ids == 0).sum())} pixels")
    rd = np.asarray(tgt) - np.asarray(cam)
    right = np.cross(rd, [0, 1, 0]); right /= np.linalg.norm(right)
    up = np.cross(right, rd / np.linalg.norm(rd))
    fwd = rd / np.linalg.norm(rd)
    ii, jj = np.nonzero(ids == 0)
    u, v = (ii - 0.5 * 48) / 32, (jj - 0.5 * 32) / 32
    dirs = u[:, None] * right + v[:, None] * up + 1.5 * fwd
    dirs /= np.linalg.norm(dirs, axis=1)[:, None]
    hitp = np.asarray(cam) + depth[ii, jj][:, None] * dirs
    on = numpy_eval.evaluate(tree, hitp)  # signed: a step can land a little inside (the field is no distance bound)
    check("the hits are on or just inside the fluid (field < 5e-3, none outside)", float((on < 5e-3).mean()) > 0.999 and float(on.min()) > -0.3,
          f"{(on < 5e-3).mean():.3f}")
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
