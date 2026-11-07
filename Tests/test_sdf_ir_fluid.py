"""
Tests/test_sdf_ir_fluid.py
==========================
SDF IR: `FluidSystem` as a `FluidSet` node over its live particles.

  F1  routing: a FluidSystem builds one FluidSet (no Native) equal to the
      class SDF (a lower-bound start value, order-dependent smooth union,
      neighbour cells only); negative coordinates are in reach with an origin
      below zero (issue #225); an empty fluid is the start value
  F2  NumPy reference and the Taichi lowering follow a changing fluid with
      no recompile
  F3  analysis: the field lies in [min(B, a) - k, a] (a: the nearest particle's
      distance minus the radius, B = spacing - radius), so it overshoots the
      distance to its own surface by at most k; sublevel sets lie inside `bounds`; Lipschitz
      unproven
  F4  WGSL and Slang (need wgpu / slangpy): the emitted code against the
      reference; a refresh after the particles move takes effect without a
      recompile, in a program and in a scene
  F5  the library's cell grid on parallel threads: offsets are the prefix
      sum, each cell is in particle order, and a rebuild repeats the field
      exactly (the issue #225 order dependence)

The suite runs Taichi on the default threads: the library sorts each cell by
particle index, which is the order `FluidSet` defines.

Run standalone:
    python Tests/test_sdf_ir_fluid.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import taichi as ti

ti.init(arch=ti.cpu, offline_cache=False, log_level=ti.ERROR)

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


def fluid(count, radius=0.25, lo=1.0, hi=14.0, capacity=400, origin=None):
    f = FluidSystem(max_particles=capacity, domain_size=RES, radius=radius, origin=origin)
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
    pos = f.pos.to_numpy()[:150].astype(np.float64)
    a_p = np.linalg.norm(pts[:, None, :] - pos[None], axis=2).min(axis=1) - f.radius
    low = np.minimum(1.0 - f.radius, a_p) - n.FLUID_K
    check("the field lies in [min(B, a) - k, a] and has both regimes: far from the particles and close to the surface",
          bool((d >= low - 1e-4).all() and (d <= a_p + 1e-4).all())
          and float((d > 0.5).mean()) > 0.05 and float((d < 0.5).mean()) > 0.02,
          f"{(d > 0.5).mean():.2f} far, {(d < 0.5).mean():.3f} near")
    check("the particles are cached: one structure per fluid", f.to_ir().particles is tree.particles)
    check("another fluid: another structure", n.structural_key(fluid(5).to_ir()) != n.structural_key(tree))
    # negative coordinates (issue #225): out of reach below a zero origin, found with the default
    # origin of a grid that holds the physics box and with an explicit one
    q = np.array([[-3.0, 5.0, 5.0], [5.0, 5.0, 5.5], [9.0, 5.0, 5.0]])
    for name, g in (("an explicit origin", fluid(0, origin=(-8.0, 0.0, -8.0))),
                    ("the default origin of a 64-cell grid", FluidSystem(max_particles=400, domain_size=(64, 64, 64)))):
        load(g, np.array([[-3.0, 5.0, 5.0], [5.0, 5.0, 5.0]]))
        want = class_sdf(g, q)
        got = numpy_eval.evaluate(g.to_ir(), q)
        check(f"{name}: a particle at x = -3 is a surface, and the IR agrees",
              np.abs(got - want).max() < TOL and abs(want[0] + g.radius) < 1e-5 and abs(want[1] - (0.5 - g.radius)) < 1e-5
              and 0.5 < want[2] < 2.0, f"{want}")
    check("the default origin is (-20, 0, -20) on a grid that holds the box, 0 on a small one",
          tuple(FluidSystem(max_particles=4, domain_size=(64, 64, 64)).grid.origin) == (-20.0, 0.0, -20.0)
          and tuple(fluid(0, origin=(-8.0, 0.0, -8.0)).grid.origin) == (-8.0, 0.0, -8.0)
          and tuple(fluid(0).grid.origin) == (0.0, 0.0, 0.0))
    g = fluid(0)
    check("an empty fluid is the lower-bound start value, at least spacing - radius, as the class has it",
          bool((numpy_eval.evaluate(g.to_ir(), pts[:50]) >= 1.0 - g.radius - 1e-6).all())
          and np.abs(numpy_eval.evaluate(g.to_ir(), pts[:50]) - class_sdf(g, pts[:50])).max() < TOL)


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
    # the lemma behind the bound: the field lies in [min(B, a) - k, a], a the nearest
    # particle's distance minus the radius, B = spacing - radius, whatever the order,
    # count or spacing
    k = n.FLUID_K
    f = fluid(0)
    worst, over = np.inf, -np.inf
    for count, spread in ((1, 0.0), (5, 0.1), (60, 0.5), (300, 0.0), (300, 2.0)):
        c = RNG.uniform(3.0, 12.0, 3)
        load(f, np.clip(c + spread * RNG.normal(size=(count, 3)), 0.5, 15.5))
        t = f.to_ir()
        q = c + 3.0 * RNG.normal(size=(2500, 3)) * (spread + 0.3)
        d = numpy_eval.evaluate(t, q)
        pts = f.pos.to_numpy()[:count].astype(np.float64)
        a = np.linalg.norm(q[:, None, :] - pts[None], axis=2).min(axis=1) - t.radius
        worst = min(worst, float((d - (np.minimum(1.0 - t.radius, a) - k)).min()))
        over = max(over, float((d - a).max()))
    check("the field stays at or above min(B, a) - k and at or below a", worst >= -1e-4 and over <= 1e-4,
          f"slack {worst:.2e}, excess {over:.2e}")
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
        for level in (-0.1, 0.0, 0.2, 0.3):
            b = analysis.bounds(t, level)
            inside = d <= level
            out = inside & ~(((pts >= b[0] - 1e-6) & (pts <= b[1] + 1e-6)).all(axis=1))
            ok &= not out.any()
            parts.append(f"{int(inside.sum())} in / {int(out.sum())} out")
        check(f"{count} particles: sampled sublevel sets lie inside bounds", ok, "; ".join(parts))
    top = min(n.FLUID_BACKGROUND, t.particles.spacing - t.radius) - n.FLUID_K
    check("from min(background, spacing - radius) - k up there is no box (the start value satisfies it)",
          analysis.bounds(t, top) is None and analysis.bounds(t, 2.5) is None
          and analysis.bounds(t, top - 1e-3) is not None, f"threshold {top:.2f}")
    f.reset()
    lo, hi = analysis.bounds(f.to_ir(), 0.0)
    check("an empty fluid has an empty box", bool((lo == hi).all()))
    check("no Lipschitz constant unless one is assumed for a native field",
          analysis.lipschitz(t, (np.zeros(3), np.ones(3))) == float("inf")
          and analysis.lipschitz(t, (np.zeros(3), np.ones(3)), native=1.0) == 1.0)


def test_no_tunnelling():
    print("F3b sphere tracing the field")
    f = fluid(60, radius=0.3, lo=3.0, hi=12.0)
    t = f.to_ir()
    n_rays = 300
    o = RNG.uniform(1.0, 15.0, (n_rays, 3))
    o[:, 2] = -6.0
    tgt = RNG.uniform(3.0, 12.0, (n_rays, 3))
    rd = (tgt - o) / np.linalg.norm(tgt - o, axis=1)[:, None]
    # truth: first point on each ray where the field is negative (fine steps)
    truth = np.full(n_rays, np.inf)
    for s_ in np.arange(0.0, 30.0, 0.02):
        d = numpy_eval.evaluate(t, o + s_ * rd)
        truth[(d < 0) & np.isinf(truth)] = s_
    # sphere trace with the field as the step (what the renderer does)
    pos = np.zeros(n_rays)
    live = np.ones(n_rays, bool)
    hit = np.full(n_rays, np.inf)
    for _ in range(200):
        d = numpy_eval.evaluate(t, o + pos[:, None] * rd)
        done = live & (d < 1e-3)
        hit[done] = pos[done]
        live &= ~done & (pos < 30.0)
        pos = np.where(live, pos + np.maximum(d, 1e-3), pos)
    seen = np.isfinite(truth)
    passed = int((seen & (hit > truth + n.FLUID_K + 0.05)).sum())  # stepped past the first surface by more than k
    check("sphere tracing the field never passes the first surface by more than k",
          passed == 0 and int(seen.sum()) > 20, f"{int(seen.sum())} rays hit, {passed} passed it")


def test_grid():
    print("F5 the library's cell grid")
    f = fluid(0, capacity=3000)
    pts = RNG.uniform(0.0, 15.9, (3000, 3)).astype(np.float32)
    bad_off = bad_order = 0
    first = None
    for rep in range(6):
        load(f, pts)
        cnt, off, ids = f.grid.cell_counts.to_numpy(), f.grid.cell_offsets.to_numpy(), f.grid.particle_ids.to_numpy()
        bad_off += int(not (off == np.concatenate([[0], np.cumsum(cnt)[:-1]])).all())
        for c in np.nonzero(cnt > 1)[0][:200]:
            bad_order += int(not (np.diff(ids[off[c]:off[c] + cnt[c]]) > 0).all())
        q = RNG.uniform(0, 16, (500, 3)) if first is None else q
        d = class_sdf(f, q)
        first = d if first is None else first
        bad_order += int(not np.array_equal(first, d))
    check("offsets are the prefix sum of the counts on every rebuild", bad_off == 0, f"{bad_off} of 6 wrong")
    check("each cell lists its particles in index order, and rebuilding repeats the field exactly",
          bad_order == 0, f"{bad_order} violations")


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
    test_no_tunnelling()
    test_grid()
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
