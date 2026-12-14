#!/usr/bin/env python3
"""
test_issue114_s5_topology.py — Issue #114 S5: SIMP topology optimisation
========================================================================
``fluidform.physics.optimise_topology`` on cases whose answers are known.

1  Sensitivities: the compliance and volume gradients through the density
   filter, the Heaviside projection and the overhang filter match central
   finite differences, also with self-weight (a design-dependent load)
2  The classic cantilever (a 2:1 plate held on one side, loaded at the middle
   of the other): converges to the target volume, solid and void with almost
   no grey, symmetric about the load's line, and the binary design is stiffer
   than the same material spread evenly (about 17% less compliant)
3  keep and avoid regions are respected; the loaded faces stay solid
4  The overhang filter: with a build direction every solid voxel rests on one
   below it within 45°, where the unconstrained design has overhangs
5  The result as a shape: ``to_object`` is solid where the density is and empty
   where it isn't, and analysing the shape gives the design's stiffness
6  Gravity: self-weight follows the design's density; the run meets its volume
   and doesn't keep the whole (weighted) space solid
7  Several load cases: the objective is the weighted sum of their
   compliances, its gradient matches finite differences, one case in a list
   runs as the case alone, ``case_weights`` balances the cases, and a design
   for bending and a pull is stiffer in the pull than one for bending alone
8  The shape's clean-ups: ``one_piece`` keeps the largest piece,
   ``printable`` hangs a 45° cone under each overhang (only adding), and the
   cleaned distance stays 1-Lipschitz

Run:
    python Tests/run_tests.py issue114_s5_topology
    python Tests/test_issue114_s5_topology.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np

from fluidform.physics import PLA, LoadCase, FixedSupport, Force, Gravity, analyse, solve, voxelise
from fluidform.physics.topology import TopologyProblem, optimise_topology
from fluidform.primitives import Box, Sphere

_results = []


def check(name, ok, detail=""):
    _results.append(bool(ok))
    detail = str(detail)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def cantilever(half=(20.0, 10.0, 1.0)):
    """A plate held on its x = -L face, loaded down at the middle of x = +L."""
    L, H = half[0], half[1]
    space = Box(center=(0, 0, 0), bounds=half)
    case = LoadCase().add(
        FixedSupport(lambda p: p[:, 0] + L - 0.1),
        Force(lambda p: np.maximum(np.abs(p[:, 0] - L) - 0.1, np.abs(p[:, 1]) - max(0.11 * H, 0.6)), (0, -100, 0)))
    return space, case


def unsupported(solid, axis=1):
    """Solid voxels above the first layer with no solid voxel among the five below."""
    s = np.moveaxis(solid, axis, 0)
    p = np.pad(s, ((0, 0), (1, 1), (1, 1)))
    below = np.zeros_like(s)
    for da, db in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):
        below[1:] |= p[:-1, 1 + da:p.shape[1] - 1 + da, 1 + db:p.shape[2] - 1 + db]
    bad = s & ~below
    bad[0] = False
    return int(bad.sum())


def test_sensitivities():
    print("\n1  sensitivities against finite differences")
    space, case = cantilever((6.0, 2.0, 2.0))
    grid, _, _ = voxelise(space, cell=1.0)
    rng = np.random.default_rng(0)
    heavy = LoadCase().add(*case.items, Gravity(g=(0.0, -9810.0 * 2e4, 0.0)))     # ~45 N of self-weight
    for bd, cs in ((None, case), ("+y", case), (None, heavy)):
        prob = TopologyProblem(grid, cs, PLA, 0.4, 1.6, build_direction=bd, solve_tol=1e-12)
        prob.projection.beta = 4.0
        x = np.where(prob.free, rng.uniform(0.2, 0.9, grid.shape), 0.0)
        c, dc, v, dv, *_ = prob.evaluate(x, warm=False)
        worst_c = worst_v = 0.0
        for i in map(tuple, np.argwhere(prob.free)[rng.choice(int(prob.free.sum()), 5, replace=False)]):
            e = 1e-5
            xp, xm = x.copy(), x.copy()
            xp[i] += e
            xm[i] -= e
            cp = prob.evaluate(xp, warm=False)[0]
            cm = prob.evaluate(xm, warm=False)[0]
            vp, vm = prob.volume(prob.physical(xp)), prob.volume(prob.physical(xm))
            worst_c = max(worst_c, abs(dc[i] - (cp - cm) / (2 * e)) / (abs(dc[i]) + 1e-12))
            worst_v = max(worst_v, abs(dv[i] - (vp - vm) / (2 * e)) / (abs(dv[i]) + 1e-12))
        tag = "with the overhang filter" if bd else ("with self-weight" if cs is heavy else "filter and projection")
        check(f"compliance gradient, {tag}", worst_c < 1e-4, f"worst relative error {worst_c:.1e}")
        check(f"volume gradient, {tag}", worst_v < 1e-6, f"worst relative error {worst_v:.1e}")


_FREE = {}


def test_cantilever():
    print("\n2  the classic cantilever")
    space, case = cantilever()
    vf = 0.4
    r = optimise_topology(space, case, PLA, volume_fraction=vf, cell=1.0, filter_radius=2.0, iterations=150)
    _FREE["r"] = r
    d, dom = r.density, r.grid.solid
    print(f"     {r}")
    check("converges", r.converged, f"{r.iterations} iterations")
    check("meets the volume target", abs(r.history[-1]["volume"] - vf) < 0.005, f"{r.history[-1]['volume']:.4f}")
    grey = float(((d > 0.1) & (d < 0.9))[dom].mean())
    check("solid and void, almost no grey", grey < 0.03, f"{grey:.3f} grey")
    s = r.solid()
    mism = float((s != s[:, ::-1, :]).mean())
    check("symmetric about the load's line", mism < 0.02, f"{mism:.3f} of voxels differ from the mirror")
    first, last = r.history[0]["compliance"], r.history[-1]["compliance"]
    check("compliance falls from the uniform start", last < 0.25 * first, f"{first:.4g} -> {last:.4g}")
    # the binary design at full stiffness against the same material spread evenly
    loads = case.rasterise(r.grid)
    full = solve(r.grid, loads, PLA, tol=1e-8).compliance
    binary = solve(r.grid, loads, PLA, stiffness=np.where(s, 1.0, 1e-6), tol=1e-8).compliance
    even = full / vf
    check("the design is stiffer than material spread evenly (about 17% less compliant)", binary < 0.87 * even,
          f"{binary:.4g} vs {even:.4g} N mm")


def test_keep_avoid():
    print("\n3  keep and avoid")
    space, case = cantilever((16.0, 8.0, 1.0))
    hole = Sphere(center=(-4.0, 0.0, 0.0), radius=3.5)
    pad = Box(center=(4.0, 6.5, 0.0), bounds=(2.0, 1.5, 2.0))
    r = optimise_topology(space, case, PLA, volume_fraction=0.4, cell=1.0, filter_radius=2.0,
                          keep=pad, avoid=hole, iterations=60)
    c = r.grid.centres()
    in_hole = np.linalg.norm(c - np.array([-4.0, 0.0, 0.0]), axis=-1) < 3.5
    in_pad = (np.abs(c[..., 0] - 4.0) < 2.0) & (np.abs(c[..., 1] - 6.5) < 1.5)
    check("nothing inside the avoided region", r.density[in_hole & r.grid.solid].max() < 1e-9,
          f"{r.density[in_hole & r.grid.solid].max():.2g}")
    check("the kept region is solid", r.density[in_pad & r.grid.solid].min() > 1 - 1e-9)
    loaded = np.abs(c[..., 0] - 15.5) < 0.6
    loaded &= np.abs(c[..., 1]) < 1.5
    check("the loaded face stays solid", r.density[loaded & r.grid.solid].min() > 1 - 1e-9)


def test_overhang():
    print("\n4  the overhang filter")
    space, case = cantilever()
    r0 = _FREE.get("r") or optimise_topology(space, case, PLA, volume_fraction=0.4, cell=1.0,
                                             filter_radius=2.0, iterations=150)
    n0 = unsupported(r0.solid())
    r = optimise_topology(space, case, PLA, volume_fraction=0.4, cell=1.0, filter_radius=2.0,
                          build_direction="+y", iterations=150)
    print(f"     {r}")
    _FREE["printed"] = r
    s = r.solid()
    n = unsupported(s)
    check("without it the cantilever has overhangs", n0 > 0.02 * r0.solid().sum(), f"{n0} voxels")
    check("with it, every solid voxel rests on one below (45°)", n <= 0.005 * s.sum(), f"{n} of {int(s.sum())}")
    check("and still meets the volume target", abs(r.history[-1]["volume"] - 0.4) < 0.01,
          f"{r.history[-1]['volume']:.4f}")
    check("the price of printability is a little stiffness (about 24% more compliant)",
          r.compliance < 1.35 * r0.compliance,
          f"{r.compliance:.4g} vs {r0.compliance:.4g}")


def test_object():
    print("\n5  the result as a shape")
    r = _FREE.get("r")
    if r is None:
        space, case = cantilever()
        r = optimise_topology(space, case, PLA, volume_fraction=0.4, cell=1.0, filter_radius=2.0, iterations=150)
    obj = r.to_object()
    from fluidform.ir import numpy_eval
    c = r.grid.centres().reshape(-1, 3)
    dist = numpy_eval.evaluate(obj.to_ir(), c).reshape(r.grid.shape)
    from scipy import ndimage
    d = r.density
    # away from the surface (the smoothing rounds convex corners by a fraction of a voxel);
    # the plate is two voxels thick, so away in its plane
    core = ndimage.binary_erosion(d > 0.9, structure=np.ones((3, 3, 1), bool), border_value=0)
    gap = ndimage.binary_erosion((d < 0.1) & r.grid.solid, structure=np.ones((3, 3, 1), bool), border_value=1)
    solid_ok = float((dist[core] < 0).mean())
    void_ok = float((dist[gap] > 0).mean())
    check("negative inside the design's solid", solid_ok > 0.99, f"{solid_ok:.3f} of {int(core.sum())}")
    check("positive inside its voids", void_ok > 0.99, f"{void_ok:.3f} of {int(gap.sum())}")
    far = numpy_eval.evaluate(obj.to_ir(), np.array([[200.0, 0.0, 0.0]]))[0]
    check("positive far outside its grid", far > 0, f"{far:.1f}")
    # 1-Lipschitz: neighbouring samples never differ by more than their spacing
    v, _, sp = r.distance()
    lip = max(float(np.abs(np.diff(v, axis=a)).max() / sp[a]) for a in range(3))
    check("the distance field is 1-Lipschitz", lip <= 1.0 + 1e-6, f"{lip:.3f}")
    space, case = cantilever()
    res = analyse(obj, case, cell=1.0)
    loads = case.rasterise(r.grid)
    binary = solve(r.grid, loads, PLA, stiffness=np.where(r.solid(), 1.0, 1e-6), tol=1e-8).compliance
    check("analysing the shape gives the design's stiffness", abs(res.compliance / binary - 1) < 0.15,
          f"{res.compliance:.4g} vs {binary:.4g} N mm")


def test_gravity():
    print("\n6  gravity")
    space, case = cantilever((16.0, 8.0, 1.0))
    heavy = LoadCase().add(*case.items, Gravity(g=(0.0, -9810.0 * 2e4, 0.0)))
    r = optimise_topology(space, heavy, PLA, volume_fraction=0.4, cell=1.0, filter_radius=2.0, iterations=150)
    print(f"     {r}")
    check("it runs (no density needed on the grid), converges and meets the volume target",
          r.converged and abs(r.history[-1]["volume"] - 0.4) < 0.01, f"{r.history[-1]['volume']:.4f}")
    weight = PLA.density * 1e-9 * r.grid.voxel_volume * 9810.0 * 2e4
    from fluidform.physics.loads import ScaledLoads
    sl = ScaledLoads(heavy, r.grid, PLA)
    solid_weight = -sl.at(r.grid.solid.astype(float)).total_force[1] - 100.0
    check("the whole space weighs rho V g", abs(solid_weight / (weight * r.grid.solid.sum()) - 1) < 1e-9,
          f"{solid_weight:.1f} N")
    grey = float(((r.density > 0.1) & (r.density < 0.9))[r.grid.solid].mean())
    check("solid and void, as without it", grey < 0.08, f"{grey:.3f} grey")


def test_multiple_cases():
    print("\n7  several load cases")
    space, case = cantilever((12.0, 6.0, 1.0))
    L = 12.0
    up = LoadCase("up").add(case.items[0], Force(lambda p: np.maximum(np.abs(p[:, 0] - L) - 0.1, np.abs(p[:, 1]) - 0.7),
                                                 (0, 100, 0)))
    side = LoadCase("pull").add(case.items[0], Force(lambda p: np.abs(p[:, 0] - L) - 0.1, (60, 0, 0)))
    grid, _, _ = voxelise(space, cell=1.0)
    rng = np.random.default_rng(3)
    # the summed objective's gradient, against finite differences
    prob = TopologyProblem(grid, [case, side], PLA, 0.4, 1.6, solve_tol=1e-12, weights=[1.0, 2.5])
    prob.projection.beta = 4.0
    x = np.where(prob.free, rng.uniform(0.2, 0.9, grid.shape), 0.0)
    c, dc, *_ = prob.evaluate(x, warm=False)
    c1, c2 = prob.compliances
    check("the objective is the weighted sum of the cases' compliances", abs(c - (c1 + 2.5 * c2)) < 1e-9 * c,
          f"{c:.5g} = {c1:.5g} + 2.5 x {c2:.5g}")
    worst = 0.0
    for i in map(tuple, np.argwhere(prob.free)[rng.choice(int(prob.free.sum()), 5, replace=False)]):
        e = 1e-5
        xp, xm = x.copy(), x.copy()
        xp[i] += e
        xm[i] -= e
        fd = (prob.evaluate(xp, warm=False)[0] - prob.evaluate(xm, warm=False)[0]) / (2 * e)
        worst = max(worst, abs(dc[i] - fd) / (abs(dc[i]) + 1e-12))
    check("its gradient matches finite differences", worst < 1e-4, f"worst relative error {worst:.1e}")
    # one case in a list is the same run as the case alone
    kw = dict(volume_fraction=0.4, cell=1.0, filter_radius=2.0, iterations=12)
    a = optimise_topology(space, case, PLA, **kw)
    b = optimise_topology(space, [case], PLA, **kw)
    check("one case in a list runs exactly as the case alone",
          np.array_equal(a.density, b.density) and a.compliance == b.compliance)
    from fluidform.physics import case_weights
    w = case_weights(space, [case, up], PLA, cell=1.0)
    check("case_weights: 1 / each case's compliance on the filled space", len(w) == 2 and min(w) > 0
          and abs(w[0] / w[1] - 1.0) < 1e-6, f"{w[0]:.4g}, {w[1]:.4g} (mirror-image loads: equal)")
    # a design for bending and a pull together is stiffer in the pull than one for bending alone
    kw["iterations"] = 80
    w = case_weights(space, [case, side], PLA, cell=1.0)
    both = optimise_topology(space, [case, side], PLA, weights=w, **kw)
    bend = optimise_topology(space, case, PLA, **kw)
    check("the result carries every case's last solve and history",
          both.feas is not None and len(both.feas) == 2 and len(both.history[-1]["compliances"]) == 2)
    loads_side = side.rasterise(bend.grid)
    stiff = lambda r: solve(r.grid, loads_side, PLA, stiffness=np.where(r.solid(), 1.0, 1e-6), tol=1e-8).compliance
    cs_both, cs_bend = stiff(both), stiff(bend)
    check("designed for both, it is stiffer in the pull than the design for bending alone",
          cs_both < 0.95 * cs_bend, f"pull compliance {cs_both:.4g} vs {cs_bend:.4g} N mm")
    s = both.solid()
    check("and stays mirror-symmetric", float((s != s[:, ::-1, :]).mean()) < 0.03)
    for bad, msg in (([], "no cases"), ([case, "x"], "not a LoadCase")):
        try:
            optimise_topology(space, bad, PLA, volume_fraction=0.4, cell=2.0, iterations=1)
            check(f"rejects {msg}", False)
        except (ValueError, TypeError):
            check(f"rejects {msg}", True)
    try:
        optimise_topology(space, [case, up], PLA, volume_fraction=0.4, cell=2.0, iterations=1, weights=[1.0])
        check("rejects a weight count that doesn't match", False)
    except ValueError:
        check("rejects a weight count that doesn't match", True)


def test_clean_ups():
    print("\n8  the shape's clean-ups: one piece, printable")
    from scipy import ndimage
    from fluidform.physics.topology import _fill_overhangs, _largest_piece
    m = np.zeros((12, 12, 12), bool)
    m[2:6, 2:6, 2:6] = True
    m[8:10, 8:10, 8:10] = True
    one = _largest_piece(m)
    check("_largest_piece keeps the largest piece only", one.sum() == 64 and not one[8:10, 8:10, 8:10].any(),
          f"{int(one.sum())} voxels")
    # a 7 x 7 slab floating at y = 9: the fill hangs a 45 degree pyramid under it
    f = np.zeros((11, 12, 11), bool)
    f[2:9, 9, 2:9] = True
    filled = _fill_overhangs(f, 1, 1)
    check("_fill_overhangs only adds", bool((filled | f).sum() == filled.sum() and filled.sum() > f.sum()))
    check("and leaves every voxel on one of the five below", unsupported(filled[:, 6:, :]) == 0,
          f"{int(filled.sum() - f.sum())} voxels added")
    widths = [int(filled[:, y, 5].sum()) for y in (9, 8, 7, 6)]
    check("narrowing one voxel a side per layer (45°)", widths == [7, 5, 3, 1], f"{widths}")
    flipped = _fill_overhangs(f[:, ::-1, :], 1, -1)[:, ::-1, :]
    check("built along -y it hangs the same way, mirrored", bool((flipped == filled).all()))
    # on a result: printable needs a build direction, and keeps the shape's distance 1-Lipschitz
    r = _FREE.get("r")
    if r is not None:
        try:
            r.distance(printable=True)
            check("printable without a build direction is refused", False)
        except ValueError:
            check("printable without a build direction is refused", True)
    p = _FREE.get("printed")
    if p is not None:
        v0, _, _ = p.distance()
        v, _, sp = p.distance(one_piece=True, printable=True)
        lip = max(float(np.abs(np.diff(v, axis=a)).max() / sp[a]) for a in range(3))
        check("the cleaned field is 1-Lipschitz", lip <= 1.0 + 1e-6, f"{lip:.3f}")
        n = ndimage.label(v < 0)[1]
        check("in one piece", n == 1, f"{n}")
        grew = float(((v < 0) & ~(v0 < 0)).mean())
        check("changing the shape by little", grew < 0.02, f"{100 * grew:.2f}% of the samples")


if __name__ == "__main__":
    test_sensitivities()
    test_cantilever()
    test_keep_avoid()
    test_overhang()
    test_object()
    test_gravity()
    test_multiple_cases()
    test_clean_ups()
    failed = _results.count(False)
    print(f"\n{len(_results) - failed}/{len(_results)} checks passed")
    sys.exit(1 if failed else 0)
