#!/usr/bin/env python3
"""
test_issue114_s4_lattice.py — Issue #114 S4: stress-graded lattices
===================================================================
``fluidform.physics.lattice``: homogenised lattice properties and grading.

1  Density curve: a skeletal lattice runs from empty at thickness 0 to solid,
   monotonically; a sheet lattice reaches below half full only at negative
   thickness
2  Periodic homogenisation: a solid cell gives back E and nu exactly and a
   stress factor of 1; a lattice cell's stiffness converges with resolution
   and lies above a finite block of the same lattice (whose cut outer cells
   are softer); the gyroid refits to the stored table
3  Grading a cantilever block: converges, reaches the target safety (1st
   percentile) without overshooting much, densest at the root's top and
   bottom fibres, lightest at the neutral axis and the tip, lighter than solid
4  An overload the density range can't carry is reported not feasible; a
   skin is kept solid
5  The graded part as a shape: its solid fraction follows the graded density,
   region by region
6  Kept regions are solid in the exported part, as in the analysis: an
   object's own shape, a callable's kept voxels
7  lattice_fit's cache is keyed on the fit's settings and the material's
   Poisson's ratio; grade_lattice fits for its own material
8  Gravity: graded with self-weight scaled by the graded density

Run:
    python Tests/run_tests.py issue114_s4_lattice
    python Tests/test_issue114_s4_lattice.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np

from fluidform.infills import Gyroid, SchwarzP
from fluidform.physics import PETG, PLA, LoadCase, FixedSupport, Force, Gravity, VoxelGrid, solve
from fluidform.physics import lattice as lattice_mod
from fluidform.physics.lattice import (FITTED, _cell_solve, _distance, _local, _periodic_solid, density_curve,
                                       fit_lattice, grade_lattice, lattice_fit)
from fluidform.primitives import Box

_results = []


def check(name, ok, detail=""):
    _results.append(bool(ok))
    detail = str(detail)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def test_density_curve():
    print("\n1  density curve")
    t, rho = density_curve(Gyroid(period=1.0, thickness=0.3))
    check("skeletal: empty at thickness 0", t[0] == 0.0 and rho[0] < 0.01, f"{rho[0]:.3f}")
    check("skeletal: solid at the top", rho[-1] > 0.98, f"{rho[-1]:.3f}")
    check("monotonic", bool(np.all(np.diff(rho) >= 0)))
    ts, rs = density_curve(Gyroid(period=1.0, thickness=0.3, lattice_type="sheet"))
    half = float(np.interp(0.0, ts, rs))
    check("sheet: half full at thickness 0, emptier below", abs(half - 0.5) < 0.02 and ts[0] < 0,
          f"{half:.3f} at 0, from t = {ts[0]:.2f}")


def test_homogenisation():
    print("\n2  periodic homogenisation")
    L = Gyroid(period=1.0, thickness=0.3)
    rho, e, k, nu = _cell_solve(L, 5.0, 12, PLA)
    check("a solid cell gives back E, nu and a stress factor of 1",
          rho == 1.0 and abs(e - 1) < 1e-9 and abs(k - 1) < 1e-9 and abs(nu - PLA.poisson_ratio) < 1e-9,
          f"E*/E {e:.6f}, factor {k:.6f}, nu {nu:.4f}")
    fit = lattice_fit(L)
    th = float(fit.thickness(0.3))
    lo = _cell_solve(L, th, 32, PLA)
    hi = _cell_solve(L, th, 48, PLA)
    # each against the law at its own sampled density (sampling moves the density a little)
    q_lo, q_hi = lo[1] / float(fit.stiffness(lo[0])), hi[1] / float(fit.stiffness(hi[0]))
    check("converges with resolution", abs(q_lo / q_hi - 1) < 0.06,
          f"E*/E {lo[1]:.4f} at 32 (density {lo[0]:.3f}), {hi[1]:.4f} at 48 ({hi[0]:.3f})")
    # a 2 x 2 x 2 block of the same lattice, rollers on three faces and pulled on the fourth
    n, P = 2 * 20, 1.0
    idx = np.stack(np.meshgrid(*[np.arange(n)] * 3, indexing="ij"), -1).reshape(-1, 3)
    solid = (_distance(_local(L, th), (idx + 0.5) * (2 * P / n)) <= 0).reshape((n,) * 3)
    solid = _periodic_solid(solid)
    g = VoxelGrid(solid, (0, 0, 0), 2 * P / n)
    F = 4.0
    case = LoadCase().add(FixedSupport(lambda p: p[:, 0], dofs="x"), FixedSupport(lambda p: p[:, 1], dofs="y"),
                          FixedSupport(lambda p: p[:, 2], dofs="z"), Force(lambda p: 2.0 - p[:, 0], (F, 0, 0)))
    r = solve(g, case.rasterise(g), PLA, tol=1e-6)
    e_block = (F / 4.0) / (r.compliance / F / 2.0) / PLA.youngs_modulus
    check("the endless lattice is stiffer than a finite block of it", hi[1] > e_block > 0.4 * hi[1],
          f"periodic {hi[1]:.4f}, block {e_block:.4f}")
    re = fit_lattice(L, densities=(0.2, 0.36), cells=32)
    C, nn, A, b = FITTED[("Gyroid", 0, False)]
    for r_ in (0.2, 0.36):
        s_fit, s_re = C * r_ ** nn, re.C * r_ ** re.n
        f_fit, f_re = A * r_ ** -b, re.A * r_ ** -re.b
        check(f"the gyroid refits to the stored table at density {r_}",
              abs(s_re / s_fit - 1) < 0.08 and abs(f_re / f_fit - 1) < 0.15,
              f"E*/E {s_re:.4f} vs {s_fit:.4f}, factor {f_re:.2f} vs {f_fit:.2f}")


def block_case(force=100.0):
    block = Box(center=(0, 0, 0), bounds=(40, 10, 10))
    case = LoadCase().add(FixedSupport(lambda p: p[:, 0] + 39.9),
                          Force(lambda p: 39.9 - p[:, 0], (0, -force, 0)))
    return block, case


_G = {}


def test_grading():
    print("\n3  grading a cantilever block")
    block, case = block_case(100.0)
    g = grade_lattice(block, Gyroid(period=6.0, thickness=0.5), case, PLA, safety=2.0,
                      density_range=(0.1, 0.6), resolution=48)
    _G["g"] = g
    print(f"     {g}")
    s1 = g.safety_percentile(1.0)
    check("converges", g.converged, f"{len(g.history)} analyses")
    check("reaches the target safety", g.feasible and s1 >= 0.95 * 2.0, f"{s1:.2f}")
    check("without overshooting much (fully stressed)", s1 < 1.35 * 2.0, f"{s1:.2f}")
    d = g.density
    nx, ny, nz = d.shape
    root_fibres = d[1:4, [0, 1, ny - 2, ny - 1], :].mean()
    root_axis = d[1:4, ny // 2 - 1:ny // 2 + 1, :].mean()
    tip = d[-4:, :, :].mean()
    check("densest at the root's top and bottom fibres", root_fibres > 1.5 * root_axis,
          f"{root_fibres:.2f} vs {root_axis:.2f} at the neutral axis")
    check("lightest towards the tip", tip < 0.6 * root_fibres, f"{tip:.2f}")
    check("lighter than solid", g.mass_fraction < 0.4, f"{g.mass_fraction:.2f} of solid")


def test_limits():
    print("\n4  limits and the skin")
    block, case = block_case(400.0)
    g = grade_lattice(block, SchwarzP(period=6.0, thickness=0.5), case, PLA, safety=2.0,
                      density_range=(0.1, 0.4), resolution=32, iterations=8)
    check("an overload is reported not feasible", not g.feasible, f"safety {g.safety_percentile():.2f}")
    block, case = block_case(100.0)
    g = grade_lattice(block, Gyroid(period=6.0, thickness=0.5), case, PLA, safety=2.0, skin=1.5,
                      density_range=(0.1, 0.6), resolution=32)
    d = g.density
    check("the skin is solid", bool(np.all(d[:, 0, :] == 1.0) and np.all(d[:, -1, :] == 1.0)))
    check("and carries load, so the core is lighter than without one",
          g.density[g.grid.solid & ~g.solid].mean() < _G["g"].density[_G["g"].grid.solid].mean(),
          f"{g.density[g.grid.solid & ~g.solid].mean():.2f}")
    try:
        grade_lattice(block, Gyroid(period=6.0, thickness=0.5, lattice_type="sheet"), case, PLA)
        check("a sheet lattice is refused", False)
    except ValueError:
        check("a sheet lattice is refused", True)


def test_shape():
    print("\n5  the graded part as a shape")
    g = _G["g"]
    obj = g.to_object()
    from fluidform.ir import numpy_eval
    grid = g.grid
    # sample each half-period block finely and compare its solid fraction with the graded density
    rng = np.random.default_rng(3)
    errs = []
    for x0 in (-36.0, -12.0, 12.0, 30.0):
        for y0 in (-7.0, 0.0, 7.0):
            pts = np.array([x0, y0, 0.0]) + rng.uniform(-3, 3, (6000, 3))
            frac = float((numpy_eval.evaluate(obj.to_ir(), pts) <= 0).mean())
            i = np.clip(((pts - grid.origin) / grid.cell).astype(int), 0, np.array(grid.shape) - 1)
            want = float(g.density[i[:, 0], i[:, 1], i[:, 2]].mean())
            errs.append(abs(frac - want))
    check("its solid fraction follows the graded density, region by region", max(errs) < 0.06,
          f"worst difference {max(errs):.3f}")
    far = numpy_eval.evaluate(obj.to_ir(), np.array([[100.0, 0.0, 0.0]]))[0]
    check("empty outside the part", far > 0, f"{far:.1f}")


def test_keep():
    print("\n6  kept regions are solid in the part")
    from fluidform.ir import numpy_eval
    block, case = block_case(100.0)
    boss = Box(center=(0.0, 0.0, 0.0), bounds=(6.0, 6.0, 6.0))            # a 12 mm boss
    ball = lambda p: np.linalg.norm(p - np.array([25.0, 0.0, 0.0]), axis=1) - 5.0   # noqa: E731
    g = grade_lattice(block, Gyroid(period=6.0, thickness=0.5), case, PLA, keep=[boss, ball],
                      density_range=(0.1, 0.6), resolution=32)
    tree = g.to_object().to_ir()
    rng = np.random.default_rng(5)
    pts = rng.uniform(-5.99, 5.99, (20000, 3))
    frac = float((numpy_eval.evaluate(tree, pts) <= 0).mean())
    check("a kept object is solid throughout", frac == 1.0, f"{frac:.4f} solid")
    grid = g.grid
    check("its voxels are solid in the analysis", bool(g.solid[g.keep_mask].all()) and g.keep_mask.any())
    # points throughout the voxels the callable kept (solid in the analysis)
    vox = np.argwhere(g.keep_voxel_mask)
    pts = grid.origin + (vox[rng.integers(0, len(vox), 20000)] + rng.uniform(0.02, 0.98, (20000, 3))) * grid.cell
    frac = float((numpy_eval.evaluate(tree, pts) <= 0).mean())
    check("a kept callable's voxels are solid throughout", frac == 1.0 and len(vox) > 0,
          f"{frac:.4f} solid over {len(vox)} voxels")
    g.keep, g.keep_voxel_mask = (), None          # the part as it was exported before kept regions were joined
    old = float((numpy_eval.evaluate(g.ir(), rng.uniform(-5.99, 5.99, (20000, 3))) <= 0).mean())
    check("(without joining them the boss would be lattice)", old < 0.8, f"{old:.2f} solid")


def test_fit_cache():
    print("\n7  lattice_fit's cache")
    saved = dict(lattice_mod._FITS)
    calls = []
    real = lattice_mod.fit_lattice
    lattice_mod.fit_lattice = lambda unit, **kw: calls.append(kw) or real(unit, **kw)
    try:
        lattice_mod._FITS.clear()
        L = SchwarzP(period=4.0, thickness=0.5)
        coarse = lattice_fit(L, densities=(0.2, 0.36), cells=16)
        stored = lattice_fit(L)
        check("a coarse fit doesn't stand in for the default one",
              len(calls) == 1 and (stored.C, stored.n, stored.A, stored.b) == FITTED[("SchwarzP", 0, False)]
              and coarse.C != stored.C, f"{len(calls)} fits")
        petg = lattice_fit(L, PETG, densities=(0.2, 0.36), cells=16)
        check("another Poisson's ratio is fitted for it", len(calls) == 2
              and calls[-1]["material"] is PETG and petg.C != coarse.C, f"C {petg.C:.4f} vs {coarse.C:.4f}")
        again = lattice_fit(SchwarzP(period=9.0, thickness=0.2), PETG, densities=(0.2, 0.36), cells=16)
        check("and cached for it (any period)", len(calls) == 2 and again.C == petg.C and again.period == 9.0)
        block, case = block_case(100.0)
        lattice_mod._FITS[("SchwarzP", 0, False, round(PETG.poisson_ratio, 6), lattice_mod._DENSITIES, 48)] = petg
        g = grade_lattice(block, L, case, PETG, resolution=16, iterations=1)
        check("grade_lattice fits for its own material", g.fit is not None and g.fit.C == petg.C and len(calls) == 2)
    finally:
        lattice_mod.fit_lattice = real
        lattice_mod._FITS.clear()
        lattice_mod._FITS.update(saved)


def test_gravity():
    print("\n8  gravity")
    block, case = block_case(100.0)
    heavy = LoadCase().add(*case.items, Gravity(g=(0.0, -9810.0 * 500, 0.0)))   # 500 g: a weight that matters
    g0 = _G["g"]
    g = grade_lattice(block, Gyroid(period=6.0, thickness=0.5), heavy, PLA, safety=2.0,
                      density_range=(0.1, 0.6), resolution=48)
    print(f"     {g}")
    w_full = PLA.density * 1e-9 * 80 * 20 * 20 * 9810.0 * 500             # N, were it solid
    check("it grades (no density needed on the grid)", g.feasible, f"safety {g.safety_percentile():.2f}")
    check("self-weight adds to the load: a denser part", g.mass_fraction > g0.mass_fraction + 0.01,
          f"mass {g.mass_fraction:.3f} vs {g0.mass_fraction:.3f} of solid ({w_full:.0f} N if solid)")
    from fluidform.physics.loads import ScaledLoads
    sl = ScaledLoads(heavy, g.grid, PLA)
    weight = -sl.at(np.where(g.solid, 1.0, g.density)).total_force[1] - 100.0
    want = PLA.density * 1e-9 * g.grid.voxel_volume * 9810.0 * 500 * float(g.density[g.grid.solid].sum())
    check("each voxel weighs its graded density", abs(weight / want - 1) < 1e-9, f"{weight:.1f} N vs {want:.1f} N")


if __name__ == "__main__":
    test_density_curve()
    test_homogenisation()
    test_grading()
    test_limits()
    test_shape()
    test_keep()
    test_fit_cache()
    test_gravity()
    failed = _results.count(False)
    print(f"\n{len(_results) - failed}/{len(_results)} checks passed")
    sys.exit(1 if failed else 0)
