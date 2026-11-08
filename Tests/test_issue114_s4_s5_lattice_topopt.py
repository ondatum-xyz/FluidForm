#!/usr/bin/env python3
"""
test_issue114_s4_s5_lattice_topopt.py — Issue #114 S4 + S5: graded lattices and topology optimisation
====================================================================================================
CPU backend, float64, tiny models: what is checked is the maths (sheet fractions, unit-cell bounds,
adjoint gradients against finite differences, constraints met), not a design.

1  Sheet lattice: the tabulated threshold gives the asked-for relative density; the three TPMS differ
2  Unit-cell homogenisation: symmetric C, cubic, bounded by Voigt, stiffness rises with density, stress amplified
3  Gibson-Ashby fit: exponent in a sane range, laws are monotone
4  SIMP: sensitivities against finite differences, volume budget met, compliance below the uniform start
5  Graded lattice: compliance and stress-constraint gradients against finite differences, mass budget met

Run:
    python Tests/run_tests.py issue114_s4_s5_lattice_topopt
    python Tests/test_issue114_s4_s5_lattice_topopt.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import taichi as ti

ti.init(arch=ti.cpu, offline_cache=True)

import numpy as np

from fluidform.physics import TI6AL4V, GibsonAshby, homogenise, fit_gibson_ashby, SIMP, DesignDomain, CaseLoads, GradedLatticeOptimiser
from fluidform.physics import lattice as lat
from fluidform.physics.topopt import cone_filter, cone_filter_transpose

PASS = "\033[32mPASS\033[0m"
FAIL = "\033[31mFAIL\033[0m"
_failures = 0


def _assert(cond, label, detail=""):
    global _failures
    if cond:
        print(f"  {PASS} {label}")
    else:
        _failures += 1
        print(f"  {FAIL} {label}  {detail}")


def test_sheet():
    print("\n1  Sheet lattice")
    for kind in lat.TPMS:
        for rho in (0.2, 0.5):
            frac = float(lat.unit_cell(kind, rho, 48).mean())
            _assert(abs(frac - rho) < 0.02, f"{kind} at rho {rho}: voxelised fraction {frac:.3f}")
    a = lat.unit_cell("gyroid", 0.3, 24)
    b = lat.unit_cell("schwarz_p", 0.3, 24)
    _assert((a != b).any(), "gyroid and Schwarz P are different surfaces")
    _assert(abs(lat.mean_wall("gyroid", 0.3, 10.0) - 0.3 * 10.0 / 3.091) < 1e-9, "mean wall = rho x period / area coefficient")


def test_homogenisation():
    print("\n2  Unit-cell homogenisation (gyroid)")
    Es, Gs = TI6AL4V.youngs_modulus, TI6AL4V.shear_modulus
    cells = [homogenise("gyroid", r, TI6AL4V, n=20) for r in (0.25, 0.5)]
    c = cells[0]
    _assert(c.converged and cells[1].converged, "periodic solves converged")
    _assert(np.allclose(c.C, c.C.T, rtol=1e-4, atol=1e-3 * np.abs(c.C).max() * 1e-3), "C is symmetric")
    _assert(abs(c.C[0, 0] - c.C[1, 1]) < 0.03 * c.C[0, 0] and abs(c.C[1, 1] - c.C[2, 2]) < 0.03 * c.C[0, 0],
            "cubic symmetry: C11 = C22 = C33 to 3 %", f"{c.C[0, 0]:.0f} {c.C[1, 1]:.0f} {c.C[2, 2]:.0f}")
    _assert(all(0 < x.E / Es < x.rho for x in cells), "E/Es below the Voigt bound rho", f"{[x.E / Es for x in cells]}")
    _assert(cells[1].E > cells[0].E and cells[1].G > cells[0].G, "stiffer at higher density")
    _assert(all(0.0 < x.nu < 0.5 for x in cells), "Poisson ratio in range", f"{[x.nu for x in cells]}")
    _assert(all(x.k_stress > 1.0 for x in cells) and cells[0].k_stress > cells[1].k_stress,
            "wall stress exceeds the macroscopic stress, more so at low density", f"{[x.k_stress for x in cells]}")


def test_fit():
    print("\n3  Gibson-Ashby fit")
    law = fit_gibson_ashby("gyroid", (0.25, 0.4, 0.6), TI6AL4V, n=20)
    _assert(1.0 < law.n_E < 3.0, f"E exponent {law.n_E:.2f} between 1 and 3")
    _assert(0.0 < law.C_E < 1.5, f"E prefactor {law.C_E:.2f}")
    r = np.array([0.3, 0.45, 0.6])
    _assert(np.all(np.diff(law.E_rel(r)) > 0) and np.all(np.diff(law.k(r)) < 0), "E rises and k falls with density")
    _assert(np.allclose(GibsonAshby.from_dict(law.to_dict()).E_rel(r), law.E_rel(r)), "round-trips through a dict")
    _assert(abs(law.dE_rel(0.4) - (law.E_rel(0.4 + 1e-6) - law.E_rel(0.4 - 1e-6)) / 2e-6) < 1e-4 * law.dE_rel(0.4),
            "analytic dE/drho matches")


def _cantilever_problem(nx=12, ny=4, nz=2, h=1.0, fz=-200.0):
    dom = DesignDomain(np.ones((nx, ny, nz), bool))
    f = np.zeros((nx + 1, ny + 1, nz + 1, 3))
    f[-1, :, :, 1] = fz / ((ny + 1) * (nz + 1))
    fixed = np.zeros(f.shape, bool)
    fixed[0] = True
    return dom, [CaseLoads("tip", f, fixed)]


def test_simp():
    print("\n4  SIMP")
    dom, cases = _cantilever_problem()
    vol = 0.4 * dom.design.sum()
    s = SIMP(dom, 1.0, TI6AL4V, cases, vol, radius=1.5, solver_kwargs=dict(precision="f64", multigrid=False))
    s.tol = 1e-8
    rng = np.random.default_rng(0)
    rho = 0.3 + 0.2 * rng.random(dom.shape)
    # sensitivity: dJ/drho through the filter (no projection) vs finite differences
    def J(r):
        filt = cone_filter(r, s.radius, dom.design)
        st = s.stiffness(filt)
        return s._solve_all(st)[0].compliance
    filt = cone_filter(rho, s.radius, dom.design)
    res = s._solve_all(s.stiffness(filt))
    dJ = -s.penal * (1 - s.emin) * filt ** (s.penal - 1) * res[0].energy_unit
    dJ = cone_filter_transpose(dJ, s.radius, dom.design)
    idx = (6, 2, 1)
    e = 1e-5
    rp, rm = rho.copy(), rho.copy()
    rp[idx] += e
    rm[idx] -= e
    fd = (J(rp) - J(rm)) / (2 * e)
    _assert(abs(fd - dJ[idx]) < 2e-3 * abs(fd), "compliance sensitivity matches finite differences", f"{fd} vs {dJ[idx]}")
    s2 = SIMP(dom, 1.0, TI6AL4V, cases, vol, radius=1.5, solver_kwargs=dict(precision="f64", multigrid=False))
    s2.tol = 1e-6
    r = s2.run(25, beta_schedule=((0, 0.0), (15, 4.0)), verbose=False)
    h = r.history
    _assert(abs(h[-1]["volume"] - vol) < 0.02 * vol, "volume budget met", f"{h[-1]['volume']} vs {vol}")
    _assert(h[-1]["J"] < 0.8 * h[0]["J"], "compliance drops against the uniform start", f"{h[0]['J']:.1f} -> {h[-1]['J']:.1f}")
    thr = r.threshold
    kept = (r.filtered >= thr).sum()
    _assert(abs(kept - vol) <= 1.0, "threshold gives exactly the budgeted element count", f"{kept} vs {vol}")


def test_graded():
    print("\n5  Graded lattice")
    law = GibsonAshby("gyroid", C_E=0.7, n_E=1.6, C_G=0.6, n_G=1.6, k_a=1.0, k_m=1.0, nu=0.3, rho_range=(0.2, 0.7))
    dom, cases = _cantilever_problem(nx=10, ny=4, nz=2)
    skin = np.zeros(dom.shape)
    skin[:, 0, :] = 0.3
    mass = (0.5 * dom.design.sum() + 0.3 * skin.sum() * 0.5) * 1.0
    g = GradedLatticeOptimiser(dom, 1.0, TI6AL4V, cases, law, skin, mass_volume=mass, rho_bounds=(0.25, 0.65),
                               safety_factor=1.5, radius=1.2, solver_kwargs=dict(precision="f64", multigrid=False))
    g.tol = 1e-9
    rng = np.random.default_rng(2)
    rho = 0.35 + 0.2 * rng.random(dom.shape)
    ev = g.evaluate(rho)
    idx = (4, 2, 1)
    e = 1e-5
    rp, rm = rho.copy(), rho.copy()
    rp[idx] += e
    rm[idx] -= e
    ep, em = g.evaluate(rp, with_gradient=False), g.evaluate(rm, with_gradient=False)
    fdJ = (ep["J"] - em["J"]) / (2 * e)
    _assert(abs(fdJ - ev["dJ"][idx]) < 5e-3 * abs(fdJ), "compliance gradient matches finite differences", f"{fdJ} vs {ev['dJ'][idx]}")
    fdG = (ep["pnorm"] - em["pnorm"]) / (2 * e) * ev["c"]
    _assert(abs(fdG - ev["dG"][idx]) < 2e-2 * abs(fdG), "p-norm stress gradient (adjoint) matches finite differences",
            f"{fdG} vs {ev['dG'][idx]}")
    g2 = GradedLatticeOptimiser(dom, 1.0, TI6AL4V, cases, law, skin, mass_volume=mass, rho_bounds=(0.25, 0.65),
                                safety_factor=1.5, radius=1.2, solver_kwargs=dict(precision="f64", multigrid=False))
    r = g2.run(12, verbose=False)
    _assert(abs(r.mass_volume - mass) < 0.01 * mass, "mass budget met", f"{r.mass_volume} vs {mass}")
    _assert(r.history[-1]["J"] < r.history[0]["J"], "compliance drops", f"{r.history[0]['J']:.1f} -> {r.history[-1]['J']:.1f}")
    _assert(r.rho_filtered[dom.design].min() >= 0.25 - 1e-9 and r.rho_filtered[dom.design].max() <= 0.65 + 1e-9, "density within bounds")


if __name__ == "__main__":
    for t in (test_sheet, test_homogenisation, test_fit, test_simp, test_graded):
        t()
    print()
    if _failures:
        print(f"{_failures} check(s) failed")
        sys.exit(1)
    print("all checks passed")
