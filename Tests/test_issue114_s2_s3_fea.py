#!/usr/bin/env python3
"""
test_issue114_s2_s3_fea.py — Issue #114 S2 + S3: voxel finite elements and their validation
===========================================================================================
The solver (``fluidform.physics.fea``) is checked against quantities known in
closed form, on the CPU backend in float64, at the small sizes CI can afford.
``fluidform.physics.validation`` runs the same benchmarks at the sizes the
bracket case study uses.

1  Element matrix: symmetric, six rigid-body modes, constant-strain patch test
2  Uniform tension: a bar under end load has uniform stress and Poisson contraction
3  Preconditioners: multigrid and Jacobi PCG give the same answer, multigrid in far fewer iterations
4  Cantilever against Euler-Bernoulli: deflection and bending stress, and convergence with resolution
5  Plate with a hole: stress concentration against Kirsch / Peterson, converging with resolution
6  Thick cylinder against Lame: bore displacement and hoop stress, converging with resolution
7  Periodic unit cell: a solid cell returns the material's E and nu; a half-empty one is softer
8  Stress adjoint helpers: d(vm)/du against finite differences

Run:
    python Tests/run_tests.py issue114_s2_s3_fea
    python Tests/test_issue114_s2_s3_fea.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import taichi as ti

ti.init(arch=ti.cpu, offline_cache=True)

import numpy as np

from fluidform.physics import TI6AL4V, VoxelFEA
from fluidform.physics import validation as val
from fluidform.physics.fea import elasticity_matrix, hex8_stiffness, _b_matrix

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


def test_element():
    print("\n1  Element matrix")
    E, nu = 1000.0, 0.3
    K = hex8_stiffness(E, nu, 2.0)
    _assert(np.allclose(K, K.T, atol=1e-9 * np.abs(K).max()), "symmetric")
    w = np.linalg.eigvalsh(K)
    _assert(int((w < 1e-8 * w.max()).sum()) == 6, "exactly six zero-energy (rigid-body) modes",
            f"{int((w < 1e-8 * w.max()).sum())}")
    # constant strain: u = eps x gives the nodal forces of a uniformly stressed cube
    h = 2.0
    eps = np.array([1e-3, -0.4e-3, 0.2e-3, 0.0, 0.0, 0.0])
    u = np.zeros(24)
    for m in range(8):
        x = np.array([(m >> 2) & 1, (m >> 1) & 1, m & 1]) * h
        u[3 * m:3 * m + 3] = eps[:3] * x
    f = K @ u
    sig = elasticity_matrix(E, nu) @ eps
    # force on the x = h face nodes is sigma_xx * area / 4 each (consistent loads on a uniform stress)
    fx = sum(f[3 * m] for m in range(8) if (m >> 2) & 1)
    _assert(abs(fx - sig[0] * h * h) < 1e-6 * abs(sig[0] * h * h), "patch test: face force = stress x area",
            f"{fx} vs {sig[0] * h * h}")


def test_bar():
    print("\n2  Uniform tension")
    n = 8
    h = 1.0
    st = np.ones((n, n, 2 * n))
    f = np.zeros((n + 1, n + 1, 2 * n + 1, 3))
    fixed = np.zeros(f.shape, bool)
    fixed[:, :, 0, 2] = True
    fixed[0, 0, 0, :] = True
    fixed[-1, 0, 0, 1] = True
    P = 1000.0
    w = np.ones((n + 1, n + 1))                      # consistent nodal loads: edges half, corners a quarter
    w[[0, -1], :] *= 0.5
    w[:, [0, -1]] *= 0.5
    f[:, :, -1, 2] = P * w / w.sum()
    fea = VoxelFEA(st, h, TI6AL4V, precision="f64")
    res = fea.solve(f, fixed, tol=1e-8)
    s = P / (n * n)
    _assert(res.converged, "converged", f"res {res.residual:.1e}")
    sz = res.stress[..., 2]
    _assert(np.allclose(sz, s, rtol=1e-4), "sigma_zz = P / A in every element", f"{sz.min()} {sz.max()}")
    L = 2 * n
    tip = res.u[:, :, -1, 2].mean()
    _assert(abs(tip - s * L / TI6AL4V.youngs_modulus) < 1e-4 * s * L / TI6AL4V.youngs_modulus, "end displacement = sigma L / E")
    lat = res.u[-1, 0, -1, 0] - res.u[0, 0, -1, 0]
    _assert(abs(lat + TI6AL4V.poisson_ratio * s / TI6AL4V.youngs_modulus * n) < 1e-3 * abs(lat), "Poisson contraction")
    _assert(abs(res.compliance - P * tip) < 1e-4 * P * tip, "compliance = f . u = P u")
    en = res.energy_unit.sum()
    _assert(abs(en - res.compliance) < 1e-4 * res.compliance, "sum of element energies = compliance")


def test_preconditioners():
    print("\n3  Multigrid vs Jacobi")
    n = 16
    rng = np.random.default_rng(1)
    st = np.ones((2 * n, n, n))
    st[n // 2:n // 2 + 3, 4:12, 4:12] = 0.0                         # a hole through the beam
    f = np.zeros((2 * n + 1, n + 1, n + 1, 3))
    f[-1, :, :, 1] = -50.0 / (n + 1) ** 2
    fixed = np.zeros(f.shape, bool)
    fixed[0] = True
    a = VoxelFEA(st, 1.0, TI6AL4V, multigrid=True, precision="f64").solve(f, fixed, tol=1e-9)
    b = VoxelFEA(st, 1.0, TI6AL4V, multigrid=False, precision="f64").solve(f, fixed, tol=1e-9, max_iter=20000)
    _assert(a.converged and b.converged, "both converge", f"mg {a.residual:.1e} jacobi {b.residual:.1e}")
    _assert(abs(a.compliance - b.compliance) < 1e-6 * b.compliance, "same compliance", f"{a.compliance} {b.compliance}")
    _assert(a.iterations * 4 < b.iterations, "multigrid needs under a quarter of the iterations",
            f"{a.iterations} vs {b.iterations}")
    pad = VoxelFEA(st[:31], 1.0, TI6AL4V, multigrid=True, precision="f64")
    _assert(pad.shape == (31, n, n) and pad.pshape[0] % 2 == 0, "odd grids are padded internally, results cropped")


def test_cantilever():
    print("\n4  Cantilever, Euler-Bernoulli")
    rs = [val.cantilever(n) for n in (2, 4, 8)]
    errs = [abs(r["error_pct"]) for r in rs]
    _assert(all(r["converged"] for r in rs), "converged at every resolution")
    _assert(errs[2] < 0.6 and errs[0] < 2.0, "tip deflection within 2 % at 2 voxels deep, 0.6 % at 8",
            f"{[round(e, 2) for e in errs]}")
    _assert(errs[0] > errs[1] > errs[2], "error falls with resolution")
    _assert(all(abs(r["stress_error_pct"]) < 1.5 for r in rs), "surface bending stress within 1.5 %",
            f"{[round(r['stress_error_pct'], 2) for r in rs]}")


def test_plate():
    print("\n5  Plate with a hole")
    rs = [val.plate_with_hole(n) for n in (6, 12)]
    _assert(all(r["converged"] for r in rs), "converged")
    _assert(all(abs(r["far_field_error_pct"]) < 0.5 for r in rs), "far-field stress equals the applied stress")
    e = [abs(r["error_pct"]) for r in rs]
    _assert(e[1] < e[0] and e[1] < 10.0, "hole-edge stress within 10 % at 12 voxels per radius, improving",
            f"{[round(x, 1) for x in e]}")
    _assert(rs[1]["kt_computed"] > 2.3 and rs[1]["kt_computed"] < 3.0, "Kt about 2.5 to 3 (Kirsch's 3 for an infinite plate)",
            f"{rs[1]['kt_computed']:.2f}")
    _assert(all(r["field_mean_abs_error_pct"] < 6.0 for r in rs), "stress field within 6 % of Kirsch away from the wall",
            f"{[round(r['field_mean_abs_error_pct'], 1) for r in rs]}")


def test_cylinder():
    print("\n6  Thick cylinder, Lame")
    rs = [val.thick_cylinder(n) for n in (4, 8, 16)]
    _assert(all(r["converged"] for r in rs), "converged")
    e = [abs(r["error_pct"]) for r in rs]
    _assert(e[2] < 4.0 and e[2] < e[0], "bore displacement within 4 % at 16 voxels through the wall, improving",
            f"{[round(x, 1) for x in e]}")
    h = [r["hoop_mean_abs_error_pct"] for r in rs]
    _assert(h[2] < 5.0 and h[2] < h[0], "hoop stress within 5 % (mean) at 16 voxels, improving", f"{[round(x, 1) for x in h]}")


def test_periodic():
    print("\n7  Periodic unit cell")
    n = 6
    solid = np.ones((n, n, n), np.float32)
    fea = VoxelFEA(solid, 1.0 / n, TI6AL4V, periodic=True, precision="f64")
    r = fea.solve_periodic([1e-3, 0, 0, 0, 0, 0], tol=1e-9)
    s = r.stress[..., 0].mean()
    lam, mu = TI6AL4V.lame
    _assert(abs(s - (lam + 2 * mu) * 1e-3) < 1e-6 * s, "solid cell: sigma_xx = (lambda + 2 mu) eps (confined)")
    r = fea.solve_periodic([0, 0, 0, 2e-3, 0, 0], tol=1e-9)
    _assert(abs(r.stress[..., 3].mean() - mu * 2e-3) < 1e-6 * mu * 2e-3, "solid cell: tau = mu gamma")
    half = solid.copy()
    half[:, :, n // 2:] = 0.0
    fe = VoxelFEA(half, 1.0 / n, TI6AL4V, periodic=True, precision="f64")
    r = fe.solve_periodic([1e-3, 0, 0, 0, 0, 0], tol=1e-9)
    _assert(r.stress[..., 0].sum() / half.size < 0.55 * (lam + 2 * mu) * 1e-3 * 1.01 and r.converged,
            "half-empty cell: average stress at most half the solid cell's")


def test_adjoint_helpers():
    print("\n8  Stress adjoint helper")
    rng = np.random.default_rng(3)
    n = 3
    st = np.ones((n, n, n))
    fea = VoxelFEA(st, 0.5, TI6AL4V, multigrid=False, precision="f64")
    u = rng.normal(size=(n + 1, n + 1, n + 1, 3)) * 1e-3
    coef = rng.random((n, n, n))
    g = fea.vm_adjoint_rhs(u, coef)

    def phi(uu):
        r = fea.element_energy(uu)                                   # uses the stress kernel: also fills vm
        res = fea._post(fea._pad_nodes(uu), 0.0, 0, 0.0, 0.0, 1.0)
        return float((coef * res.von_mises).sum())

    d = rng.normal(size=u.shape)
    eps = 1e-6
    fd = (phi(u + eps * d) - phi(u - eps * d)) / (2 * eps)
    an = float((g * d).sum())
    _assert(abs(fd - an) < 1e-5 * abs(an), "directional derivative of sum(coef vm) matches", f"{fd} vs {an}")


if __name__ == "__main__":
    for t in (test_element, test_bar, test_preconditioners, test_cantilever, test_plate, test_cylinder, test_periodic,
              test_adjoint_helpers):
        t()
    print()
    if _failures:
        print(f"{_failures} check(s) failed")
        sys.exit(1)
    print("all checks passed")
