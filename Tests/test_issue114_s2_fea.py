#!/usr/bin/env python3
"""
test_issue114_s2_fea.py — Issue #114 S2/S3: voxel finite elements, validated
============================================================================
The linear-elastic voxel solver (``fluidform.physics.fea``) against cases with
known answers.

1  The element: the brick's stiffness is symmetric with six rigid-body modes
   and no others; a uniform stretch costs the energy elasticity predicts
2  Patch test: a block in uniaxial tension on symmetry rollers has exactly
   uniform stress F/A and stretch FL/(EA), lateral strain -nu times that
3  Cantilever against Timoshenko beam theory: within 3% at 8 elements
   through the depth, the error falling as the grid refines
4  Plate with a hole: the stress concentration at the hole near Kirsch's
5  Thick cylinder under internal pressure against Lame: radial displacement
   and hoop stress at mid-wall within 2% at 0.25 mm cells
6  The solver: multigrid and Jacobi agree, multigrid's iterations hardly grow
   with resolution, a thin plate coarsens, a part nothing holds is reported
   not converged, x0 restarts converge at once
7  analyse() from parts: two materials in series stretch as springs in series;
   each voxel's safety factor uses its own part's yield; stresses scale with
   load; Gravity on a cantilever
8  Pieces no face-to-face path joins to a support (specks of an under-resolved
   lattice, a block hinged on an edge) are left out with a warning and counted
   (``FEAResult.unsupported``); a load on one is said to be lost; a solve
   that runs out of iterations on a thin wall says how many voxels thick it is

Run:
    python Tests/run_tests.py issue114_s2_fea
    python Tests/test_issue114_s2_fea.py
"""

import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np

from fluidform.physics import (PLA, SS316L, MechanicalMaterial, LoadCase, FixedSupport, Force, Pressure,
                               Gravity, VoxelGrid, analyse, solve)
from fluidform.physics.fea import elasticity_matrix, hex_stiffness
from fluidform.primitives import Box

_results = []


def check(name, ok, detail=""):
    _results.append(bool(ok))
    detail = str(detail)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


E, NU = PLA.youngs_modulus, PLA.poisson_ratio


def rollers(*faces):
    """Symmetry rollers on the x = 0, y = 0, z = 0 planes (the named axes)."""
    return [FixedSupport(lambda p, a=a: p[:, a], dofs="xyz"[a]) for a in faces]


def test_element():
    print("\n1  the element")
    K = hex_stiffness((1.0, 2.0, 0.5), 0.3, E=1.0)
    check("symmetric", np.allclose(K, K.T))
    w = np.linalg.eigvalsh(K)
    check("six zero modes, the rest positive", np.sum(np.abs(w) < 1e-9 * w.max()) == 6 and np.all(w > -1e-9 * w.max()),
          np.round(w[:7], 6))
    # a uniform stretch eps in x: energy = 0.5 eps D eps V
    corners = np.array([(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)], float) * (1.0, 2.0, 0.5)
    u = np.zeros(24)
    u[0::3] = 1e-3 * corners[:, 0]
    D = elasticity_matrix(1.0, 0.3)
    eps = np.array([1e-3, 0, 0, 0, 0, 0])
    check("a uniform stretch's energy", math.isclose(0.5 * u @ K @ u, 0.5 * eps @ D @ eps * 1.0, rel_tol=1e-9))


def test_patch():
    print("\n2  patch test: uniaxial tension")
    L, A, F, h = 10.0, 4.0, 40.0, 0.5
    grid = VoxelGrid(np.ones((20, 4, 4), bool), (0, 0, 0), h)
    case = LoadCase().add(*rollers(0, 1, 2), Force(lambda p: L - p[:, 0], (F, 0, 0)))
    r = solve(grid, case.rasterise(grid), PLA, tol=1e-10)
    sx = r.stress[..., 0]
    check("sigma_xx = F/A everywhere", np.allclose(sx, F / A, rtol=1e-5), f"{sx.min():.6f}..{sx.max():.6f} vs {F / A}")
    check("other stresses zero", np.abs(r.stress[..., 1:]).max() < 1e-5 * F / A)
    ux = r.displacement[-1, :, :, 0]
    check("stretch FL/(EA)", np.allclose(ux, F * L / (E * A), rtol=1e-5), f"{ux.mean():.6e} vs {F * L / (E * A):.6e}")
    uy = r.displacement[:, -1, :, 1]
    check("lateral strain -nu eps", np.allclose(uy / 2.0, -NU * F / (E * A), rtol=1e-5))
    check("compliance = F . u", math.isclose(r.compliance, F * F * L / (E * A), rel_tol=1e-5))


def cantilever(n, L=40.0, H=4.0, F=-10.0):
    h = H / n
    grid = VoxelGrid(np.ones((int(L / h), n, n), bool), (0, 0, 0), h)
    case = LoadCase().add(FixedSupport(lambda p: p[:, 0]), Force(lambda p: L - p[:, 0], (0, F, 0)))
    r = solve(grid, case.rasterise(grid), PLA)
    I = H * H ** 3 / 12
    G = E / (2 * (1 + NU))
    timo = F * L ** 3 / (3 * E * I) + F * L / (5 / 6 * G * H * H)
    tip = r.displacement_at(np.array([[L, H / 2, H / 2]]))[0, 1]
    return tip / timo, r


def test_cantilever():
    print("\n3  cantilever against Timoshenko")
    ratios = [cantilever(n)[0] for n in (2, 4, 8)]
    check("within 3% at 8 elements through the depth", abs(ratios[-1] - 1) < 0.03, np.round(ratios, 3))
    check("the error falls with refinement", abs(ratios[0] - 1) > abs(ratios[1] - 1) > abs(ratios[2] - 1))


def test_plate_hole():
    print("\n4  plate with a hole (quarter model)")
    a, W, t, S, h = 4.0, 40.0, 1.0, 10.0, 0.25
    n = (int(W / h), int(W / h), int(t / h))
    c = (np.stack(np.meshgrid(*[np.arange(k) for k in n], indexing="ij"), -1) + 0.5) * h
    solid = np.hypot(c[..., 0], c[..., 1]) > a
    grid = VoxelGrid(solid, (0, 0, 0), h)
    case = LoadCase().add(*rollers(0, 1, 2), Force(lambda p: W - p[:, 0], (S * W * t, 0, 0)))
    r = solve(grid, case.rasterise(grid), PLA)
    j = int(np.argmax(solid[0, :, 0]))
    rj = (j + 0.5) * h
    kt = r.stress[0, j, :, 0].mean() / S
    kirsch = 1 + a ** 2 / (2 * rj ** 2) + 3 * a ** 4 / (2 * rj ** 4)
    check("the stress beside the hole within 15% of Kirsch there", abs(kt / kirsch - 1) < 0.15,
          f"{kt:.2f} vs {kirsch:.2f} at r = {rj:.2f}")
    far = r.stress[0, int(0.8 * n[1]), :, 0].mean() / S
    check("far from the hole the stress is the remote stress", abs(far - 1) < 0.08, f"{far:.3f}")


def test_lame():
    print("\n5  thick cylinder against Lame (plane strain, quarter model)")
    ri, ro, L, p, h = 10.0, 20.0, 2.0, 50.0, 0.25
    n = (int(ro / h) + 1, int(ro / h) + 1, int(L / h))
    c = (np.stack(np.meshgrid(*[np.arange(k) for k in n], indexing="ij"), -1) + 0.5) * h
    rr = np.hypot(c[..., 0], c[..., 1])
    solid = (rr > ri) & (rr < ro)
    grid = VoxelGrid(solid, (0, 0, 0), h)
    case = LoadCase().add(*rollers(0, 1, 2), FixedSupport(lambda q: L - q[:, 2], dofs="z"),
                          Pressure(lambda q: np.hypot(q[:, 0], q[:, 1]) - (ri + h), p))
    r = solve(grid, case.rasterise(grid), PLA)
    rm = 15.0
    A = p * ri ** 2 / (ro ** 2 - ri ** 2)
    hoop = A * (1 + ro ** 2 / rm ** 2)
    ur = (1 + NU) * A / E * ((1 - 2 * NU) * rm + ro ** 2 / rm)
    th = np.linspace(0.2, 1.37, 7)
    pts = np.stack([rm * np.cos(th), rm * np.sin(th), np.full(7, L / 2)], 1)
    urn = (r.displacement_at(pts)[:, :2] * pts[:, :2] / rm).sum(1).mean()
    sel = solid & (np.abs(rr - rm) < h) & (np.abs(c[..., 0] - c[..., 1]) < 2 * h)
    s, t = r.stress[sel], np.arctan2(c[sel][:, 1], c[sel][:, 0])
    sh = (s[:, 0] * np.sin(t) ** 2 + s[:, 1] * np.cos(t) ** 2 - 2 * s[:, 5] * np.sin(t) * np.cos(t)).mean()
    check("radial displacement at mid-wall within 2%", abs(urn / ur - 1) < 0.02, f"{urn:.5f} vs {ur:.5f}")
    check("hoop stress at mid-wall within 2%", abs(sh / hoop - 1) < 0.02, f"{sh:.2f} vs {hoop:.2f}")


def test_solver():
    print("\n6  the solver")
    L = 80.0
    its = []
    for n in (16, 24):   # both above the direct-solve size, so both run V-cycles
        h = 40.0 / n
        grid = VoxelGrid(np.ones((2 * n, n, n), bool), (0, 0, 0), h)
        loads = LoadCase().add(FixedSupport(lambda p: p[:, 0]), Force(lambda p: L - p[:, 0], (0, -100, 0))).rasterise(grid)
        r = solve(grid, loads, PLA)
        its.append(r.iterations)
    rj = solve(grid, loads, PLA, precondition="jacobi")
    check("multigrid and Jacobi agree", np.allclose(r.displacement, rj.displacement, atol=1e-6 * r.max_displacement + 1e-12),
          f"{np.abs(r.displacement - rj.displacement).max():.2e}")
    check("multigrid's iterations hardly grow with resolution", its[1] <= 1.5 * its[0] and its[1] < rj.iterations / 4,
          f"{its}, Jacobi {rj.iterations}")
    again = solve(grid, loads, PLA, x0=r.displacement)
    check("restarting from the answer converges at once", again.iterations <= 2, again.iterations)
    flat = VoxelGrid(np.ones((160, 160, 2), bool), (0, 0, 0), 0.25)
    fl = LoadCase().add(FixedSupport(lambda p: p[:, 0]), Force(lambda p: 40 - p[:, 0], (0, 0, -1))).rasterise(flat)
    rf = solve(flat, fl, PLA)
    check("a plate two voxels thick still converges quickly", rf.converged and rf.iterations < 100,
          f"{rf.iterations} it, {rf.seconds:.1f} s")
    free = LoadCase().add(Force(lambda p: L - p[:, 0], (0, -100, 0))).rasterise(grid)
    rfree = solve(grid, free, PLA, max_iter=200)
    check("a part nothing holds: not converged, no crash", not rfree.converged)


def test_analyse():
    print("\n7  analyse() from parts")
    a = Box(center=(5, 1, 1), bounds=(5, 1, 1))
    b = Box(center=(15, 1, 1), bounds=(5, 1, 1))
    a.mechanical, b.mechanical = PLA, SS316L
    F = 20.0
    case = LoadCase().add(FixedSupport(lambda p: p[:, 0], dofs="x"), FixedSupport(lambda p: p[:, 1], dofs="y"),
                          FixedSupport(lambda p: p[:, 2], dofs="z"), Force(lambda p: 20 - p[:, 0], (F, 0, 0)))
    r = analyse([a, b], case, cell=0.25, tol=1e-9)
    want = F * 10 / (PLA.youngs_modulus * 4) + F * 10 / (SS316L.youngs_modulus * 4)
    got = r.displacement_at(np.array([[20.0, 1.0, 1.0]]))[0, 0]
    # within 3%: at the joint the steel holds the PLA's sideways contraction back,
    # so the bar is a little stiffer than two free springs
    check("two materials in series stretch as springs in series", abs(got / want - 1) < 0.03, f"{got:.4e} vs {want:.4e}")
    check("the owner array names each part", set(np.unique(r.owner)) == {0, 1} and r.parts == [a, b])
    # each voxel's safety uses its own part's yield: the PLA half governs, whichever
    # part comes first (the first part's material is the solve's reference)
    rev = analyse([b, a], case, cell=0.25, tol=1e-9)
    pla_vm = float(np.nanmax(np.where(rev.owner == 1, rev.von_mises, np.nan)))
    ss_vm = float(np.nanmax(np.where(rev.owner == 0, rev.von_mises, np.nan)))
    want_sf = min(PLA.yield_strength / pla_vm, SS316L.yield_strength / ss_vm)
    check("multi-material safety factor uses each part's own yield",
          abs(rev.safety_factor / want_sf - 1) < 1e-9 and abs(r.safety_factor / rev.safety_factor - 1) < 0.02
          and rev.safety_factor < 0.2 * SS316L.yield_strength / rev.max_von_mises,
          f"{rev.safety_factor:.3g} (PLA governs; {r.safety_factor:.3g} with the parts swapped)")
    check("its per-voxel safety and 1st percentile",
          rev.safety().shape == rev.grid.shape and np.isnan(rev.safety()[~rev.grid.solid]).all()
          and rev.percentile_safety(1.0) >= rev.safety_factor)
    case2 = LoadCase().add(*case.items[:3], Force(lambda p: 20 - p[:, 0], (2 * F, 0, 0)))
    r2 = analyse([a, b], case2, cell=0.25, tol=1e-9)
    check("stress scales with load", abs(r2.max_von_mises / r.max_von_mises - 2) < 1e-4)
    beam = Box(center=(20, 2, 2), bounds=(20, 2, 2))
    beam.mechanical = SS316L
    g = analyse(beam, LoadCase().add(FixedSupport(lambda p: p[:, 0]), Gravity()), cell=0.5)
    w = SS316L.density * 1e-9 * 40 * 4 * 4 * 9810 / 40      # N/mm
    I = 4 * 4 ** 3 / 12
    eb = w * 40 ** 4 / (8 * SS316L.youngs_modulus * I)
    tip = g.displacement_at(np.array([[40.0, 2.0, 2.0]]))[0, 1]
    check("self-weight sag near w L^4 / 8EI", -tip / eb > 0.9 and -tip / eb < 1.15, f"{-tip:.3e} vs {eb:.3e}")
    try:
        analyse(Box(center=(0, 0, 0), bounds=(1, 1, 1)), case)
        check("a part with no material is refused", False)
    except ValueError:
        check("a part with no material is refused", True)


def test_unsupported():
    print("\n8  pieces no support holds")
    import logging

    class Capture(logging.Handler):
        def __init__(self):
            super().__init__()
            self.lines = []

        def emit(self, record):
            self.lines.append(record.getMessage())

    cap = Capture()
    log = logging.getLogger("fluidform")
    log.addHandler(cap)
    try:
        # A beam, plus a speck beside it and a block that touches the beam only along an edge.
        solid = np.zeros((24, 8, 8), bool)
        solid[:, 2:6, 2:6] = True
        beam = solid.copy()
        solid[10, 7, 7] = True                       # a speck
        solid[4:8, 6:8, 0:2] = True                  # shares only the edge y = 6, z = 2 with the beam
        grid = VoxelGrid(solid, (0, 0, 0), 1.0)
        case = LoadCase().add(FixedSupport(lambda p: p[:, 0]), Force(lambda p: 24.0 - p[:, 0], (0, -10, 0)))
        r = solve(grid, case.rasterise(grid), PLA)
        ref = solve(VoxelGrid(beam, (0, 0, 0), 1.0), case.rasterise(VoxelGrid(beam, (0, 0, 0), 1.0)), PLA)
        check("the loose pieces are counted and left out; the solve converges", r.converged and r.unsupported == 17,
              f"{r.unsupported} voxels, {r.iterations} it")
        check("the answer is the beam's alone", np.allclose(r.displacement, ref.displacement, atol=1e-9 + 1e-6 * ref.max_displacement)
              and bool(np.isnan(r.von_mises[10, 7, 7])), f"{np.abs(r.displacement - ref.displacement).max():.1e}")
        check("one warning, with the count, the pieces and the cell", len(cap.lines) == 1 and "17 of" in cap.lines[0]
              and "2 piece(s)" in cap.lines[0] and "raise the resolution" in cap.lines[0], cap.lines)
        check("the summary says so; a whole part reports none", "17 voxels not joined" in r.summary()
              and ref.unsupported == 0 and "not joined" not in ref.summary())
        cap.lines.clear()
        # The load on a piece nothing holds: said, and the result is zero rather than a failed solve.
        two = np.zeros((24, 4, 4), bool)
        two[:8] = True
        two[12:] = True
        g2 = VoxelGrid(two, (0, 0, 0), 1.0)
        r2 = solve(g2, case.rasterise(g2), PLA)
        check("a loaded piece cut off from the support: left out with its load, nothing moves",
              r2.unsupported == 12 * 16 and r2.max_displacement == 0.0 and r2.iterations == 0
              and any("with the load on them" in m for m in cap.lines) and any("no load reaches" in m for m in cap.lines),
              cap.lines)
        cap.lines.clear()
        cap.lines.clear()
        # A wall one voxel thick that does not converge in the iterations given: the warning names the cause.
        thin = np.zeros((40, 40, 6), bool)
        thin[:, :, 3] = True
        g3 = VoxelGrid(thin, (0, 0, 0), 0.5)
        r3 = solve(g3, LoadCase().add(FixedSupport(lambda p: p[:, 0]), Force(lambda p: 20.0 - p[:, 0], (0, 0, -1))).rasterise(g3),
                   PLA, max_iter=2, precondition="jacobi")
        check("not converged on a one-voxel wall: the warning gives the wall's thickness in voxels",
              not r3.converged and len(cap.lines) == 1 and "about 1 voxel(s) thick" in cap.lines[0], cap.lines)
    finally:
        log.removeHandler(cap)


if __name__ == "__main__":
    test_element()
    test_patch()
    test_cantilever()
    test_plate_hole()
    test_lame()
    test_solver()
    test_analyse()
    test_unsupported()
    failed = _results.count(False)
    print(f"\n{len(_results) - failed}/{len(_results)} checks passed")
    sys.exit(1 if failed else 0)
