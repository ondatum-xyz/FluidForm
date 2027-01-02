#!/usr/bin/env python3
"""
test_physics_design_loop.py — the structural design loop's pieces
=================================================================
Remote masses, the first natural frequency, fill fractions and the choice of
linear solver in ``fluidform.physics``, on cases whose answers are known.

1  ``RemoteMass``: the nodal forces sum to m a with no moment about the centre
   of gravity, whatever the surface; a cantilever carrying a mass beyond its
   tip deflects as Timoshenko's beam does under that force and moment, at the
   tip and at the mass
2  ``natural_frequencies``: a cantilever against Euler-Bernoulli's first
   frequency, bare and with a tip mass (the exact frequency equation); the
   two bending modes of a square bar are a pair; a held mass with no
   acceleration loads nothing but still lowers the frequency
3  The frequency's gradient through ``TopologyProblem.frequency`` matches
   central finite differences, with a remote mass
4  Fill fractions: ``voxelise(partial=True)`` measures a sphere's volume, and
   a round bar bends closer to beam theory with them than as a staircase
5  The solver choice: the default is ``solve``; a callable is used, and is
   handed the last iteration's displacements; "streamwise" without Streamwise
   is an ImportError that says so; ``optimise_topology`` reports the first
   mode, and runs on a partly filled space; with Streamwise installed, the
   two solvers agree on a small design

Run:
    python Tests/run_tests.py physics_design_loop
    python Tests/test_physics_design_loop.py
"""

import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np

from fluidform.physics import (ALSI10MG, PLA, FixedSupport, Force, LoadCase, RemoteMass, VoxelGrid,
                               natural_frequencies, optimise_topology, solve, voxelise)
from fluidform.physics import fea
from fluidform.physics.fea import prepare_analysis
from fluidform.physics.topology import TopologyProblem
from fluidform.primitives import Box, Cylinder, Sphere
from Tests._checks import check, finish

MAT = ALSI10MG
L, B = 100.0, 10.0                    # a square bar along x, held at x = 0
WALL = lambda p: p[:, 0] - 1e-6       # noqa: E731
TIP = lambda p: (L - 1e-6) - p[:, 0]  # noqa: E731


def bar(n=8):
    h = B / n
    return VoxelGrid(np.ones((int(L / h), n, n), bool), (0.0, -B / 2, -B / 2), h).assign_density(MAT)


def test_remote_mass():
    print("\n1  a remote mass on a distributing coupling")
    E, nu = MAT.youngs_modulus, MAT.poisson_ratio
    grid, m, e, a = bar(), 0.1, 20.0, np.array([0.0, -9810.0, 0.0])
    cg = np.array([L + e, 3.0, -2.0])
    loads = LoadCase().add(FixedSupport(WALL), RemoteMass(TIP, m, cg, a)).rasterise(grid)
    f, X, F = loads.force.reshape(-1, 3), grid.nodes().reshape(-1, 3), m * 1e-3 * a
    check("the nodal forces sum to m a", np.abs(f.sum(0) - F).max() < 1e-12, f"{f.sum(0)}")
    mom = np.cross(X - cg, f).sum(0)
    check("with no moment about the centre of gravity", np.abs(mom).max() < 1e-10, f"{np.abs(mom).max():.1e} N mm")
    # a lumpy surface: two patches of a sphere's staircase
    ball, _, _ = voxelise(Sphere(center=(0, 0, 0), radius=5.0), cell=1.0)
    patches = [lambda p: 3.0 - p[:, 0], lambda p: p[:, 1] + 3.0]
    lumpy = LoadCase().add(RemoteMass(patches, 2.0, (9.0, -4.0, 6.0), (100.0, 200.0, -300.0))).rasterise(ball)
    f, X = lumpy.force.reshape(-1, 3), ball.nodes().reshape(-1, 3)
    check("the same on two patches of a sphere", np.abs(f.sum(0) - 2e-3 * np.array([100.0, 200.0, -300.0])).max() < 1e-12
          and np.abs(np.cross(X - [9.0, -4.0, 6.0], f).sum(0)).max() < 1e-10, f"{lumpy.report[0]['nodes']} nodes")

    loads = LoadCase().add(FixedSupport(WALL), RemoteMass(TIP, m, (L + e, 0, 0), a)).rasterise(grid)
    I, A, G = B ** 4 / 12, B * B, E / (2 * (1 + nu))
    P, M = m * 1e-3 * a[1], m * 1e-3 * a[1] * e
    tip = P * L ** 3 / (3 * E * I) + P * L / (5 / 6 * G * A) + M * L ** 2 / (2 * E * I)
    at_cg = tip + (P * L ** 2 / (2 * E * I) + M * L / (E * I)) * e
    r = solve(grid, loads, MAT, tol=1e-8)
    got = float(r.displacement[-1, :, :, 1].mean())
    check("the tip deflects as a beam under the force and its moment", abs(got / tip - 1) < 0.03, f"{got / tip - 1:+.2%}")
    got = float(loads.remote[0].motion(r.displacement)[1])
    check("and so does the mass", abs(got / at_cg - 1) < 0.03, f"{got / at_cg - 1:+.2%}")


def test_modes():
    print("\n2  the first natural frequency")
    from scipy.optimize import brentq
    E, rho = MAT.youngs_modulus, MAT.density * 1e-9
    grid, m = bar(), 0.1
    I, A = B ** 4 / 12, B * B
    unit = math.sqrt(E * I / (rho * A * L ** 4)) / (2 * math.pi)
    bare = natural_frequencies(grid, LoadCase().add(FixedSupport(WALL)).rasterise(grid), MAT)
    exact = 1.87510407 ** 2 * unit
    check("a bare cantilever", bare.converged and abs(bare.frequency / exact - 1) < 0.01,
          f"{bare.frequency:.1f} Hz against {exact:.1f} ({bare.frequency / exact - 1:+.2%}), {bare.seconds:.1f} s")
    # its two first modes are equal, and rounding alone can then break the eigensolver down (about one
    # start in sixteen): break the first try, and the second has to give the answer
    import scipy.sparse.linalg as sla
    real, widths = sla.lobpcg, []

    def broken_once(A, X, **kw):
        widths.append(X.shape[1])
        mu, V, *rest = real(A, X, **kw)
        return (mu * 9, V[::-1], *rest) if len(widths) == 1 else (mu, V, *rest)

    sla.lobpcg = broken_once
    try:
        again = natural_frequencies(grid, LoadCase().add(FixedSupport(WALL)).rasterise(grid), MAT)
    finally:
        sla.lobpcg = real
    check("a breakdown is tried again with a wider block", len(widths) == 2 and widths[1] > widths[0]
          and again.converged and abs(again.frequency / exact - 1) < 0.01, f"{again.frequency:.1f} Hz, blocks of {widths}")
    held = LoadCase().add(FixedSupport(WALL), RemoteMass(TIP, m, (L, 0, 0))).rasterise(grid)
    check("a mass with no acceleration loads nothing", not held.force.any() and len(held.remote) == 1)
    modes = natural_frequencies(grid, held, MAT, n=2)
    mu = m * 1e-3 / (rho * A * L)
    beta = brentq(lambda x: 1 + math.cos(x) * math.cosh(x)
                  + mu * x * (math.cos(x) * math.sinh(x) - math.sin(x) * math.cosh(x)), 0.1, 1.875)
    exact = beta ** 2 * unit
    check("with a tip mass", modes.converged and abs(modes.frequency / exact - 1) < 0.015,
          f"{modes.frequency:.1f} Hz against {exact:.1f} ({modes.frequency / exact - 1:+.2%}), "
          f"{modes.iterations} iterations, {modes.seconds:.1f} s")
    check("a square bar's two bending modes are a pair", abs(modes.frequencies[1] / modes.frequencies[0] - 1) < 1e-4)
    phi = modes.shapes[0]
    lumped = np.zeros(grid.node_shape)
    for i, j, k in np.ndindex(2, 2, 2):
        lumped[i:i + grid.shape[0], j:j + grid.shape[1], k:k + grid.shape[2]] += rho * grid.voxel_volume / 8
    at = held.remote[0].motion(phi)
    one = float((lumped[..., None] * phi ** 2).sum() + m * 1e-3 * at @ at)
    check("shapes have unit modal mass", abs(one - 1) < 1e-6, f"{one:.8f}")


def test_frequency_gradient():
    print("\n3  the frequency's gradient against finite differences")
    space = Box(center=(0, 0, 0), bounds=(6.0, 1.5, 2.0))
    grid, _, _ = voxelise(space, cell=1.0)
    case = LoadCase().add(FixedSupport(lambda p: p[:, 0] + 5.9),
                          RemoteMass(lambda p: 5.9 - p[:, 0], 2e-4, (8.0, 0.5, 0.0), (0, -9810.0, 0)))
    prob = TopologyProblem(grid, case, PLA, 0.5, 1.6)
    prob.projection.beta = 4.0
    rng = np.random.default_rng(1)
    x = np.where(prob.free, rng.uniform(0.3, 0.9, grid.shape), np.where(prob.keep, 1.0, 0.0))
    f, df, modes = prob.frequency(x, tol=1e-9)
    worst = 0.0
    for i in map(tuple, np.argwhere(prob.free)[rng.choice(int(prob.free.sum()), 5, replace=False)]):
        e = 1e-4
        xp, xm = x.copy(), x.copy()
        xp[i] += e
        xm[i] -= e
        fd = (prob.frequency(xp, False, 1e-9)[0] - prob.frequency(xm, False, 1e-9)[0]) / (2 * e)
        worst = max(worst, abs(df[i] - fd) / (abs(fd) + 1e-9 * f))
    check("d frequency / dx", worst < 1e-3, f"worst relative error {worst:.1e} at {f:.0f} Hz")


def test_partial():
    print("\n4  fill fractions")
    ball = Sphere(center=(0, 0, 0), radius=5.0)
    true = 4 / 3 * math.pi * 125
    g0, _, _ = voxelise(ball, cell=1.0)
    g1, owner, _ = voxelise(ball, cell=1.0, partial=True)
    v0, v1 = g0.solid.sum() / true - 1, g1.fraction.sum() / true - 1
    check("a sphere's volume from its fractions", abs(v1) < 0.005 < abs(v0), f"{v1:+.2%}, as a staircase {v0:+.2%}")
    check("fractions are in 0..1, zero outside the solid, and every solid voxel has an owner",
          g1.fraction.min() >= 0 and g1.fraction.max() == 1 and not g1.fraction[~g1.solid].any() and (owner[g1.solid] == 0).all())
    R, H = 2.0, 20.0                                   # a round bar along y, bent
    rod = Cylinder(R, H)
    case = LoadCase().add(FixedSupport(lambda p: p[:, 1] + H / 2 - 0.01), Force(lambda p: H / 2 - 0.01 - p[:, 1], (0, 0, -5.0)))
    E, G = PLA.youngs_modulus, PLA.youngs_modulus / (2 * (1 + PLA.poisson_ratio))
    exact = 5.0 * H ** 3 / (3 * E * math.pi * R ** 4 / 4) + 5.0 * H / (0.9 * G * math.pi * R * R)
    off = []
    for partial in (False, True):
        a = prepare_analysis(rod, case, PLA, cell=0.5, partial=partial)
        r = a.run()
        off.append(float(-r.displacement[:, -1, :, 2][a.grid.solid[:, -1, :].nonzero()].mean()) / exact - 1)
    check("a round bar bends closer to beam theory", abs(off[1]) < 0.75 * abs(off[0]),
          f"{off[1]:+.1%} against {off[0]:+.1%} as a staircase")


def test_solver_choice():
    print("\n5  the choice of solver")
    check("the default is the CPU solver", fea.get_solver() is solve and fea.get_solver("cpu") is solve)
    try:
        fea.get_solver("abacus")
        check("an unknown solver is refused", False)
    except ValueError:
        check("an unknown solver is refused", True)
    space = Box(center=(0, 0, 0), bounds=(12.0, 4.0, 2.0))
    case = LoadCase().add(FixedSupport(lambda p: p[:, 0] + 11.9),
                          Force(lambda p: np.abs(p[:, 0] - 12) - 0.1, (0, -50, 0)),
                          RemoteMass(lambda p: np.abs(p[:, 0] - 12) - 0.1, 0.05, (14.0, 0, 0)))
    seen = []

    def mine(grid, loads, material, stiffness=None, tol=1e-6, x0=None):
        seen.append(x0 is not None)
        return solve(grid, loads, material, stiffness=stiffness, tol=tol, x0=x0)

    kw = dict(volume_fraction=0.4, resolution=24, iterations=6)
    a = optimise_topology(space, case, PLA, **kw)
    b = optimise_topology(space, case, PLA, solver=mine, min_frequency=1.0, frequency_every=3, **kw)
    check("a callable solver is used and warm-started", seen[0] is False and all(seen[1:]) and len(seen) == 7, f"{seen}")
    check("and gives the default's design", np.array_equal(a.density, b.density) and a.frequency is None)
    f3 = b.history[2].get("frequency")
    check("the first mode is reported, at the end and on the way",
          b.frequency is not None and b.frequency > 1.0 and f3 is not None and "frequency" not in b.history[0],
          f"{b.frequency:.0f} Hz, {f3:.0f} Hz at iteration 3")
    disc = optimise_topology(Cylinder(4.0, 6.0), LoadCase().add(
        FixedSupport(lambda p: p[:, 1] + 2.9), Force(lambda p: 2.9 - p[:, 1], (20.0, 0, 0))), PLA, partial=True, cell=0.75,
        volume_fraction=0.5, iterations=4)
    used = float((disc.density * disc.grid.fraction).sum() / disc.grid.fraction.sum())
    check("a partly filled space: the volume counts each voxel's fraction",
          disc.grid.fraction is not None and abs(used - 0.5) < 0.01, f"{used:.3f}")

    have = sys.modules.get("streamwise", ...)
    sys.modules["streamwise"] = None              # as if it were not installed
    try:
        try:
            optimise_topology(space, case, PLA, solver="streamwise", **kw)
            check('"streamwise" without Streamwise is an ImportError', False)
        except ImportError as e:
            check('"streamwise" without Streamwise is an ImportError', "Streamwise" in str(e), str(e))
    finally:
        if have is ...:
            del sys.modules["streamwise"]
        else:
            sys.modules["streamwise"] = have
    try:
        import streamwise  # noqa: F401
        from streamwise.easy import stress_grid  # noqa: F401
    except ImportError:
        print("  SKIP  Streamwise is not installed: the two solvers are not compared")
        return
    plain = LoadCase().add(*case.items[:2])
    kw = dict(volume_fraction=0.4, resolution=32, iterations=20)
    a = optimise_topology(space, plain, PLA, **kw)
    b = optimise_topology(space, plain, PLA, solver="streamwise", **kw)
    differ = float(((a.density > 0.5) != (b.density > 0.5)).mean())
    check("Streamwise and the CPU solver agree on a small design",
          abs(b.compliance / a.compliance - 1) < 0.05 and differ < 0.03,
          f"compliance {b.compliance / a.compliance - 1:+.2%}, {differ:.2%} of the voxels differ, "
          f"{b.seconds:.1f} s against {a.seconds:.1f}")


if __name__ == "__main__":
    test_remote_mass()
    test_modes()
    test_frequency_gradient()
    test_partial()
    test_solver_choice()
    sys.exit(finish())
