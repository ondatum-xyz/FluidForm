"""Validation of the voxel FEA against closed-form solutions (structural optimisation, S3).

Three benchmarks, each a function that builds a voxel model, solves it with
``VoxelFEA`` and returns the numbers next to the analytic answer, so they
run on the CPU backend in CI at small sizes and on the GPU at the sizes the
bracket uses:

``cantilever``       tip deflection against Euler-Bernoulli beam theory
``plate_with_hole``  stress concentration at a circular hole in a tensioned plate
                     (Kirsch's Kt = 3 for an infinite plate, Peterson's finite-width
                     fit here), quarter model with symmetry planes
``thick_cylinder``   a pressurised thick-walled tube against Lamé, plane strain,
                     quarter slice with symmetry planes

and ``convergence`` runs one of them over a list of resolutions. Every
function takes the voxel count across the feature that matters (beam
thickness, hole radius, wall thickness): that is the resolution the error is
quoted at. Units mm, N, MPa.

Two honest caveats. The hole and the tube are *voxelised*: their curved walls
are staircases, so stress at the wall converges more slowly than
displacement does. And ``cantilever`` uses a slender beam (length 10 x
depth) so the shear deflection that beam theory leaves out is under 1 %, and one a
float32 solver can resolve: a slender beam's stiffness matrix is badly enough conditioned
that float32 loses digits.
"""

import math
from typing import Dict, List, Sequence

import numpy as np

from .fea import VoxelFEA
from .loads import FixedSupport, Force, LoadCase, Pressure, VoxelGrid
from .materials import MechanicalMaterial, TI6AL4V


def _result(name, computed, analytic, resolution, res, **extra) -> Dict:
    out = {"benchmark": name, "computed": float(computed), "analytic": float(analytic),
           "error_pct": float(100.0 * (computed - analytic) / analytic), "resolution": resolution,
           "pcg_iterations": res.iterations, "converged": res.converged, "solve_time_s": res.solve_time_s}
    out.update(extra)
    return out


# ═══════════════════════════════════════════════════════════════════════════
#  Cantilever
# ═══════════════════════════════════════════════════════════════════════════

def cantilever(n_thick: int = 4, material: MechanicalMaterial = TI6AL4V, depth: float = 2.0,
               slenderness: float = 10.0, load: float = 10.0) -> Dict:
    """Square-section cantilever, clamped at x = 0, a tip force across the
    free end. ``n_thick`` voxels through the depth. Compares the mean tip
    deflection with Euler-Bernoulli P L^3 / (3 E I) and the surface bending
    stress a quarter of the way along with 6 P (L - x) / b^3."""
    h = depth / n_thick
    L = slenderness * depth
    nx = int(round(L / h))
    st = np.ones((nx, n_thick, n_thick))
    f = np.zeros((nx + 1, n_thick + 1, n_thick + 1, 3))
    fixed = np.zeros(f.shape, dtype=bool)
    fixed[0] = True
    # The tip's edge nodes carry a quarter of the interior share, as consistent loads do.
    w = np.ones((n_thick + 1, n_thick + 1))
    w[[0, -1], :] *= 0.5
    w[:, [0, -1]] *= 0.5
    f[-1, :, :, 1] = -load * w / w.sum()
    fea = VoxelFEA(st, h, material)
    res = fea.solve(f, fixed, tol=1e-4, max_iter=40000)
    I = depth ** 4 / 12.0
    analytic = load * L ** 3 / (3.0 * material.youngs_modulus * I)
    tip = -float(res.u[-1, :, :, 1].mean())
    # Bending stress a quarter of the way along, linearly extrapolated from the
    # element-centre values through the depth to the surface (sigma_xx = 6 P (L - x) / depth^3).
    ix = nx // 4
    x_mid = (ix + 0.5) * h
    sigma = 6.0 * load * (L - x_mid) / depth ** 3
    col = res.stress[ix, :, :, 0].mean(axis=1)                    # over z, by layer in y
    yc = (np.arange(n_thick) + 0.5) * h - depth / 2.0
    slope, icpt = np.polyfit(yc, col, 1)
    root = float(abs(slope) * depth / 2.0)
    return _result("cantilever", tip, analytic, n_thick, res, quantity="tip deflection (mm)",
                   stress_computed=root, stress_analytic=sigma,
                   stress_error_pct=100.0 * (root - sigma) / sigma)


# ═══════════════════════════════════════════════════════════════════════════
#  Plate with a hole
# ═══════════════════════════════════════════════════════════════════════════

def kt_net_peterson(d_over_w: float) -> float:
    """Kt on the net section for a central hole in a finite-width plate in
    tension (Peterson's polynomial fit): 3.00 - 3.13 x + 3.66 x^2 - 1.53 x^3."""
    x = d_over_w
    return 3.00 - 3.13 * x + 3.66 * x ** 2 - 1.53 * x ** 3


def plate_with_hole(n_radius: int = 8, half_width_in_radii: float = 8.0, material: MechanicalMaterial = TI6AL4V,
                    stress: float = 100.0) -> Dict:
    """Quarter of a square plate with a central hole of radius R in uniaxial
    tension (symmetry planes at x = 0 and y = 0, plane stress: one thin layer
    of voxels, the z nodes left free). ``n_radius`` voxels across R. The
    peak sigma_xx at the hole's side (theta = 90 degrees) is read by linear
    extrapolation of the element-centre stresses to the hole wall, and
    compared with Kt * sigma_far / (1 - 2R/W), W = 2 * half width; the
    field around the hole is also compared with Kirsch's solution."""
    h = 1.0 / n_radius
    n = int(round(half_width_in_radii * n_radius))
    nz = 2
    c = (np.arange(n) + 0.5) * h
    X, Y = np.meshgrid(c, c, indexing="ij")
    solid = np.repeat((X ** 2 + Y ** 2 > 1.0)[..., None], nz, axis=-1)
    grid = VoxelGrid(solid, (0.0, 0.0, 0.0), (h, h, h))
    W = half_width_in_radii
    area = W * (nz * h)
    case = LoadCase("tension").add(
        Force(lambda p: (W - 1e-6) - p[:, 0], (stress * area, 0.0, 0.0)),
        FixedSupport(lambda p: p[:, 0] - 1e-6, dofs="x", name="symmetry x"),
        FixedSupport(lambda p: p[:, 1] - 1e-6, dofs="y", name="symmetry y"),
    )
    loads = case.rasterise(grid)
    loads.fixed[n, n, 0, 2] = True            # one node held in z: plane stress otherwise free
    fea = VoxelFEA(solid.astype(np.float32), h, material)
    res = fea.solve(loads.force, loads.fixed, tol=1e-4, max_iter=40000)
    # sigma_xx of the elements along theta ~ 90 degrees, just off the hole wall.
    cx = (np.arange(n) + 0.5) * h
    r = np.sqrt(X ** 2 + Y ** 2)
    theta = np.degrees(np.arctan2(Y, X))
    sxx = res.stress[:, :, 0, 0]
    sel = (theta > 90 - 8) & (r > 1.0) & (r < 1.0 + 4 * h)
    rr, ss = r[sel], sxx[sel]
    A = np.vstack([rr - 1.0, np.ones_like(rr)]).T
    slope, icpt = np.linalg.lstsq(A, ss, rcond=None)[0]
    peak = float(icpt)
    x = 2.0 / (2.0 * W)
    analytic = kt_net_peterson(x) * stress / (1.0 - x)
    # The whole stress field near the hole against Kirsch's solution (infinite plate), 1.3 R < r < 3 R:
    # robust to the staircase wall, and the finite-width correction is about 1.4 %.
    a2, th_r = 1.0 / np.maximum(r ** 2, 1e-12), np.radians(theta)
    kirsch = stress * (1.0 - a2 * (1.5 * np.cos(2 * th_r) + np.cos(4 * th_r)) + 1.5 * a2 ** 2 * np.cos(4 * th_r))
    band = (r > 1.3) & (r < 3.0)
    field_err = float(np.mean(np.abs(sxx[band] - kirsch[band]) / np.abs(kirsch[band])) * 100.0)
    # Far-field sigma_xx in the bulk checks the loading itself.
    far = float(np.median(res.stress[-n // 4:, -n // 4:, 0, 0]))
    return _result("plate_with_hole", peak, analytic, n_radius, res, quantity="peak sigma_xx at hole (MPa)",
                   kt_computed=peak / stress * (1.0 - x), kt_analytic=kt_net_peterson(x),
                   far_field_stress=far, far_field_error_pct=100.0 * (far - stress) / stress,
                   field_mean_abs_error_pct=field_err)


# ═══════════════════════════════════════════════════════════════════════════
#  Thick cylinder
# ═══════════════════════════════════════════════════════════════════════════

def lame_hoop(r, a, b, p):
    """Hoop stress in a thick tube (inner radius a, outer b) under inner pressure p."""
    return p * a ** 2 / (b ** 2 - a ** 2) * (1.0 + b ** 2 / np.asarray(r) ** 2)


def lame_radial_displacement(r, a, b, p, E, nu):
    """Plane-strain radial displacement of a thick tube under inner pressure p."""
    return (1.0 + nu) * p * a ** 2 / (E * (b ** 2 - a ** 2)) * ((1.0 - 2.0 * nu) * r + b ** 2 / r)


def thick_cylinder(n_wall: int = 8, b_over_a: float = 2.0, material: MechanicalMaterial = TI6AL4V,
                   pressure: float = 100.0) -> Dict:
    """Quarter slice of a thick tube under internal pressure, plane strain
    (z displacement held on both faces of a two-voxel slice), symmetry at
    x = 0 and y = 0. ``n_wall`` voxels through the wall (b - a). Compares
    the radial displacement of the bore (mean of the bore nodes) and the
    hoop stress (element centres, mean absolute relative error away from the
    two walls) with Lamé, written for the staircase ring's area-equivalent radii."""
    a = 1.0
    b = b_over_a * a
    h = (b - a) / n_wall
    n = int(math.ceil(b / h))
    nz = 2
    c = (np.arange(n) + 0.5) * h
    X, Y = np.meshgrid(c, c, indexing="ij")
    r = np.sqrt(X ** 2 + Y ** 2)
    ring = (r > a) & (r < b)
    solid = np.repeat(ring[..., None], nz, axis=-1)
    grid = VoxelGrid(solid, (0.0, 0.0, 0.0), (h, h, h))
    case = LoadCase("pressure").add(
        Pressure(lambda p: np.where((p[:, 0] > 0.25 * h) & (p[:, 1] > 0.25 * h)
                                    & (np.sqrt(p[:, 0] ** 2 + p[:, 1] ** 2) < a + h), -1.0, 1.0), pressure),
        FixedSupport(lambda p: p[:, 0] - 1e-6, dofs="x", name="symmetry x"),
        FixedSupport(lambda p: p[:, 1] - 1e-6, dofs="y", name="symmetry y"),
        FixedSupport(lambda p: np.full(len(p), -1.0), dofs="z", surface_only=False, name="plane strain z"),
    )
    loads = case.rasterise(grid)
    fea = VoxelFEA(solid.astype(np.float32), h, material)
    res = fea.solve(loads.force, loads.fixed, tol=1e-4, max_iter=40000)
    # The voxel ring is a staircase: use its area-equivalent radii and the pressure that its
    # faces actually carry (total force over the effective bore area) in Lamé.
    A_bore = float(((r <= a) & True).sum()) * h * h
    A_ring = float(ring.sum()) * h * h
    a_eff = math.sqrt(4.0 * A_bore / math.pi)
    b_eff = math.sqrt(4.0 * (A_bore + A_ring) / math.pi)
    fx = abs(float(loads.force[..., 0].sum()))                      # radial force on the quarter, x part
    p_eff = fx / (a_eff * nz * h)
    nodes = grid.nodes()[:, :, 0, :2]
    nr = np.sqrt((nodes ** 2).sum(-1))
    ur = (res.u[:, :, 0, 0] * nodes[..., 0] + res.u[:, :, 0, 1] * nodes[..., 1]) / np.maximum(nr, 1e-12)
    touched = np.zeros(nr.shape, bool)
    touched[:-1, :-1] |= ring
    touched[1:, :-1] |= ring
    touched[:-1, 1:] |= ring
    touched[1:, 1:] |= ring
    # Nodes on the bore wall: touched by the ring and next to a voxel that is not.
    void = np.zeros(nr.shape, bool)
    notring = ~ring
    void[:-1, :-1] |= notring & (np.sqrt(X ** 2 + Y ** 2) < a)
    void[1:, :-1] |= notring & (np.sqrt(X ** 2 + Y ** 2) < a)
    void[:-1, 1:] |= notring & (np.sqrt(X ** 2 + Y ** 2) < a)
    void[1:, 1:] |= notring & (np.sqrt(X ** 2 + Y ** 2) < a)
    bore = touched & void
    computed_u = float(ur[bore].mean())
    analytic_u = float(lame_radial_displacement(a_eff, a_eff, b_eff, p_eff, material.youngs_modulus,
                                                material.poisson_ratio))
    sxx, syy, sxy = res.stress[:, :, 0, 0], res.stress[:, :, 0, 1], res.stress[:, :, 0, 5]
    th = np.arctan2(Y, X)
    hoop = sxx * np.sin(th) ** 2 + syy * np.cos(th) ** 2 - 2.0 * sxy * np.sin(th) * np.cos(th)
    exact = lame_hoop(np.where(ring, r, 1.0), a_eff, b_eff, p_eff)
    inside = ring & (r > a_eff + 1.5 * h) & (r < b_eff - 1.5 * h)
    err = float(np.mean(np.abs(hoop[inside] - exact[inside]) / exact[inside]) * 100.0)
    return _result("thick_cylinder", computed_u, analytic_u, n_wall, res, quantity="bore radial displacement (mm)",
                   hoop_mean_abs_error_pct=err, a_eff=a_eff, b_eff=b_eff)


# ═══════════════════════════════════════════════════════════════════════════
#  Convergence
# ═══════════════════════════════════════════════════════════════════════════

BENCHMARKS = {"cantilever": cantilever, "plate_with_hole": plate_with_hole, "thick_cylinder": thick_cylinder}


def convergence(benchmark: str, resolutions: Sequence[int], **kwargs) -> List[Dict]:
    """Run one benchmark at each resolution; the list of result dicts."""
    fn = BENCHMARKS[benchmark]
    return [fn(int(n), **kwargs) for n in resolutions]
