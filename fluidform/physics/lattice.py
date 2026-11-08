"""Stress-graded TPMS lattices (structural optimisation, S4): homogenised properties.

A lattice region is solved as a continuum whose stiffness comes from its
relative density. The properties are not assumed: ``homogenise`` voxelises a
periodic unit cell of a TPMS sheet lattice at a given relative density and
solves it with ``VoxelFEA`` under six macroscopic strains (periodic
boundary conditions), which gives the 6x6 effective stiffness and the peak
stress in the walls for a given macroscopic stress. ``fit_gibson_ashby``
repeats that over a range of densities and fits the Gibson-Ashby power laws

    E* / Es = C_E  rho^n_E        G* / Gs = C_G  rho^n_G        k = a rho^-m

where k is the stress amplification: peak wall von Mises stress per unit of
macroscopic von Mises stress. The graded-lattice optimiser
(``fluidform.physics.graded``) uses these laws with a density field that
varies from cell to cell.

TPMS here are *sheet* lattices: solid where ``|phi(x)| <= t`` for the
surface's level-set function phi, so the solid fraction at threshold t is the
volume fraction of that slab, tabulated once per surface (``sheet_threshold``)
rather than approximated. Gyroid, Schwarz P and Schwarz D are provided
(``TPMS``). Wall thickness varies a little over a cell (it follows the
gradient of phi); ``mean_wall`` gives the mean.

Units are the package's: mm, N, MPa. The level sets use ``period`` in mm.
"""

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Sequence

import numpy as np

from .fea import VoxelFEA
from .materials import MechanicalMaterial, TI6AL4V


# ═══════════════════════════════════════════════════════════════════════════
#  Level sets
# ═══════════════════════════════════════════════════════════════════════════

def _gyroid(x, y, z):
    return np.sin(x) * np.cos(y) + np.sin(y) * np.cos(z) + np.sin(z) * np.cos(x)


def _schwarz_p(x, y, z):
    return np.cos(x) + np.cos(y) + np.cos(z)


def _schwarz_d(x, y, z):
    return (np.sin(x) * np.sin(y) * np.sin(z) + np.sin(x) * np.cos(y) * np.cos(z)
            + np.cos(x) * np.sin(y) * np.cos(z) + np.cos(x) * np.cos(y) * np.sin(z))


TPMS: Dict[str, Callable] = {"gyroid": _gyroid, "schwarz_p": _schwarz_p, "schwarz_d": _schwarz_d}

# Surface area per unit cell volume x period, for the mean wall thickness
# (t = rho * period / area_coefficient): gyroid 3.091, Schwarz P 2.345, Schwarz D 3.838.
AREA_COEFFICIENT = {"gyroid": 3.091, "schwarz_p": 2.345, "schwarz_d": 3.838}


def level_set(kind: str, x, y, z, period: float):
    """phi at points in mm (any broadcastable arrays)."""
    k = 2.0 * np.pi / period
    return TPMS[kind](k * np.asarray(x), k * np.asarray(y), k * np.asarray(z))


_TABLES: Dict[str, tuple] = {}


def _table(kind: str):
    """(thresholds, volume fractions) of the slab |phi| <= t, sampled on a 96^3 cell."""
    if kind not in _TABLES:
        n = 96
        g = (np.arange(n) + 0.5) / n * 2.0 * np.pi
        X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
        a = np.sort(np.abs(TPMS[kind](X, Y, Z)).ravel())
        frac = (np.arange(1, a.size + 1)) / a.size
        # Resample onto a regular fraction grid.
        fr = np.linspace(0.0, 1.0, 2001)
        th = np.interp(fr, np.concatenate([[0.0], frac]), np.concatenate([[0.0], a]))
        _TABLES[kind] = (th, fr)
    return _TABLES[kind]


def sheet_threshold(kind: str, rho):
    """The level-set threshold t at which the sheet |phi| <= t has relative
    density ``rho`` (array-like in [0, 1])."""
    th, fr = _table(kind)
    return np.interp(np.clip(rho, 0.0, 1.0), fr, th)


def mean_wall(kind: str, rho: float, period: float) -> float:
    """Mean wall thickness (mm) of the sheet lattice at relative density rho."""
    return rho * period / AREA_COEFFICIENT[kind]


def lattice_solid(kind: str, x, y, z, period: float, rho) -> np.ndarray:
    """Boolean: is the point in the lattice's wall? ``rho`` is the local
    relative density (scalar or array broadcastable with the points)."""
    return np.abs(level_set(kind, x, y, z, period)) <= sheet_threshold(kind, rho)


# ═══════════════════════════════════════════════════════════════════════════
#  Unit-cell homogenisation (periodic FEA)
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class CellResult:
    kind: str
    rho_target: float
    rho: float                  # the voxelised cell's actual solid fraction
    n: int                      # voxels per period
    C: np.ndarray               # 6x6 effective stiffness, MPa
    E: float                    # effective Young's modulus (cubic average), MPa
    nu: float
    G: float                    # effective shear modulus, MPa
    k_stress: float             # peak wall von Mises per unit macroscopic von Mises
    converged: bool


def unit_cell(kind: str, rho: float, n: int = 32) -> np.ndarray:
    """Solid mask of one period of the sheet lattice, n voxels per edge."""
    g = (np.arange(n) + 0.5) / n
    X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
    return lattice_solid(kind, X, Y, Z, 1.0, rho)


def homogenise(kind: str, rho: float, material: MechanicalMaterial = TI6AL4V, n: int = 32,
               tol: float = 1e-5) -> CellResult:
    """Effective stiffness and stress amplification of one lattice cell.

    Six unit-strain periodic solves give C (6x6, volume-averaged stress).
    The stress amplification k comes from two more solves under a uniaxial and
    a pure-shear macroscopic *stress* (strain = S sigma): the larger of
    (peak Gauss-point wall von Mises) / (macroscopic von Mises of the
    averaged stress)."""
    solid = unit_cell(kind, rho, n)
    rho_vox = float(solid.mean())
    fea = VoxelFEA(solid.astype(np.float32), 1.0 / n, material, periodic=True)
    C = np.zeros((6, 6))
    ok = True
    vol = n ** 3
    for c in range(6):
        eps = np.zeros(6)
        eps[c] = 1e-3
        res = fea.solve_periodic(eps, tol=tol, max_iter=20000)
        ok &= res.converged
        C[:, c] = (res.stress[solid].sum(axis=0) / vol) / 1e-3
    C = 0.5 * (C + C.T)
    # Stress amplification: load the cell with a macroscopic *stress* state (uniaxial, pure shear),
    # strain = S sigma, and compare the peak Gauss-point wall von Mises with the macroscopic one.
    S = np.linalg.inv(C)
    k_peak = 0.0
    for c in (0, 3):
        sig = np.zeros(6)
        sig[c] = 1.0
        eps = S @ sig * 1e-3 * np.abs(C[c, c])      # a macroscopic stress of about 1e-3 |C_cc| ... scaled out below
        res = fea.solve_periodic(eps, tol=tol, max_iter=20000)
        ok &= res.converged
        avg = res.stress[solid].sum(axis=0) / vol
        macro = float(_vm6(avg))
        if macro > 0:
            k_peak = max(k_peak, res.max_von_mises / macro)
    # Cubic-symmetry averages: E from the compliance, G as the mean of C44.
    S = np.linalg.inv(C)
    E = 1.0 / np.mean(np.diag(S)[:3])
    nu = -np.mean([S[0, 1], S[0, 2], S[1, 2]]) * E
    G = float(np.mean(np.diag(C)[3:]))
    return CellResult(kind, float(rho), rho_vox, n, C, float(E), float(nu), G, float(k_peak), bool(ok))


def _vm6(s):
    return np.sqrt(max(0.0, 0.5 * ((s[0] - s[1]) ** 2 + (s[1] - s[2]) ** 2 + (s[2] - s[0]) ** 2)
                       + 3.0 * (s[3] ** 2 + s[4] ** 2 + s[5] ** 2)))


@dataclass
class GibsonAshby:
    """Power laws for one lattice type, fitted to unit-cell runs.

    ``E_rel(rho) = C_E rho^n_E`` (relative to the solid's modulus),
    ``G_rel`` likewise, ``k(rho) = k_a rho^-k_m`` the stress amplification,
    valid over ``rho_range`` (the range the fit used; do not extrapolate).
    ``nu`` is the mean effective Poisson's ratio."""

    kind: str
    C_E: float
    n_E: float
    C_G: float
    n_G: float
    k_a: float
    k_m: float
    nu: float
    rho_range: tuple
    points: List[dict] = field(default_factory=list)
    material: str = ""

    def E_rel(self, rho):
        return self.C_E * np.power(np.maximum(rho, 1e-6), self.n_E)

    def dE_rel(self, rho):
        return self.C_E * self.n_E * np.power(np.maximum(rho, 1e-6), self.n_E - 1.0)

    def k(self, rho):
        return self.k_a * np.power(np.maximum(rho, 1e-6), -self.k_m)

    def dk(self, rho):
        return -self.k_m * self.k_a * np.power(np.maximum(rho, 1e-6), -self.k_m - 1.0)

    def to_dict(self) -> dict:
        d = dict(self.__dict__)
        d["rho_range"] = list(self.rho_range)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "GibsonAshby":
        d = dict(d)
        d["rho_range"] = tuple(d["rho_range"])
        return cls(**d)


def fit_gibson_ashby(kind: str, rhos: Sequence[float] = (0.15, 0.25, 0.35, 0.5, 0.65),
                     material: MechanicalMaterial = TI6AL4V, n: int = 32) -> GibsonAshby:
    """Run ``homogenise`` over ``rhos`` and fit the power laws (log-log least
    squares on the voxelised cells' actual densities)."""
    cells = [homogenise(kind, r, material, n) for r in rhos]
    rho = np.array([c.rho for c in cells])
    Es, Gs = material.youngs_modulus, material.shear_modulus
    nE, lcE = np.polyfit(np.log(rho), np.log([c.E / Es for c in cells]), 1)
    nG, lcG = np.polyfit(np.log(rho), np.log([c.G / Gs for c in cells]), 1)
    km, lka = np.polyfit(np.log(rho), np.log([c.k_stress for c in cells]), 1)
    pts = [{"rho": c.rho, "rho_target": c.rho_target, "E_rel": c.E / Es, "G_rel": c.G / Gs, "nu": c.nu,
            "k_stress": c.k_stress, "converged": c.converged} for c in cells]
    return GibsonAshby(kind, float(np.exp(lcE)), float(nE), float(np.exp(lcG)), float(nG), float(np.exp(lka)),
                       float(-km), float(np.mean([c.nu for c in cells])), (float(rho.min()), float(rho.max())),
                       pts, material.name)
