"""SIMP topology optimisation on the voxel grid (structural optimisation, S5).

Minimise compliance over a set of load cases for a mass budget, on the same
voxel finite elements as the analysis (``VoxelFEA``). Each design element has
a density rho in [0, 1] and a Young's modulus E_min + rho^p (1 - E_min); the
densities are smoothed by a conical filter (a minimum feature size, and no
checkerboards), pushed towards 0 and 1 by a Heaviside projection whose
sharpness beta is raised in stages, and updated by optimality criteria.

Several load cases are combined as the p-norm of their compliances,
``J = (sum_c C_c^q)^(1/q)``, which tends to the worst case as q grows (the
case study uses q = 4: a smooth stand-in for "minimise the worst case").

``DesignDomain`` says which elements may change (``design``), which are
always solid (``solid``, bolt bosses and bearing lugs), and which are always
empty (``void``, keep-outs). The result's ``density`` field becomes a part
by thresholding at ``threshold`` (chosen so the solid volume equals the
budget); ``resample_density`` samples it on a finer grid (trilinear) so the
level set can be drawn and re-analysed at full resolution.

Not here: a stress constraint (compliance-only designs are the standard
baseline: report their stress, do not assume it) and an overhang constraint.
"""

from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence

import numpy as np
from scipy import ndimage

from .fea import VoxelFEA
from .materials import MechanicalMaterial


@dataclass
class DesignDomain:
    """Which elements the optimiser may change (all arrays (nx, ny, nz) bool)."""

    design: np.ndarray
    solid: Optional[np.ndarray] = None
    void: Optional[np.ndarray] = None

    def __post_init__(self):
        self.design = np.asarray(self.design, bool)
        self.solid = np.zeros_like(self.design) if self.solid is None else np.asarray(self.solid, bool)
        self.void = np.zeros_like(self.design) if self.void is None else np.asarray(self.void, bool)
        self.design = self.design & ~self.solid & ~self.void
        self.solid = self.solid & ~self.void

    @property
    def shape(self):
        return self.design.shape


@dataclass
class CaseLoads:
    """One load case on the grid's nodes: ``force`` (nx+1, ny+1, nz+1, 3), ``fixed`` (bool, same)."""

    name: str
    force: np.ndarray
    fixed: np.ndarray


def cone_filter(field: np.ndarray, radius: float, mask: Optional[np.ndarray] = None) -> np.ndarray:
    """Weighted average over a cone of ``radius`` cells (weights fall linearly to
    zero), restricted to ``mask`` (cells outside it do not contribute)."""
    r = int(np.ceil(radius))
    ax = np.arange(-r, r + 1)
    X, Y, Z = np.meshgrid(ax, ax, ax, indexing="ij")
    w = np.maximum(0.0, 1.0 - np.sqrt(X ** 2 + Y ** 2 + Z ** 2) / radius)
    m = np.ones(field.shape) if mask is None else mask.astype(float)
    num = ndimage.convolve(field * m, w, mode="constant")
    den = ndimage.convolve(m, w, mode="constant")
    return np.where(den > 0, num / np.maximum(den, 1e-12), 0.0)


def cone_filter_transpose(g: np.ndarray, radius: float, mask: Optional[np.ndarray] = None) -> np.ndarray:
    """The adjoint of ``cone_filter``: pulls a sensitivity back through the filter."""
    r = int(np.ceil(radius))
    ax = np.arange(-r, r + 1)
    X, Y, Z = np.meshgrid(ax, ax, ax, indexing="ij")
    w = np.maximum(0.0, 1.0 - np.sqrt(X ** 2 + Y ** 2 + Z ** 2) / radius)
    m = np.ones(g.shape) if mask is None else mask.astype(float)
    den = ndimage.convolve(m, w, mode="constant")
    inv = np.where(den > 0, 1.0 / np.maximum(den, 1e-12), 0.0)
    return m * ndimage.convolve(g * inv, w, mode="constant")


def heaviside(x: np.ndarray, beta: float, eta: float):
    """Smooth projection to 0/1 and its derivative."""
    if beta <= 0:
        return x, np.ones_like(x)
    tb, te = np.tanh(beta * eta), np.tanh(beta * (1.0 - eta))
    t = np.tanh(beta * (x - eta))
    return (tb + t) / (tb + te), beta * (1.0 - t ** 2) / (tb + te)


def resample_density(rho: np.ndarray, cell: float, origin, fine_cell: float, fine_shape) -> np.ndarray:
    """Trilinear sample of an element-centred field on a finer grid (centres
    at ``origin + (i + 0.5) fine_cell``); positions outside clamp to the edge."""
    out = np.empty(fine_shape, dtype=np.float32)
    ci = [(np.arange(n) + 0.5) * fine_cell / cell - 0.5 for n in fine_shape]
    for i0 in range(0, fine_shape[0], 64):
        sl = slice(i0, min(i0 + 64, fine_shape[0]))
        G = np.meshgrid(ci[0][sl], ci[1], ci[2], indexing="ij")
        out[sl] = ndimage.map_coordinates(rho, G, order=1, mode="nearest").astype(np.float32)
    return out


@dataclass
class SIMPResult:
    density: np.ndarray            # projected density (design elements; solid 1, void 0)
    filtered: np.ndarray           # filtered, unprojected
    threshold: float               # level-set threshold giving the budgeted solid volume
    history: List[dict]
    mass_fraction: float           # of the whole domain (solid + design elements)


class SIMP:
    """SIMP / optimality-criteria compliance minimisation.

    Parameters
    ----------
    domain : DesignDomain
    cell : float
        Element size, mm.
    material : MechanicalMaterial
    cases : sequence of CaseLoads
    volume : float
        Budget: the volume of material, mm^3 (fixed-solid elements count).
    radius : float
        Filter radius in elements.
    """

    def __init__(self, domain: DesignDomain, cell: float, material: MechanicalMaterial, cases: Sequence[CaseLoads],
                 volume: float, radius: float = 2.0, penal: float = 3.0, q: float = 4.0, emin: float = 1e-4,
                 move: float = 0.2, solver_kwargs: Optional[dict] = None):
        self.domain, self.cell, self.material, self.cases = domain, cell, material, list(cases)
        self.volume, self.radius, self.penal, self.q, self.emin, self.move = volume, radius, penal, q, emin, move
        self.vol_e = cell ** 3
        self.fea = None
        self.solver_kwargs = solver_kwargs or {}
        self._x0 = [None] * len(self.cases)
        self.eta = 0.5

    # -- model ----------------------------------------------------------------
    def stiffness(self, rho_bar: np.ndarray) -> np.ndarray:
        d = self.domain
        s = np.zeros(d.shape)
        s[d.design] = self.emin + (1.0 - self.emin) * rho_bar[d.design] ** self.penal
        s[d.solid] = 1.0
        return s

    def _solve_all(self, st: np.ndarray):
        if self.fea is None:
            self.fea = VoxelFEA(st, self.cell, self.material, **self.solver_kwargs)
        else:
            self.fea.update_stiffness(st)
        out = []
        for i, c in enumerate(self.cases):
            res = self.fea.solve(c.force, c.fixed, tol=self.tol, x0=self._x0[i])
            self._x0[i] = res.u
            out.append(res)
        return out

    tol = 1e-3

    # -- optimisation ------------------------------------------------------------
    def run(self, iterations: int = 80, beta_schedule: Sequence[tuple] = ((0, 0.0), (30, 2.0), (45, 4.0), (60, 8.0)),
            callback: Optional[Callable] = None, verbose: bool = True) -> SIMPResult:
        d = self.domain
        nd = d.design
        v_fixed = d.solid.sum() * self.vol_e
        v_design = self.volume - v_fixed
        if v_design <= 0:
            raise ValueError("volume budget is below the fixed-solid volume")
        frac0 = v_design / (nd.sum() * self.vol_e)
        rho = np.where(nd, frac0, 0.0)
        history = []
        beta = 0.0
        for it in range(iterations):
            for start, b in beta_schedule:
                if it >= start:
                    beta = b
            filt = cone_filter(rho, self.radius, nd)
            bar, dbar = heaviside(filt, beta, self.eta)
            bar = np.where(nd, bar, 0.0)
            st = self.stiffness(bar)
            results = self._solve_all(st)
            comps = np.array([r.compliance for r in results])
            J = float((comps ** self.q).sum() ** (1.0 / self.q))
            w = (comps / J) ** (self.q - 1.0)
            dJ = np.zeros(d.shape)
            for wc, r in zip(w, results):
                dJ -= wc * self.penal * (1.0 - self.emin) * np.maximum(bar, 0.0) ** (self.penal - 1.0) * r.energy_unit
            dJ = np.where(nd, dJ * dbar, 0.0)
            dJ = cone_filter_transpose(dJ, self.radius, nd)
            dV = cone_filter_transpose(np.where(nd, dbar, 0.0) * self.vol_e, self.radius, nd)
            # Optimality criteria with a bisection on the volume multiplier.
            lo, hi = 1e-12, 1e12
            m = self.move
            while (hi - lo) / (hi + lo) > 1e-4:
                mid = 0.5 * (lo + hi)
                B = np.sqrt(np.maximum(-dJ, 1e-30) / np.maximum(dV, 1e-30) / mid)
                new = np.clip(rho * B, np.maximum(rho - m, 0.0), np.minimum(rho + m, 1.0))
                new = np.where(nd, new, 0.0)
                fb, _ = heaviside(cone_filter(new, self.radius, nd), beta, self.eta)
                if (np.where(nd, fb, 0.0).sum() * self.vol_e) > v_design:
                    lo = mid
                else:
                    hi = mid
            change = float(np.abs(new - rho).max())
            rho = new
            vol_now = float(np.where(nd, bar, 0.0).sum() * self.vol_e + v_fixed)
            rec = {"iteration": it, "J": J, "volume": vol_now, "beta": beta, "change": change,
                   **{f"compliance_{c.name}": float(x) for c, x in zip(self.cases, comps)},
                   "pcg_max": max(r.iterations for r in results)}
            history.append(rec)
            if verbose:
                print(f"  simp {it:3d}  J {J:10.2f}  vol {vol_now / 1000:8.2f} cm3  beta {beta:3.0f}  "
                      f"change {change:.3f}  pcg {rec['pcg_max']}", flush=True)
            if callback:
                callback(it, rho, bar, rec)
        filt = cone_filter(rho, self.radius, nd)
        bar, _ = heaviside(filt, beta, self.eta)
        bar = np.where(nd, bar, 0.0)
        thr = self.threshold_for_volume(filt)
        total = np.where(nd, bar, 0.0).sum() * self.vol_e + v_fixed
        return SIMPResult(bar, filt, thr, history, total / ((nd.sum() + d.solid.sum()) * self.vol_e))

    def threshold_for_volume(self, field: np.ndarray) -> float:
        """The level (on ``field``, design elements) whose superlevel set has the budgeted volume."""
        d = self.domain
        v_design = self.volume - d.solid.sum() * self.vol_e
        vals = np.sort(field[d.design])[::-1]
        k = int(round(v_design / self.vol_e))
        k = int(np.clip(k, 1, len(vals)))
        return float(vals[k - 1])
