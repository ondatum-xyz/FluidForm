"""Adjoint optimiser for a stress-graded lattice (structural optimisation, S4).

Inside a part's outline, a thin solid skin wraps a TPMS sheet lattice whose
relative density varies from cell to cell. The lattice is solved as a
continuum (``VoxelFEA`` on a coarse grid) with the Gibson-Ashby laws fitted
from unit-cell runs (``fluidform.physics.lattice``). The optimiser changes the
density field to

    minimise   J = (sum_c C_c^q)^(1/q)               compliance over the load cases
    subject to the mass budget
               G = (sum_{c,e} (sigma_ce / sigma_allow)^P)^(1/P) <= 1   (p-norm stress)

with gradients from the adjoint method: compliance is self-adjoint
(dC/drho = -u'(dK/drho)u); the p-norm stress needs one extra solve per load
case, K lambda = dG/du, and then dG/drho = explicit - lambda'(dK/drho)u.

The wall stress in a lattice element is the continuum von Mises stress times
the stress amplification k(rho) from the unit cells; a skin element carries
the plain continuum stress. Elements are filtered (a cone of ``radius`` cells,
so the density cannot change faster than the lattice can follow), bounded
by [rho_lo, rho_hi] (rho_lo is what the minimum printable wall allows), and
moved by at most ``move`` per iteration.

Limits: the stress is the macroscopic one scaled by k, not the stress in the
real walls (the full-resolution check in the case study measures that);
hydrostatic macroscopic stress has zero von Mises stress and is not
amplified by k; the p-norm constraint is satisfied by a multiplier updated
each iteration, so a run that has not converged may be slightly infeasible.
"""

from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence

import numpy as np

from .fea import VoxelFEA
from .lattice import GibsonAshby
from .materials import MechanicalMaterial
from .topopt import CaseLoads, DesignDomain, cone_filter, cone_filter_transpose


@dataclass
class GradedResult:
    rho: np.ndarray            # design variable
    rho_filtered: np.ndarray   # relative density of the drawn lattice, design elements
    skin: np.ndarray
    history: List[dict]
    mass_volume: float         # mm^3 of solid


class GradedLatticeOptimiser:
    """Parameters
    ----------
    domain : DesignDomain
        ``design``: elements that hold lattice (and skin); ``solid``: always solid; the rest empty.
    skin : (nx, ny, nz) array
        Solid fraction of each design element taken by the skin (0..1).
    law : GibsonAshby
    mass_volume : float
        Budget, mm^3 of solid (skin + lattice + fixed-solid elements).
    yield_strength, safety_factor : float
        sigma_allow = yield / safety_factor, MPa.
    """

    def __init__(self, domain: DesignDomain, cell: float, material: MechanicalMaterial, cases: Sequence[CaseLoads],
                 law: GibsonAshby, skin: np.ndarray, mass_volume: float, rho_bounds=(0.30, 0.65),
                 safety_factor: float = 1.5, radius: float = 2.0, q: float = 4.0, pnorm: float = 12.0,
                 move: float = 0.03, solver_kwargs: Optional[dict] = None, emin: float = 1e-6):
        self.domain, self.cell, self.material, self.cases, self.law = domain, cell, material, list(cases), law
        self.skin = np.where(domain.design, np.asarray(skin, float), 0.0)
        self.mass_volume = mass_volume
        self.lo, self.hi = rho_bounds
        self.sigma_allow = material.yield_strength / safety_factor
        self.radius, self.q, self.P, self.move, self.emin = radius, q, pnorm, move, emin
        self.vol_e = cell ** 3
        # elements whose density can matter: design elements not entirely skin
        self.free = domain.design & (self.skin < 0.98)
        self.fea = None
        self.solver_kwargs = solver_kwargs or {}
        self._x0 = [None] * len(self.cases)
        self._x0a = [None] * len(self.cases)
        self.tol = 1e-3
        self.mu = 0.0
        self.c_adapt = 1.0

    # -- model ------------------------------------------------------------------
    def _stiffness(self, rb):
        d = self.domain
        s = np.zeros(d.shape)
        E = self.law.E_rel(rb)
        s[d.design] = (self.skin + (1.0 - self.skin) * E)[d.design] + self.emin
        s[d.solid] = 1.0
        return s

    def _beta(self, rb):
        """Wall-stress factor of a design element: skin share plus lattice share x k(rho) E(rho)."""
        return self.skin + (1.0 - self.skin) * self.law.k(rb) * self.law.E_rel(rb)

    def _dbeta(self, rb):
        return (1.0 - self.skin) * (self.law.dk(rb) * self.law.E_rel(rb) + self.law.k(rb) * self.law.dE_rel(rb))

    def mass(self, rb) -> float:
        d = self.domain
        m = (self.skin + (1.0 - self.skin) * rb)[d.design].sum() * self.vol_e
        return float(m + d.solid.sum() * self.vol_e)

    def _filter(self, rho):
        return cone_filter(rho, self.radius, self.free)

    def _filter_t(self, g):
        return cone_filter_transpose(g, self.radius, self.free)

    def _rb(self, rho):
        """Filtered density; elements that are entirely skin keep rho_hi (unused)."""
        rb = np.where(self.free, self._filter(rho), self.hi)
        return np.clip(rb, self.lo, self.hi)

    def evaluate(self, rho: np.ndarray, with_gradient: bool = True):
        """Solve all cases; objective, stress measure and (optionally) their gradients wrt rho."""
        d = self.domain
        rb = self._rb(rho)
        st = self._stiffness(rb)
        if self.fea is None:
            self.fea = VoxelFEA(st, self.cell, self.material, **self.solver_kwargs)
        else:
            self.fea.update_stiffness(st)
        res = []
        for i, c in enumerate(self.cases):
            r = self.fea.solve(c.force, c.fixed, tol=self.tol, x0=self._x0[i])
            self._x0[i] = r.u
            res.append(r)
        comps = np.array([r.compliance for r in res])
        J = float((comps ** self.q).sum() ** (1.0 / self.q))
        beta = self._beta(rb)
        sel = d.design
        sig = []
        for r in res:
            vm_unit = np.where(st > 0, r.von_mises / np.maximum(st, 1e-12), 0.0)
            sig.append(np.where(sel, vm_unit * beta / self.sigma_allow, 0.0))
        sig = np.array(sig)
        pn = float((sig ** self.P).sum() ** (1.0 / self.P))
        smax = float(sig.max())
        out = {"rho_b": rb, "J": J, "compliances": comps, "sigma_ratio_max": smax, "pnorm": pn,
               "results": res, "sig": sig}
        if not with_gradient:
            return out
        dE = (1.0 - self.skin) * self.law.dE_rel(rb)
        w = (comps / J) ** (self.q - 1.0)
        dJ = np.zeros(d.shape)
        for wc, r in zip(w, res):
            dJ -= wc * dE * r.energy_unit
        dJ = np.where(self.free, dJ, 0.0)
        # p-norm stress adjoint
        c = max(smax / max(pn, 1e-12), 1.0)       # relaxation: p-norm underestimates the max
        out["c"] = c
        dG = np.zeros(d.shape)
        dbeta = self._dbeta(rb)
        for i, (r, ci) in enumerate(zip(res, self.cases)):
            vm_unit = np.where(st > 0, r.von_mises / np.maximum(st, 1e-12), 0.0)
            dGds = np.where(sel, pn ** (1.0 - self.P) * sig[i] ** (self.P - 1.0), 0.0)     # dG/dsigma-hat
            # explicit part: sigma_hat = vm_unit * beta / allow
            dG += np.where(self.free, dGds * vm_unit * dbeta / self.sigma_allow, 0.0)
            # adjoint: K lam = sum_e dG/dsigma_e * beta_e/allow * d vm_unit/du
            coef = np.where(sel, dGds * beta / self.sigma_allow, 0.0)
            rhs = self.fea.vm_adjoint_rhs(r.u, coef)
            lam = self.fea.solve(rhs, ci.fixed, tol=self.tol, x0=self._x0a[i])
            self._x0a[i] = lam.u
            e_sum = self.fea.element_energy(r.u + lam.u)
            cross = 0.5 * (e_sum - r.energy_unit - lam.energy_unit)
            dG -= np.where(self.free, cross * dE, 0.0)
        out["dJ"] = self._filter_t(dJ)
        out["dG"] = self._filter_t(dG * c)
        return out

    # -- optimisation ------------------------------------------------------------------
    def run(self, iterations: int = 60, rho0: Optional[np.ndarray] = None, callback: Optional[Callable] = None,
            verbose: bool = True) -> GradedResult:
        d = self.domain
        fr = self.free
        if rho0 is None:
            # uniform density that meets the mass budget
            lo, hi = self.lo, self.hi
            for _ in range(50):
                mid = 0.5 * (lo + hi)
                if self.mass(np.where(fr, mid, self.hi)) > self.mass_volume:
                    hi = mid
                else:
                    lo = mid
            rho0 = np.where(fr, 0.5 * (lo + hi), self.hi)
        rho = rho0.copy()
        history = []
        J0 = None
        for it in range(iterations):
            ev = self.evaluate(rho)
            if J0 is None:
                J0 = ev["J"]
            g = ev["c"] * ev["pnorm"]
            # multiplier on the stress constraint (dual ascent on log g)
            self.mu = max(0.0, self.mu + 0.5 * np.log(max(g, 1e-6))) if it > 2 else 0.0
            grad = ev["dJ"] / J0 + self.mu * ev["dG"]
            scale = np.percentile(np.abs(grad[fr]), 95) + 1e-30
            s = grad / scale
            vw = self._filter_t(np.where(fr, 1.0 - self.skin, 0.0) * self.vol_e)
            vw = vw / (vw[fr].mean() + 1e-30)
            m = self.move * (self.hi - self.lo)
            lo_l, hi_l = -50.0, 50.0
            for _ in range(60):
                lam = 0.5 * (lo_l + hi_l)
                new = np.clip(rho - m * np.clip(s + lam * vw, -1.0, 1.0), np.maximum(rho - m, self.lo),
                              np.minimum(rho + m, self.hi))
                new = np.where(fr, new, self.hi)
                if self.mass(self._rb(new)) > self.mass_volume:
                    lo_l = lam
                else:
                    hi_l = lam
            change = float(np.abs(new - rho)[fr].max())
            rec = {"iteration": it, "mass_g": self.mass(ev["rho_b"]) * self.material.density * 1e-3,
                   "J": ev["J"], "sigma_ratio_max": ev["sigma_ratio_max"], "pnorm": g, "mu": self.mu,
                   "min_safety_factor": self.material.yield_strength / max(ev["sigma_ratio_max"] * self.sigma_allow, 1e-9),
                   "change": change, "pcg_max": max(r.iterations for r in ev["results"]),
                   **{f"compliance_{c.name}": float(x) for c, x in zip(self.cases, ev["compliances"])}}
            history.append(rec)
            if verbose:
                print(f"  graded {it:3d}  J {ev['J']:9.2f}  mass {rec['mass_g']:7.1f} g  SF_min {rec['min_safety_factor']:5.2f}"
                      f"  G {g:5.2f}  mu {self.mu:5.2f}  change {change:.3f}  pcg {rec['pcg_max']}", flush=True)
            if callback:
                callback(it, rho, ev["rho_b"], rec)
            rho = new
        rb = self._rb(rho)
        return GradedResult(rho, rb, self.skin, history, self.mass(rb))
