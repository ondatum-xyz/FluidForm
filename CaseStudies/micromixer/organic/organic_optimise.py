"""Size a two-fluid micromixer for the least driving pressure, inside a priming-volume budget and a short mixing section.

    minimise    pressure needed to pass the wanted total flow
    subject to  Q_A / Q_B = wanted ratio            (viscosity-corrected, shared pressure)
                priming volume (both trees + mixing section) <= budget
                the mixing index reaches 0.99 by the end of a mixing section no longer than the budget
                the chip is no wider than 2.5 mm where the leaves meet
                wall between sibling branches >= WALL;  W_MIN <= every width <= W_MAX
                the focusing taper's half-angle <= 30 deg

The unknowns are the lamella period, the stem and branch widths of each tree, and the mixing section's
narrow width, taper length and straight length (the leaf widths follow: the leaves split each period in the
volume ratio, so both fluids meet at the same speed). The mixing section narrows after the leaves meet, which
thins the stripes: diffusion needs the integral of dx/W, not the length.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from organic_model import Design, Spec, WALL, W_MIN, W_MAX, TAPER_MAX, mix_viscosity, D0, mixing_time, H


def unpack(x, K, spec):
    lam = np.exp(x[0])
    f = spec.f
    wa = np.exp(x[1:K + 2])          # stem, then one diameter per level (the last is the leaf)
    wb = np.exp(x[K + 2:2 * K + 3])
    Wn, Lt, Ls = np.exp(x[2 * K + 3:2 * K + 6])
    return Design(spec, K, lam, wa, wb, Wn=Wn, Lt=Lt, Ls=Ls)


def cons(x, K, spec):
    d = unpack(x, K, spec)
    qa, qb, q = d.flows()
    t_need, t_eq = d.mixing()
    ceq = np.array([np.log(qa / qb) - np.log(spec.ratio)])
    taper_min = max(d.W_mix - d.Wn, 0.0) / 2.0 / np.tan(TAPER_MAX)
    c = np.concatenate([
        [np.log(spec.V_budget_ul * 1e-9 / d.volume())],              # >= 0
        [np.log(t_eq / t_need)],                                      # >= 0
        [np.log(spec.L_budget_mm * 1e-3 / d.L_total)],                # >= 0
        [np.log(d.W_mix / d.Wn)],                                     # narrowing only
        [np.log(spec.W_max_mm * 1e-3 / d.W_mix)],                     # chip width where the leaves meet
        [d.Lt / max(taper_min, 1e-9) - 1.0],                          # not steeper than 30 deg
        d.tree_a.clearance() / WALL - 1.0, d.tree_b.clearance() / WALL - 1.0,
        # leaves interleave across the chamber: each fits in half a period
        [d.lam / 2 / (d.tree_a.widths[-1] + WALL) - 1.0, d.lam / 2 / (d.tree_b.widths[-1] + WALL) - 1.0],
        # a tree that tapers smoothly: each level at most as wide as its parent and at least 0.6 of it
        d.tree_a.widths[1:] / d.tree_a.widths[:-1] - 0.6, 1.0 - d.tree_a.widths[1:] / d.tree_a.widths[:-1],
        d.tree_b.widths[1:] / d.tree_b.widths[:-1] - 0.6, 1.0 - d.tree_b.widths[1:] / d.tree_b.widths[:-1]])
    return ceq, c


def optimise(spec: Spec, K: int, restarts: int = 6, seed: int = 0):
    rng = np.random.default_rng(seed)
    best = None
    lo, hi = np.log(W_MIN), np.log(W_MAX)
    bounds = ([(np.log(2 * WALL), hi)] + [(lo, hi)] * (2 * (K + 1))
              + [(lo, hi), (np.log(0.2e-3), np.log(20e-3)), (np.log(0.2e-3), np.log(20e-3))])
    for i in range(restarts):
        lam0 = rng.uniform(150e-6, 500e-6)
        stem = rng.uniform(150e-6, 500e-6)
        x0 = [np.log(lam0)]
        for _ in range(2):      # near the Murray taper for round tubes (diameter falls by 2^(-1/3) per fork)
            x0 += list(np.log(stem * 2 ** (-np.arange(K + 1) / 3.0) * rng.uniform(0.8, 1.2)))
        x0 += [np.log(rng.uniform(120e-6, 400e-6)), np.log(rng.uniform(1e-3, 3e-3)), np.log(rng.uniform(2e-3, 6e-3))]
        x0 = np.clip(x0, [b[0] for b in bounds], [b[1] for b in bounds])
        res = minimize(lambda x: unpack(x, K, spec).pressure_needed() / 1e3, x0, method="SLSQP", bounds=bounds,
                       constraints=[{"type": "eq", "fun": lambda x: cons(x, K, spec)[0]},
                                    {"type": "ineq", "fun": lambda x: cons(x, K, spec)[1]}],
                       options=dict(maxiter=500, ftol=1e-10))
        ceq, c = cons(res.x, K, spec)
        ok = abs(ceq[0]) < 1e-5 and c.min() > -1e-5
        if ok and (best is None or res.fun < best[0]):
            best = (res.fun, res.x)
    return None if best is None else unpack(best[1], K, spec)


def baseline(spec: Spec, K: int, design_ratio: float):
    """The design someone would make without the viscosity (and optionally the volume) correction:
    optimise for ``design_ratio`` with both fluids at fluid A's viscosity, then use it with the real fluids."""
    s0 = Spec(mu_a=spec.mu_a, mu_b=spec.mu_a, ratio=design_ratio, V_budget_ul=spec.V_budget_ul,
              q_ul_min=spec.q_ul_min, mix_target=spec.mix_target, L_budget_mm=spec.L_budget_mm, W_max_mm=spec.W_max_mm)
    d0 = optimise(s0, K)
    if d0 is None:
        return None
    return Design(spec, K, d0.lam, d0.wa, d0.wb, Wn=d0.Wn, Lt=d0.Lt, Ls=d0.Ls)


def straight_length(d: Design) -> float:
    """Length of a plain straight channel (no taper) that would give the same mixing: I = L / W_mix."""
    t_need, _ = d.mixing()
    qa, qb, q = d.flows()
    return t_need * q / (d.W_mix * H)


if __name__ == "__main__":
    spec = Spec()
    for K in (3,):
        d = optimise(spec, K)
        if d is None:
            print(K, "infeasible"); continue
        qa, qb, q = d.flows(); tn, te = d.mixing(); P = d.pressure_needed()
        print(f"K={K} lam={d.lam*1e6:4.0f}um W={d.W_mix*1e3:.2f}mm -> {d.Wn*1e3:.2f}mm  Lt={d.Lt*1e3:.2f} Ls={d.Ls*1e3:.2f}mm "
              f"(straight would be {straight_length(d)*1e3:.0f}mm) V={d.volume()*1e9:.2f}uL P={P/1e3:.2f}kPa ratio={qa/qb:.4f} t_need={tn:.1f}s")
