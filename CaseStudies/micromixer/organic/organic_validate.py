"""Check the organic mixer's closed-form flows against a nodal solve of every tube, then with random etch/print error.
(Round-tube resistance is the exact Hagen-Poiseuille result, so only the network and the tolerance are checked.)"""
import json, math
import numpy as np
from organic_model import Design, Spec, tube_resistance, resistance, mix_viscosity, L_LEAF
from organic_optimise import optimise


def edges_of(d, rng=None, bias=0.0, sigma=0.0):
    w = lambda x: max(x + bias + (rng.normal(0, sigma) if rng is not None and sigma else 0.0), 15e-6)
    E = []
    for tag, tr in (("A", d.tree_a), ("B", d.tree_b)):
        E.append((f"{tag}_in", f"{tag}0:0", w(tr.widths[0]), tr.stem, tr.mu, "tube"))
        geo = tr.level_geometry()
        for k in range(tr.K):
            for j in range(2 ** k):
                for s in (0, 1):
                    E.append((f"{tag}{k}:{j}", f"{tag}{k+1}:{2*j+s}", w(tr.widths[1 + k]), geo[k][1], tr.mu, "tube"))
        for j in range(2 ** tr.K):
            E.append((f"{tag}{tr.K}:{j}", "J", w(tr.widths[-1]), L_LEAF, tr.mu, "tube"))
    mu_m = mix_viscosity(d.spec.mu_a, d.spec.mu_b, d.spec.f)
    sl = d.slices()
    for i, (wm, lm) in enumerate(sl):
        E.append(("J" if i == 0 else f"M{i}", "out" if i == len(sl) - 1 else f"M{i+1}", max(wm + bias, 15e-6), lm, mu_m, "slab"))
    return E


def solve(E, P):
    names = sorted({e[0] for e in E} | {e[1] for e in E}); idx = {n: i for i, n in enumerate(names)}; n = len(names)
    R = lambda w, L, mu, k: float(tube_resistance(w, L, mu) if k == "tube" else resistance(w, L, mu))
    G = np.zeros((n, n))
    for a, b, w, L, mu, k in E:
        g = 1.0 / R(w, L, mu, k); i, j = idx[a], idx[b]
        G[i, i] += g; G[j, j] += g; G[i, j] -= g; G[j, i] -= g
    fixed = {idx["A_in"]: P, idx["B_in"]: P, idx["out"]: 0.0}
    free = [i for i in range(n) if i not in fixed]; fx = list(fixed)
    p = np.zeros(n)
    for i, v in fixed.items(): p[i] = v
    p[free] = np.linalg.solve(G[np.ix_(free, free)], -G[np.ix_(free, fx)] @ p[fx])
    return np.array([(p[idx[a]] - p[idx[b]]) / R(w, L, mu, k) for a, b, w, L, mu, k in E]), [e[:2] for e in E]


def run(d, n_mc=1000, bias_um=3.0, sigma_um=2.0, seed=1):
    P = d.pressure_needed(); qa0, qb0, _ = d.flows(P)
    f, ed = solve(edges_of(d), P)
    la = [i for i, e in enumerate(ed) if e[1] == "J" and e[0].startswith("A")]; lb = [i for i, e in enumerate(ed) if e[1] == "J" and e[0].startswith("B")]
    nominal = dict(model_ratio=qa0 / qb0, nodal_ratio=f[la].sum() / f[lb].sum(),
                   leaf_spread_a=float(f[la].max() / f[la].min() - 1), leaf_spread_b=float(f[lb].max() / f[lb].min() - 1))
    rng = np.random.default_rng(seed); r, ca, cb = [], [], []
    for _ in range(n_mc):
        bias = rng.choice([-1, 1]) * bias_um * 1e-6 * rng.random()
        g, _ = solve(edges_of(d, rng, bias, sigma_um * 1e-6), P)
        r.append(g[la].sum() / g[lb].sum()); ca.append(g[la].std() / g[la].mean()); cb.append(g[lb].std() / g[lb].mean())
    r = np.array(r) / (qa0 / qb0)
    return dict(nominal=nominal, mc=dict(n=n_mc, bias_um=bias_um, sigma_um=sigma_um, ratio_std=float(r.std()),
                ratio_p5=float(np.percentile(r, 5)), ratio_p95=float(np.percentile(r, 95)), leaf_cv_a=float(np.mean(ca)), leaf_cv_b=float(np.mean(cb))))


if __name__ == "__main__":
    d = optimise(Spec(), 3)
    res = run(d); print(json.dumps(res, indent=1)); json.dump(res, open("organic_validation.json", "w"), indent=1)
