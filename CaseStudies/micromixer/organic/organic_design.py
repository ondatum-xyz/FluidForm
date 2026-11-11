"""Optimise the organic two-tree mixer (K = 3) and write organic_design.json for the FluidForm scene."""
import json
import numpy as np
from organic_model import Spec, H, ANGLE, L_STEM, L_LEAF, mix_viscosity, intensity, D0
from organic_optimise import optimise, straight_length

if __name__ == "__main__":
    spec = Spec()
    d = optimise(spec, 3)
    qa, qb, q = d.flows(); tn, te = d.mixing()
    D = D0 * 1e-3 / mix_viscosity(spec.mu_a, spec.mu_b, qa / q)
    out = dict(
        spec=dict(mu_a=spec.mu_a, mu_b=spec.mu_b, ratio=spec.ratio, q_ul_min=spec.q_ul_min, V_budget_ul=spec.V_budget_ul,
                  L_budget_mm=spec.L_budget_mm, W_max_mm=spec.W_max_mm, target=spec.mix_target),
        K=3, lam_mm=d.lam * 1e3, W_mix_mm=d.W_mix * 1e3, W_narrow_mm=d.W_narrow * 1e3, L_taper_mm=d.Lt * 1e3, L_straight_mm=d.Ls * 1e3,
        depth_mm=H * 1e3, angle_deg=float(np.degrees(ANGLE)), stem_mm=[d.tree_a.stem * 1e3, d.tree_b.stem * 1e3],
        leaf_len_mm=L_LEAF * 1e3,
        a_diam_mm=list(np.asarray(d.tree_a.widths) * 1e3), b_diam_mm=list(np.asarray(d.tree_b.widths) * 1e3),
        P_kpa=d.pressure_needed() / 1e3, V_ul=d.volume() * 1e9, Q_ul_min=q * 6e10, ratio=qa / qb, f=qa / q,
        t_need=tn, t_eq=te, L_plain_mm=straight_length(d) * 1e3, mixed_at_exit=1.0 - intensity(qa / q, d.lam, D, te))
    json.dump(out, open("organic_design.json", "w"), indent=1)
    print(json.dumps(out, indent=1))
