"""Optimise the cooler with each gyroid type configuration, in three mass regimes."""
import sys, io, json, time, contextlib
sys.path.insert(0, 'Examples/Advanced')
import numpy as np
import example_cpu_cooler as c

model = c.CoolerPhysics()
CONFIGS = [("planar only", dict(freeze_w=True, start_w=[1, 0, 0])),
           ("cylindrical only", dict(freeze_w=True, start_w=[0, 1, 0])),
           ("spherical only", dict(freeze_w=True, start_w=[0, 0, 1])),
           ("free, from planar", dict(freeze_w=False, start_w=[1, 0, 0])),
           ("free, from an even mix", dict(freeze_w=False, start_w=[1 / 3, 1 / 3, 1 / 3]))]
REGIMES = [("mass-weighted objective", None), ("fin block capped at 250 g", 250.0), ("fin block capped at 180 g", 180.0)]
results, designs = [], {}
t0 = time.time()
for rname, cap in REGIMES:
    c.MAX_COOLER_G = None if cap is None else c.BASE_FRAME_G + cap
    for cname, kw in CONFIGS:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            phi, g, w, ev, base, frames, mass = c.optimise(model, **kw)
        log = buf.getvalue()
        its = [ln for ln in log.splitlines() if "converged" in ln or "stopped" in ln]
        r = dict(regime=rname, config=cname, die=ev.t_die, r_th=ev.r_th, fin_g=1e3 * mass, cfm=ev.cfm,
                 objective=ev.J + c.MASS_WEIGHT * mass, w=[float(x) for x in w.mean(0)], g_mean=float(g.mean()),
                 phi_mean=float(phi.mean()), note=its[-1].replace("[cooler] ", "") if its else "")
        results.append(r)
        designs[f"{rname}|{cname}"] = (phi.astype(np.float32), g.astype(np.float32), w.astype(np.float32))
        print(f"[{time.time() - t0:5.0f}s] {rname:26s} {cname:24s} die {r['die']:5.2f} C  fin {r['fin_g']:5.0f} g  R_th {r['r_th']:.4f}  "
              f"obj {r['objective']:6.3f}  w {r['w'][0]:.2f}/{r['w'][1]:.2f}/{r['w'][2]:.2f}  g {r['g_mean']:.2f}  {r['note']}", flush=True)
json.dump(results, open(sys.argv[1] + "/type_study.json", "w"), indent=1)
np.savez(sys.argv[1] + "/type_study_designs.npz", **{k: np.concatenate([a.ravel()[:, None] if a.ndim == 1 else a for a in v], axis=1) for k, v in designs.items()})
print("done", flush=True)
