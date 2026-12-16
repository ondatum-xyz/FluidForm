"""Write the two real shapes as plain files the Rust benchmarks read: WGSL text, parameters, box."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from shapes2 import ROOT, manifold

def write(name, body, helpers, k, lo, hi, lipschitz):
    d = ROOT / "bench/data"
    (d / f"{name}.body.wgsl").write_text(body.replace("PFX_", "u_"))
    (d / f"{name}.helpers.wgsl").write_text(helpers.replace("PFX_", "u_"))
    np.concatenate([[lipschitz], lo, hi, k]).astype("<f8").tofile(d / f"{name}.f64")
    print(name, len(k), "params", lo, hi, lipschitz)

em, k, lo, hi = manifold()
cls = em.Manifold
write("manifold", cls.WGSL, cls.HELPERS, k, lo, hi, em.Manifold.LIPSCHITZ)
z = np.load(ROOT / "bench/data/manifold_1m.npz")
np.concatenate([z["P"].T.ravel(), z["d"]]).astype("<f8").tofile(ROOT / "bench/data/manifold_1m.f64")

import example_heat_exchanger as hx  # noqa: E402
rng = np.random.default_rng(0)
for o in hx.build_heat_exchanger_objects():
    ir = o.custom_ir()
    lo, hi = map(np.asarray, ir.bounds)
    name = "hx_" + str(getattr(o, "name", None) or type(o).__name__).replace(" ", "_").lower()
    write(name, ir.wgsl, ir.helpers, np.array(ir.params, float), lo, hi, ir.lipschitz or np.nan)
    P = rng.uniform(lo - 5, hi + 5, (100_000, 3))
    d = ir.fn(P, ir.params)
    np.concatenate([P.T.ravel(), d]).astype("<f8").tofile(ROOT / f"bench/data/{name}_ref.f64")
