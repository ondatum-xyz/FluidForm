"""The two real shapes Part 2 is measured on, from the fixed reference (42a0542).

build_manifold() runs the example's router (deterministic); its packed parameters are cached in bench/data."""
import os, pickle, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
REF = Path(os.environ.get("FLUIDFORM_PATH", str(ROOT / ".ref" / "fluidform")))
for p in (REF, REF / "Examples" / "Advanced"):
    sys.path.insert(0, str(p))
import numpy as np  # noqa: E402

def manifold():
    import example_manifold as em
    f = ROOT / "bench/data/manifold_k.pkl"
    if f.exists():
        k, lo, hi = pickle.loads(f.read_bytes())
    else:
        m = em.build_manifold()
        k, (lo, hi) = list(map(float, m.sdf_params())), m.sdf_bounds()
        lo, hi = list(map(float, lo)), list(map(float, hi))
        f.parent.mkdir(exist_ok=True); f.write_bytes(pickle.dumps((k, lo, hi)))
    return em, np.array(k), np.array(lo), np.array(hi)
