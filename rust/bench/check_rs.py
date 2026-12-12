import numpy as np
from fluidform.ir import numpy_eval
from scenes import SCENES
from rs import compile
rng = np.random.default_rng(42)
p = rng.uniform(-2.5, 2.5, (500_000, 3))
p[:5] = [[0,0,0],[1e-300,0,0],[0,5,0],[np.inf,0,0],[np.nan,1,1]]
for name, f in SCENES.items():
    node = f(); t, tp = compile(node)
    ref = numpy_eval.evaluate(node, p)
    for th in (1, 0):
        got = t.eval(p, threads=th)
        fin = np.isfinite(ref)
        diff = np.abs(ref[fin] - got[fin])
        neq = np.count_nonzero(~((ref == got) | (np.isnan(ref) & np.isnan(got))))
        print(f"{name:8s} threads={th} maxabs={diff.max():.3e} max_ulps={np.max(np.abs(ref[fin].view(np.int64)-got[fin].view(np.int64)))} mismatches={neq}/{len(p)} nan_ref={np.isnan(ref).sum()} nan_rs={np.isnan(got).sum()}")
