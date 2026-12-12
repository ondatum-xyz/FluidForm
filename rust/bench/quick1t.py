import sys, time, numpy as np
from fluidform.ir import numpy_eval
from scenes import SCENES
from rs import compile
import fluidform_core
p = np.random.default_rng(0).uniform(-2, 2, (2_000_000, 3))
for name in sys.argv[1:]:
    node = SCENES[name](); t, tp = compile(node)
    w = []
    for _ in range(4):
        t0 = time.perf_counter(); r = t.eval(p, threads=1); w.append(time.perf_counter() - t0)
    wa = []
    for _ in range(6):
        t0 = time.perf_counter(); r = t.eval(p, threads=0); wa.append(time.perf_counter() - t0)
    ref = numpy_eval.evaluate(node, p[:200000])
    print(f"CH={fluidform_core.CHUNK} {name}: 1T best {min(w):.3f}s  allT best {min(wa):.4f}s  maxabs vs numpy {np.nanmax(np.abs(r[:200000]-ref)):.2e}")
