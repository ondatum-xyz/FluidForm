import numpy as np, time
from fluidform.ir import tape, numpy_eval
from scenes import SCENES
p = np.random.default_rng(0).uniform(-2, 2, (200000, 3))
for name, f in SCENES.items():
    node = f(); t0=time.perf_counter(); tp = tape.build(node); tb=time.perf_counter()-t0
    ref = numpy_eval.evaluate(node, p); got = tape.eval_numpy(tp, p)
    print(name, "instrs", len(tp), "ssa", tp.n_ssa, "slots", tp.n_slots, "consts", len(tp.consts), f"build {tb*1e3:.1f}ms",
          "maxabs", np.nanmax(np.abs(ref-got)), "bitwise", np.array_equal(ref, got, equal_nan=True))
