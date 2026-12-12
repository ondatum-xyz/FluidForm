import time, numpy as np
from fluidform.ir import numpy_eval
from scenes import SCENES
from rs import compile
for name in ("sphere", "union50"):
    node = SCENES[name](); t, tp = compile(node)
    t0 = time.perf_counter(); compile(node); tc = time.perf_counter() - t0
    for N in (1, 1000, 10000):
        p = np.random.default_rng(1).uniform(-2, 2, (N, 3))
        def tm(fn, reps):
            best = 1e9
            for _ in range(reps):
                t0 = time.perf_counter(); fn(); best = min(best, time.perf_counter() - t0)
            return best
        rs = tm(lambda: t.eval(p, threads=1), 2000 if N < 10000 else 200)
        npy = tm(lambda: numpy_eval.evaluate(node, p), 200 if name == "sphere" else 20)
        print(f"{name:8s} N={N:6d} rust {rs*1e6:9.1f} us  numpy {npy*1e6:10.1f} us  ({npy/rs:5.1f}x)   tape build+load {tc*1e3:.1f} ms")
