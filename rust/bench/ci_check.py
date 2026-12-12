"""CI check: fluidform_core (Rust) vs numpy_eval.evaluate on the spike's scenes.

One line per scene and thread setting: max abs diff, max ULPs, bitwise mismatch
count, NaN agreement, and a timing vs NumPy. Exits non-zero only if a finite
result differs by more than 1e-12 relative (|d| / max(1, |ref|)) or the NaN /
inf pattern differs; last-bit libm differences (hypot/atan2/sin on glibc and
the MSVC CRT) are reported but allowed.

    python rust/bench/ci_check.py [N]      # default N = 200_000
"""
import os
import platform
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

import fluidform_core  # noqa: E402
from fluidform.ir import numpy_eval  # noqa: E402
from rs import compile  # noqa: E402
from scenes import SCENES  # noqa: E402

REL_TOL = 1e-12
N = int(sys.argv[1]) if len(sys.argv) > 1 else 200_000


def best(fn, reps):
    t = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        t.append(time.perf_counter() - t0)
    return min(t)


def main():
    print(f"platform={platform.platform()} machine={platform.machine()} python={platform.python_version()} "
          f"numpy={np.__version__} cpus={os.cpu_count()} module={fluidform_core.__file__}")
    rng = np.random.default_rng(42)
    p = rng.uniform(-2.5, 2.5, (N, 3))
    p[:5] = [[0, 0, 0], [1e-300, 0, 0], [0, 5, 0], [np.inf, 0, 0], [np.nan, 1, 1]]
    failed = False
    for name, f in SCENES.items():
        node = f()
        t, tp = compile(node)
        ref = numpy_eval.evaluate(node, p)
        t_np = best(lambda: numpy_eval.evaluate(node, p), 2)
        for th in (1, 0):
            got = t.eval(p, threads=th)
            t_rs = best(lambda: t.eval(p, threads=th), 3)
            fin = np.isfinite(ref)
            same_class = np.array_equal(np.isnan(ref), np.isnan(got)) and np.array_equal(
                np.isinf(ref), np.isinf(got)) and np.array_equal(ref[np.isinf(ref)], got[np.isinf(got)])
            d = np.abs(ref[fin] - got[fin])
            rel = d / np.maximum(1.0, np.abs(ref[fin]))
            ulps = np.abs(ref[fin].view(np.int64) - got[fin].view(np.int64))
            neq = int(np.count_nonzero(~((ref == got) | (np.isnan(ref) & np.isnan(got)))))
            bitwise = neq == 0
            ok = same_class and (rel.max() <= REL_TOL if rel.size else True)
            failed |= not ok
            print(f"{name:8s} threads={'all' if th == 0 else str(th):3s} instr={len(tp):5d} "
                  f"bitwise={'yes' if bitwise else 'NO '} mismatches={neq}/{N} maxabs={d.max():.3e} "
                  f"maxrel={rel.max():.3e} max_ulps={int(ulps.max())} nan_ref={int(np.isnan(ref).sum())} "
                  f"nan_rs={int(np.isnan(got).sum())} | numpy={t_np * 1e3:8.2f}ms rust={t_rs * 1e3:8.2f}ms "
                  f"speedup={t_np / t_rs:6.1f}x {'OK' if ok else 'FAIL'}", flush=True)
    print("RESULT:", "FAIL" if failed else "PASS")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
