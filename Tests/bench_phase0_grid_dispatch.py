#!/usr/bin/env python3
"""
bench_phase0_grid_dispatch.py — issue #65 Phase 0 profiling gate.

Question Phase 0 exists to answer (issue #65, "Phase 0 — profiling gate"):
at the type_id == 33 dispatch in `evaluate_primitive` (SceneRenderer.py
~4111-4122):

    if ti.static(len(self.grid_objects) > 0):
        for gi in ti.static(range(len(self.grid_objects))):
            if int(params.x) == gi:
                dist = self.grid_objects[gi].SDF(p)

is the cost dominated by (a) warp divergence — different lanes needing
different `gi`, forcing the whole warp to serialize through every branch —
or (b) evaluation count — the SDF() calls themselves? Phase C (per-cell
candidate lists) only ever reduces *which* objects a point's cell lists as
candidates; it does nothing to the shape of this dispatch chain. If the
cost here is divergence-bound, Phase C cannot fix it and is a wash. If it
is eval-count-bound, Phase C is a real win.

Method: reproduce the exact dispatch pattern (ti.static-unrolled
index-compare-then-call) standalone, compiled once, with a runtime-selected
index array so ON/OFF-style comparisons share one compiled kernel — the
same "compile once, toggle at runtime" method issue #65's Phase B
follow-up investigation used (step counts / kernel identity over wall-clock
noise) after wall-clock-only benchmarking there produced non-reproducible
57% swings.

Three configurations over the same M query points, same N unrolled
objects, same compiled kernel:
  A) uniform:   every point selects gi=0            -> zero divergence,
                                                         full O(N) compare chain
  B) divergent: each point selects a random gi       -> full divergence,
                                                         full O(N) compare chain
  C) trivial:   N=1 (no compare chain, no divergence) -> pure eval floor

If A ~= C (compare chain is nearly free) and B >> A, the branch is
divergence-bound -> Phase C is dead on arrival, matches the issue's warning.
If A and B are both >> C and close to each other, cost scales with N
regardless of divergence -> still doesn't favor Phase C (compare chain
itself dominates, and cell lists don't shrink the compiled chain length).
Only if reducing candidates-per-point (simulated here by shrinking the
*queried* index range while N stays fixed, i.e. what Phase C would do
after building candidate lists) meaningfully cuts time versus B does
Phase C look real.

Not a pytest test: prints a report, exits 0.

Usage:
    python Tests/bench_phase0_grid_dispatch.py [--n 8 16 32] [--points 2000000]
"""
import argparse
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import taichi as ti

ti.init(arch=ti.gpu, offline_cache=True)


def make_kernel(n_objects: int):
    """Build one compiled kernel with `n_objects` ti.static-unrolled
    branches, mirroring evaluate_primitive's type_id==33 dispatch exactly.
    Each "object" is a sphere of a distinct radius/center so the SDF body
    is non-trivial (not optimized away) but cheap and uniform in cost
    across objects — isolating dispatch-chain effects from per-object cost
    variance.
    """
    centers = ti.Vector.field(3, dtype=ti.f32, shape=n_objects)
    radii = ti.field(dtype=ti.f32, shape=n_objects)
    centers_np = np.array(
        [[(i % 4) * 3.0, (i // 4) * 3.0, 0.0] for i in range(n_objects)],
        dtype=np.float32,
    )
    radii_np = np.array([1.0 + 0.1 * i for i in range(n_objects)], dtype=np.float32)
    centers.from_numpy(centers_np)
    radii.from_numpy(radii_np)

    points = ti.Vector.field(3, dtype=ti.f32, shape=())
    idx_field = ti.field(dtype=ti.i32, shape=())
    out = ti.field(dtype=ti.f32, shape=())

    @ti.kernel
    def dispatch_many(pts: ti.types.ndarray(dtype=ti.f32, ndim=2),
                       idxs: ti.types.ndarray(dtype=ti.i32, ndim=1),
                       result: ti.types.ndarray(dtype=ti.f32, ndim=1),
                       inner_reps: ti.i32):
        # A real march step re-evaluates the same dispatch chain many times
        # per pixel (128-256 steps), so the memory traffic per query is
        # negligible next to the repeated compare/eval work. A single pass
        # over `pts` is dominated by ndarray read/write bandwidth instead
        # (confirmed empirically: N and divergence had zero effect at
        # inner_reps=1). inner_reps amplifies the dispatch chain itself,
        # matching the ratio a real march loop has between the two.
        for i in range(pts.shape[0]):
            p = ti.Vector([pts[i, 0], pts[i, 1], pts[i, 2]])
            sel = idxs[i]
            dist = 1e10
            for _ in range(inner_reps):
                # Exact structural mirror of evaluate_primitive's
                # type_id==33 branch: ti.static-unrolled
                # index-compare-then-eval chain. p nudged each rep so the
                # compiler can't hoist/cache the result across iterations.
                q = p + dist * 1e-12
                for gi in ti.static(range(n_objects)):
                    if sel == gi:
                        dist = (q - centers[gi]).norm() - radii[gi]
            result[i] = dist

    return dispatch_many


def run_config(kernel, points_np, idx_np, label, repeats=5, inner_reps=200):
    result_np = np.zeros(points_np.shape[0], dtype=np.float32)
    # Warm up / compile.
    kernel(points_np, idx_np, result_np, inner_reps)
    ti.sync()
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        kernel(points_np, idx_np, result_np, inner_reps)
        ti.sync()
        times.append(time.perf_counter() - t0)
    return min(times), sum(times) / len(times), result_np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, nargs="+", default=[8, 16, 32])
    parser.add_argument("--points", type=int, default=200_000)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--inner-reps", type=int, default=200,
                         help="Dispatch-chain evaluations per point, amplifying "
                              "compute over memory traffic (a real march step "
                              "re-runs this chain ~128-256x per pixel).")
    args = parser.parse_args()

    rng = np.random.default_rng(0)
    M = args.points

    print(f"Phase 0 dispatch-cost profile — {M:,} points x {args.inner_reps} inner reps, "
          f"{args.repeats} repeats per config\n")
    print(f"{'N':>4}  {'config':<32}  {'min ms':>10}  {'mean ms':>10}  {'ratio vs C':>10}")
    print("-" * 76)

    for n in args.n:
        kernel = make_kernel(n)

        # Points: identical across configs so any timing delta is purely
        # due to the selected-index pattern, not point distribution.
        points_np = rng.uniform(-6, 6, size=(M, 3)).astype(np.float32)

        # A) uniform selection -> zero divergence, full N-branch compare chain
        idx_uniform = np.zeros(M, dtype=np.int32)
        min_a, mean_a, _ = run_config(kernel, points_np, idx_uniform,
                                       "A uniform (gi=0 every lane)", args.repeats,
                                       args.inner_reps)

        # B) divergent selection -> every lane wants a different object
        idx_divergent = rng.integers(0, n, size=M, dtype=np.int32)
        min_b, mean_b, _ = run_config(kernel, points_np, idx_divergent,
                                       "B divergent (random gi per lane)", args.repeats,
                                       args.inner_reps)

        # C) trivial baseline: N=1 kernel, no compare chain possible
        if n != 1:
            kernel1 = make_kernel(1)
            idx_c = np.zeros(M, dtype=np.int32)
            min_c, mean_c, _ = run_config(kernel1, points_np, idx_c,
                                           "C trivial (N=1, no chain)", args.repeats,
                                           args.inner_reps)
        else:
            min_c, mean_c = min_a, mean_a

        print(f"{n:>4}  {'A uniform (gi=0, N=' + str(n) + ')':<32}  {min_a*1000:10.3f}  {mean_a*1000:10.3f}  {min_a/min_c:10.2f}x")
        print(f"{n:>4}  {'B divergent (random gi, N=' + str(n) + ')':<32}  {min_b*1000:10.3f}  {mean_b*1000:10.3f}  {min_b/min_c:10.2f}x")
        print(f"{n:>4}  {'C trivial (N=1 baseline)':<32}  {min_c*1000:10.3f}  {mean_c*1000:10.3f}  {1.0:10.2f}x")
        print(f"      divergence premium (B / A): {min_b/min_a:.2f}x")
        print("-" * 76)

    print("\nInterpretation:")
    print("  A/C ratio ~= 1  -> compare chain itself is ~free; N doesn't matter much")
    print("  A/C ratio >> 1  -> compare chain cost scales with N regardless of divergence")
    print("  B/A ratio ~= 1  -> divergence adds little; cost is compare-chain/eval-count bound")
    print("  B/A ratio >> 1  -> divergence dominates -> Phase C (candidate lists) cannot help,")
    print("                     since it never removes the compiled unroll or the divergence")
    print("                     it causes when candidates in a cell still differ per-lane.")


if __name__ == "__main__":
    main()
