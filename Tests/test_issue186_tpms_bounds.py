#!/usr/bin/env python3
"""
test_issue186_tpms_bounds.py — Issue #186 regression: the TPMS lattices'
distance never overestimates, so sphere tracing can't step through a wall.

Background
----------
A TPMS lattice's distance is NORM * (|val| - t) / freq (skeletal; val - t
for a sheet), val the level set at p * freq. Its Lipschitz constant is
NORM * max|grad val|, and it is a lower bound on the true distance only when
that is at most 1. Gyroid, Schwarz P and D reach |grad| = sqrt(3) (L 0.87),
Fischer-Koch 2.44 (L 0.98), Split-P 3.62 (L 0.91). Lidinoid (2.42) had
NORM 0.5, L 1.21; Neovius (7, at x = pi/2, y = z = 0) had 0.25, L 1.75. On a
thin-walled lattice 1.2% of random rays stepped through a Lidinoid wall and
13.7% through a Neovius one. #186 lowered their NORM to 0.41 and 0.14. The
zero set is unchanged (only the scale of the distance), so the geometry is
the same.

Checks
------
1  Each level set's max |grad|, sampled densely, is within the node's GRAD,
   and NORM * GRAD <= 1
2  Lipschitz: |d(p) - d(q)| <= |p - q| on close random pairs
3  Distance <= true distance: d(p) is at most the first hit a fine-step
   march finds along any ray from p
4  Brute-force march: sphere tracing finds the same first hit as a fine-step
   march on a thin-walled lattice (no tunnelling)
5  The WGSL lowering returns the NumPy distances (same NORM), when wgpu has
   an adapter

Usage
-----
    python Tests/test_issue186_tpms_bounds.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np

from fluidform.ir import formula, formulas, nodes as n, numpy_eval

PASS = "\033[32mPASS\033[0m"
FAIL = "\033[31mFAIL\033[0m"
SKIP = "\033[33mSKIP\033[0m"

_failures: list[str] = []

TPMS = (n.Gyroid, n.GyroidShell, n.SchwarzP, n.SchwarzD, n.Lidinoid, n.Neovius, n.FischerKoch, n.SplitP)
RNG = np.random.default_rng(186)


def _assert(cond: bool, name: str, detail: str = "") -> None:
    if cond:
        print(f"  {PASS}  {name}")
    else:
        msg = f"{name}: {detail}" if detail else name
        print(f"  {FAIL}  {msg}")
        _failures.append(msg)


def _grad_norm(f, P, h=1e-5):
    g = np.empty_like(P)
    for i in range(3):
        e = np.zeros(3)
        e[i] = h
        g[:, i] = (f(*(P + e).T) - f(*(P - e).T)) / (2.0 * h)
    return np.linalg.norm(g, axis=1)


def test_gradient_bound():
    print("1  max |grad val| <= GRAD, NORM * GRAD <= 1")
    for t in TPMS:
        ls = formulas.LEVEL_SETS[t]
        f = lambda x, y, z, ls=ls: ls(formula.NVec((x, y, z)))      # noqa: E731
        P = RNG.uniform(0.0, 2.0 * np.pi, (400_000, 3))
        g = _grad_norm(f, P)
        # climb from the steepest samples (a few gradient-ascent steps on |grad|^2)
        top = P[np.argsort(g)[-64:]]
        for _ in range(60):
            e = 1e-4
            base = _grad_norm(f, top) ** 2
            step = np.stack([(_grad_norm(f, top + e * np.eye(3)[i]) ** 2 - base) / e for i in range(3)], 1)
            top = top + 0.01 * step
        gmax = max(g.max(), _grad_norm(f, top).max())
        _assert(gmax <= t.GRAD * 1.001 and t.NORM * t.GRAD <= 1.0,
                f"{t.__name__}: sampled max |grad| {gmax:.4f} <= GRAD {t.GRAD}, L = {t.NORM * t.GRAD:.3f} <= 1")


def test_lipschitz_pairs():
    print("2  |d(p) - d(q)| <= |p - q|")
    for t in TPMS:
        node = t(1.0, 0.2)
        p = RNG.uniform(-1.0, 1.0, (200_000, 3))
        q = p + RNG.normal(size=p.shape) * 0.01
        ratio = np.abs(numpy_eval.evaluate(node, p) - numpy_eval.evaluate(node, q)) / np.linalg.norm(p - q, axis=1)
        _assert(ratio.max() <= 1.0, f"{t.__name__}: largest slope {ratio.max():.3f}")


def _fine_hits(f, ro, rd, tmax, h):
    """First t where the field goes negative, stepping h (inf: none)."""
    t_hit = np.full(len(ro), np.inf)
    alive = np.ones(len(ro), bool)
    for t in np.arange(0.0, tmax, h):
        idx = np.nonzero(alive)[0]
        if not len(idx):
            break
        hit = f(ro[idx] + t * rd[idx]) < 0.0
        t_hit[idx[hit]] = t
        alive[idx[hit]] = False
    return t_hit


def _sphere_trace(f, ro, rd, tmax, eps=1e-5):
    t = np.zeros(len(ro))
    t_hit = np.full(len(ro), np.inf)
    act = np.ones(len(ro), bool)
    for _ in range(5000):
        idx = np.nonzero(act)[0]
        if not len(idx):
            break
        d = f(ro[idx] + t[idx, None] * rd[idx])
        hit = d < eps
        t_hit[idx[hit]] = t[idx[hit]]
        act[idx[hit]] = False
        t[idx] += np.maximum(d, eps)
        act &= t < tmax
    return t_hit


def test_march():
    print("3, 4  distance <= first hit; sphere tracing never skips a thin wall")
    rays, tmax, h = 3000, 1.2, 2.5e-4
    for t in TPMS:
        node = t(1.0, 0.03)  # period 1, a thin wall (a few hundredths of a period)
        f = lambda P: numpy_eval.evaluate(node, P)
        ro = RNG.uniform(-2.0, 2.0, (rays, 3))
        rd = RNG.normal(size=(rays, 3))
        rd /= np.linalg.norm(rd, axis=1)[:, None]
        d0 = f(ro)
        ro, rd, d0 = ro[d0 > 0.0], rd[d0 > 0.0], d0[d0 > 0.0]
        fine = _fine_hits(f, ro, rd, tmax, h)
        hit = np.isfinite(fine)
        over = d0[hit] - (fine[hit] + h)
        _assert(over.max() <= 0.0, f"{t.__name__}: d(origin) <= fine first hit on {hit.sum()} rays",
                f"worst overshoot {over.max():.4f}")
        st = _sphere_trace(f, ro, rd, tmax)
        skipped = hit & ~(st <= fine + 2.0 * h)
        _assert(not skipped.any(), f"{t.__name__}: sphere trace = fine march on {hit.sum()} rays",
                f"{skipped.sum()} rays stepped through a wall")


def test_wgsl_matches_numpy():
    print("5  WGSL lowering = NumPy")
    from fluidform.ir import wgsl_run
    if not wgsl_run.available():
        print(f"  {SKIP}  no wgpu adapter")
        return
    pts = RNG.uniform(-1.5, 1.5, (20_000, 3)).astype(np.float32)
    for t in TPMS:
        node = t(0.9, 0.2)
        dw = np.asarray(wgsl_run.compile(node).evaluate(pts), np.float64)
        dn = numpy_eval.evaluate(node, pts.astype(np.float64))
        err = float(np.abs(dw - dn).max())
        _assert(err < 2e-4, f"{t.__name__}: WGSL vs NumPy max error {err:.1e}")


def main() -> int:
    test_gradient_bound()
    test_lipschitz_pairs()
    test_march()
    test_wgsl_matches_numpy()
    if _failures:
        print(f"\n{len(_failures)} failure(s)")
        return 1
    print("\nall passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
