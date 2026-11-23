#!/usr/bin/env python3
"""
test_field_splat.py — PointCloudField's splat on its two backends.

``PointCloudField.splat`` adds ``exp(-d^2 / (2 sigma^2))`` from each point to
the cells of the 3x3x3 block round its (clamped) cell whose centres are within
3 sigma. 0.4.1 moved it to a WGSL compute pass (integer atomics on exact
fixed-point weights; float32 tests too close to call are handed back to
NumPy) and kept the NumPy splat as the fallback.

  P1  NumPy = a brute-force loop over every point and its 27 neighbours
      (float64), on a skewed grid with points inside, outside and on cell
      boundaries
  P2  WGSL = NumPy to float32 rounding (relative 2e-6 per cell) with the same
      empty cells, on: Gaussian clouds of 50k and 500k points; 40 random boxes
      far from the origin with small sigmas, float32 and float64; points on cell
      boundaries (each handed back whole); cell centres with the cutoff at
      exactly the neighbour and diagonal distances (pairs handed back); float64
      points outside the box, NaN, inf and far away; many dispatches and
      several x-slabs of the grid; a hand-back list that overflows and reruns
  P3  ``BACKEND``: "numpy" never touches the GPU, "wgsl" always does, "auto"
      takes the GPU for big clouds and NumPy for small ones; ``update_field``
      writes the field and bumps ``version`` on both

The WGSL checks skip without wgpu. Run standalone:
    python Tests/test_field_splat.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import fluidform.field as ff
from fluidform.field import PointCloudField

_results = []


def check(name, ok, detail=""):
    _results.append(bool(ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def _wgpu():
    try:
        from fluidform.ir import wgsl_run
        return wgsl_run.available()
    except Exception:
        return False


def _brute(F, pts):
    res = np.array(F.res)
    out = np.zeros(F.res)
    lo, gs, s = F.bounds_min, F.grid_size, F.sigma
    for p in np.asarray(pts, np.float64):
        if not np.all(np.isfinite(p)):
            continue
        c = np.clip(np.floor((p - lo) / gs).astype(np.int64), 0, res - 1)
        for o in np.ndindex(3, 3, 3):
            j = c + np.array(o) - 1
            if np.any(j < 0) or np.any(j >= res):
                continue
            d2 = float(np.sum((lo + (j + 0.5) * gs - p) ** 2))
            if d2 < 9.0 * s * s:
                out[tuple(j)] += np.exp(-d2 / (2.0 * s * s))
    return out


def test_numpy_brute():
    print("P1 NumPy splat = brute force")
    rng = np.random.default_rng(7)
    F = PointCloudField(res=(9, 11, 13), bounds_min=(-4, -5, -3), bounds_max=(5, 6, 10), sigma=0.8)
    pts = rng.uniform(-7, 12, (1500, 3))
    pts[:200] = F.bounds_min + rng.integers(-1, 12, (200, 3)) * F.grid_size     # on boundaries
    got = F.splat_numpy(pts).astype(np.float64)
    want = _brute(F, pts)
    err = np.abs(got - want).max()
    check("1500 points (inside, outside, on boundaries) on a 9x11x13 grid", err <= 1e-5 * want.max(),
          f"max diff {err:.2e} of {want.max():.1f}")


def _compare(name, F, pts, rtol):
    a = F.splat_numpy(pts).astype(np.float64)
    b = F.splat_gpu(pts).astype(np.float64)
    nz = a > 0
    rel = float((np.abs(a - b) / np.where(nz, a, 1.0))[nz].max()) if nz.any() else 0.0
    same_empty = bool(np.array_equal(nz, b > 0))
    check(f"{name}: WGSL = NumPy", rel <= rtol and same_empty,
          f"max rel {rel:.1e}, empty cells {'same' if same_empty else 'DIFFER'}, {nz.sum()} cells")
    return F._gpu_stats


def test_wgsl_vs_numpy():
    print("P2 WGSL splat = NumPy splat")
    if not _wgpu():
        print("  (skipped: no wgpu adapter)")
        return
    rng = np.random.default_rng(0)
    for n in (50_000, 500_000):
        pts = (rng.standard_normal((n, 3)) * 12).astype(np.float32)
        F = PointCloudField(res=(64, 64, 64), bounds_min=(-40,) * 3, bounds_max=(40,) * 3, sigma=3.0)
        _compare(f"{n} Gaussian points, 64^3", F, pts, 2e-6)

    worst, empty_ok = 0.0, True
    for t in range(40):
        res = tuple(int(x) for x in rng.integers(4, 48, 3))
        lo = rng.uniform(-100, 100, 3)
        hi = lo + rng.uniform(0.5, 200, 3)
        F = PointCloudField(res=res, bounds_min=lo, bounds_max=hi,
                            sigma=float(rng.uniform(0.2, 2.0) * (hi - lo).min() / min(res)))
        pts = (lo + rng.uniform(-0.2, 1.2, (20000, 3)) * (hi - lo)).astype(np.float32 if t % 2 else np.float64)
        a = F.splat_numpy(pts).astype(np.float64)
        b = F.splat_gpu(pts).astype(np.float64)
        nz = a > 0
        empty_ok &= bool(np.array_equal(nz, b > 0))
        if nz.any():
            worst = max(worst, float((np.abs(a - b) / np.where(nz, a, 1.0))[nz].max()))
    check("40 random boxes and sigmas, float32 and float64 points: WGSL = NumPy",
          worst <= 2e-6 and empty_ok, f"max rel {worst:.1e}, empty cells {'same' if empty_ok else 'DIFFER'}")

    F = PointCloudField(res=(16, 16, 16), bounds_min=(-10,) * 3, bounds_max=(10,) * 3, sigma=1.0)
    pts = (-10 + 1.25 * rng.integers(-2, 19, (20000, 3))).astype(np.float32)
    st = _compare("20000 points on cell boundaries", F, pts, 2e-6)
    check("  ... each handed back whole, and the overflowing hand-back list reran",
          st["whole"] > 4096 and st["retried"], str(st))

    centres = (rng.integers(0, 16, (5000, 3)) + 0.5).astype(np.float32)
    for label, sigma in (("neighbour", 1.0 / 3.0), ("diagonal", np.sqrt(2.0) / 3.0)):
        F = PointCloudField(res=(16, 16, 16), bounds_min=(0,) * 3, bounds_max=(16,) * 3, sigma=sigma)
        st = _compare(f"cell centres, 3 sigma = the {label} distance", F, centres, 2e-6)
        check("  ... the pairs at the cutoff handed back", st["pairs"] > 0, str(st))

    F = PointCloudField(res=(20, 24, 28), bounds_min=(-5, -6, -7), bounds_max=(5, 6, 9), sigma=0.7)
    pts = rng.uniform(-9, 12, (30000, 3))
    pts[::997] = np.nan
    pts[5::1001, 1] = np.inf
    pts[7::50] *= 1e9
    with np.errstate(invalid="ignore"):
        _compare("float64 points: outside, NaN, inf, far", F, pts, 2e-6)
        chunk, limit = ff._GPU_CHUNK, ff._GPU_BINDING_LIMIT
        ff._GPU_CHUNK, ff._GPU_BINDING_LIMIT = 4096, 24 * 28 * 8 * 3
        try:
            _compare("  ... in dispatches of 4096 points and x-slabs of 3 planes", F, pts, 2e-6)
        finally:
            ff._GPU_CHUNK, ff._GPU_BINDING_LIMIT = chunk, limit


def test_backend_switch():
    print("P3 BACKEND and update_field")
    rng = np.random.default_rng(3)
    F = PointCloudField(res=(32, 32, 32), bounds_min=(-20,) * 3, bounds_max=(20,) * 3, sigma=2.0)
    calls = []
    real = F.splat_gpu
    F.splat_gpu = lambda p: (calls.append(len(p)), real(p))[1]
    big = (rng.standard_normal((ff._GPU_MIN_POINTS + 10, 3)) * 6).astype(np.float32)
    small = big[:300]
    try:
        ff.BACKEND = "numpy"
        v0 = F.version
        F.update_field(big)
        ref = F.field.copy()
        check("numpy: no GPU call; update_field bumps version", not calls and F.version == v0 + 1)
        if _wgpu():
            ff.BACKEND = "auto"
            F.update_field(small)
            check("auto: a small cloud stays on NumPy", not calls)
            F.update_field(big)
            check("auto: a big cloud goes to the GPU, same field",
                  calls == [len(big)] and np.allclose(F.field, ref, rtol=2e-6, atol=0), f"{calls}")
            ff.BACKEND = "wgsl"
            F.update_field(small, count=100)
            check("wgsl: even 100 points go to the GPU (count respected)", calls[-1] == 100)
        else:
            print("  (GPU cases skipped: no wgpu adapter)")
    finally:
        ff.BACKEND = "auto"


def main() -> int:
    test_numpy_brute()
    test_wgsl_vs_numpy()
    test_backend_switch()
    failed = _results.count(False)
    print(f"\n{len(_results) - failed}/{len(_results)} checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
