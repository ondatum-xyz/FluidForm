"""
Tests/test_wgsl_march.py
========================
The WGSL sphere tracer on the two fields that stress its hit rule hardest, against a
brute-force march of the exact NumPy field. These stand in for Taichi's
`test_issue127_132_march_overshoot` and the E1/H checks of `test_sphere_tracer_lod`.

  G1  a roughened sphere (fractal noise added to the distance: it over-estimates, so a
      plain `|d| < eps` rule steps through the surface): every pixel's hit against the
      brute-force march, with the relaxed kernel and without; no ray comes out of the
      far side or hits the back wall
  G2  a plain sphere is unchanged by the same rule: hits within a step of the analytic depth
  G3  a Box ∩ Gyroid seen close up (the scene fills the frame, rays graze the thin walls):
      against the brute-force march; the hit rate falls off with the image radius as the
      march's does (the radial artifact of the old LOD); few rays run out of steps

Needs wgpu (skips without it). Run standalone:
    python Tests/test_wgsl_march.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fluidform import ir
from fluidform.ir import numpy_eval
from test_sdf_ir_wgsl_scene import _first_hits, _rays

_results = []
MAX_STEPS = 512


def check(name, ok, detail=""):
    _results.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def _against_march(d, truth, tol=0.05):
    """Pixels the WGSL trace got wrong against the march: (missed, through, early, spurious)."""
    hit = np.isfinite(truth)
    got = d >= 0
    missed = int((hit & ~got).sum())
    through = int((hit & got & (d > truth + tol)).sum())     # walked on to a later surface
    early = int((hit & got & (d < truth - tol)).sum())       # stopped short of the surface
    spurious = int((~hit & got).sum())
    return hit.sum(), missed, through, early, spurious


def test_roughened(wgsl_run):
    print("G1 a roughened sphere")
    # example_noise's fine-grain settings, as Tests/goldens/scenes.py draws them
    rough = ir.Roughen(ir.Sphere(4.0), 2.0, 0.2, 4.0)
    res, cam, tgt = (80, 50), np.array([0.0, 2.0, -14.0]), np.zeros(3)
    rd = _rays(res, cam, tgt)
    truth = _first_hits([rough], cam, rd, t_max=24.0).reshape(res)
    s = wgsl_run.WgslScene([rough])
    check("the sphere fills part of the frame", 0.1 < np.isfinite(truth).mean() < 0.9,
          f"{np.isfinite(truth).mean():.2f}")
    for relaxed in (False, True):
        d, _, _ = s.trace(cam, tgt, res, 24.0, relaxed=relaxed)
        n, missed, through, early, spurious = _against_march(d, truth)
        check(f"relaxed={relaxed}: no ray steps through the surface (<= 0.2% of {n} hits)",
              through + missed <= 0.002 * n, f"{through} through, {missed} missed")
        # a ray that grazes a bump touches it (|d| < eps) without crossing it, which the march
        # (a sign change) does not count: a few silhouette pixels stop short, never a speck or a pinhole
        check(f"relaxed={relaxed}: grazing rays stop short or hit past the march's miss in <= 2% of pixels",
              early + spurious <= 0.02 * n, f"{early} short, {spurious} spurious")
        ii, jj = np.nonzero(d >= 0)
        pos = cam + d[ii, jj, None] * rd.reshape(*res, 3)[ii, jj]
        f = np.abs(numpy_eval.evaluate(rough, pos))
        check(f"relaxed={relaxed}: every hit lies on the exact surface (99% within 0.01, all within 0.1)",
              float((f < 0.01).mean()) >= 0.99 and f.max() < 0.1, f"p99 {np.quantile(f, 0.99):.4f}, max {f.max():.4f}")
    # a ray that went through the front would land on the far wall: a back-facing hit
    d, _, _ = s.trace(cam, tgt, res, 24.0)
    hit = np.isfinite(truth)
    back = int((hit & (d >= 0) & (d > truth + 1.0)).sum())
    check("no hit lands more than one unit behind the front surface", back == 0, f"{back} pixels")


def test_plain(wgsl_run):
    print("G2 a plain sphere is unchanged")
    sph = ir.Sphere(2.0)
    res, cam, tgt = (80, 50), np.array([0.0, 1.0, -9.0]), np.zeros(3)
    rd = _rays(res, cam, tgt)
    s = wgsl_run.WgslScene([sph])
    d, _, _ = s.trace(cam, tgt, res, 24.0)
    d = d.reshape(-1)
    b = np.einsum("ij,j->i", rd, cam)
    disc = b * b - (float(cam @ cam) - 4.0)
    exact = np.where(disc > 0, -b - np.sqrt(np.maximum(disc, 0)), np.inf)
    hit = np.isfinite(exact)
    check("the same pixels hit as the closed-form ray-sphere test",
          int(((d >= 0) ^ hit).sum()) <= 0.002 * hit.sum(), f"{int(((d >= 0) ^ hit).sum())} differ")
    both = hit & (d >= 0)
    err = np.abs(d[both] - exact[both])
    check("hit depths within 0.01 of the closed form", float((err < 0.01).mean()) >= 0.99,
          f"{(err < 0.01).mean():.4f}, max {err.max():.4f}")


def test_gyroid(wgsl_run):
    print("G3 a Box ∩ Gyroid close up")
    lat = ir.Box((1.6, 1.6, 1.6)).intersect(ir.Gyroid(1.7, 0.25))
    res, cam, tgt = (80, 50), np.array([0.3, 0.4, -3.0]), np.zeros(3)
    rd = _rays(res, cam, tgt)
    truth = _first_hits([lat], cam, rd, t_max=8.0).reshape(res)
    s = wgsl_run.WgslScene([lat])
    hit = np.isfinite(truth)
    for relaxed in (False, True):
        d, _, steps = s.trace(cam, tgt, res, 8.0, relaxed=relaxed)
        n, missed, through, early, spurious = _against_march(d, truth)
        check(f"relaxed={relaxed}: against the march (<= 1% through or missed of {n} hits)",
              through + missed <= 0.01 * n, f"{through} through, {missed} missed")
        check(f"relaxed={relaxed}: no more than 1% of the rays run out of steps",
              float((steps >= MAX_STEPS).mean()) <= 0.01, f"{(steps >= MAX_STEPS).mean():.4f}")
    d, _, _ = s.trace(cam, tgt, res, 8.0)
    # hit rate against the image radius, in four bands: the old LOD lost thin walls far off the axis
    i, j = np.meshgrid(np.arange(res[0]), np.arange(res[1]), indexing="ij")
    r = np.hypot((i - 0.5 * res[0]) / res[1], (j - 0.5 * res[1]) / res[1])
    edges = np.quantile(r[hit], [0.0, 0.25, 0.5, 0.75, 1.0]) if hit.any() else np.zeros(5)
    worst = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        band = (r >= lo) & (r <= hi) & hit
        if band.sum():
            worst = max(worst, abs(float((d[band] >= 0).mean()) - 1.0))
    check("every radial band keeps the march's hit rate (>= 98% of its pixels)", worst <= 0.02,
          f"worst band misses {100 * worst:.1f}%")


if __name__ == "__main__":
    try:
        from fluidform.ir import wgsl_run
        if not wgsl_run.available():
            raise RuntimeError("no wgpu adapter")
    except Exception as e:
        print(f"  [SKIP] wgpu unavailable ({e})")
        sys.exit(77)   # run_tests.py reports SKIP
    test_roughened(wgsl_run)
    test_plain(wgsl_run)
    test_gyroid(wgsl_run)
    failed = _results.count(False)
    print(f"\n{len(_results) - failed}/{len(_results)} checks passed")
    sys.exit(1 if failed else 0)
