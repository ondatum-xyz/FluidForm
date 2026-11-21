#!/usr/bin/env python3
"""
test_midsole.py — the graded lattice midsole example
====================================================
Example (Examples/Advanced/example_midsole.py):

S1  The WGSL and NumPy formulas agree (1e-4) on the whole sole and the cut
S2  The lattice drawn has the solid fraction the grading asks for, at the
    heel, the arch and the ball of the foot
S3  The grading: phi = sqrt(p / (strain E_s)) clamped to its range; heel and
    ball denser than the arch; a heavier runner gets a denser sole by a live
    parameter (the WGSL text is unchanged)
S4  The thinnest strut (at the minimum solid fraction) is printable, >= 1.2 mm
S5  The field is 1-Lipschitz (the LIPSCHITZ it reports), so the tracer can't
    tunnel
S6  Positive outside the bounds it reports
S7  Footbed and outsole skins are continuous; the sides are open lattice
S8  Footprint about US men's 9: length, ball and heel widths
S9  --cut removes the lateral half and leaves the medial half

Run:
    python Tests/run_tests.py midsole
    python Tests/test_midsole.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "Examples" / "Advanced"))

import taichi as ti
ti.init(arch=ti.cpu, offline_cache=False)

import numpy as np
from scipy import ndimage

import example_midsole as em

PASS = "\033[32mPASS\033[0m"
FAIL = "\033[31mFAIL\033[0m"
_failures: list[str] = []


def _assert(cond: bool, name: str, detail: str = "") -> None:
    if cond:
        print(f"  {PASS}  {name}" + (f"  ({detail})" if detail else ""))
    else:
        msg = f"{name}" + (f": {detail}" if detail else "")
        print(f"  {FAIL}  {msg}")
        _failures.append(msg)


def _wgsl_available():
    try:
        from fluidform.ir import wgsl_run
        return wgsl_run.available()
    except Exception:
        return False


SOLE = em.build_midsole()
K = np.asarray(SOLE.sdf_params(), np.float64)
LO, HI = map(np.asarray, SOLE.sdf_bounds())
RNG = np.random.default_rng(7)


def _random(n):
    return LO + RNG.random((n, 3)) * (HI - LO)


def test_parity():
    print("\nS1  WGSL vs NumPy")
    if not _wgsl_available():
        print("  (no wgpu adapter: skipped)")
        return
    for cut in (False, True):
        sole = em.build_midsole(cut=cut)
        P = _random(200_000)
        a = sole.evaluate(P, backend="numpy")
        b = np.asarray(sole.evaluate(P, backend="wgsl"), np.float64)
        err = np.abs(a - b)
        flips = int(((a < 0) != (b < 0))[np.abs(a) > 1e-4].sum())
        _assert(err.max() < 1e-4 and flips == 0, f"cut={cut}: formulas agree",
                f"max |diff| {err.max():.1e}, {flips} sign flips")


def _drawn_fraction(x, z, half=8.0, n=120_000):
    """Solid fraction drawn in a 2-cell square of plan round (x, z), through the
    lattice core (clear of both skins), and the solid fraction asked for there."""
    P = np.empty((n, 3))
    P[:, 0] = x + (RNG.random(n) - 0.5) * 2 * half
    P[:, 2] = z + (RNG.random(n) - 0.5) * 2 * half
    plan = em.plan_sdf(P[:, 0], P[:, 2], K)
    yb, yt = em.profile(P[:, 0], P[:, 2], plan, K)
    lo, hi = yb + K[27] + 1.0, yt - K[26] - 1.0
    P[:, 1] = lo + RNG.random(n) * (hi - lo)
    keep = plan < -2.0
    P = P[keep]
    drawn = float((SOLE.sdf_numpy(P, K) < 0.0).mean())
    asked = float(em.solid_fraction(P[:, 0], P[:, 2], K).mean())
    return drawn, asked


def test_solid_fraction():
    print("\nS2  Solid fraction drawn = solid fraction asked")
    for name, (x, z) in {"heel": (0.0, 42.0), "arch": (-12.0, 118.0), "ball": (-8.0, 196.0)}.items():
        drawn, asked = _drawn_fraction(x, z)
        _assert(abs(drawn - asked) < 0.03, f"{name}: drawn {drawn:.3f} vs asked {asked:.3f}")


def test_grading():
    print("\nS3  Grading from the pressure map")
    d = SOLE.design
    x, z = np.array([0.0, -12.0, -8.0]), np.array([42.0, 118.0, 196.0])
    p = em.pressure(x, z, K)
    phi = em.solid_fraction(x, z, K)
    expect = np.clip(np.sqrt(p / (d.strain * d.modulus * 1000.0)), *d.phi_range)
    _assert(np.allclose(phi, expect), "phi = sqrt(p / (strain E_s)), clamped", f"{np.round(phi, 3)}")
    _assert(phi[0] > phi[1] and phi[2] > phi[1], "heel and ball denser than the arch")
    X, Z, inside, press, ph = SOLE.plan_maps(h=2.0)
    _assert(ph[inside].min() >= d.phi_range[0] - 1e-9 and ph[inside].max() <= d.phi_range[1] + 1e-9,
            "phi stays in its range", f"{ph[inside].min():.3f}-{ph[inside].max():.3f}")
    heavy = em.build_midsole(body_mass=95.0)
    k2 = np.asarray(heavy.sdf_params())
    _assert(heavy.WGSL == SOLE.WGSL and len(k2) == len(K), "body mass is a live parameter (same WGSL)")
    _assert(np.all(em.solid_fraction(x, z, k2) >= phi) and em.solid_fraction(x, z, k2)[0] > phi[0],
            "a heavier runner gets a denser sole")


def test_min_strut():
    print("\nS4  Thinnest strut is printable")
    cell, n = SOLE.design.cell, 100
    h = cell / n
    a = (np.arange(n) + 0.5) * h * 2 * np.pi / cell
    X, Y, Z = np.meshgrid(a, a, a, indexing="ij")
    G = np.sin(X) * np.cos(Y) + np.sin(Y) * np.cos(Z) + np.sin(Z) * np.cos(X)
    solid = G > em.threshold(SOLE.design.phi_range[0], K)
    e = ndimage.distance_transform_edt(np.tile(solid, (2, 2, 2))) * h
    ridge = (e == ndimage.maximum_filter(e, size=5)) & (e > 0)
    c = slice(n // 2, 3 * n // 2)
    dia = 2.0 * np.percentile(e[c, c, c][ridge[c, c, c]], 5)
    _assert(abs(solid.mean() - SOLE.design.phi_range[0]) < 0.005, f"solid fraction {solid.mean():.3f} at phi_min")
    _assert(dia >= 1.2, "strut diameter >= 1.2 mm", f"{dia:.2f} mm (5th percentile)")


def test_lipschitz():
    print("\nS5  1-Lipschitz")
    P = _random(400_000)
    D = RNG.normal(size=P.shape)
    D /= np.linalg.norm(D, axis=1)[:, None]
    h = 0.05
    r = np.abs(SOLE.sdf_numpy(P + h * D, K) - SOLE.sdf_numpy(P, K)) / h
    _assert(r.max() <= em.Midsole.LIPSCHITZ + 1e-3, f"|grad| <= {em.Midsole.LIPSCHITZ}", f"max {r.max():.4f}")


def test_bounds():
    print("\nS6  Positive outside the bounds")
    P = _random(100_000)
    face = RNG.integers(0, 3, len(P))
    side = RNG.integers(0, 2, len(P))
    P[np.arange(len(P)), face] = np.where(side == 0, LO[face] - 0.1, HI[face] + 0.1)
    _assert(SOLE.sdf_numpy(P, K).min() > 0.0, "outside the bounds is outside the sole")


def test_skins_and_sides():
    print("\nS7  Skins and open sides")
    n = 20_000
    x = LO[0] + RNG.random(n) * (HI[0] - LO[0])
    z = LO[2] + RNG.random(n) * (HI[2] - LO[2])
    plan = em.plan_sdf(x, z, K)
    x, z, plan = x[plan < -2.0], z[plan < -2.0], plan[plan < -2.0]
    yb, yt = em.profile(x, z, plan, K)
    bottom = SOLE.sdf_numpy(np.stack([x, yb + 0.5 * K[27], z], 1), K)
    top = SOLE.sdf_numpy(np.stack([x, yt - 0.5 * K[26], z], 1), K)
    _assert(bottom.max() < 0.0, "outsole skin solid everywhere under the foot")
    _assert(top.max() < 0.0, "footbed skin solid everywhere over the lattice")
    # Just inside the outline, through the core: the lattice, so partly open.
    # Points 0.5 mm inside the outline on both sides, at 400 stations along the foot.
    xx = np.linspace(LO[0], HI[0], 400)
    side_pts = []
    for zi in 40.0 + RNG.random(400) * 200.0:
        p = em.plan_sdf(xx, np.full_like(xx, zi), K)
        idx = np.flatnonzero(p < -0.5)
        if len(idx):
            for j in (idx[0], idx[-1]):
                side_pts.append((xx[j], zi))
    S = np.array(side_pts)
    pl = em.plan_sdf(S[:, 0], S[:, 1], K)
    yb, yt = em.profile(S[:, 0], S[:, 1], pl, K)
    ys = yb + K[27] + 1.0 + RNG.random(len(S)) * np.maximum(yt - yb - K[26] - K[27] - 2.0, 0.1)
    open_frac = float((SOLE.sdf_numpy(np.stack([S[:, 0], ys, S[:, 1]], 1), K) > 0.0).mean())
    _assert(0.4 < open_frac < 0.95, "the sides are open lattice", f"{100 * open_frac:.0f}% open")


def test_footprint():
    print("\nS8  Footprint")
    s = SOLE.summary(samples=100_000)
    _assert(265 <= s["length"] <= 285, f"length {s['length']:.0f} mm")
    _assert(95 <= s["ball_width"] <= 112, f"ball width {s['ball_width']:.0f} mm")
    _assert(65 <= s["heel_width"] <= 85, f"heel width {s['heel_width']:.0f} mm")
    _assert(120 <= s["mass_g"] <= 260, f"mass {s['mass_g']:.0f} g")


def test_cut():
    print("\nS9  The cut")
    cut = em.build_midsole(cut=True)
    k = np.asarray(cut.sdf_params())
    P = _random(100_000)
    d_cut, d_whole = cut.sdf_numpy(P, k), SOLE.sdf_numpy(P, K)
    _assert(d_cut[P[:, 0] > 0.0].min() >= 0.0, "nothing left on the lateral side")
    med = P[:, 0] < -0.5
    _assert(np.array_equal(d_cut[med] < 0, d_whole[med] < 0), "medial half unchanged")


if __name__ == "__main__":
    for t in (test_parity, test_solid_fraction, test_grading, test_min_strut, test_lipschitz,
              test_bounds, test_skins_and_sides, test_footprint, test_cut):
        t()
    print()
    if _failures:
        print(f"{len(_failures)} failure(s)")
        sys.exit(1)
    print("all passed")
