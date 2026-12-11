#!/usr/bin/env python3
"""
test_midsole.py — the graded lattice midsole example
====================================================
Example (Examples/Advanced/example_midsole.py):

S1  The WGSL and NumPy formulas agree (1e-4) on the whole sole and the cut;
    the cut is a live parameter (the WGSL text is the same)
S2  The lattice drawn has the solid fraction the grading asks for, at the
    heel, the arch and the ball of the foot
S3  The grading: phi = sqrt(p / (strain E_s)) clamped to its range; heel and
    ball denser than the arch; a heavier runner gets a denser sole by a live
    parameter (the WGSL text is unchanged)
S4  The thinnest strut (at the minimum solid fraction) is printable, >= 1.2 mm
S5  The field is 1-Lipschitz (the LIPSCHITZ it reports), whole and cut, and
    SLOPE and GYROID_LIP bound the gradients they divide
S6  Positive outside the bounds it reports
S7  Footbed and outsole skins are continuous; the sides are open lattice
S8  Footprint: a right foot about US men's 9 (length, heel, waist and ball
    widths, mass), the arch curving in on the medial (+x) side, the hallux
    and the first metatarsal head on that side
S9  Heel cup and arch: the rim stands 10 mm above the footbed round the heel
    and 3 mm round the forefoot; the medial arch stands over the lateral side
S10 Rocker: the outsole is flat from the heel bevel to the rocker, springs
    14 mm up at the toe and is bevelled at the heel, and the solid starts there
S11 The cut follows the pressure peaks (heel, between the 1st and 2nd
    metatarsal heads, hallux), keeps the medial side, and runs through thick
    struts at the heel and the ball and thin ones at the arch
S12 compare(): the graded sole compresses by the target strain everywhere the
    foot loads it and never bottoms out; at the same mass a uniform lattice
    bottoms out under the heel, where the graded heel carries >= 2x the load
    before it does; one that doesn't is heavier; EVA is lighter but uneven,
    and stores less energy at heel strike
S13 The docstring's numbers are the ones the model gives
S14 A pressure-plate CSV is read and fitted (the built-in map, sampled with
    noise, comes back within a few kPa) and grades the sole the same way
S15 --render: the cut sole in the full look without the bed or floor, dark
    blue TPU (0.10, 0.20, 0.36), roughness 0.6, seen from the lateral side
    with the whole sole in frame; the cut face is tinted by solid fraction

Run:
    python Tests/run_tests.py midsole
    python Tests/test_midsole.py
"""

import math
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "Examples" / "Advanced"))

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
D = SOLE.design
LO, HI = map(np.asarray, SOLE.sdf_bounds())
RNG = np.random.default_rng(7)


def _k(name):
    return K[em.IX[name]]


def _random(n):
    return LO + RNG.random((n, 3)) * (HI - LO)


def _edges(z):
    """(lateral, medial) x of the outline at z: medial is +x."""
    xs = np.linspace(LO[0], HI[0], 2401)
    inside = xs[em.plan_sdf(xs, np.full_like(xs, z), K) < 0.0]
    return float(inside.min()), float(inside.max())


def test_parity():
    print("\nS1  WGSL vs NumPy")
    cut = em.build_midsole(cut=True)
    _assert(cut.WGSL == SOLE.WGSL, "the cut is a live parameter (same WGSL)")
    if not _wgsl_available():
        print("  (no wgpu adapter: skipped)")
        return
    for sole in (SOLE, cut):
        P = _random(200_000)
        a = sole.evaluate(P, backend="numpy")
        b = np.asarray(sole.evaluate(P, backend="wgsl"), np.float64)
        err = np.abs(a - b)
        flips = int(((a < 0) != (b < 0))[np.abs(a) > 1e-4].sum())
        _assert(err.max() < 1e-4 and flips == 0, f"cut={sole.cut}: formulas agree",
                f"max |diff| {err.max():.1e}, {flips} sign flips")


def _drawn_fraction(x, z, half=8.0, n=120_000):
    """Solid fraction drawn in a 2-cell square of plan round (x, z), through the
    lattice core (clear of both skins), and the solid fraction asked for there."""
    P = np.empty((n, 3))
    P[:, 0] = x + (RNG.random(n) - 0.5) * 2 * half
    P[:, 2] = z + (RNG.random(n) - 0.5) * 2 * half
    plan = em.plan_sdf(P[:, 0], P[:, 2], K)
    yb, yt = em.profile(P[:, 0], P[:, 2], plan, K)
    lo, hi = yb + _k("bottom_skin") + 1.0, yt - _k("top_skin") - 1.0
    P[:, 1] = lo + RNG.random(n) * (hi - lo)
    keep = plan < -2.0
    P = P[keep]
    drawn = float((SOLE.sdf_numpy(P, K) < 0.0).mean())
    asked = float(em.solid_fraction(P[:, 0], P[:, 2], K).mean())
    return drawn, asked


def test_solid_fraction():
    print("\nS2  Solid fraction drawn = solid fraction asked")
    for name, (x, z) in em.STATIONS.items():
        drawn, asked = _drawn_fraction(x, z)
        _assert(abs(drawn - asked) < 0.03, f"{name}: drawn {drawn:.3f} vs asked {asked:.3f}")


def test_grading():
    print("\nS3  Grading from the pressure map")
    x = np.array([v[0] for v in em.STATIONS.values()])
    z = np.array([v[1] for v in em.STATIONS.values()])
    p = em.pressure(x, z, K)
    phi = em.solid_fraction(x, z, K)
    expect = np.clip(np.sqrt(p / (D.strain * D.modulus * 1000.0)), *D.phi_range)
    _assert(np.allclose(phi, expect), "phi = sqrt(p / (strain E_s)), clamped", f"{np.round(phi, 3)}")
    _assert(phi[0] > phi[1] and phi[2] > phi[1], "heel and ball denser than the arch")
    X, Z, inside, press, ph = SOLE.plan_maps(h=2.0)
    _assert(ph[inside].min() >= D.phi_range[0] - 1e-9 and ph[inside].max() <= D.phi_range[1] + 1e-9,
            "phi stays in its range", f"{ph[inside].min():.3f}-{ph[inside].max():.3f}")
    heavy = em.build_midsole(body_mass=95.0)
    k2 = np.asarray(heavy.sdf_params())
    _assert(heavy.WGSL == SOLE.WGSL and len(k2) == len(K), "body mass is a live parameter (same WGSL)")
    _assert(np.all(em.solid_fraction(x, z, k2) >= phi) and em.solid_fraction(x, z, k2)[0] > phi[0],
            "a heavier runner gets a denser sole")


def test_min_strut():
    print("\nS4  Thinnest strut is printable")
    cell, n = D.cell, 100
    h = cell / n
    a = (np.arange(n) + 0.5) * h * 2 * np.pi / cell
    X, Y, Z = np.meshgrid(a, a, a, indexing="ij")
    G = np.sin(X) * np.cos(Y) + np.sin(Y) * np.cos(Z) + np.sin(Z) * np.cos(X)
    solid = G > em.threshold(D.phi_range[0], K)
    e = ndimage.distance_transform_edt(np.tile(solid, (2, 2, 2))) * h
    ridge = (e == ndimage.maximum_filter(e, size=5)) & (e > 0)
    c = slice(n // 2, 3 * n // 2)
    dia = 2.0 * np.percentile(e[c, c, c][ridge[c, c, c]], 5)
    _assert(abs(solid.mean() - D.phi_range[0]) < 0.005, f"solid fraction {solid.mean():.3f} at phi_min")
    _assert(dia >= 1.2, "strut diameter >= 1.2 mm", f"{dia:.2f} mm (5th percentile)")


def test_lipschitz():
    print("\nS5  1-Lipschitz")
    h = 0.05
    for sole in (SOLE, em.build_midsole(cut=True)):
        k = np.asarray(sole.sdf_params())
        P = _random(400_000)
        Dv = RNG.normal(size=P.shape)
        Dv /= np.linalg.norm(Dv, axis=1)[:, None]
        r = np.abs(sole.sdf_numpy(P + h * Dv, k) - sole.sdf_numpy(P, k)) / h
        _assert(r.max() <= em.Midsole.LIPSCHITZ + 1e-3, f"cut={sole.cut}: |grad| <= {em.Midsole.LIPSCHITZ}",
                f"max {r.max():.4f}")
    # The constants the terms are divided by bound what they divide.
    g = 0.25
    X, Z = np.meshgrid(np.arange(LO[0], HI[0], g), np.arange(LO[2], HI[2], g), indexing="ij")
    yb, yt = em.profile(X, Z, em.plan_sdf(X, Z, K), K)
    worst = max(float(np.hypot(*np.gradient(y, g, g)).max()) for y in (yb, yt))
    _assert(math.sqrt(1.0 + worst ** 2) <= em.SLOPE, "SLOPE bounds the profile's slope",
            f"sqrt(1 + {worst:.2f}^2) = {math.sqrt(1 + worst ** 2):.3f} <= {em.SLOPE}")
    P = _random(400_000)
    f, eps = _k("freq"), 1e-3

    def lat(P):
        x, y, z = P.T
        b = em.bottom(z, K)
        t = em.threshold(em.solid_fraction(x, z, K), K)
        return (t - (np.sin(x * f) * np.cos((y - b) * f) + np.sin((y - b) * f) * np.cos(z * f)
                     + np.sin(z * f) * np.cos(x * f))) / f
    grad = np.stack([(lat(P + eps * e) - lat(P - eps * e)) / (2 * eps) for e in np.eye(3)], 1)
    worst = float(np.linalg.norm(grad, axis=1).max())
    _assert(worst <= em.GYROID_LIP, "GYROID_LIP bounds the lattice term", f"{worst:.3f} <= {em.GYROID_LIP}")


def test_bounds():
    print("\nS6  Positive outside the bounds")
    for sole in (SOLE, em.build_midsole(cut=True)):
        k = np.asarray(sole.sdf_params())
        P = _random(100_000)
        face = RNG.integers(0, 3, len(P))
        side = RNG.integers(0, 2, len(P))
        P[np.arange(len(P)), face] = np.where(side == 0, LO[face] - 0.1, HI[face] + 0.1)
        _assert(sole.sdf_numpy(P, k).min() > 0.0, f"cut={sole.cut}: outside the bounds is outside the sole")


def test_skins_and_sides():
    print("\nS7  Skins and open sides")
    n = 20_000
    x = LO[0] + RNG.random(n) * (HI[0] - LO[0])
    z = LO[2] + RNG.random(n) * (HI[2] - LO[2])
    plan = em.plan_sdf(x, z, K)
    x, z, plan = x[plan < -2.0], z[plan < -2.0], plan[plan < -2.0]
    yb, yt = em.profile(x, z, plan, K)
    bottom = SOLE.sdf_numpy(np.stack([x, yb + 0.5 * _k("bottom_skin"), z], 1), K)
    top = SOLE.sdf_numpy(np.stack([x, yt - 0.5 * _k("top_skin"), z], 1), K)
    _assert(bottom.max() < 0.0, "outsole skin solid everywhere under the foot")
    _assert(top.max() < 0.0, "footbed skin solid everywhere over the lattice")
    # Points 0.5 mm inside the outline on both sides, at 400 stations along the
    # foot, through the core: the lattice, so partly open.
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
    ys = yb + _k("bottom_skin") + 1.0 + RNG.random(len(S)) * np.maximum(yt - yb - _k("top_skin")
                                                                       - _k("bottom_skin") - 2.0, 0.1)
    open_frac = float((SOLE.sdf_numpy(np.stack([S[:, 0], ys, S[:, 1]], 1), K) > 0.0).mean())
    _assert(0.4 < open_frac < 0.95, "the sides are open lattice", f"{100 * open_frac:.0f}% open")


SUMMARY = SOLE.summary(samples=200_000)


def test_footprint():
    print("\nS8  Footprint")
    s = SUMMARY
    _assert(265 <= s["length"] <= 285, f"length {s['length']:.0f} mm (a US men's 9 midsole)")
    _assert(100 <= s["ball_width"] <= 112, f"ball width {s['ball_width']:.0f} mm")
    _assert(75 <= s["heel_width"] <= 88, f"heel width {s['heel_width']:.0f} mm")
    _assert(65 <= s["waist_width"] <= 80 and s["waist_width"] < s["heel_width"] - 5,
            f"waist width {s['waist_width']:.0f} mm, narrower than the heel")
    _assert(180 <= s["mass_g"] <= 260, f"mass {s['mass_g']:.0f} g")
    (lat_h, med_h), (lat_w, med_w), (lat_b, med_b) = _edges(42.0), _edges(120.0), _edges(188.0)
    med_in = min(med_h, med_b) - med_w
    lat_in = max(lat_h, lat_b) - lat_w          # lateral edges are negative: in is up
    _assert(med_in > 8.0 and med_in > 2.0 * abs(lat_in),
            "the arch curves in on the medial (+x) side; the lateral edge runs nearly straight",
            f"medial edge {med_in:.0f} mm in, lateral {abs(lat_in):.0f} mm")
    peaks = {n: pk for n, pk in zip(("heel", "lat", "m1", "m23", "m45", "hallux", "toes"), D.peaks)}
    _assert(peaks["m1"][0] > peaks["m23"][0] > peaks["m45"][0] and peaks["hallux"][0] > 0.0,
            "right foot: the hallux and the 1st metatarsal head on the medial side")


def test_heel_cup_and_arch():
    print("\nS9  Heel cup and arch")
    s = SUMMARY

    def top(x, z):
        x, z = np.atleast_1d(np.float64(x)), np.atleast_1d(np.float64(z))
        return float(em.profile(x, z, em.plan_sdf(x, z, K), K)[1][0])

    xc = 0.5 * sum(_edges(42.0))
    centre = top(xc, 42.0)
    back = float(LO[2] + np.argmax(em.plan_sdf(np.full(4000, xc), np.linspace(LO[2], HI[2], 4000), K) < -0.3)
                 * (HI[2] - LO[2]) / 3999)
    rims = [top(xc, back), top(_edges(42.0)[0] + 0.3, 42.0), top(_edges(42.0)[1] - 0.3, 42.0)]
    _assert(abs(centre - D.heel_stack) < 0.5, f"footbed {centre:.1f} mm over the ground mid-heel")
    _assert(min(rims) - centre > 0.8 * D.rim_heel, "a heel cup: the rim stands ~10 mm over the footbed",
            "back, lateral, medial: " + ", ".join(f"{r - centre:+.1f}" for r in rims) + " mm")
    xf = 0.5 * sum(_edges(200.0))
    fore = top(_edges(200.0)[0] + 0.3, 200.0) - top(xf, 200.0)
    _assert(2.0 < fore < 5.0, f"a low rim round the forefoot ({fore:.1f} mm)")
    lat, med = _edges(118.0)
    arch = top(med - 2.0, 118.0) - top(lat + 2.0, 118.0)
    _assert(arch > 5.0, "the medial arch wall stands over the lateral side", f"{arch:.1f} mm higher")
    _assert(s["cup_depth"] == D.rim_heel, "the summary reports the cup's depth")


def test_rocker():
    print("\nS10 Rocker")
    s = SUMMARY
    zs = np.linspace(D.bevel_z, D.rocker_z, 50)
    _assert(np.abs(em.bottom(zs, K)).max() < 1e-12, "flat between the heel bevel and the rocker")
    _assert(s["toe_spring"] >= 12.0, f"toe spring {s['toe_spring']:.1f} mm at the tip")
    _assert(s["heel_bevel"] >= 5.0, f"heel bevel {s['heel_bevel']:.1f} mm at the back")
    zz = np.linspace(D.rocker_z, _k("tip_z"), 30)
    _assert(np.all(np.diff(em.bottom(zz, K)) >= 0.0), "the toe curves steadily up")
    # The solid starts at the outsole, not at y = 0: a column under the toe.
    xt = 0.5 * sum(_edges(255.0))
    yb = float(em.bottom(np.array([255.0]), K)[0])
    ys = np.linspace(0.0, yb + 1.0, 400)
    d = SOLE.sdf_numpy(np.stack([np.full_like(ys, xt), ys, np.full_like(ys, 255.0)], 1), K)
    first = float(ys[np.argmax(d < 0.0)])
    _assert(abs(first - yb) < 0.2, f"under the toe the sole starts {first:.1f} mm up (outsole at {yb:.1f})")


def test_cut():
    print("\nS11 The cut")
    cut = em.build_midsole(cut=True)
    k = np.asarray(cut.sdf_params())
    pk = D.peaks
    line = lambda z: float(em.cut_line(np.array([z]), k)[0])
    _assert(abs(line(pk[0][1]) - pk[0][0]) < 3.0 and abs(line(pk[5][1]) - pk[5][0]) < 3.0,
            "through the heel and the hallux peaks",
            f"heel {line(pk[0][1]) - pk[0][0]:+.1f}, hallux {line(pk[5][1]) - pk[5][0]:+.1f} mm")
    zm = 0.5 * (pk[2][1] + pk[3][1])
    _assert(pk[3][0] < line(zm) < pk[2][0], "between the 1st and 2nd metatarsal heads",
            f"x {line(zm):.1f} between {pk[3][0]:g} and {pk[2][0]:g}")
    P = _random(100_000)
    d_cut, d_whole = cut.sdf_numpy(P, k), SOLE.sdf_numpy(P, K)
    c = em.cut_line(P[:, 2], k)
    _assert(d_cut[P[:, 0] < c].min() >= 0.0, "nothing left on the lateral side")
    med = P[:, 0] > c + 0.5
    _assert(np.array_equal(d_cut[med] < 0, d_whole[med] < 0), "the medial side unchanged")
    z = np.linspace(20.0, 260.0, 241)
    phi = em.solid_fraction(em.cut_line(z, k), z, k)
    heel, arch, ball = phi[z < 70].max(), phi[(z > 100) & (z < 140)].min(), phi[(z > 170) & (z < 215)].max()
    _assert(heel > 0.28 and ball > 0.28 and arch <= D.phi_range[0] + 1e-9,
            "the section runs from thick struts to thin and back",
            f"phi heel {heel:.2f}, arch {arch:.2f}, ball {ball:.2f}")


COMPARE = em.compare(SOLE, h=1.0)


def test_compare():
    print("\nS12 Against the conventional soles")
    r = COMPARE
    g, u, z, e = r["graded"], r["same_mass"], r["sized"], r["eva"]
    t = D.strain
    _assert(abs(g["strain_max"] - t) < 0.01 and g["spread"] < 1.05,
            "graded: the target strain everywhere the foot loads it",
            f"peak {g['strain_max']:.3f}, spread {g['spread']:.2f}x")
    _assert(g["bottomed"] == 0.0 and g["reserve_heel"] > 1.5, "graded: never bottoms out",
            f"{g['reserve_heel']:.2f}x the heel's peak load to bottom out")
    _assert(abs(u["mass_g"] - g["mass_g"]) < 0.01 * g["mass_g"], "uniform: the same mass",
            f"{u['mass_g']:.0f} vs {g['mass_g']:.0f} g")
    _assert(u["reserve_heel"] < 1.0 and u["bottomed"] > 0.0, "uniform, same mass: bottoms out under the heel",
            f"{u['reserve_heel']:.2f}x, {100 * u['bottomed']:.1f}% of the plan")
    _assert(r["reserve_ratio"] >= 2.0, "the graded heel carries >= 2x the load before bottoming",
            f"{r['reserve_ratio']:.2f}x")
    _assert(u["strain_max"] <= 1.0 - em.DENSIFICATION * r["phi_same"] + 1e-9,
            "a bottomed-out column stops at densification (no strain past it)")
    _assert(z["strain_max"] <= t + 1e-6 and z["bottomed"] == 0.0 and r["sized_mass_ratio"] > 1.3,
            "uniform, sized for the peak: heavier", f"{r['sized_mass_ratio']:.2f}x the mass")
    _assert(abs(e["strain_max"] - t) < 1e-6 and e["mass_g"] < g["mass_g"] and e["spread"] > 2.0,
            "EVA: same peak strain, lighter, uneven",
            f"{e['mass_g']:.0f} g, spread {e['spread']:.1f}x, {r['eva_modulus_mpa']:.1f} MPa")
    _assert(r["eva_energy_ratio"] > 1.5, "at heel strike the graded sole stores more energy than EVA",
            f"{r['eva_energy_ratio']:.2f}x")
    # By hand at the heel station: it sinks the target strain of its core.
    x, z = np.array([em.STATIONS["heel"][0]]), np.array([em.STATIONS["heel"][1]])
    yb, yt = em.profile(x, z, em.plan_sdf(x, z, K), K)
    core = float(yt[0] - yb[0]) - D.top_skin - D.bottom_skin
    _assert(abs(g["sink_heel_mm"] - t * core) < 0.3,
            f"the heel sinks {g['sink_heel_mm']:.1f} mm, 30 % of its {core:.1f} mm core")


def test_docstring():
    print("\nS13 The docstring's numbers")
    doc, s, r = em.__doc__, SUMMARY, COMPARE
    g, u = r["graded"], r["same_mass"]
    claims = {
        "length": f"{s['length']:.0f} mm long",
        "ball": f"{s['ball_width']:.0f} mm across the ball",
        "waist": f"{s['waist_width']:.0f} mm at the waist",
        "heel": f"{s['heel_width']:.0f} mm at the heel",
        "toe spring": f"springs up {s['toe_spring']:.0f} mm",
        "bevel": f"bevelled {s['heel_bevel']:.0f} mm",
        "reserve ratio": f"{r['reserve_ratio']:.1f}x as much load",
        "graded reserve": f"{g['reserve_heel']:.1f}x the runner's peak heel",
        "uniform reserve": f"({u['reserve_heel']:.2f}x)",
        "sized mass": f"{r['sized_mass_ratio']:.1f}x the mass",
        "EVA spread": f"sinks {r['eva']['spread']:.1f}x unevenly",
        "EVA energy": f"{r['eva_energy_ratio']:.1f}x EVA's energy",
        "phi same": f"({r['phi_same']:.2f})",
        "phi sized": f"({r['phi_sized']:.2f})",
        "heel sink": f"sinking {u['sink_heel_mm']:.0f} mm",
        "bottomed": f"about {100 * u['bottomed']:.0f} %",
    }
    flat = re.sub(r"\s+", " ", doc)
    missing = [f"{k}: {v!r}" for k, v in claims.items() if re.sub(r"\s+", " ", v) not in flat]
    _assert(not missing, f"{len(claims)} numbers in the docstring match the model", "; ".join(missing))


def test_pressure_csv():
    print("\nS14 A measured pressure map")
    xs, zs = np.arange(-60.0, 61.0, 5.0), np.arange(0.0, 281.0, 5.0)
    X, Z = np.meshgrid(xs, zs, indexing="ij")
    truth = em.pressure(X, Z, K) * 1.1
    a = np.full((len(zs) + 1, len(xs) + 1), np.nan)
    a[0, 1:], a[1:, 0] = xs, zs
    a[1:, 1:] = (truth + np.random.default_rng(3).normal(0.0, 5.0, truth.shape)).T
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "plate.csv"
        np.savetxt(path, a, delimiter=",", fmt="%.2f")
        rx, rz, grid = em.read_pressure_csv(path)
    _assert(np.allclose(rx, xs) and np.allclose(rz, zs) and grid.shape == truth.shape,
            "CSV read: x across, z down, cells kPa")
    peaks, base, rms = em.fit_pressure(rx, rz, grid)
    _assert(rms < 7.0, "fitted to the noise", f"{rms:.1f} kPa RMS (noise 5)")
    sole = em.build_midsole(peaks=peaks, base_kpa=base, body_mass=em.REFERENCE_MASS_KG)
    k = np.asarray(sole.sdf_params())
    xp, zp = np.array([v[0] for v in em.STATIONS.values()]), np.array([v[1] for v in em.STATIONS.values()])
    fit_p = em.pressure(xp, zp, k)
    true_p = em.pressure(xp, zp, K) * 1.1
    _assert(np.all(np.abs(fit_p - true_p) < 15.0), "pressure at heel, arch and ball",
            f"{np.round(fit_p)} vs {np.round(true_p)} kPa")
    _assert(sole.WGSL == SOLE.WGSL, "same number of peaks: the same shader")


def test_render_setup():
    print("\nS15 --render")
    seen = {}

    def fake_save(self, path, **kw):
        seen.update(mode=self.render_mode, bbox=self.show_bbox, floor=self.show_floor, res=tuple(self.res),
                    bv=self.build_volume, sole=self.objects[0], bg=tuple(self.background_color), **kw)

    orig = em.Scene.save_image
    em.Scene.save_image = fake_save
    try:
        em.render("unused.png", quick=True)
    finally:
        em.Scene.save_image = orig
    _assert(seen.get("mode") == "full" and not seen["bbox"] and not seen["floor"] and seen["bv"] is None
            and max(seen["bg"]) < 0.1 and seen["res"] == (800, 500),
            "full look, dark, no bed, bounding box or floor")
    sole = seen.get("sole")
    _assert(sole is not None and sole.cut and sole.tint_cut, "the cut sole, its face tinted")
    m = sole.material
    _assert(np.allclose([m.color.x, m.color.y, m.color.z], (0.10, 0.20, 0.36)) and abs(m.roughness - 0.6) < 1e-9
            and m.metallic == 0.0, "dark blue TPU, roughness 0.6")

    # The camera: on the lateral side of the cut, and every surface point of
    # the sole in frame (16:10).
    cam = em.render_camera(sole)
    pos = np.array([cam.cam.curr_position.x, cam.cam.curr_position.y, cam.cam.curr_position.z])
    tgt = np.array([cam.cam.curr_lookat.x, cam.cam.curr_lookat.y, cam.cam.curr_lookat.z])
    k = np.asarray(sole.sdf_params())
    _assert(pos[0] < float(em.cut_line(np.array([pos[2]]), k)[0]) - 100.0, "the camera faces the cut face")
    P = _random(300_000)
    d = sole.sdf_numpy(P, k)
    S = P[np.abs(d) < 0.3]
    fwd = (tgt - pos) / np.linalg.norm(tgt - pos)
    right = np.cross(fwd, (0.0, 1.0, 0.0))
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    v = S - pos
    depth = (v * fwd).sum(1)
    sx, sy = (v * right).sum(1) / depth, (v * up).sum(1) / depth
    ty = 0.5 / 1.5                 # the tracer: focal length 1.5 frame heights
    tx = ty * 1.6
    _assert(np.all(depth > 0) and np.abs(sx).max() < tx and np.abs(sy).max() < ty,
            "the whole sole in frame", f"{np.abs(sx).max() / tx:.2f} of the width, "
                                       f"{np.abs(sy).max() / ty:.2f} of the height")
    _assert(np.ptp(sx) > 0.6 * 2 * tx, "and it fills the frame", f"{np.ptp(sx) / (2 * tx):.0%} of the width")

    # The tint: on the cut face, by solid fraction; the TPU elsewhere.
    def colour_at(x, z, behind):
        c = float(em.cut_line(np.array([z]), k)[0]) + behind
        return np.asarray(sole.get_material(np.array([[c, 15.0, z]])).color)[0]

    heel, arch = colour_at(0.0, 42.0, 0.0), colour_at(0.0, 118.0, 0.0)
    _assert(np.allclose(heel, em.FACE_THICK, atol=0.08) and np.allclose(arch, em.FACE_THIN, atol=0.03),
            "cut face amber under the heel, pale under the arch", f"{np.round(heel, 2)}, {np.round(arch, 2)}")
    _assert(np.allclose(colour_at(0.0, 118.0, em.FACE_DEPTH + 1.0), em.TPU_COLOUR),
            "the TPU colour behind the face")
    _assert(em.build_midsole().get_material(np.zeros((4, 3))) is not None
            and em.build_midsole().get_material(np.zeros((4, 3))).color.x == m.color.x,
            "the whole sole is one colour (no tint without the cut)")


if __name__ == "__main__":
    for t in (test_parity, test_solid_fraction, test_grading, test_min_strut, test_lipschitz,
              test_bounds, test_skins_and_sides, test_footprint, test_heel_cup_and_arch, test_rocker,
              test_cut, test_compare, test_docstring, test_pressure_csv, test_render_setup):
        t()
    print()
    if _failures:
        print(f"{len(_failures)} failure(s)")
        sys.exit(1)
    print("all passed")
