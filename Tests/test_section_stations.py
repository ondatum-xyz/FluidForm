#!/usr/bin/env python3
"""
test_section_stations.py — the section generators' NumPy eval at one s.

The coral examples' startup reports (``section_report``) and
FingeringSection's bake evaluate a whole 2-D grid at one station s at a
time. 0.4.1 made the generators in ``fluidform/ir/sections.py`` work out
what depends on s alone once per distinct s instead of once per point,
find the nearest leaf centre one centre at a time (no (M, N, 2) block),
skip a vortex outside its window, and project by hand instead of with a
BLAS matmul (numpy 2's Accelerate one raises spurious FP flags, #184).

  S1  ``_nearest`` = the least ``norm`` exactly (shared and per-point
      centres, NaN points)
  S2  _Disc and _Transition = the pre-0.4.1 formulas (kept below) to 1e-12,
      at single stations and per-point s
  S3  every generator the coral examples use gives the same numbers for a
      grid at one s as for the same points mixed with points at other s
      (the per-station path and the general path agree bit for bit)
  S4  no FP warnings from any of them under ``warnings.simplefilter("error")``

Run standalone:
    python Tests/test_section_stations.py
"""
import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "Examples" / "Basic"))
sys.path.insert(0, str(ROOT / "Examples" / "Advanced"))

import example_coral_cores as cc          # noqa: E402
import example_coral_vent as cv           # noqa: E402
from fluidform.ir import sections as S    # noqa: E402

_results = []


def check(name, ok, detail=""):
    _results.append(bool(ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def _old_disc(gen, p, s):
    """_Disc.np_eval before 0.4.1: per-point tables, a BLAS matmul for the centres."""
    g, K = gen.section, gen.section.levels
    ws = np.empty((len(s), K))
    dws = np.empty((len(s), K))
    for k in range(K):
        ws[:, k], dws[:, k] = S._ramp(gen._lvl[k, 0], gen._lvl[k, 1], s)
    r = g.r0 * np.exp(-g.shrink * ws.sum(axis=1))
    gs = r * g.shrink * np.abs(dws).sum(axis=1)
    gs = gs + (np.abs(dws) * (gen._lvl[:, 2][None, :] + r[:, None] / g.web_close)).sum(axis=1)
    lift = np.empty((len(s), K))
    for k in range(K):
        a, b = gen._lvl[k, 0], gen._lvl[k, 1]
        lift[:, k], dl = S._ramp(a + g.t_close * (b - a), b, s)
        gs = gs + np.abs(dl) * (gen._lvl[k, 2] + r)
    N = gen._off.shape[0]
    c = (ws @ gen._off.transpose(1, 0, 2).reshape(K, N * 2)).reshape(len(s), N, 2)
    d = np.linalg.norm(p[:, None, :] - c, axis=2).min(axis=1) - r
    if g.pointed:
        for k in range(K):
            wk = ws[:, k]
            half = r * (1.0 - wk / g.web_close)
            ok = (wk > 1e-4) & (lift[:, k] < 1.0)
            for nd in range((1 << k) - 1, (2 << k) - 1):
                first = int(gen._nodes[nd, 0])
                cc_ = ws[:, :k] @ gen._off[first, :k]
                dl = gen._nodes[nd, 1:3]
                ln = float(np.linalg.norm(dl))
                u = dl / max(ln, 1e-9)
                q = p - cc_
                rb = np.stack([q @ u, q @ np.array([-u[1], u[0]])], axis=1)
                wd = S._rhombus_v(rb, ln * wk, np.maximum(half, 1e-9))
                seg = np.hypot(np.maximum(np.abs(rb[:, 0]) - ln * wk, 0.0), rb[:, 1]) + lift[:, k] * (ln + r)
                d = np.where(ok, np.minimum(d, np.where(half > 0.0, wd, seg)), d)
    return d, gs


def _old_transition_late(sec, p, s):
    """_Transition's leaf field before 0.4.1."""
    w, _ = S._ramp(sec.morph_start, sec.morph_end, s)
    ca, cb = np.asarray(sec._ca, np.float64), np.asarray(sec._cb, np.float64)
    c = ca[None] + w[:, None, None] * (cb - ca)[None]
    return np.linalg.norm(p[:, None, :] - c, axis=2).min(axis=1) - sec.r


def _grid(R, n):
    xs = (np.arange(n) + 0.5) / n * 2.0 * R - R
    X, Z = np.meshgrid(xs, xs, indexing="ij")
    return np.column_stack([X.ravel(), Z.ravel()])


def test_nearest():
    print("S1 _nearest = least norm")
    rng = np.random.default_rng(0)
    p = rng.uniform(-5, 5, (40000, 2))     # several of _nearest's runs
    p[::97] = np.nan
    c = rng.uniform(-5, 5, (37, 2))
    want = np.linalg.norm(p[:, None, :] - c[None], axis=2).min(axis=1)
    got = S._nearest(p, c[:, 0], c[:, 1])
    check("shared centres, NaN points: bit for bit", np.array_equal(got, want, equal_nan=True))
    cm = rng.uniform(-5, 5, (40000, 37, 2))
    want = np.linalg.norm(p[:, None, :] - cm, axis=2).min(axis=1)
    got = S._nearest(p, cm[..., 0], cm[..., 1])
    check("per-point centres: bit for bit", np.array_equal(got, want, equal_nan=True))


def test_old_formulas():
    print("S2 _Disc and _Transition = the pre-0.4.1 formulas")
    sec = cv.vent_section()
    disc = S._Disc(sec.disc)
    rng = np.random.default_rng(1)
    pts = _grid(sec.R_disc, 120)
    worst = 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")         # the old matmuls raise spurious flags
        for sv in np.linspace(0.0, 1.0, 9):
            s = np.full(len(pts), sv)
            d, _, gs = disc.np_eval(pts, s)
            d0, gs0 = _old_disc(disc, pts, s)
            worst = max(worst, np.abs(d - d0).max(), np.abs(gs - gs0).max())
        q = rng.uniform(-sec.R_disc, sec.R_disc, (5000, 2))
        s = rng.uniform(0, 1, len(q))
        d, _, gs = disc.np_eval(q, s)
        d0, gs0 = _old_disc(disc, q, s)
        worst = max(worst, np.abs(d - d0).max(), np.abs(gs - gs0).max())
    check("disc: 9 stations on a grid and 5000 points at random s", worst <= 1e-12, f"max diff {worst:.1e}")

    tr = S._Transition(sec)
    worst = 0.0
    for s in [np.full(len(pts), sv) for sv in (sec.morph_start + 1e-3, 0.5 * (sec.morph_start + sec.morph_end), 1.0)] + \
            [rng.uniform(sec.morph_start + 1e-6, 1.0, len(pts))]:
        d = tr.np_eval(pts, s)[0]
        worst = max(worst, np.abs(d - _old_transition_late(sec, pts, s)).max())
    check("transition: leaf field at 3 stations and at random s", worst <= 1e-12, f"max diff {worst:.1e}")


def _sections():
    return {"vent": cv.vent_section(), "budding": cc.budding_section(), "maze": cc.maze_section(),
            "labyrinth": cc.labyrinth_section(), "disc": cc.disc_section(), "chain": cc.chain_section(),
            "tri": cc.tri_section()}


def test_station_path(secs):
    print("S3 one-station path = general path, bit for bit")
    for name, sec in secs.items():
        gen = S._GENS[type(sec)](sec)
        pts = _grid(sec.max_radius, 90)
        ok = True
        for sa, sb in ((0.0, 0.31), (0.47, 0.83), (0.66, 1.0)):
            one = gen.np_eval(pts, np.full(len(pts), sa))
            mixed = gen.np_eval(np.concatenate([pts, pts]), np.r_[np.full(len(pts), sa), np.full(len(pts), sb)])
            two = gen.np_eval(pts, np.full(len(pts), sb))
            for a, b, m in zip(one, two, mixed):
                ok &= np.array_equal(np.r_[np.broadcast_to(a, len(pts)), np.broadcast_to(b, len(pts))], m,
                                     equal_nan=True)
        check(f"{name}: a grid at one s = the same points among others", ok)


def test_no_warnings(secs):
    print("S4 no FP warnings (#184's spurious matmul flags)")
    rng = np.random.default_rng(2)
    for name, sec in secs.items():
        gen = S._GENS[type(sec)](sec)
        pts = _grid(sec.max_radius, 120)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                for sv in np.linspace(0.0, 1.0, 6):
                    gen.np_eval(pts, np.full(len(pts), sv))
                gen.np_eval(pts, rng.uniform(0, 1, len(pts)))
            check(f"{name}: clean under simplefilter('error')", True)
        except Exception as e:
            check(f"{name}: clean under simplefilter('error')", False, repr(e))


def main() -> int:
    test_nearest()
    test_old_formulas()
    secs = _sections()
    test_station_path(secs)
    test_no_warnings(secs)
    failed = _results.count(False)
    print(f"\n{len(_results) - failed}/{len(_results)} checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
