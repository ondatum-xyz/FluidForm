#!/usr/bin/env python3
"""
test_coral_vent.py — TransitionSection and the coral vent example
=================================================================
TransitionSection (fluidform/EvolvingSection.py)

V1  Up to morph_start the field is the DiscSplittingSection's own; after
    it, the exact distance to the channel circles at the moved centres;
    the two agree where they meet
V2  The channels are matched to the target sites by the assignment of least
    total squared move (no random permutation beats it); every site is
    taken once; the straight paths never bring two channels closer than
    2 mm wall to wall
V3  The envelope: Taichi and Python twins agree; a circle of R_disc before
    the move, a rounded rectangle after it; it holds every channel (with
    the gap) at every station; 1-Lipschitz in space; max_radius bounds it
V4  Refusals: a target of the wrong size, a move that starts before the
    budding ends

Example (Examples/Advanced/example_coral_vent.py), built uncut:

V5  Section report: 1 channel in, 64 out; the cold fluid is one piece at
    every station; walls 0.6-0.9 mm; walls lean <= 40° at 260 mm
V6  Hot, wall, cold and the two flanges never overlap (by more than a
    voxel), and hot + wall + cold fill the envelope
V7  The flanges: bolt holes are open, the ring is solid between them, and
    the round end's holes sit on a circle, the rectangular end's at four
    corners
V8  Every part's SDF is positive outside the bounds it reports; a
    filmstrip of the transition builds (a custom envelope in SectionStrip)
V9  The scene's lengthwise section plane (section_z) runs through a row of
    channels: at the outlet it crosses all 8 of the row's hot channels
    (z = 0, between two rows, crosses none)

Run:
    python Tests/run_tests.py coral_vent
    python Tests/test_coral_vent.py
"""

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "Examples" / "Advanced"))

import taichi as ti
ti.init(arch=ti.cpu, offline_cache=False)

import numpy as np
from scipy.optimize import linear_sum_assignment

from fluidform.EvolvingSection import (DiscSplittingSection, EvolvingSection, SectionStrip, SplittingSection,
                                       TransitionSection)
import example_coral_cores as cc
import example_coral_vent as vent

PASS = "\033[32mPASS\033[0m"
FAIL = "\033[31mFAIL\033[0m"
_failures: list[str] = []


def _assert(cond: bool, name: str, detail: str = "") -> None:
    if cond:
        print(f"  {PASS}  {name}")
    else:
        msg = f"{name}" + (f": {detail}" if detail else "")
        print(f"  {FAIL}  {msg}")
        _failures.append(msg)


_KERNELS = {}


def _sdf(objs, pts) -> np.ndarray:
    pts = np.ascontiguousarray(np.asarray(pts, np.float32).reshape(-1, 3))
    out = np.zeros((len(pts), len(objs)), np.float32)
    key = ("sdf",) + tuple(id(o) for o in objs)
    if key not in _KERNELS:
        @ti.kernel
        def run(p: ti.types.ndarray(dtype=ti.math.vec3, ndim=1), o: ti.types.ndarray(dtype=ti.f32, ndim=2)):
            for i in range(p.shape[0]):
                for j in ti.static(range(len(objs))):
                    o[i, j] = objs[j].SDF(p[i])
        _KERNELS[key] = (run, objs)
    _KERNELS[key][0](pts, out)
    return out


def _section(gen, pts2, s, which="eval") -> np.ndarray:
    pts2 = np.ascontiguousarray(np.asarray(pts2, np.float32).reshape(-1, 2))
    out = np.zeros((len(pts2), 3 if which == "eval" else 2), np.float32)
    key = (which, id(gen))
    if key not in _KERNELS:
        if which == "eval":
            @ti.kernel
            def run(p: ti.types.ndarray(dtype=ti.math.vec2, ndim=1), s: ti.f32,
                    o: ti.types.ndarray(dtype=ti.math.vec3, ndim=1)):
                for i in range(p.shape[0]):
                    o[i] = gen.eval(p[i], s)
        else:
            @ti.kernel
            def run(p: ti.types.ndarray(dtype=ti.math.vec2, ndim=1), s: ti.f32,
                    o: ti.types.ndarray(dtype=ti.math.vec2, ndim=1)):
                for i in range(p.shape[0]):
                    o[i] = gen.envelope_dist(p[i], s)
        _KERNELS[key] = (run, gen)
    _KERNELS[key][0](pts2, float(s), out)
    return out


SEC = vent.vent_section()


def _grid(R, n):
    xs = (np.arange(n) + 0.5) / n * 2.0 * R - R
    X, Z = np.meshgrid(xs, xs, indexing="ij")
    return np.column_stack([X.ravel(), Z.ravel()])


def test_v1_field():
    t = SEC
    P = _grid(t.max_radius, 260)
    # Budding stage: the disc section's own field.
    err = max(float(np.abs(_section(t, P, s)[:, :1] - _section(t.disc, P, s)[:, :1]).max()) for s in (0.1, 0.25, 0.4, 0.45))
    _assert(err < 1e-5, "V1 up to morph_start the field is the disc section's", f"{err:.1e}")
    # Move stage: exact distance to the moved circles.
    worst = 0.0
    for s in (0.5, 0.65, 0.88, 1.0):
        got = _section(t, P, s)[:, 0]
        c = t.centers_py(s)
        ref = (np.linalg.norm(P[:, None] - c[None], axis=-1) - t.radius_py(s)).min(axis=1)
        worst = max(worst, float(np.abs(got - ref).max()))
    _assert(worst < 1e-3, "V1 after it, the exact distance to the channels at their moved centres", f"{worst:.1e}")
    a = _section(t, P, t.morph_start - 1e-4)[:, 0]
    b = _section(t, P, t.morph_start + 1e-4)[:, 0]
    _assert(np.abs(a - b).max() < 0.05, "V1 the two stages meet", f"{np.abs(a - b).max():.3f}")


def test_v2_assignment_and_gaps():
    t = SEC
    rect = SplittingSection(levels=6, start_diameter=8.0, width=50.0)
    sites = rect.centers_py(1.0)
    used = {tuple(np.round(c, 6)) for c in t.cb}
    _assert(used == {tuple(np.round(c, 6)) for c in sites} and len(used) == 64, "V2 every site is taken exactly once")
    cost = float(((t.cb - t.ca) ** 2).sum())
    rng = np.random.default_rng(3)
    best_rand = min(float(((sites[rng.permutation(64)] - t.ca) ** 2).sum()) for _ in range(300))
    C = ((t.ca[:, None] - sites[None]) ** 2).sum(-1)
    i, j = linear_sum_assignment(C)
    _assert(abs(cost - C[i, j].sum()) < 1e-6 and cost < best_rand, "V2 the matching has the least total squared move",
            f"{cost:.0f} vs best random {best_rand:.0f}")
    gaps = [t.min_gap_py(s) for s in np.linspace(t.morph_start, 1.0, 201)]
    _assert(min(gaps) >= 2.0, "V2 channels stay >= 2 mm apart (wall to wall) on the way", f"{min(gaps):.2f}")


def test_v3_envelope():
    t = SEC
    P = _grid(t.max_radius, 300)
    worst = 0.0
    for s in (0.0, 0.3, 0.45, 0.5, 0.65, 0.88, 1.0):
        worst = max(worst, float(np.abs(_section(t, P, s, "env")[:, 0] - t.envelope_dist_py(P, s)).max()))
    _assert(worst < 2e-2, "V3 envelope twins agree", f"{worst:.1e}")
    e0 = t.envelope_dist_py(np.array([[t.R_disc, 0.0], [0.0, t.R_disc], [0.6 * t.R_disc, 0.8 * t.R_disc]]), 0.0)
    _assert(np.abs(e0).max() < 1e-6, "V3 a circle of R_disc before the move")
    d1 = t._inflation(1.0)
    e1 = t.envelope_dist_py(np.array([[t.hx + d1, 0.0], [0.0, t.hz + d1]]), 1.0)
    _assert(np.abs(e1).max() < 1e-6, "V3 a rounded rectangle after it", f"{e1}")
    margin = min(-(t.envelope_dist_py(t.centers_py(s), s) + t.radius_py(s)).max() for s in np.linspace(0.0, 1.0, 101))
    _assert(margin >= t.gap - 1e-4, "V3 the envelope holds every channel with the gap, at every station", f"{margin:.3f} vs {t.gap:g}")
    n = 500
    Pn = _grid(t.max_radius, n)
    step = 2.0 * t.max_radius / n
    worst = 0.0
    for s in (0.3, 0.5, 0.65, 0.8, 1.0):
        F = _section(t, Pn, s, "env")[:, 0].reshape(n, n)
        worst = max(worst, float(max(np.abs(np.diff(F, axis=0)).max(), np.abs(np.diff(F, axis=1)).max())) / step)
    _assert(worst <= 1.001, "V3 envelope is 1-Lipschitz in space", f"{worst:.4f}")
    corner = math.hypot(t.hx + d1, t.hz + d1)
    _assert(t.max_radius >= corner * 0.8 and t.max_radius >= t.R_disc, "V3 max_radius bounds the shape")


def test_v4_refusals():
    disc = DiscSplittingSection(levels=4, radius=20.0, start_diameter=6.0)
    for name, tgt, kw in (("a target of the wrong size", np.zeros((10, 2)), {}),
                          ("a move that starts before the budding ends", np.random.default_rng(1).uniform(-10, 10, (16, 2)),
                           dict(morph_start=0.1))):
        try:
            TransitionSection(disc, tgt, **kw)
            _assert(False, f"V4 {name} is refused")
        except ValueError:
            _assert(True, f"V4 {name} is refused")


OBJS, SECTION = vent.build_vent_objects(report=False)
HOT, WALL, COLD, ROUND, TOP = OBJS


def test_v5_report():
    rows = cc.section_report(SECTION, (0.0, vent.WALL), vent.LENGTH, stations=17, resolution=0.1)
    _assert(rows[0]["hot_pieces"] == 1 and rows[-1]["hot_pieces"] == 64, "V5 report: 1 channel in, 64 out",
            f"{rows[0]['hot_pieces']} -> {rows[-1]['hot_pieces']}")
    _assert(all(r["cold_pieces"] == 1 for r in rows), "V5 report: cold fluid one piece at every station",
            str([r["cold_pieces"] for r in rows]))
    ws = [r["thinnest_wall"] for r in rows if r["thinnest_wall"] > 0]
    wt = [r["thickest_wall"] for r in rows if r["thickest_wall"] > 0]
    lean = max(r["lean"] for r in rows)
    _assert(min(ws) >= 0.6 and max(wt) <= 0.9, "V5 report: walls 0.6-0.9 mm", f"{min(ws):.2f}-{max(wt):.2f}")
    _assert(lean <= 40.0, "V5 report: walls lean <= 40° from the axis at 260 mm", f"{lean:.1f}°")


def test_v6_partition():
    rng = np.random.default_rng(11)
    R = SECTION.max_radius + vent.SKIN + vent.FLANGE_W
    n = 12000
    pts = np.column_stack([rng.uniform(-R, R, n), rng.uniform(-1.0, vent.LENGTH + 1.0, n), rng.uniform(-R, R, n)])
    d = _sdf(OBJS, pts)
    inside = d < -0.02
    # The flanges overlap the skin by half a millimetre on purpose (so there is no seam).
    count = inside.sum(axis=1) - (inside[:, 1] & (inside[:, 3] | inside[:, 4]))
    overlap = int((count > 1).sum())
    _assert(overlap == 0, "V6 hot, wall, cold and the flanges never overlap (bar the flange/skin seam overlap)",
            f"{overlap} of {n} points")
    # Fill: inside the envelope (by more than the skin), every point is in one of hot / wall / cold.
    q = np.column_stack([pts[:, 0], pts[:, 2]])
    ys = np.clip(pts[:, 1] / vent.LENGTH, 0.0, 1.0)
    env = np.array([SECTION.envelope_dist_py(q[i:i + 1], float(ys[i]))[0] for i in range(n)])
    deep = (env < -0.3) & (pts[:, 1] > 0.5) & (pts[:, 1] < vent.LENGTH - 0.5)
    filled = (d[:, :3] < 0.02).any(axis=1)
    gap = int((deep & ~filled).sum())
    _assert(gap == 0, "V6 hot + wall + cold fill the envelope", f"{gap} of {int(deep.sum())} points empty")


def test_v7_flanges():
    ok = True
    detail = []
    for fl, top in ((ROUND, False), (TOP, True)):
        holes = vent.flange_holes(SECTION, top)
        y = 0.5 * vent.FLANGE_T if not top else vent.LENGTH - 0.5 * vent.FLANGE_T
        at_hole = _sdf([fl], [(hx, y, hz) for hx, hz in holes])[:, 0]
        ok &= bool((at_hole > 0).all()) and len(holes) == (4 if top else 8)
        # Between bolts, on the same line, the ring is solid.
        mids = []
        for i in range(len(holes)):
            a, b = np.array(holes[i]), np.array(holes[(i + 1) % len(holes)])
            m = 0.5 * (a + b)
            if np.linalg.norm(a - b) < 10:
                continue
            e = SECTION.envelope_dist_py(m[None], 1.0 if top else 0.0)[0]
            if vent.SKIN < e < vent.SKIN + vent.FLANGE_W:
                mids.append((m[0], y, m[1]))
        if mids:
            ok &= bool((_sdf([fl], mids)[:, 0] < 0).all())
        detail.append(f"{'top' if top else 'round'}: holes {at_hole.max():+.2f}")
    r = np.hypot(*np.array(vent.flange_holes(SECTION, False)).T)
    ok &= bool(np.ptp(r) < 1e-9)
    corners = np.array(vent.flange_holes(SECTION, True))
    ok &= bool({(int(np.sign(x)), int(np.sign(z))) for x, z in corners} == {(1, 1), (1, -1), (-1, 1), (-1, -1)})
    _assert(ok, "V7 bolt holes open, ring solid between them, 8 on a circle / 4 at the corners", "; ".join(detail))


def test_v8_bounds_and_strip():
    rng = np.random.default_rng(5)
    bad = []
    for o in OBJS:
        lo, hi = np.array(o.bounds_min), np.array(o.bounds_max)
        pts = []
        while len(pts) < 2500:
            p = rng.uniform(lo - 6, hi + 6)
            if np.all(p > lo - 0.2) and np.all(p < hi + 0.2):
                continue
            pts.append(p)
        world = np.array(pts) + np.array([float(o.center[0]), float(o.center[1]), float(o.center[2])])
        if (_sdf([o], world)[:, 0] < 0).any():
            bad.append(o.name)
    _assert(not bad, "V8 every part's SDF is positive outside its reported bounds", str(bad))
    strip = SectionStrip(SECTION, count=4, s_first=0.0, s_last=1.0, thickness=1.2, scale=0.4,
                         band=(0.0, vent.WALL), skin=vent.SKIN, center=ti.Vector([0.0, 0.6, 120.0]))
    s = float(np.min(_sdf([strip], [(0.0, 0.6, 120.0)])))
    _assert(np.isfinite(s), "V8 a filmstrip of the transition builds (custom envelope in SectionStrip)")


def _hot_runs(z, y):
    """Number of separate hot-fluid runs along x on the line (., y, z)."""
    xs = np.linspace(-SECTION.max_radius, SECTION.max_radius, 4001)
    hot = _sdf([HOT], np.column_stack([xs, np.full_like(xs, y), np.full_like(xs, z)]))[:, 0] < 0
    return int(np.count_nonzero(hot[1:] & ~hot[:-1]) + hot[0])


def test_v9_section_plane():
    z = vent.section_z(SECTION)
    y = vent.LENGTH - vent.FLANGE_T - 2.0
    n_cut, n_mid = _hot_runs(z, y), _hot_runs(0.0, y)
    _assert(n_cut == 8, "V9 the section plane crosses all 8 hot channels of a row at the outlet",
            f"{n_cut} at z = {z:.2f}")
    _assert(n_mid == 0, "V9 (and z = 0 crosses none: it runs between two rows)", f"{n_mid}")


if __name__ == "__main__":
    print("=" * 60)
    print("TransitionSection / coral vent tests")
    print("=" * 60)
    test_v1_field()
    test_v2_assignment_and_gaps()
    test_v3_envelope()
    test_v4_refusals()
    test_v5_report()
    test_v6_partition()
    test_v7_flanges()
    test_v8_bounds_and_strip()
    test_v9_section_plane()
    print()
    if _failures:
        print(f"FAILED  {len(_failures)} test(s):")
        for f in _failures:
            print(f"  - {f}")
        sys.exit(1)
    print("All coral vent tests passed.")
    sys.exit(0)
