#!/usr/bin/env python3
"""
test_coral_vent.py — the coral injector example and TransitionSection
=====================================================================
Examples/Advanced/example_coral_vent.py: a 64-point fuel-gas injector and
premix head for a DN80 duct burner, against a drilled 4-arm spider.

S1  One CustomSDF per part (fuel, body, air, DN80 flange, outlet frame), no
    Native (Taichi) part; NumPy and WGSL agree to f32 precision (~1e-5)
S2  The section generator (TransitionSection, fluidform/evolving_section.py):
    up to morph_start the field is the DiscSplittingSection's own, after it
    the exact distance to the channels at their moved centres, and the two
    meet; the channels go to the target sites by the least total squared move
    and stay >= 2 mm apart on the way; the envelope's twins agree, it is a
    circle then a rounded rectangle, holds every channel with the gap, is
    1-Lipschitz and bounded by max_radius; bad targets are refused. The disc
    section's field never moves faster along the axis than the rate it
    reports, including where the crotch webs close (it used to jump there)
S3  Section report: 1 fuel channel in, 64 out; the air one piece at every
    station; walls 0.6-0.9 mm; walls lean <= 40° from the axis at 276 mm
S4  Fuel, body, air, flange and frame never overlap (bar the deliberate
    half-millimetre seams with the skin), fuel + body + air fill the
    envelope; every part is positive outside its reported bounds; a
    filmstrip of the transition builds
S5  Interfaces, to the standards' tables: the EN 1092-1 DN80 PN16 flange
    (OD 200, 20 thick, 8 x 18 mm holes on a 160 mm PCD, between the axes);
    the G1/4 port printed undersize (a teardrop whose crown stays inside the
    11.8 mm tap drill, so the seal face comes out whole), 12 mm deep, opening
    into the fuel, on a boss with a 20 mm flat face; the outlet
    frame's 8 tapped holes printed undersize (3.7 mm for a 4.2 mm drill),
    blind, 10 mm deep from a face printed 0.5 mm proud, on the frame's
    centre line
S6  Function: fuel is one piece from the G1/4 port to all 64 tips; air one
    piece from the round inlet to the rectangular outlet; the two never touch
    in the inlet zone; no closed cells (with a planted pocket to check the
    check); the bottom face is air only (bar the web); the inlet manifold
    blocks under 20% of the duct; the part stands on the bed; the scene's
    section plane runs through a row of tips
S7  Printable with no support: every downward face of the printed solid
    (body, flange, frame), sampled on the surface, is at least 45° from
    horizontal (normals at two step sizes, the bed excluded; a planted flat
    ceiling is caught); voxelised, every layer lies within 45° of the one
    below, and no layer has an island not standing on the layer below
S8  Headline, from the reduced-order model: the coral head mixes >= 2x
    faster than the spider (mixing length to a 5% CoV) and spreads the fuel
    >= 2x more evenly over its outlets, at no more fuel pressure drop; the
    model's parts check out: Churchill's friction factor is 64/Re laminar and
    near Blasius turbulent, the mixing solver decays a duct's first cosine
    mode at the analytic rate D (pi/W)^2
S9  Lipschitz: the flange, the frame and the inlet zone's formula never
    change faster than the constant they declare (finite differences on
    random points); near the surface, the section parts' fields have no
    jumps (gradient <= 1.5)

S2 reads the section generator through Taichi kernels; the parts are
evaluated without Taichi, on WGSL when there is a GPU, else NumPy (S6/S7's
voxel checks voxelise the whole head and are skipped on NumPy).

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
sys.path.insert(0, str(ROOT / "Examples" / "Basic"))      # example_coral_cores

import taichi as ti
ti.init(arch=ti.cpu, offline_cache=False)

import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

from fluidform.evolving_section import DiscSplittingSection, SectionStrip, SplittingSection, TransitionSection
import example_coral_cores as cc
import example_coral_vent as vent
from fluidform.custom_sdf import CustomSDF
from fluidform.ir import nodes
from fluidform.ir import analysis
from fluidform.ir.sections import _GENS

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


def _backend():
    try:
        from fluidform.ir import wgsl_run
        return "wgsl" if wgsl_run.available() else "numpy"
    except Exception:
        return "numpy"


BACKEND = _backend()


def _sdf(objs, pts) -> np.ndarray:
    """Each object's signed distance at each point, (N, len(objs)), on WGSL or NumPy."""
    pts = np.asarray(pts, np.float64).reshape(-1, 3)
    return np.stack([np.asarray(o.evaluate(pts, backend=BACKEND), np.float64) for o in objs], axis=1)


_KERNELS = {}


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


def _grid(R, n):
    xs = (np.arange(n) + 0.5) / n * 2.0 * R - R
    X, Z = np.meshgrid(xs, xs, indexing="ij")
    return np.column_stack([X.ravel(), Z.ravel()])


OBJS, SEC = vent.build_vent_objects(report=False)
FUEL, BODY, AIR, FLANGE, FRAME = OBJS
PRINTED = (BODY, FLANGE, FRAME)


# ── S1 ───────────────────────────────────────────────────────────────────────

def test_s1_custom_sdf_parity():
    rng = np.random.default_rng(13)
    for o in OBJS:
        _assert(isinstance(o, CustomSDF) and not any(isinstance(nd, nodes.Native) for nd in nodes.walk(o.to_ir())),
                f"S1 {o.name}: a CustomSDF, no Native part")
        if BACKEND == "wgsl":
            lo, hi = np.array(o.bounds_min), np.array(o.bounds_max)
            P = rng.uniform(lo - 2.0, hi + 2.0, size=(60000, 3))
            a = o.evaluate(P, backend="numpy")
            w = np.asarray(o.evaluate(P, backend="wgsl"), float)
            tol = 1e-5 * np.maximum(1.0, np.abs(a)) + 4e-7 * np.abs(P).max(axis=1)
            err = float(np.max(np.abs(a - w) / tol))
            _assert(err < 1.0, f"S1 {o.name}: NumPy and WGSL agree", f"worst {err:.2f} of the f32 tolerance, "
                    f"max |diff| {np.abs(a - w).max():.1e}")


# ── S2 ───────────────────────────────────────────────────────────────────────

def test_s2_section_generator():
    t = SEC
    P = _grid(t.max_radius, 260)
    err = max(float(np.abs(_section(t, P, s)[:, :1] - _section(t.disc, P, s)[:, :1]).max()) for s in (0.1, 0.3, 0.5, 0.65))
    _assert(err < 1e-5, "S2 up to morph_start the field is the disc section's", f"{err:.1e}")
    worst = 0.0
    for s in (0.72, 0.85, 0.95, 1.0):
        got = _section(t, P, s)[:, 0]
        c = t.centers_py(s)
        ref = (np.linalg.norm(P[:, None] - c[None], axis=-1) - t.radius_py(s)).min(axis=1)
        worst = max(worst, float(np.abs(got - ref).max()))
    _assert(worst < 1e-3, "S2 after it, the exact distance to the channels at their moved centres", f"{worst:.1e}")
    a = _section(t, P, t.morph_start - 1e-4)[:, 0]
    b = _section(t, P, t.morph_start + 1e-4)[:, 0]
    _assert(np.abs(a - b).max() < 0.05, "S2 the two stages meet", f"{np.abs(a - b).max():.3f}")

    # The matching and the gaps on the way.
    rect = SplittingSection(levels=6, start_diameter=vent.START_D, width=vent.RECT_W)
    sites = rect.centers_py(1.0)
    used = {tuple(np.round(c, 6)) for c in t.cb}
    _assert(used == {tuple(np.round(c, 6)) for c in sites} and len(used) == 64, "S2 every site is taken exactly once")
    cost = float(((t.cb - t.ca) ** 2).sum())
    C = ((t.ca[:, None] - sites[None]) ** 2).sum(-1)
    i, j = linear_sum_assignment(C)
    _assert(abs(cost - C[i, j].sum()) < 1e-6, "S2 the matching has the least total squared move", f"{cost:.0f}")
    gaps = [t.min_gap_py(s) for s in np.linspace(t.morph_start, 1.0, 201)]
    _assert(min(gaps) >= 2.0, "S2 channels stay >= 2 mm apart (wall to wall) on the way", f"{min(gaps):.2f}")

    # The envelope.
    P = _grid(t.max_radius, 300)
    worst = max(float(np.abs(_section(t, P, s, "env")[:, 0] - t.envelope_dist_py(P, s)).max())
                for s in (0.0, 0.3, 0.5, 0.65, 0.88, 1.0))
    _assert(worst < 2e-2, "S2 envelope twins agree", f"{worst:.1e}")
    e0 = t.envelope_dist_py(np.array([[t.R_disc, 0.0], [0.0, t.R_disc], [0.6 * t.R_disc, 0.8 * t.R_disc]]), 0.0)
    d1 = t._inflation(1.0)
    e1 = t.envelope_dist_py(np.array([[t.hx + d1, 0.0], [0.0, t.hz + d1]]), 1.0)
    _assert(np.abs(e0).max() < 1e-6 and np.abs(e1).max() < 1e-6, "S2 a circle of R_disc, then a rounded rectangle")
    margin = min(-(t.envelope_dist_py(t.centers_py(s), s) + t.radius_py(s)).max() for s in np.linspace(0.0, 1.0, 101))
    _assert(margin >= t.gap - 1e-4, "S2 the envelope holds every channel with the gap", f"{margin:.3f} vs {t.gap:g}")
    n = 500
    Pn = _grid(t.max_radius, n)
    step = 2.0 * t.max_radius / n
    worst = 0.0
    for s in (0.3, 0.65, 0.8, 1.0):
        F = _section(t, Pn, s, "env")[:, 0].reshape(n, n)
        worst = max(worst, float(max(np.abs(np.diff(F, axis=0)).max(), np.abs(np.diff(F, axis=1)).max())) / step)
    _assert(worst <= 1.001, "S2 envelope is 1-Lipschitz in space", f"{worst:.4f}")
    _assert(t.max_radius >= math.hypot(t.hx + d1, t.hz + d1) * 0.8 and t.max_radius >= t.R_disc,
            "S2 max_radius bounds the shape")

    # Refusals.
    disc = DiscSplittingSection(levels=4, radius=20.0, start_diameter=6.0)
    for name, tgt, kw in (("a target of the wrong size", np.zeros((10, 2)), {}),
                          ("a move that starts before the budding ends",
                           np.random.default_rng(1).uniform(-10, 10, (16, 2)), dict(morph_start=0.1))):
        try:
            TransitionSection(disc, tgt, **kw)
            _assert(False, f"S2 {name} is refused")
        except ValueError:
            _assert(True, f"S2 {name} is refused")

    # The disc field never outruns its reported rate along the axis: |dF| <= rate * ds
    # between neighbouring stations, through every split window (webs opening,
    # pointing, closing and lifting off). A jump would break it by orders of magnitude.
    gen = _GENS[DiscSplittingSection](t.disc)
    rng = np.random.default_rng(7)
    m = 300
    pts = rng.uniform(-t.R_disc, t.R_disc, (m, 2))
    pts = pts[np.hypot(pts[:, 0], pts[:, 1]) < t.R_disc]
    worst, at = 0.0, None
    ds = 1e-4
    for a, b in t.disc.zones:
        ss = np.arange(a - 2 * ds, b + 3 * ds, ds)
        out = [gen.np_eval(pts, np.full(len(pts), sv)) for sv in ss]
        f = np.stack([o[0] for o in out])
        rate = np.stack([o[2] for o in out])
        bound = np.maximum(rate[1:], rate[:-1]) * ds * 1.05 + 1e-5
        ratio = np.abs(np.diff(f, axis=0)) / bound
        if ratio.max() > worst:
            worst = float(ratio.max())
            at = float(ss[np.unravel_index(ratio.argmax(), ratio.shape)[0]])
    _assert(worst <= 1.0, "S2 the disc field never moves faster along the axis than its reported rate "
            "(no jump where a crotch web closes)", f"worst {worst:.2f} of the bound, at s = {at:.4f}")


# ── S3 ───────────────────────────────────────────────────────────────────────

def test_s3_report():
    rows = cc.section_report(SEC, (0.0, vent.WALL), vent.LENGTH, stations=17, resolution=0.1)
    _assert(rows[0]["hot_pieces"] == 1 and rows[-1]["hot_pieces"] == 64, "S3 1 fuel channel in, 64 out",
            f"{rows[0]['hot_pieces']} -> {rows[-1]['hot_pieces']}")
    _assert(all(r["cold_pieces"] == 1 for r in rows), "S3 the air is one piece at every station",
            str([r["cold_pieces"] for r in rows]))
    ws = [r["thinnest_wall"] for r in rows if r["thinnest_wall"] > 0]
    wt = [r["thickest_wall"] for r in rows if r["thickest_wall"] > 0]
    _assert(min(ws) >= 0.6 and max(wt) <= 0.9, "S3 walls 0.6-0.9 mm", f"{min(ws):.2f}-{max(wt):.2f}")
    lean = max(r["lean"] for r in rows)
    _assert(lean <= 40.0, f"S3 walls lean <= 40° from the axis at {vent.LENGTH:g} mm", f"{lean:.1f}°")


# ── S4 ───────────────────────────────────────────────────────────────────────

def test_s4_partition_and_bounds():
    rng = np.random.default_rng(11)
    R = SEC.max_radius + vent.SKIN + vent.FRAME_W
    n = 20000
    pts = np.column_stack([rng.uniform(-R, R, n), rng.uniform(-1.0, vent.LENGTH + 1.0, n), rng.uniform(-R, R, n)])
    d = _sdf(OBJS, pts)
    inside = d < -0.02
    # The flange and the frame overlap the skin by half a millimetre on purpose (no seam), and
    # the boss's keel sits half a millimetre into the flange.
    count = inside.sum(axis=1) - (inside[:, 1] & (inside[:, 3] | inside[:, 4]))
    overlap = int((count > 1).sum())
    _assert(overlap == 0, "S4 fuel, body, air, flange and frame never overlap (bar the seams with the body)",
            f"{overlap} of {n} points")
    q = np.column_stack([pts[:, 0], pts[:, 2]])
    ys = np.clip(pts[:, 1] / vent.LENGTH, 0.0, 1.0)
    env = np.array([SEC.envelope_dist_py(q[i:i + 1], float(ys[i]))[0] for i in range(n)])
    deep = (env < -0.3) & (pts[:, 1] > 0.5) & (pts[:, 1] < vent.LENGTH - 0.5)
    gap = int((deep & ~(d[:, :3] < 0.02).any(axis=1)).sum())
    _assert(gap == 0, "S4 fuel + body + air fill the envelope", f"{gap} of {int(deep.sum())} points empty")

    bad = []
    for o in OBJS:
        lo, hi = np.array(o.bounds_min), np.array(o.bounds_max)
        pts = rng.uniform(lo - 6, hi + 6, (20000, 3))
        pts = pts[~(np.all(pts > lo - 0.2, axis=1) & np.all(pts < hi + 0.2, axis=1))][:3000]
        world = pts + np.array([float(c) for c in o.center])
        if (_sdf([o], world)[:, 0] < 0).any():
            bad.append(o.name)
    _assert(not bad, "S4 every part's SDF is positive outside its reported bounds", str(bad))
    strip = SectionStrip(SEC, count=4, s_first=0.0, s_last=1.0, thickness=1.2, scale=0.4,
                         band=(0.0, vent.WALL), skin=vent.SKIN, center=ti.Vector([0.0, 0.6, 120.0]))
    _assert(np.isfinite(float(np.min(_sdf([strip], [(0.0, 0.6, 120.0)])))),
            "S4 a filmstrip of the transition builds (custom envelope in SectionStrip)")


# ── S5 ───────────────────────────────────────────────────────────────────────

def _ring(cx, cz, r, y, n=24, start=0.0):
    a = start + np.linspace(0.0, 2 * math.pi, n, endpoint=False)
    return np.column_stack([cx + r * np.cos(a), np.full(n, y), cz + r * np.sin(a)])


def test_s5_interfaces():
    # EN 1092-1 DN80 PN16 plate flange.
    holes = np.array(vent.flange_holes(SEC, top=False))
    ang = np.degrees(np.arctan2(holes[:, 1], holes[:, 0])) % 360
    _assert(len(holes) == 8 and np.allclose(np.hypot(*holes.T), 80.0)
            and np.allclose(np.sort(ang), 22.5 + 45.0 * np.arange(8)),
            "S5 DN80 flange: 8 holes on the 160 mm PCD, between the axes")
    y = 0.5 * vent.FL_T
    ok = True
    for hx, hz in holes:
        ok &= bool(_sdf([FLANGE], [(hx, y, hz)])[0, 0] > 0)
        ok &= bool((_sdf([FLANGE], _ring(hx, hz, 8.9, y))[:, 0] > 0).all())
        ok &= bool((_sdf([FLANGE], _ring(hx, hz, 9.2, y))[:, 0] < 0).all())
    _assert(ok, "S5 DN80 flange: the holes are 18 mm through")
    d = _sdf([FLANGE], [(99.7, y, 0.0), (100.3, y, 0.0), (90.0, 0.2, 0.0), (90.0, 19.8, 0.0), (90.0, 20.2, 0.0)])[:, 0]
    _assert(d[0] < 0 < d[1] and d[2] < 0 and d[3] < 0 < d[4], "S5 DN80 flange: OD 200, 20 mm thick, on the bed",
            str(d.round(2).tolist()))

    # G1/4 port.
    x_end, x_bore, ym = FUEL.x_end, FUEL.x_bore, FUEL.y_m
    drill = 0.5 * vent.G14_TAP_DRILL
    _assert(abs(vent.BORE_APEX - (drill - 0.5)) < 1e-9 and vent.BORE_R < vent.BORE_APEX,
            "S5 G1/4 bore printed undersize: a teardrop whose crown stays 0.5 mm inside the 11.8 mm tap drill",
            f"round part {2 * vent.BORE_R:.1f} mm, crown {vent.BORE_APEX:.1f} mm above the axis")
    xs = np.linspace(x_bore + 0.3, x_end - 0.1, 12)
    lower = np.linspace(math.pi, 2 * math.pi, 9)        # sideways and below: the crown rises above
    inner = [(x, ym + (vent.BORE_R - 0.08) * math.sin(a), (vent.BORE_R - 0.08) * math.cos(a)) for x in xs for a in lower]
    inner += [(x, ym + vent.BORE_APEX - 0.08, 0.0) for x in xs]
    ring = [(x, ym + r * math.sin(a), r * math.cos(a)) for x in xs for a in np.linspace(0, 2 * math.pi, 36, endpoint=False)
            for r in (drill - 0.4, drill + 0.5)]
    di, do = _sdf([FUEL], inner)[:, 0], _sdf([BODY], ring)[:, 0]
    _assert((di < 0).all() and (do < 0).all(),
            "S5 G1/4 bore: open to its crown, and solid metal all round the drill for the 12 mm thread depth")
    axis = np.column_stack([np.linspace(SEC.R_disc + vent.SKIN - 1.0, x_end - 0.1, 60), np.full(60, ym), np.zeros(60)])
    _assert((_sdf([FUEL], axis)[:, 0] < 0).all(), "S5 G1/4 bore opens into the fuel pipe (fuel all along the axis)")
    beyond = [(x_bore - 0.4, ym + (drill - 0.5) * math.sin(a), (drill - 0.5) * math.cos(a))
              for a in np.linspace(0, 2 * math.pi, 24, endpoint=False)]
    _assert((_sdf([BODY], beyond)[:, 0] < 0).all(), "S5 G1/4 bore: a shoulder at the bottom of the thread")
    face = [(x_end - 0.2, ym + r * math.sin(a), r * math.cos(a)) for r in np.linspace(drill - 0.4, vent.BOSS_R - 0.3, 6)
            for a in np.linspace(0, 2 * math.pi, 24, endpoint=False)]
    off = _sdf([BODY], [(x_end + 0.2, ym, 7.0), (x_end - 0.5, ym, vent.BOSS_R + 0.4)])[:, 0]
    _assert((_sdf([BODY], face)[:, 0] < 0).all() and (off > 0).all(),
            "S5 G1/4 boss: a flat 20 mm face round the bore, nothing past it")

    # The outlet frame.
    th = np.array(vent.flange_holes(SEC, top=True))
    env = FRAME.env_numpy(th[:, 0], th[:, 1])
    _assert(len(th) == 8 and np.allclose(env, vent.SKIN + 0.5 * vent.FRAME_W, atol=1e-6),
            "S5 frame: 8 holes on the frame's centre line", f"{np.round(env, 3).tolist()}")
    _assert(2 * vent.TAP_R < vent.M5_TAP_DRILL and abs(2 * vent.TAP_R - 3.7) < 1e-9,
            "S5 frame: M5 holes printed at 3.7 mm for a 4.2 mm tap drill")
    L = vent.LENGTH
    ok = True
    for hx, hz in th:
        col = [(hx, yy, hz) for yy in np.linspace(L - vent.TAP_DEPTH + 0.2, L - 0.1, 8)]
        ok &= bool((_sdf([FRAME], col)[:, 0] > 0).all())
        ym2 = L - 0.5 * vent.TAP_DEPTH
        ok &= bool((_sdf([FRAME], _ring(hx, hz, vent.TAP_R - 0.06, ym2))[:, 0] > 0).all())
        ok &= bool((_sdf([FRAME], _ring(hx, hz, vent.TAP_R + 0.1, ym2))[:, 0] < 0).all())
        ok &= bool(_sdf([FRAME], [(hx, L - vent.TAP_DEPTH - 0.4, hz)])[0, 0] < 0)
    _assert(ok, "S5 frame: holes open from the face, 10 mm deep, blind")
    mid = 0.5 * (th[0] + th[4])          # a corner and a side hole: solid frame between
    d = _sdf([FRAME], [(mid[0], L - 0.1, mid[1]), (mid[0], L + 0.1, mid[1])])[:, 0]
    _assert(d[0] < 0 < d[1] and abs(vent.FACE_STOCK - 0.5) < 1e-9,
            f"S5 frame: the face at {L:g} mm (0.5 mm proud, to face-mill)")


# ── Voxels ───────────────────────────────────────────────────────────────────

_VOX = {}


def _vent_grid(h=0.3):
    """1 printed (body, flange, frame), 2 fuel, 3 air, 0 outside, at voxel
    centres over the core (the flange beyond it is a plate on the bed),
    padded by 2 mm of air; the bed a fraction of a voxel under the first
    layer's centres."""
    if h not in _VOX:
        R = max(float(FRAME.bounds_max[0]), SEC.max_radius + vent.SKIN) + 2.0
        lo = np.array([-R, -2.0 - 0.27 * h, -R])
        hi = np.array([max(R, FUEL.x_end + 2.0), vent.LENGTH + 2.0, R])
        n = np.ceil((hi - lo) / h).astype(int)
        xs, ys, zs = (lo[a] + (np.arange(n[a]) + 0.5) * h for a in range(3))
        X, Z = np.meshgrid(xs, zs, indexing="ij")
        g = np.zeros(n, np.uint8)
        step = max(1, 4_000_000 // (n[0] * n[2]))
        for j0 in range(0, n[1], step):
            yy = ys[j0:j0 + step]
            P = np.column_stack([np.tile(X.ravel(), len(yy)), np.repeat(yy, X.size), np.tile(Z.ravel(), len(yy))])
            v = np.zeros(len(P), np.uint8)
            for code, objs in ((3, [AIR]), (2, [FUEL]), (1, list(PRINTED))):
                for o in objs:
                    v[_sdf([o], P)[:, 0] < 0.0] = code
            g[:, j0:j0 + step, :] = v.reshape(len(yy), n[0], n[2]).transpose(1, 0, 2)
        _VOX[h] = (g, lo)
    return _VOX[h]


def _unsupported(solid, h, k=4, angle=45.0):
    """Voxels of `solid` (bool, axis 1 up) farther than the self-supporting
    angle allows from solid k layers below (k layers apart, plus most of a
    voxel, so faces right at the angle don't alias)."""
    allow = k * h / math.tan(math.radians(angle)) + 0.75 * h
    bad = []
    for j in range(k, solid.shape[1]):
        cur = solid[:, j, :]
        if cur.any():
            dist = ndimage.distance_transform_edt(~solid[:, j - k, :]) * h
            bad += [(i, j, kk) for i, kk in zip(*np.nonzero(cur & (dist > allow)))]
    return bad


def _islands(solid):
    """(layer, size) of every 8-connected piece of a layer that touches no solid in the layer below."""
    out = []
    st = np.ones((3, 3))
    for j in range(1, solid.shape[1]):
        cur = solid[:, j, :]
        if not cur.any():
            continue
        lab, n = ndimage.label(cur, structure=st)
        if n == 0:
            continue
        held = np.unique(lab[cur & solid[:, j - 1, :]])
        for i in set(range(1, n + 1)) - set(held.tolist()):
            out.append((j, int((lab == i).sum())))
    return out


# ── S6 ───────────────────────────────────────────────────────────────────────

def test_s6_function():
    # Without voxels.
    pts = [(r * math.cos(a), 0.3, r * math.sin(a)) for r in np.linspace(0.0, SEC.R_disc - 0.5, 12)
           for a in np.linspace(0, 2 * math.pi, 24, endpoint=False)]
    d = _sdf([FUEL, AIR], pts)
    web = np.array([abs(p[2]) < 0.5 * vent.RIB_W + 0.05 and p[0] > -0.05 for p in pts])
    _assert((d[:, 0] > 0).all() and (d[~web, 1] < 0).all(), "S6 the bottom face is air only (bar the web under the pipe)")
    blocked, at = vent.manifold_blockage(AIR, SEC.R_disc)
    _assert(blocked < 0.20, "S6 the inlet manifold blocks under 20% of the duct", f"{blocked * 100:.1f}% at y = {at:.0f} mm")
    _assert(abs(float(BODY.bounds_min[1])) < 1.0 and abs(float(FLANGE.bounds_min[1])) <= 1.0, "S6 stands on the bed")
    z = vent.section_z(SEC)
    y = vent.LENGTH - vent.FRAME_T - 2.0
    xs = np.linspace(-SEC.max_radius, SEC.max_radius, 4001)

    def runs(zz):
        f = _sdf([FUEL], np.column_stack([xs, np.full_like(xs, y), np.full_like(xs, zz)]))[:, 0] < 0
        return int(np.count_nonzero(f[1:] & ~f[:-1]) + f[0])
    _assert(runs(z) == 8 and runs(0.0) == 0, "S6 the section plane crosses a row of 8 fuel channels (z = 0 none)",
            f"{runs(z)} at z = {z:.2f}")

    if BACKEND != "wgsl":
        print("  SKIP  S6 voxel connectivity needs the GPU (WGSL)")
        return
    h = 0.3
    g, lo = _vent_grid(h)
    st = np.ones((3, 3, 3))

    def idx(x, y, z):
        return (int((x - lo[0]) / h), int((y - lo[1]) / h), int((z - lo[2]) / h))

    fuel, nf = ndimage.label(g == 2, structure=st)
    air, na = ndimage.label(g == 3, structure=st)
    f_id = fuel[idx(FUEL.x_end - 1.0, FUEL.y_m, 0.0)]
    a_id = air[idx(-0.5 * SEC.R_disc, 0.5, 0.5 * SEC.R_disc)]
    ys = vent.LENGTH - vent.FRAME_T - 1.5
    tips = SEC.centers_py(1.0)
    got = sum(1 for cx, cz in tips if fuel[idx(cx, ys, cz)] == f_id)
    _assert(f_id > 0 and got == 64 and nf == 1, "S6 fuel: one piece from the G1/4 port to all 64 tips",
            f"{got} of {len(tips)} tips, {nf} pieces")
    top = np.argwhere(air[:, int((ys - lo[1]) / h), :] == a_id)
    _assert(a_id > 0 and na == 1 and len(top) > 0, "S6 air: one piece from the round inlet to the rectangular outlet",
            f"{na} pieces")
    touch = ndimage.binary_dilation(g == 2, structure=ndimage.generate_binary_structure(3, 1)) & (g == 3)
    touch[:, int((vent.ZONE_TOP + 3.0 - lo[1]) / h):, :] = False      # above, the section's walls are S3's business
    _assert(not touch.any(), "S6 fuel and air never touch in the inlet zone (a wall lies between)", f"{int(touch.sum())} voxels")
    empty = g != 1
    lab, n = ndimage.label(empty, structure=st)
    closed = [i for i in range(1, n + 1) if i != lab[0, 0, 0] and (lab == i).sum() > 3]
    _assert(not closed, "S6 no closed cells: every void is open to a port (the powder drains)", f"{len(closed)} pockets")
    sealed = empty.copy()
    c0 = sealed.shape[0] // 2
    sealed[c0 - 6:c0 + 6, 20:32, 40:52] = False
    sealed[c0 - 5:c0 + 5, 21:31, 41:51] = True
    lab2, n2 = ndimage.label(sealed, structure=st)
    _assert(any(i != lab2[0, 0, 0] and (lab2 == i).sum() > 3 for i in range(1, n2 + 1)),
            "S6 the cell check catches a planted sealed pocket")


# ── S7 ───────────────────────────────────────────────────────────────────────

def _union(P):
    return _sdf(PRINTED, P).min(axis=1)


def _downward_faces(field, lo, hi, n, rng, limit_deg=45.0, tol=0.02):
    """Sample the surface of `field` and return the points (above the bed)
    whose normal, at two step sizes, looks down more steeply than allowed."""
    P = rng.uniform(lo, hi, (n, 3))
    d = field(P)
    P = P[np.abs(d) < 1.5]
    for _ in range(4):
        d = field(P)
        nrm, _ = _normals_of(field, P, 0.03)
        P = P - d[:, None] * nrm
    P = P[np.abs(field(P)) < 0.01]
    P = P[P[:, 1] > 0.3]
    n1, g1 = _normals_of(field, P, 0.02)
    n2, g2 = _normals_of(field, P, 0.08)
    lim = -math.cos(math.radians(90.0 - limit_deg)) - tol
    bad = (n1[:, 1] < lim) & (n2[:, 1] < lim) & (g1 > 0.7) & (g2 > 0.7)
    return P, P[bad]


def _normals_of(field, P, eps):
    e = np.eye(3) * eps
    g = np.stack([field(P + e[a]) - field(P - e[a]) for a in range(3)], axis=1) / (2 * eps)
    gn = np.linalg.norm(g, axis=1)
    return g / np.maximum(gn, 1e-12)[:, None], gn


def test_s7_printable():
    rng = np.random.default_rng(17)
    R = max(float(FRAME.bounds_max[0]), 0.5 * vent.FL_OD) + 1.0
    lo = np.array([-R, -0.5, -R])
    hi = np.array([max(R, FUEL.x_end + 1.0), vent.LENGTH + 0.5, R])
    n = 1_500_000 if BACKEND == "wgsl" else 200_000
    surf, bad = _downward_faces(_union, lo, hi, n, rng)
    where = [tuple(np.round(p, 1)) for p in bad[:4]]
    _assert(len(surf) > 20000 and len(bad) == 0,
            "S7 every downward face of the printed solid is >= 45° from horizontal (sampled on the surface)",
            f"{len(bad)} of {len(surf)} surface points, e.g. {where}")
    # Self-check: a flat ceiling planted on the body is caught.
    shelf = lambda P: np.minimum(_union(P), np.maximum(np.abs(P - [60.0, 40.0, 0.0]) - [5.0, 1.0, 5.0], 0.0).max(axis=1)
                                 + np.minimum(np.max(np.abs(P - [60.0, 40.0, 0.0]) - [5.0, 1.0, 5.0], axis=1), 0.0))
    _, bad2 = _downward_faces(shelf, np.array([54.0, 38.0, -6.0]), np.array([66.0, 42.0, 6.0]), 20000, rng)
    _assert(len(bad2) > 50, "S7 the face check catches a planted flat ceiling", f"{len(bad2)} points")

    if BACKEND != "wgsl":
        print("  SKIP  S7 the layer checks need the GPU (WGSL)")
        return
    h = 0.3
    g, glo = _vent_grid(h)
    solid = g == 1
    solid[:, glo[1] + (np.arange(solid.shape[1]) + 0.5) * h < 0.0, :] = True      # the bed
    bad = _unsupported(solid, h)
    where = [tuple(np.round(glo + (np.array(b) + 0.5) * h, 1)) for b in bad[:3]]
    _assert(not bad, "S7 every layer lies within 45° of the one below (voxels, 0.3 mm)",
            f"{len(bad)} unsupported voxels, e.g. {where}")
    isl = _islands(solid)
    _assert(not isl, "S7 no islands: every piece of every layer stands on the layer below", f"{isl[:5]}")
    planted = solid.copy()
    j0, i0, k0 = int((60.0 - glo[1]) / h), int((SEC.R_disc + 6.0 - glo[0]) / h), int((-6.0 - glo[2]) / h)
    planted[i0:i0 + 30, j0:j0 + 3, k0:k0 + 30] = True
    _assert(len(_unsupported(planted, h)) > 200 and len(_islands(planted)) >= 1,
            "S7 the layer checks catch a planted floating slab")


# ── S8 ───────────────────────────────────────────────────────────────────────

def test_s8_headline():
    c = vent.compare(SEC, cold=AIR)
    _assert(c["mix_ratio"] >= 2.0, "S8 the coral head mixes >= 2x faster than the drilled spider",
            f"{c['L_spider']:.0f} mm -> {c['L_coral']:.0f} mm, {c['mix_ratio']:.1f}x")
    _assert(c["flow_ratio"] >= 2.0, "S8 the fuel splits >= 2x more evenly over the outlets",
            f"CoV {c['cov_spider'] * 100:.1f}% -> {c['cov_coral'] * 100:.2f}%, {c['flow_ratio']:.0f}x")
    _assert(c["dp_fuel_coral"] <= c["dp_fuel_spider"], "S8 at no more fuel pressure drop",
            f"{c['dp_fuel_spider']:.0f} Pa -> {c['dp_fuel_coral']:.0f} Pa")
    _assert(np.isfinite(c["dp_air_coral"]) and c["dp_air_coral"] > 0, "S8 the air-side drop is reported",
            f"{c['dp_air_spider']:.1f} Pa -> {c['dp_air_coral']:.1f} Pa")
    # The model's parts.
    f_lam = float(vent.churchill(500.0, 0.0))
    f_turb = float(vent.churchill(1e4, 0.0))
    _assert(abs(f_lam * 500.0 / 64.0 - 1.0) < 0.01 and abs(f_turb / (0.3164 * 1e4 ** -0.25) - 1.0) < 0.05,
            "S8 Churchill: 64/Re laminar, near Blasius turbulent", f"{f_lam:.4f}, {f_turb:.4f}")
    W, h, u, dh = 40.0, 1.0, 3.0, 40.0
    m = int(W / h)
    inside = np.ones((m, m), bool)
    xs = (np.arange(m) - 0.5 * (m - 1)) * h
    amp = 0.5
    src = [(x, z, 1.0 + amp * math.cos(math.pi * (x + 0.5 * W) / W), 1e-3, u) for x in xs for z in xs]
    L, xj, curve = vent.mixing_length(inside, h, src, u, dh)
    D = vent.eddy_diffusivity(u, dh)
    c0 = curve[0][1]
    L_ref = math.log(c0 / vent.TARGET_COV) / (D * (math.pi / W) ** 2) * u * 1e3
    _assert(xj == 0.0 and abs(L / L_ref - 1.0) < 0.03,
            "S8 the mixing solver decays a duct's first cosine mode at D (pi/W)^2", f"{L:.0f} mm vs {L_ref:.0f} mm")


# ── S9 ───────────────────────────────────────────────────────────────────────

def _fd_grad(f, P, rng, h=0.01):
    D = rng.normal(size=P.shape)
    D /= np.linalg.norm(D, axis=1)[:, None]
    a, b = f(P), f(P + h * D)
    return np.abs(b - a) / h, a


def test_s9_lipschitz():
    rng = np.random.default_rng(23)
    for o in (FLANGE, FRAME):
        declared = analysis.lipschitz(o.to_ir())
        lo, hi = np.array(o.bounds_min), np.array(o.bounds_max)
        P = rng.uniform(lo - 2, hi + 2, (400000, 3))
        g, _ = _fd_grad(lambda Q: _sdf([o], Q)[:, 0], P, rng)
        _assert(np.isfinite(declared) and g.max() <= declared * (1 + 2e-3) + 2e-3,
                f"S9 {o.name}: measured Lipschitz <= declared", f"{g.max():.4f} <= {declared:g}")
    for o in (FUEL, BODY, AIR):
        lo, hi = np.array(o.bounds_min), np.array(o.bounds_max)
        P = rng.uniform([lo[0] - 2, -0.4, lo[2] - 2], [hi[0] + 2, vent.ZONE_TOP + vent.SEAM + 0.4, hi[2] + 2], (600000, 3))
        g, _ = _fd_grad(o._lower_numpy, P, rng)
        # Dense near the web, the pipe and the boss too.
        Q = rng.uniform([0.0, -0.4, -vent.BOSS_R - 1], [o.x_end + 1, vent.ZONE_TOP, vent.BOSS_R + 1], (600000, 3))
        g2, _ = _fd_grad(o._lower_numpy, Q, rng)
        worst = max(g.max(), g2.max())
        _assert(worst <= o.LOWER_LIPSCHITZ * (1 + 2e-3) + 2e-3, f"S9 {o.name}: the inlet zone's formula <= its declared "
                f"{o.LOWER_LIPSCHITZ:g}", f"{worst:.4f}")
        P = rng.uniform(lo - 1, hi + 1, (1_000_000 if BACKEND == "wgsl" else 150_000, 3))
        g, a = _fd_grad(lambda Q: _sdf([o], Q)[:, 0], P, rng, h=0.02)
        near = np.abs(a) < 0.5
        _assert(g[near].max() <= 1.5, f"S9 {o.name}: no jumps in the field near the surface",
                f"max gradient {g[near].max():.2f} over {int(near.sum())} points")


if __name__ == "__main__":
    print("=" * 60)
    print("Coral injector tests")
    print("=" * 60)
    test_s1_custom_sdf_parity()
    test_s2_section_generator()
    test_s3_report()
    test_s4_partition_and_bounds()
    test_s5_interfaces()
    test_s6_function()
    test_s7_printable()
    test_s8_headline()
    test_s9_lipschitz()
    print()
    if _failures:
        print(f"FAILED  {len(_failures)} test(s):")
        for f in _failures:
            print(f"  - {f}")
        sys.exit(1)
    print("All coral injector tests passed.")
    sys.exit(0)
