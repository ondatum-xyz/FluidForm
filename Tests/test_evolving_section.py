#!/usr/bin/env python3
"""
test_evolving_section.py — EvolvingSection, its generators, and the coral cores example
=======================================================================================
SplittingSection

S1  With blending off, the folded field equals the exact distance to the
    union of every channel (circles at `centers_py`, radius `radius_py`);
    with pointed crotches, the webs only add, and vanish once split
S2  One channel of the start radius at s = 0; 2**levels distinct channels
    at s = 1, each Murray's law smaller per split
S3  The envelope (Taichi and Python twins agree) holds every channel with
    its gap, all along the axis
S3b 3- and 4-way splits and symmetric re-merging fold exactly too; a
    ratio too large for the fold is refused
S3f The field never moves faster along the axis than the rate it reports,
    through every split window, including where a pointed crotch's web
    closes (it used to vanish in one step there); the NumPy twin agrees

MazeSection

S3e Growth rules: straightness lengthens corridors, grain makes them lie
    along X (or Z); every variant keeps each fluid one piece at every
    station and its walls the stated thickness; bad values are refused

DiscSplittingSection (budding that fills a circle)

S13 With the webs off the field is the exact distance to the channel
    circles (Python twin); the webs only add; 1 channel at the start, 2**K
    distinct at the end, all inside the disc and at least 2 mm apart; each
    internal node is the midpoint of its children; the envelope (Taichi and
    Python twins agree) holds every channel; 1-Lipschitz in space; one
    piece of cold fluid at every station, walls 0.5-1.0 mm, lean <= 45° at
    120 mm; hot / wall / cold never overlap; bad values refused

ChainSection (budding, then a maze in every bud)

S12 The budding stage is the SplittingSection; the maze stage matches the
    field of a MazeSection in the bud's frame (up to mirror) and is
    1-Lipschitz in space across every cell seam, and no faster than its
    stated rate in s; 1 channel at the start, 8 hot pieces at the end,
    the cold fluid one piece throughout, walls >= 0.5 mm and leaning
    <= 45° at 170 mm; its parts partition the envelope

MazeSection

S3c The field is the exact distance to the grown tree (vs every segment)
S3d Both ends are the hub alone; each fluid is one piece at every station
    once a 0.7 mm wall is carved, every wall within 0.65-0.85 mm

FingeringSection

S4  The analytic gradient (|∇xy F|, |∂F/∂s|) matches finite differences
S5  Both ends are the plain interface (F = x), and once a 0.55 mm wall is
    carved, each fluid is one piece at every station

EvolvingSection / SectionStrip

S6  Distance safety, the thing the renderer depends on: against exact 3D
    distances (EDT of each part voxelised at 0.08 mm, both cores, four
    depths), no part's SDF overshoots by more than _NEAR_CAP (0.1 mm),
    and away from surfaces it still takes useful steps
S7  Hot, wall and cold never overlap, and fill the envelope
S8  Every part and strip is positive outside the bounds it reports
S9  Each SectionStrip slice is the section at its station
S10 A band face that isn't baked is refused, with the fix in the message

Example (Examples/Basic/example_coral_cores.py)

S11 Section reports: the budding core's cold fluid is one piece all the
    way and ends in 64 channels; the labyrinth is one piece per fluid at
    every station; walls lean <= 45° from the axis (prints axis-up); the
    thinnest wall is at least 0.5 mm (budding, 0.7 nominal) or 0.35 mm (labyrinth, 0.55 nominal)

Run:
    python Tests/run_tests.py evolving_section
    python Tests/test_evolving_section.py
"""

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "Examples" / "Basic"))

import taichi as ti
ti.init(arch=ti.cpu, offline_cache=False)

import numpy as np
from scipy import ndimage

from fluidform.evolving_section import (ChainSection, DiscSplittingSection, EvolvingSection, FingeringSection, MazeSection, SectionStrip,
                                       SplittingSection, _BandMixin)
import example_coral_cores as cc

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
    """SDFs of `objs` at world points, (n, len(objs)); one kernel per set."""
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


def _section(gen, pts2, s) -> np.ndarray:
    """gen.eval at 2D points and one s: (n, 3) = (F, |∇xy F|, |∂F/∂s|)."""
    pts2 = np.ascontiguousarray(np.asarray(pts2, np.float32).reshape(-1, 2))
    out = np.zeros((len(pts2), 3), np.float32)
    key = ("eval", id(gen))
    if key not in _KERNELS:
        @ti.kernel
        def run(p: ti.types.ndarray(dtype=ti.math.vec2, ndim=1), s: ti.f32,
                o: ti.types.ndarray(dtype=ti.math.vec3, ndim=1)):
            for i in range(p.shape[0]):
                o[i] = gen.eval(p[i], s)
        _KERNELS[key] = (run, gen)
    _KERNELS[key][0](pts2, float(s), out)
    return out


def _grid2(R, n):
    xs = (np.arange(n) + 0.5) / n * 2.0 * R - R
    X, Z = np.meshgrid(xs, xs, indexing="ij")
    return np.column_stack([X.ravel(), Z.ravel()]), X, Z


# ---------------------------------------------------------------------------
# SplittingSection
# ---------------------------------------------------------------------------

def test_s1_split_fold_exact():
    g = SplittingSection(levels=5, blend=0.0, pointed=False)
    P, _, _ = _grid2(g.max_radius, 200)
    worst = 0.0
    for s in np.linspace(0.0, 1.0, 13):
        got = _section(g, P, s)[:, 0]
        c, r = g.centers_py(s), g.radius_py(s)
        ref = np.linalg.norm(P[:, None] - c[None], axis=-1).min(axis=1) - r
        worst = max(worst, float(np.abs(got - ref).max()))
    _assert(worst < 1e-3, "S1 folded field == distance to the union of every channel", f"max err {worst:.2e}")

    # Pointed crotches (the 2-way default): the web only adds material
    # between splitting children, and it's gone once the splits are done.
    g = SplittingSection(levels=5)
    extra, after = 0.0, 0.0
    for s in np.linspace(0.0, 1.0, 13):
        got = _section(g, P, s)[:, 0]
        ref = np.linalg.norm(P[:, None] - g.centers_py(s)[None], axis=-1).min(axis=1) - g.radius_py(s)
        extra = max(extra, float((got - ref).max()))
    got = _section(g, P, 1.0)[:, 0]
    ref = np.linalg.norm(P[:, None] - g.centers_py(1.0)[None], axis=-1).min(axis=1) - g.radius_py(1.0)
    after = float(np.abs(got - ref).max())
    _assert(extra < 1e-3 and after < 1e-3, "S1 pointed crotch webs only add, and vanish once split",
            f"web removes {extra:.2e}, residual after {after:.2e}")


def test_s3f_split_web_continuity():
    from fluidform.ir.sections import _GENS
    rng = np.random.default_rng(3)
    for name, g, R in (("pointed", SplittingSection(levels=5), 30.0),
                       ("pointed, symmetric", SplittingSection(levels=3, symmetric=True, s_end=0.45), 30.0)):
        P = rng.uniform(-R, R, (300, 2))
        rows = g._lv.to_numpy().astype(np.float64)
        ds = 2e-4
        worst, at = 0.0, None
        for k in range(g.levels):
            a, b = rows[k, 0], rows[k, 1]
            for lo, hi in [(a, b)] + ([(1.0 - b, 1.0 - a)] if g.symmetric else []):
                ss = np.arange(lo - 2 * ds, hi + 3 * ds, ds)
                out = np.stack([_section(g, P, sv) for sv in ss]).astype(np.float64)
                bound = np.maximum(out[1:, :, 2], out[:-1, :, 2]) * ds * 1.05 + 2e-5
                ratio = np.abs(np.diff(out[:, :, 0], axis=0)) / bound
                if ratio.max() > worst:
                    worst = float(ratio.max())
                    at = float(ss[np.unravel_index(ratio.argmax(), ratio.shape)[0]])
        _assert(worst <= 1.0, f"S3f {name}: |dF| <= reported rate * ds through every split (no jump where a web closes)",
                f"worst {worst:.2f} of the bound, at s = {at:.4f}")
        gen = _GENS[SplittingSection](g)
        err = 0.0
        for sv in np.linspace(0.0, 1.0, 41):
            ti_out = _section(g, P, sv)
            f, _, rate = gen.np_eval(P, np.full(len(P), sv))
            err = max(err, float(np.abs(ti_out[:, 0] - f).max()), float(np.abs(ti_out[:, 2] - rate).max() / max(1.0, rate.max())))
        _assert(err < 1e-3, f"S3f {name}: the NumPy twin agrees with Taichi (field and rate)", f"max err {err:.2e}")


def test_s2_split_endpoints():
    g = SplittingSection(levels=6, start_diameter=14.0)
    c0 = g.centers_py(0.0)
    _assert(np.allclose(c0, 0.0) and abs(g.radius_py(0.0) - 7.0) < 1e-9, "S2 one channel of the start radius at s = 0")
    c1 = np.unique(g.centers_py(1.0).round(6), axis=0)
    _assert(len(c1) == 64, "S2 64 distinct channels at s = 1", f"{len(c1)}")
    _assert(abs(g.radius_py(1.0) - 7.0 * 2.0 ** (-6 / 3.0)) < 1e-9, "S2 Murray's law: r_end = r0 * 2**(-levels/3)")
    # The field agrees: inside each channel centre, outside between them.
    f = _section(g, c1, 1.0)[:, 0]
    _assert(np.all(f < -0.5 * g.radius_py(1.0)), "S2 every final channel is open at its centre")


def test_s3_split_envelope():
    g = SplittingSection(levels=6, motif="lobed")
    ss = np.linspace(0.0, 1.0, 41)

    @ti.kernel
    def env(s: ti.types.ndarray(dtype=ti.f32, ndim=1), o: ti.types.ndarray(dtype=ti.math.vec2, ndim=1)):
        for i in range(s.shape[0]):
            o[i] = g.envelope(s[i])

    o = np.zeros((len(ss), 2), np.float32)
    env(ss.astype(np.float32), o)
    py = np.array([g.envelope_py(s) for s in ss])
    _assert(np.allclose(o[:, 0], py[:, 0], atol=1e-3), "S3 envelope: Taichi and Python agree",
            f"max diff {np.abs(o[:, 0] - py[:, 0]).max():.2e}")
    ok = all(np.linalg.norm(g.centers_py(s), axis=1).max() + g.radius_py(s) * (1 + g.lobe_depth) + g.gap
             <= g.envelope_py(s)[0] + 1e-6 for s in ss)
    _assert(ok, "S3 envelope holds every channel plus its gap")


def test_s3b_split_arity():
    for kw in (dict(arity=4, levels=3), dict(arity=3, levels=3),
               dict(arity=3, levels=3, symmetric=True, s_end=0.45)):
        g = SplittingSection(blend=0.0, **kw)
        P, _, _ = _grid2(g.max_radius, 160)
        worst = 0.0
        for s in np.linspace(0.0, 1.0, 11):
            got = _section(g, P, s)[:, 0]
            ref = np.linalg.norm(P[:, None] - g.centers_py(s)[None], axis=-1).min(axis=1) - g.radius_py(s)
            worst = max(worst, float(np.abs(got - ref).max()))
        n = len(np.unique(g.centers_py(0.5 if g.symmetric else 1.0).round(5), axis=0))
        _assert(worst < 1e-3 and n == g.arity ** g.levels,
                f"S3b {kw}: fold exact, {g.arity ** g.levels} channels", f"err {worst:.2e}, {n} channels")
        if g.symmetric:
            _assert(np.allclose(g.centers_py(1.0), 0.0) and abs(g.radius_py(1.0) - g.r0) < 1e-9,
                    "S3b symmetric: re-merged to the one start channel at s = 1")
    try:
        SplittingSection(arity=3, ratio=0.5)
        _assert(False, "S3b a ratio too large for the 3-way fold is refused")
    except ValueError:
        _assert(True, "S3b a ratio too large for the 3-way fold is refused")


MAZE = MazeSection()


def test_s3c_maze_exact():
    P, _, _ = _grid2(MAZE.radius, 220)
    worst = 0.0
    for s in (0.0, 0.1, 0.2, 0.3, 0.5, 0.8):
        got = _section(MAZE, P, s)[:, 0]
        ref = np.linalg.norm(P, axis=1) - (MAZE.hub_r - MAZE.half_w)
        for a, b in MAZE.segments_py(s):
            ab = b - a
            h = np.clip(np.einsum("ij,j->i", P - a, ab) / max(ab.dot(ab), 1e-12), 0.0, 1.0)
            ref = np.minimum(ref, np.linalg.norm(P - a - h[:, None] * ab, axis=1))
        ref -= MAZE.half_w
        ok = ref < MAZE.cell - MAZE.half_w - 1e-3        # below the field's cap
        worst = max(worst, float(np.abs(got[ok] - ref[ok]).max()))
    _assert(worst < 1e-3, "S3c maze field == exact distance to the grown tree", f"max err {worst:.2e}")


def test_s3d_maze_report():
    _assert(not MAZE.segments_py(0.0) and not MAZE.segments_py(1.0), "S3d maze ends are the hub alone")
    rows = cc.section_report(MAZE, (0.0, 0.7), 180.0, stations=21)
    bad = [(r["s"], r["hot_pieces"], r["cold_pieces"]) for r in rows if (r["hot_pieces"], r["cold_pieces"]) != (1, 1)]
    _assert(not bad, "S3d maze: each fluid one piece at every station", str(bad))
    thin = min(r["thinnest_wall"] for r in rows)
    thick = max(r["thickest_wall"] for r in rows)
    _assert(0.65 <= thin and thick <= 0.85, "S3d maze walls 0.65-0.85 mm (0.7 nominal)", f"{thin:.2f}-{thick:.2f}")


def _edge_stats(m):
    """(fraction of tree edges along X, fraction of corridor steps that
    keep their heading) for a MazeSection."""
    cell = {c: tuple(np.round((np.asarray(m.parents[c]) - np.array([c[0], c[1]]) * m.cell) / m.cell).astype(int))
            for c in m.cells}
    xs = [d[1] == 0 for d in cell.values() if abs(d[0]) + abs(d[1]) == 1]
    straight = []
    for c, d in cell.items():
        if abs(d[0]) + abs(d[1]) != 1:
            continue
        par = (c[0] + d[0], c[1] + d[1])
        if par in cell and abs(cell[par][0]) + abs(cell[par][1]) == 1:
            straight.append(cell[par] == d)
    return float(np.mean(xs)), float(np.mean(straight))


def test_s3e_maze_rules():
    base = _edge_stats(MazeSection(radius=40.0, seed=5))
    twisty = _edge_stats(MazeSection(radius=40.0, seed=5, straightness=0.9))
    along_x = _edge_stats(MazeSection(radius=40.0, seed=5, grain=0.8))
    along_z = _edge_stats(MazeSection(radius=40.0, seed=5, grain=-0.8))
    _assert(twisty[1] > base[1] + 0.1, "S3e straightness lengthens corridors",
            f"{base[1]:.2f} -> {twisty[1]:.2f} of steps keep heading")
    _assert(along_x[0] > base[0] + 0.1 > base[0] - 0.1 + 0.1 and along_z[0] < base[0] - 0.1,
            "S3e grain steers corridors along X or Z",
            f"X-fraction {along_z[0]:.2f} < {base[0]:.2f} < {along_x[0]:.2f}")
    same = MazeSection(radius=40.0, seed=5, straightness=0.0, grain=0.0)
    _assert(MazeSection(radius=40.0, seed=5).parents.keys() == same.parents.keys()
            and all(np.allclose(MazeSection(radius=40.0, seed=5).parents[c], same.parents[c]) for c in same.parents),
            "S3e defaults are the plain maze (same seed, same tree)")
    for kw in (dict(straightness=1.5), dict(grain=1.0), dict(grain=-1.0)):
        try:
            MazeSection(**kw)
            _assert(False, f"S3e {kw} is refused")
        except ValueError:
            _assert(True, f"S3e {kw} is refused")
    for name, kw in (("straight", dict(straightness=0.9)), ("grained", dict(grain=0.7)),
                     ("hallways", dict(straightness=0.8, grain=-0.6, branchiness=0.3))):
        sec = MazeSection(symmetric=True, seed=2, **kw)
        rows = cc.section_report(sec, (0.0, 0.7), 180.0, stations=11)
        bad = [(r["s"], r["hot_pieces"], r["cold_pieces"]) for r in rows if (r["hot_pieces"], r["cold_pieces"]) != (1, 1)]
        thin, thick = min(r["thinnest_wall"] for r in rows), max(r["thickest_wall"] for r in rows)
        _assert(not bad and 0.65 <= thin and thick <= 0.85,
                f"S3e {name} maze: one piece per fluid, walls 0.65-0.85 mm", f"{bad} {thin:.2f}-{thick:.2f}")


# ---------------------------------------------------------------------------
# ChainSection
# ---------------------------------------------------------------------------

CHAIN = cc.chain_section()


DISC = cc.disc_section()


def test_s13_disc():
    d = DISC
    R = d.max_radius
    P, _, _ = _grid2(R, 300)
    # The channel circles' exact distance, away from the webs.
    worst = 0.0
    over = 0.0
    for s in (0.0, 0.5, 0.9, 1.0):
        got = _section(d, P, s)[:, 0]
        c = d.centers_py(s)
        ref = (np.linalg.norm(P[:, None] - c[None], axis=-1) - d.radius_py(s)).min(axis=1)
        over = max(over, float((got - ref).max()))                  # webs only ever lower the field
        if s in (0.0, 0.9, 1.0):
            worst = max(worst, float(np.abs(got - ref).max()))
    _assert(worst < 1e-3 and over < 1e-3, "S13 field == exact distance to the channel circles (webs only add)",
            f"{worst:.1e} / {over:.1e}")
    c0, c1 = d.centers_py(0.0), d.centers_py(1.0)
    dist = np.linalg.norm(c1[:, None] - c1[None], axis=-1) + np.eye(len(c1)) * 1e9
    _assert(np.allclose(c0, 0.0) and len(np.unique(np.round(c1, 3), axis=0)) == 64,
            "S13 one channel at the start, 64 distinct at the end")
    inside = np.linalg.norm(c1, axis=1).max()
    _assert(inside + d.r_end <= d.radius and d.min_gap_py(1.0) >= 2.0,
            "S13 channels inside the disc and >= 2 mm apart", f"edge {inside + d.r_end:.1f} of {d.radius:g}, gap {d.min_gap_py(1.0):.2f}")
    # A node is the midpoint of its children: so the final layout's pairs
    # average to their parents' (here: the first split's two halves).
    _assert(np.allclose(c1[:32].mean(axis=0) + c1[32:].mean(axis=0), 0.0, atol=1e-6) and
            np.allclose(c1[:32].mean(axis=0) - c1[32:].mean(axis=0), -2.0 * d.deltas[0], atol=1e-6),
            "S13 each split is +-delta about its parent")
    # Envelope, Taichi vs Python, holds every channel.
    ss = np.linspace(0.0, 1.0, 41)
    env_py = np.array([d.envelope_py(x)[0] for x in ss])
    env_ti = np.array([float(_section_env(d, x)) for x in ss])
    holds = all(np.linalg.norm(d.centers_py(x), axis=1).max() + d.radius_py(x) < e for x, e in zip(ss, env_py))
    _assert(np.abs(env_py - env_ti).max() < 5e-2 and holds, "S13 envelope twins agree and hold every channel",
            f"{np.abs(env_py - env_ti).max():.3f}")
    # Lipschitz in space.
    n = 600
    P2, _, _ = _grid2(R, n)
    step = 2.0 * R / n
    worst = 0.0
    for s in (0.2, 0.35, 0.5, 0.7, 1.0):
        F = _section(d, P2, s)[:, 0].reshape(n, n)
        worst = max(worst, float(max(np.abs(np.diff(F, axis=0)).max(), np.abs(np.diff(F, axis=1)).max())) / step)
    _assert(worst <= 1.001, "S13 field is 1-Lipschitz in space", f"{worst:.4f}")
    rows = cc.section_report(d, (0.0, 0.7), 120.0, stations=15)
    _assert(rows[0]["hot_pieces"] == 1 and rows[-1]["hot_pieces"] == 64, "S13 report: 1 channel -> 64",
            f"{rows[0]['hot_pieces']} -> {rows[-1]['hot_pieces']}")
    _assert(all(r["cold_pieces"] == 1 for r in rows), "S13 report: cold fluid one piece throughout")
    lean = max(r["lean"] for r in rows)
    ws = [r["thinnest_wall"] for r in rows if r["thinnest_wall"] > 0]
    wt = [r["thickest_wall"] for r in rows if r["thickest_wall"] > 0]
    _assert(lean <= 45.0 and min(ws) >= 0.5 and max(wt) <= 1.0, "S13 report: lean <= 45° at 120 mm, walls 0.5-1.0 mm",
            f"{lean:.1f}°, {min(ws):.2f}-{max(wt):.2f}")
    objs = [EvolvingSection(d, 120.0, band=b) for b in ((None, 0.0), (0.0, 0.7), (0.7, None))]
    rng = np.random.default_rng(4)
    pts = np.column_stack([rng.uniform(-R, R, 4000), rng.uniform(1, 119, 4000), rng.uniform(-R, R, 4000)])
    _assert(((_sdf(objs, pts) < 0).sum(axis=1)).max() <= 1, "S13 hot / wall / cold never overlap")
    for kw in (dict(levels=0), dict(levels=9), dict(s_start=0.9, s_end=0.5), dict(overlap=2.0)):
        try:
            DiscSplittingSection(**kw)
            _assert(False, f"S13 {kw} is refused")
        except ValueError:
            _assert(True, f"S13 {kw} is refused")


def _section_env(gen, s):
    key = ("env", id(gen))
    if key not in _KERNELS:
        @ti.kernel
        def run(s: ti.f32) -> ti.f32:
            return gen.envelope(s).x
        _KERNELS[key] = (run, gen)
    return _KERNELS[key][0](float(s))


def test_s12_chain():
    sp, mz = CHAIN.split, CHAIN.maze
    R = 0.5 * CHAIN.max_radius
    P, _, _ = _grid2(R, 260)
    # Budding stage == the splitting field.
    for s in (0.0, 0.2, 0.4):
        a, b = _section(CHAIN, P, s)[:, 0], _section(sp, P, s)[:, 0]
        _assert(np.abs(a - b).max() < 1e-5, f"S12 s={s}: budding stage is the SplittingSection",
                f"{np.abs(a - b).max():.1e}")
    # Maze stage: the maze in the bud's frame. A bud's cell is centred on a
    # channel centre c; the field there is the maze's, mirrored.
    g = 0.5
    s = CHAIN.maze_start + g * (1.0 - CHAIN.maze_start)
    cs = sp.centers_py(1.0)
    c = cs[np.argmax(cs[:, 0] + 2.0 * cs[:, 1])]
    h = CHAIN.cell_radius
    q, _, _ = _grid2(h * 0.98, 120)
    got = _section(CHAIN, q + c, s)[:, 0]
    mz_f = [_section(mz, q * np.array([sx, sz]), g)[:, 0] for sx in (1, -1) for sz in (1, -1)]
    err = min(float(np.abs(got - f).max()) for f in mz_f)
    _assert(err < 1e-4, "S12 maze stage: a bud's cell is the MazeSection (up to mirror)", f"{err:.1e}")
    # 1-Lipschitz in space across every seam, bounded rate in s.
    n = 700
    P2, X, Z = _grid2(CHAIN.max_radius, n)
    step = 2.0 * CHAIN.max_radius / n
    worst, rate = 0.0, 0.0
    for s in (0.3, 0.45, 0.6, 0.8, 1.0):
        F = _section(CHAIN, P2, s)[:, 0].reshape(n, n)
        worst = max(worst, float(max(np.abs(np.diff(F, axis=0)).max(), np.abs(np.diff(F, axis=1)).max())) / step)
    for s in (0.5, 0.6, 0.75, 0.9):
        a, b = _section(CHAIN, P2, s - 1e-3), _section(CHAIN, P2, s + 1e-3)
        rate = max(rate, float((np.abs(b[:, 0] - a[:, 0]) / 2e-3 / np.maximum(np.maximum(a[:, 2], b[:, 2]), 1e-9)).max()))
    _assert(worst <= 1.001, "S12 chain field is 1-Lipschitz in space (seams included)", f"{worst:.4f}")
    _assert(rate <= 1.05, "S12 chain field moves no faster than its |dF/ds| bound", f"{rate:.3f}")
    # Reports.
    rows = cc.section_report(CHAIN, (0.0, 0.7), 170.0, stations=15)
    _assert(rows[0]["hot_pieces"] == 1 and rows[-1]["hot_pieces"] == 8,
            "S12 chain: one channel in, one tree per bud out", f"{rows[0]['hot_pieces']} -> {rows[-1]['hot_pieces']}")
    _assert(all(r["cold_pieces"] == 1 for r in rows), "S12 chain: cold fluid one piece throughout",
            str([r["cold_pieces"] for r in rows]))
    lean = max(r["lean"] for r in rows)
    thin, thick = min(r["thinnest_wall"] for r in rows), max(r["thickest_wall"] for r in rows)
    _assert(lean <= 45.0, "S12 chain: walls lean <= 45° at 170 mm", f"{lean:.1f}°")
    _assert(thin >= 0.5 and thick <= 1.1, "S12 chain: walls 0.5-1.1 mm (0.7 nominal)", f"{thin:.2f}-{thick:.2f}")
    # Refusals.
    try:
        ChainSection(SplittingSection(levels=2, symmetric=True, s_end=0.4))
        _assert(False, "S12 a symmetric split is refused")
    except ValueError:
        _assert(True, "S12 a symmetric split is refused")
    try:
        ChainSection(SplittingSection(levels=2, s_end=0.6), maze_start=0.5)
        _assert(False, "S12 a maze starting before the budding ends is refused")
    except ValueError:
        _assert(True, "S12 a maze starting before the budding ends is refused")
    # As a solid: hot / wall / cold partition the envelope.
    objs = [EvolvingSection(CHAIN, 170.0, band=b) for b in ((None, 0.0), (0.0, 0.7), (0.7, None))]
    rng = np.random.default_rng(3)
    pts = np.column_stack([rng.uniform(-R, R, 4000), rng.uniform(1, 169, 4000), rng.uniform(-R, R, 4000)])
    d = _sdf(objs, pts)
    inside = (d < 0).sum(axis=1)
    _assert(inside.max() <= 1, "S12 chain parts never overlap")


# ---------------------------------------------------------------------------
# FingeringSection
# ---------------------------------------------------------------------------

LAB = cc.labyrinth_section()


def test_s4_finger_gradient():
    rng = np.random.default_rng(0)
    P = rng.uniform(-20.0, 20.0, (3000, 2))
    e = 1e-3
    for s in (0.2, 0.35, 0.5):
        base = _section(LAB, P, s)
        gx = (_section(LAB, P + [e, 0], s)[:, 0] - _section(LAB, P - [e, 0], s)[:, 0]) / (2 * e)
        gz = (_section(LAB, P + [0, e], s)[:, 0] - _section(LAB, P - [0, e], s)[:, 0]) / (2 * e)
        gs = (_section(LAB, P, s + e)[:, 0] - _section(LAB, P, s - e)[:, 0]) / (2 * e)
        rxy = base[:, 1] / np.hypot(gx, gz)
        big = np.abs(gs) > 1.0
        # Mid-way the section is static (nothing to compare along s).
        rs = base[big, 2] / np.abs(gs[big]) if big.any() else np.ones(1)
        _assert(np.quantile(np.abs(rxy - 1), 0.99) < 0.01 and np.quantile(np.abs(rs - 1), 0.99) < 0.02,
                f"S4 analytic gradient matches finite differences (s = {s})",
                f"xy p99 {np.quantile(np.abs(rxy - 1), 0.99):.3f}, s p99 {np.quantile(np.abs(rs - 1), 0.99):.3f}")


def test_s5_finger_ends_and_pieces():
    P, _, _ = _grid2(LAB.radius, 120)
    for s in (0.0, 1.0):
        f = _section(LAB, P, s)
        _assert(np.allclose(f[:, 0], P[:, 0], atol=1e-5) and np.allclose(f[:, 1], 1.0, atol=1e-5),
                f"S5 plain interface F = x at s = {s:g}")
    rows = cc.section_report(LAB, (-0.275, 0.275), 240.0, stations=11)
    bad = [(r["s"], r["hot_pieces"], r["cold_pieces"]) for r in rows if (r["hot_pieces"], r["cold_pieces"]) != (1, 1)]
    _assert(not bad, "S5 each fluid one piece at every station once a 0.55 mm wall is carved", str(bad))


# ---------------------------------------------------------------------------
# EvolvingSection / SectionStrip
# ---------------------------------------------------------------------------

BUD = cc.budding_section()
BUD_PARTS, BUD_BAND = cc.core_parts(BUD, 160.0, 0.7, 1.6, False, 0.0, twist=0.5)
LAB_PARTS, LAB_BAND = cc.core_parts(LAB, 240.0, 0.55, 1.6, True, 0.0)


def test_s6_distance_safety():
    h = 0.08
    cap = _BandMixin._NEAR_CAP
    for name, parts, depths in (("budding", BUD_PARTS, (40.0, 70.0, 100.0, 130.0)),
                                ("labyrinth", LAB_PARTS, (40.0, 75.0, 115.0, 150.0))):
        worst, eff = -1.0, []
        for y0 in depths:
            n = np.array([350, 75, 350])
            lo = np.array([-14.0, y0, -14.0])
            axes = [lo[i] + (np.arange(n[i]) + 0.5) * h for i in range(3)]
            P = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
            out = _sdf(parts, P)
            for j in range(3):
                est = out[:, j].reshape(n)
                solid = est < 0
                true = np.where(solid, -ndimage.distance_transform_edt(solid),
                                ndimage.distance_transform_edt(~solid)) * h
                m = np.zeros(tuple(n), bool)
                m[25:-25, 25:-25, 25:-25] = True     # EDT can't see past the box
                m &= np.abs(true) > 2 * h
                worst = max(worst, float((np.abs(est[m]) - np.abs(true[m])).max()))
                far = m & (np.abs(true) > 1.0)
                if far.any():
                    eff.append(float(np.median(est[far] / true[far])))
        _assert(worst <= cap + h, f"S6 {name}: no part's SDF overshoots by more than {cap} mm",
                f"worst overshoot {worst:.3f} mm")
        # The labyrinth's tightest vortices (about a sixth of the way up) bound the distance to ~1/8 of the true one
        # (renders slower there, never wrong: the overshoot check above holds).
        floor = 0.25 if name == "budding" else 0.1
        _assert(min(eff) > floor, f"S6 {name}: far from surfaces it steps at least {floor:g} of the way",
                f"median est/true per part/depth: {np.round(eff, 2).tolist()}")


def test_s7_partition():
    for name, parts in (("budding", BUD_PARTS), ("labyrinth", LAB_PARTS)):
        hot, wall, cold = parts
        lo, hi = np.array(wall.bounds_min), np.array(wall.bounds_max)
        P = lo + (hi - lo) * np.random.default_rng(1).random((150000, 3))
        o = _sdf(parts, P)
        tol = 0.02
        overlap = ((o < -tol).sum(axis=1) > 1).sum()
        _assert(overlap == 0, f"S7 {name}: hot, wall and cold never overlap", f"{overlap} points")
        # Inside the envelope (and clear of the skin), every point is a part.
        s = np.clip(P[:, 1] / wall.length, 0, 1)
        R = np.array([wall.section.envelope_py(v)[0] for v in s]) if hasattr(wall.section, "envelope_py") \
            else np.full(len(P), wall.section.radius)
        inside = (np.hypot(P[:, 0], P[:, 2]) < R - 0.1) & (P[:, 1] > 0.1) & (P[:, 1] < wall.length - 0.1)
        voids = (o[inside].min(axis=1) > tol).sum()
        _assert(voids == 0, f"S7 {name}: the parts fill the envelope", f"{voids} voids")


def test_s8_bounds():
    strip = SectionStrip(LAB, count=4, s_first=0.0, s_last=0.5, scale=0.5, band=LAB_BAND, skin=1.6,
                         center=ti.Vector([5.0, 1.0, -3.0]))
    for obj in BUD_PARTS + LAB_PARTS + [strip]:
        c = np.array([float(v) for v in obj.center])
        lo, hi = np.array(obj.bounds_min) + c, np.array(obj.bounds_max) + c
        P = lo - 8 + (hi - lo + 16) * np.random.default_rng(2).random((60000, 3))
        out = np.any((P < lo) | (P > hi), axis=1)
        d = _sdf([obj], P[out])[:, 0]
        _assert(d.min() > 0, f"S8 {obj.display_name} ({type(obj).__name__}) inside its bounds", f"min {d.min():.3f}")


def test_s9_strip_slices():
    strip = SectionStrip(LAB, count=5, s_first=0.1, s_last=0.5, scale=1.0, band=(-0.275, 0.275),
                         envelope=True, center=ti.Vector([0.0, 0.0, 0.0]))
    core = EvolvingSection(LAB, 240.0, band=(-0.275, 0.275))
    agree = []
    rng = np.random.default_rng(3)
    for i in range(5):
        s = strip.station(i)
        x0 = (i - 2) * strip.spacing
        xz = rng.uniform(-LAB.radius, LAB.radius, (20000, 2))
        a = _sdf([strip], np.column_stack([xz[:, 0] + x0, np.zeros(len(xz)), xz[:, 1]]))[:, 0]
        b = _sdf([core], np.column_stack([xz[:, 0], np.full(len(xz), s * 240.0), xz[:, 1]]))[:, 0]
        clear = (np.abs(a) > 0.05) & (np.abs(b) > 0.05)
        agree.append(float((np.sign(a[clear]) == np.sign(b[clear])).mean()))
    _assert(min(agree) > 0.999, "S9 each strip slice is the section at its station (inside/outside agree)",
            str(np.round(agree, 4).tolist()))


def test_s10_unbaked_face():
    try:
        EvolvingSection(LAB, 100.0, band=(-0.5, 0.5))
        _assert(False, "S10 a band face that isn't baked is refused")
    except ValueError as e:
        _assert("bake_levels" in str(e), "S10 a band face that isn't baked is refused, naming bake_levels", str(e))


# ---------------------------------------------------------------------------
# Example
# ---------------------------------------------------------------------------

def test_s11_reports():
    bud = cc.section_report(BUD, BUD_BAND, 160.0, 0.5, stations=11)
    lab = cc.section_report(LAB, LAB_BAND, 240.0, stations=11)
    _assert(all(r["cold_pieces"] == 1 for r in bud), "S11 budding: cold fluid one piece all the way",
            str([r["cold_pieces"] for r in bud]))
    _assert(bud[-1]["hot_pieces"] == 64 and bud[0]["hot_pieces"] == 1, "S11 budding: 1 channel in, 64 out",
            f"{bud[0]['hot_pieces']} -> {bud[-1]['hot_pieces']}")
    _assert(all((r["hot_pieces"], r["cold_pieces"]) == (1, 1) for r in lab),
            "S11 labyrinth: one piece per fluid at every station")
    for name, rows in (("budding", bud), ("labyrinth", lab)):
        lean = max(r["lean"] for r in rows)
        thin = min(r["thinnest_wall"] for r in rows)
        _assert(lean <= 45.0, f"S11 {name}: walls lean <= 45° from the axis (prints axis-up)", f"{lean:.1f}°")
        floor = 0.5 if name == "budding" else 0.35      # the labyrinth's 0.55 mm wall thins to ~0.4 in its tightest curls
        _assert(thin >= floor, f"S11 {name}: thinnest wall >= {floor} mm", f"{thin:.2f} mm")


if __name__ == "__main__":
    print("=" * 60)
    print("EvolvingSection / coral cores tests")
    print("=" * 60)
    test_s1_split_fold_exact()
    test_s2_split_endpoints()
    test_s3_split_envelope()
    test_s3b_split_arity()
    test_s3f_split_web_continuity()
    test_s3c_maze_exact()
    test_s3d_maze_report()
    test_s3e_maze_rules()
    test_s12_chain()
    test_s13_disc()
    test_s4_finger_gradient()
    test_s5_finger_ends_and_pieces()
    test_s6_distance_safety()
    test_s7_partition()
    test_s8_bounds()
    test_s9_strip_slices()
    test_s10_unbaked_face()
    test_s11_reports()
    print()
    if _failures:
        print(f"FAILED  {len(_failures)} test(s):")
        for f in _failures:
            print(f"  - {f}")
        sys.exit(1)
    print("All EvolvingSection tests passed.")
    sys.exit(0)
