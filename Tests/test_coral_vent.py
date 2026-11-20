#!/usr/bin/env python3
"""
test_coral_vent.py — TransitionSection and the coral vent example
=================================================================
TransitionSection (fluidform/evolving_section.py)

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
    every station; walls 0.6-0.9 mm; walls lean <= 40° at the example's length (170 mm)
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

The hot inlet manifold (VentPart: a pipe through the +x side of the housing
turning up into the trunk), on the voxelised part:

V10 Prints as it stands, layer by layer: every solid voxel (wall, skin, round
    flange) lies within the self-supporting angle of solid in the layer
    below. Covers the manifold roof and floor, the collar and the cone at
    the trunk's foot; checks itself by planting a flat slab. (Up to the top
    frame: its flat underside is a known overhang, outside this issue)
V11 Hot is one piece from the side port to all 64 outlets; cold is one
    piece from the round inlet to the rectangular outlet; the two never
    touch (a wall lies between); no closed cells (26-connected air pockets
    with no way out, such as a void planted in the grid to check the check)
V12 The manifold's facts: the bottom face is cold only, the port opens on
    the +x side past the skin, the pipe crosses the cold annulus without
    blocking more than 20% of it, and the vent stands on the bed
V13 Every part is a CustomSDF with no Native (Taichi) part; NumPy and WGSL
    agree

V1-V4 read the section generator through Taichi kernels; the example's
parts (V5-V13) are evaluated without Taichi, on WGSL when there is a GPU,
else NumPy (V10/V11 voxelise the whole vent and are skipped on NumPy).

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
from scipy.optimize import linear_sum_assignment

from fluidform.evolving_section import (DiscSplittingSection, EvolvingSection, SectionStrip, SplittingSection,
                                       TransitionSection)
import example_coral_cores as cc
import example_coral_vent as vent
from fluidform.custom_sdf import CustomSDF
from fluidform.ir import nodes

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
    return np.stack([np.asarray(o.evaluate(pts, backend=BACKEND), np.float32) for o in objs], axis=1)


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
    err = max(float(np.abs(_section(t, P, s)[:, :1] - _section(t.disc, P, s)[:, :1]).max()) for s in (0.1, 0.3, 0.5, 0.65))
    _assert(err < 1e-5, "V1 up to morph_start the field is the disc section's", f"{err:.1e}")
    # Move stage: exact distance to the moved circles.
    worst = 0.0
    for s in (0.72, 0.85, 0.95, 1.0):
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
    _assert(lean <= 40.0, "V5 report: walls lean <= 40° from the axis at 170 mm", f"{lean:.1f}°")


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


# ── The manifold, on a voxel grid ────────────────────────────────────────────

import math

def _vent_voxels(n, lo, h):
    """1 printed (wall, skin, flanges), 2 hot fluid, 3 cold fluid, 0 air, at voxel centres."""
    xs, ys, zs = (lo[a] + (np.arange(n[a]) + 0.5) * h for a in range(3))
    X, Z = np.meshgrid(xs, zs, indexing="ij")
    g = np.zeros(n, np.uint8)
    step = max(1, 3_000_000 // (n[0] * n[2]))
    for j0 in range(0, n[1], step):
        yy = ys[j0:j0 + step]
        P = np.column_stack([np.tile(X.ravel(), len(yy)), np.repeat(yy, X.size), np.tile(Z.ravel(), len(yy))])
        v = np.zeros(len(P), np.uint8)
        for code, objs in ((3, [OBJS[2]]), (2, [OBJS[0]]), (1, [OBJS[1], OBJS[3], OBJS[4]])):
            for o in objs:      # later codes win: printed over hot over cold, as before
                v[_sdf([o], P)[:, 0] < 0.0] = code
        g[:, j0:j0 + step, :] = v.reshape(len(yy), n[0], n[2]).transpose(1, 0, 2)
    return g


_VOX = {}


def _vent_grid(h=0.3):
    """Voxels of the whole vent, padded by 2 mm (air) on every side, bed
    plane a fraction of a voxel under the first layer's centres."""
    if h not in _VOX:
        R = SECTION.max_radius + vent.SKIN + vent.FLANGE_W + 2.0
        xmax = max(R, float(OBJS[1].bounds_max[0]) + 2.0)
        lo = np.array([-R, -2.0 - 0.27 * h, -R])
        hi = np.array([xmax, vent.LENGTH + 2.0, R])
        n = np.ceil((hi - lo) / h).astype(int)
        _VOX[h] = (_vent_voxels(n, lo, h), lo)
    return _VOX[h]


def _unsupported(solid, h, k=4, angle=50.0):
    """Voxels of `solid` (bool grid, axis 1 up) farther than the
    self-supporting angle allows from solid k layers below. Layers k apart
    keep the allowance above a voxel so faces right at the angle don't alias."""
    from scipy import ndimage
    allow = k * h / math.tan(math.radians(angle)) + 0.75 * h
    bad = []
    for j in range(k, solid.shape[1]):
        cur = solid[:, j, :]
        if cur.any():
            dist = ndimage.distance_transform_edt(~solid[:, j - k, :]) * h
            bad += [(i, j, kk) for i, kk in zip(*np.nonzero(cur & (dist > allow)))]
    return bad


def test_v10_prints_as_it_stands():
    if BACKEND != "wgsl":
        print("  SKIP  V10 voxelising the whole vent needs the GPU (WGSL)")
        return
    try:
        import scipy  # noqa: F401
    except ImportError:
        print("  SKIP  V10 layer printability (scipy not installed)")
        return
    h = 0.3
    g, lo = _vent_grid(h)
    j_top = int((vent.LENGTH - vent.FLANGE_T - 1.0 - lo[1]) / h)      # below the top frame
    solid = (g == 1)[:, :j_top, :].copy()
    solid[:, lo[1] + (np.arange(solid.shape[1]) + 0.5) * h < 0.0, :] = True      # the bed: everything below y = 0
    bad = _unsupported(solid, h)
    where = [tuple(np.round(lo + (np.array(b) + 0.5) * h, 1)) for b in bad[:3]]
    _assert(not bad, "V10 every layer supported within 50° of the one below (manifold, collar, trunk foot included)",
            f"{len(bad)} unsupported voxels, e.g. {where}")
    # The manifold alone, at a tighter angle: nothing in it should be near the limit.
    zone = solid[:, :int((vent.ZONE_TOP - lo[1]) / h), :]
    bad45 = _unsupported(zone, h, angle=48.0)
    _assert(not bad45, "V10 the manifold zone holds at 48° too (margin over the 45° house angle)", f"{len(bad45)} voxels")
    # Self-check: a flat slab hanging out from the skin, in the manifold zone, must be caught.
    planted = solid.copy()
    j0 = int(12.0 / h)
    i0 = int((-8.0 - lo[0]) / h)
    k0 = int((-8.0 - lo[2]) / h)
    ib = int((vent.SKIN + SECTION.R_disc + 4.0 - lo[0]) / h)
    planted[ib:ib + 40, j0:j0 + 3, k0:k0 + 40] = True
    _assert(len(_unsupported(planted, h)) > 200, "V10 the check catches a planted flat overhang")


def test_v11_connectivity_and_cells():
    if BACKEND != "wgsl":
        print("  SKIP  V11 voxelising the whole vent needs the GPU (WGSL)")
        return
    try:
        from scipy import ndimage
    except ImportError:
        print("  SKIP  V11 connectivity (scipy not installed)")
        return
    h = 0.3
    g, lo = _vent_grid(h)
    st = np.ones((3, 3, 3))

    def idx(x, y, z):
        return (int((x - lo[0]) / h), int((y - lo[1]) / h), int((z - lo[2]) / h))

    hot, _ = ndimage.label(g == 2, structure=st)
    cold, _ = ndimage.label(g == 3, structure=st)
    port = idx(SECTION.R_disc + vent.SKIN + vent.COLLAR_LEN - 1.0, vent.PORT_Y, 0.0)
    inlet = idx(-0.5 * SECTION.R_disc, 0.5, 0.5 * SECTION.R_disc)
    h_id, c_id = hot[port], cold[inlet]
    _assert(h_id > 0, "V11 the side port opens into hot fluid", f"label {h_id} at {port}")
    ys = vent.LENGTH - vent.FLANGE_T - 1.5
    outlets = SECTION.centers_py(1.0)
    got = sum(1 for cx, cz in outlets if hot[idx(cx, ys, cz)] == h_id)
    _assert(got == 64 and len(outlets) == 64, "V11 hot: one piece from the side port to all 64 outlets", f"{got} of {len(outlets)}")
    _assert(hot.max() == 1, "V11 hot is a single connected piece", f"{hot.max()} pieces")
    _assert(c_id > 0 and cold.max() == 1, "V11 cold is a single piece from the round inlet", f"{cold.max()} pieces")
    top = np.argwhere(cold[:, int((ys - lo[1]) / h), :] == c_id)
    _assert(len(top) > 0, "V11 cold reaches the rectangular outlet")
    # Face-neighbours only: a 0.6 mm wall is thinner than two voxels' diagonal at 0.3 mm.
    touch = ndimage.binary_dilation(g == 2, structure=ndimage.generate_binary_structure(3, 1)) & (g == 3)
    # In the manifold zone and its seam with the section: the section's own walls are V5's business
    # (its 1st-percentile wall is 0.6 mm, which a 0.3 mm grid can straddle at a crotch's tip).
    touch[:, int((vent.ZONE_TOP + 3.0 - lo[1]) / h):, :] = False
    _assert(not touch.any(), "V11 hot and cold never touch in the manifold (a wall lies between)", f"{int(touch.sum())} voxels")
    # No closed cells: air that isn't hot or cold fluid and isn't the outside.
    air = (g != 1)
    lab, n = ndimage.label(air, structure=st)
    outside = lab[0, 0, 0]
    closed = [i for i in range(1, n + 1) if i != outside and (lab == i).sum() > 3]
    _assert(not closed, "V11 no closed cells: every pocket of air is open to a port", f"{len(closed)} pockets")
    planted = (g != 1).copy()
    planted[int(planted.shape[0] / 2) - 6: int(planted.shape[0] / 2) + 6, 20:32, 40:52] = False   # plant a sealed void
    sealed = planted.copy()
    sealed[int(planted.shape[0] / 2) - 5: int(planted.shape[0] / 2) + 5, 21:31, 41:51] = True     # air inside a wall
    lab2, n2 = ndimage.label(sealed, structure=st)
    inner = [i for i in range(1, n2 + 1) if i != lab2[0, 0, 0] and (lab2 == i).sum() > 3]
    _assert(len(inner) >= 1, "V11 the cell check catches a planted sealed pocket")


def test_v12_manifold_facts():
    hot, wall, cold = OBJS[:3]
    # Bottom face cold-only: a ring of points at y = 0.3, from the axis out to the skin.
    pts = [(r * math.cos(a), 0.3, r * math.sin(a)) for r in np.linspace(0.0, SECTION.R_disc - 0.5, 12)
           for a in np.linspace(0, 2 * math.pi, 24, endpoint=False)]
    d = _sdf([hot, cold], pts)
    ribbed = np.array([abs(p[2]) < 0.5 * vent.RIB_W + 0.05 and p[0] > -0.05 for p in pts])   # the web stands on the bed there
    _assert((d[:, 0] > 0).all() and (d[ribbed == False, 1] < 0).all(),
            "V12 the bottom face is cold fluid only (no hot inlet), bar the web under the pipe")
    # The port: on the +x side, hot bore open past the skin, collar around it.
    y = vent.PORT_Y
    xo = SECTION.R_disc + vent.SKIN + 3.0
    d = _sdf([hot, wall], [(xo, y, 0.0), (xo, y + vent.COLLAR_R - 0.3, 0.0)])
    _assert(d[0, 0] < 0 and d[1, 1] < 0, "V12 the hot bore runs out through the skin, inside a collar", str(d.round(2).tolist()))
    # Blockage: the share of the round inlet's area the hot pipe and its wall take, worst over height.
    h = 0.25
    xs = np.arange(-SECTION.R_disc, SECTION.R_disc, h) + 0.5 * h
    X, Z = np.meshgrid(xs, xs)
    inside = np.hypot(X, Z) < SECTION.R_disc - 0.5
    worst = 0.0
    for y in np.linspace(0.5, vent.ZONE_TOP, 30):
        P = np.column_stack([X[inside], np.full(inside.sum(), y), Z[inside]])
        free = (_sdf([cold], P)[:, 0] < 0).mean()
        worst = max(worst, 1.0 - free)
    _assert(worst < 0.20, "V12 the manifold blocks under 20% of the cold annulus at any height", f"{worst * 100:.1f}%")
    # The round flange is whole: no manifold wall in it, nor under the boss.
    rng = np.random.default_rng(3)
    skin_r = SECTION.R_disc + vent.SKIN
    P = np.column_stack([rng.uniform(skin_r + 0.1, skin_r + vent.FLANGE_W - 0.1, 4000), rng.uniform(0.05, vent.FLANGE_T - 0.05, 4000),
                         rng.uniform(-9.0, 9.0, 4000)])
    inside_ring = ~(np.abs(P[:, 2]) < 0.5 * vent.RIB_W + 0.05)       # all but the web's footprint
    d = _sdf([wall, OBJS[3]], P[inside_ring])
    _assert((d[:, 0] > 0).all() and (d[:, 1] < 0).sum() > 0.9 * len(d),
            "V12 the round flange is whole at the port: no manifold wall cuts into it")
    above = np.column_stack([rng.uniform(skin_r + 0.1, skin_r + vent.COLLAR_LEN, 2000),
                             rng.uniform(vent.FLANGE_T + 0.05, vent.COLLAR_FLOOR - 0.05, 2000), rng.uniform(1.0, 8.0, 2000)])
    _assert((_sdf([wall], above)[:, 0] > 0).all(), "V12 the boss floats above the flange (a clear gap under its ridge, apart from the web)")
    _assert(abs(float(wall.bounds_min[1])) < 1.0 and abs(float(OBJS[3].bounds_min[1])) <= 1.0,
            "V12 stands on the bed (y = 0)")


def test_v13_custom_sdf():
    rng = np.random.default_rng(13)
    for o in OBJS:
        _assert(isinstance(o, CustomSDF) and not any(isinstance(nd, nodes.Native) for nd in nodes.walk(o.to_ir())),
                f"V13 {o.name}: a CustomSDF, no Native part")
        if BACKEND == "wgsl":
            lo, hi = np.array(o.bounds_min), np.array(o.bounds_max)
            P = rng.uniform(lo - 2.0, hi + 2.0, size=(40000, 3))
            a = o.evaluate(P, backend="numpy")
            w = np.asarray(o.evaluate(P, backend="wgsl"), float)
            tol = 1e-5 * np.maximum(1.0, np.abs(a)) + 4e-7 * np.abs(P).max(axis=1)
            err = float(np.max(np.abs(a - w) / tol))
            _assert(err < 1.0, f"V13 {o.name}: NumPy and WGSL agree", f"{err:.2f} of the f32 tolerance")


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
    test_v10_prints_as_it_stands()
    test_v11_connectivity_and_cells()
    test_v12_manifold_facts()
    test_v13_custom_sdf()
    print()
    if _failures:
        print(f"FAILED  {len(_failures)} test(s):")
        for f in _failures:
            print(f"  - {f}")
        sys.exit(1)
    print("All coral vent tests passed.")
    sys.exit(0)
