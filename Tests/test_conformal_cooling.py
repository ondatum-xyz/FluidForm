#!/usr/bin/env python3
"""
test_conformal_cooling.py — the conformal-cooled mould core insert example
==========================================================================
Example (Examples/Advanced/example_conformal_cooling.py), on NumPy or WGSL
(no Taichi):

S1  Every part is a CustomSDF; NumPy and WGSL agree (1e-5 relative) for the
    finished insert and the part as printed; every part is positive outside
    its bounds
S2  The circuit: all the water is one connected volume from the inlet
    fitting to the outlet fitting; the spiral runs at d (crown up: d - KC r
    to d + r) under the core surface; at least MIN_WEB of steel between the
    water and every other void (bolt, dowel and ejector holes), and at least
    3.5 mm between the water and the plastic
S3  Fits (finished insert): water, steel and brass don't overlap; the
    fittings sit in the tapped ports and the dowels in their holes
S4  Interfaces: the holes that are machined later (G1/8 ports, M8 tapped
    holes, Ø8 dowel and Ø3 ejector holes) are printed undersize, with the
    finished sizes from the standard tables
S5  No support inside or out: no sampled face of the printed part overhangs
    more than 45 deg (bar the base, which is on the plate). Creases are lines,
    not area: S6 checks they still print
S6  No islands: every layer of the printed part stands on the layer below
    within a 45 deg step
S7  No sealed pockets: every void in the printed part reaches the outside;
    the steel between the spiral's loops is printable
S8  Against the machined H13 insert with two baffles (same water, same flow):
    at least 2x less surface temperature spread under the plastic, a hotter
    hottest spot on the machined one (on its fillet or walls, not over a
    baffle) and a shorter cycle on the printed one; turbulent flow in every
    bore (Dittus-Boelter applies) and a pressure drop a mould temperature
    controller supplies (under 3 bar); the docstring's table is what
    compare() prints.
    Why the core is solid: its interior, inside the spiral, is under 15 % of
    the melt, and left hollow it moves the hottest surface and the cycle by
    under 0.1
S9  The temperature map: both surfaces on one raster that spans each one's
    hottest and coolest point, written as a PNG
S10 The viewer's cut removes the +X/+Z quarter of every part, the render's
    the +Z half of every part it shows (steel, water and fittings, no tray);
    the moulding hangs clear above the core
S11 Every part's measured Lipschitz constant is no more than it declares

Run:
    python Tests/run_tests.py conformal_cooling
    python Tests/test_conformal_cooling.py
"""

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "Examples" / "Advanced"))

import numpy as np
from scipy import ndimage

import example_conformal_cooling as E
from fluidform.custom_sdf import CustomSDF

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


WGSL = _wgsl_available()
BACKEND = "wgsl" if WGSL else "numpy"
RNG = np.random.default_rng(7)

OBJS, S = E.build_insert()                                   # finished, cut away (the scene)
BODY, COOLANT, HARDWARE, MOULDING = OBJS
FIN, _ = E.build_insert(cutaway=False)                       # finished, whole
PRN, SP = E.build_insert(cutaway=False, machined=False)      # as printed, whole
PBODY = PRN[0]
REND, _ = E.render_objects()                                 # the render's: cut on the axis


def sdf(obj, pts):
    """The part's field: WGSL where there's an adapter (fast), NumPy otherwise."""
    pts = np.asarray(pts, np.float64).reshape(-1, 3)
    return np.concatenate([np.asarray(obj.evaluate(pts[i:i + 1_000_000], backend=BACKEND), np.float64)
                           for i in range(0, max(len(pts), 1), 1_000_000)])


def _bounds(o):
    return tuple(np.asarray(v, float) for v in o.sdf_bounds())


def _grad(f, P, h=1e-3):
    return np.stack([(f(P + h * e) - f(P - h * e)) / (2 * h) for e in np.eye(3)], 1)


def _project(f, P, steps=8):
    """Newton steps onto the zero set of f; returns the points that landed."""
    for _ in range(steps):
        g = _grad(f, P)
        P = P - f(P)[:, None] * g / np.maximum((g * g).sum(1, keepdims=True), 1e-6)
    return P[np.abs(f(P)) < 1e-3]


def _voxels(obj, h, lo=None, hi=None):
    lo0, hi0 = _bounds(obj)
    lo = lo0 if lo is None else np.asarray(lo, float)
    hi = hi0 if hi is None else np.asarray(hi, float)
    axes = [np.arange(lo[a] + 0.5 * h, hi[a], h) for a in range(3)]
    P = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    return sdf(obj, P).reshape(len(axes[0]), len(axes[1]), len(axes[2])), axes


H_VOX = 0.5 if WGSL else 1.0
_PRINTED_GRID = None


def printed_grid():
    """The printed body, voxelised once (S6 and S7)."""
    global _PRINTED_GRID
    if _PRINTED_GRID is None:
        _PRINTED_GRID = _voxels(PBODY, H_VOX)
    return _PRINTED_GRID


# ─────────────────────────────────────────────────────────────────────────────

def test_parity():
    print("\nS1  CustomSDF parts, NumPy = WGSL, bounds")
    for o in OBJS + [PBODY, REND[0]]:
        label = o.name + (" (as printed)" if o is PBODY else " (render's cut)" if o is REND[0] else "")
        _assert(isinstance(o, CustomSDF) and o.to_ir() is not None,
                f"{label}: a CustomSDF with an IR form")
        lo, hi = _bounds(o)
        ext = hi - lo
        pts = RNG.uniform(lo - 0.2 * ext, hi + 0.2 * ext, size=(20_000, 3))
        near = RNG.uniform(lo, hi, size=(100_000, 3))
        dn = o.evaluate(near, backend="numpy")
        pts = np.vstack([pts, near[np.argsort(np.abs(dn))[:20_000]]])
        if WGSL:
            a = o.evaluate(pts, backend="numpy")
            w = np.asarray(o.evaluate(pts, backend="wgsl"), float)
            tol = 1e-5 * np.maximum(1.0, np.abs(a)) + 4e-7 * np.abs(pts).max(axis=1)
            err = float(np.max(np.abs(a - w) / tol))
            _assert(err < 1.0, f"{label}: NumPy and WGSL agree", f"{err:.2f} of the f32 tolerance")
        out = pts[np.any((pts < lo - 0.01) | (pts > hi + 0.01), axis=1)]
        d = sdf(o, out)
        _assert(np.all(d > 0.0), f"{label}: positive outside its bounds", f"min {d.min():.4f}")
    if not WGSL:
        print("  [SKIP] no wgpu adapter: NumPy = WGSL skipped")


def _circuit_field(part, rad=None, ports=True):
    rad = part.r if rad is None else rad

    def f(P):
        x, y, z = P[:, 0], P[:, 1], P[:, 2]
        w = E._round_rect(x, z, part.a, part.b, part.rc)
        pr = part.profile(w, y)
        d = part.circuit(x, y, z, pr, rad, part.A + 1.0)
        if ports:
            d = np.minimum(d, np.minimum(part.port_hole(x, y, z, 0), part.port_hole(x, y, z, 1)))
        return d
    return f


def _other_voids(part):
    return lambda P: part.holes(P[:, 0], P[:, 1], P[:, 2])


def test_circuit():
    print("\nS2  The circuit")
    cool = FIN[1]
    lo, hi = _bounds(cool)
    h = 0.4 if WGSL else 0.7
    d, axes = _voxels(cool, h, lo, hi)
    lab, ncomp = ndimage.label(d < 0)
    probes = []
    for i in range(2):                    # the tails of the two fittings, 15 mm out of the faces
        x = (1 - 2 * i) * (S.A + 15.0)
        y = S.y_gal_in if i == 0 else S.y_gal_out
        idx = [int(np.argmin(np.abs(axes[a] - v))) for a, v in enumerate((x, y, 0.0))]
        probes.append(lab[tuple(idx)])
    _assert(ncomp == 1 and probes[0] == probes[1] != 0,
            "all the water is one volume, from the inlet fitting to the outlet fitting",
            f"{ncomp} component(s), fittings in {probes}")

    # The spiral's water, away from the straight bores, at the right depth.
    part = FIN[0]
    P = RNG.uniform([-S.a - 2.0, S.H - 6.0, -S.b - 2.0], [S.a + 2.0, S.Ht, S.b + 2.0], size=(1_500_000, 3))
    x, y, z = P[:, 0], P[:, 1], P[:, 2]
    w = E._round_rect(x, z, S.a, S.b, S.rc)
    pr = part.profile(w, y)
    sp = part.spiral(x, y, z, w, pr, S.r)
    seg = np.min([E._tds(x, y, z, a, b, S.r) for a, b in part.segments(S.A)], axis=0)
    wet = (sp < 0) & (seg > 1.0)
    depth = -pr[0][wet]
    _assert(wet.sum() > 1000 and depth.min() > S.d - E.KC * S.r - 0.05 and depth.max() < S.d + S.r + 0.05,
            f"the spiral runs {S.d - E.KC * S.r:.1f}..{S.d + S.r:.1f} mm under the core surface",
            f"{int(wet.sum())} points, depth {depth.min():.2f} .. {depth.max():.2f}")

    # Steel round the water: to every other void, and to the plastic.
    n_seed = 60_000 if WGSL else 25_000
    f = _circuit_field(part)
    seeds = []
    for a, b in part.segments(S.A):
        t = RNG.random((n_seed // 10, 1))
        seeds.append(np.asarray(a) + t * (np.asarray(b) - np.asarray(a)) + RNG.normal(size=(n_seed // 10, 3)) * S.r)
    Q = RNG.uniform([-S.a - 2.0, S.H - 6.0, -S.b - 2.0], [S.a + 2.0, S.Ht, S.b + 2.0], size=(4 * n_seed, 3))
    seeds.append(Q[np.abs(f(Q)) < 1.5])
    surf = _project(f, np.concatenate(seeds))
    surf = surf[np.abs(surf[:, 0]) < S.A - 0.5]                 # inside the block, not the port mouths
    web = _other_voids(part)(surf)
    _assert(web.min() >= E.MIN_WEB - 0.05, f"at least {E.MIN_WEB} mm of steel to every other void",
            f"least {web.min():.2f} mm over {len(surf)} points on the bores")
    xs, ys, zs = surf[:, 0], surf[:, 1], surf[:, 2]
    n = part.profile(E._round_rect(xs, zs, S.a, S.b, S.rc), ys)[0]
    top = ys > S.H + 0.5
    _assert(-n[top].max() >= 3.5, "at least 3.5 mm of steel between the water and the plastic",
            f"least {-n[top].max():.2f} mm")


def test_fits():
    print("\nS3  Fits (finished insert)")
    objs = FIN
    lo = np.min([_bounds(o)[0] for o in objs[:3]], axis=0)
    hi = np.max([_bounds(o)[1] for o in objs[:3]], axis=0)
    P = RNG.uniform(lo, hi, size=(1_000_000 if WGSL else 400_000, 3))
    d = [sdf(o, P) for o in objs[:3]]
    names = [o.name for o in objs[:3]]
    for i, j, tol in ((0, 1, 0.01), (2, 1, 0.01), (0, 2, 0.01)):
        both = (d[i] < -tol) & (d[j] < -tol)
        _assert(not both.any(), f"{names[i]} and {names[j]} stay apart", f"{int(both.sum())} points")
    # The fitting's shank fills the tapped port, the dowel its hole: brass everywhere just inside the hole.
    body, hw = objs[0], objs[2]
    th = RNG.random(2000) * 2 * math.pi
    u = RNG.uniform(-S.port_depth + 1.5, -0.5, 2000)
    pts = np.stack([S.A + u, S.y_gal_in + (S.tap_r - 0.3) * np.sin(th), (S.tap_r - 0.3) * np.cos(th)], 1)
    _assert((sdf(hw, pts) < 0).all() and (sdf(body, pts) > 0).all(), "the inlet fitting's shank is in the tapped port")
    yy = RNG.uniform(S.H - S.dowel_depth + 0.5, S.H - 0.5, 2000)
    pts = np.stack([(S.dowel_r - 0.3) * np.cos(th), yy, S.dowel_z + (S.dowel_r - 0.3) * np.sin(th)], 1)
    _assert((sdf(hw, pts) < 0).all() and (sdf(body, pts) > 0).all(), "the dowel is in its reamed hole")


def test_interfaces():
    print("\nS4  Interfaces: printed undersize, finished to the tables")
    fin, prn = FIN[0], PBODY
    # (label, finished radius, printed radius, a point at the mean radius)
    th = 0.3
    rows = [
        ("G1/8 port: Ø8.8 tap drill, printed Ø8.0", S.tap_r, SP.port_r,
         lambda r: (S.A - 0.6 * S.port_depth, S.y_gal_in - r, 0.0)),
        ("M8 tapped hole: Ø6.8 tap drill, printed Ø6.0", S.m8_r, SP.m8_r,
         lambda r: (S.bolt_x + r * math.cos(th), 5.0, S.bolt_z + r * math.sin(th))),
        ("Ø8 H7 dowel hole, printed Ø7.6", S.dowel_hole_r, SP.dowel_hole_r,
         lambda r: (r * math.cos(th), S.H - 4.0, S.dowel_z + r * math.sin(th))),
        ("Ø3 H7 ejector hole, printed Ø2.6", S.eject_r, SP.eject_r,
         lambda r: (S.eject_x + r * math.cos(th), 10.0, S.eject_z + r * math.sin(th))),
    ]
    for label, rf, rp, at in rows:
        p = np.array([at(0.5 * (rf + rp))])
        _assert(rp < rf and sdf(prn, p)[0] < 0 < sdf(fin, p)[0], label,
                f"machining stock {rf - rp:.2f} mm a side")
    _assert(abs(2 * S.tap_r - 8.8) < 1e-9 and abs(2 * S.m8_r - 6.8) < 1e-9 and abs(2 * S.dowel_hole_r - 8.0) < 1e-9
            and abs(2 * S.eject_r - 3.0) < 1e-9 and 2 * S.spot_r >= 14.0,
            "finished sizes: G1/8 tap drill 8.8, M8 tap drill 6.8, Ø8 and Ø3 H7, spot face for the G1/8 washer")
    cone = [[S.bolt_x, S.m8_depth + 0.5 * SP.m8_r, S.bolt_z],                 # in the cone, on the axis
            [S.bolt_x + 0.75 * SP.m8_r, S.m8_depth + 0.5 * SP.m8_r, S.bolt_z]]  # beside it: steel
    dc = sdf(prn, cone)
    _assert(dc[0] > 0 > dc[1], "the M8 holes end in a 90 deg cone, not a flat (unprintable) ceiling",
            f"{dc[0]:+.2f} / {dc[1]:+.2f}")


def test_overhang():
    print("\nS5  No support: face overhangs")
    f = lambda X: sdf(PBODY, X)
    lo, hi = _bounds(PBODY)
    n_pts = 150_000 if WGSL else 12_000
    seeds = [RNG.uniform(lo, hi, size=(n_pts, 3))]
    # Extra seeds where the ceilings are: round the circuit and the holes.
    cf = _circuit_field(PBODY)
    Q = RNG.uniform(lo, hi, size=(8 * n_pts, 3))
    seeds.append(Q[np.abs(cf(Q)) < 1.0][:n_pts])
    seeds.append(Q[np.abs(_other_voids(PBODY)(Q)) < 1.0][:n_pts])
    P = np.concatenate(seeds)
    P = P[np.abs(f(P)) < 3.0]
    surf = _project(f, P)
    surf = surf[surf[:, 1] > 0.3]                       # the base is on the plate
    g = _grad(f, surf)
    gm = np.linalg.norm(g, axis=1)
    face = gm > 0.97                                    # a crease averages two faces: |g| < 1
    nrm = g[face] / gm[face, None]
    limit = -math.cos(math.radians(E.OVERHANG))
    bad = nrm[:, 1] < limit - 0.01
    _assert(bad.mean() < 0.001, "no face of the printed part overhangs more than 45 deg",
            f"lowest n_y {nrm[:, 1].min():.3f} vs {limit:.3f}, {100 * bad.mean():.2f}% over, "
            f"{face.sum()} faces, {100 * (1 - face.mean()):.1f}% of samples on creases")


def _islands(solid):
    """Islands: parts of a layer that touch nothing in the layer below. The
    first layer with anything in it is on the plate."""
    islands, tips = 0, 0
    filled = np.nonzero(solid.any(axis=(0, 2)))[0]
    for j in range(int(filled[0]) + 1 if len(filled) else solid.shape[1], solid.shape[1]):
        lab, n = ndimage.label(solid[:, j, :])
        if n == 0:
            continue
        below = ndimage.binary_dilation(solid[:, j - 1, :], iterations=1)   # a 45 deg step at one voxel per layer
        held = set(np.unique(lab[below & (lab > 0)]).tolist())
        size = np.bincount(lab.ravel(), minlength=n + 1)
        for c in range(1, n + 1):
            if c not in held:
                if size[c] == 1:
                    tips += 1
                else:
                    islands += 1
    return islands, tips


def test_islands():
    print("\nS6  No islands")
    d, _ = printed_grid()
    islands, tips = _islands(d < 0)
    _assert(islands == 0, "every layer of the printed insert stands on the one below",
            f"{islands} islands, {tips} single-voxel tips at {H_VOX} mm voxels")


def test_pockets_and_walls():
    print("\nS7  No sealed pockets; printable walls")
    d, _ = printed_grid()
    void = d > 0
    lab, n = ndimage.label(void)
    outside = set(np.unique(np.concatenate([lab[0].ravel(), lab[-1].ravel(), lab[:, 0].ravel(), lab[:, -1].ravel(),
                                            lab[:, :, 0].ravel(), lab[:, :, -1].ravel()])).tolist())
    sealed = [c for c in range(1, n + 1) if c not in outside]
    size = np.bincount(lab.ravel(), minlength=n + 1)
    _assert(not sealed, "every void reaches the outside (no powder sealed in)",
            f"{len(sealed)} sealed pocket(s), {int(size[sealed].sum()) if sealed else 0} voxels")
    web = S.pitch - S.r - E.KC * S.r
    _assert(web >= E.MIN_WEB - 1e-9, f"at least {E.MIN_WEB} mm of steel between the spiral's loops (crown to bore)",
            f"{web:.2f} mm")


_CMP = None


def comparison():
    """compare(), run once (S8 and S9)."""
    global _CMP
    if _CMP is None:
        _CMP = E.print_report(E.compare())
    return _CMP


def _doc_table():
    """The docstring's table of printed against machined: {row: (printed, machined or None)}."""
    lines = E.__doc__.splitlines()
    i = next(k for k, ln in enumerate(lines) if ln.split() == ["printed", "machined"])
    rows = {}
    for ln in lines[i + 1:]:
        if not ln.strip():
            break
        label, vals = ln[:36].strip(), ln[36:].split()
        rows[label] = (float(vals[0]), None if vals[1] == "--" else float(vals[1]))
    return rows


def test_against_drilled():
    print("\nS8  Against the machined insert with two baffles")
    c = comparison()
    a, b, hy = c["conformal"], c["drilled"], c["hydraulics"]
    _assert(c["spread_ratio"] >= 2.0, "at least 2x less surface temperature spread under the plastic",
            f"{a['spread']:.1f} K vs {b['spread']:.1f} K, {c['spread_ratio']:.1f}x")
    _assert(a["spread_at_drilled_cycle"] < a["spread"], "and less still at the machined insert's (longer) cycle",
            f"{a['spread_at_drilled_cycle']:.1f} K")
    _assert(a["T_max"] < b["T_max"] - 10.0, "the hottest spot is at least 10 K cooler",
            f"{a['T_max']:.1f} C vs {b['T_max']:.1f} C")
    hx, hy_, hz = b["hottest_at"]
    w = float(E._round_rect(np.array(hx), np.array(hz), S.a, S.b, S.rc))
    off_wells = min(math.hypot(hx - E.WELL_X, hz), math.hypot(hx + E.WELL_X, hz)) - E.WELL_R
    _assert(w > S.wc - 0.5 and off_wells > 10.0,
            "the machined core's hottest spot is on its fillet or walls, away from both baffles",
            f"at ({hx:.1f}, {hy_:.1f}, {hz:.1f}), {off_wells:.1f} mm in plan from the nearest well")
    _assert(c["cycle_ratio"] > 1.2, "the cycle is shorter (cooling time set by the hottest spot)",
            f"{a['t_cycle']:.1f} s vs {b['t_cycle']:.1f} s, {c['cycle_ratio']:.2f}x")
    _assert(min(hy["re_conformal"], hy["re_well"], hy["re_drill"]) > 1e4,
            "turbulent in every bore (Dittus-Boelter holds)",
            f"Re {hy['re_conformal']:.0f} / {hy['re_well']:.0f} / {hy['re_drill']:.0f}")
    _assert(hy["dp_conformal_bar"] < 3.0, "pressure drop under 3 bar at 4 L/min",
            f"{hy['dp_conformal_bar']:.2f} bar over {hy['spiral_m']:.2f} m of spiral")
    # The docstring's table, against what compare() gives.
    got = {"hottest surface (C)": (a["T_max"], b["T_max"], 0.05), "coolest surface (C)": (a["T_min"], b["T_min"], 0.05),
           "spread, max - min (K)": (a["spread"], b["spread"], 0.05),
           "cooling time (s)": (a["t_cool"], b["t_cool"], 0.05), "cycle time (s)": (a["t_cycle"], b["t_cycle"], 0.05),
           "pressure drop (bar)": (hy["dp_conformal_bar"], None, 0.005),
           "mass (kg)": (c["mass_printed_kg"], c["mass_drilled_kg"], 0.005)}
    doc = _doc_table()
    bad = [k for k, (p, m, tol) in got.items()
           if k not in doc or abs(doc[k][0] - p) > tol + 1e-9 or (m is not None and abs(doc[k][1] - m) > tol + 1e-9)]
    _assert(not bad and len(doc) == len(got), "the docstring's table is what compare() gives, to its rounding",
            f"off: {bad}" if bad else f"{len(doc)} rows")
    head = E.__doc__.split("Why the core is solid")[0]
    _assert(f"{c['spread_ratio']:.1f}x more evenly" in head and f"{c['cycle_ratio']:.2f}x shorter" in head,
            "and so are its ratios", f"{c['spread_ratio']:.1f}x, {c['cycle_ratio']:.2f}x")
    i = c["interior"]
    _assert(i["share"] < 0.15, "the core's interior, inside the spiral, is under 15 % of the melt",
            f"{i['cm3']:.0f} of {c['printed_cm3']:.0f} cm^3, {i['melt_h']:.1f} of {c['melt_h']:.0f} h")
    _assert(abs(i["T_max_hollow"] - a["T_max"]) < 0.1 and abs(i["t_cycle_hollow"] - a["t_cycle"]) < 0.1,
            "left hollow, it moves the hottest surface and the cycle by under 0.1 (a lattice buys no cooling)",
            f"hottest {i['T_max_hollow']:.2f} C vs {a['T_max']:.2f} C, "
            f"cycle {i['t_cycle_hollow']:.2f} s vs {a['t_cycle']:.2f} s")
    why = E.__doc__.split("Why the core is solid")[1].split("Interfaces")[0]
    _assert(f"{i['cm3']:.0f} cm^3, {100 * i['share']:.0f} % of the melt" in " ".join(why.split())
            and f"{i['melt_h']:.1f} of {c['melt_h']:.0f} h" in why,
            "the docstring's interior numbers are compare()'s")


def test_map():
    print("\nS9  The temperature map")
    import tempfile
    from PIL import Image
    c = comparison()
    grids, (gx, gz), levels = E.surface_maps(c)
    for k in ("conformal", "drilled"):
        g = grids[k]
        _assert(abs(np.nanmax(g) - c[k]["T_max"]) < 0.05 and abs(np.nanmin(g) - c[k]["T_min"]) < 0.05,
                f"{k}: the map spans the surface's hottest and coolest point",
                f"{np.nanmin(g):.1f} .. {np.nanmax(g):.1f} C")
        cover = np.isfinite(g).sum() * E.MAP_PX ** 2 / 100.0
        _assert(cover > 0.9 * c["contact_cm2"], f"{k}: the map covers the moulding surface",
                f"{cover:.0f} cm^2 of {c['contact_cm2']:.0f} cm^2 (folding the walls out stretches them)")
    _assert(levels[0] < levels[1], "the top's edge lies inside the parting line")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "map.png"
        E.write_map(c, str(path))
        im = Image.open(path)
        _assert(im.size[0] > 2 * im.size[1] > 600, "written as a PNG, the two surfaces side by side",
                f"{im.size[0]} x {im.size[1]}")


def test_cuts_and_moulding():
    print("\nS10 Cuts and moulding")
    for o in OBJS:
        lo, hi = _bounds(o)
        P = RNG.uniform(np.maximum(lo, 0.05), hi, size=(100_000, 3))
        P[:, 1] = RNG.uniform(lo[1], hi[1], size=len(P))
        _assert(np.all(sdf(o, P) > 0.0), f"{o.name}: the +X/+Z quarter is cut away")
    _assert([o.name for o in REND] == ["Core insert", "Coolant", "Fittings & dowels"],
            "the render shows the steel, the water and the fittings (no tray)")
    for o in REND:
        lo, hi = _bounds(o)
        P = RNG.uniform(lo, hi, size=(100_000, 3))
        P[:, 2] = RNG.uniform(0.05, hi[2], size=len(P))
        Q = P.copy()
        Q[:, 2] *= -1.0
        _assert(np.all(sdf(o, P) > 0.0) and np.any(sdf(o, Q) < 0.0), f"{o.name}: the render cuts the +Z half off")
    _assert(REND[0].material.alpha < 0.5 and REND[1].material.alpha < 1.0,
            "the render's steel is see-through, and so is its water")
    lo, hi = _bounds(MOULDING)
    _assert(lo[1] > S.Ht + 1.0, "the moulding hangs clear above the core", f"its bottom {lo[1]:.2f}, core top {S.Ht:.2f}")
    top = sdf(MOULDING, [(-0.5 * S.a, S.Ht + S.lift + 0.5 * S.t, -1.0)])[0]
    _assert(top < 0.0, "the moulding's roof is t thick over the core top", f"{top:+.4f}")


def test_lipschitz():
    print("\nS11 Lipschitz")
    n = 600_000 if WGSL else 100_000
    for o in FIN + [PBODY]:
        label = o.name + (" (as printed)" if o is PBODY else "")
        lo, hi = _bounds(o)
        P = [RNG.uniform(lo - 3.0, hi + 3.0, (n, 3)),
             RNG.uniform([0.0, 0.0, -3.0], [S.a + 3.0, S.Ht + 3.0, 3.0], (n // 2, 3)),      # the spiral's seam
             RNG.uniform([-4.0, 0.0, -4.0], [4.0, S.Ht + 10.0, 4.0], (n // 4, 3))]          # the axis
        Q = RNG.uniform([-S.a - 1.0, S.yc - 3.0, -S.b - 1.0], [S.a + 1.0, S.Ht + 1.0, S.b + 1.0], (4 * n, 3))
        w = E._round_rect(Q[:, 0], Q[:, 2], S.a, S.b, S.rc)
        nn = BODY.profile(w, Q[:, 1])[0]
        P.append(Q[(nn > -12.0) & (nn < -4.0) & (w > S.wc - 1.0)])                          # inside the fillet
        P = np.concatenate(P)
        D = RNG.normal(size=P.shape)
        D /= np.linalg.norm(D, axis=1)[:, None]
        h = 0.02
        r = np.abs(sdf(o, P + h * D) - sdf(o, P)) / h
        _assert(r.max() <= o.LIPSCHITZ, f"{label}: |grad| <= {o.LIPSCHITZ}", f"max {r.max():.3f} over {len(P)} pairs")


if __name__ == "__main__":
    for t in (test_parity, test_circuit, test_fits, test_interfaces, test_overhang, test_islands,
              test_pockets_and_walls, test_against_drilled, test_map, test_cuts_and_moulding, test_lipschitz):
        t()
    print()
    if _failures:
        print(f"{len(_failures)} failure(s)")
        sys.exit(1)
    print("all passed")
