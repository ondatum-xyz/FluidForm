#!/usr/bin/env python3
"""
test_heat_exchanger.py — the gyroid counterflow heat exchanger example
======================================================================
Example (Examples/Advanced/example_heat_exchanger.py), built uncut, the way
it prints, with its closed cells sealed:

S1  The WGSL and NumPy formulas agree (5e-5, no sign flips), every part
S2  No two parts overlap (hot, cold, wall, housing)
S3  The fluids are sealed from each other: no hot voxel of the closed-cell
    scan touches a cold one, even diagonally
S4  The gyroid wall is at least MIN_WALL thick everywhere in the core,
    measured along the field's gradient from one fluid's face to the other's
S5  Each port opens into its own circuit: along each port's axis, from past
    its face to where it meets the lattice, its own fluid is continuous and
    nothing else is there
S6  An independent count of the voids (from the housing and the wall alone,
    in a box cut inside the port faces, 26-connected, as the builder's seal
    scan): exactly three big ones, hot, cold
    and the air round the part; each circuit joins its two ports; no other
    void bigger than a speck (trapped powder, dead volume). A void planted in
    the housing is found (the check can fail)
S7  The housing prints without support: no face of it, inside or out,
    overhangs more than 45 deg (the bed, creases where two faces meet, and
    the faces the lattice stands against, held by its sheets, excepted: S8
    and S9 check those still print). Two named exceptions, bounded: the
    vertical cold threads' downward flanks are the Whitworth form's 27.5 deg
    (under a millimetre of overhang a turn), and the hot threads' round
    land at the face is an arch (S8 bounds its span)
S8  Every overhang the layer scan finds (the gyroid's saddles, plate edges)
    reaches its support within MAX_SPAN (half a cell)
S9  No islands: every layer stands on the one below (within a 45 deg step);
    a tip of up to MAX_TIP voxels is counted but allowed (the printer
    bridges under a millimetre)
S10 Against the shell-and-tube baseline: at least 2x the UA per kilogram at
    equal pumping power, and still at least 2x with the gyroid's heat
    transfer halved and its pressure drop doubled
S11 Every part's field is Lipschitz 1, so the tracer can't tunnel
S12 The interfaces: printed right-hand ISO 228-1 threads of the right
    pitch and form, the full thread depth, with no fluid in them (the
    fluids stop inside the minor dia); the hot threads' crowns stop short of
    the face; flat spot faces with machining stock; counterbored
    bolt holes through the plate with a clear column above; a flat bed with
    nothing below it
S13 Every part is positive outside the bounds it reports

Run:
    python Tests/run_tests.py heat_exchanger
    python Tests/test_heat_exchanger.py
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
from scipy import ndimage

import example_heat_exchanger as hx

PASS = "\033[32mPASS\033[0m"
FAIL = "\033[31mFAIL\033[0m"
_failures: list[str] = []

MIN_WALL = 0.4      # mm: the printable minimum wall (AlSi10Mg, 0.4 mm beam)
H_SCAN = 0.25       # mm: the layer scan's voxel (and the void count's)
MAX_TIP = 2         # voxels: a layer patch this small may start in the air
OVERHANG = 45.0     # deg from horizontal


def _assert(cond: bool, name: str, detail: str = "") -> None:
    if cond:
        print(f"  {PASS}  {name}" + (f"  ({detail})" if detail else ""))
    else:
        msg = f"{name}" + (f": {detail}" if detail else "")
        print(f"  {FAIL}  {msg}")
        _failures.append(msg)


D = hx.design()
OBJS = hx.build_heat_exchanger_objects(cutaway=False, seal_closed_cells=True)
HOT, COLD, HOUSING, WALL = OBJS
PARTS = dict(hot=HOT, cold=COLD, housing=HOUSING, wall=WALL)
WGSL = hx._backend() == "wgsl"
RNG = np.random.default_rng(11)
LO, HI = map(np.asarray, HOUSING.sdf_bounds())
_GRID = {}


def _world(p):
    return np.asarray(p, np.float64) + np.array([0.0, D.y0, 0.0])


def _grid():
    """Housing and wall over the whole part at H_SCAN, the solid (housing
    grown 0.03 mm, wall 0.05 field units, so nothing slips between voxels)."""
    if not _GRID:
        h = H_SCAN
        lo = LO - h
        n = np.ceil((HI - LO + 2 * h) / h).astype(int)
        house = hx.sample_grid(HOUSING, lo, n, h) <= 0.03
        solid = house | (hx.sample_grid(WALL, lo, n, h) <= 0.05 * D.inv_lip)
        _GRID.update(lo=lo, n=n, h=h, house=house, solid=solid)
    return _GRID


def _idx(g, p):
    return tuple(np.floor((np.asarray(p) - g["lo"]) / g["h"]).astype(int))


def _grad(f, Q, e=1e-3):
    return np.stack([(f(Q + e * u) - f(Q - e * u)) / (2 * e) for u in np.eye(3)], 1)


def _field_params():
    return hx._Params(HOT._names, list(HOT.sdf_params()))


def test_parity():
    print("\nS1  WGSL vs NumPy")
    if not WGSL:
        print("  (no wgpu adapter: skipped)")
        return
    for name, obj in PARTS.items():
        b0, b1 = map(np.asarray, obj.sdf_bounds())
        P = b0 - 2.0 + RNG.random((200_000, 3)) * (b1 - b0 + 4.0)
        a = obj.local(P)
        b = np.asarray(obj.evaluate(_world(P), backend="wgsl"), np.float64)
        err = np.abs(a - b)
        flips = int(((a < 0) != (b < 0))[np.abs(a) > 1e-4].sum())
        _assert(err.max() < 5e-5 and flips == 0, f"{name}: formulas agree",
                f"max |diff| {err.max():.1e}, {flips} sign flips")


def test_overlap():
    print("\nS2  No overlaps")
    P = LO + RNG.random((1_000_000, 3)) * (HI - LO)
    # denser round the ports and the cold headers, where the zones meet
    for sx in (1.0, -1.0):
        P = np.vstack([P, np.c_[sx * (D.half_len + RNG.random(200_000) * (D.collar_end - D.half_len)),
                                RNG.normal(0, D.hot_r, (200_000, 2))]])
        c = np.array([sx * D.xp, 0.0, sx * D.cold_z])
        P = np.vstack([P, c + np.c_[RNG.normal(0, D.cold_r, 200_000), RNG.random(200_000) * D.boss_end,
                                    RNG.normal(0, D.cold_r, 200_000)]])
    f = {k: (o.local(P) if not WGSL else np.asarray(o.evaluate(_world(P), backend="wgsl"), np.float64))
         for k, o in PARTS.items()}
    names = list(f)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            both = int(((f[a] < -0.005) & (f[b] < -0.005)).sum())
            _assert(both == 0, f"{a} and {b} never overlap", f"{both} of {len(P)} points in both")


def test_sealed():
    print("\nS3  Hot and cold sealed from each other")
    h = 0.2
    lo = np.array([-(D.half_len + 1.0), -(D.reach + 1.0), -(D.reach + 1.0)])
    n = np.ceil(-2.0 * lo / h).astype(int)
    scan = hx.HeatExchangerPart(hx._SCAN, D, HOT.plugs)
    code = np.rint(hx.sample_grid(scan, lo, n, h)).astype(np.uint8) & 3
    touch = int((ndimage.binary_dilation(code == 1, np.ones((3, 3, 3), bool)) & (code == 2)).sum())
    _assert(touch == 0, "no hot voxel touches a cold one (26-neighbours, 0.2 mm)",
            f"{touch} cold voxels next to hot; {int((code == 1).sum())} hot, {int((code == 2).sum())} cold")


def test_wall_thickness():
    print("\nS4  Wall thickness")
    P = _field_params()

    def v(Q):
        env = hx._envelope(hx._NP, P, *Q.T)
        return hx._field(hx._NP, P, *Q.T, env)

    x_cf = hx.counterflow_half_length(D)
    lo = np.array([-D.half_len, -D.plenum_r, -D.plenum_r])
    Q = lo + RNG.random((400_000, 3)) * (-2 * lo)
    Q = Q[hx._envelope(hx._NP, P, *Q.T) < -0.3]
    Q = Q[np.abs(v(Q) + D.level) < 0.3][:40_000]
    for _ in range(6):                                  # onto the hot face, v = -level
        g = _grad(v, Q)
        Q = Q - (v(Q) + D.level)[:, None] * g / np.maximum((g * g).sum(1, keepdims=True), 1e-9)
    g = _grad(v, Q)
    gm = np.linalg.norm(g, axis=1)
    ok = (np.abs(v(Q) + D.level) < 1e-4) & (gm > 0.2) & (hx._envelope(hx._NP, P, *Q.T) < -0.3)
    Q, n = Q[ok], g[ok] / gm[ok][:, None]
    t = np.full(len(Q), np.nan)
    step = 0.01
    for k in range(1, 400):                             # along the gradient, to the cold face
        hit = np.isnan(t) & (v(Q + k * step * n) >= D.level)
        t[hit] = k * step
        if not np.isnan(t).any():
            break
    t = t[~np.isnan(t)]
    _assert(len(t) > 10_000 and t.min() >= MIN_WALL, f"wall >= {MIN_WALL} mm everywhere in the core",
            f"{len(t)} samples, least {t.min():.3f} mm, median {np.median(t):.3f} mm")
    print(f"      (counterflow section |x| < {x_cf:.1f} mm)")


def _line(obj, a, b, n=400):
    s = np.linspace(0.0, 1.0, n)[:, None]
    return obj.local(np.asarray(a) + s * (np.asarray(b) - np.asarray(a)))


def test_ports():
    print("\nS5  Ports open into their own circuits")
    x_in = D.hz_x0 - D.hz_y0 * D.hz_ny / D.hz_nx       # where the hot zone's plane crosses the axis
    for sx in (1.0, -1.0):
        a, b = (sx * (x_in + 0.3), 0.0, 0.0), (sx * (D.hot_pipe_end - 0.5), 0.0, 0.0)
        own = _line(HOT, a, b).max()
        other = min(_line(o, a, b).min() for o in (COLD, WALL, HOUSING))
        _assert(own < 0 and other > 0, f"hot port {'+' if sx > 0 else '-'}x: hot all the way in",
                f"hot max {own:.3f}, others min {other:.3f}, from |x| {x_in:.1f}")
        a, b = (sx * D.xp, D.col_top + 0.3, sx * D.cold_z), (sx * D.xp, D.cold_pipe_end - 0.5, sx * D.cold_z)
        own = _line(COLD, a, b).max()
        other = min(_line(o, a, b).min() for o in (HOT, WALL, HOUSING))
        _assert(own < 0 and other > 0, f"cold port {'+' if sx > 0 else '-'}x: cold all the way down",
                f"cold max {own:.3f}, others min {other:.3f}, down to y {D.col_top:.1f}")


def _voids(solid, g, box):
    lab, count = ndimage.label(~solid[box], structure=np.ones((3, 3, 3), bool))   # 26-connected, as the seal scan
    return lab, count


def test_voids():
    print("\nS6  Void count (housing and wall only)")
    g = _grid()
    lo, h = g["lo"], g["h"]
    # Cut inside the port faces, so the open bores end at the box.
    x1 = int((D.hot_thread_x + 3.0 - lo[0]) / h)
    x0 = int((-(D.hot_thread_x + 3.0) - lo[0]) / h)
    y1 = int((D.cold_thread_y + 3.0 - lo[1]) / h)
    box = (slice(x0, x1), slice(0, y1), slice(None))
    off = np.array([x0, 0, 0])
    solid = g["solid"]
    lab, count = _voids(solid, g, box)
    size = np.bincount(lab.ravel())

    def at(p):
        return int(lab[tuple(np.array(_idx(g, p)) - off)])

    hot = [at((sx * (D.hot_thread_x + 1.0), 0.0, 0.0)) for sx in (1.0, -1.0)]
    cold = [at((sx * D.xp, D.cold_thread_y + 1.0, sx * D.cold_z)) for sx in (1.0, -1.0)]
    air = at((0.0, D.bed - 0.3 + h, LO[2] + h))
    _assert(hot[0] > 0 and hot[0] == hot[1], "the hot circuit joins its two ports", f"labels {hot}")
    _assert(cold[0] > 0 and cold[0] == cold[1], "the cold circuit joins its two ports", f"labels {cold}")
    _assert(len({hot[0], cold[0], air}) == 3 and air > 0, "hot, cold and air are three separate voids",
            f"hot {hot[0]}, cold {cold[0]}, air {air}")
    big = {hot[0], cold[0], air}
    rest = sorted((int(size[c]) for c in range(1, count + 1) if c not in big), reverse=True)
    specks = 8
    _assert(not rest or rest[0] <= specks, f"no other void bigger than {specks} voxels",
            f"{len(rest)} others, largest {rest[:5]} voxels; circuits {size[hot[0]] * h ** 3 / 1e3:.1f} / "
            f"{size[cold[0]] * h ** 3 / 1e3:.1f} cm^3")
    # Self-check: a 1 mm void planted in the plate is a new component.
    c = np.array([0.0, 0.5 * (D.bed + D.base_top), 0.0])
    ii = np.array(_idx(g, c))
    r = int(1.0 / h)
    sl = tuple(slice(i - r - 1, i + r + 2) for i in ii)
    _assert(solid[sl].all(), "the planted void sits in solid housing")
    planted = solid.copy()
    grid = np.indices([2 * r + 3] * 3) - (r + 1)
    planted[sl] &= ~((grid ** 2).sum(0) <= r * r)
    lab2, count2 = _voids(planted, g, box)
    _assert(count2 == count + 1, "a void planted in the housing is found", f"{count} -> {count2} voids")


def _layers():
    """Per layer: the patches that start in the air, and the farthest any
    unsupported voxel is from a supported one in its layer."""
    g = _grid()
    solid, h = g["solid"], g["h"]
    k = np.ones((3, 3), bool)
    islands, spans = [], []
    j0 = int(np.nonzero(solid.any(axis=(0, 2)))[0][0])     # the layer on the bed
    for j in range(j0 + 1, solid.shape[1]):
        cur = solid[:, j, :]
        below = ndimage.binary_dilation(solid[:, j - 1, :], k)
        sup = cur & below
        uns = cur & ~below
        if not uns.any():
            continue
        lab, nl = ndimage.label(cur, structure=k)
        held = ndimage.maximum(sup, lab, index=np.arange(1, nl + 1))
        for c in np.nonzero(held == 0)[0]:
            m = lab == c + 1
            islands.append((g["lo"][1] + (j + 0.5) * h, int(m.sum()), g["lo"][[0, 2]] + (np.argwhere(m).mean(0) + 0.5) * h))
        dist = ndimage.distance_transform_edt(~sup) * h
        far = np.where(uns, dist, 0.0)
        a = np.unravel_index(far.argmax(), far.shape)
        spans.append((float(far.max()), g["lo"][1] + (j + 0.5) * h, g["lo"][[0, 2]] + (np.array(a) + 0.5) * h))
    return islands, spans


def test_housing_overhang():
    print("\nS7  Housing overhangs")

    def solid(Q):
        return np.minimum(HOUSING.local(Q), WALL.local(Q) - 0.05)

    Q = LO + RNG.random((2_000_000, 3)) * (HI - LO)
    Q = Q[np.abs(solid(Q)) < 0.3]
    for _ in range(8):
        g = _grad(solid, Q)
        Q = Q - solid(Q)[:, None] * g / np.maximum((g * g).sum(1, keepdims=True), 1e-9)
    Q = Q[np.abs(solid(Q)) < 1e-4]
    Q = Q[np.abs(HOUSING.local(Q)) < 1e-3]                   # the housing's own faces
    g = _grad(solid, Q, 0.05)                                # wide: a crease averages out
    gm = np.linalg.norm(g, axis=1)
    ny = g[:, 1] / gm
    lim = math.cos(math.radians(OVERHANG)) + 0.03
    # Faces the lattice stands against (the envelope's boundary) are held by
    # its sheets every half cell or less: S8 checks those spans.
    env = hx._envelope(hx._NP, _field_params(), *Q.T)
    face = (gm > 0.9) & (Q[:, 1] > D.bed + 0.05) & (np.abs(env) > 0.05)
    cold_thr, hot_land = _thread_zone(Q, "cold"), _thread_zone(Q, "land")
    bad = face & (ny < -lim)
    rest = bad & ~cold_thr & ~hot_land
    worst = Q[rest][:3].round(1).tolist() if rest.any() else []
    _assert(not rest.any(), f"no housing face overhangs more than {OVERHANG:.0f} deg",
            f"{int(rest.sum())} of {int(face.sum())} face samples; shallowest ceiling "
            f"{math.degrees(math.acos(min(1.0, -ny[face & ~cold_thr & ~hot_land].min()))):.0f} deg "
            f"from horizontal {worst}")

    def deg(mask):
        return math.degrees(math.acos(min(1.0, -ny[face & mask].min())))

    flank = math.radians(hx.WHIT["half_angle"])
    reach = hx.WHIT["h"] * hx.G_PORTS["G3/8"]["pitch"]
    _assert(bad[cold_thr].any() and deg(cold_thr) >= hx.WHIT["half_angle"] - 3.0,
            "cold threads: the ceilings are the 27.5 deg flanks, no flatter",
            f"shallowest {deg(cold_thr):.1f} deg, {reach:.2f} mm reach a turn")
    print(f"      (hot threads' land, {D.collar_end - D.hot_land_x:.1f} mm long: an arch, "
          f"shallowest {deg(hot_land):.0f} deg; S8 bounds its span)")


def _thread_zone(Q, which):
    """Points round the cold threads (`cold`) or the hot threads' land (`land`)."""
    x, y, z = Q.T
    if which == "land":
        r_maj = D.hot_min_r + hx.WHIT["h"] * D.hot_pitch + hx.THREAD_CLR
        return (np.abs(x) > D.hot_land_x - 0.1) & (np.hypot(y, z) < r_maj + 0.2)
    r_maj = D.cold_min_r + hx.WHIT["h"] * D.cold_pitch + hx.THREAD_CLR
    m = np.zeros(len(Q), bool)
    for sx in (1.0, -1.0):
        r = np.hypot(sx * x - D.xp, sx * z - D.cold_z)
        m |= (r > D.cold_thread_r - 0.1) & (r < r_maj + 0.2) & (y > D.cold_thread_y - 0.1)
    return m


def test_layers():
    islands, spans = _layers()
    print("\nS8  Overhang spans (layer scan, %.2f mm)" % H_SCAN)
    worst = max(spans, key=lambda s: s[0])
    max_span = 0.5 * D.cell
    _assert(worst[0] <= max_span, f"every overhang within {max_span} mm of its support",
            f"farthest {worst[0]:.2f} mm at y {worst[1]:.1f}, x/z {worst[2].round(1).tolist()}")
    print("\nS9  Islands")
    big = [s for s in islands if s[1] > MAX_TIP]
    tips = len(islands) - len(big)
    _assert(not big, f"nothing starts in the air (tips <= {MAX_TIP} voxels allowed)",
            f"{len(big)} islands {[(round(y, 1), n) for y, n, _ in big[:5]]}, {tips} tips")


def test_thermal():
    print("\nS10 Against the shell-and-tube baseline")
    meas = hx.measure_core(D)
    r = hx.thermal_report(D, meas, verbose=False)
    p = hx.thermal_report(D, meas, h_scale=0.5, dp_scale=2.0, verbose=False)
    _assert(r["ua_per_kg"] >= 2.0, ">= 2x the UA per kg at equal pumping power", f"{r['ua_per_kg']:.2f}x")
    _assert(p["ua_per_kg"] >= 2.0, ">= 2x with gyroid h halved and pressure drop doubled",
            f"{p['ua_per_kg']:.2f}x")
    _assert(r["gyroid"]["power"] > 0 and abs(r["gyroid_eq"]["power"] / r["base"]["power"] - 1) < 1e-3,
            "compared at equal pumping power", f"{r['base']['power'] * 1e3:.1f} mW")


def test_lipschitz():
    print("\nS11 Lipschitz")
    for name, obj in PARTS.items():
        b0, b1 = map(np.asarray, obj.sdf_bounds())
        P = b0 - 1.0 + RNG.random((200_000, 3)) * (b1 - b0 + 2.0)
        Dr = RNG.normal(size=P.shape)
        Dr /= np.linalg.norm(Dr, axis=1)[:, None]
        h = 0.05
        r = np.abs(obj.local(P + h * Dr) - obj.local(P)) / h
        _assert(r.max() <= obj.LIPSCHITZ + 1e-3, f"{name}: |grad| <= {obj.LIPSCHITZ}", f"max {r.max():.4f}")


def _ring(c, axis, r, n=48):
    """Points on a circle of radius r round `axis` (0 = x, 1 = y) through c."""
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    p = np.tile(np.asarray(c, float), (n, 1))
    a, b = [i for i in range(3) if i != axis]
    p[:, a] += r * np.cos(t)
    p[:, b] += r * np.sin(t)
    return p


def test_interfaces():
    print("\nS12 Interfaces (rounded values: check the standards)")
    hp, cp = hx.G_PORTS["G1/2"], hx.G_PORTS["G3/8"]
    Hf = HOUSING.local
    # The threads: points on the form, port by port, in each port's
    # right-handed frame (a along the axis, outwards; angle th).
    def frame(port, side, a, r, th):
        if port == "hot":
            return np.c_[side * a, r * np.cos(th), side * r * np.sin(th)]
        u, w = r * np.sin(th), r * np.cos(th)
        return np.c_[side * (u + D.xp), a, side * (w + D.cold_z)]

    ports = (("hot", hp, D.hot_min_r, D.hot_pitch, D.hot_thread_x, D.collar_end),
             ("cold", cp, D.cold_min_r, D.cold_pitch, D.cold_thread_y, D.boss_end))
    for port, g, r_min, pitch, a0, a1 in ports:
        r_maj = r_min + hx.WHIT["h"] * pitch
        clr = hx.THREAD_CLR
        _assert(abs(pitch - 25.4 / g["tpi"]) < 1e-9 and abs(2 * r_maj - g["major"]) < 1e-3
                and abs(2 * r_min - (g["major"] - 1.280654 * pitch)) < 1e-6,
                f"{port}: {g['tpi']} tpi, major {g['major']}, minor {2 * r_min:.3f} (ISO 228-1)")
        for side in (1.0, -1.0):
            tag = f"{port} thread {'+' if side > 0 else '-'}x"
            s0 = pitch * math.ceil((a0 + 0.3) / pitch)       # the groove's centre: a = s0 + pitch th / 2 pi
            th = np.linspace(0, 2 * np.pi * (a1 - s0 - 0.3 - 0.5 * pitch) / pitch, 4000)
            a = s0 + pitch * th / (2 * np.pi)                # one helix, end to end
            keep = np.ones_like(th, bool)
            if port == "hot":                                # away from the crown
                keep = (np.cos(th) < np.cos(np.radians(55.0))) | (a > D.hot_land_x + 0.3)
            th, a = th[keep], a[keep]
            root_in = HOUSING.local(frame(port, side, a, r_maj + clr - 0.05, th)).min()
            root_out = HOUSING.local(frame(port, side, a, r_maj + clr + 0.05, th)).max()
            crest = HOUSING.local(frame(port, side, a + 0.5 * pitch, r_min + clr + 0.05, th)).max()
            bore = HOUSING.local(frame(port, side, a + 0.5 * pitch, r_min + clr - 0.05, th)).min()
            left = HOUSING.local(frame(port, side, s0 + pitch * (th[-1] - th) / (2 * np.pi),
                                       r_maj + clr - 0.05, th)).min()   # a left-hand one hits metal
            _assert(root_in > 0 and root_out < 0 and crest < 0 and bore > 0 and left < 0,
                    f"{tag}: right-hand Whitworth form, {a1 - a0 - hx.STOCK:.1f} mm of full thread "
                    f"(depth {g['depth']})", f"root {root_in:.3f} / {root_out:.3f}, crest {crest:.3f}, "
                    f"bore {bore:.3f}, left-hand {left:.3f}")
            fluid = HOT if port == "hot" else COLD
            th2 = np.linspace(0, 2 * np.pi, 64)
            aa = np.linspace(a0 + 0.2, a1 - 0.2, 40)
            A, T = np.meshgrid(aa, th2)
            dry = min(fluid.local(frame(port, side, A.ravel(), r, T.ravel())).min()
                      for r in (r_min, r_min + 0.5 * (r_maj - r_min), r_maj))
            wet = fluid.local(frame(port, side, A.ravel(), r_min - 0.3, T.ravel())).max()
            _assert(dry > 0 and wet < 0, f"{tag}: the fluid stops inside the minor dia",
                    f"fluid at the minor {dry:.2f}")
    # Hot crowns: a teardrop over the thread, stopping a land short of the face.
    r_maj = D.hot_min_r + hx.WHIT["h"] * D.hot_pitch + hx.THREAD_CLR
    tip = r_maj / D.keel_c
    for sx in (1.0, -1.0):
        x = sx * (D.hot_thread_x + 0.5 * hp["depth"])
        _assert(HOUSING.local([(x, tip - 0.05, 0.0)]).min() > 0
                and HOUSING.local([(x, tip + 0.05, 0.0)]).max() < 0
                and HOUSING.local([(sx * (D.hot_land_x + 0.3), r_maj + 0.3, 0.0)]).max() < 0
                and D.collar_end - D.hot_land_x >= hx.STOCK + 1.5,
                f"hot crown {'+' if sx > 0 else '-'}x: tip at {tip:.2f}, stops "
                f"{D.collar_end - D.hot_land_x - hx.STOCK:.1f} mm inside the face")
        f = D.collar_end
        ann = np.vstack([_ring((sx * (f - 0.05), 0, 0), 0, r) for r in
                         np.linspace(r_maj + 0.3, hp["spot"] / 2, 5)])
        above = ann + np.array([sx * 0.1, 0, 0])
        _assert(HOUSING.local(ann).max() < 0 and HOUSING.local(above).min() > 0
                and abs((f - D.hot_thread_x) - (hp["depth"] + 2.0 + hx.STOCK)) < 1e-6,
                f"hot spot face {'+' if sx > 0 else '-'}x: whole and flat to {hp['spot']} "
                f"with {hx.STOCK} mm stock")
    for sx in (1.0, -1.0):
        c = np.array([sx * D.xp, 0.0, sx * D.cold_z])
        r_maj = D.cold_min_r + hx.WHIT["h"] * D.cold_pitch + hx.THREAD_CLR
        ann = np.vstack([_ring(c + (0, D.boss_end - 0.05, 0), 1, r) for r in
                         np.linspace(r_maj + 0.3, cp["spot"] / 2, 5)])
        _assert(Hf(ann).max() < 0 and Hf(ann + (0, 0.1, 0)).min() > 0,
                f"cold spot face {'+' if sx > 0 else '-'}x: flat to {cp['spot']} with stock")
    # Bolt holes: through the plate, counterbored, with a clear column above.
    for sx in (1.0, -1.0):
        for sz in (1.0, -1.0):
            c = np.array([sx * D.bolt_x, 0.0, sz * D.bolt_z])
            ys = np.linspace(D.bed + 0.05, D.cbore_floor - 0.05, 12)
            hole = np.vstack([_ring(c + (0, y, 0), 1, D.bolt_r - 0.05, 16) for y in ys])
            ring = np.vstack([_ring(c + (0, y, 0), 1, D.bolt_r + 0.6, 16) for y in ys])
            col = np.vstack([_ring(c + (0, y, 0), 1, r, 16) for y in
                             np.linspace(D.cbore_floor + 0.05, D.boss_end + 5.0, 30)
                             for r in (0.0, D.cbore_r - 0.05)])
            clear = min(o.local(col).min() for o in PARTS.values())
            _assert(Hf(hole).min() > 0 and Hf(ring).max() < 0 and clear > 0,
                    f"bolt hole ({sx:+.0f}, {sz:+.0f}): M5 clearance through, counterbore, clear above",
                    f"column clearance {clear:.2f}")
    # The bed: flat at y = bed, nothing below.
    xs, zs = np.meshgrid(np.linspace(-D.plate_hx, D.plate_hx, 80), np.linspace(-D.plate_hz, D.plate_hz, 80))
    foot = np.c_[xs.ravel(), np.full(xs.size, D.bed), zs.ravel()]
    on = Hf(foot + (0, 0.05, 0)) < 0
    up = Hf(foot + (0, 0.5, 0)) < 0
    below = min(o.local(foot - (0, 0.05, 0)).min() for o in PARTS.values())
    _assert(on.mean() > 0.4 and (up | ~on).all() and below > 0, "flat on the bed, nothing below",
            f"{on.mean():.0%} of the plate's box on the bed")


def test_bounds():
    print("\nS13 Positive outside the bounds")
    for name, obj in PARTS.items():
        b0, b1 = map(np.asarray, obj.sdf_bounds())
        P = b0 - 3.0 + RNG.random((300_000, 3)) * (b1 - b0 + 6.0)
        P = P[np.any((P < b0 - 0.01) | (P > b1 + 0.01), axis=1)]
        f = obj.local(P)
        _assert(f.min() > 0, f"{name}: positive outside its bounds", f"least {f.min():.3f}")


if __name__ == "__main__":
    for t in (test_parity, test_overlap, test_sealed, test_wall_thickness, test_ports, test_voids,
              test_housing_overhang, test_layers, test_thermal, test_lipschitz, test_interfaces,
              test_bounds):
        t()
    print()
    if _failures:
        print(f"{len(_failures)} failure(s)")
        sys.exit(1)
    print("all passed")
