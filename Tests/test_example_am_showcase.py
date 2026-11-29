#!/usr/bin/env python3
"""
test_example_am_showcase.py — the printed SCARA arm link
========================================================
Example (Examples/Advanced/example_am_showcase.py):

S1   NumPy and WGSL agree for every part, as built, as finished and cut
     away (1e-4 abs; reported)
S2   Interfaces and machining:
       - as finished, both pilot bores are round at their H7 size through
         the whole depth, the axes 200 mm apart and the link 56 mm deep
       - as built, each bore is BORE_STOCK undersize all round, so boring
         leaves every bore surface machined
       - the finished part is the printed part minus machining (nothing is
         added), and the bottom face carries FACE_STOCK under the datum
S3   Tapped holes and references:
       - each tapped hole is open from the face to its full depth, at the
         tap-drill size, and ends in a cone inside its boss
       - a solid boss of at least BOSS_WALL surrounds each tapped hole
       - the actuators and the cable loom don't intersect the finished part
S4   No printed face, inside or out (the lattice included), hangs out more
     than 45 deg from vertical, apart from the bed contact. Creases where
     two faces meet are lines, not area: S5 checks that they print.
S5   No islands: every layer of the as-built part stands on the layer below
     (within a 45 deg step). The whole skin is scanned at 0.5 mm, and skin
     and lattice together, over the elbow end, at 0.2 mm.
S6   Walls and struts:
       - each skin is at least MIN_WALL (it is `skin` through the beam's
         side wall, both skins) and the base plate is solid
       - the struts are at least MIN_STRUT across
       - the lattice fills the cavity (no point further than half a cell
         from a strut)
S7   Powder escape:
       - with the drains, every void in the part is connected to the outside
         (no sealed pocket)
       - without them, the cavity is sealed: the check can fail
S8   Against the stock-built link:
       - the cantilever integrator reproduces the closed-form Timoshenko
         cantilever, and the box section its closed form
       - at least 1.5x lighter, and at least as stiff in sag, twist and
         in-plane bending
       - at least 1.5x the sag stiffness per gram
       - every structural check passes: yield safety >= 3, face wrinkling
         over 10x the bending stress, screw head pressure under p_G
S9   Each part's measured Lipschitz constant is at most its declared one
S10  Cutaway and references:
       - the cut-away quarter is empty of skin, core and actuators
       - the references aren't printed
       - the as-built part has nothing mounted on it
       - every part is empty outside its bounds

Run:
    python Tests/run_tests.py example_am_showcase
    python Tests/test_example_am_showcase.py
"""

import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "Examples" / "Advanced"))

import numpy as np
from scipy import ndimage

import example_am_showcase as E
from fluidform.custom_sdf import CustomSDF

PASS = "\033[32mPASS\033[0m"
FAIL = "\033[31mFAIL\033[0m"
_failures: list[str] = []


def _assert(cond: bool, name: str, detail: str = "") -> None:
    if cond:
        print(f"  {PASS}  {name}" + (f"  ({detail})" if detail else ""))
    else:
        msg = name + (f": {detail}" if detail else "")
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

BUILT, S = E.build_link_objects(machined=False, cutaway=False)
FINISHED, SF = E.build_link_objects(machined=True, cutaway=False)
SKIN, CORE = BUILT
FSKIN, FCORE, ACTUATORS, FLOOM = FINISHED


def ev(obj, P):
    """The part's field: WGSL where there's an adapter (fast), NumPy otherwise."""
    P = np.asarray(P, np.float64).reshape(-1, 3)
    if not WGSL:
        return np.concatenate([obj.sdf_numpy(P[i:i + 1_000_000], ()) for i in range(0, max(len(P), 1), 1_000_000)])
    return np.concatenate([np.asarray(obj.evaluate(P[i:i + 2_000_000], backend="wgsl"), np.float64)
                           for i in range(0, max(len(P), 1), 2_000_000)])


def part(P, objs=(SKIN, CORE)):
    return np.minimum(ev(objs[0], P), ev(objs[1], P))


def _grid(lo, hi, h):
    axes = [np.arange(lo[a] + 0.5 * h, hi[a], h) for a in range(3)]
    P = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    return P, tuple(len(a) for a in axes)


def _grad(f, P, h=1e-3):
    return np.stack([(f(P + h * e) - f(P - h * e)) / (2 * h) for e in np.eye(3)], 1)


def _ring_pts(cx, r, y, n=720):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.stack([cx + r * np.cos(t), np.full(n, y), r * np.sin(t)], 1)


def test_parity():
    print("\nS1  NumPy vs WGSL")
    if not WGSL:
        print("  (no wgpu adapter: skipped)")
        return
    cut, _ = E.build_link_objects(machined=True, cutaway=True)
    for obj in BUILT + FINISHED + cut:
        lo, hi = map(np.asarray, obj.sdf_bounds())
        P = lo - 2.0 + RNG.random((150_000, 3)) * (hi - lo + 4.0)
        a = obj.sdf_numpy(P, ())
        b = np.asarray(obj.evaluate(P, backend="wgsl"), np.float64)
        err = np.abs(a - b)
        flips = int(((a < 0) != (b < 0))[np.abs(a) > 1e-4].sum())
        tag = "built" if obj in BUILT else "finished" if obj in FINISHED else "cut away"
        _assert(isinstance(obj, CustomSDF) and err.max() < 1e-4 and flips == 0, f"{obj.name} ({tag})",
                f"max |diff| {err.max():.1e}, {flips} sign flips")


def test_interfaces():
    print("\nS2  Interfaces and machining stock")
    s = SF
    _assert(abs(s.L - 200.0) < 1e-9 and abs(s.depth - 56.0) < 1e-9, "axes 200 mm apart, link 56 mm deep")
    ys = np.linspace(s.y0 + 0.05, s.top - 0.05, 12)
    for name, cx, seat in (("shoulder", 0.0, s.seat_s), ("elbow", s.L, s.seat_e)):
        # Metal all round, but for the cable slot's window into the bore.
        inside = np.concatenate([_ring_pts(cx, seat - 0.02, y) for y in ys])
        outside = np.concatenate([_ring_pts(cx, seat + 0.02, y) for y in ys])
        outside = outside[E.channel(outside, s) > 0.05]
        window = np.degrees(np.arcsin(s.slot / seat))
        _assert(bool((ev(FSKIN, inside) > 0).all() and (ev(FSKIN, outside) < 0).all()),
                f"{name} bore {2 * seat:.0f} H7, round through the depth, metal round all but the "
                f"cable slot's {2 * window:.0f} deg window")
        yb = np.linspace(0.05, S.top - 0.05, 12)
        built_in = np.concatenate([_ring_pts(cx, seat - E.BORE_STOCK + 0.02, y) for y in yb])
        built_out = np.concatenate([_ring_pts(cx, seat - E.BORE_STOCK - 0.02, y) for y in yb])
        built_in = built_in[E.channel(built_in, S) > 0.05]
        _assert(bool((ev(SKIN, built_in) < 0).all() and (ev(SKIN, built_out) > 0).all()),
                f"{name} bore printed {E.BORE_STOCK} mm undersize all round (bored to size)")

    lo, hi = map(np.asarray, SKIN.sdf_bounds())
    P = lo + RNG.random((600_000, 3)) * (hi - lo)
    fin = part(P, (FSKIN, FCORE)) < -1e-4
    built = part(P) < 1e-4
    _assert(bool(built[fin].all()), "finished part = printed part minus machining (nothing added)",
            f"{int((fin & ~built).sum())} points added")
    face = np.array([[x, y, z] for x in (-30.0, 0.5 * s.L, s.L + 25.0) for z in (-12.0, 12.0)
                     for y in (0.05, 0.45)])
    face = face[[abs(p[2]) < (s.w(p[0]) - 1.0 if 0 < p[0] < s.L else 99.0) for p in face]]
    face = face[(np.hypot(face[:, 0], face[:, 2]) > s.seat_s + 1.0) & (np.hypot(face[:, 0] - s.L, face[:, 2]) > s.seat_e + 1.0)]
    _assert(len(face) >= 4 and bool((part(face) < 0).all() and (part(face, (FSKIN, FCORE)) > 0).all()),
            f"bottom printed {E.FACE_STOCK} mm under the datum, face-milled to it")


def _hole_centres(s):
    out = []
    for cx, rb, n in ((0.0, s.rb_s, s.n_s), (s.L, s.rb_e, s.n_e)):
        for k in range(n):
            a = math.pi / n + 2 * math.pi * k / n
            out.append(np.array([cx + rb * math.cos(a), rb * math.sin(a)]))
    return out


def test_holes_refs():
    print("\nS3  Tapped holes, bosses, references")
    s = SF
    ok_open, ok_boss, ok_cone = True, True, True
    t = np.linspace(0, 2 * np.pi, 36, endpoint=False)
    for c in _hole_centres(s):
        for y in np.linspace(s.y0 + 0.05, s.tap_top - 0.05, 10):
            ring = np.stack([c[0] + 0.97 * s.tap_r * np.cos(t), np.full(36, y), c[1] + 0.97 * s.tap_r * np.sin(t)], 1)
            ok_open &= bool((part(ring, (FSKIN, FCORE)) > 0).all())
            for r in np.linspace(s.tap_r + 0.05, s.tap_r + E.BOSS_WALL - 0.05, 4):
                ring = np.stack([c[0] + r * np.cos(t), np.full(36, y), c[1] + r * np.sin(t)], 1)
                ok_boss &= bool((ev(FSKIN, ring) < 0).all())
        above = np.array([[c[0], s.tap_apex + 0.05, c[1]], [c[0] + 0.6 * s.tap_r, s.tap_top + 0.6 * s.tap_r * s.sp / s.cp + 0.1, c[1]]])
        ok_cone &= bool((ev(FSKIN, above) < 0).all())
    n = len(_hole_centres(s))
    _assert(ok_open, f"{n} tapped holes {E.M4_TAP_DRILL} mm open {E.M4_ENGAGE:.0f} mm up from the face")
    _assert(ok_boss, f"solid boss >= {E.BOSS_WALL} mm round each tapped hole, over its whole depth")
    _assert(ok_cone, "each hole ends in a cone inside its boss (no flat ceiling)")
    for ref in (ACTUATORS, FLOOM):
        lo, hi = map(np.asarray, ref.sdf_bounds())
        P = lo + RNG.random((400_000, 3)) * (hi - lo)
        P = P[ev(ref, P) < -0.03]
        _assert(bool((part(P, (FSKIN, FCORE)) > -0.03).all()), f"{ref.name} clear of the finished part",
                f"deepest overlap {max(0.0, -part(P, (FSKIN, FCORE)).min()):.3f} mm")


def _surface(f, lo, hi, n):
    """Points on the zero set of f, by Newton projection of random points."""
    P = lo + RNG.random((n, 3)) * (hi - lo)
    P = P[np.abs(f(P)) < 1.0]
    for _ in range(6):
        g = _grad(f, P)
        P = P - f(P)[:, None] * g / np.maximum((g * g).sum(1, keepdims=True), 1e-6)
    return P[np.abs(f(P)) < 1e-4]


def test_overhang():
    print("\nS4  No overhang past 45 deg (as built)")
    limit = math.cos(math.radians(E.PRINT_LIMIT_DEG))
    clo, chi = map(np.asarray, CORE.sdf_bounds())
    for name, f, lo, hi, n in (
            ("skin", lambda X: ev(SKIN, X), *map(np.asarray, SKIN.sdf_bounds()), 6_000_000),
            ("skin + lattice", lambda X: part(X), clo, chi, 6_000_000)):
        P = _surface(f, lo, hi, n)
        P = P[P[:, 1] > 0.05]                                   # bed contact
        g = _grad(f, P)
        gm = np.linalg.norm(g, axis=1)
        face = gm > 0.97                    # on a crease the central difference averages two faces
        nrm = g[face] / gm[face, None]
        bad = nrm[:, 1] < -(limit + 0.01)
        worst = math.degrees(math.acos(min(1.0, -nrm[:, 1].min())))
        _assert(bad.sum() == 0, f"{name}: no face hangs out past {E.PRINT_LIMIT_DEG:.0f} deg",
                f"{len(nrm)} faces sampled, steepest ceiling {worst:.1f} deg from straight down, "
                f"{100 * (1 - face.mean()):.1f}% on creases")


def _islands(solid, open_lo_x=False):
    """Unsupported pieces, layer by layer. With open_lo_x the grid cuts the
    part at its low-x side: a piece touching that side may stand on metal
    outside the grid, so it isn't counted."""
    islands, tips = 0, 0
    for j in range(1, solid.shape[1]):
        lab, n = ndimage.label(solid[:, j, :])
        if n == 0:
            continue
        below = ndimage.binary_dilation(solid[:, j - 1, :], iterations=1)
        held = set(np.unique(lab[below & (lab > 0)]).tolist())
        if open_lo_x:
            held |= set(np.unique(lab[0]).tolist())
        size = np.bincount(lab.ravel(), minlength=n + 1)
        for c in range(1, n + 1):
            if c not in held:
                if size[c] <= 1:
                    tips += 1
                else:
                    islands += 1
    return islands, tips


def _elbow_box(s, pad=0.6):
    lo = np.array([s.L - s.ro_e - 30.0, 0.0, -s.ro_e - pad])       # from the bed
    hi = np.array([s.x_max + pad, s.top + pad, s.ro_e + pad])
    return lo, hi


def test_islands():
    print("\nS5  No islands (as built)")
    lo, hi = map(np.asarray, SKIN.sdf_bounds())
    lo[1] = 0.0                                             # layer 0 is on the bed
    P, shape = _grid(lo, hi, 0.5)
    solid = (ev(SKIN, P) < 0).reshape(shape)
    i, t = _islands(solid)
    _assert(i == 0, "skin: every layer stands on the one below", f"{i} islands, {t} one-voxel tips at 0.5 mm")
    lo, hi = _elbow_box(S)
    P, shape = _grid(lo, hi, 0.2)
    solid = (part(P) < 0).reshape(shape)
    i, t = _islands(solid, open_lo_x=True)
    _assert(i == 0, "skin + lattice, elbow end with its drains: every layer stands on the one below",
            f"{i} islands, {t} one-voxel tips at 0.2 mm")


def test_walls():
    print("\nS6  Walls and struts")
    s = S
    ok = True
    for x in (60.0, 100.0, 140.0):
        w = s.w(x)
        for y in (8.0, 15.0, 22.0):
            for sz in (-1.0, 1.0):
                n = np.array([0.0, 0.0, sz])
                outer = np.array([x, y, sz * w]) - n * np.linspace(0.05, s.skin - 0.05, 6)[:, None]
                inner = np.array([x, y, sz * (w - s.wall)]) + n * np.linspace(0.05, s.skin - 0.05, 6)[:, None]
                ok &= bool((ev(SKIN, outer) < 0).all() and (ev(SKIN, inner) < 0).all())
    _assert(ok and s.skin >= E.MIN_WALL, f"both skins {s.skin} mm through the beam's side walls (>= {E.MIN_WALL})")
    base = np.array([[x, y, z] for x in (60.0, 100.0, 140.0) for y in np.linspace(0.05, s.base - 0.05, 6)
                     for z in (-10.0, 0.0, 10.0)])
    _assert(bool((ev(SKIN, base) < 0).all()), f"base plate solid, {s.base - s.y0:.1f} mm after facing")
    clo, chi = map(np.asarray, CORE.sdf_bounds())
    Q = clo + RNG.random((600_000, 3)) * (chi - clo)
    Q = Q[E.cavity(Q, s) < 0]
    r = E.strut_radius(Q, s)
    _assert(2 * r.min() >= E.MIN_STRUT, f"struts >= {E.MIN_STRUT} mm across",
            f"{2 * r.min():.2f} to {2 * r.max():.2f} mm")
    # No point of the cavity is far from a strut: the lattice fills it all.
    deep = Q[E.cavity(Q, s) < -0.3]
    gap = ev(CORE, deep).max()
    _assert(gap < 0.5 * s.cell, "lattice fills the cavity: no point further than half a cell from a strut",
            f"farthest {gap:.2f} mm (cell {s.cell:.0f} mm)")


def _sealed_half(objs, s, h):
    """Sealed voids in the z >= 0 half (the part is symmetric about z = 0).
    The z = 0 face isn't a way out: a void that only reaches it meets its
    own mirror image there, which is just as sealed. Returns (labels, the
    sealed components, lo)."""
    lo = np.array([s.x_min - 1.0, -1.0, 0.0])
    hi = np.array([s.x_max + 1.0, s.top + 1.0, s.z_max + 1.0])
    P, shape = _grid(lo, hi, h)
    void = (part(P, objs) >= 0).reshape(shape)
    lab, n = ndimage.label(void)
    edge = np.unique(np.concatenate([lab[[0, -1]].ravel(), lab[:, [0, -1]].ravel(), lab[:, :, -1].ravel()]))
    return lab, [c for c in range(1, n + 1) if c not in set(edge.tolist())], lo


def _void_components(objs, s, h=0.25):
    """Sealed voids. A pocket of a few voxels is looked at again at h / 4
    round it; it counts only if it is still sealed there (at h a thin gap
    reads as solid) and more than one voxel across. A one-voxel enclosure
    is where a strut grazes the cavity wall: it stays one voxel across at
    any voxel size, so its volume goes to nothing; it isn't a pocket."""
    lab, sealed, lo = _sealed_half(objs, s, h)
    real, vol = 0, 0.0
    for c in sealed:
        idx = np.argwhere(lab == c)
        if len(idx) * h ** 3 > 0.1:
            real, vol = real + 1, vol + len(idx) * h ** 3
            continue
        a, b = lo + idx.min(0) * h - 0.6, lo + (idx.max(0) + 1) * h + 0.6
        P, shape = _grid(a, b, h / 4)
        void = (part(P, objs) >= 0).reshape(shape)
        lab2, n2 = ndimage.label(void)
        edge = set(np.unique(np.concatenate([lab2[[0, -1]].ravel(), lab2[:, [0, -1]].ravel(),
                                             lab2[:, :, [0, -1]].ravel()])).tolist())
        for c2 in range(1, n2 + 1):
            if c2 not in edge and (np.ptp(np.argwhere(lab2 == c2), 0) > 0).any():
                real, vol = real + 1, vol + (lab2 == c2).sum() * (h / 4) ** 3
    return real, vol


def test_powder():
    print("\nS7  Powder escape (as built)")
    n, vol = _void_components((SKIN, CORE), S)
    _assert(n == 0, "every void connects to the outside (drains under each hub)",
            f"{n} sealed pockets ({vol:.2f} mm^3)")
    shut, _ = E.build_link_objects(machined=False, cutaway=False, references=False, drains=False)
    n, vol = _void_components(tuple(shut), shut[0].spec)
    _assert(n >= 1 and vol > 1000.0, "without drains the cavity is sealed (the check can fail)",
            f"{n} sealed, {2 * vol / 1000:.1f} cm^3")


def test_against_stock():
    print("\nS8  Against the stock-built link")
    E_, L = 70e3, 120.0
    sec = E.box_section(E_, 40.0, 20.0, 2.0)
    G = E_ / (2 * (1 + E.NU))
    k_v, k_h, k_t = E.cantilever([sec] * 201, np.linspace(0.0, L, 201), L)
    exact_v = 1.0 / (L ** 3 / (3 * E_ * sec.I_v) + L / (G * sec.As))
    exact_h = 1.0 / (L ** 3 / (3 * E_ * sec.I_h) + L / (G * sec.As))
    _assert(abs(k_v / exact_v - 1) < 1e-4 and abs(k_h / exact_h - 1) < 1e-4 and abs(k_t / (G * sec.J / L) - 1) < 1e-9,
            "cantilever integrator = closed-form Timoshenko cantilever (both planes) and twist",
            f"k_v {k_v / exact_v - 1:+.1e}, k_h {k_h / exact_h - 1:+.1e}")
    I_v = (20 * 40 ** 3 - 16 * 36 ** 3) / 12
    J = 4 * (38 * 18) ** 2 * 2 / (2 * (38 + 18))
    _assert(abs(sec.I_v / I_v - 1) < 1e-12 and abs(sec.J / J - 1) < 1e-12 and abs(sec.A - (800 - 576)) < 1e-9,
            "box section = closed form (area, I, Bredt J)")

    t0 = time.time()
    c = E.compare(samples=1_500_000 if WGSL else 400_000, backend=BACKEND)
    E.print_report(c)
    p, b = c["printed"], c["baseline"]
    _assert(c["mass_ratio"] >= 1.5, "at least 1.5x lighter",
            f"{p['mass_g']:.0f} g vs {b['mass_g']:.0f} g, {c['mass_ratio']:.2f}x ({time.time() - t0:.0f} s)")
    _assert(min(c["k_v_ratio"], c["k_t_ratio"], c["k_h_ratio"]) >= 1.0,
            "at least as stiff in sag, twist and in-plane bending",
            f"{c['k_v_ratio']:.2f}x, {c['k_t_ratio']:.2f}x, {c['k_h_ratio']:.2f}x")
    _assert(c["specific_ratio"] >= 1.5, "at least 1.5x the sag stiffness per gram", f"{c['specific_ratio']:.2f}x")
    for r, tag in ((p, "printed"), (b, "stock")):
        _assert(r["safety_yield"] >= 3.0 and r["head_pressure"] < r["head_pressure_limit"],
                f"{tag}: yield safety, screw head pressure",
                f"{r['safety_yield']:.0f}, {r['head_pressure']:.0f} < {r['head_pressure_limit']:.0f} MPa")
    _assert(p["wrinkling_mpa"] > 10 * p["sigma_bending"], "printed skins: wrinkling >= 10x the bending stress",
            f"{p['wrinkling_mpa']:.0f} vs {p['sigma_bending']:.1f} MPa")
    _assert(0.05 < p["core_density"] < 0.3, "lattice relative density measured, in the Gibson-Ashby range",
            f"{p['core_density']:.3f}")


def test_lipschitz():
    print("\nS9  Lipschitz")
    h = 0.05
    for obj in (SKIN, CORE, FSKIN, FCORE, ACTUATORS, FLOOM):
        lo, hi = map(np.asarray, obj.sdf_bounds())
        P = lo - 2.0 + RNG.random((300_000, 3)) * (hi - lo + 4.0)
        D = RNG.normal(size=P.shape)
        D /= np.linalg.norm(D, axis=1)[:, None]
        r = np.abs(obj.sdf_numpy(P + h * D, ()) - obj.sdf_numpy(P, ())) / h
        tag = "built" if obj in BUILT else "finished"
        _assert(r.max() <= obj.LIPSCHITZ + 1e-3, f"{obj.name} ({tag}): |grad| <= {obj.LIPSCHITZ}",
                f"max {r.max():.4f}")


def test_cutaway_refs_bounds():
    print("\nS10 Cutaway, references, bounds")
    cut, sc = E.build_link_objects(machined=True, cutaway=True)
    skin, core, act = cut[0], cut[1], cut[2]
    lo, hi = map(np.asarray, skin.sdf_bounds())
    lo[1] = sc.y0 - max(E.ACT_LEN)
    P = lo + RNG.random((300_000, 3)) * (hi - lo)
    P[:, 2] = np.abs(P[:, 2]) + 0.02
    P = P[P[:, 0] > sc.x_cut + 0.02]
    _assert(bool((ev(skin, P) > 0).all() and (ev(core, P) > 0).all() and (ev(act, P) > 0).all()),
            "cut-away quarter empty of skin, core and actuators")
    _assert(all(getattr(o, "printed", True) for o in (SKIN, CORE))
            and not any(getattr(o, "printed", True) for o in (ACTUATORS, FLOOM)),
            "skin and core printed; actuators and cable loom not")
    _assert(len(BUILT) == 2 and len(FINISHED) == 4
            and len(E.build_link_objects(machined=True, references=False)[0]) == 2,
            "as built: nothing mounted (the face has stock on it); references=False leaves skin and core")
    ok = True
    for obj in BUILT + FINISHED + cut:
        lo, hi = map(np.asarray, obj.sdf_bounds())
        P = lo + RNG.random((30_000, 3)) * (hi - lo)
        face = RNG.integers(0, 3, len(P))
        side = RNG.integers(0, 2, len(P))
        P[np.arange(len(P)), face] = np.where(side == 0, lo[face] - 0.05, hi[face] + 0.05)
        ok &= bool(obj.sdf_numpy(P, ()).min() > 0)
    _assert(ok, "every part empty outside its bounds")


if __name__ == "__main__":
    print(f"backend: {BACKEND}")
    for t in (test_parity, test_interfaces, test_holes_refs, test_overhang, test_islands, test_walls, test_powder,
              test_against_stock, test_lipschitz, test_cutaway_refs_bounds):
        t0 = time.time()
        t()
        print(f"  ({time.time() - t0:.1f} s)")
    print()
    if _failures:
        print(f"{len(_failures)} failure(s)")
        sys.exit(1)
    print("All AM showcase example tests passed.")
