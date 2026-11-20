#!/usr/bin/env python3
"""
test_example_am_showcase.py — the printed bearing pedestal
==========================================================
Example (Examples/Advanced/example_am_showcase.py):

S1   NumPy and WGSL agree for every part, as built, as finished and cut
     away (1e-4 abs; reported)
S2   Bearing seat:
       - as finished, the H7 seat is round, 22 mm, from the front face to
         seat depth over a 19 mm shoulder, with the axis 70 mm above the
         finished face
       - as built, the teardrop bore lies inside the shoulder with at least
         BORE_STOCK all round, so boring leaves every seat surface machined
       - the finished part is the printed part minus machining (nothing is
         added), and the feet carry FACE_STOCK under the datum
S3   Screws:
       - each clearance hole is open from its counterbore to the bed
       - each counterbore is M5_CB_D x M5_CB_DEPTH, with a floor under it
       - the column above each counterbore is clear to the top of the part
         (head and hex key)
       - the walls round the counterbores are at least MIN_WALL
       - the reference screws and bearing don't intersect the part
S4   No printed face, inside or out (the lattice included), hangs out more
     than 45 deg from vertical, apart from the bed contact. Creases where
     two faces meet are lines, not area: S5 checks that they print.
S5   No islands: every layer of the as-built part stands on the layer below
     (within a 45 deg step). The whole skin is scanned at 0.5 mm; skin and
     lattice together, over one leg, at 0.2 mm.
S6   Walls and struts:
       - the skin is at least MIN_WALL (it is `skin` through the leg wall)
       - the struts are at least MIN_STRUT across
       - the lattice fills each leg's cavity (no point further than half a
         cell from a strut)
S7   Powder escape:
       - with the drains, every void in the part is connected to the outside
         (no sealed pocket)
       - without them, each leg's cavity is sealed: the check can fail
S8   Against the machined pedestal:
       - at least 2x the stiffness per gram in the weakest radial direction
       - at least as stiff and at least 2x lighter
       - every structural check passes: yield safety at C0 >= 2, leg
         buckling >= 10, seat out-of-round < half the H7 band, screw head
         pressure under p_G, skin panel buckling over 10x the peak stress
       - the frame solver reproduces the closed-form Timoshenko cantilever
S9   Each part's measured Lipschitz constant is at most its declared one
S10  Cutaway and references:
       - the front-right quarter is empty of skin, core and bearing
       - the references aren't printed
       - the as-built scene has no bearing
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

BUILT, S = E.build_bracket_objects(machined=False, cutaway=False)
FINISHED, SF = E.build_bracket_objects(machined=True, cutaway=False)
SKIN, CORE, SCREWS = BUILT
FSKIN, FCORE, BEARING, FSCREWS = FINISHED


def ev(obj, P):
    """The part's field: WGSL where there's an adapter (fast), NumPy otherwise."""
    P = np.asarray(P, np.float64).reshape(-1, 3)
    if not WGSL:
        return obj.sdf_numpy(P, ())
    return np.concatenate([np.asarray(obj.evaluate(P[i:i + 2_000_000], backend="wgsl"), np.float64)
                           for i in range(0, len(P), 2_000_000)])


def part(P, objs=(SKIN, CORE)):
    return np.minimum(ev(objs[0], P), ev(objs[1], P))


def _grid(lo, hi, h):
    axes = [np.arange(lo[a] + 0.5 * h, hi[a], h) for a in range(3)]
    P = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    return P, tuple(len(a) for a in axes)


def _grad(f, P, h=1e-3):
    return np.stack([(f(P + h * e) - f(P - h * e)) / (2 * h) for e in np.eye(3)], 1)


def _ring_pts(r, y, z, n=720):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.stack([r * np.cos(t), y + r * np.sin(t), np.full(n, z)], 1)


def test_parity():
    print("\nS1  NumPy vs WGSL")
    if not WGSL:
        print("  (no wgpu adapter: skipped)")
        return
    cut, _ = E.build_bracket_objects(machined=True, cutaway=True)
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


def test_seat():
    print("\nS2  Bearing seat and machining stock")
    s = SF
    _assert(abs((s.axis_y - s.y0) - 70.0) < 1e-9, "axis 70 mm above the finished face")
    zs = np.linspace(s.seat_z0 + 0.2, s.hd - 0.2, 6)
    inside = np.concatenate([_ring_pts(s.seat_r - 0.02, s.axis_y, z) for z in zs])
    outside = np.concatenate([_ring_pts(s.seat_r + 0.02, s.axis_y, z) for z in zs])
    _assert(bool((ev(FSKIN, inside) > 0).all() and (ev(FSKIN, outside) < 0).all()),
            f"seat round, {E.BRG_D:.0f} mm, {E.BRG_B:.0f} mm deep from the front face, metal all round")
    zs = np.linspace(-s.hd + 0.2, s.seat_z0 - 0.2, 6)
    inside = np.concatenate([_ring_pts(s.shoulder_r - 0.02, s.axis_y, z) for z in zs])
    outside = np.concatenate([_ring_pts(s.shoulder_r + 0.02, s.axis_y, z) for z in zs])
    _assert(bool((ev(FSKIN, inside) > 0).all() and (ev(FSKIN, outside) < 0).all()),
            f"{E.SHOULDER_D:.0f} mm shoulder behind it")

    # As built: the teardrop's farthest point from the axis.
    t = np.linspace(0, 2 * np.pi, 4000, endpoint=False)
    far = 0.0
    for a in t:
        d = np.array([math.cos(a), math.sin(a)])
        lo_, hi_ = 0.0, 20.0                        # bisect along the ray to the bore wall
        for _ in range(50):
            m = 0.5 * (lo_ + hi_)
            q = np.array([[m * d[0], S.axis_y + m * d[1], 0.0]])
            lo_, hi_ = (m, hi_) if E.bore(q, S)[0] < 0 else (lo_, m)
        far = max(far, lo_)
    stock = s.shoulder_r - far
    _assert(stock >= E.BORE_STOCK - 1e-6, f"teardrop bore inside the shoulder with >= {E.BORE_STOCK} mm stock",
            f"crown {far:.2f} mm from the axis, least stock {stock:.2f} mm, printed bore {2 * S.bore_p:.1f} mm")

    lo, hi = map(np.asarray, SKIN.sdf_bounds())
    P = lo + RNG.random((400_000, 3)) * (hi - lo)
    fin = part(P, (FSKIN, FCORE)) < -1e-4
    built = part(P) < 1e-4
    _assert(bool(built[fin].all()), "finished part = printed part minus machining (nothing added)",
            f"{int((fin & ~built).sum())} points added")
    feet = np.array([[sx * (s.bolt_x + dx), y, sz * dz] for sx in (-1, 1) for sz in (-1, 1)
                     for dx, dz in ((6.0, 0.0), (-6.0, 20.0), (6.0, 20.0), (0.0, 8.0)) for y in (0.05, 0.45)])
    _assert(bool((part(feet) < 0).all() and (part(feet, (FSKIN, FCORE)) > 0).all()),
            f"feet printed {E.FACE_STOCK} mm under the datum, face-milled to it")


def test_screws():
    print("\nS3  Screws")
    s = S
    ok_hole, ok_cb, ok_col, ok_floor = True, True, True, True
    for sx in (-1, 1):
        for sz in (-1, 1):
            c = np.array([sx * s.bolt_x, 0.0, sz * s.bolt_z])
            for y in np.linspace(0.1, s.cb_floor - 0.1, 12):
                ring = c + np.stack([0.98 * s.bolt_r * np.cos(np.linspace(0, 6.28, 36)), np.full(36, y),
                                     0.98 * s.bolt_r * np.sin(np.linspace(0, 6.28, 36))], 1)
                ok_hole &= bool((part(ring) > 0).all())
                wall = c + np.array([[s.bolt_r + 0.1, y, 0.0], [-s.bolt_r - 0.1, y, 0.0]])
                ok_floor &= bool((part(wall) < 0).all())
            for y in np.linspace(s.cb_floor + 0.05, s.pad_top - 0.05, 6):
                ring = c + np.stack([(s.cb_r - 0.02) * np.cos(np.linspace(0, 6.28, 72)), np.full(72, y),
                                     (s.cb_r - 0.02) * np.sin(np.linspace(0, 6.28, 72))], 1)
                ok_cb &= bool((part(ring) > 0).all())
                ring2 = c + np.stack([(s.cb_r + 0.05) * np.cos(np.linspace(0, 6.28, 72)), np.full(72, y),
                                      (s.cb_r + 0.05) * np.sin(np.linspace(0, 6.28, 72))], 1)
                ok_cb &= bool((part(ring2) < 0).all())
            col = c + np.stack([(s.cb_r - 0.02) * np.cos(np.linspace(0, 6.28, 36))[:, None].repeat(40, 1).ravel(),
                                np.linspace(s.pad_top, s.top + 5, 40)[None].repeat(36, 0).ravel(),
                                (s.cb_r - 0.02) * np.sin(np.linspace(0, 6.28, 36))[:, None].repeat(40, 1).ravel()], 1)
            ok_col &= bool((part(col) > 0).all())
    _assert(ok_hole, f"clearance holes {E.M5_CLEAR} mm open from counterbore to bed")
    _assert(ok_cb and ok_floor, f"counterbores {E.M5_CB_D:.0f} x {E.M5_CB_DEPTH} deep, metal round the holes")
    _assert(ok_col, "column above each counterbore clear (head and hex key)")
    walls = (s.pad_hz - s.bolt_z - s.cb_r, s.pad_hx - s.cb_r, s.bolt_z - s.cb_r - s.hd)
    _assert(min(walls[:2]) >= E.MIN_WALL and walls[2] > 0.5,
            f"walls round the counterbores >= {E.MIN_WALL} mm, clear of the legs",
            f"pad {walls[0]:.1f} / {walls[1]:.1f} mm, legs {walls[2]:.1f} mm away")
    for ref, objs in ((FSCREWS, (FSKIN, FCORE)), (BEARING, (FSKIN, FCORE))):
        lo, hi = map(np.asarray, ref.sdf_bounds())
        P = lo + RNG.random((300_000, 3)) * (hi - lo)
        P = P[ev(ref, P) < -0.03]
        _assert(bool((part(P, objs) > -0.03).all()), f"{ref.name} clear of the finished part",
                f"deepest overlap {max(0.0, -part(P, objs).min()):.3f} mm")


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
    for name, f, lo, hi, n in (
            ("skin", lambda X: ev(SKIN, X), *map(np.asarray, SKIN.sdf_bounds()), 3_000_000),
            ("lattice", lambda X: part(X), *map(np.asarray, CORE.sdf_bounds()), 3_000_000)):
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


def _islands(solid):
    islands, tips = 0, 0
    for j in range(1, solid.shape[1]):
        lab, n = ndimage.label(solid[:, j, :])
        if n == 0:
            continue
        below = ndimage.binary_dilation(solid[:, j - 1, :], iterations=1)
        held = set(np.unique(lab[below & (lab > 0)]).tolist())
        size = np.bincount(lab.ravel(), minlength=n + 1)
        for c in range(1, n + 1):
            if c not in held:
                if size[c] <= 1:
                    tips += 1
                else:
                    islands += 1
    return islands, tips


def _leg_box(s, pad=0.6):
    lo = np.array([4.0, 0.0, -s.hd - pad])                  # from the bed
    hi = np.array([s.x_max + pad, s.top + pad, s.hd + pad])
    return lo, hi


def test_islands():
    print("\nS5  No islands (as built)")
    lo, hi = map(np.asarray, SKIN.sdf_bounds())
    lo[1] = 0.0                                             # layer 0 is on the bed
    P, shape = _grid(lo, hi, 0.5)
    solid = (ev(SKIN, P) < 0).reshape(shape)
    i, t = _islands(solid)
    _assert(i == 0, "skin: every layer stands on the one below", f"{i} islands, {t} one-voxel tips at 0.5 mm")
    lo, hi = _leg_box(S)
    P, shape = _grid(lo, hi, 0.2)
    solid = (part(P) < 0).reshape(shape)
    i, t = _islands(solid)
    _assert(i == 0, "skin + lattice, one leg: every layer stands on the one below",
            f"{i} islands, {t} one-voxel tips at 0.2 mm")


def test_walls():
    print("\nS6  Walls and struts")
    s = S
    n_out = np.array([s.sl, s.cl, 0.0])                     # right leg, upper face, outward
    n_in = -np.array([s.in_nx, s.in_ny, 0.0])               # inner face, outward
    ok = True
    for y in (20.0, 30.0, 40.0):
        c = np.array([s.leg_x(y), y, 0.0])
        for z in (-3.0, 0.0, 3.0):
            c[2] = z
            up = c + (0.5 * s.leg_w - (c[:2] - [0.0, s.axis_y]) @ [s.sl, s.cl]) * n_out
            down = c + (c[0] * s.in_nx + c[1] * s.in_ny - s.in_c) * n_in
            for face, n in ((up, n_out), (down, n_in)):
                into = face - n * np.linspace(0.02, s.skin - 0.02, 8)[:, None]
                ok &= bool((ev(SKIN, into) < 0).all())
    _assert(ok and s.skin >= E.MIN_WALL, f"skin {s.skin} mm through the leg wall (>= {E.MIN_WALL})")
    clo, chi = map(np.asarray, CORE.sdf_bounds())
    Q = clo + RNG.random((400_000, 3)) * (chi - clo)
    Q = Q[E.cavity(Q, s) < 0]
    r = E.strut_radius(Q, s)
    _assert(2 * r.min() >= E.MIN_STRUT, f"struts >= {E.MIN_STRUT} mm across",
            f"{2 * r.min():.2f} to {2 * r.max():.2f} mm")
    # No point of the cavity is far from a strut: the lattice fills it all.
    deep = Q[E.cavity(Q, s) < -0.5]
    gap = ev(CORE, deep).max()
    _assert(gap < 0.5 * s.cell, "lattice fills each cavity: no point further than half a cell from a strut",
            f"farthest {gap:.2f} mm (cell {s.cell:.0f} mm)")


def _sealed(objs, lo, hi, h):
    """Void components of the box that don't reach its boundary: (label
    array, their labels, lo, h)."""
    P, shape = _grid(lo, hi, h)
    void = (part(P, objs) >= 0).reshape(shape)
    lab, n = ndimage.label(void)
    edge = np.unique(np.concatenate([lab[[0, -1]].ravel(), lab[:, [0, -1]].ravel(), lab[:, :, [0, -1]].ravel()]))
    return lab, [c for c in range(1, n + 1) if c not in set(edge.tolist())]


def _void_components(objs, s, h=0.2):
    """Sealed voids in one leg (the part is symmetric). A pocket of a few
    voxels is looked at again at h / 4 round it; it counts only if it is
    still sealed there (at h a thin gap reads as solid)."""
    lo, hi = _leg_box(s, pad=1.0)
    lo[1] = -1.0
    lab, sealed = _sealed(objs, lo, hi, h)
    real, vol = 0, 0.0
    for c in sealed:
        idx = np.argwhere(lab == c)
        if len(idx) * h ** 3 > 0.1:
            real, vol = real + 1, vol + len(idx) * h ** 3
            continue
        a, b = lo + idx.min(0) * h - 0.6, lo + (idx.max(0) + 1) * h + 0.6
        lab2, sealed2 = _sealed(objs, a, b, h / 4)
        for c2 in sealed2:
            real, vol = real + 1, vol + (lab2 == c2).sum() * (h / 4) ** 3
    return real, vol


def test_powder():
    print("\nS7  Powder escape (as built)")
    n, vol = _void_components((SKIN, CORE), S)
    _assert(n == 0, "every void connects to the outside (drains under each cavity)",
            f"{n} sealed pockets ({vol:.2f} mm^3)")
    shut, _ = E.build_bracket_objects(machined=False, cutaway=False, references=False, drains=False)
    n, vol = _void_components(tuple(shut), shut[0].spec)
    _assert(n >= 1 and vol > 1000.0, "without drains the cavity is sealed (the check can fail)",
            f"{n} sealed, {vol / 1000:.1f} cm^3")


def test_against_machined():
    print("\nS8  Against the machined pedestal")
    # The frame solver against a closed-form Timoshenko cantilever.
    sec = E.solid_section(70e3, 20.0, 10.0)
    f = E.Frame()
    a = f.node((0.0, 0.0), fixed=True)
    b = f.node((0.0, 50.0))
    f.elem(a, b, sec)
    G = 70e3 / (2 * (1 + E.NU))
    k_exact = 1.0 / (50.0 ** 3 / (3 * 70e3 * sec.I) + 50.0 / (G * sec.As))
    k = f.stiffness(b)
    _assert(abs(k[0, 0] / k_exact - 1) < 1e-9 and abs(k[1, 1] / (70e3 * sec.A / 50.0) - 1) < 1e-9,
            "frame solver = closed-form cantilever (bending + shear, and axial)")

    t0 = time.time()
    c = E.compare(samples=1_000_000 if WGSL else 300_000, backend=BACKEND)
    E.print_report(c)
    p, b = c["printed"], c["baseline"]
    _assert(c["specific_stiffness_ratio"] >= 2.0, "at least 2x the stiffness per gram (weakest radial direction)",
            f"{c['specific_stiffness_ratio']:.1f}x ({time.time() - t0:.0f} s)")
    _assert(c["stiffness_ratio"] >= 1.0 and c["mass_ratio"] >= 2.0, "at least as stiff, at least 2x lighter",
            f"{c['stiffness_ratio']:.2f}x as stiff, {c['mass_ratio']:.1f}x lighter")
    lim = 0.5 * E.SEAT_H7_UM
    for r, tag in ((p, "printed"), (b, "machined")):
        _assert(r["safety_yield_c0"] >= 2.0 and r["ovalisation_um"] < lim
                and r["head_pressure"] < r["head_pressure_limit"],
                f"{tag}: yield safety at C0, seat roundness, screw head pressure",
                f"{r['safety_yield_c0']:.0f}, {r['ovalisation_um']:.1f} um < {lim:.1f}, "
                f"{r['head_pressure']:.0f} < {r['head_pressure_limit']:.0f} MPa")
    _assert(p["buckling_factor"] >= 10 and p["skin_buckling_mpa"] > 10 * p["sigma"],
            "printed legs: Euler buckling >= 10x, skin panels >= 10x the peak stress",
            f"{p['buckling_factor']:.0f}x, {p['skin_buckling_mpa']:.0f} vs {p['sigma']:.1f} MPa")
    _assert(0.05 < p["core_density"] < 0.3, "lattice relative density measured, in the Gibson-Ashby range",
            f"{p['core_density']:.3f}")


def test_lipschitz():
    print("\nS9  Lipschitz")
    h = 0.05
    for obj in (SKIN, CORE, FSKIN, FCORE, BEARING, FSCREWS):
        lo, hi = map(np.asarray, obj.sdf_bounds())
        P = lo - 2.0 + RNG.random((200_000, 3)) * (hi - lo + 4.0)
        D = RNG.normal(size=P.shape)
        D /= np.linalg.norm(D, axis=1)[:, None]
        r = np.abs(obj.sdf_numpy(P + h * D, ()) - obj.sdf_numpy(P, ())) / h
        tag = "built" if obj in BUILT else "finished"
        _assert(r.max() <= obj.LIPSCHITZ + 1e-3, f"{obj.name} ({tag}): |grad| <= {obj.LIPSCHITZ}",
                f"max {r.max():.4f}")


def test_cutaway_refs_bounds():
    print("\nS10 Cutaway, references, bounds")
    cut, sc = E.build_bracket_objects(machined=True, cutaway=True)
    skin, core, brg = cut[0], cut[1], cut[2]
    lo, hi = map(np.asarray, skin.sdf_bounds())
    P = lo + RNG.random((200_000, 3)) * (hi - lo)
    P[:, 0] = np.abs(P[:, 0]) + 0.02
    P[:, 2] = np.abs(P[:, 2]) + 0.02
    _assert(bool((ev(skin, P) > 0).all() and (ev(core, P) > 0).all() and (ev(brg, P) > 0).all()),
            "front-right quarter empty of skin, core and bearing")
    _assert(all(getattr(o, "printed", True) for o in (SKIN, CORE))
            and not any(getattr(o, "printed", True) for o in (SCREWS, BEARING, FSCREWS)),
            "skin and core printed; screws and bearing not")
    _assert(len(BUILT) == 3 and len(FINISHED) == 4
            and len(E.build_bracket_objects(references=False)[0]) == 2,
            "as built: no bearing (its bore is undersize); references=False leaves skin and core")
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
    for t in (test_parity, test_seat, test_screws, test_overhang, test_islands, test_walls, test_powder,
              test_against_machined, test_lipschitz, test_cutaway_refs_bounds):
        t0 = time.time()
        t()
        print(f"  ({time.time() - t0:.1f} s)")
    print()
    if _failures:
        print(f"{len(_failures)} failure(s)")
        sys.exit(1)
    print("All AM showcase example tests passed.")
