#!/usr/bin/env python3
"""
test_example_am_showcase.py — the printed SCARA arm link
========================================================
Example (Examples/Advanced/example_am_showcase.py):

S1   NumPy and WGSL agree for every part: as built, as finished, cut away,
     mounted, and without ports (1e-4 abs; reported)
S2   Interfaces and machining:
       - the axes are 200 mm apart and the link is 56 mm deep
       - as finished, both pilot bores are round at their H7 size through
         the whole depth (metal all round but the cable ports' openings)
       - as built, each bore lies inside a circle BORE_STOCK under its
         size, so boring cuts metal all round; its floor is that circle
       - the finished part is the printed part minus machining (nothing is
         added), and the bottom face carries FACE_STOCK under the datum
S3   Drilled holes and references:
       - as built the flanges are solid where the holes go (drilled after)
       - as finished each hole is open from the face to its full depth at
         the tap-drill size, ends in a point inside its flange, and has at
         least HOLE_WALL of metal all round
       - the actuators and the cable bundle don't intersect the finished part
S4   No printed face, inside or out, hangs out more than 45 deg from
     vertical, apart from the bed contact. Creases where two faces meet are
     lines, not area: S5 checks that they print.
S5   Every layer stands on the one below: each solid piece of a layer
     touches the layer below within one voxel (a 45 deg step). The whole
     part at 0.5 mm, and the elbow end (its keels, the cells' roof, the
     ports) at 0.25 mm.
S6   Walls and web:
       - the shaft's wall is at least its spec all round, and every wall
         at least MIN_WALL
       - the web is solid down the middle, the cells empty either side
       - the cells keep the hubs' tube walls between them and the bores
S7   Powder escape:
       - with the ports, every void in the part is connected to the outside
         (no sealed pocket)
       - without them, the cells are sealed: the check can fail
S8   Against the link milled from plate:
       - the cantilever integrator reproduces the closed-form Timoshenko
         cantilever, the box section its closed form, the I-section its
         closed form (and Vlasov twist tends to St Venant for a long
         member), and a sampled section of the shaft its thin-walled area
       - the milled link is as stiff as the printed one in sag, twist and
         in-plane bending, and no wall of it is thinner than MILL_MIN_WALL
       - the stated headline holds: mass within 10 % either way (a tie);
         the printed link's twist at least 10x the milled one's if the
         hubs let the I-section warp; a lower peak stress printed
       - every structural check passes: yield safety >= 3, panel buckling
         over 10x the bending stress, screw head pressure under p_G
S9   Each part's measured Lipschitz constant is at most its declared one
S10  Mounting, cutaway and references:
       - mounted, the part is the print-frame part rotated
       - the cutaway window is empty of the link, and the cable shows in it
       - the references aren't printed; the as-built part has nothing
         mounted on it
       - every part is empty outside its bounds
S11  --render sets the full look: path traced, no bed, box or floor, the
     link anodised and cut away, the actuators translucent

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

HOLE_WALL = 2.0                          # metal round each drilled hole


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
MOUNTED, SM = E.build_link_objects(machined=True, cutaway=True, mounted=True)
LINK = BUILT[0]
FLINK, ACTUATORS, CABLE = FINISHED


def ev(obj, P):
    """The part's field: WGSL where there's an adapter (fast), NumPy otherwise."""
    P = np.asarray(P, np.float64).reshape(-1, 3)
    if not WGSL:
        return np.concatenate([obj.sdf_numpy(P[i:i + 1_000_000], ()) for i in range(0, max(len(P), 1), 1_000_000)])
    return np.concatenate([np.asarray(obj.evaluate(P[i:i + 2_000_000], backend="wgsl"), np.float64)
                           for i in range(0, max(len(P), 1), 2_000_000)])


def _grid(lo, hi, h):
    axes = [np.arange(lo[a] + 0.5 * h, hi[a], h) for a in range(3)]
    P = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    return P, tuple(len(a) for a in axes)


def _grad(f, P, h=1e-3):
    return np.stack([(f(P + h * e) - f(P - h * e)) / (2 * h) for e in np.eye(3)], 1)


def _ring(yc, r, z, n=720, deg=None):
    """Points on a circle round a joint axis (print frame), at depth z."""
    t = np.radians(deg) if deg is not None else np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.stack([r * np.cos(t), yc + r * np.sin(t), np.full(len(t), z)], 1)


def test_parity():
    print("\nS1  NumPy vs WGSL")
    if not WGSL:
        print("  (no wgpu adapter: skipped)")
        return
    cut, _ = E.build_link_objects(machined=True, cutaway=True)
    shut, _ = E.build_link_objects(machined=False, ports=False)
    for objs, tag in ((BUILT, "built"), (FINISHED, "finished"), (cut, "cut away"), (MOUNTED, "mounted, cut away"),
                      (shut, "no ports")):
        for obj in objs:
            lo, hi = map(np.asarray, obj.sdf_bounds())
            P = lo - 2.0 + RNG.random((150_000, 3)) * (hi - lo + 4.0)
            a = obj.sdf_numpy(P, ())
            b = np.asarray(obj.evaluate(P, backend="wgsl"), np.float64)
            err = np.abs(a - b)
            flips = int(((a < 0) != (b < 0))[np.abs(a) > 1e-4].sum())
            _assert(isinstance(obj, CustomSDF) and err.max() < 1e-4 and flips == 0, f"{obj.name} ({tag})",
                    f"max |diff| {err.max():.1e}, {flips} sign flips")


def test_interfaces():
    print("\nS2  Interfaces and machining stock")
    s = SF
    _assert(abs(s.L - 200.0) < 1e-9 and abs(s.depth - 56.0) < 1e-9 and abs(s.ye - s.ys - s.L) < 1e-9,
            "axes 200 mm apart, link 56 mm deep")
    zs = np.linspace(s.z0 + 0.05, s.z1 - 0.05, 12)
    for name, yc, seat, r0 in (("shoulder", s.ys, s.seat_s, s.bore_s), ("elbow", s.ye, s.seat_e, s.bore_e)):
        inside = np.concatenate([_ring(yc, seat - 0.02, z) for z in zs])
        outside = np.concatenate([_ring(yc, seat + 0.02, z) for z in zs])
        port = E.ports(outside, s) < 0.05
        _assert(bool((ev(FLINK, inside) > 0).all() and (ev(FLINK, outside[~port]) < 0).all()),
                f"{name} bore {2 * seat:.0f} H7, round through the depth, metal all round but the ports",
                f"{100 * port.mean():.1f}% of the circle opens into the ports")
        zb = np.linspace(S.zs + 0.05, S.z1 - 0.05, 12)
        # As built: inside the undersize circle everywhere; its floor (below
        # where the pointed roof starts, 10 deg under the axis) on it.
        out_b = np.concatenate([_ring(yc, r0 + 0.02, z) for z in zb])
        out_b = out_b[E.ports(out_b, S) > 0.05]
        floor = np.concatenate([_ring(yc, r0 - 0.02, z, deg=np.linspace(-165, -15, 151)) for z in zb])
        floor = floor[E.ports(floor, S) > 0.05]
        _assert(bool((ev(LINK, out_b) < 0).all() and (ev(LINK, floor) > 0).all()),
                f"{name} bore printed inside a circle {E.BORE_STOCK} mm under size, floored on it "
                "(boring cuts metal all round)")

    lo, hi = map(np.asarray, LINK.sdf_bounds())
    P = lo + RNG.random((1_500_000, 3)) * (hi - lo)
    fin = ev(FLINK, P) < -1e-4
    built = ev(LINK, P) < 1e-4
    _assert(bool(built[fin].all()), "finished part = printed part minus machining (nothing added)",
            f"{int((fin & ~built).sum())} points added")
    # The face: under both flanges, between the bore and the bolts.
    face = []
    for yc, seat, rb in ((s.ys, s.seat_s, s.rb_s), (s.ye, s.seat_e, s.rb_e)):
        r = 0.5 * (seat + rb - s.tap_r)
        for z in (s.zs + 0.1, s.z0 - 0.1, s.z0 + 0.1):
            face.append(_ring(yc, r, z, n=48))
    stock, datum = np.concatenate([face[0], face[1], face[3], face[4]]), np.concatenate([face[2], face[5]])
    _assert(bool((ev(LINK, stock) < 0).all() and (ev(FLINK, stock) > 0).all() and (ev(FLINK, datum) < 0).all()),
            f"bottom printed {E.FACE_STOCK} mm under the datum, face-milled to it, both flanges")


def _hole_centres(s):
    """(x, y) of every drilled hole, print frame."""
    out = []
    for yc, rb, n in ((s.ys, s.rb_s, s.n_s), (s.ye, s.rb_e, s.n_e)):
        for k in range(n):
            a = math.pi / n + 2 * math.pi * k / n
            out.append(np.array([rb * math.sin(a), yc + rb * math.cos(a)]))
    return out


def test_holes_refs():
    print("\nS3  Drilled holes, references")
    s = SF
    ok_solid, ok_open, ok_wall, ok_point = True, True, True, True
    t = np.linspace(0, 2 * np.pi, 36, endpoint=False)
    z_full = s.z0 + E.M4_ENGAGE
    for c in _hole_centres(s):
        axis = np.stack([np.full(10, c[0]), np.full(10, c[1]), np.linspace(S.zs + 0.05, s.tap_apex, 10)], 1)
        ok_solid &= bool((ev(LINK, axis) < 0).all())
        for z in np.linspace(s.z0 + 0.05, z_full - 0.05, 10):
            ring = np.stack([c[0] + 0.97 * s.tap_r * np.cos(t), c[1] + 0.97 * s.tap_r * np.sin(t), np.full(36, z)], 1)
            ok_open &= bool((ev(FLINK, ring) > 0).all())
            for r in np.linspace(s.tap_r + 0.05, s.tap_r + HOLE_WALL, 4):
                ring = np.stack([c[0] + r * np.cos(t), c[1] + r * np.sin(t), np.full(36, z)], 1)
                ok_wall &= bool((ev(FLINK, ring) < 0).all())
        above = np.array([[c[0], c[1], s.tap_apex + 0.05], [c[0], c[1], s.zf - 0.3],
                          [c[0] + 0.6 * s.tap_r, c[1], z_full + 0.4 * s.tap_r * s.tap_c / s.tap_s + 0.05]])
        ok_point &= bool((ev(FLINK, above) < 0).all())
    n = len(_hole_centres(s))
    _assert(ok_solid, f"as built, the flanges are solid where the {n} holes go (drilled after)")
    _assert(ok_open, f"{n} holes {E.M4_TAP_DRILL} mm, open {E.M4_ENGAGE:.0f} mm up from the face")
    _assert(ok_wall, f">= {HOLE_WALL} mm of metal round each hole, over its whole depth")
    _assert(ok_point, f"each hole ends in a {E.DRILL_POINT_DEG:.0f} deg point inside its flange")
    for ref in (ACTUATORS, CABLE):
        lo, hi = map(np.asarray, ref.sdf_bounds())
        P = lo + RNG.random((600_000, 3)) * (hi - lo)
        P = P[ev(ref, P) < -0.03]
        d = ev(FLINK, P)
        _assert(bool((d > -0.03).all()), f"{ref.name} clear of the finished part",
                f"deepest overlap {max(0.0, -d.min()):.3f} mm")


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
    f = lambda X: ev(LINK, X)
    P = _surface(f, *map(np.asarray, LINK.sdf_bounds()), 8_000_000)
    P = P[P[:, 1] > 0.05]                                       # bed contact
    g = _grad(f, P)
    gm = np.linalg.norm(g, axis=1)
    face = gm > 0.97                        # on a crease the central difference averages two faces
    nrm = g[face] / gm[face, None]
    bad = nrm[:, 1] < -(limit + 0.01)
    worst = math.degrees(math.acos(min(1.0, -nrm[:, 1].min())))
    _assert(bad.sum() == 0, f"no face hangs out past {E.PRINT_LIMIT_DEG:.0f} deg",
            f"{len(nrm)} faces sampled, steepest ceiling {worst:.1f} deg from straight down, "
            f"{100 * (1 - face.mean()):.1f}% on creases")
    cav = E.cavity(P, S)
    inside = face & (np.abs(cav) < 0.5)
    _assert(inside.sum() > 1000, "the cells' walls and roofs are among the faces checked",
            f"{int(inside.sum())} points")


def _layers(solid, open_lo=()):
    """Pieces of a layer that don't touch the layer below within one voxel.
    `open_lo` lists axes (0 or 2) where the grid cuts the part at its low
    side: a piece touching that side may stand on metal outside the grid,
    so it isn't counted. Returns (pieces, one-voxel tips)."""
    islands, tips = 0, 0
    for j in range(1, solid.shape[1]):
        lab, n = ndimage.label(solid[:, j, :])
        if n == 0:
            continue
        below = ndimage.binary_dilation(solid[:, j - 1, :], structure=np.ones((3, 3), bool))
        held = set(np.unique(lab[below & (lab > 0)]).tolist())
        if 0 in open_lo:
            held |= set(np.unique(lab[0]).tolist())
        if 2 in open_lo:
            held |= set(np.unique(lab[:, 0]).tolist())
        size = np.bincount(lab.ravel(), minlength=n + 1)
        for c in range(1, n + 1):
            if c not in held:
                if size[c] <= 1:
                    tips += 1
                else:
                    islands += 1
    return islands, tips


def test_support():
    print("\nS5  Every layer stands on the one below (as built)")
    lo, hi = map(np.asarray, LINK.sdf_bounds())
    lo[1] = 0.0                                             # layer 0 is on the bed
    P, shape = _grid(lo, hi, 0.5)
    i, t = _layers((ev(LINK, P) < 0).reshape(shape))
    _assert(i == 0, "whole part", f"{i} unsupported pieces, {t} one-voxel tips at 0.5 mm")
    # From under the elbow flange's keel (whose tip is inside the shaft),
    # so the first layer is the shaft's, standing on what is below it.
    lo = np.array([lo[0], S.ye - S.rf_e / S.cp - 12.0, lo[2]])
    P, shape = _grid(lo, hi, 0.25)
    i, t = _layers((ev(LINK, P) < 0).reshape(shape))
    _assert(i == 0, "elbow end: its keels on the web, the cells' roof, the ports",
            f"{i} unsupported pieces, {t} one-voxel tips at 0.25 mm")


def test_walls():
    print("\nS6  Walls and web")
    s = S
    # Clear of the flanges and the elbow's keels, where the walls only thicken.
    y_lo, y_hi = s.ys + s.rf_s + s.t_h + 3.0, s.ye - (s.rf_e + s.t_h) / s.cp - 5.0
    ok, thin = True, 99.0
    for y in np.linspace(y_lo, y_hi, 7):
        a, b, t = float(s.half_width(y)), float(s.half_depth(y)), float(s.wall(y))
        thin = min(thin, t)
        u = np.linspace(0.05, t - 0.05, 6)
        for sx in (-1.0, 1.0):                              # side walls, across
            ok &= bool((ev(LINK, np.stack([sx * (a - u), np.full(6, y), np.full(6, s.zc)], 1)) < 0).all())
        xf = 0.5 * (0.5 * s.tw + a * (1 - s.rc))            # on the faces' flat, inside the corners
        for sz in (-1.0, 1.0):                              # faces, over each cell
            for x in (-xf, xf):
                ok &= bool((ev(LINK, np.stack([np.full(6, x), np.full(6, y), s.zc + sz * (b - u)], 1)) < 0).all())
    _assert(ok and thin >= E.MIN_WALL and s.tw >= E.MIN_WALL,
            f"shaft walls at least their spec all round ({s.t_s} to {s.t_e} mm), web {s.tw} mm, all >= {E.MIN_WALL}")
    ok = True
    for y in np.linspace(y_lo, y_hi, 9):
        b, t = float(s.half_depth(y)), float(s.wall(y))
        zz = s.zc + np.linspace(-(b - t) + 0.5, b - t - 0.5, 9)
        web = np.stack([np.full(9, 0.5 * s.tw - 0.05), np.full(9, y), zz], 1)
        cells = np.concatenate([np.stack([np.full(9, sx * (0.5 * s.tw + 0.3)), np.full(9, y), zz], 1) for sx in (-1, 1)])
        ok &= bool((ev(LINK, web) < 0).all() and (ev(LINK, web * [-1, 1, 1]) < 0).all() and (ev(LINK, cells) > 0).all())
    _assert(ok, "web solid down the middle, the two cells empty either side")
    lo, hi = map(np.asarray, LINK.sdf_bounds())
    Q = lo + RNG.random((2_000_000, 3)) * (hi - lo)
    Q = Q[E.cavity(Q, SF) < 0]
    gap = float(E.bores(Q, SF).min())
    _assert(gap >= min(s.ro_s - s.seat_s, s.ro_e - s.seat_e), "the cells keep the hubs' tube walls off the bores",
            f"nearest {gap:.1f} mm")


def _sealed_half(objs, s, h):
    """Sealed voids in the x >= 0 half (the part is symmetric about x = 0).
    The x = 0 face isn't a way out: a void that only reaches it meets its
    own mirror image there, which is just as sealed. Returns (labels, the
    sealed components, lo)."""
    lo = np.array([0.0, -1.0, s.zs - 1.0])
    hi = np.array([s.r_max + 1.0, s.ye + s.rf_e + 1.0, s.z1 + 1.0])
    P, shape = _grid(lo, hi, h)
    d = np.min([ev(o, P) for o in objs], axis=0)
    void = (d >= 0).reshape(shape)
    lab, n = ndimage.label(void)
    edge = np.unique(np.concatenate([lab[-1].ravel(), lab[:, [0, -1]].ravel(), lab[:, :, [0, -1]].ravel()]))
    return lab, [c for c in range(1, n + 1) if c not in set(edge.tolist())], lo


def _void_components(objs, s, h=0.4):
    """Sealed voids. A pocket of a few voxels is looked at again at h / 4
    round it; it counts only if it is still sealed there (at h a thin gap
    reads as solid) and more than one voxel across."""
    lab, sealed, lo = _sealed_half(objs, s, h)
    real, vol = 0, 0.0
    for c in sealed:
        idx = np.argwhere(lab == c)
        if len(idx) * h ** 3 > 0.1:
            real, vol = real + 1, vol + len(idx) * h ** 3
            continue
        a, b = lo + idx.min(0) * h - 0.6, lo + (idx.max(0) + 1) * h + 0.6
        P, shape = _grid(a, b, h / 4)
        void = (np.min([ev(o, P) for o in objs], axis=0) >= 0).reshape(shape)
        lab2, n2 = ndimage.label(void)
        edge = set(np.unique(np.concatenate([lab2[[0, -1]].ravel(), lab2[:, [0, -1]].ravel(),
                                             lab2[:, :, [0, -1]].ravel()])).tolist())
        for c2 in range(1, n2 + 1):
            if c2 not in edge and (np.ptp(np.argwhere(lab2 == c2), 0) > 0).any():
                real, vol = real + 1, vol + (lab2 == c2).sum() * (h / 4) ** 3
    return real, vol


def test_powder():
    print("\nS7  Powder escape (as built)")
    n, vol = _void_components(BUILT, S)
    _assert(n == 0, "every void connects to the outside (the ports drain the cells into the bores)",
            f"{n} sealed pockets ({vol:.2f} mm^3)")
    shut, ss = E.build_link_objects(machined=False, ports=False)
    n, vol = _void_components(shut, ss)
    _assert(n >= 1 and vol > 1000.0, "without the ports the cells are sealed (the check can fail)",
            f"{n} sealed, {2 * vol / 1000:.1f} cm^3")


def test_against_milled():
    print("\nS8  Against the milled link")
    E_, L = 70e3, 120.0
    sec = E.box_section(E_, 40.0, 20.0, 2.0)
    G = E_ / (2 * (1 + E.NU))
    k_v, k_h, k_t = E.cantilever([sec] * 201, np.linspace(0.0, L, 201), L)
    exact_v = 1.0 / (L ** 3 / (3 * E_ * sec.I_v) + L / (G * sec.As_v))
    exact_h = 1.0 / (L ** 3 / (3 * E_ * sec.I_h) + L / (G * sec.As_h))
    _assert(abs(k_v / exact_v - 1) < 1e-4 and abs(k_h / exact_h - 1) < 1e-4 and abs(k_t / (G * sec.J / L) - 1) < 1e-9,
            "cantilever integrator = closed-form Timoshenko cantilever (both planes) and twist",
            f"k_v {k_v / exact_v - 1:+.1e}, k_h {k_h / exact_h - 1:+.1e}")
    I_v = (20 * 40 ** 3 - 16 * 36 ** 3) / 12
    J = 4 * (38 * 18) ** 2 * 2 / (2 * (38 + 18))
    _assert(abs(sec.I_v / I_v - 1) < 1e-12 and abs(sec.J / J - 1) < 1e-12 and abs(sec.A - (800 - 576)) < 1e-9,
            "box section = closed form (area, I, Bredt J)")
    # A sampled section at mid-span against the thin-walled shaft: outer
    # rounded rectangle minus the inner one, plus the web.
    y = SF.ys + 0.5 * SF.L
    sc = E.section_at(SF, y, h=0.05)
    a, b, t = float(SF.half_width(y)), float(SF.half_depth(y)), float(SF.wall(y))
    rr = lambda a, b, r: 4 * a * b - (4 - math.pi) * r * r
    A = rr(a, b, SF.rc * a) - rr(a - t, b - t, SF.rc * a - t) + SF.tw * 2 * (b - t)
    _assert(abs(sc.A / A - 1) < 0.01, "sampled section at mid-span = thin-walled shaft's area",
            f"{sc.A:.1f} vs {A:.1f} mm^2")

    # I-section against its closed form, and Vlasov against St Venant.
    i = E.i_section(E_, 56.0, 40.0, 4.0, 3.0)
    _assert(abs(i.A - (2 * 40 * 4 + 48 * 3)) < 1e-9
            and abs(i.I_v / ((40 * 56 ** 3 - 37 * 48 ** 3) / 12) - 1) < 1e-12
            and abs(i.J / ((2 * 40 * 4 ** 3 + 48 * 3 ** 3) / 3) - 1) < 1e-12,
            "I-section = closed form (area, I, St Venant J)")
    long_ = E.open_twist(i, 1e5) / E.open_twist(i, 1e5, restrained=False)
    short = E.open_twist(i, 138.0) / E.open_twist(i, 138.0, restrained=False)
    _assert(abs(long_ - 1) < 0.01 and short > 5.0, "Vlasov twist -> St Venant when long, many times stiffer when short",
            f"x{long_:.3f} at 100 m, x{short:.1f} at 138 mm")

    t0 = time.time()
    c = E.compare(samples=1_500_000 if WGSL else 400_000, backend=BACKEND)
    E.print_report(c)
    p, b = c["printed"], c["baseline"]
    _assert(max(c["k_v_ratio"], c["k_t_ratio"], c["k_h_ratio"]) <= 1.0 + 1e-9
            and min(b["dims"][1:]) >= E.MILL_MIN_WALL,
            "milled link as stiff as the printed in sag, twist and in-plane, walls >= MILL_MIN_WALL",
            f"printed/milled {c['k_v_ratio']:.2f}, {c['k_t_ratio']:.2f}, {c['k_h_ratio']:.2f}; dims {b['dims']}")
    _assert(abs(c["mass_ratio"] - 1.0) <= 0.10, "mass a tie (within 10 %)",
            f"{p['mass_g']:.0f} g vs {b['mass_g']:.0f} g ({time.time() - t0:.0f} s)")
    _assert(c["twist_free_ratio"] >= 10.0, "printed twist >= 10x the milled one's if its hubs let it warp",
            f"{c['twist_free_ratio']:.0f}x")
    _assert(p["sigma"] < b["sigma"], "lower peak stress printed", f"{p['sigma']:.1f} vs {b['sigma']:.1f} MPa")
    for r, tag in ((p, "printed"), (b, "milled")):
        _assert(r["safety_yield"] >= 3.0 and r["head_pressure"] < r["head_pressure_limit"],
                f"{tag}: yield safety, screw head pressure",
                f"{r['safety_yield']:.0f}, {r['head_pressure']:.0f} < {r['head_pressure_limit']:.0f} MPa")
    _assert(p["buckling_margin"] > 10.0, "printed walls: the widest flat panel buckles at > 10x its bending stress",
            f"{p['buckling_margin']:.0f}x")


def test_lipschitz():
    print("\nS9  Lipschitz")
    h = 0.05
    for objs, tag in ((BUILT, "built"), (FINISHED, "finished"), (MOUNTED, "mounted")):
        for obj in objs:
            lo, hi = map(np.asarray, obj.sdf_bounds())
            P = lo - 2.0 + RNG.random((400_000, 3)) * (hi - lo + 4.0)
            D = RNG.normal(size=P.shape)
            D /= np.linalg.norm(D, axis=1)[:, None]
            r = np.abs(obj.sdf_numpy(P + h * D, ()) - obj.sdf_numpy(P, ())) / h
            _assert(r.max() <= obj.LIPSCHITZ + 1e-3, f"{obj.name} ({tag}): |grad| <= {obj.LIPSCHITZ}",
                    f"max {r.max():.4f}")


def test_mount_cutaway_refs_bounds():
    print("\nS10 Mounting, cutaway, references, bounds")
    whole, sw = E.build_link_objects(machined=True, mounted=True, references=False)
    lo, hi = map(np.asarray, whole[0].sdf_bounds())
    P = lo + RNG.random((300_000, 3)) * (hi - lo)
    q = np.stack([P[:, 2], P[:, 0] + sw.ys, P[:, 1]], 1)
    _assert(float(np.abs(ev(whole[0], P) - ev(FLINK, q)).max()) < 1e-4,
            "mounted = the print-frame part rotated (face down, along X)")
    link, act, cable = MOUNTED
    s = SM
    lo, hi = map(np.asarray, link.sdf_bounds())
    P = lo + RNG.random((400_000, 3)) * (hi - lo)
    P[:, 0] = s.cut_lo - s.ys + 0.02 + RNG.random(len(P)) * (s.cut_hi - s.cut_lo - 0.04)
    P[:, 2] = s.cut_x + 0.02 + RNG.random(len(P)) * (hi[2] - s.cut_x)
    shown = (ev(cable, P) < 0).sum()
    _assert(bool((ev(link, P) > 0).all()) and shown > 100, "cutaway window empty of the link, the cable in it",
            f"{shown} cable points in the window")
    _assert(getattr(LINK, "printed", True) and getattr(FLINK, "printed", True)
            and not any(getattr(o, "printed", True) for o in (ACTUATORS, CABLE)),
            "the link printed; actuators and cable bundle not")
    _assert(len(BUILT) == 1 and len(FINISHED) == 3 and len(whole) == 1,
            "as built: nothing mounted (the face has stock on it); references=False leaves the link")
    ok = True
    for obj in BUILT + FINISHED + MOUNTED:
        lo, hi = map(np.asarray, obj.sdf_bounds())
        P = lo + RNG.random((30_000, 3)) * (hi - lo)
        face = RNG.integers(0, 3, len(P))
        side = RNG.integers(0, 2, len(P))
        P[np.arange(len(P)), face] = np.where(side == 0, lo[face] - 0.05, hi[face] + 0.05)
        ok &= bool(obj.sdf_numpy(P, ()).min() > 0)
    _assert(ok, "every part empty outside its bounds")


def test_render_setup():
    print("\nS11 --render")
    seen = {}

    def fake_save(self, path, **kw):
        seen.update(mode=self.render_mode, bbox=self.show_bbox, floor=self.show_floor, bv=self.build_volume,
                    objs=list(self.objects), **kw)

    orig = E.Scene.save_image
    E.Scene.save_image = fake_save
    try:
        E.render("unused.png", quick=True)
    finally:
        E.Scene.save_image = orig
    _assert(seen.get("mode") == "full" and not seen["bbox"] and not seen["floor"] and seen["bv"] is None,
            "full look, no bed, bounding box or floor")
    link, act = seen["objs"][0], seen["objs"][1]
    _assert(link.material is E.ANODISED_LINK and link.spec.cutaway and act.material.alpha < 0.5,
            "the link anodised and cut away, the actuators translucent")


if __name__ == "__main__":
    print(f"backend: {BACKEND}")
    for t in (test_parity, test_interfaces, test_holes_refs, test_overhang, test_support, test_walls, test_powder,
              test_against_milled, test_lipschitz, test_mount_cutaway_refs_bounds, test_render_setup):
        t0 = time.time()
        t()
        print(f"  ({time.time() - t0:.1f} s)")
    print()
    if _failures:
        print(f"{len(_failures)} failure(s)")
        sys.exit(1)
    print("All AM showcase example tests passed.")
