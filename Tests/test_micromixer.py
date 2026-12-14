#!/usr/bin/env python3
"""
test_micromixer.py — the multilamination micromixer chip
===========================================================
Example (Examples/Advanced/example_micromixer.py):

S1  Every part is a CustomSDF (it has an IR form); its WGSL and NumPy formulas
    agree (2e-5, no sign flips); it is positive outside the bounds it reports
S2  Every port opens into its own fluid: each inlet seat into its stem, the
    outlet's crowned port into the outlet bore; each inlet seat is a flat
    resin ring; the outlet port is on the inlets' axis, in the bottom face.
    Every port's thread is printed: right-hand, 28 tpi, the UN groove's
    width, its full length
S3  Each fluid reaches all its slots from its own port (voxel flood fill of
    that fluid alone), and every slot opens on the channel face, alternating
    sample and reagent with the reagent's half slots at the walls
S4  The circuits are sealed from each other: at least MIN_WALL of resin
    between the sample and the reagent everywhere above the knife edges,
    and resin between them (> 0) down to the channel face
S5  Printable sizes: every tube at least MIN_CHANNEL across, every slot at
    least MIN_CHANNEL wide above its knife edge, at least CHIP_EDGE of resin
    round the fluid at the chip's sides, every branch within SLOPE of vertical,
    at least MIN_WALL between the snake's legs
S6  No ceiling overhangs more than 45 deg (sampled faces of the whole cavity:
    fluid and ports), except the threads' flanks, which are the UN form's
    own 30 deg and no flatter. Creases (knife edges, the crotch of a fork, the
    bore meeting the channel) are lines, not area: excluded and counted
S7  No islands: every layer of the chip stands on the layer below (within a
    45 deg step)
S8  No sealed pockets: every open voxel inside the chip connects to a port,
    so uncured resin drains and the chip can be flushed
S9  The headline: at least 2x shorter to 99 % mixed than the PEEK tee and
    0.5 x 0.5 mm channel at the same flow (still 2x with every stripe 3x
    thicker than modelled), the snake long enough to mix with every stripe
    STRIPE_MARGIN thicker, and every stripe within 1 % of its share from
    the tree networks (5 % printed 25 um fat)
S10 Every part's field is LIPSCHITZ-Lipschitz, so the tracer can't tunnel
S11 export_stl gives the same mesh on NumPy and the GPU (a sample on a flat
    face counts as outside on both)

Run:
    python Tests/run_tests.py micromixer
    python Tests/test_micromixer.py
"""

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "Examples" / "Advanced"))

import numpy as np
from scipy import ndimage

import example_micromixer as E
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
OBJS, D = E.build_objects()
A, B, M, CHIP = OBJS
RNG = np.random.default_rng(7)


def ev(obj, P):
    """The part's field: WGSL where there's an adapter (fast), NumPy otherwise; in chunks."""
    P = np.asarray(P, np.float64).reshape(-1, 3)
    return np.concatenate([np.asarray(obj.evaluate(P[i:i + 1_000_000], backend=BACKEND), np.float64)
                           for i in range(0, len(P), 1_000_000)]) if len(P) else np.zeros(0)


def grid(lo, hi, h):
    axes = [np.arange(lo[a] + 0.5 * h, hi[a], h) for a in range(3)]
    P = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    return P, tuple(len(a) for a in axes), axes


def cavity(P):
    return CHIP.cavity(P[:, 0], P[:, 1], P[:, 2])


def test_parity_bounds():
    print("\nS1  CustomSDF, WGSL = NumPy, bounds")
    for o in OBJS:
        _assert(isinstance(o, CustomSDF) and o.to_ir() is not None,
                f"{o.name}: a CustomSDF with an IR form")
        lo, hi = map(np.asarray, o.sdf_bounds())
        if WGSL:
            P = lo - 1.0 + RNG.random((200_000, 3)) * (hi - lo + 2.0)
            a = np.asarray(o.evaluate(P, backend="numpy"), np.float64)
            b = np.asarray(o.evaluate(P, backend="wgsl"), np.float64)
            err = np.abs(a - b)
            flips = int(((a < 0) != (b < 0))[np.abs(a) > 1e-4].sum())
            _assert(err.max() < 2e-5 and flips == 0, f"{o.name}: formulas agree",
                    f"max |diff| {err.max():.1e}, {flips} sign flips")
        P = lo + RNG.random((40_000, 3)) * (hi - lo)
        face = RNG.integers(0, 3, len(P))
        side = RNG.integers(0, 2, len(P))
        P[np.arange(len(P)), face] = np.where(side == 0, lo[face] - 0.05, hi[face] + 0.05)
        _assert(np.asarray(o.evaluate(P, backend="numpy")).min() > 0.0, f"{o.name}: positive outside its bounds")
    if not WGSL:
        print("  [SKIP] no wgpu adapter: parity skipped")


def test_ports():
    print("\nS2  Ports")
    for part, t in ((A, D.A), (B, D.B)):
        below = np.array([[t.x, D.y_seat - 0.3, t.z_port]])
        _assert(ev(part, below)[0] < -0.3 * t.stem_r and ev(CHIP, below)[0] > 0,
                f"{t.name} port seat opens into its stem")
        other = B if part is A else A
        _assert(ev(other, below)[0] > E.MIN_WALL, f"{t.name} port is not the other fluid's")
        # the seat: a flat resin ring between the stem and the pilot wall, just under the seat plane
        th = RNG.random(4000) * 2 * math.pi
        rr = t.stem_r + 0.1 + RNG.random(4000) * (E.THREAD_R - t.stem_r - 0.2)
        P = np.stack([t.x + rr * np.cos(th), np.full_like(th, D.y_seat - 0.05), t.z_port + rr * np.sin(th)], 1)
        Pab = P + [0, 0.1, 0]
        _assert(bool((ev(CHIP, P) < 0).all() and (ev(CHIP, Pab) > 0).all()), f"{t.name} seat is a flat resin ring")
    # the outlet: an open path straight up the axis from the bottom face, through the pilot and the bore, into
    # the narrow channel
    ys = np.linspace(D.y_bot + 0.05, D.y_out + 0.2, 400)
    col = np.stack([np.zeros_like(ys), ys, np.zeros_like(ys)], 1)
    _assert(bool((ev(CHIP, col) > 0).all()), "outlet pilot opens into the outlet bore, on into the narrow channel")
    _assert(ev(M, np.array([[0.0, D.y_oseat - 0.2, 0.0]]))[0] < -0.2, "the bore reaches the port's finished floor")
    # resin round the bore just above the finished floor, so facing the floor flat leaves a seat
    th = RNG.random(4000) * 2 * math.pi
    rr = E.OUT_BORE_R + 0.1 + RNG.random(4000) * (E.THREAD_R - E.OUT_BORE_R - 0.2)
    P = np.stack([rr * np.cos(th), np.full_like(th, D.y_oseat + 0.05), rr * np.sin(th)], 1)
    _assert(bool((ev(CHIP, P) < 0).all()), "resin round the bore above the outlet's finished floor")
    # every port's pilot is open to the outside, and the outlet sits on the inlets' axis (between them)
    for t in (D.A, D.B):
        _assert(ev(CHIP, np.array([[t.x, D.y_top - 0.05, t.z_port]]))[0] > 0, f"{t.name} pilot opens on the top face")
    _assert(ev(CHIP, np.array([[0.0, D.y_bot + 0.05, 0.0]]))[0] > 0, "outlet pilot opens on the bottom face")
    mid = 0.5 * np.array([D.A.x + D.B.x, D.A.z_port + D.B.z_port])
    _assert(bool(np.allclose(mid, 0.0)), "outlet on the inlets' axis", f"inlets centred on (x, z) = {mid}")
    # the threads, read along a line at mid-flank in each port: groove runs one pitch apart, the UN groove's width
    # there, from the face to the full length, and right-hand (a quarter turn on, a quarter pitch deeper)
    r_mid = 0.5 * (E.THREAD_R + E.MAJOR_R)
    want_w = 2 * (E.PITCH / 16 + (E.MAJOR_R - r_mid) * math.tan(math.radians(30))) \
        + 2 * E.THREAD_CLR / math.cos(math.radians(30))
    for name, frame, full in (("sample", _inlet_frame(D.A), E.THREAD_L), ("reagent", _inlet_frame(D.B), E.THREAD_L),
                              ("outlet", _outlet_frame(), D.out_thread_l)):
        a = np.linspace(0.05, full + 1.5, 20001)
        runs = {}
        for th in (0.0, 0.5 * math.pi):
            open_ = cavity(frame(a, r_mid, th)) < 0
            edges = np.flatnonzero(np.diff(open_.astype(np.int8)))
            starts = [e for e in edges if not open_[e]]
            ends = [e for e in edges if open_[e]]
            pairs = []
            k = 0
            for s0 in starts:
                while k < len(ends) and ends[k] <= s0:
                    k += 1
                if k < len(ends):
                    pairs.append((a[s0], a[ends[k]]))
            runs[th] = pairs
        c0 = np.array([0.5 * (u + v) for u, v in runs[0.0]])
        w0 = np.array([v - u for u, v in runs[0.0]])
        c1 = np.array([0.5 * (u + v) for u, v in runs[0.5 * math.pi]])
        sp = np.diff(c0[:-1])                                # the last groove is cut short by its end
        last = (runs[0.0][-1][1] if runs[0.0] else 0.0)
        _assert(len(sp) >= 2 and np.abs(sp - E.PITCH).max() < 0.01, f"{name}: thread 28 tpi",
                f"{len(c0)} grooves, spacing {sp.min():.3f} to {sp.max():.3f} vs {E.PITCH:.3f} mm" if len(sp) else
                "no grooves")
        _assert(len(w0) and np.abs(w0[:-1] - want_w).max() < 0.02, f"{name}: the UN groove's width at mid-flank",
                f"{w0[:-1].min():.3f} to {w0[:-1].max():.3f} vs {want_w:.3f} mm" if len(w0) > 1 else "")
        shift = (c1[0] - c0[0]) % E.PITCH if len(c1) and len(c0) else -1
        _assert(abs(shift - E.PITCH / 4) < 0.01, f"{name}: right-hand",
                f"a quarter turn on, {shift:.3f} mm deeper (a quarter pitch is {E.PITCH / 4:.3f})")
        _assert(last >= full - 0.1, f"{name}: {full:.1f} mm of full thread", f"grooves to {last:.2f} mm deep")


def _inlet_frame(t):
    """Points at depth a from an inlet's face, radius r and angle th right-handed about -y (the way it screws in)."""
    def f(a, r, th):
        a = np.asarray(a, float)
        return np.stack([t.x + r * math.cos(th) + 0 * a, D.y_top - a, t.z_port + r * math.sin(th) + 0 * a], 1)
    return f


def _outlet_frame():
    """The same for the outlet, right-handed about +y."""
    def f(a, r, th):
        a = np.asarray(a, float)
        return np.stack([r * math.sin(th) + 0 * a, D.y_bot + a, r * math.cos(th) + 0 * a], 1)
    return f


def test_reach_and_slots():
    print("\nS3  Each fluid reaches its slots; the slots alternate at the face")
    h = 0.1 if WGSL else 0.2
    for part, t in ((A, D.A), (B, D.B)):
        lo, hi = map(np.asarray, part.sdf_bounds())
        P, shape, axes = grid(lo, hi, h)
        open_ = (ev(part, P) < 0).reshape(shape)
        lab, _ = ndimage.label(open_)

        def at(p):
            idx = tuple(int(np.clip(round((p[a] - lo[a]) / h - 0.5), 0, shape[a] - 1)) for a in range(3))
            return lab[idx]

        seed = at((t.x, D.y_seat - 0.3, t.z_port))
        reached = [at((0.0, 0.08, lf.z)) == seed and seed > 0 for lf in t.leaves]
        _assert(all(reached), f"{t.name}: port reaches all {len(t.leaves)} slots",
                f"{sum(reached)} of {len(t.leaves)} at {h} mm voxels")
    # the face, just above y = 0 on the mixing plane: alternate reagent / sample / ... / reagent, wall to wall
    z = np.linspace(-E.W / 2 - 0.2, E.W / 2 + 0.2, 20001)
    P = np.stack([np.zeros_like(z), np.full_like(z, 0.02), z], 1)
    a, b = ev(A, P) < 0, ev(B, P) < 0
    seq = []
    for i in range(len(z)):
        s = "A" if a[i] else ("B" if b[i] else "")
        if s and (not seq or seq[-1] != s):
            seq.append(s)
    want = ["B", "A"] * E.N_PERIODS + ["B"]
    _assert(seq == want, "slots alternate B A ... A B across the face", "".join(seq))
    # the stripes at the face are as wide as their shares (to the knife edges)
    wa = a.sum() * (z[1] - z[0]) / E.N_PERIODS
    _assert(abs(wa - E.SHARE_A * E.LAM) < 0.05, "sample slot as wide as its share at the face",
            f"{wa:.3f} vs {E.SHARE_A * E.LAM:.3f} mm")
    m = ev(M, np.stack([np.zeros_like(z), np.full_like(z, -0.02), z], 1)) < 0
    _assert(bool(m[np.abs(z) < E.W / 2 - 0.01].all()), "every slot opens into the channel")


def test_sealed():
    print("\nS4  Sample and reagent sealed from each other")
    # where they come closest: the slots sliding into the mixing plane. The fields there are scaled below the true
    # distance (their Lipschitz factor), so measure between the surfaces: boundary voxels, nearest pairs.
    from scipy.spatial import cKDTree
    h = 0.02 if WGSL else 0.04
    lo = np.array([-E.LAYER - 0.8, D.h_w, -E.W / 2 - 0.1])
    hi = np.array([E.LAYER + 0.8, D.y_m + 1.0, -E.W / 2 + 2.2 * E.LAM])  # half slot, A, whole B, A: the pattern
    P, shape, _ = grid(lo, hi, h)
    surf = []
    for part in (A, B):
        inside = (ev(part, P) < 0).reshape(shape)
        edge = inside & ~ndimage.binary_erosion(inside)
        surf.append(P.reshape(shape + (3,))[edge])
    gap = float(cKDTree(surf[1]).query(surf[0])[0].min()) - h
    _assert(gap >= E.MIN_WALL - 0.03, f"at least MIN_WALL ({E.MIN_WALL} mm) between them above the knife edges",
            f"least {gap:.3f} mm at {h} mm voxels")
    # the whole fluid, sampled: never touching (the knife edges, down to EDGE at the face)
    for part, other in ((A, B), (B, A)):
        lo, hi = map(np.asarray, part.sdf_bounds())
        P = lo + RNG.random((3_000_000, 3)) * (hi - lo)
        inside = P[ev(part, P) < 0]
        _assert(ev(other, inside).min() > 0.0, f"{part.name} never inside {other.name}",
                f"least {ev(other, inside).min():.3f} mm, {len(inside)} samples")


def test_sizes():
    print("\nS5  Printable sizes")
    radii = [r for t in (D.A, D.B) for r in [t.stem_r] + [s.r for s in t.segs] + [lf.r for lf in t.leaves]]
    _assert(2 * min(radii) >= E.MIN_CHANNEL - 1e-9, f"every tube >= {E.MIN_CHANNEL} mm", f"least {2 * min(radii):.3f}")
    slots = [2 * lf.a for t in (D.A, D.B) for lf in t.leaves]
    _assert(min(slots) >= E.MIN_CHANNEL - 1e-9, f"every slot >= {E.MIN_CHANNEL} mm wide above its knife edge",
            f"least {min(slots):.3f}")
    _assert(min(E.H, E.WN, 2 * E.OUT_BORE_R) >= E.MIN_CHANNEL - 1e-9, "channel depth, narrow channel and outlet bore")
    # resin round the fluid at the chip's sides (x and z faces)
    side = []
    for part in (A, B, M):
        lo, hi = map(np.asarray, part.sdf_bounds())
        P = lo + RNG.random((1_000_000, 3)) * (hi - lo)
        P = P[ev(part, P) < 0]
        side.append(min((E.CHIP_T - np.abs(P[:, 0])).min(), (D.chip_hz - np.abs(P[:, 2])).min()))
    r_port = E.MAJOR_R + E.THREAD_CLR
    side.append(min(E.CHIP_T - (abs(t.x) + r_port) for t in (D.A, D.B)))
    _assert(min(side) >= E.CHIP_EDGE - 0.05, f"at least CHIP_EDGE ({E.CHIP_EDGE} mm) of resin at the sides",
            f"least {min(side):.2f} mm")
    tan = math.tan(math.radians(E.SLOPE)) + 1e-9
    worst = max(abs(s.z1 - s.z0) / abs(s.y0 - s.y1) for t in (D.A, D.B) for s in t.segs)
    stem = 1.5 * abs(E.Z_PORT) / E.L_SLEW
    slide = max(1.5 * (abs(t.x) + abs(E.H / 2 - lf.r)) / E.LM for t in (D.A, D.B) for lf in t.leaves)
    _assert(max(worst, stem) <= tan, f"every branch and stem within {E.SLOPE} deg of vertical",
            f"branches {math.degrees(math.atan(worst)):.1f}, stems {math.degrees(math.atan(stem)):.1f} deg")
    _assert(slide <= math.tan(math.radians(E.OVERHANG)), "every leaf slides into the mixing plane within 45 deg",
            f"{math.degrees(math.atan(slide)):.1f} deg")
    # the snake: resin between each leg's floor and the ridge of the gable under it, in columns either side of
    # the flow axis (its legs run along z)
    ys = [lg[0] for lg in D.legs]
    walls = []
    for zs in (-1.0, 1.0):
        y = np.linspace(ys[-1] - 0.5, ys[0] + 1.0, 40001)
        col = np.stack([np.zeros_like(y), y, np.full_like(y, zs)], 1)
        open_ = ev(M, col) < 0
        edges = np.flatnonzero(np.diff(open_.astype(np.int8)))
        gaps = [y[e1] - y[e0] for e0, e1 in zip(edges[:-1], edges[1:]) if not open_[e0 + 1]]
        walls += gaps
    _assert(len(walls) >= len(ys) - 2 and min(walls) >= E.MIN_WALL, "at least MIN_WALL between the snake's legs",
            f"{len(D.legs)} legs, least {min(walls):.3f} mm")
    # and at the heart of each half bend, where its inner points come closest across the resin
    hearts = []
    for kind, zc, yc, R, side in D.bends:
        if kind != "u":
            continue
        y = np.linspace(yc - R, yc + R, 20001)
        col = np.stack([np.zeros_like(y), y, np.full_like(y, zc + 0.01 * side)], 1)   # just inside the bend
        resin = ev(M, col) >= 0
        i = len(y) // 2                                   # the resin run through the bend's centre
        lo, hi = i, i
        while lo > 0 and resin[lo - 1]:
            lo -= 1
        while hi < len(y) - 1 and resin[hi + 1]:
            hi += 1
        hearts.append(y[hi] - y[lo] if resin[i] and 0 < lo and hi < len(y) - 1 else 0.0)
    _assert(len(hearts) == len(D.legs) - 1 and min(hearts) >= E.MIN_WALL,
            "at least MIN_WALL at the heart of each bend", f"{len(hearts)} bends, least {min(hearts):.3f} mm")


def _grad(P, h):
    return np.stack([(cavity(P + h * e) - cavity(P - h * e)) / (2 * h) for e in np.eye(3)], 1)


def test_overhang():
    print("\nS6  Ceilings print unsupported")
    lo, hi = map(np.asarray, CHIP.sdf_bounds())
    P = lo + RNG.random((4_000_000, 3)) * (hi - lo)
    c = ev(CHIP, P)
    inner = np.all((P > lo + 0.3) & (P < hi - 0.3), axis=1)
    S = P[inner & (np.abs(c) < 0.15)]
    S = S[RNG.permutation(len(S))[:120_000]]
    for _ in range(6):                                       # onto the cavity's surface (Newton)
        g = _grad(S, 1e-4)
        S = S - cavity(S)[:, None] * g / np.maximum((g * g).sum(1, keepdims=True), 1e-9)
    S = S[np.abs(cavity(S)) < 1e-4]
    g = _grad(S, 2.5e-4)
    gm = np.linalg.norm(g, axis=1)
    n = g / gm[:, None]
    # a crease: the central difference averages two faces, so |grad| drops there against a step off the surface
    # (where one face, or the edge itself, is nearest); on a face the two agree, scaled or not
    go = np.linalg.norm(_grad(S + 0.01 * n, 2.5e-4), axis=1)
    face = gm > 0.97 * go
    thr = _in_threads(S)
    limit = math.cos(math.radians(E.OVERHANG))
    m = face & ~thr
    bad = n[m, 1] > limit + 0.01
    _assert(bad.mean() < 0.001, "no ceiling face flatter than 45 deg (outside the threads)",
            f"worst n_y {n[m, 1].max():.3f} vs {limit:.3f}, {100 * bad.mean():.3f}% over, "
            f"{m.sum()} samples, {100 * (1 - face.mean()):.1f}% on creases")
    m = face & thr
    flank = math.cos(math.radians(30.0))
    _assert(m.sum() > 200 and (n[m, 1] <= flank + 0.01).all(), "threads: no ceiling flatter than the UN flank (30 deg)",
            f"worst n_y {n[m, 1].max():.3f} vs {flank:.3f}, {m.sum()} samples")


def _in_threads(S):
    """Points round any port's thread: from its face to its thread's end, out to past its major radius."""
    out = np.zeros(len(S), bool)
    r_hi = E.MAJOR_R + E.THREAD_CLR + 0.1
    for t in (D.A, D.B):
        r = np.hypot(S[:, 0] - t.x, S[:, 2] - t.z_port)
        a = D.y_top - S[:, 1]
        out |= (r > E._R_LO) & (r < r_hi) & (a < E.THREAD_L + 1.5)
    r = np.hypot(S[:, 0], S[:, 2])
    a = S[:, 1] - D.y_bot
    out |= (r > E._R_LO) & (r < r_hi) & (a < D.out_thread_l + 1.5)
    return out


def test_islands():
    print("\nS7  No islands")
    h = 0.2 if WGSL else 0.5
    lo, hi = map(np.asarray, CHIP.sdf_bounds())
    P, shape, _ = grid(lo, hi, h)
    solid = (ev(CHIP, P) < 0).reshape(shape)
    islands, tips = 0, 0
    for j in range(1, shape[1]):
        lab, n = ndimage.label(solid[:, j, :])
        if n == 0:
            continue
        below = ndimage.binary_dilation(solid[:, j - 1, :], iterations=1)
        held = set(np.unique(lab[below & (lab > 0)]).tolist())
        size = np.bincount(lab.ravel(), minlength=n + 1)
        for c in range(1, n + 1):
            if c not in held:
                tips += size[c] == 1
                islands += size[c] > 1
    _assert(islands == 0, "every layer stands on the one below", f"{islands} islands, {tips} single-voxel tips at "
            f"{h} mm voxels")


def test_drain():
    print("\nS8  No sealed pockets")
    h = 0.1 if WGSL else 0.2
    lo, hi = map(np.asarray, CHIP.sdf_bounds())
    lo = lo - h
    hi = hi + h
    P, shape, axes = grid(lo, hi, h)
    open_ = (ev(CHIP, P) > 0).reshape(shape)
    lab, n = ndimage.label(open_)
    # the outside: every component touching the box's faces
    edge = set(np.unique(np.concatenate([lab[:, -1, :].ravel(), lab[:, 0, :].ravel(), lab[-1].ravel(),
                                         lab[0].ravel(), lab[:, :, 0].ravel(), lab[:, :, -1].ravel()])).tolist()) - {0}
    pockets = [c for c in range(1, n + 1) if c not in edge]
    size = np.bincount(lab.ravel(), minlength=n + 1)
    _assert(not pockets, "every open voxel reaches a port", f"{len(pockets)} pockets "
            f"({int(sum(size[c] for c in pockets))} voxels) at {h} mm" if pockets else f"{n} component(s)")


def test_headline():
    print("\nS9  Against the PEEK tee")
    m = D.model
    _assert(m["ratio"] >= 2.0, "at least 2x shorter to 99 % mixed",
            f"{m['L99']:.1f} mm vs {m['L99_tee']:.0f} mm, {m['ratio']:.0f}x")
    _assert(m["break_even_thickening"] >= 3.0, "still 2x with every stripe 3x thicker than modelled",
            f"break-even at {m['break_even_thickening']:.1f}x")
    _assert(D.L_N >= m["L99_narrow"], "the narrow channel is long enough to mix",
            f"{D.L_N:.0f} mm vs {m['L99_narrow']:.1f} mm needed")
    _assert(D.L_N >= m["L_need"] and E.STRIPE_MARGIN >= 2.0,
            f"the snake mixes with every stripe {E.STRIPE_MARGIN:.0f}x thicker than modelled",
            f"{D.L_N:.1f} mm of channel vs {m['L_need']:.1f} mm needed, in {D.y_te - D.y_out:.1f} mm of chip")
    # its length, measured along the snake's centreline: down the entry, along each leg, round each bend
    path = E.G_ENTRY + sum(zb - za for _, za, zb in D.legs) \
        + sum((math.pi if kind == "u" else math.pi / 2) * R for kind, _, _, R, _ in D.bends)
    _assert(abs(path - D.L_N) < 0.3, "the snake is as long as the model says",
            f"centreline {path:.1f} mm vs {D.L_N:.1f} mm")
    for k, v in m["shares"].items():
        _assert(v[0.0] < 0.01 and v[0.025] < 0.05, f"{k}: stripes within 1 % of their share (5 % printed fat)",
                f"{100 * v[0.0]:.3f} %, {100 * v[0.025]:.2f} %")
    # the model's own sanity: the mixing index at tau_req is TARGET
    _assert(abs(1 - E.segregation(m["tau_req"]) - E.TARGET) < 1e-9, "segregation model hits its target")


def test_lipschitz():
    print("\nS10 Lipschitz")
    for o in OBJS:
        lo, hi = map(np.asarray, o.sdf_bounds())
        P = lo - 1.0 + RNG.random((300_000, 3)) * (hi - lo + 2.0)
        Dv = RNG.normal(size=P.shape)
        Dv /= np.linalg.norm(Dv, axis=1)[:, None]
        h = 0.02
        r = np.abs(o.evaluate(P + h * Dv, backend="numpy") - o.evaluate(P, backend="numpy")) / h
        _assert(r.max() <= o.LIPSCHITZ + 1e-3, f"{o.name}: |grad| <= {o.LIPSCHITZ}", f"max {r.max():.4f}")


def test_export_backends():
    print("\nS11 The STL is the same mesh on both backends")
    import tempfile
    # The flat faces sit on round coordinates. A sample exactly on one is 0 on NumPy and +-1e-8 in the
    # GPU's float32, which marching cubes cuts differently (the meshes were 8,332 triangles apart at
    # 0.1 mm): export_stl calls such a sample outside on both. At 0.4 mm faces do land on sample planes.
    step = 0.4
    if not WGSL:
        print("  [SKIP] no wgpu adapter: the NumPy mesh has nothing to be compared with")
        return
    with tempfile.TemporaryDirectory() as tmp:
        meshes = {be: E.export_stl(str(Path(tmp) / f"{be}.stl"), step=step, backend=be) for be in ("numpy", "wgsl")}
    n, w = meshes["numpy"], meshes["wgsl"]
    # Not triangle for triangle: the fields agree to 5e-6 mm, so a sample that close to a curved wall
    # can still fall either side. The faces on sample planes were 0.4 % of the mesh.
    off = abs(len(n.faces) - len(w.faces)) / len(n.faces)
    _assert(len(n.faces) > 10_000 and off < 2e-4, "the same number of triangles, to 0.02 %",
            f"{len(n.faces):,} and {len(w.faces):,}")
    _assert(abs(n.area - w.area) < 1e-4 * n.area and abs(n.volume - w.volume) < 1e-4 * abs(n.volume),
            "and the same area and volume, to 0.01 %", f"area {n.area:.3f} / {w.area:.3f} mm2")


if __name__ == "__main__":
    import time
    for t in (test_parity_bounds, test_ports, test_reach_and_slots, test_sealed, test_sizes, test_overhang,
              test_islands, test_drain, test_headline, test_lipschitz, test_export_backends):
        t0 = time.time()
        t()
        print(f"  ({time.time() - t0:.1f} s)")
    print()
    if _failures:
        print(f"{len(_failures)} failure(s)")
        sys.exit(1)
    print("all passed")
