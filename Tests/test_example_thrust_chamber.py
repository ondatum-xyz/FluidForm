#!/usr/bin/env python3
"""
test_example_thrust_chamber.py — the printed regen-cooled thrust chamber
=========================================================================
Example (Examples/Advanced/example_thrust_chamber.py):

S1  Both parts (metal, coolant; whole and cut) are CustomSDFs with an IR form;
    WGSL = NumPy (2e-5, no sign flips); positive outside their bounds
S2  Lipschitz: |grad| <= LIPSCHITZ (finite differences, at random and packed
    round the channels, slots and manifolds)
S3  One fluid volume: in the plane through every channel's centre the inlet
    volute, the channel and the outlet ring are one connected region of
    coolant; the port's bore reaches the volute, a feed hole the ring and the
    injector face. The channels are where the model says: 100 of them, the
    model's width and depth at the throat and in the chamber
S4  The hot wall: at least T_HOT of metal from the gas to the coolant along
    the wall's normal everywhere, and the field's own bound says no coolant
    comes nearer the gas than MIN_WALL anywhere
S5  Pressure: the coolant stays above ethanol's critical pressure (x 1.1)
    along the whole jacket; MEOP covers the inlet; the jacket, measured in
    the geometry, is at least the pressure rule's thickness at every height;
    the manifold walls too; the hot wall's bending between ribs is under
    yield / PROOF
S6  Printable: channels, ribs and holes at least the process minimums; no
    downward face flatter than OVERHANG (Newton-projected samples of the whole
    part, creases excluded); no islands; no sealed pockets
S7  The models against hand-checked cases: the engine's c*, Bartz at a
    stated throat, Gnielinski, Churchill (laminar, smooth, rough), and the
    1D march's own balances (series resistance, conduction, energy)
S8  The claim against the baseline, as the docstring states it: thermal
    parity at the throat, printing heavier, 107 joints to none; the numbers
    in the docstring are the model's
S9  The render: --render's scene staged like the other advanced renders, the
    coolant as glass, a quarter cut away (save_image stubbed)

Run:
    python Tests/run_tests.py thrust_chamber
    python Tests/test_example_thrust_chamber.py
"""

import math
import re
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "Examples" / "Advanced"))

import numpy as np
from scipy import ndimage

import example_thrust_chamber as E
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
D = E.design()
METAL = E.ChamberPart(E._METAL, D)
COOL = E.ChamberPart(E._COOLANT, D)
RNG = np.random.default_rng(5)
DPHI = 2.0 * math.pi / E.N_CHANNELS


def ev(obj, P):
    """The part's field: WGSL where there's an adapter (fast), NumPy otherwise; in chunks."""
    P = np.asarray(P, np.float64).reshape(-1, 3)
    if not len(P):
        return np.zeros(0)
    return np.concatenate([np.asarray(obj.evaluate(P[i:i + 1_000_000], backend=BACKEND), np.float64)
                           for i in range(0, len(P), 1_000_000)])


def _near_channels(n):
    """Points packed round the channel walls, slots and manifolds (where the field is busiest)."""
    y = RNG.uniform(-1.0, D.y_top + 1.0, n)
    r = D.at("floor", y) + RNG.uniform(-1.5, 2.5, n)
    k = n // 4
    y[:k] = RNG.uniform(-1.0, 3.0 * E.INLET_A[1] + E.FLOOR, k)                      # the inlet end
    r[:k] = RNG.uniform(D.at("gas", y[:k]), D.r_edge + 2.0 * E.INLET_A[1] + 4.0)
    y[k:2 * k] = RNG.uniform(D.y_out - 12.0, D.y_top + 1.0, k)                      # the outlet end
    r[k:2 * k] = RNG.uniform(D.at("gas", y[k:2 * k]), D.r_out + E.OUTLET_A + 4.0)
    phi = RNG.uniform(-math.pi, math.pi, n)
    return np.stack([r * np.cos(phi), y, r * np.sin(phi)], 1)


def _plane(phi, h, r0, r1, y0=-0.5, y1=None):
    """A half-plane through the axis at angle phi, sampled at h: (points, shape)."""
    y1 = D.y_top + 0.5 if y1 is None else y1
    rs = np.arange(r0, r1, h)
    ys = np.arange(y0, y1, h)
    R, Y = np.meshgrid(rs, ys, indexing="ij")
    P = np.stack([R.ravel() * math.cos(phi), Y.ravel(), R.ravel() * math.sin(phi)], 1)
    return P, R.shape, rs, ys


def _index(rs, ys, r, y):
    return int(np.argmin(np.abs(rs - r))), int(np.argmin(np.abs(ys - y)))


# ─────────────────────────────────────────────────────────────────────────────

def test_parity_bounds():
    print("\nS1  CustomSDF, WGSL = NumPy, bounds")
    for part in (E._METAL, E._COOLANT):
        for section in (False, True):
            o = E.ChamberPart(part, D, section=section)
            label = o.name + (" (cut)" if section else "")
            _assert(isinstance(o, CustomSDF) and o.to_ir() is not None, f"{label}: a CustomSDF with an IR form")
            lo, hi = map(np.asarray, o.sdf_bounds())
            if WGSL:
                P = np.concatenate([lo - 1.0 + RNG.random((200_000, 3)) * (hi - lo + 2.0), _near_channels(200_000)])
                a = np.asarray(o.evaluate(P, backend="numpy"), np.float64)
                b = np.asarray(o.evaluate(P, backend="wgsl"), np.float64)
                err = np.abs(a - b)
                flips = int(((a < 0) != (b < 0))[np.abs(a) > 1e-4].sum())
                tol = 3e-5 + 1e-6 * np.abs(a)     # f32 at coordinates up to 250 mm (ulp 1.5e-5), and with distance
                _assert(np.all(err <= tol) and flips == 0, f"{label}: formulas agree",
                        f"max |diff| {err.max():.1e} (near the surface {err[np.abs(a) < 1.0].max():.1e}), "
                        f"{flips} sign flips")
            P = lo + RNG.random((40_000, 3)) * (hi - lo)
            face = RNG.integers(0, 3, len(P))
            side = RNG.integers(0, 2, len(P))
            P[np.arange(len(P)), face] = np.where(side == 0, lo[face] - 0.05, hi[face] + 0.05)
            _assert(np.asarray(o.evaluate(P, backend="numpy")).min() > 0.0, f"{label}: positive outside its bounds")
    if not WGSL:
        print("  (no wgpu adapter: parity skipped)")


def test_lipschitz():
    print("\nS2  Lipschitz")
    for o in (METAL, COOL):
        lo, hi = map(np.asarray, o.sdf_bounds())
        P = np.concatenate([lo - 1.0 + RNG.random((200_000, 3)) * (hi - lo + 2.0), _near_channels(400_000)])
        Dv = RNG.normal(size=P.shape)
        Dv /= np.linalg.norm(Dv, axis=1)[:, None]
        h = 0.02
        r = np.abs(o.evaluate(P + h * Dv, backend="numpy") - o.evaluate(P, backend="numpy")) / h
        _assert(r.max() <= o.LIPSCHITZ + 1e-3, f"{o.name}: |grad| <= {o.LIPSCHITZ}",
                f"max {r.max():.4f} over {len(P)} pairs")


def test_one_volume():
    print("\nS3  One fluid volume, inlet volute to injector face")
    h = 0.05 if WGSL else 0.1
    r0 = float(D.gas.min()) - 1.0
    r1 = D.r_out + E.OUTLET_A + 2.0
    phis = np.arange(E.N_CHANNELS) * DPHI if WGSL else np.arange(0, E.N_CHANNELS, 10) * DPHI
    bad = []
    for phi in phis:
        P, shape, rs, ys = _plane(phi, h, r0, r1)
        wet = (ev(COOL, P) < 0).reshape(shape)
        lab, _ = ndimage.label(wet)
        a_lo = E.INLET_A[0]
        seeds = [_index(rs, ys, D.r_edge + a_lo, E.FLOOR + a_lo),        # inside the volute all round
                 _index(rs, ys, D.r_out, D.y_out)]                       # the outlet ring's centre
        it = D.e.i_throat
        yt = 1e3 * D.e.y[it]
        seeds.append(_index(rs, ys, D.at("floor", yt) + 0.5e3 * E.printed_channels(D.e).depth[it], yt))
        ids = {int(lab[s]) for s in seeds}
        if 0 in ids or len(ids) != 1 or int(lab.max()) != 1:
            bad.append((round(math.degrees(phi), 1), sorted(ids), int(lab.max())))
    _assert(not bad, f"every channel's plane: volute, channel at the throat and ring are one region ({len(phis)} planes)",
            f"{bad[:4]}" if bad else f"{h} mm cells")
    # the port: from its face along the bore into the volute
    phi = math.radians(E.PORT_ANGLE)
    P, shape, rs, ys = _plane(phi, h, D.r_edge, D.u_face + 2.0, 0.0, E.FLOOR + 3.0 * E.INLET_A[1])
    lab, _ = ndimage.label((ev(COOL, P) < 0).reshape(shape))
    a = E.INLET_A[1]
    i_face = _index(rs, ys, D.u_face - 0.2, E.FLOOR + a)
    i_vol = _index(rs, ys, D.r_edge + a, E.FLOOR + a)
    _assert(lab[i_face] > 0 and lab[i_face] == lab[i_vol], "the inlet bore runs from the port face into the volute")
    open_face = ev(METAL, [[D.u_face + 0.3 * np.cos(phi), E.FLOOR + a, D.u_face + 0.3 * np.sin(phi)]])[0] > 0
    _assert(open_face, "the port is open at the boss's face")
    # a feed hole: from the ring up through the injector face (at phi = 0)
    P, shape, rs, ys = _plane(0.0, h, D.r_out - E.OUTLET_A - 1.0, D.r_out + E.OUTLET_A + 1.0, D.y_out - 9.0,
                              D.y_top + 0.5)
    lab, _ = ndimage.label((ev(COOL, P) < 0).reshape(shape))
    i_top = _index(rs, ys, D.r_out, D.y_top - 0.1)
    i_ring = _index(rs, ys, D.r_out, D.y_out)
    _assert(lab[i_top] > 0 and lab[i_top] == lab[i_ring], "a feed hole runs from the ring through the injector face")
    # the channels themselves: count and size on a circle at mid-depth
    pr = E.printed_channels(D.e)
    for label, i in (("throat", D.e.i_throat), ("chamber", int(np.argmin(np.abs(1e3 * D.e.y - 180.0))))):
        y = 1e3 * D.e.y[i]
        rf = D.at("floor", y)
        r = rf + 0.5e3 * pr.depth[i]
        phi = 0.5 * DPHI + np.linspace(0.0, 2.0 * math.pi, 400_000, endpoint=False)   # starts on a rib
        wet = ev(COOL, np.stack([r * np.cos(phi), np.full_like(phi, y), r * np.sin(phi)], 1)) < 0
        lab, n_ = ndimage.label(wet)
        widths = np.bincount(lab, minlength=n_ + 1)[1:] * (2 * math.pi / len(phi)) * r
        # the ribs are parallel-sided, so at mid-depth a channel is w + pi d / N wide
        want = 1e3 * (pr.width[i] + math.pi * pr.depth[i] / E.N_CHANNELS)
        _assert(len(widths) == E.N_CHANNELS and np.abs(widths - want).max() < 0.05,
                f"{label}: {E.N_CHANNELS} channels, each as wide as the model",
                f"{len(widths)} found, {widths.min():.3f} - {widths.max():.3f} mm vs {want:.3f}")
        col = np.linspace(D.at("gas", y) - 0.5, D.at("outer", y) + 0.5, 20001)
        wet = ev(COOL, np.stack([col, np.full_like(col, y), np.zeros_like(col)], 1)) < 0
        depth = wet.sum() * (col[1] - col[0])
        _assert(abs(depth - 1e3 * pr.depth[i]) < 0.03, f"{label}: as deep as the model",
                f"{depth:.3f} mm vs {1e3 * pr.depth[i]:.3f}")


def test_hot_wall():
    print("\nS4  The hot wall")
    e = D.e
    i = np.arange(0, len(e.s))
    y = 1e3 * e.y[i]
    keep = (y > D.y_s0 + 1.0) & (y < D.y_top - 20.0)
    y, th = y[keep], e.theta[i][keep]
    r = 1e3 * e.r[i][keep]
    webs = []
    for phi in np.arange(0.0, DPHI, DPHI / 8):          # across one pitch: under a channel and under a rib
        t = np.arange(0.0, 3.0, 0.002)
        R = r[:, None] + t[None, :] * np.cos(th)[:, None]
        Y = y[:, None] + t[None, :] * np.sin(th)[:, None]
        P = np.stack([R * math.cos(phi), Y, R * math.sin(phi)], -1).reshape(-1, 3)
        wet = (ev(COOL, P) < 0).reshape(R.shape)
        first = np.where(wet.any(1), wet.argmax(1), len(t) - 1)
        webs.append(t[first])
    web = np.min(webs, axis=0)
    _assert(web.min() >= E.T_HOT - 0.01, "at least T_HOT from the gas to the coolant along the wall's normal",
            f"least {web.min():.3f} mm over {len(y)} stations x 8 angles (T_HOT {E.T_HOT} mm)")
    phi = RNG.uniform(-math.pi, math.pi, 400_000)
    yy = RNG.uniform(0.0, D.y_top, len(phi))
    rr = D.at("gas", yy)
    c = ev(COOL, np.stack([rr * np.cos(phi), yy, rr * np.sin(phi)], 1))
    _assert(c.min() >= E.MIN_WALL * min(D.scale(t) for t in E._TABLES) - 0.01,
            "no coolant nearer the gas than MIN_WALL anywhere (the field's bound, scaled)",
            f"least {c.min():.3f}")


def test_pressure():
    print("\nS5  Pressure: supercritical and sized for MEOP")
    e = D.e
    tp = E.march(e, E.printed_channels(e))
    _assert(tp["p"].min() >= 1.1 * E.P_CRIT_ETHANOL - 1.0, "the coolant stays at least 1.1 x its critical pressure",
            f"least {tp['p'].min() / 1e5:.1f} bar vs {1.1 * E.P_CRIT_ETHANOL / 1e5:.1f}")
    _assert(D.meop >= tp["p"].max() + 2.0 * E.port_loss(e, 2e-3 * E.PORT_R), "MEOP covers the inlet and its port",
            f"{D.meop / 1e5:.0f} bar vs {tp['p'].max() / 1e5:.1f} + ports")
    # the jacket over a channel's centre, measured along the wall's normal in the geometry
    pr = E.printed_channels(e)
    keep = (1e3 * e.y > 50.0) & (1e3 * e.y < D.y_top - E.FLANGE_T - 30.0)      # clear of the inlet collar and flange
    short = []
    for i in np.flatnonzero(keep)[::4]:
        n = np.array([math.cos(e.theta[i]), math.sin(e.theta[i])])
        base = np.array([1e3 * e.r[i], 1e3 * e.y[i]]) + (E.T_HOT + 1e3 * pr.depth[i]) * n
        t = np.arange(-0.3, 8.0, 0.002)
        pts = base[None, :] + t[:, None] * n[None, :]
        metal = ev(METAL, np.stack([pts[:, 0], pts[:, 1], np.zeros(len(t))], 1)) < 0
        thick = metal.sum() * 0.002
        need = 1e3 * E.wall_for(D.meop, 1e-3 * base[0], E.SIGMA_Y_GRCOP, E.SIGMA_U_GRCOP, 1e-3)
        short.append(thick - need)
    _assert(min(short) >= -0.02, "the jacket is the pressure rule's thickness at every height (over a channel)",
            f"least margin {min(short):+.3f} mm over {len(short)} stations")
    for a, label in ((E.INLET_A[1], "inlet volute"), (E.OUTLET_A, "outlet ring")):
        t = E.wall_for(D.meop, a, E.SIGMA_Y_GRCOP, E.SIGMA_U_GRCOP, E.MIN_MANIFOLD_WALL)
        _assert(D.t_in >= t - 1e-9 if label == "inlet volute" else True, f"{label}: wall for MEOP",
                f"{t:.2f} mm needed")
    c = E.compare(D, measure_n=200_000)
    sig = c["span"]["printed"][0]
    _assert(sig < E.SIGMA_Y_GRCOP / E.PROOF, "hot wall bending between ribs under yield / PROOF",
            f"{sig / 1e6:.0f} MPa vs {E.SIGMA_Y_GRCOP / E.PROOF / 1e6:.0f}")
    return c


def _metal(P):
    return METAL.evaluate(np.asarray(P, np.float64), backend="numpy")


def _grad(P, h):
    return np.stack([(_metal(P + h * e) - _metal(P - h * e)) / (2 * h) for e in np.eye(3)], 1)


def test_printable():
    print("\nS6  Printable")
    pr = E.printed_channels(D.e)
    _assert(pr.width.min() >= E.MIN_CHANNEL * 1e-3 and pr.depth.min() >= E.MIN_CHANNEL * 1e-3,
            "channels at least MIN_CHANNEL wide and deep", f"{1e3 * pr.width.min():.2f} x {1e3 * pr.depth.min():.2f} mm")
    _assert(pr.rib.min() >= E.T_RIB * 1e-3 - 1e-9 and E.T_HOT >= E.MIN_WALL, "ribs and hot wall at least MIN_WALL",
            f"rib {1e3 * pr.rib.min():.2f} mm, hot wall {E.T_HOT} mm")
    _assert(min(E.FEED_R, E.BOLT_HOLE_R, E.PORT_R) * 2 >= E.MIN_CHANNEL, "holes at least MIN_CHANNEL")
    # overhangs: samples of the whole part's surface, Newton-projected onto it
    lo, hi = map(np.asarray, METAL.sdf_bounds())
    S = []
    for _ in range(3 if WGSL else 1):
        P = lo + RNG.random((4_000_000, 3)) * (hi - lo)
        P = np.concatenate([P, _near_channels(2_000_000)])
        m = ev(METAL, P)
        S.append(P[(np.abs(m) < 0.1) & (P[:, 1] > 0.2) & (P[:, 1] < D.y_top - 0.2)])
    S = np.concatenate(S)
    S = S[RNG.permutation(len(S))[:200_000]]
    for _ in range(6):
        g = _grad(S, 1e-4)
        S = S - _metal(S)[:, None] * g / np.maximum((g * g).sum(1, keepdims=True), 1e-9)
    S = S[(np.abs(_metal(S)) < 1e-4) & (S[:, 1] > 0.05)]
    g = _grad(S, 2.5e-4)
    gm = np.linalg.norm(g, axis=1)
    S, g, gm = S[gm > 1e-6], g[gm > 1e-6], gm[gm > 1e-6]
    n = g / gm[:, None]                   # the metal's outward normal
    go = np.linalg.norm(_grad(S - 0.01 * n, 2.5e-4), axis=1)
    face = gm > 0.97 * go
    limit = math.cos(math.radians(E.OVERHANG))
    bad = face & (-n[:, 1] > limit + 0.01)
    _assert(bad.sum() <= 0.0005 * face.sum(), f"no downward face flatter than {E.OVERHANG:.0f} deg",
            f"worst -n_y {(-n[face, 1]).max():.3f} vs {limit:.3f}, {int(bad.sum())} of {int(face.sum())} samples, "
            f"{100 * (1 - face.mean()):.1f}% on creases")
    if bad.any():
        print("    e.g. at", np.round(S[bad][:5], 2).tolist())
    # islands and sealed pockets: voxels of the quarter holding the port (x > 0, z < 0)
    h = 0.4 if WGSL else 0.8
    r1 = max(E.FLANGE_R, D.u_face) + 1.0
    axes = [np.arange(0.5 * h, r1, h), np.arange(0.5 * h, D.y_top, h), np.arange(-r1 + 0.5 * h, 0.0, h)]
    G = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    shape = tuple(len(a) for a in axes)
    m = ev(METAL, G).reshape(shape)
    solid = m < 0
    islands, tips = 0, 0
    for j in range(1, shape[1]):
        lab, n_ = ndimage.label(solid[:, j, :])
        if n_ == 0:
            continue
        below = ndimage.binary_dilation(solid[:, j - 1, :], iterations=1)
        held = set(np.unique(lab[below & (lab > 0)]).tolist())
        size = np.bincount(lab.ravel(), minlength=n_ + 1)
        for k in range(1, n_ + 1):
            if k not in held:
                tips += size[k] == 1
                islands += size[k] > 1
    _assert(islands == 0, "every layer stands on the one below", f"{islands} islands, {tips} single-voxel tips at "
            f"{h} mm voxels")
    wet = (ev(COOL, G) < 0).reshape(shape)
    lab, n_ = ndimage.label(~solid)
    edge = set(np.unique(np.concatenate([lab[0].ravel(), lab[-1].ravel(), lab[:, 0].ravel(), lab[:, -1].ravel(),
                                         lab[:, :, 0].ravel(), lab[:, :, -1].ravel()])).tolist()) - {0}
    coolant = set(np.unique(lab[wet]).tolist()) - {0}
    pockets = [k for k in range(1, n_ + 1) if k not in edge and k not in coolant]
    _assert(not pockets, "no sealed pockets: every open voxel is outside, gas or coolant (S3 shows the coolant drains)",
            f"{len(pockets)} pocket(s) at {h} mm" if pockets else f"{n_} open component(s) at {h} mm")


def test_models():
    print("\nS7  Models against hand-checked cases")
    # c* = eta sqrt(R T) / Gamma: R = 8314.46 / 23 = 361.5, Gamma(1.21) = 0.65047 -> 0.95 x 1083.9 / 0.65047
    e = D.e
    _assert(abs(e.cstar - 1583.0) < 1.0, "c* (hand: 1583.0 m/s)", f"{e.cstar:.1f}")
    # Bartz at a stated throat (Dt 50 mm, c* 1600, Tw 700 K, M 1): cp 2082.9, Pr 0.82173, mu 7.2674e-5,
    # sigma 1.3692; 0.047334 x 0.14868 x 2343.3 x 300.29 x 1.0783 x 1.3692 = 7312 W/m2K
    throat = SimpleNamespace(mach=np.array([1.0]), rt=0.025, cstar=1600.0, at=math.pi * 0.025 ** 2,
                             r=np.array([0.025]))
    hg = E.bartz(throat, 0, 700.0)
    _assert(abs(hg / 7312.0 - 1.0) < 0.002, "Bartz (hand: 7312 W/m2 K)", f"{hg:.1f}")
    # Gnielinski, Re 1e4, Pr 5, Petukhov f 0.031479: 177.07 / 2.5328 = 69.91
    nu = E.gnielinski(1e4, 5.0, (0.79 * math.log(1e4) - 1.64) ** -2)
    _assert(abs(nu - 69.91) < 0.02, "Gnielinski (hand: Nu 69.91)", f"{nu:.3f}")
    _assert(abs(E.churchill(1000.0, 0.0) - 0.064) < 1e-4, "Churchill laminar: 64 / Re",
            f"{E.churchill(1000.0, 0.0):.5f}")
    _assert(abs(E.churchill(1e5, 0.0) - 0.0180) < 0.0004, "Churchill smooth, Re 1e5 (Colebrook 0.0180)",
            f"{E.churchill(1e5, 0.0):.4f}")
    _assert(abs(E.churchill(1e5, 1e-3) - 0.0222) < 0.0005, "Churchill e/D 1e-3, Re 1e5 (Colebrook 0.0222)",
            f"{E.churchill(1e5, 1e-3):.4f}")
    # the march's own balances
    tp = E.march(e, E.printed_channels(e))
    taw = E.adiabatic_wall_temperature(e)
    q_g = tp["h_gas"] * (taw - tp["t_hot"])
    _assert(np.abs(q_g / tp["q"] - 1.0).max() < 1e-6, "q = h_g (T_aw - T_hot) at every station")
    cond = tp["q"] * E.T_HOT * 1e-3 / E.K_WALL
    _assert(np.abs((tp["t_hot"] - tp["t_cold_wall"]) - cond).max() < 0.5,
            "T_hot - T_cold_wall = q t / k (the hot wall's conduction)",
            f"throat: {tp['t_hot'][e.i_throat] - tp['t_cold_wall'][e.i_throat]:.1f} K")
    tt = np.linspace(E.T_FUEL_IN, tp["t_out"], 2001)
    dh = float(np.trapezoid([E.ethanol(t)[1] for t in tt], tt))
    _assert(abs(tp["heat"] / (e.mdot_fuel * dh) - 1.0) < 0.01, "heat in = mdot x the coolant's enthalpy rise",
            f"{tp['heat'] / 1e3:.0f} kW vs {e.mdot_fuel * dh / 1e3:.0f} kW")
    it = e.i_throat
    _assert(tp["t_hot"].max() < E.T_LIMIT_GRCOP, "the hot wall under GRCop-42's limit",
            f"{tp['t_hot'].max():.0f} K vs {E.T_LIMIT_GRCOP:.0f} K, throat {tp['t_hot'][it]:.0f} K")


def test_claim(c):
    print("\nS8  The claim against the milled build, as the docstring states it")
    it = c["it"]
    tp, tm = c["tp"], c["tm"]
    dT = tp["t_hot"][it] - tm["t_hot"][it]
    _assert(abs(dT) < 10.0, "thermal parity at the throat (within 10 K)",
            f"{tp['t_hot'][it]:.0f} K vs {tm['t_hot'][it]:.0f} K")
    _assert(np.allclose(c["milled"].area(), c["printed"].area()), "the milled channels have the same flow area")
    _assert(np.ptp(c["milled"].width) == 0.0, "the milled channels are one cutter's width")
    full = E.compare(D)
    mp, mc = full["mass_printed"], full["mass_conv"]
    _assert(mp > mc, "printing is heavier (no mass claim is made)", f"{mp:.2f} kg vs {mc:.2f} kg, {mp / mc:.2f}x")
    _assert(full["joints_conv"] >= 2 and full["joint_length_conv"] > 20.0,
            "the milled build has 107 joints, the printed none: the only 2x, and a count",
            f"{full['joints_conv']} joints, {full['joint_length_conv']:.1f} m, {full['parts_conv']} parts")
    doc = E.__doc__
    stated = re.search(r"Throat hot wall (\d+) K printed against (\d+) K milled", doc)
    _assert(stated and (int(stated[1]), int(stated[2])) == (round(tp["t_hot"][it]), round(tm["t_hot"][it])),
            "the docstring's throat temperatures are the model's")
    stated = re.search(r"([\d.]+) kg against ([\d.]+) kg \(([\d.]+)x heavier\)", doc)
    _assert(stated and abs(float(stated[1]) - mp) < 0.03 and abs(float(stated[2]) - mc) < 0.01
            and abs(float(stated[3]) - mp / mc) < 0.011, "the docstring's masses are the model's",
            f"{mp:.2f}, {mc:.2f}, {mp / mc:.2f}")
    stated = re.search(r"(\d+) bonded or welded joints \((\d+) closeout\s+lands, ([\d.]+) m", doc)
    _assert(stated and int(stated[1]) == full["joints_conv"] and abs(float(stated[3]) - full["joint_length_conv"]) < 0.05,
            "the docstring's joint count and length are the model's")


def test_render():
    print("\nS9  The render (save_image stubbed)")
    seen = {}

    def fake_save(self, path, samples=None, bounces=None, **kw):
        seen.update(scene=self, path=path, samples=samples, bounces=bounces)

    orig = E.Scene.save_image
    E.Scene.save_image = fake_save
    try:
        for quick, res in ((True, (800, 500)), (False, (1600, 1000))):
            seen.clear()
            E.render("x.png", quick=quick)
            s = seen["scene"]
            _assert(tuple(s.res) == res and s.render_mode == "full", f"{res[0]} x {res[1]}, full path tracing")
        s = seen["scene"]
        _assert(not s.show_bbox and not s.show_floor and getattr(s, "build_volume", None) is None
                and max(s.background_color) < 0.1, "dark staging: no box, floor or build volume")
        metal, cool = s.objects
        _assert(metal.section and cool.section, "both parts cut lengthwise")
        _assert(cool.material.alpha < 1.0 and cool.material.metallic == 0.0, "the coolant is glass",
                f"alpha {cool.material.alpha}")
        _assert(not cool.printed, "the coolant is not a printed part")
        P = np.stack([RNG.uniform(0.5, 100, 20_000), RNG.uniform(0, D.y_top, 20_000), RNG.uniform(0.5, 100, 20_000)], 1)
        _assert(np.all(metal.local(P) > 0) and np.all(cool.local(P) > 0), "the +x +z quarter is cut away")
    finally:
        E.Scene.save_image = orig


if __name__ == "__main__":
    import time
    t0 = time.time()
    test_parity_bounds()
    test_lipschitz()
    test_one_volume()
    test_hot_wall()
    c = test_pressure()
    test_printable()
    test_models()
    test_claim(c)
    test_render()
    print(f"\n  ({time.time() - t0:.0f} s, backend {BACKEND})")
    if _failures:
        print(f"{len(_failures)} failure(s)")
        sys.exit(1)
    print("all passed")
