#!/usr/bin/env python3
"""
test_fractal_mixer.py — the fractal lamination mixer cartridge
==============================================================
Example (Examples/Advanced/example_fractal_mixer.py), built uncut:

S1  The WGSL and NumPy formulas agree (2e-5, no sign flips) for all four parts
S2  The parts tile: sample, reagent, mixed fluid and body never overlap, and the
    body is the outside minus every void
S3  Circuits: each fluid is one piece; every sample jet opens into a crest of the
    band and every reagent jet into a trough, and the sample and reagent jets
    alternate; outside the band the circuits are sealed from each other, and from
    the outside, by at least WALL_SEAL
S4  Interfaces: each 1/4-28 port is a clear pilot (undersize for the tap drill)
    down to a flat seat, whose through-hole leads into that port's own circuit;
    ports far enough apart for the fittings; four M3 holes through the flange
S5  Prints without support: no face of any void's ceiling overhangs more than
    45 deg, and no outside face points down except the bed. Creases (where two
    faces meet) are lines, not area; S6 checks that they still print
S6  No islands: every layer of the body stands on the layer below (within a 45 deg
    step; a tip of one voxel is counted but allowed), and no sealed pockets: every
    void is connected to the air outside, so resin drains
S7  Feature sizes: channels at least CHANNEL_MIN, webs inside a tree at least
    WALL_MIN
S8  Against a centre-fed single plenum with the same hold-up: as printed, at least
    2x more uniform jet flow and at least 2x less spread in arrival time (the tree
    exactly even nominally)
S9  Against a T-mixer of the same bore at the same flow: at least 2x faster and 2x
    shorter to 95 % mixed, and the band's run is long enough to get there
S10 Every part's field is LIPSCHITZ-Lipschitz (the tracer can't tunnel), positive
    outside its bounds; a single-level tree (a row, not a staggered grid) is refused

Run:
    python Tests/run_tests.py fractal_mixer
    python Tests/test_fractal_mixer.py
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

import example_fractal_mixer as fm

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
OBJS, G = fm.build_mixer_objects(cutaway=False)
SAMPLE, REAGENT, MIXED, BODY = OBJS
K = np.asarray(BODY.sdf_params(), np.float64)
LO, HI = map(np.asarray, fm.mixer_bounds(G))
RNG = np.random.default_rng(7)
H = 0.2 if WGSL else 0.25          # voxel, mm


def _comp(P):
    out = {}
    for i in range(0, len(P), 500_000):
        c = fm.components(P[i:i + 500_000], K)
        for name, v in c.items():
            out.setdefault(name, []).append(v)
    return {name: np.concatenate(v) for name, v in out.items()}


def _voids(c):
    return np.minimum(np.minimum(c["sample"], c["reagent"]), np.minimum(c["mixed"], c["pocket"]))


_GRID = {}


def _part_field(name, P):
    """One piece of the field (a part, or "outer" / "voids" / "band"): WGSL where
    there's an adapter (fast), NumPy otherwise."""
    o = fm.Mixer(G, name)
    if WGSL:
        return np.concatenate([np.asarray(o.evaluate(P[i:i + 2_000_000], backend="wgsl"), np.float64)
                               for i in range(0, len(P), 2_000_000)])
    return np.concatenate([fm.mixer_sdf(P[i:i + 500_000], np.asarray(o.sdf_params()))
                           for i in range(0, len(P), 500_000)])


def _grid():
    """The pieces on a voxel grid over the bounds (computed once). Keys as
    `fm.components`, except sample and reagent are the parts (clipped to the band)."""
    if not _GRID:
        axes = [np.arange(LO[a] + 0.5 * H, HI[a], H) for a in range(3)]
        P = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
        shape = tuple(len(a) for a in axes)
        c = {name: _part_field(name, P) for name in ("sample", "reagent", "mixed", "outer", "voids", "band")}
        c["body"] = np.maximum(c["outer"], -c["voids"])
        _GRID.update(axes=axes, shape=shape, P=P, c=c)
    return _GRID


def _grad(f, P, h=1e-3):
    return np.stack([(f(P + h * e) - f(P - h * e)) / (2 * h) for e in np.eye(3)], 1)


def _surface(f, P, iters=8):
    """Project points onto f's zero set (Newton); keep those that land."""
    for _ in range(iters):
        g = _grad(f, P)
        P = P - f(P)[:, None] * g / np.maximum((g * g).sum(1, keepdims=True), 1e-9)
    return P[np.abs(f(P)) < 1e-4]


def test_parity():
    print("\nS1  WGSL vs NumPy")
    if not WGSL:
        print("  (no wgpu adapter: skipped)")
        return
    P = LO - 2.0 + RNG.random((200_000, 3)) * (HI - LO + 4.0)
    # and points close to the small features (the trees and the band)
    near = np.array([0.0, 0.0, 0.0]) + (RNG.random((100_000, 3)) - 0.5) * np.array([14.0, 30.0, 12.0])
    P = np.concatenate([P, near])
    worst, flips = 0.0, 0
    for o in OBJS:
        a = o.evaluate(P, backend="numpy")
        b = np.asarray(o.evaluate(P, backend="wgsl"), np.float64)
        worst = max(worst, float(np.abs(a - b).max()))
        flips += int(((a < 0) != (b < 0))[np.abs(a) > 1e-4].sum())
    _assert(worst < 2e-5 and flips == 0, "formulas agree for every part", f"max |diff| {worst:.1e}, {flips} sign flips")


def test_tiling():
    print("\nS2  The parts tile")
    P = LO + RNG.random((300_000, 3)) * (HI - LO)
    P = np.concatenate([P, (RNG.random((200_000, 3)) - 0.5) * np.array([14.0, 30.0, 12.0])])
    d = np.stack([fm.mixer_sdf(P, np.asarray(o.sdf_params())) for o in OBJS], 1)
    deep = int(((d < -1e-3).sum(1) > 1).sum())
    _assert(deep == 0, "sample, reagent, mixed fluid and body never overlap", f"{deep} points inside two parts")
    c = _comp(P)
    body = d[:, 3] < 0
    expect = (c["outer"] < 0) & (_voids(c) > 0)
    clear = (np.abs(c["outer"]) > 1e-3) & (np.abs(_voids(c)) > 1e-3)
    _assert(bool((body == expect)[clear].all()), "the body is the outside minus every void")


def test_circuits():
    print("\nS3  Circuits")
    g = _grid()
    c, shape = g["c"], g["shape"]
    s = (c["sample"] < 0).reshape(shape)
    r = (c["reagent"] < 0).reshape(shape)
    m = (c["mixed"] < 0).reshape(shape)
    pieces = [ndimage.label(x)[1] for x in (s, r, m)]
    _assert(pieces == [1, 1, 1], "each fluid is one piece", f"sample, reagent, mixed: {pieces}")
    # Jets: on their axis, just outside the band is the jet's fluid, just inside is the band.
    px = G.pitch
    ok_s = ok_r = True
    for x, z in G.sample_jets():
        a = np.array([[x, 0.25, z], [x, -0.15, z]])
        cc = fm.components(a, K)
        ok_s &= bool(cc["sample"][0] < 0 < cc["band"][0] and cc["band"][1] < 0)
        ok_s &= abs(((x - G.xs0) / px) - round((x - G.xs0) / px)) < 1e-6          # on a crest
    y_tr = -0.5 * px - G.gap
    for x, z in G.reagent_jets():
        a = np.array([[x, y_tr - 0.25, z], [x, y_tr + 0.15, z]])
        cc = fm.components(a, K)
        ok_r &= bool(cc["reagent"][0] < 0 < cc["band"][0] and cc["band"][1] < 0)
        ok_r &= abs(((x - G.xs0) / px) % 1.0 - 0.5) < 1e-6                         # on a trough
    _assert(ok_s, f"all {len(G.sample_jets())} sample jets open into crests of the band")
    _assert(ok_r, f"all {len(G.reagent_jets())} reagent jets open into troughs of the band")
    J = np.concatenate([G.sample_jets(), G.reagent_jets()])
    lab = np.r_[np.zeros(len(G.sample_jets())), np.ones(len(G.reagent_jets()))]
    d = np.linalg.norm(J[:, None] - J[None], axis=-1) + np.eye(len(J)) * 1e9
    _assert(bool((lab[d.argmin(1)] != lab).all()), "every jet's nearest neighbour is a jet of the other fluid")
    # Sealing: away from the band, how far each circuit is from the others and the outside.
    P = g["P"]
    out_band = c["band"] > 0.05
    below_seat = P[:, 1] < G.y_seat - 0.05
    walls = {}
    pairs = (("sample", "reagent"), ("sample", "mixed"), ("reagent", "mixed"))
    for a, b in pairs:
        pts = (c[a] < 0) & out_band
        if b == "mixed":   # the band is where they meet: judge against the rest of the mixed circuit
            other = np.maximum(c["mixed"], -(c["band"] - 2.0))
        else:
            other = c[b]
        walls[f"{a}-{b}"] = float(other[pts].min())
    fluid = (np.minimum(np.minimum(c["sample"], c["reagent"]), c["mixed"]) < 0) & below_seat
    walls["outside"] = float(-c["outer"][fluid].max())
    worst = min(walls.values())
    _assert(worst >= fm.WALL_SEAL - H, f"walls between circuits and to the outside >= {fm.WALL_SEAL} mm",
            ", ".join(f"{k} {v:.2f}" for k, v in walls.items()) + f" mm (voxel {H} mm)")


def test_interfaces():
    print("\nS4  Ports and mounting")
    ok = True
    names = {"sample": 1, "reagent": 2, "outlet": 3}
    for name, (x, z) in G.ports.items():
        ys = np.linspace(G.y_seat + 0.05, G.y_top + 1.0, 40)
        axis = np.stack([np.full_like(ys, x), ys, np.full_like(ys, z)], 1)
        clear = bool((fm.mixer_sdf(axis, K) > 0).all())
        a = 0.5 * (0.5 * fm.PORT_THRU_D + 0.5 * fm.PORT_PILOT_D)
        ring = np.array([[x + a * math.cos(t), G.y_seat - 0.05, z + a * math.sin(t)] for t in np.linspace(0, 6.2, 24)])
        seat = bool((fm.mixer_sdf(ring, K) < 0).all())
        below = np.array([[x, G.y_seat - 0.5, z]])
        own = fm.mixer_sdf(below, np.asarray(OBJS[names[name] - 1].sdf_params()))[0] < 0
        others = all(fm.mixer_sdf(below, np.asarray(OBJS[i].sdf_params()))[0] > 0
                     for i in range(3) if i != names[name] - 1)
        rim = np.array([[x + 0.5 * fm.PORT_PILOT_D + 0.3, G.y_top - 0.5, z]])
        ok &= clear and seat and bool(own) and others and bool(fm.mixer_sdf(rim, K)[0] < 0)
        if not (clear and seat and own and others):
            print(f"      {name}: pilot clear {clear}, flat seat {seat}, own circuit {own}, others shut {others}")
    _assert(ok, "each port: clear pilot, flat seat, through-hole into its own circuit")
    _assert(fm.PORT_PILOT_D < fm.PORT_TAP_DRILL_D and G.y_top - G.y_seat >= 6.5,
            "pilot printed undersize for the #3 tap drill, deep enough for the thread",
            f"{fm.PORT_PILOT_D} < {fm.PORT_TAP_DRILL_D} mm, {G.y_top - G.y_seat:.1f} mm deep")
    xz = np.array(list(G.ports.values()))
    sep = min(np.linalg.norm(a - b) for i, a in enumerate(xz) for b in xz[i + 1:])
    _assert(sep >= fm.PORT_SPACING - 1e-6, f"ports at least {fm.PORT_SPACING} mm apart", f"{sep:.1f} mm")
    cx, cz = K[34], K[35]
    holes = np.array([[cx + sx * G.hole_dx, y, cz + sz * G.hole_dz] for sx in (-1, 1) for sz in (-1, 1)
                      for y in np.linspace(G.y_bed + 0.1, G.y_bed + G.flange_t - 0.1, 5)])
    ring = np.array([[cx + sx * G.hole_dx + (0.5 * fm.M3_CLEAR_D + 0.6) * math.cos(t), G.y_bed + 1.5,
                      cz + sz * G.hole_dz + (0.5 * fm.M3_CLEAR_D + 0.6) * math.sin(t)]
                     for sx in (-1, 1) for sz in (-1, 1) for t in np.linspace(0, 6.2, 12)])
    _assert(bool((fm.mixer_sdf(holes, K) > 0).all()) and bool((fm.mixer_sdf(ring, K) < 0).all()),
            "four M3 clearance holes through the flange, with material round them")


def test_overhang():
    print("\nS5  Prints without support")
    g = _grid()
    c, P = g["c"], g["P"]
    limit = math.cos(math.radians(fm.OVERHANG))
    v = c["voids"]
    seeds = P[(np.abs(v) < H) & (c["outer"] < -0.3)]
    seeds = seeds[RNG.permutation(len(seeds))[:120_000]]

    def vf(X):
        return _voids(fm.components(X, K))

    S = _surface(vf, seeds + (RNG.random(seeds.shape) - 0.5) * 0.5 * H)
    gr = _grad(vf, S)
    gm = np.linalg.norm(gr, axis=1)
    face = gm > 0.97              # on a crease the central difference averages two faces: |g| < 1
    n = gr[face] / gm[face, None]
    bad = n[:, 1] > limit + 0.01
    _assert(bad.mean() < 0.001, "no void ceiling flatter than 45 deg",
            f"worst n_y {n[:, 1].max():.3f} vs {limit:.3f}, {100 * bad.mean():.2f}% over, "
            f"{len(S)} surface samples, {100 * (1 - face.mean()):.1f}% on creases")

    def of(X):
        return fm.components(X, K)["outer"]

    seeds = P[(np.abs(c["outer"]) < H)]
    seeds = seeds[RNG.permutation(len(seeds))[:60_000]]
    S = _surface(of, seeds)
    S = S[S[:, 1] > G.y_bed + 0.05]
    gr = _grad(of, S)
    gm = np.linalg.norm(gr, axis=1)
    n = gr[gm > 0.97] / gm[gm > 0.97, None]
    _assert(bool((n[:, 1] >= -limit - 0.01).all()), "no outside face points down (except the bed)",
            f"lowest n_y {n[:, 1].min():.3f}")


def test_islands():
    print("\nS6  No islands, no sealed pockets")
    g = _grid()
    shape = g["shape"]
    solid = (g["c"]["body"] < 0).reshape(shape)
    islands, tips = 0, 0
    ys = g["axes"][1]
    for j in range(1, shape[1]):
        if ys[j] < G.y_bed + 1.5 * H:      # on the bed
            continue
        lab, n = ndimage.label(solid[:, j, :])
        if n == 0:
            continue
        below = ndimage.binary_dilation(solid[:, j - 1, :], iterations=1)   # a 45 deg step per voxel layer
        held = set(np.unique(lab[below & (lab > 0)]).tolist())
        size = np.bincount(lab.ravel(), minlength=n + 1)
        for k in range(1, n + 1):
            if k not in held:
                if size[k] == 1:
                    tips += 1
                else:
                    islands += 1
    _assert(islands == 0, "every layer stands on the one below", f"{islands} islands, {tips} single-voxel tips at {H} mm")
    air = ~solid
    lab, n = ndimage.label(air)
    _assert(n == 1, "every void is open to the outside (resin drains)", f"{n} separate air regions")


def test_feature_sizes():
    print("\nS7  Feature sizes")
    t = G.tree
    chans = {"jet": 2 * t.tube_radius, "band": G.gap / math.sqrt(2.0), "through-hole": fm.PORT_THRU_D,
             "outlet riser": 2 * G.r_riser}
    _assert(min(chans.values()) >= fm.CHANNEL_MIN, f"channels >= {fm.CHANNEL_MIN} mm",
            ", ".join(f"{k} {v:.2f}" for k, v in chans.items()))
    web = t.min_clearance()
    _assert(web >= fm.WALL_MIN, f"webs between a tree's branches >= {fm.WALL_MIN} mm", f"least {web:.2f} mm")


def test_uniformity():
    print("\nS8  Against a single plenum")
    u = fm.uniformity(G)
    _assert(u["tree_nominal_cv"] < 1e-9, "the tree splits the flow exactly evenly (nominal)",
            f"plenum: CV {100 * u['plenum_nominal_cv']:.1f} %, max/min {u['plenum_nominal_maxmin']:.2f}")
    _assert(u["ratio"] >= 2.0, "as printed, at least 2x more uniform jet flow",
            f"CV {100 * u['tree_cv']:.1f} % vs {100 * u['plenum_cv']:.1f} %, {u['ratio']:.2f}x")
    _assert(u["spread_ratio"] >= 2.0, "as printed, at least 2x less spread in arrival time",
            f"{100 * u['tree_spread']:.0f} % vs {100 * u['plenum_spread']:.0f} % of the mean, {u['spread_ratio']:.0f}x")
    q = 1e-9
    _assert(abs(fm.tree_jet_flows(G, q).sum() - q) < 1e-15 and abs(fm.plenum_jet_flows(G, q).sum() - q) < 1e-12,
            "both networks conserve flow")


def test_mixing():
    print("\nS9  Against a T-mixer")
    m = fm.mixing(G)
    _assert(m["time_ratio"] >= 2.0, "at least 2x faster to 95 % mixed",
            f"{m['t95_s']:.0f} s vs {m['tee_t95_s']:.0f} s, {m['time_ratio']:.2f}x")
    _assert(m["length_ratio"] >= 2.0, "at least 2x shorter", f"{m['l95_mm']:.1f} mm vs {m['tee_l95_mm']:.0f} mm")
    _assert(m["run_mm"] >= m["l95_mm"], "the band's run reaches 95 % mixed", f"{m['run_mm']:.1f} >= {m['l95_mm']:.1f} mm")
    lam = math.sqrt(2.0) * G.pitch
    _assert(abs(fm.t95(lam) - math.log(20) * (lam * 1e-3) ** 2 / (4 * math.pi ** 2 * fm.D_SMALL)) < 1e-9
            and abs(fm.mixing(fm.design(flow_ul_min=50.0))["u_mm_s"] / fm.mixing(fm.design())["u_mm_s"] - 2.0) < 1e-9,
            "the mixing model scales as it should (t ~ lambda^2 / D, u ~ flow)")


def test_lipschitz_bounds():
    print("\nS10 Lipschitz, bounds, refusal")
    P = LO - 2.0 + RNG.random((200_000, 3)) * (HI - LO + 4.0)
    P = np.concatenate([P, (RNG.random((200_000, 3)) - 0.5) * np.array([14.0, 30.0, 12.0])])
    D = RNG.normal(size=P.shape)
    D /= np.linalg.norm(D, axis=1)[:, None]
    h = 0.05
    worst = 0.0
    for o in OBJS:
        k = np.asarray(o.sdf_params())
        worst = max(worst, float((np.abs(fm.mixer_sdf(P + h * D, k) - fm.mixer_sdf(P, k)) / h).max()))
    _assert(worst <= fm.Mixer.LIPSCHITZ + 1e-3, f"|grad| <= {fm.Mixer.LIPSCHITZ}", f"max {worst:.4f}")
    Q = RNG.random((60_000, 3)) * (HI - LO) + LO
    face = RNG.integers(0, 3, len(Q))
    side = RNG.integers(0, 2, len(Q))
    Q[np.arange(len(Q)), face] = np.where(side == 0, LO[face] - 0.1, HI[face] + 0.1)
    _assert(min(fm.mixer_sdf(Q, np.asarray(o.sdf_params())).min() for o in OBJS) > 0.0, "positive outside the bounds")
    try:
        fm.design(levels=1)
        refused = False
    except ValueError:
        refused = True
    _assert(refused, "a single-level tree is refused")


if __name__ == "__main__":
    import time
    t0 = time.time()
    for t in (test_parity, test_tiling, test_circuits, test_interfaces, test_overhang, test_islands,
              test_feature_sizes, test_uniformity, test_mixing, test_lipschitz_bounds):
        t()
    print(f"\n  ({time.time() - t0:.0f} s, {'WGSL' if WGSL else 'NumPy'}, voxel {H} mm)")
    if _failures:
        print(f"{len(_failures)} failure(s)")
        sys.exit(1)
    print("all passed")
