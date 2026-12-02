#!/usr/bin/env python3
"""
test_manifold.py — the auto-routed hydraulic manifold example
=============================================================
Example (Examples/Advanced/example_manifold.py):

S1  The WGSL and NumPy formulas agree (1e-4)
S2  Routing: at least WALL of metal between the bores of any two nets (checked
    on the bore surfaces, crowns included), and clear of the valve bolt holes
S3  Every bend is at least MIN_BEND diameters in radius, and each channel
    leaves its ports straight along the port axis
S4  The bores print without support: no face of their ceilings overhangs more
    than 45 deg (crowns where they run flat). Creases, where two faces meet
    (segment ends, cone tips, the crotch of a Y), are lines, not area: S5
    checks that they still print
S5  No islands: every layer of the part stands on the layer below (within a
    45 deg step), so struts and hoppers hold everything up. A tip no bigger
    than one voxel (where the crowns of a Y's two branches meet) is counted but
    allowed: the printer bridges under a millimetre
S6  Every port opens through its face into its own channel; side ports have
    a metal spot face round a threaded pre-bore that keeps WALL from the other
    nets' bores; the mounting feet have a tapped hole walled in metal, clear of
    every bore and open at the base; the valve seal
    faces are flat metal round their ports and bolt holes; positive outside
    the bounds
S7  Against the drilled block: at least 2x lighter and at least 2x less
    pressure lost on every path
S8  The field is LIPSCHITZ-Lipschitz, so the tracer can't tunnel
S9  Random port pairs route without clashes
S10 Fatigue, 0 -> 210 bar: the printed Y holds infinite life to at least
    150 bar of cycling (its derated rating) and the drilled cross-hole past
    210 bar, the numbers the report prints
S11 --render sets the full look: path traced, no bed, box or floor, the oil
    inside the body

Run:
    python Tests/run_tests.py manifold
    python Tests/test_manifold.py
"""

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "Examples" / "Advanced"))

import numpy as np
from scipy import ndimage

import example_manifold as em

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
M = em.build_manifold()
K = np.asarray(M.sdf_params(), np.float64)
LO, HI = map(np.asarray, M.sdf_bounds())
RNG = np.random.default_rng(7)


def _eval(P):
    """The part's field: WGSL where there's an adapter (fast), NumPy otherwise."""
    if WGSL:
        return np.concatenate([np.asarray(M.evaluate(P[i:i + 1_000_000], backend="wgsl"), np.float64)
                               for i in range(0, len(P), 1_000_000)])
    return em.manifold_sdf(P, K)


def _net_params(net):
    """Packed params for the bores of one net (or all but one: net = ('not', name))."""
    keep = [rt for rt in M.routes if (rt.channel.net != net[1] if isinstance(net, tuple) else rt.channel.net == net)]
    return np.asarray(em.pack_params(keep, M.spec, np.zeros((0, 5))))


def _bore_surface(routes, n_per=4000):
    """Points on the bore walls of the given routes (free curve and lead-ins)."""
    k = np.asarray(em.pack_params(routes, M.spec, np.zeros((0, 5))))
    out = []
    for rt in routes:
        i = RNG.integers(1, len(rt.x) - 2, n_per)
        h = RNG.random(n_per)[:, None]
        c = rt.x[i] + h * (rt.x[i + 1] - rt.x[i])
        dirs = RNG.normal(size=(n_per, 3))
        dirs /= np.linalg.norm(dirs, axis=1)[:, None]
        P = c + dirs * rt.r.max() * 0.5
        for _ in range(8):                               # project onto the wall (Newton)
            g = _raw_grad(lambda X: em.bore_field(X, k), P)
            P = P - em.bore_field(P, k)[:, None] * g / np.maximum((g * g).sum(1, keepdims=True), 1e-6)
        out.append(P[np.abs(em.bore_field(P, k)) < 1e-3])
    return np.concatenate(out)


def _raw_grad(f, P, h=1e-3):
    return np.stack([(f(P + h * e) - f(P - h * e)) / (2 * h) for e in np.eye(3)], 1)


def test_parity():
    print("\nS1  WGSL vs NumPy")
    if not WGSL:
        print("  (no wgpu adapter: skipped)")
        return
    P = LO - 3.0 + RNG.random((200_000, 3)) * (HI - LO + 6.0)
    a = M.evaluate(P, backend="numpy")
    b = np.asarray(M.evaluate(P, backend="wgsl"), np.float64)
    err = np.abs(a - b)
    flips = int(((a < 0) != (b < 0))[np.abs(a) > 1e-4].sum())
    _assert(err.max() < 1e-4 and flips == 0, "formulas agree", f"max |diff| {err.max():.1e}, {flips} sign flips")


def test_clearance():
    print("\nS2  Clearance between nets")
    nets = sorted({rt.channel.net for rt in M.routes})
    worst = 1e9
    for net in nets:
        mine = [rt for rt in M.routes if rt.channel.net == net]
        S = _bore_surface(mine, 1500)
        S = S[np.all((S > LO) & (S < HI), axis=1)]        # inside the part (not the outside extension)
        others = em.bore_field(S, _net_params(("not", net)))
        worst = min(worst, float(others.min()))
    _assert(worst >= em.WALL - 0.05, f"metal between nets >= WALL ({em.WALL} mm)", f"least {worst:.2f} mm")
    S = _bore_surface(M.routes, 800)
    holes = []
    for pad in M.spec.pads:
        for bx, bz in pad.bolts:
            d = np.sqrt((S[:, 0] - bx) ** 2 + (S[:, 2] - bz) ** 2) - pad.bolt_r
            below = (HI[1] - pad.bolt_depth) - S[:, 1]
            holes.append(np.where(below > 0, np.sqrt(np.maximum(d, 0) ** 2 + below ** 2), d))
    _assert(np.min(holes) >= em.WALL - 0.05, "clear of the bolt holes", f"least {np.min(holes):.2f} mm")


def test_bends():
    print("\nS3  Bends and lead-ins")
    g = em.geometry_checks(M)
    _assert(g["bend_r_over_d"] >= em.MIN_BEND, f"bend radius >= {em.MIN_BEND} D",
            f"tightest {g['bend_r_over_d']:.2f} D")
    ok = True
    for rt in M.routes:
        for ports, x in ((M.spec.ports[rt.channel.a], rt.x[:rt.n_lead[0]]),
                         (M.spec.ports[rt.channel.b], rt.x[::-1][:rt.n_lead[1]])):
            n = np.asarray(ports.inward, float)
            off = (x - np.asarray(ports.point)) - ((x - np.asarray(ports.point)) @ n)[:, None] * n
            ok &= bool(np.abs(off).max() < 1e-9) and np.dot(x[-1] - x[1], n) >= ports.lead - 1e-6
    _assert(ok, "each channel runs straight along its port axis for the lead-in")


def test_bore_overhang():
    print("\nS4  Bore ceilings print unsupported")
    S = _bore_surface(M.routes, 1500)
    S = S[np.all((S > LO + 0.5) & (S < HI - 0.5), axis=1)]
    g = _raw_grad(lambda X: em.bore_field(X, K), S)    # out of the oil
    gm = np.linalg.norm(g, axis=1)
    face = gm > 0.97                  # on a crease the central difference averages two faces: |g| < 1
    n = g[face] / gm[face, None]
    limit = math.cos(math.radians(em.OVERHANG))
    bad = n[:, 1] > limit + 0.01
    _assert(bad.mean() < 0.001, "no ceiling face flatter than 45 deg",
            f"worst n_y {n[:, 1].max():.3f} vs {limit:.3f}, {100 * bad.mean():.2f}% over, "
            f"{100 * (1 - face.mean()):.1f}% of samples on creases")


def test_islands():
    print("\nS5  No islands")
    h = 0.75 if WGSL else 1.5
    axes = [np.arange(LO[a] + 0.5 * h, HI[a], h) for a in range(3)]
    P = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    solid = (_eval(P) < 0).reshape(len(axes[0]), len(axes[1]), len(axes[2]))
    islands, tips = 0, 0
    for j in range(1, solid.shape[1]):
        lab, n = ndimage.label(solid[:, j, :])
        if n == 0:
            continue
        below = ndimage.binary_dilation(solid[:, j - 1, :], iterations=1)   # a 45 deg step at h per layer
        held = set(np.unique(lab[below & (lab > 0)]).tolist())
        size = np.bincount(lab.ravel(), minlength=n + 1)
        for c in range(1, n + 1):
            if c not in held:
                if size[c] == 1:
                    tips += 1
                else:
                    islands += 1
    _assert(islands == 0, "every layer stands on the one below",
            f"{islands} islands, {tips} single-voxel tips at {h} mm voxels")


def test_ports_and_pads():
    print("\nS6  Ports, pads, bounds")
    ok = True
    for rt in M.routes:
        k = np.asarray(em.pack_params([rt], M.spec, np.zeros((0, 5))))
        for name in (rt.channel.a, rt.channel.b):
            p = M.spec.ports[name]
            c = np.asarray(p.point) + 0.3 * np.asarray(p.inward)
            ok &= bool(em.bore_field(c[None], k)[0] < -0.5 * p.r) and bool(em.manifold_sdf(c[None], K)[0] > 0)
    _assert(ok, "every port opens into its own channel")
    for pad in M.spec.pads:
        x = pad.cx + (RNG.random(20_000) - 0.5) * 2 * (pad.hx - 0.5)
        z = pad.cz + (RNG.random(20_000) - 0.5) * 2 * (pad.hz - 0.5)
        P = np.stack([x, np.full_like(x, HI[1] - 0.4), z], 1)
        bores = em.bore_field(P, K)
        bolt = np.min([np.hypot(x - bx, z - bz) - pad.bolt_r for bx, bz in pad.bolts], axis=0)
        metal = (bores > 0.3) & (bolt > 0.3)
        _assert(bool((em.manifold_sdf(P, K)[metal] < 0).all()), "valve seal face is flat metal round the ports and bolts")
    ang = np.linspace(0.0, 2.0 * math.pi, 48, endpoint=False)
    spot_ok, clear, least = True, True, 1e9
    for p in M.spec.ports.values():
        if p.boss_r <= 0:
            continue
        t = em.port_thread(p.r)
        o, ax = np.asarray(p.point, float), np.asarray(p.inward, float)
        u = np.cross(ax, [0.0, 1.0, 0.0]) if abs(ax[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
        u /= np.linalg.norm(u)
        v = np.cross(ax, u)
        circ = np.cos(ang)[:, None] * u + np.sin(ang)[:, None] * v
        face = np.concatenate([o + 0.3 * ax + rr * circ for rr in np.linspace(t["drill_r"] + 0.3, t["spot_r"], 4)])
        spot_ok &= bool((em.manifold_sdf(face, K) < 0).all())
        wall = np.concatenate([o + s_ * ax + t["drill_r"] * circ for s_ in np.linspace(0.0, t["depth"], 12)])
        net = next(rt.channel.net for rt in M.routes if p.name in (rt.channel.a, rt.channel.b))
        d = em.bore_field(wall, _net_params(("not", net))).min()
        least = min(least, d)
        clear &= bool(d >= em.WALL - 0.05)
    _assert(spot_ok, "side ports: flat metal spot face round each tap-drill circle")
    _assert(clear, "side ports: tapped holes keep WALL from the other nets", f"least {least:.2f} mm")
    ok = len(M.feet) == 4
    for x, z, top, rc, rf, rh, depth in M.feet:
        circ = np.stack([np.cos(ang), np.zeros_like(ang), np.sin(ang)], 1)
        hole = np.concatenate([[x, LO[1] + y, z] + rh * circ for y in np.linspace(0.3, depth, 10)])
        ring = np.concatenate([[x, LO[1] + y, z] + (rh + 1.0) * circ for y in np.linspace(0.5, depth, 10)])
        ok &= bool(em.bore_field(hole, K).min() >= em.WALL - 0.05)
        ok &= bool((em.manifold_sdf(ring, K) < 0).all())
        ok &= bool(em.manifold_sdf(np.array([[x, LO[1] + 0.5, z]]), K)[0] > 0)
    _assert(ok, "four mounting feet: tapped holes walled in metal, clear of the bores, open at the base",
            f"{len(M.feet)} x {em.MOUNT_THREAD[0]}")
    P = RNG.random((60_000, 3)) * (HI - LO) + LO
    face = RNG.integers(0, 3, len(P))
    side = RNG.integers(0, 2, len(P))
    P[np.arange(len(P)), face] = np.where(side == 0, LO[face] - 0.1, HI[face] + 0.1)
    _assert(em.manifold_sdf(P, K).min() > 0.0, "positive outside the bounds")


def test_against_drilled():
    print("\nS7  Against the drilled block")
    c = em.compare(M, samples=400_000 if WGSL else 200_000, backend="wgsl" if WGSL else "numpy")
    _assert(c["mass_ratio"] >= 2.0, "at least 2x lighter",
            f"{c['mass_g']:.0f} g vs {c['drilled']['mass_g']:.0f} g, {c['mass_ratio']:.1f}x")
    worst = min(c["loss_ratio"].values())
    _assert(worst >= 2.0, "at least 2x less pressure lost on every path",
            ", ".join(f"{p} {r:.1f}x" for p, r in sorted(c["loss_ratio"].items())))


def test_lipschitz():
    print("\nS8  Lipschitz")
    P = LO - 3.0 + RNG.random((300_000, 3)) * (HI - LO + 6.0)
    D = RNG.normal(size=P.shape)
    D /= np.linalg.norm(D, axis=1)[:, None]
    h = 0.05
    r = np.abs(em.manifold_sdf(P + h * D, K) - em.manifold_sdf(P, K)) / h
    _assert(r.max() <= em.Manifold.LIPSCHITZ + 1e-3, f"|grad| <= {em.Manifold.LIPSCHITZ}", f"max {r.max():.4f}")


def test_random():
    print("\nS9  Random port pairs")
    for seed in (1, 2):
        m = em.build_manifold(em.random_spec(seed, n_channels=5))
        g = em.geometry_checks(m)
        k = np.asarray(m.sdf_params())
        lo, hi = map(np.asarray, m.sdf_bounds())
        P = lo + RNG.random((20_000, 3)) * (hi - lo)
        P[:, 0] = np.where(RNG.random(len(P)) < 0.5, lo[0] - 0.2, hi[0] + 0.2)
        # same tolerance as the --batch "ok" flag: a node-spacing's worth under MIN_BEND
        _assert(g["web"] >= em.WALL - 0.05 and g["bend_r_over_d"] >= em.MIN_BEND - 0.05
                and em.manifold_sdf(P, k).min() > 0,
                f"seed {seed}: routed", f"web {g['web']:.2f} mm, bend {g['bend_r_over_d']:.3f} D, {len(m.struts)} struts")


def test_fatigue():
    print("\nS10 Fatigue")
    f = em.fatigue(em.build_manifold().routes)
    _assert(abs(f["printed_p_inf"] - f["p_bar"] * f["printed_n"]) < 1e-6
            and abs(f["drilled_p_inf"] - f["p_bar"] * f["drilled_n"]) < 1e-6, "rated pressure = factor x cycle")
    _assert(f["printed_p_inf"] >= 150.0, "printed Y: infinite life to at least 150 bar",
            f"{f['printed_peak']:.0f} MPa peak, factor {f['printed_n']:.2f}, {f['printed_p_inf']:.0f} bar")
    _assert(f["drilled_n"] >= 1.0, "drilled cross-hole: infinite life at 210 bar",
            f"{f['drilled_peak']:.0f} MPa, factor {f['drilled_n']:.2f}")


def test_render_setup():
    print("\nS11 --render")
    seen = {}

    def fake_save(self, path, **kw):
        seen.update(mode=self.render_mode, bbox=self.show_bbox, floor=self.show_floor,
                    bv=self.build_volume, n=len(self.objects), **kw)

    orig = em.Scene.save_image
    em.Scene.save_image = fake_save
    try:
        em.render("unused.png", quick=True)
    finally:
        em.Scene.save_image = orig
    _assert(seen.get("mode") == "full" and not seen["bbox"] and not seen["floor"] and seen["bv"] is None,
            "full look, no bed, bounding box or floor")
    _assert(seen.get("n") == 2, "the body and the oil inside it")


if __name__ == "__main__":
    for t in (test_parity, test_clearance, test_bends, test_bore_overhang, test_islands, test_ports_and_pads,
              test_against_drilled, test_lipschitz, test_random, test_fatigue, test_render_setup):
        t()
    print()
    if _failures:
        print(f"{len(_failures)} failure(s)")
        sys.exit(1)
    print("all passed")
