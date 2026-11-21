#!/usr/bin/env python3
"""
test_pipe_engineering.py — the printed distribution header example
==================================================================
Example (Examples/Advanced/example_pipe_engineering.py):

S1  The WGSL and NumPy formulas agree (f32: 1e-5 of the value plus a few ulps
    of the coordinates), for the printed header and the fabricated one
S2  One circuit, sealed: the water reaches every outlet face from the inlet
    face through the bores (voxel flood fill), and every bore is wrapped in at
    least WALL of metal except where it opens at a port; no bore narrower
    than the DN25 flange bore
S3  Interfaces: EN 1092-1 bolt patterns (count and PCD) open through each
    flange; gasket faces flat metal (with machining stock) round the bore out
    past the raised face; outlet faces coplanar at their positions; the gauge
    port and foot holes are printed under their tap drills and open; the
    fabricated header has its flanges in the same places
S4  No support anywhere: no face of the part, inside or out, overhangs more
    than 45 deg (sampled faces; creases, where two faces meet, are lines and
    are left to S5)
S5  No islands: every layer stands on the layer below within a 45 deg step
S6  The powder drains: no sealed pocket of air anywhere in the part (blind
    holes open onto the plate drain when the part is cut off)
S7  Against the fabricated header: at least 2x less pressure lost from the
    inlet face to every outlet face; masses and welds reported
S8  The field is LIPSCHITZ-Lipschitz, so the tracer can't tunnel
S9  Positive outside the bounds, and the part fits the build envelope

Run:
    python Tests/run_tests.py pipe_engineering
    python Tests/test_pipe_engineering.py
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

import example_pipe_engineering as E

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
M = E.PrintedHeader()
F = E.FabricatedHeader(M.g)
G = M.g
LO, HI = map(np.asarray, M.sdf_bounds())
RNG = np.random.default_rng(7)


def _eval(P, obj=M):
    """The part's field: WGSL where there's an adapter (fast), NumPy otherwise."""
    backend = "wgsl" if WGSL else "numpy"
    return np.concatenate([np.asarray(obj.evaluate(P[i:i + 1_000_000], backend=backend), np.float64)
                           for i in range(0, len(P), 1_000_000)])


def _grad(f, P, h=1e-3):
    return np.stack([(f(P + h * e) - f(P - h * e)) / (2 * h) for e in np.eye(3)], 1)


def _voxels(h):
    axes = [np.arange(LO[a] + 0.5 * h, HI[a], h) for a in range(3)]
    P = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    return axes, P


H_VOX = 1.0 if WGSL else 2.0
AXES, PV = _voxels(H_VOX)
SHAPE = tuple(len(a) for a in AXES)
SOLID = (_eval(PV) < 0).reshape(SHAPE)


def test_parity():
    print("\nS1  WGSL vs NumPy")
    if not WGSL:
        print("  (no wgpu adapter: skipped)")
        return
    for obj in (M, F):
        lo, hi = map(np.asarray, obj.sdf_bounds())
        P = lo - 5.0 + RNG.random((150_000, 3)) * (hi - lo + 10.0)
        a = obj.evaluate(P, backend="numpy")
        b = np.asarray(obj.evaluate(P, backend="wgsl"), np.float64)
        tol = 1e-5 * np.maximum(1.0, np.abs(a)) + 4e-7 * np.abs(P).max(axis=1)
        err = np.abs(a - b)
        flips = int(((a < 0) != (b < 0))[np.abs(a) > 1e-3].sum())
        _assert(float((err / tol).max()) < 1.0 and flips == 0, f"{obj.name}: formulas agree",
                f"max |diff| {err.max():.1e} mm, {flips} sign flips")


def test_circuit():
    print("\nS2  One sealed circuit")
    g = G
    # Flood the bores from the inlet face.
    bore = (M.parts(PV)["bore"] < 0).reshape(SHAPE) & ~SOLID
    lab, _ = ndimage.label(bore)
    ix = 0                                            # the layer at the inlet face (x = -STOCK)
    jy = np.argmin(np.abs(AXES[1] - g.H0))
    kz = np.argmin(np.abs(AXES[2]))
    src = lab[ix, jy, kz]
    reached = []
    for xo in g.X:
        i = np.argmin(np.abs(AXES[0] - xo))
        reached.append(src > 0 and lab[i, -1, kz] == src)
    _assert(all(reached), "the inlet face reaches every outlet face through the bores",
            f"{sum(reached)}/{len(reached)} outlets")
    # Metal round every bore: from points on the bore wall, WALL outward is metal.
    P = LO + RNG.random((150_000, 3)) * (HI - LO)
    pb = M.parts(P)
    near = np.abs(pb["bore"]) < 2.0
    P = P[near]
    for _ in range(4):
        b = M.parts(P)["bore"]
        gb = _grad(lambda X: M.parts(X)["bore"], P)
        P = P - b[:, None] * gb / np.maximum((gb * gb).sum(1, keepdims=True), 1e-9)
    pr = M.parts(P)
    gb = _grad(lambda X: M.parts(X)["bore"], P)
    gm = np.linalg.norm(gb, axis=1)
    ok = (np.abs(pr["bore"]) < 1e-3) & (gm > 0.97)
    P, n = P[ok], gb[ok] / gm[ok, None]
    # Leave out the ports: past the faces, through the gauge boss, and where a branch leaves the run.
    q = P + (E.WALL - 0.15) * n
    in_port = (q[:, 0] < g.f50["f1"] + g.f50["C"]) | (q[:, 1] > g.YF - 30.0) | \
              (np.hypot(q[:, 0] - g.gauge_x, q[:, 2]) < g.gauge_r + 1.0)
    pq = M.parts(q)
    inside_bores = pq["bore"] < 0              # outward from one bore into another (a junction)
    check = ~in_port & ~inside_bores
    metal = pq["part"] < 0
    bad = check & ~metal
    _assert(bad.sum() == 0, f"at least WALL ({E.WALL} mm) of metal round every bore",
            f"{int(bad.sum())} of {int(check.sum())} wall samples thin" + (f", e.g. {P[bad][:1].round(1)}" if bad.any() else ""))
    rmin = min(min(s[6], s[7]) for s in M.segs)
    _assert(rmin >= G.ri25 - 1e-9, "no bore narrower than the DN25 flange bore", f"least radius {rmin:.2f} mm")


def test_interfaces():
    print("\nS3  Interfaces")
    g = G
    f50, f25 = g.f50, g.f25
    # Inlet: bolt holes on the PCD, through the flange thickness.
    kh = 0.5 * f50["K"] * math.sqrt(0.5)
    xs = np.linspace(-E.STOCK + 0.2, f50["f1"] + f50["C"] - 0.2, 12)
    pts = np.array([[x, g.H0 + sy * kh, sz * kh] for x in xs for sy in (-1, 1) for sz in (-1, 1)])
    _assert(bool((_eval(pts) > 0).all()), f"inlet: {f50['n']} x {f50['bolt']} holes open on the {f50['K']:g} PCD")
    th = RNG.random(20_000) * 2 * math.pi
    rr = np.sqrt(RNG.uniform((g.r_run[0] * E.H_MAX + 1.0) ** 2, (0.5 * f50["d1"] + 1.0) ** 2, 20_000))
    face = np.stack([np.full_like(th, -E.STOCK + 0.3), g.H0 + rr * np.sin(th), rr * np.cos(th)], 1)
    d = _eval(face)
    holes = np.min([np.hypot(face[:, 1] - g.H0 - sy * kh, face[:, 2] - sz * kh) for sy in (-1, 1) for sz in (-1, 1)], axis=0)
    _assert(bool((d[holes > 0.5 * f50["L"] + 0.5] < 0).all()), "inlet gasket face: flat metal round the bore past the raised face",
            f"printed {E.STOCK:g} mm proud of the finished face at x = 0")
    # Outlets: faces coplanar at YF + stock, bolt holes open, bores open.
    kh = 0.5 * f25["K"] * math.sqrt(0.5)
    ok_holes, ok_face, ok_bore = True, True, True
    for xo in g.X:
        ys = np.linspace(g.YF - f25["f1"] - f25["C"] + 0.2, g.y_top - 0.2, 10)
        pts = np.array([[xo + sx * kh, y, sz * kh] for y in ys for sx in (-1, 1) for sz in (-1, 1)])
        ok_holes &= bool((_eval(pts) > 0).all())
        rr = np.sqrt(RNG.uniform((g.ri25 + 0.5) ** 2, (0.5 * f25["d1"] + 1.0) ** 2, 5000))
        th = RNG.random(5000) * 2 * math.pi
        face = np.stack([xo + rr * np.cos(th), np.full_like(th, g.y_top - 0.3), rr * np.sin(th)], 1)
        holes = np.min([np.hypot(face[:, 0] - xo - sx * kh, face[:, 2] - sz * kh) for sx in (-1, 1) for sz in (-1, 1)], axis=0)
        ok_face &= bool((_eval(face)[holes > 0.5 * f25["L"] + 0.5] < 0).all())
        above = _eval(np.array([[xo, g.y_top + 0.2, 0.0], [xo + g.ri25 + 0.5, g.y_top + 0.2, 0.0]]))
        axis = _eval(np.array([[xo, y, 0.0] for y in np.linspace(g.YF - 60.0, g.y_top - 0.1, 30)]))
        ok_bore &= bool((axis > 0).all() and (above > 0).all())
    _assert(ok_holes, f"outlets: {f25['n']} x {f25['bolt']} holes open on the {f25['K']:g} PCD")
    _assert(ok_face, "outlet gasket faces: coplanar, flat metal round the bore past the raised face",
            f"y = {g.y_top:g} printed, {g.YF:g} finished, at x = {', '.join(f'{v:g}' for v in g.X)}")
    _assert(ok_bore, "outlet bores open up through their faces")
    # Machined later: printed under the tap drill, open on the axis.
    gp = _eval(np.array([[g.gauge_x, y, 0.0] for y in np.linspace(g.H0, g.gauge_top + 0.5, 20)]))
    gw = _eval(np.array([[g.gauge_x + g.gauge_hole_r + 0.5, g.gauge_top - 5.0, 0.0]]))
    _assert(bool((gp > 0).all() and gw[0] < 0 and 2 * g.gauge_hole_r < E.G14_TAP_DRILL),
            "gauge port G1/4: open into the run, printed under the tap drill",
            f"{2 * g.gauge_hole_r:.1f} mm vs {E.G14_TAP_DRILL} drill")
    fh = [bool((_eval(np.array([[xf, y, sz * g.foot_hole_z] for y in np.linspace(0.1, g.foot_hole_depth, 8)])) > 0).all())
          for xf in g.feet for sz in (-1, 1)]
    cover = _eval(np.array([[xf, g.foot[1] - 0.5, g.foot_hole_z] for xf in g.feet]))
    _assert(all(fh) and bool((cover < 0).all()) and 2 * g.foot_hole_r < E.M10_TAP_DRILL,
            "feet: 2 x M10 blind holes each, open from below, printed under the tap drill",
            f"{2 * g.foot_hole_r:.1f} mm vs {E.M10_TAP_DRILL} drill")
    # The fabricated header has the same interfaces in the same places.
    pts = [[1.0, g.H0 + 0.5 * f50["d1"] - 3.0, 0.0]] + [[xo + 0.5 * (g.ri25 + 0.5 * f25["d1"]), g.YF - 0.5, 0.0] for xo in g.X]
    _assert(bool((_eval(np.array(pts), F) < 0).all()) and bool((_eval(np.array([[xo, g.YF - 5.0, 0.0] for xo in g.X]), F) > 0).all()),
            "the fabricated header's flange faces are in the same places")


def _surface(n, iters=6):
    """Points on the part's surface (Newton projection from random points)."""
    P = LO + RNG.random((n, 3)) * (HI - LO)
    d = _eval(P)
    P = P[np.abs(d) < 3.0]
    for _ in range(iters):
        d = _eval(P)
        g = _grad(_eval, P, 1e-2)
        P = P - d[:, None] * g / np.maximum((g * g).sum(1, keepdims=True), 1e-9)
    d = _eval(P)
    return P[np.abs(d) < 2e-3]


def test_overhang():
    print("\nS4  No face overhangs more than 45 deg")
    S = _surface(1_500_000 if WGSL else 300_000)
    S = S[(S[:, 1] > 0.3)]                            # the plate holds the bottom faces
    g = _grad(_eval, S, 2e-2)
    gm = np.linalg.norm(g, axis=1)
    face = gm > 0.97
    n = g[face] / gm[face, None]
    limit = math.cos(math.radians(E.OVERHANG))
    bad = n[:, 1] < -(limit + 0.01)
    _assert(bad.mean() < 0.001, "no downward face flatter than 45 deg",
            f"worst n_y {n[:, 1].min():.3f} vs -{limit:.3f}, {100 * bad.mean():.3f}% over of {len(n)} faces, "
            f"{100 * (1 - face.mean()):.1f}% of samples on creases" + (f", e.g. {S[face][bad][:2].round(1).tolist()}" if bad.any() else ""))


def test_islands():
    print("\nS5  No islands")
    solid = SOLID
    islands, tips, where = 0, 0, []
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
                    i, k = np.argwhere(lab == c)[0]
                    where.append((round(AXES[0][i]), round(AXES[1][j]), round(AXES[2][k])))
    _assert(islands == 0, "every layer stands on the one below",
            f"{islands} islands, {tips} single-voxel tips at {H_VOX} mm voxels" + (f", e.g. {where[:3]}" if where else ""))


def test_powder():
    print("\nS6  The powder drains")
    void = np.pad(~SOLID, 1, constant_values=True)
    void[:, 0, :] = False                              # the plate is not an exit
    lab, n = ndimage.label(void)
    outside = lab[0, 1, 1]
    sizes = np.bincount(lab.ravel(), minlength=n + 1)
    pockets = [c for c in range(1, n + 1) if c != outside and sizes[c] > 0]
    # A pocket that opens onto the plate (the feet's pilot holes) drains when the part is cut off.
    on_plate = set(np.unique(lab[:, 1, :]).tolist())
    sealed = [c for c in pockets if c not in on_plate]
    _assert(not sealed, "no sealed pocket",
            f"{len(sealed)} sealed, largest {max([sizes[c] for c in sealed], default=0)} voxels; "
            f"{len(pockets) - len(sealed)} open onto the plate and drain at cut-off")


def test_headline():
    print("\nS7  Against the fabricated header")
    c = E.compare(M, F, samples=600_000 if WGSL else 200_000, backend="wgsl" if WGSL else "numpy")
    worst = min(c["loss_ratio"])
    _assert(worst >= 2.0, "at least 2x less pressure lost to every outlet",
            ", ".join(f"outlet {i + 1}: {a:.2f} -> {b:.2f} kPa ({r:.1f}x)" for i, (a, b, r) in
                      enumerate(zip(c["loss_fabricated_kpa"], c["loss_printed_kpa"], c["loss_ratio"]))))
    print(f"        mass {c['mass_fabricated_kg']:.2f} kg fabricated, {c['mass_printed_kg']:.2f} kg printed; "
          f"welds {c['welds'][1]} -> {c['welds'][0]}")


def test_lipschitz():
    print("\nS8  Lipschitz")
    for obj in (M, F):
        lo, hi = map(np.asarray, obj.sdf_bounds())
        P = lo - 3.0 + RNG.random((150_000, 3)) * (hi - lo + 6.0)
        D = RNG.normal(size=P.shape)
        D /= np.linalg.norm(D, axis=1)[:, None]
        h = 0.05
        r = np.abs(obj.sdf_numpy(P + h * D, ()) - obj.sdf_numpy(P, ())) / h
        _assert(r.max() <= obj.LIPSCHITZ + 1e-3, f"{obj.name}: |grad| <= {obj.LIPSCHITZ}", f"max {r.max():.4f}")


def test_bounds():
    print("\nS9  Bounds and envelope")
    for obj in (M, F):
        lo, hi = map(np.asarray, obj.sdf_bounds())
        P = RNG.random((60_000, 3)) * (hi - lo) + lo
        face = RNG.integers(0, 3, len(P))
        side = RNG.integers(0, 2, len(P))
        P[np.arange(len(P)), face] = np.where(side == 0, lo[face] - 0.1, hi[face] + 0.1)
        _assert(obj.sdf_numpy(P, ()).min() > 0.0, f"{obj.name}: positive outside the bounds")
    size = HI - LO
    _assert(bool((size <= np.asarray(E.ENVELOPE)).all()), "fits the build envelope",
            f"{size[0]:.0f} x {size[1]:.0f} x {size[2]:.0f} mm in {' x '.join(f'{v:g}' for v in E.ENVELOPE)}")


if __name__ == "__main__":
    for t in (test_parity, test_circuit, test_interfaces, test_overhang, test_islands, test_powder,
              test_headline, test_lipschitz, test_bounds):
        t()
    print()
    if _failures:
        print(f"{len(_failures)} failure(s)")
        sys.exit(1)
    print("all passed")
