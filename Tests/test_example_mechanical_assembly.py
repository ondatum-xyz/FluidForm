#!/usr/bin/env python3
"""
test_example_mechanical_assembly.py — the printed gearbox housing example
========================================================================
Examples/Advanced/example_mechanical_assembly.py, on WGSL where there's an
adapter (NumPy otherwise), no Taichi kernels:

S1  Every part is a CustomSDF (it has an IR form), and its NumPy and WGSL
    forms agree to f32 precision (printed, as-printed and cast builds)
S2  Every part's field is positive outside the bounds it reports
S3  Gears: each has its tooth count round the pitch circle, a pinion tooth
    meets a wheel gap at the pitch point, the teeth never overlap, and the
    profile shift keeps the 14-tooth pinion clear of undercut
S4  Assembly: no two parts overlap; shaft, bearing and housing nest round
    each bearing; base and lid meet over the same outline at the split
    face; each cap screw runs through a clearance hole in the lid into a
    blind tapped hole in the base, with 2 d of thread engaged; the base
    stands on the bed; the cutaway quarter is empty
S5  Interfaces: catalogue values (62xx bearing, ISO 273 clearance, tap
    drills, threads); machined holes print undersize -- bearing seats by
    STOCK on the radius, tapped holes under their tap drill -- and are full
    size once machined; the drain hole runs out flush with the sump floor
S6  The base and lid each print without support the way up they sit: no
    face overhangs more than 45 deg (creases are lines, not area; S7
    checks they still print)
S7  No islands: every layer of each part stands on the layer below
S8  No wall thinner than T_MIN: a ball of diameter T_MIN fits through
    every part of the solid (sharp corners excepted), on a voxel grid
    aligned with the fins
S9  No sealed pockets: every void in each part reaches the outside, so the
    powder comes out
S10 Against the cast-iron housing with the same internals and its own cast
    fins: at least 2x lighter at the same rated power (both bearing-limited),
    the cast fins counted in its heat shed, and more thermal rating printed
    than cast; at the printed housing's
    limit the gears keep S_H >= S_Hmin and S_F >= S_Fmin and the bearing
    seats move no more than half the ISO 1328 class 7 helix tolerance
S11 Each part's field is LIPSCHITZ-Lipschitz (the stock Thread primitives in
    the fasteners part carry their own bound)
S12 The fasteners part carries a Thread for each cap screw and both plugs
S13 --render sets the full look: path traced, no bed, box or floor, lid on,
    the quarter cut, the gears in colour

Run:
    python Tests/run_tests.py example_mechanical_assembly
    python Tests/test_example_mechanical_assembly.py
"""

import math
import os
import sys

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "Examples", "Advanced"))

import numpy as np
from scipy import ndimage

import example_mechanical_assembly as E
from fluidform.custom_sdf import CustomSDF
from fluidform.ir import nodes
from fluidform.primitives import lookup_thread

PASS = "\033[32mPASS\033[0m"
FAIL = "\033[31mFAIL\033[0m"
_failures = []


def _assert(cond, label, detail=""):
    if cond:
        print(f"  {PASS}  {label}" + (f"  ({detail})" if detail else ""))
    else:
        _failures.append(label)
        print(f"  {FAIL}  {label}" + (f": {detail}" if detail else ""))


def _wgsl_available():
    try:
        from fluidform.ir import wgsl_run
        return wgsl_run.available()
    except Exception:
        return False


WGSL = _wgsl_available()
BACKEND = "wgsl" if WGSL else "numpy"
OBJS, G = E.build_gearbox_objects()
BY = {o.name: o for o in OBJS}
BASE, LID, _ = E.housing_parts("printed", machined=False)          # as printed, assembled
BASE_M, LID_M, _ = E.housing_parts("printed", machined=True)       # as machined
RNG = np.random.default_rng(7)


def sdf(obj, pts):
    """The part's field at each point, on WGSL (in 1M chunks) or NumPy."""
    P = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
    return np.concatenate([np.asarray(obj.evaluate(P[i:i + 1_000_000], backend=BACKEND), np.float64)
                           for i in range(0, len(P), 1_000_000)])


def _box(o):
    return tuple(np.array(v, float) for v in o.sdf_bounds())


def _grad(obj, P, h=1e-2):
    return np.stack([(sdf(obj, P + h * e) - sdf(obj, P - h * e)) / (2 * h) for e in np.eye(3)], 1)


def test_parity():
    print("\nS1  CustomSDF parts, NumPy = WGSL")
    builds = [("printed", OBJS), ("as printed", E.build_gearbox_objects(machined=False)[0][:2]),
              ("cast", E.build_gearbox_objects(baseline="cast")[0])]
    for tag, objs in builds:
        for o in objs:
            _assert(isinstance(o, CustomSDF) and o.to_ir() is not None,
                    f"{tag} {o.name}: a CustomSDF with an IR form")
            if not WGSL:
                continue
            lo, hi = _box(o)
            ext = hi - lo
            near = RNG.uniform(lo, hi, size=(200000, 3))
            dn = o.evaluate(near, backend="numpy")
            pts = np.vstack([RNG.uniform(lo - 0.2 * ext, hi + 0.2 * ext, size=(20000, 3)),
                             near[np.argsort(np.abs(dn))[:20000]]])
            a = o.evaluate(pts, backend="numpy")
            w = np.asarray(o.evaluate(pts, backend="wgsl"), float)
            # f32 on the GPU: a few ulps of the value and of the coordinates (the
            # gears and balls are polar: an ulp of an angle times a radius of ~55).
            tol = 1e-5 * np.maximum(1.0, np.abs(a)) + 1e-6 * np.abs(pts).max(axis=1)
            err = float(np.max(np.abs(a - w) / tol))
            _assert(err < 1.0, f"{tag} {o.name}: NumPy and WGSL agree", f"{err:.2f} of the f32 tolerance")
    if not WGSL:
        print("  (no wgpu adapter: parity skipped)")


def test_bounds():
    print("\nS2  Bounds")
    for o in OBJS + [BASE, LID]:
        lo, hi = _box(o)
        P = RNG.uniform(lo, hi, size=(40000, 3))
        face = RNG.integers(0, 3, len(P))
        side = RNG.integers(0, 2, len(P))
        P[np.arange(len(P)), face] = np.where(side == 0, lo[face] - 0.05, hi[face] + 0.05)
        d = sdf(o, P)
        _assert(np.all(d > 0.0), f"{o.name}: positive outside its bounds", f"min {d.min():.4f}")


def test_gears():
    print("\nS3  Gears")
    for i, name in enumerate(("Pinion", "Wheel")):
        gear = G.gears[i]
        th = np.linspace(0.0, 2.0 * math.pi, 4000, endpoint=False)
        ring = np.column_stack([G.sx[i] + gear["rp"] * np.cos(th), G.ys + gear["rp"] * np.sin(th),
                                np.zeros_like(th)])
        solid = sdf(BY[name], ring) < 0.0
        teeth = int(np.count_nonzero(solid != np.roll(solid, 1))) // 2
        _assert(teeth == gear["n"], f"{name}: {gear['n']} teeth round the pitch circle", f"{teeth}")
    pitch = (G.x_p + G.gears[0]["rp"], G.ys, 0.0)
    dp, dw = sdf(BY["Pinion"], pitch)[0], sdf(BY["Wheel"], pitch)[0]
    _assert(dp < 0.0 and dw > 0.0, "a pinion tooth sits in a wheel gap at the pitch point",
            f"pinion {dp:+.3f}, wheel {dw:+.3f}")
    m = G.m
    P = RNG.uniform((pitch[0] - 3.0 * m, G.ys - 4.0 * m, -0.5 * G.face),
                    (pitch[0] + 3.0 * m, G.ys + 4.0 * m, 0.5 * G.face), size=(400000, 3))
    both = (sdf(BY["Pinion"], P) < 0.0) & (sdf(BY["Wheel"], P) < 0.0)
    _assert(not both.any(), "the teeth mesh without overlapping", f"{int(both.sum())} points")
    z_min = 2.0 * (1.0 - E.PROFILE_SHIFT) / math.sin(E.PRESSURE_ANGLE) ** 2
    _assert(G.gears[0]["n"] >= z_min, "the shifted pinion isn't undercut",
            f"{G.gears[0]['n']} teeth, limit {z_min:.1f} at x = +{E.PROFILE_SHIFT}")


def test_assembly():
    print("\nS4  Assembly")
    boxes = [_box(o) for o in OBJS]
    lo = np.min([b[0] for b in boxes], axis=0)
    hi = np.max([b[1] for b in boxes], axis=0)
    P = RNG.uniform(lo, hi, size=(1000000, 3))
    alo, ahi = _box(BY["Shafts"])
    P = np.vstack([P, RNG.uniform(alo, ahi, size=(1000000, 3))])     # the busy middle
    inside = np.stack([sdf(o, P) for o in OBJS], axis=1) < -0.05
    clashes = []
    for a in range(len(OBJS)):
        for b in range(a + 1, len(OBJS)):
            n = int((inside[:, a] & inside[:, b]).sum())
            if n:
                clashes.append(f"{OBJS[a].name}/{OBJS[b].name} {n}")
    _assert(not clashes, f"no two of the {len(OBJS)} parts overlap", ", ".join(clashes))
    for i in range(2):
        x, s = G.sx[i], G.shafts[i]
        bz = -G.bearing_z[i]
        d = [sdf(BY["Shafts"], (x, G.ys - 0.5 * s["rs"], bz))[0],
             sdf(BY["Bearings"], (x, G.ys - 0.5 * (s["rs"] + s["pitch_r"]), bz))[0],
             sdf(BY["Housing"], (x, G.ys - 0.5 * s["D"] - 1.0, bz))[0]]
        _assert(max(d) < 0.0, f"shaft {i}: shaft, bearing and housing in turn round the rear bearing",
                ", ".join(f"{v:+.2f}" for v in d))
    # The split face: base just below and lid just above are solid over the same outline,
    # leaving out the base's oil gutter (inside the end walls) and the lid's clearance holes.
    blo, bhi = _box(BASE)
    xz = RNG.uniform((blo[0], blo[2]), (bhi[0], bhi[2]), size=(200000, 2))
    keep = np.abs(np.abs(xz[:, 1]) - (G.zi - 0.5 * E.GUTTER_W)) > 0.5 * E.GUTTER_W + 0.1
    for bx, bz, *_ in G.p_lugs:                                  # every hole, cut-away screws too
        keep &= np.hypot(xz[:, 0] - bx, xz[:, 1] - bz) > E.CLEAR_R + 0.1
    xz = xz[keep]
    below = sdf(BASE, np.column_stack([xz[:, 0], np.full(len(xz), G.ys - 0.05), xz[:, 1]])) < 0
    above = sdf(LID, np.column_stack([xz[:, 0], np.full(len(xz), G.ys + 0.05), xz[:, 1]])) < 0
    _assert(np.mean(below != above) < 1e-3, "base and lid meet over the same outline at the split face",
            f"{100 * np.mean(below != above):.3f}% of the plane differs")
    # Cap screws: clear through the lid, threaded into a blind hole in the base.
    engaged = G.p_bolt_len - E.LAND_T
    ok = True
    for bx, bz in G.p_bolts:
        lid_air = sdf(LID, (bx, G.ys + 0.5 * E.LAND_T, bz))[0] > 0.0
        lid_wall = sdf(LID, (bx + E.CLEAR_R + 1.0, G.ys + 0.5 * E.LAND_T, bz))[0] < 0.0
        tap = sdf(BASE_M, (bx, G.ys - 0.5 * E.TAP_DEPTH, bz))[0] > 0.0
        blind = sdf(BASE_M, (bx, G.ys - E.TAP_DEPTH - 1.5, bz))[0] < 0.0
        ok &= bool(lid_air and lid_wall and tap and blind)
    _assert(ok, f"each of the {len(G.p_bolts)} cap screws: clearance in the lid, blind tapped hole in the base")
    _assert(2.0 * G.bolt_d <= engaged <= E.TAP_DEPTH, "thread engaged at least 2 d and short of the hole's bottom",
            f"{engaged:.0f} mm of an M8 in a {E.TAP_DEPTH:.0f} mm hole")
    hlo, hhi = _box(BY["Housing"])
    P = RNG.uniform((hlo[0], -1.0, hlo[2]), (hhi[0], 0.0, hhi[2]), size=(100000, 3))
    _assert(np.all(sdf(BY["Housing"], P) >= 0.0), "the base stands on the bed: nothing below y = 0")
    for o in (BY["Housing"], BY["Lid"]):
        olo, ohi = _box(o)
        P = RNG.uniform((G.x_p + 0.05, olo[1], 0.05), ohi, size=(100000, 3))
        _assert(np.all(sdf(o, P) > 0.0), f"{o.name}: the front-right quarter is cut away")


def test_interfaces():
    print("\nS5  Interfaces and machining stock")
    _assert(E.BEARINGS_62XX[20] == (47, 14, 13.5) and E.BEARINGS_62XX[30] == (62, 16, 20.3),
            "6204 and 6206 from the catalogue table")
    m8, plug = lookup_thread("M8"), lookup_thread(E.PLUG)
    _assert(m8.pitch_mm == 1.25 and plug.pitch_mm == 1.5, "M8 coarse and M16x1.5 plug threads")
    _assert(2 * E.CLEAR_R == 9.0, "ISO 273 medium clearance for M8: 9.0 mm")
    _assert(2 * E.TAP_PRINT_R < 6.8 and 2 * E.PLUG_PRINT_R < 14.5,
            "tapped holes print under their tap drill (6.8 for M8, 14.5 for M16x1.5)")
    for i, s in enumerate(G.shafts):
        x, r = G.sx[i], 0.5 * s["D"]
        for z in (G.bearing_z[i], -G.bearing_z[i]):
            p_in = (x, G.ys - (r - 0.5 * E.STOCK), z)               # inside the stock, under the axis
            printed, machined = sdf(BASE, p_in)[0], sdf(BASE_M, p_in)[0]
            _assert(printed < 0.0 and machined > 0.0,
                    f"bearing {i} seat at z = {z:+.0f}: {E.STOCK} mm stock printed, bored to D{s['D']}",
                    f"printed {printed:+.2f}, machined {machined:+.2f}")
    bx, bz = G.p_bolts[0]
    y = G.ys - 0.5 * E.TAP_DEPTH
    d = [sdf(BASE, (bx + E.TAP_PRINT_R - 0.2, y, bz))[0], sdf(BASE, (bx + E.TAP_PRINT_R + 0.2, y, bz))[0],
         sdf(BASE_M, (bx + 0.5 * G.bolt_d - 0.2, y, bz))[0]]
    _assert(d[0] > 0 and d[1] < 0 and d[2] > 0, "tapped hole: printed 6.0, opened to the thread",
            ", ".join(f"{v:+.2f}" for v in d))
    xd = G.p_x_hi + 1.0
    floor = sdf(BASE_M, (xd, G.p_floor + 0.3, 0.0))[0]
    _assert(floor > 0.0 and abs(G.p_drain_y - G.plug_r - G.p_floor) < 1e-9,
            "the drain hole runs out flush with the sump floor", f"{floor:+.2f} just above the floor")


def _surface_normals(o, n, bed):
    """Points on o's surface (projected) and their unit normals; drops samples
    on creases (|grad| < 0.97) and on the face the part prints from."""
    lo, hi = _box(o)
    P = RNG.uniform(lo, hi, size=(n, 3))
    S = P[np.abs(sdf(o, P)) < 0.6]
    for _ in range(3):
        g = _grad(o, S)
        S = S - sdf(o, S)[:, None] * g / np.maximum((g * g).sum(1, keepdims=True), 1e-6)
    g = _grad(o, S)
    gm = np.linalg.norm(g, axis=1)
    keep = (gm > 0.97) & (np.abs(sdf(o, S)) < 1e-3) & (S[:, 1] > bed + 0.3)
    return S[keep], g[keep] / gm[keep, None], 1.0 - float(np.mean(gm > 0.97))


def test_overhang():
    print("\nS6  Overhangs")
    limit = math.cos(math.radians(E.OVERHANG))
    for o, bed in ((BASE, 0.0), (LID, G.ys)):
        S, n, crease = _surface_normals(o, 24_000_000 if WGSL else 3_000_000, bed)
        bad = n[:, 1] < -(limit + 0.01)
        _assert(bad.mean() < 1e-4, f"{o.name}: no face overhangs more than {E.OVERHANG:g} deg",
                f"{len(n)} face samples, worst n_y {n[:, 1].min():.3f} vs {-limit:.3f}, {int(bad.sum())} over"
                + (f", e.g. {np.round(S[bad][0], 1)}" if bad.any() else ""))


def _voxels(o, h, origin=(0.0, 0.0, 0.0), pad=0.0):
    lo, hi = _box(o)
    axes = []
    for a in range(3):
        k0, k1 = np.floor((lo[a] - pad - origin[a]) / h), np.ceil((hi[a] + pad - origin[a]) / h)
        axes.append(origin[a] + h * np.arange(k0, k1 + 1))
    return axes


def test_islands():
    print("\nS7  Islands")
    h = 0.75 if WGSL else 1.5
    for o in (BASE, LID):
        axes = _voxels(o, h, (0.5 * h,) * 3)
        P = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
        solid = (sdf(o, P) < 0).reshape([len(a) for a in axes])
        j0 = int(np.argmax(solid.any(axis=(0, 2))))                   # the first layer, on the plate
        islands, tips = 0, 0
        for j in range(j0 + 1, solid.shape[1]):
            lab, n = ndimage.label(solid[:, j, :])
            if n == 0:
                continue
            below = ndimage.binary_dilation(solid[:, j - 1, :], iterations=1)   # a 45 deg step per layer
            held = set(np.unique(lab[below & (lab > 0)]).tolist())
            size = np.bincount(lab.ravel(), minlength=n + 1)
            for c in range(1, n + 1):
                if c not in held:
                    tips, islands = (tips + 1, islands) if size[c] == 1 else (tips, islands + 1)
        _assert(islands == 0, f"{o.name}: every layer stands on the one below",
                f"{islands} islands, {tips} single-voxel tips at {h} mm voxels")


def test_walls():
    print("\nS8  Minimum wall")
    if not WGSL:
        print("  (no wgpu adapter: the 0.375 mm wall scan is skipped)")
        return
    # 0.375 mm voxels put 24 to a fin pitch, so every fin is 5 voxels across.
    # A wall thinner than ~1.7 mm loses its middle to an opening by a ball of
    # radius r; a sharp corner loses only a sliver under ~0.3 mm deep.
    h, r, m, blk = 0.375, 0.5 * E.T_MIN - 0.05, 2.4, 24.0
    for o in (BASE, LID):
        lo, hi = _box(o)
        X, Y, Z = _voxels(o, h, (G.x_p, 0.5 * h, 0.5 * h), pad=m)
        thin = []
        for xa in np.arange(lo[0], hi[0], blk):
            xs = X[(X >= xa - m) & (X < xa + blk + m)]
            P = np.stack(np.meshgrid(xs, Y, Z, indexing="ij"), -1).reshape(-1, 3)
            sol = (sdf(o, P) < 0).reshape(len(xs), len(Y), len(Z))
            if not sol.any():
                continue
            jj, kk = np.where(sol.any(axis=(0, 2)))[0], np.where(sol.any(axis=(0, 1)))[0]
            j0, k0 = max(jj[0] - 3, 0), max(kk[0] - 3, 0)
            s = sol[:, j0:jj[-1] + 4, k0:kk[-1] + 4]
            depth = ndimage.distance_transform_edt(s) * h
            opened = ndimage.distance_transform_edt(depth <= r) * h <= r
            t = s & ~opened & (depth >= 0.4)
            core = (xs >= xa) & (xs < xa + blk)
            idx = np.argwhere(t[core])
            if len(idx):
                thin.append(np.column_stack([xs[core][idx[:, 0]], Y[j0 + idx[:, 1]], Z[k0 + idx[:, 2]]]))
        thin = np.concatenate(thin) if thin else np.zeros((0, 3))
        _assert(len(thin) == 0, f"{o.name}: no wall under {E.T_MIN:g} mm",
                f"{len(thin)} voxels" + (f", e.g. {np.round(thin[0], 1)}" if len(thin) else ""))


def test_powder():
    print("\nS9  No sealed pockets")
    h = 0.5 if WGSL else 1.0
    for o in (BASE, LID):
        axes = _voxels(o, h, (0.25 * h,) * 3, pad=2.0)
        P = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
        air = (sdf(o, P) >= 0).reshape([len(a) for a in axes])
        lab, n = ndimage.label(air)
        outside = lab[0, 0, 0]
        sealed = [c for c in range(1, n + 1) if c != outside]
        sizes = np.bincount(lab.ravel(), minlength=n + 1)
        _assert(not sealed, f"{o.name}: every void opens to the outside",
                f"{len(sealed)} sealed, {[int(sizes[c]) for c in sealed][:5]} voxels")


def test_against_cast():
    print("\nS10 Against the cast-iron housing")
    c = E.compare()
    E.print_report(c)
    cast, pr = c["cast"], c["printed"]
    _assert(c["mass_ratio"] >= 2.0, "at least 2x lighter",
            f"{pr['mass_g'] / 1e3:.2f} kg vs {cast['mass_g'] / 1e3:.2f} kg, {c['mass_ratio']:.2f}x")
    _assert(abs(pr["p_rated"] - cast["p_rated"]) < 1.0, "both housings carry the same rated power",
            f"{pr['p_rated'] / 1e3:.2f} kW vs {cast['p_rated'] / 1e3:.2f} kW")
    _assert(cast["heat"]["q_fins"] > 0.0 and len(G.c_fins_x) >= 3, "the cast baseline has fins, and they count",
            f"{len(G.c_fins_x)} fins, {cast['heat']['q_fins']:.0f} W")
    _assert(c["thermal_ratio"] > 1.0, "more thermal rating printed than cast",
            f"{pr['p_thermal'] / 1e3:.1f} kW vs {cast['p_thermal'] / 1e3:.1f} kW, {c['thermal_ratio']:.2f}x")
    g = pr["gears"]
    _assert(g["s_h"] >= E.S_HMIN - 1e-9 and min(g["s_f"]) >= E.S_FMIN,
            "the gears hold at the printed housing's limit",
            f"S_H {g['s_h']:.2f}, S_F {min(g['s_f']):.2f} at {pr['p_housing'] / 1e3:.1f} kW")
    lim = 0.5 * c["helix_tol_um"]
    _assert(pr["deflection_um"] <= lim and cast["deflection_um"] <= lim,
            "bearing seats within half the class 7 helix tolerance",
            f"printed {pr['deflection_um']:.1f} um, cast {cast['deflection_um']:.1f} um, limit {lim:.1f} um")
    _assert(G.wall >= E.CAST_WALL_MIN and G.p_t >= E.T_MIN, "each housing at or above its process's minimum wall")


def test_lipschitz():
    print("\nS11 Lipschitz")
    for tag, objs in (("printed", OBJS), ("as printed", [BASE, LID]),
                      ("cast", E.build_gearbox_objects(baseline="cast")[0])):
        worst = (0.0, "")
        for o in objs:
            lo, hi = _box(o)
            P = RNG.uniform(lo - 3.0, hi + 3.0, size=(200000, 3))
            D = RNG.normal(size=P.shape)
            D /= np.linalg.norm(D, axis=1)[:, None]
            h = 0.05
            r = float(np.max(np.abs(o.sdf_numpy(P + h * D, ()) - o.sdf_numpy(P, ())) / h))
            worst = max(worst, (r / o.LIPSCHITZ, o.name))
        _assert(worst[0] <= 1.0 + 1e-3, f"{tag}: every part within its declared LIPSCHITZ",
                f"worst {worst[1]} at {worst[0]:.4f} of it")


def test_threads():
    print("\nS12 Threads")
    threads = [n for n in nodes.walk(BY["Fasteners"].to_ir()) if isinstance(n, nodes.Thread)]
    _assert(len(threads) == len(G.p_bolts) + 2, "a Thread per cap screw, and the fill and drain plugs",
            f"{len(threads)} for {len(G.p_bolts)} screws")
    y = G.ys + E.LAND_T + G.explode + G.bolt_lift - 0.5 * G.p_bolt_len
    bx, bz = G.p_bolts[0]
    d = sdf(BY["Fasteners"], [(bx, y, bz), (bx + 0.75 * G.bolt_d, y, bz)])
    _assert(d[0] < 0.0 and d[1] > 0.0, "the screw's shank is solid on its axis, clear outside its thread",
            f"axis {d[0]:+.3f}, outside {d[1]:+.3f}")


def test_render_setup():
    print("\nS13 --render")
    seen = {}

    def fake_save(self, path, **kw):
        seen.update(mode=self.render_mode, bbox=self.show_bbox, floor=self.show_floor, bv=self.build_volume,
                    objs={o.name: o for o in self.objects}, **kw)

    orig = E.Scene.save_image
    E.Scene.save_image = fake_save
    try:
        E.render("unused.png", quick=True)
    finally:
        E.Scene.save_image = orig
    _assert(seen.get("mode") == "full" and not seen["bbox"] and not seen["floor"] and seen["bv"] is None,
            "full look, no bed, bounding box or floor")
    o = seen["objs"]
    _assert(o["Lid"].lift == 0.0 and o["Housing"].cutaway == 1, "lid on, the quarter cut")
    _assert(tuple(o["Pinion"].material.color) != tuple(o["Wheel"].material.color), "pinion and wheel in their own colours")


if __name__ == "__main__":
    print(f"(backend: {BACKEND})")
    for t in (test_parity, test_bounds, test_gears, test_assembly, test_interfaces, test_overhang,
              test_islands, test_walls, test_powder, test_against_cast, test_lipschitz, test_threads, test_render_setup):
        t()
    print()
    if _failures:
        print(f"{len(_failures)} failure(s)")
        sys.exit(1)
    print("all passed")
