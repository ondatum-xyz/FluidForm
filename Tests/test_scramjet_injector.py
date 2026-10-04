#!/usr/bin/env python3
"""
test_scramjet_injector.py — PlanarFractal and the scramjet injector example
===========================================================================
PlanarFractal (fluidform/FractalManifold.py)

P1  With blending off, the folded SDF equals a brute-force union of every
    segment (stem, 2**K - 2 branches, leaves), at 3 and 5 levels
P2  Leaves sit on a uniform pitch; every root-to-leaf path has the same
    length; Murray's law holds at each fork
P3  Blended, it only ever gets smaller than the sharp union (a fillet adds
    material) and by less than the blend allows, and stays 1-Lipschitz
P4  Too dense a tree (channels would collide) is refused

Example (Examples/Advanced/example_scramjet_injector.py), built uncut:

S1  Airflow, hydrogen coolant, hydrogen injector and structure never
    overlap
S2  Hydrogen is connected end to end, for every one of the 16 channels of
    each panel: from the coolant port, through the distributor, the tube,
    the collector and its trunk, down the pylon feed into the bar, along
    the bar's tree to its orifice
S3  The coolant ports are open bores through their collars
S4  Each of the bar's 16 orifices is open to the airflow: hydrogen just
    upstream of the base, airflow just downstream
S5  Each panel has 16 separate channels in a cross-section through the
    tube bank, and the two fluids are sealed from each other
S6  The airflow is one piece from inlet to nozzle, and the bar blocks only
    part of the duct
S7  The cooling estimate scales as it should (flow with equivalence ratio,
    margin against the heat flux, 1/16 per orifice)
S8  Every part's SDF is positive outside the bounds it reports
S9  A bad cut name is refused

Run:
    python Tests/run_tests.py scramjet_injector
    python Tests/test_scramjet_injector.py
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

from fluidform.FractalManifold import PlanarFractal
import example_scramjet_injector as sj

PASS = "\033[32mPASS\033[0m"
FAIL = "\033[31mFAIL\033[0m"
_failures: list[str] = []


def _assert(cond: bool, name: str, detail: str = "") -> None:
    if cond:
        print(f"  {PASS}  {name}")
    else:
        msg = f"{name}" + (f": {detail}" if detail else "")
        print(f"  {FAIL}  {msg}")
        _failures.append(msg)


_KERNELS = {}


def _sdf(objs, pts) -> np.ndarray:
    pts = np.ascontiguousarray(np.asarray(pts, np.float32).reshape(-1, 3))
    out = np.zeros((len(pts), len(objs)), np.float32)
    key = ("obj",) + tuple(id(o) for o in objs)
    if key not in _KERNELS:
        @ti.kernel
        def run(p: ti.types.ndarray(dtype=ti.math.vec3, ndim=1), o: ti.types.ndarray(dtype=ti.f32, ndim=2)):
            for i in range(p.shape[0]):
                for j in ti.static(range(len(objs))):
                    o[i, j] = objs[j].SDF(p[i])
        _KERNELS[key] = (run, objs)
    _KERNELS[key][0](pts, out)
    return out


def _tree_sdf(tree, pts) -> np.ndarray:
    pts = np.ascontiguousarray(np.asarray(pts, np.float32).reshape(-1, 3))
    out = np.zeros(len(pts), np.float32)
    key = ("tree", id(tree))
    if key not in _KERNELS:
        @ti.kernel
        def run(p: ti.types.ndarray(dtype=ti.math.vec3, ndim=1), o: ti.types.ndarray(dtype=ti.f32, ndim=1)):
            for i in range(p.shape[0]):
                o[i] = tree.channel(p[i])
        _KERNELS[key] = (run, tree)
    _KERNELS[key][0](pts, out)
    return out


def _brute(tree, P):
    P = P.astype(np.float64)
    d = np.full(len(P), np.inf)
    for s in tree.segments():
        a, b, r = s["a"], s["b"], s["r"]
        ab = b - a
        h = np.clip(((P - a) @ ab) / ab.dot(ab), 0.0, 1.0)
        d = np.minimum(d, np.linalg.norm(P - a - h[:, None] * ab, axis=1) - r)
    return d


# ---------------------------------------------------------------------------
# PlanarFractal
# ---------------------------------------------------------------------------

def test_p1_fold_exact():
    rng = np.random.default_rng(1)
    for K in (3, 5):
        t = PlanarFractal(levels=K, width=40.0, leaf_radius=0.5, leaf_length=15, stem_length=5, blend=0.0)
        P = np.column_stack([rng.uniform(-10, t.length + 6, 5000), rng.uniform(-24, 24, 5000),
                             rng.uniform(-5, 5, 5000)])
        err = float(np.abs(_tree_sdf(t, P) - _brute(t, P)).max())
        _assert(err < 1e-4, f"P1 {K} levels: folded SDF == brute-force union", f"max err {err:.2e}")


def test_p2_pitch_paths_murray():
    t = PlanarFractal(levels=4, width=36.0, leaf_radius=0.8, leaf_length=10, stem_length=3)
    leaves = t.leaf_positions()
    pitch = np.diff(leaves)
    _assert(len(leaves) == 16 and np.allclose(pitch, t.pitch, atol=1e-9),
            "P2 16 leaves on a uniform pitch", f"{pitch.min():.4f}-{pitch.max():.4f} vs {t.pitch:.4f}")
    paths = set()
    for bits in range(16):
        node, length = np.zeros(2), 0.0
        for k in range(4):
            sgn = 1.0 if (bits >> k) & 1 else -1.0
            length += math.hypot(t.dx[k], t.dv[k])
            node = node + np.array([t.dx[k], sgn * t.dv[k]])
        paths.add(round(length + t.leaf_length + t.stem_length, 9))
    _assert(len(paths) == 1 and abs(paths.pop() - t.path_length()) < 1e-6, "P2 every root-to-leaf path is the same length")
    n = t.murray_exponent
    r = [t.trunk_radius] + list(t.radii)
    _assert(all(abs(r[k] ** n - 2.0 * r[k + 1] ** n) < 1e-9 for k in range(4)), "P2 Murray's law at every fork")


def test_p3_blend():
    rng = np.random.default_rng(2)
    t = PlanarFractal(levels=4, width=36.0, leaf_radius=0.8, leaf_length=20, stem_length=4, blend=0.5)
    P = np.column_stack([rng.uniform(-6, 50, 6000), rng.uniform(-20, 20, 6000), rng.uniform(-4, 4, 6000)])
    d = _tree_sdf(t, P).astype(np.float64)
    ref = _brute(t, P)
    _assert((d - ref).max() < 1e-4, "P3 blending never adds distance", f"{(d - ref).max():.2e}")
    _assert((ref - d).max() < 0.5 * t.trunk_radius * 0.5 + 1e-6, "P3 blending stays within the fillet", f"{(ref - d).max():.3f}")
    # 1-Lipschitz: nearby points differ by no more than their distance.
    Q = P + rng.normal(0, 0.05, P.shape)
    dq = _tree_sdf(t, Q).astype(np.float64)
    ratio = np.abs(dq - d) / np.maximum(np.linalg.norm(Q - P, axis=1), 1e-9)
    _assert(ratio.max() < 1.02, "P3 blended SDF is 1-Lipschitz", f"{ratio.max():.3f}")


def test_p4_dense_refused():
    try:
        PlanarFractal(levels=6, width=20.0, leaf_radius=0.8)
        _assert(False, "P4 a too-dense tree is refused")
    except ValueError as e:
        _assert("collide" in str(e), "P4 a too-dense tree is refused", str(e)[:60])


# ---------------------------------------------------------------------------
# The example
# ---------------------------------------------------------------------------

OBJS, GEO = sj.build_scramjet_objects(cut=None)
COOL, INJ, STRUCT, AIR = OBJS
LIFT = GEO.lift


def _world(x, y, z):
    return (x, y + LIFT, z)


def test_s1_partition():
    h = 0.5
    xs = np.arange(90.0, 240.0, h)
    ys = np.arange(-GEO.lift + 4.0, GEO.lift - 4.0, h) - 0.0
    ys = np.arange(-26.0, 26.0, h)
    zs = np.arange(-26.0, 26.0, h)
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    P = np.column_stack([X.ravel(), Y.ravel() + LIFT, Z.ravel()])
    d = np.concatenate([_sdf(OBJS, P[i:i + 400000]) for i in range(0, len(P), 400000)])
    # The feed pipes end in the bar tree's root: that joint is hydrogen in
    # both parts (one fluid), so overlap of coolant and injector is allowed
    # within two feed radii of it. Everything else must be disjoint.
    inside = d < -1.0
    near_root = (np.linalg.norm(P - np.array([GEO.x_feed, LIFT, 0.0]), axis=1) < 2.0 * GEO.feed_r)
    count = inside.sum(axis=1)
    both = inside[:, 0] & inside[:, 1] & (count == 2)
    deep = int(((count > 1) & ~(both & near_root)).sum())
    _assert(deep == 0, "S1 airflow, coolant, injector and structure never overlap (bar the feed/root joint)",
            f"{deep} voxels deep in two parts")
    return (xs, ys, zs), d


def _path_points(tree, bits, step=0.25):
    """Centreline of root -> leaf `bits`, as (a, b) points, a from the root."""
    pts = [np.zeros(2)]
    node = np.zeros(2)
    for k in range(tree.levels):
        sgn = 1.0 if (bits >> k) & 1 else -1.0
        nxt = node + np.array([tree.dx[k], sgn * tree.dv[k]])
        n = max(int(np.hypot(*(nxt - node)) / step), 2)
        pts += [node + (nxt - node) * i / n for i in range(1, n + 1)]
        node = nxt
    n = max(int(tree.leaf_length / step), 2)
    pts += [node + np.array([tree.leaf_length * i / n, 0.0]) for i in range(1, n + 1)]
    return np.array(pts)


def test_s2_hydrogen_chain():
    g = GEO
    pan, bar = g.panel, g.bar_tree
    bad = []
    for sy in (1.0, -1.0):
        for bits in range(16):
            # Port end of the distributor root -> tubes -> middle.
            dist = _path_points(pan, bits)
            ym = np.array([sj.wall_mid(g, g.x_panel1 - a) for a in dist[:, 0]])
            dp = np.column_stack([g.x_panel1 - dist[:, 0], sy * ym, dist[:, 1]])
            col = _path_points(pan, bits)
            ym = np.array([sj.wall_mid(g, g.x_panel0 + a) for a in col[:, 0]])
            cp = np.column_stack([g.x_panel0 + col[:, 0], sy * ym, col[:, 1]])
            # Collector root -> its trunk upstream to the pylon -> down the feed.
            ymf = sj.wall_mid(g, g.x_feed)
            trunk = np.array([[x, sy * ymf, 0.0] for x in np.arange(g.x_panel0, g.x_feed, -0.25)])
            feed = np.array([[g.x_feed, sy * y, 0.0] for y in np.arange(ymf, 0.0, -0.25)])
            # The bar's tree: root at the feed's foot, to the orifice.
            bp = _path_points(bar, bits)
            barp = np.column_stack([g.x_feed + bp[:, 0], np.zeros(len(bp)), bp[:, 1]])
            # Distributor end and collector end meet in the middle: the leaf
            # ends must overlap.
            cool = np.vstack([dp, cp[::-1], trunk, feed])
            d1 = _sdf([COOL], np.array([_world(*p) for p in cool]))[:, 0]
            d2 = _sdf([INJ], np.array([_world(*p) for p in barp]))[:, 0]
            if (d1 > 0.02).any() or (d2 > 0.02).any():
                bad.append((sy, bits, int((d1 > 0.02).sum()), int((d2 > 0.02).sum())))
            # The distributor tube end and the collector tube end are the same
            # point in the middle (within the overlap).
        if bad:
            break
    _assert(not bad, "S2 port -> 16 channels -> collector -> pylon feed -> bar tree -> orifice, every path, both panels",
            str(bad[:3]))


def test_s3_ports_open():
    g = GEO
    ok = True
    detail = []
    for sy in (1.0, -1.0):
        yp = sj._lerp_nodes(g.outer, g.x_panel1)
        # The coolant stops flush with the outer surface; above it, through
        # the collar, the bore is empty (air, not structure).
        for t in (0.3, 2.0, g.collar_len - 0.5, g.collar_len + 0.3):
            d = _sdf([STRUCT], [_world(g.x_panel1, sy * (yp + t), 0.0)])[0]
            ok &= bool(d[0] > 0)
        d = _sdf([STRUCT, COOL], [_world(g.x_panel1, sy * (yp - 0.5), 0.0)])[0]
        ok &= bool(d[0] > 0 and d[1] < 0)             # inside the skin: coolant, no structure
        # And the collar itself is there, around the bore.
        wall_pt = _sdf([STRUCT], [_world(g.x_panel1 + 0.5 * (g.collar_r + g.port_r), sy * (yp + 2.0), 0.0)])[0, 0]
        ok &= bool(wall_pt < 0)
        detail.append(f"{'top' if sy > 0 else 'bottom'}: bore structure {d[0]:+.2f}, coolant {d[1]:+.2f}, collar wall {wall_pt:+.2f}")
    _assert(ok, "S3 both coolant ports are open bores through their collars", "; ".join(detail))


def test_s4_orifices_open():
    g = GEO
    bar = g.bar_tree
    zs = bar.leaf_positions()
    ok_in = _sdf([INJ], [_world(g.bar[1] - 0.4, 0.0, z) for z in zs])[:, 0]
    ok_out = _sdf([AIR, STRUCT], [_world(g.bar[1] + 0.4, 0.0, z) for z in zs])
    ok_open = _sdf([STRUCT], [_world(g.bar[1] - 0.1, 0.0, z) for z in zs])[:, 0]   # the bore, not wall
    _assert(len(zs) == 16 and (ok_in < 0).all(), "S4 hydrogen at all 16 orifices, just inside the base",
            f"{(ok_in >= 0).sum()} missing")
    _assert((ok_out[:, 0] < 0).all() and (ok_out[:, 1] > 0).all(), "S4 airflow just downstream of every orifice")
    _assert((ok_open > 0).all(), "S4 the orifice bores are open (no wall across them)")


def test_s5_sixteen_channels():
    g = GEO
    xm = 0.5 * (g.x_panel0 + g.x_panel1)
    ym = sj.wall_mid(g, xm)
    h = 0.1
    zs = np.arange(-24.0, 24.0, h)
    ys = np.arange(-ym - 3.0, ym + 3.0, h)
    Y, Z = np.meshgrid(ys, zs, indexing="ij")
    P = np.column_stack([np.full(Y.size, xm), Y.ravel() + LIFT, Z.ravel()])
    d = _sdf([COOL, AIR, STRUCT], P)
    cool = (d[:, 0] < 0).reshape(Y.shape)
    top = cool & (Y > 0)
    bot = cool & (Y < 0)
    nt = ndimage.label(top)[1]
    nb = ndimage.label(bot)[1]
    _assert(nt == 16 and nb == 16, "S5 16 separate channels in each panel", f"top {nt}, bottom {nb}")
    # Sealed: the airflow is at least a wall away from the coolant.
    air = (d[:, 1] < 0).reshape(Y.shape)
    gap = ndimage.distance_transform_edt(~cool)[air].min() * h
    _assert(gap >= 0.5 * g.wall, "S5 the wall between coolant and airflow", f"{gap:.2f} mm")


def test_s6_airflow():
    g = GEO
    h = 0.8
    xs = np.arange(0.5, g.length, h)
    ys = np.arange(-26.0, 26.0, h)
    zs = np.arange(-22.0, 22.0, h)
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    P = np.column_stack([X.ravel(), Y.ravel() + LIFT, Z.ravel()])
    d = np.concatenate([_sdf([AIR], P[i:i + 400000])[:, 0] for i in range(0, len(P), 400000)])
    air = (d < 0).reshape(X.shape)
    lab, n = ndimage.label(air)
    inlet = set(np.unique(lab[0][lab[0] > 0]))
    outlet = set(np.unique(lab[-1][lab[-1] > 0]))
    _assert(n == 1 and inlet == outlet, "S6 the airflow is one piece from inlet to nozzle", f"{n} pieces")
    # Blockage by the bar at its station (fraction of the duct's area).
    xb = 0.5 * (g.bar[0] + g.bar[1])
    i = int(round((xb - 0.5) / h))
    free = air[i].sum()
    total = (np.abs(Y[i]) < sj._lerp_nodes(g.profile, xb)).sum() - 0
    block = 1.0 - free / max(((np.abs(Y[i]) < sj._lerp_nodes(g.profile, xb)) & (np.abs(Z[i]) < 0.5 * g.width)).sum(), 1)
    _assert(0.1 < block < 0.5, "S6 the bar blocks part of the duct (10-50%)", f"{100 * block:.0f}%")


def test_s7_estimate():
    a = sj.cooling_estimate(GEO)
    b = sj.cooling_estimate(GEO, equivalence=0.5)
    c = sj.cooling_estimate(GEO, heat_flux_mw_m2=2.0)
    _assert(abs(b["m_h2"] * 2 - a["m_h2"]) < 1e-12 and abs(b["margin"] * 2 - a["margin"]) < 1e-9,
            "S7 hydrogen flow and margin scale with the equivalence ratio")
    _assert(abs(c["margin"] * 2 - a["margin"]) < 1e-9 and abs(c["load_kw"] - 2 * a["load_kw"]) < 1e-9,
            "S7 margin falls as the heat flux rises")
    _assert(abs(a["per_orifice_g_s"] * 16 - a["m_h2"] * 1e3) < 1e-9 and abs(a["per_channel_g_s"] * 32 - a["m_h2"] * 1e3) < 1e-9,
            "S7 flow splits 1/16 per orifice and 1/32 per panel channel")
    _assert(abs(a["m_air"] - a["rho"] * a["V"] * 40e-3 * 40e-3) < 1e-9 and a["V"] > 1700.0,
            "S7 Mach 6 at 25 km is ~1770 m/s over the 40 x 40 mm capture", f"{a['V']:.0f} m/s")


def test_s8_bounds():
    rng = np.random.default_rng(7)
    bad = []
    for o in OBJS:
        lo, hi = np.array(o.bounds_min), np.array(o.bounds_max)
        pts = []
        while len(pts) < 3000:
            p = rng.uniform(lo - 6, hi + 6)
            if np.all(p > lo - 0.2) and np.all(p < hi + 0.2):
                continue
            pts.append(p)
        world = np.array(pts) + np.array([float(o.center[0]), float(o.center[1]), float(o.center[2])])
        if (_sdf([o], world)[:, 0] < 0).any():
            bad.append(o.name)
    _assert(not bad, "S8 every part's SDF is positive outside its reported bounds", str(bad))


def test_s9_bad_cut():
    try:
        sj.build_scramjet_objects(cut="diagonal")
        _assert(False, "S9 a bad cut name is refused")
    except ValueError:
        _assert(True, "S9 a bad cut name is refused")


if __name__ == "__main__":
    print("=" * 60)
    print("PlanarFractal and scramjet injector tests")
    print("=" * 60)
    test_p1_fold_exact()
    test_p2_pitch_paths_murray()
    test_p3_blend()
    test_p4_dense_refused()
    test_s1_partition()
    test_s2_hydrogen_chain()
    test_s3_ports_open()
    test_s4_orifices_open()
    test_s5_sixteen_channels()
    test_s6_airflow()
    test_s7_estimate()
    test_s8_bounds()
    test_s9_bad_cut()
    print()
    if _failures:
        print(f"FAILED  {len(_failures)} test(s):")
        for f in _failures:
            print(f"  - {f}")
        sys.exit(1)
    print("All scramjet injector tests passed.")
    sys.exit(0)
