#!/usr/bin/env python3
"""
test_scramjet_injector.py — PlanarFractal and the axisymmetric scramjet example
===============================================================================
PlanarFractal (fluidform/FractalManifold.py)

P1  With blending off, the folded SDF equals a brute-force union of every
    segment (stem, 2**K - 2 branches, leaves), at 3 and 5 levels
P2  Leaves sit on a uniform pitch; every root-to-leaf path has the same
    length; Murray's law holds at each fork
P3  Blended, it only ever gets smaller than the sharp union (a fillet adds
    material) and by less than the blend allows, and stays 1-Lipschitz
P4  Too dense a tree (channels would collide) is refused

Example (Examples/Advanced/example_scramjet_injector.py), built uncut, the
way it prints. S1, S2b, S6, S11, S12 and S15-S17 share one voxel grid of
the whole engine at 0.3 mm:

S1  Airflow, hydrogen and structure never overlap (voxel centres and
    random samples)
S2  Hydrogen runs end to end along each of the 12 identical paths: up the
    axial bore from the port on the bed, out along the star, down the
    spike to the inner header (a full ring), through the gyroid core, out
    of the outer header (a full ring), up the cowl's inner layer, over the
    hairpin, down its outer layer, to the orifice. Walked along every
    centreline. S2b: and in the voxel grid the port's component (6-
    connected) reaches all 12 orifices and both headers' rings
S3  The supply port opens on the bed face, in a solid plug
S4  Each of the 12 orifices opens into the combustor: hydrogen just inside
    the wall, air just outside, and no wall across the bore
S5  Every channel has at least a 0.5 mm skin to the air and to the outside,
    except at its own orifice, its header and the supply port
S6  The airflow is one piece from the capture lip to the nozzle exit, and
    the lattice blocks 40-85% of the duct at the core's middle
S7  The estimate scales as it should (flow with equivalence ratio, the heat
    balance closes, the air's drop is fuel-limited) and Mach 6 at 25 km is
    ~1770 m/s over the capture area
S8  Every part's SDF is positive outside the bounds it reports
S9  A bad cut name is refused
S10 By design: every channel segment, the core's two faces and both
    headers' sides are at least self_supporting_deg + 5° from horizontal
S11 The structure prints as it stands: layer by layer, every solid voxel
    lies within the self-supporting angle of solid in the layer below
    (as H12 in test_heat_exchanger_geometry.py)
S12 No closed cells: every pocket of space in the structure reaches the
    outside (the lip, the nozzle exit or the bore's port), 26-connected.
    Checks itself by planting a sealed void in the cowl wall first (as H15)
S13 Flat on the bed: the structure stands on y = 0 (the nozzle ring and the
    plug), with nothing below
S14 Taylor-Maccoll: a 10° cone at Mach 6 gives the NACA 1135 shock angle
    (14.4°), and the lip lies on the design shock
S15 The lattice core is one field cut into three parts: hydrogen and air
    each a quarter of it and the wall the rest, the two fluids are
    separated by a wall of >= 0.4 mm, each is one connected network
    (nearly all of it joins the port's hydrogen, or the air's lip-to-exit
    piece), and the structure is one piece
S16 The lattice is graded: finer (more wetted area per volume, thicker
    wall share) at the hot top face than at the cold bottom one
S17 The faces: no hydrogen within 0.6 mm of either face (it can't open into
    the duct), and the bottom face is a cone with small holes: the air's
    share of it thins to 10-20% in its last millimetre
S18 The estimate describes the lattice that was built: its wetted area is
    within 25% of the voxel grid's, the air's drop at least doubles the
    old 12 vanes' 31 K, and it reports the pressure-loss penalty

Run:
    python3 Tests/run_tests.py scramjet_injector
    python3 Tests/test_scramjet_injector.py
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

OBJS, GEO = sj.build_scramjet_objects(cut=None, show_air=True)
H2, STRUCT, AIR = OBJS
_H2, _STRUCT, _AIR = 0, 1, 2
MIN_SLOPE = sj.SELF_SUPPORTING_DEG + sj.OVERHANG_MARGIN_DEG


def _sector(uy, k):
    """(u, y) points in sector k's mid-plane -> world points."""
    th = 2.0 * math.pi * k / GEO.n
    uy = np.atleast_2d(uy)
    return np.column_stack([uy[:, 0] * math.cos(th), uy[:, 1], uy[:, 0] * math.sin(th)])


def _densify(poly, step=0.1):
    out = []
    for a, b in zip(poly[:-1], poly[1:]):
        a, b = np.asarray(a), np.asarray(b)
        n = max(int(np.linalg.norm(b - a) / step), 2)
        out += [a + (b - a) * i / n for i in range(n)]
    out.append(np.asarray(poly[-1]))
    return np.array(out)


def _orifice_points(inside=0.5, outside=0.5):
    """Along the injector's last segment, the points `inside` before and
    `outside` past the combustor wall, in vane 0's plane (u, y)."""
    a, b = np.array(GEO.channel[-2]), np.array(GEO.channel[-1])
    ts = np.linspace(0, 1, 4001)
    pts = a + (b - a) * ts[:, None]
    wall = np.array([sj._interp_r(GEO.outer, y) for y in pts[:, 1]])
    t = ts[np.argmax(pts[:, 0] < wall)]
    L = np.linalg.norm(b - a)
    return a + (b - a) * (t - inside / L), a + (b - a) * (t + outside / L), a + (b - a) * t


# ── The shared voxel grid ──────────────────────────────────────────────────

VOX_H = 0.3
_R = max(r for r, _ in GEO.casing) + 1.5
VOX_LO = np.array([-_R, -0.6 * VOX_H, -_R])                      # no layer of centres sits on the bed
VOX_HI = np.array([_R, GEO.y_tip + 1.5, _R])
VOX_N = np.ceil((VOX_HI - VOX_LO) / VOX_H).astype(int)
_overlap = ti.field(ti.i32, shape=())


@ti.kernel
def _classify(nx: int, ny: int, nz: int, x0: float, y0: float, z0: float, h: float,
              out: ti.types.ndarray(dtype=ti.u8, ndim=3)):
    # 0 outside, 1 structure, 2 hydrogen, 3 air; counts voxels deep (0.05 mm)
    # in two parts at once.
    for i, j, k in ti.ndrange(nx, ny, nz):
        p = ti.Vector([x0 + (i + 0.5) * h, y0 + (j + 0.5) * h, z0 + (k + 0.5) * h])
        ds, dh, da = STRUCT.SDF(p), H2.SDF(p), AIR.SDF(p)
        c = ti.u8(0)
        if ds < 0.0:
            c = ti.u8(1)
        elif dh < 0.0:
            c = ti.u8(2)
        elif da < 0.0:
            c = ti.u8(3)
        out[i, j, k] = c
        if ti.i32(ds < -0.05) + ti.i32(dh < -0.05) + ti.i32(da < -0.05) > 1:
            _overlap[None] += 1


def _voxels():
    if "grid" not in _KERNELS:
        g = np.zeros(VOX_N, np.uint8)
        _overlap[None] = 0
        _classify(int(VOX_N[0]), int(VOX_N[1]), int(VOX_N[2]), *map(float, VOX_LO), VOX_H, g)
        _KERNELS["grid"] = (g, int(_overlap[None]))
    return _KERNELS["grid"]


def _idx(p):
    return tuple(np.floor((np.asarray(p) - VOX_LO) / VOX_H).astype(int))


# ── Tests ──────────────────────────────────────────────────────────────────

def test_s1_partition():
    g, overlap = _voxels()
    _assert(overlap == 0, "S1 airflow, hydrogen and structure never overlap (voxel centres, 0.3 mm)",
            f"{overlap} voxels deep in two parts")
    rng = np.random.default_rng(3)
    P = np.column_stack([rng.uniform(-30, 30, 400000), rng.uniform(0, GEO.y_tip, 400000), rng.uniform(-30, 30, 400000)])
    d = _sdf(OBJS, P)
    deep = int(((d < -0.02).sum(axis=1) > 1).sum())
    _assert(deep == 0, "S1 ... and at 400,000 random points", f"{deep} points in two parts")


def test_s2_hydrogen_chain():
    # The two pieces of the path: hub -> spike -> inner header, and
    # outer header -> cowl layers -> orifice (the core joins them).
    pieces = [_densify(GEO.channels[0]), _densify(GEO.channels[1][:-1] + [tuple(_orifice_points()[0])])]
    bad = []
    for k in range(GEO.n):
        for piece in pieces:
            d = _sdf([H2], _sector(piece, k))[:, 0]
            if (d > -0.05).any():
                bad.append((k, int((d > -0.05).sum()), np.round(piece[np.argmax(d)], 1).tolist()))
    bore = np.column_stack([np.zeros(200), np.linspace(0.3, GEO.stations["hub"][1], 200), np.zeros(200)])
    db = _sdf([H2], bore)[:, 0]
    _assert(not bad and (db < 0).all(),
            f"S2 port -> bore -> star -> spike -> inner header, and outer header -> cowl hairpin -> orifice, all {GEO.n} paths",
            f"{bad[:3]}, bore max {db.max():+.2f}")
    # The headers are rings: hydrogen at every azimuth, at each header's centre.
    hdr = []
    for c in (GEO.core.hdr_in, GEO.core.hdr_out):
        c = (c[0] + (-0.6 if c is GEO.core.hdr_in else 0.6), c[1])          # off the duct's wall
        pts = np.array([_sector(c, k + 0.5)[0] for k in range(GEO.n)])      # midway between two channels
        hdr.append(float(_sdf([H2], pts)[:, 0].max()))
    _assert(max(hdr) < -0.5, "S2 each header is a full ring (hydrogen midway between the channels too)", f"{hdr}")
    # S2b: connectivity in the voxel grid, from the port to every orifice,
    # through both headers and the lattice.
    g, _ = _voxels()
    lab, _ = ndimage.label(g == 2)
    port = lab[_idx((0.0, 0.4, 0.0))]
    inner = _orifice_points(inside=0.4)[0]
    reached = [lab[_idx(_sector(inner, k)[0])] == port for k in range(GEO.n)]
    _assert(port > 0 and all(reached), f"S2b the port's hydrogen reaches all {GEO.n} orifices (voxels, 6-connected)",
            f"{sum(reached)} reached")
    through = [lab[_idx(_sector(c, k)[0])] == port for c in (GEO.core.hdr_in, GEO.core.hdr_out) for k in range(GEO.n)]
    _assert(all(through), "S2b ... and so are both headers' rings, at every azimuth (so the hydrogen crosses the lattice)",
            f"{sum(through)} of {len(through)}")


def test_s3_port():
    pts = [(0.0, 0.05, 0.0), (0.0, 0.05, 0.9 * sj.BORE_R)]
    d = _sdf([H2, STRUCT], pts)
    plug = _sdf([STRUCT], [(0.5 * (sj.BORE_R + sj.R_CB), 0.05, 0.0)])[0, 0]
    _assert((d[:, 0] < 0).all() and (d[:, 1] > 0).all() and plug < 0,
            "S3 the supply port opens on the bed face, in a solid plug",
            f"hydrogen {d[:, 0].round(2)}, structure {d[:, 1].round(2)}, plug {plug:+.2f}")


def test_s4_orifices():
    p_in, p_out, p_wall = _orifice_points()
    ins, outs, walls = [], [], []
    for k in range(GEO.n):
        ins.append(_sdf([H2], _sector(p_in, k))[0, 0])
        o = _sdf([AIR, STRUCT], _sector(p_out, k))[0]
        outs.append(o[0] < 0 and o[1] > 0)
        walls.append(_sdf([STRUCT], _sector(p_wall, k))[0, 0])
    _assert(all(d < 0 for d in ins), f"S4 hydrogen just inside all {GEO.n} orifices", f"{np.round(ins, 2)}")
    _assert(all(outs), "S4 air just outside every orifice")
    _assert(all(d > 0 for d in walls), "S4 no wall across any orifice", f"{np.round(walls, 2)}")


def test_s5_skins():
    w = sj.CHANNEL_R + 0.5
    # Each piece but the injector's last segment, and not the spike channel's
    # last stretch or the cowl channel's first (inside their headers, which
    # open into the lattice by design).
    pieces = [GEO.channels[0], GEO.channels[1][:-1]]
    air, out = [], []
    from example_scramjet_injector import _np_polygon, _mirror
    for piece in pieces:
        path = _densify(piece)
        hdr = [np.hypot(*(path - c).T) for c in (GEO.core.hdr_in, GEO.core.hdr_out)]
        keep = (np.minimum(*hdr) > 0.5 * sj.HEADER_R + sj.CHANNEL_R + 2.5) & (path[:, 1] > 1.0)
        for k in range(GEO.n):
            air.append(_sdf([AIR], _sector(path[keep], k))[:, 0].min())
        # The body's surface: the outside, away from the port.
        out.append((-_np_polygon(path[keep, 0], path[keep, 1], _mirror(GEO.body))).min())
    _assert(min(air) >= w, "S5 every channel has >= 0.5 mm skin to the air (bar its orifice and its header)",
            f"{min(air):.2f} mm to the air")
    _assert(min(out) >= w, "S5 ... and to the outside (bar the port)", f"{min(out):.2f} mm to the outside")


def test_s6_airflow():
    g, _ = _voxels()
    air = g == 3
    lab, _ = ndimage.label(air)
    top = int(round((GEO.y_lip - 0.3 - VOX_LO[1]) / VOX_H))
    bot = 1
    a = set(np.unique(lab[:, top][lab[:, top] > 0]))
    b = set(np.unique(lab[:, bot][lab[:, bot] > 0]))
    _assert(len(a) == 1 and a == b, "S6 the airflow is one piece from the lip to the nozzle exit", f"top {a}, bottom {b}")
    # Blockage by the lattice, level with the core's middle (the whole annulus is inside it there).
    yv = 0.5 * (GEO.core.y_top(sj.R_CB) + GEO.core.y_bot(sj.R_DUCT))
    j = int(round((yv - VOX_LO[1]) / VOX_H))
    X, Z = np.meshgrid(VOX_LO[0] + (np.arange(VOX_N[0]) + 0.5) * VOX_H, VOX_LO[2] + (np.arange(VOX_N[2]) + 0.5) * VOX_H,
                       indexing="ij")
    r = np.hypot(X, Z)
    duct = (r > sj.R_CB + 0.5) & (r < sj.R_DUCT - 0.5)
    block = 1.0 - air[:, j][duct].mean()
    _assert(0.4 < block < 0.85, "S6 the lattice blocks 40-85% of the duct at the core's middle", f"{100 * block:.0f}%")


def test_s7_estimate():
    a = sj.precool_estimate(GEO)
    b = sj.precool_estimate(GEO, equivalence=0.5)
    _assert(abs(b["m_h2"] * 2 - a["m_h2"]) < 1e-12 and abs(b["sink_kw"] * 2 - a["sink_kw"]) < 1e-9,
            "S7 hydrogen flow and its heat sink scale with the equivalence ratio")
    t = a["t_h2"]
    c_h2 = a["m_h2"] * sj.CP_H2 / 1e3
    closes = abs((t[3] - t[0]) * c_h2 - a["load_kw"]) < 1e-6
    _assert(closes and abs(a["dT_air"] * a["m_air"] * sj.CP_AIR_HOT / 1e3 - a["q_pc_kw"]) < 1e-9,
            "S7 the heat balance closes: hydrogen's rise = spike + precooler + cowl; air's drop = precooler")
    _assert(0 < a["dT_air"] < a["max_air_drop"] < 600.0 and 0 < a["eff"] < 1,
            "S7 the air's drop is below the fuel-limited maximum", f"{a['dT_air']:.0f} K of {a['max_air_drop']:.0f} K")
    _assert(abs(a["m_air"] - a["rho"] * a["V"] * math.pi * (sj.R_LIP * 1e-3) ** 2) < 1e-12 and 1700 < a["V"] < 1800,
            "S7 Mach 6 at 25 km is ~1770 m/s over the capture area", f"{a['V']:.0f} m/s")


def test_s8_bounds():
    rng = np.random.default_rng(7)
    bad = []
    for o in OBJS:
        lo, hi = np.array(o.bounds_min), np.array(o.bounds_max)
        pts = []
        while len(pts) < 4000:
            p = rng.uniform(lo - 6, hi + 6)
            if np.all(p > lo - 0.2) and np.all(p < hi + 0.2):
                continue
            pts.append(p)
        if (_sdf([o], np.array(pts))[:, 0] < 0).any():
            bad.append(o.name)
    _assert(not bad, "S8 every part's SDF is positive outside its reported bounds", str(bad))


def test_s9_bad_cut():
    try:
        sj.build_scramjet_objects(cut="diagonal")
        _assert(False, "S9 a bad cut name is refused")
    except ValueError:
        _assert(True, "S9 a bad cut name is refused")


def test_s10_slopes():
    worst = 90.0
    for piece in GEO.channels:
        d = np.diff(np.array(piece), axis=0)
        worst = min(worst, float(np.degrees(np.arctan2(np.abs(d[:, 1]), np.abs(d[:, 0]))).min()))
    _assert(worst >= MIN_SLOPE, f"S10 every channel segment >= {MIN_SLOPE:g}° from horizontal", f"min {worst:.1f}°")
    c = GEO.core
    face = math.degrees(math.atan(c.slope))
    side = math.degrees(math.atan2(c.hdr_a[1], c.hdr_a[0]))
    _assert(face >= MIN_SLOPE and side >= MIN_SLOPE,
            f"S10 the core's faces and both headers' sides are >= {MIN_SLOPE:g}° from horizontal",
            f"faces {face:.1f}°, header sides {side:.1f}°")


def unsupported(solid, h=VOX_H, k=4):
    """Solid voxels further than the self-supporting angle allows from solid
    k layers below. Layer 1 is the first above the bed (S13); the check
    starts k layers up from it."""
    allow = k * h / math.tan(math.radians(sj.SELF_SUPPORTING_DEG)) + 0.75 * h
    bad = []
    for j in range(k + 1, solid.shape[1]):
        cur = solid[:, j, :]
        if cur.any():
            dist = ndimage.distance_transform_edt(~solid[:, j - k, :]) * h
            for i, kk in zip(*np.nonzero(cur & (dist > allow))):
                bad.append((VOX_LO[0] + (i + 0.5) * h, VOX_LO[1] + (j + 0.5) * h, VOX_LO[2] + (kk + 0.5) * h))
    return bad


def test_s11_prints_as_it_stands():
    g, _ = _voxels()
    solid = g == 1
    # Self-check: a 1.5 mm block floating in the air under the core is flagged.
    c = np.array(_idx((0.5 * (sj.R_CB + sj.R_DUCT), GEO.core.y_bot(sj.R_DUCT) - 1.5, 0.0)))
    assert (g[c[0] - 4:c[0] + 5, c[1] - 4:c[1] + 5, c[2] - 4:c[2] + 5] == 3).all(), "planted block isn't in the air"
    planted = solid.copy()
    planted[c[0] - 2:c[0] + 3, c[1] - 2:c[1] + 3, c[2] - 2:c[2] + 3] = True
    _assert(len(unsupported(planted)) >= 25, "S11 the layer check flags a planted floating block")
    bad = unsupported(solid)
    _assert(not bad, f"S11 every layer supported within {sj.SELF_SUPPORTING_DEG:g}° of the one below",
            f"{len(bad)} unsupported voxels, e.g. {np.round(bad[:3], 1).tolist()}")


def closed_cells(g, h, min_voxels=3):
    """Pockets of space (1) in `g` that don't reach the grid's boundary,
    largest first, as (voxels, mm³, centre)."""
    lab, n = ndimage.label(g, structure=np.ones((3, 3, 3)))
    edge = set()
    for face in (lab[0], lab[-1], lab[:, 0], lab[:, -1], lab[:, :, 0], lab[:, :, -1]):
        edge.update(np.unique(face).tolist())
    sizes = np.bincount(lab.ravel(), minlength=n + 1)
    ids = sorted((c for c in range(1, n + 1) if c not in edge and sizes[c] >= min_voxels), key=lambda c: -sizes[c])
    centres = ndimage.center_of_mass(g, lab, ids) if ids else []
    return [(int(sizes[c]), sizes[c] * h ** 3, VOX_LO + (np.asarray(m) + 0.5) * h) for c, m in zip(ids, centres)]


def test_s12_no_closed_cells():
    g, _ = _voxels()
    space = (g != 1).astype(np.uint8)
    # Self-check: a 1.5 mm void sealed in the cowl wall between two
    # channels, at the isolator, must be found.
    th = math.pi / GEO.n
    c = np.array(_idx((20.0 * math.cos(th), 100.0, 20.0 * math.sin(th))))
    planted = space.copy()
    assert space[c[0] - 4:c[0] + 5, c[1] - 4:c[1] + 5, c[2] - 4:c[2] + 5].max() == 0, "planted void isn't in solid"
    planted[c[0] - 2:c[0] + 3, c[1] - 2:c[1] + 3, c[2] - 2:c[2] + 3] = 1
    found = closed_cells(planted, VOX_H)
    _assert(any(v == 125 for v, _, _ in found), "S12 closed-cell check finds a planted 1.5 mm void")
    cells = closed_cells(space, VOX_H)
    detail = "; ".join(f"{mm3:.2f} mm³ at ({m[0]:.1f}, {m[1]:.1f}, {m[2]:.1f})" for _, mm3, m in cells[:6])
    _assert(not cells, "S12 no closed cells: every pocket reaches a port (no trapped powder)", detail)


def test_s13_on_the_bed():
    g, _ = _voxels()
    first = g[:, 1, :] == 1          # the first layer of centres above the bed (y = 0.15)
    _assert(first.sum() * VOX_H ** 2 > 0.8 * math.pi * ((sj.R_CB ** 2 - sj.BORE_R ** 2)
                                                         + (GEO.casing[0][0] ** 2 - GEO.outer[-1][0] ** 2)),
            "S13 the plug and the nozzle ring stand on the bed", f"{first.sum() * VOX_H ** 2:.0f} mm²")
    _assert(not (g[:, 0, :] == 1).any(), "S13 nothing below the bed")


def test_s14_shock():
    b10 = sj.cone_shock_angle(6.0, 10.0)
    _assert(abs(b10 - 14.4) < 0.15, "S14 10° cone at Mach 6: shock 14.4° (NACA 1135)", f"{b10:.2f}°")
    tip = np.array([0.0, GEO.y_tip])
    lip = np.array([sj.R_LIP, GEO.y_lip])
    ang = math.degrees(math.atan2(lip[0] - tip[0], tip[1] - lip[1]))
    _assert(abs(ang - GEO.shock_deg) < 0.01, "S14 the lip is on the design shock", f"{ang:.2f}° vs {GEO.shock_deg:.2f}°")


# ── The lattice core ───────────────────────────────────────────────────────

def _core():
    """Voxel masks of the lattice core (inside the duct and 0.4 mm clear of
    its walls) with each voxel's depth under the top face and height above
    the bottom face (normal to them, mm)."""
    if "core" not in _KERNELS:
        c = GEO.core
        nx, ny, nz = VOX_N
        X, Y, Z = np.meshgrid(VOX_LO[0] + (np.arange(nx) + 0.5) * VOX_H, VOX_LO[1] + (np.arange(ny) + 0.5) * VOX_H,
                              VOX_LO[2] + (np.arange(nz) + 0.5) * VOX_H, indexing="ij")
        R = np.hypot(X, Z)
        cs = 1.0 / math.sqrt(1.0 + c.slope ** 2)
        top = c.y_top_out + (c.r_out - R) * c.slope
        d_top, d_bot = (top - Y) * cs, (Y - (top - c.t_vert)) * cs
        inside = (R > sj.R_CB + 0.4) & (R < sj.R_DUCT - 0.4) & (d_top > 0) & (d_bot > 0)
        _KERNELS["core"] = (inside, d_top, d_bot)
    return _KERNELS["core"]


def _faces(fluid, solid, sel):
    """Fluid-solid voxel faces between two voxels of `sel`, in mm²."""
    n = 0
    for ax in range(3):
        a, b = [slice(None)] * 3, [slice(None)] * 3
        a[ax], b[ax] = slice(0, -1), slice(1, None)
        both = sel[tuple(a)] & sel[tuple(b)]
        n += int((((fluid[tuple(a)] & solid[tuple(b)]) | (solid[tuple(a)] & fluid[tuple(b)])) & both).sum())
    return n * VOX_H ** 2


def test_s15_lattice_partition():
    g, _ = _voxels()
    inside, _, _ = _core()
    n = inside.sum()
    share = {k: float(((g == code) & inside).sum() / n) for k, code in (("wall", 1), ("hydrogen", 2), ("air", 3))}
    _assert(0.2 < share["hydrogen"] < 0.3 and 0.2 < share["air"] < 0.3 and 0.4 < share["wall"] < 0.6,
            "S15 hydrogen and air each take about a quarter of the core, the wall the rest",
            ", ".join(f"{k} {100 * v:.0f}%" for k, v in share.items()))
    h2, air = g == 2, g == 3
    # The wall between the fluids, from 0.1 mm patches of the SDFs (the
    # 0.3 mm grid can't resolve a 0.4 mm wall): hot, middle and cold, and
    # round each header.
    c = GEO.core
    thinnest = []
    for r, th, y in ((13.5, 0.4, c.y_top(13.5) - 6.0), (13.5, 1.0, c.y_top(13.5) - 24.0),
                     (13.5, 2.0, c.y_bot(13.5) + 7.0), (10.5, 0.7, c.hdr_in[1]), (16.5, 2.5, c.hdr_out[1])):
        n, hh = 60, 0.1
        ax = (np.arange(n) + 0.5) * hh - 0.5 * n * hh
        PX, PY, PZ = np.meshgrid(r * math.cos(th) + ax, y + ax, r * math.sin(th) + ax, indexing="ij")
        d = _sdf(OBJS, np.column_stack([PX.ravel(), PY.ravel(), PZ.ravel()]))
        cls = np.where(d[:, 1] < 0, 1, np.where(d[:, 0] < 0, 2, np.where(d[:, 2] < 0, 3, 0))).reshape(n, n, n)
        thinnest.append(float((ndimage.distance_transform_edt(cls != 3) * hh)[cls == 2].min()))
    _assert(min(thinnest) >= 0.4, "S15 the wall between hydrogen and air is >= 0.4 mm thick everywhere sampled",
            f"thinnest {min(thinnest):.2f} mm in {np.round(thinnest, 2).tolist()}")
    lab, _ = ndimage.label(h2)
    port = lab[_idx((0.0, 0.4, 0.0))]
    in_port = float((lab[inside & h2] == port).mean())
    alab, _ = ndimage.label(air)
    top = int(round((GEO.y_lip - 0.3 - VOX_LO[1]) / VOX_H))
    lip_piece = set(np.unique(alab[:, top][alab[:, top] > 0]))
    air_main = float(np.isin(alab[inside & air], list(lip_piece)).mean())
    _assert(in_port > 0.98 and air_main > 0.98,
            "S15 each fluid is one network through the core (>= 98% joins the port's hydrogen / the lip's air)",
            f"hydrogen {100 * in_port:.1f}%, air {100 * air_main:.1f}%")
    lab, count = ndimage.label(g == 1, structure=np.ones((3, 3, 3)))
    _assert(count == 1, "S15 the structure, lattice and all, is one piece (26-connected)", f"{count} pieces")


def test_s16_grade():
    g, _ = _voxels()
    inside, d_top, _ = _core()
    s = d_top / (GEO.core.t_vert / math.sqrt(1.0 + GEO.core.slope ** 2))
    fluid, solid = (g == 2) | (g == 3), g == 1
    out = []
    for lo, hi in ((0.2, 0.3), (0.7, 0.8)):
        sel = inside & (s >= lo) & (s < hi)
        out.append((_faces(fluid, solid, sel) / (sel.sum() * VOX_H ** 3), float(solid[sel].mean())))
    (a_hot, w_hot), (a_cold, w_cold) = out
    _assert(a_hot > 1.15 * a_cold and w_hot > w_cold,
            "S16 the lattice is finer and its wall a bigger share at the hot face than the cold one",
            f"area/vol {a_hot:.2f} vs {a_cold:.2f} per mm, wall {100 * w_hot:.0f}% vs {100 * w_cold:.0f}%")


def test_s17_faces():
    g, _ = _voxels()
    inside, d_top, d_bot = _core()
    near = inside & ((d_top < 0.6) | (d_bot < 0.6))
    leaked = int(((g == 2) & near).sum())
    _assert(leaked == 0, "S17 no hydrogen within 0.6 mm of either face", f"{leaked} voxels")
    shares = []
    for height in (0.45, 1.05, 6.0):
        sel = inside & (np.abs(d_bot - height) < 0.15)
        shares.append(float(((g == 3) & sel).sum() / sel.sum()))
    _assert(0.05 < shares[0] < 0.2 and shares[0] < shares[1] < shares[2],
            "S17 the bottom face is a cone with small holes: the air's share thins towards it",
            f"{', '.join(f'{100 * x:.0f}%' for x in shares)} at 0.45, 1.05 and 6 mm above it")


def test_s18_estimate_matches_lattice():
    g, _ = _voxels()
    inside, _, _ = _core()
    solid = g == 1
    # Voxel faces overstate a smooth surface's area by 1.5 on average.
    measured = 0.5 * (_faces(g == 2, solid, inside) + _faces(g == 3, solid, inside)) / 1.5 / 100.0     # cm²
    e = sj.precool_estimate(GEO)
    _assert(abs(e["area_air_cm2"] / measured - 1.0) < 0.25,
            "S18 the estimate's wetted area is within 25% of the built lattice's",
            f"estimate {e['area_air_cm2']:.0f} cm², built {measured:.0f} cm²")
    _assert(e["dT_air"] > 60.0 and e["dT_air"] < e["max_air_drop"],
            "S18 the lattice cools the air at least twice as much as the 12 vanes did (31 K), short of the fuel limit",
            f"{e['dT_air']:.0f} K of {e['max_air_drop']:.0f} K")
    _assert(e["k_loss"] > 1.0 and e["dp_air_kpa"] > 0 and e["mach_choke"] < e["mach_duct"],
            "S18 the pressure-loss penalty is reported, and the estimate says the core chokes this duct",
            f"K {e['k_loss']:.0f}, {e['dp_air_kpa']:.0f} kPa, chokes below duct Mach {e['mach_choke']:.2f}")


if __name__ == "__main__":
    print("=" * 60)
    print("PlanarFractal and axisymmetric scramjet tests")
    print("=" * 60)
    test_p1_fold_exact()
    test_p2_pitch_paths_murray()
    test_p3_blend()
    test_p4_dense_refused()
    test_s1_partition()
    test_s2_hydrogen_chain()
    test_s3_port()
    test_s4_orifices()
    test_s5_skins()
    test_s6_airflow()
    test_s7_estimate()
    test_s8_bounds()
    test_s9_bad_cut()
    test_s10_slopes()
    test_s11_prints_as_it_stands()
    test_s12_no_closed_cells()
    test_s13_on_the_bed()
    test_s14_shock()
    test_s15_lattice_partition()
    test_s16_grade()
    test_s17_faces()
    test_s18_estimate_matches_lattice()
    print()
    if _failures:
        print(f"FAILED  {len(_failures)} test(s):")
        for f in _failures:
            print(f"  - {f}")
        sys.exit(1)
    print("All scramjet tests passed.")
    sys.exit(0)
