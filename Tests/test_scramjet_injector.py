#!/usr/bin/env python3
"""
test_scramjet_injector.py — PlanarFractal and the axisymmetric scramjet example
===============================================================================
PlanarFractal (fluidform/fractal_manifold.py)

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
S2  Hydrogen runs end to end: in at the fuel fitting's top, down its bore
    and along the 55° conduit through the casing, across the nozzle in the
    pylon and up the axial bore, out along the star into the spike jacket, down it to the inner header
    (a full ring), through the gyroid core, out of the outer header (a
    full ring), up cowl layer A, over the hairpin, down layer B, through the
    crossover tubes into the nozzle's layer A, up it to the injectors and
    out of the orifices. The discrete channels (star arms, crossovers,
    injectors) are walked along their centrelines in every sector. S2b: and
    in the voxel grid the port's component (6-connected) reaches all 12
    orifices and both headers' rings. S2c: it is ONE circuit in series: cut
    the hydrogen at any of six stations and the port reaches no orifice
S3  The supply port is the open top of the fuel fitting's bore, in a solid
    stub; the plug has no port on the bed face
S4  Each of the 12 orifices opens into the combustor: hydrogen just inside
    the wall, air just outside, and no wall across the bore
S5  The jackets' and channels' hydrogen keeps a skin to the air and to the
    outside, except at the orifices, the headers and the supply port
S6  The airflow is one piece from the capture lip to the nozzle exit, and
    the lattice blocks 40-85% of the duct at the core's middle
S7  The estimate scales as it should (flow with equivalence ratio, the heat
    balance closes, the air's drop is fuel-limited) and Mach 6 at 25 km is
    ~1770 m/s over the capture area
S8  Every part's SDF is positive outside the bounds it reports
S9  A bad cut name is refused
S10 By design: every channel segment, the core's two faces, both headers'
    sides and every jacket cavity's roof are at least self_supporting_deg +
    5° from horizontal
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
S19 The air's passages are wider than the hydrogen's where it enters the
    core (>= 1.3x just inside the top face), equal deep in
S20 The jackets' gyroid sheet is denser at the lip/throat and the injector
    station than along the isolator and the nozzle
S21 The four injector struts: plates 3.4 mm thick whose trailing edge rises
    from the centre-body, each with a PlanarFractal of four leaves
S22 The side inlet: a 55° conduit, a pylon rising from the casing, two
    threaded stubs (self-supporting helical thread, open bore, walled), the
    tap opening into layer B, and the bolted flange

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

from fluidform.fractal_manifold import PlanarFractal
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


def _inlet_world(uy):
    """(u, y) points in the inlet's plane (azimuth INLET_THETA) -> world points."""
    th = GEO.inlet.theta
    uy = np.atleast_2d(uy)
    return np.column_stack([uy[:, 0] * math.cos(th), uy[:, 1], uy[:, 0] * math.sin(th)])


def _strut_world(uy, k):
    """(u, y) points in strut k's mid-plane (struts are 90° apart) -> world points."""
    th = 0.5 * math.pi * k
    uy = np.atleast_2d(uy)
    return np.column_stack([uy[:, 0] * math.cos(th), uy[:, 1], uy[:, 0] * math.sin(th)])


def _orifices(dy):
    """World points on every leaf of every strut, `dy` mm above where it opens on the
    trailing edge (negative: below it, in the air)."""
    S = GEO.strut
    return np.vstack([_strut_world([(uu, ye + dy) for uu, ye in zip(S.leaf_u, S.leaf_exit_y)], k) for k in range(S.n)])


_PORT = None     # the supply port: the open top of the fuel fitting's bore (set below)

# ── The shared voxel grid ──────────────────────────────────────────────────

VOX_H = 0.3
_PORT = tuple(_inlet_world([(GEO.inlet.stub[0], sj.STUB_TOP - 1.0)])[0])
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


def _h2_labels(mask=None):
    g, _ = _voxels()
    lab, _ = ndimage.label((g == 2) if mask is None else ((g == 2) & ~mask))
    return lab


def _cylinder(y_lo, y_hi, r_lo, r_hi=1e9):
    """Voxel mask: a slab of height y_lo..y_hi, from radius r_lo to r_hi."""
    nx, ny, nz = VOX_N
    X, Y, Z = np.meshgrid(VOX_LO[0] + (np.arange(nx) + 0.5) * VOX_H, VOX_LO[1] + (np.arange(ny) + 0.5) * VOX_H,
                          VOX_LO[2] + (np.arange(nz) + 0.5) * VOX_H, indexing="ij")
    R = np.hypot(X, Z)
    return (Y >= y_lo) & (Y < y_hi) & (R >= r_lo) & (R < r_hi)


def test_s2_hydrogen_chain():
    # The discrete channels, walked along their centrelines in every sector: the star's
    # arm (bore -> spike jacket), the crossover (layer B's foot -> nozzle layer A) and the
    # injector (layer A -> its orifice); and the bore.
    paths = [_densify(GEO.tubes["arm"]), _densify(GEO.tubes["crossover"])]
    bad = []
    for k in range(GEO.n):
        for i, path in enumerate(paths):
            d = _sdf([H2], _sector(path, k))[:, 0]
            if (d > -0.05).any():
                bad.append((k, i, int((d > -0.05).sum()), np.round(path[np.argmax(d)], 1).tolist()))
    # And in every strut: the feed from layer A to the tree's stem, and the tree's four
    # leaves down to just above the trailing edge's tip.
    S = GEO.strut
    for k in range(S.n):
        feed = _densify(S.feed)
        d = _sdf([H2], _strut_world(feed, k))[:, 0]
        if (d > -0.05).any():
            bad.append(("feed", k, int((d > -0.05).sum())))
        for uu, ye in zip(S.leaf_u, S.leaf_exit_y):
            leaf = _densify([(uu, S.y_root - 3.5), (uu, ye + 1.3)])
            d = _sdf([H2], _strut_world(leaf, k))[:, 0]
            if (d > -0.05).any():
                bad.append(("leaf", k, round(uu, 1), int((d > -0.05).sum())))
    y_foot = GEO.bore[0][1]
    bore = np.column_stack([np.zeros(200), np.linspace(y_foot + 0.6, GEO.stations["hub"][1], 200), np.zeros(200)])
    db = _sdf([H2], bore)[:, 0]
    inl = GEO.inlet
    inlet_path = np.vstack([_inlet_world(_densify([(inl.stub[0], inl.stub[1] + 0.3), (inl.stub[0], sj.STUB_TOP - 0.3)])),
                            _inlet_world(_densify(inl.conduit[:1] + [(0.0, inl.conduit[1][1])]))])
    di = _sdf([H2], inlet_path)[:, 0]
    _assert(not bad and (db < 0).all() and (di < -0.05).all(),
            f"S2 the inlet (stub bore and conduit), the bore, the star's arm and crossover tube in all {GEO.n} sectors, and each strut's feed and four leaves",
            f"{bad[:3]}, bore max {db.max():+.2f}, inlet max {di.max():+.2f}")
    # The headers are rings: hydrogen at every azimuth, at each header's centre.
    hdr = []
    for c in (GEO.core.hdr_in, GEO.core.hdr_out):
        c = (c[0] + (-0.6 if c is GEO.core.hdr_in else 0.6), c[1])          # off the duct's wall
        pts = np.array([_sector(c, k + 0.5)[0] for k in range(GEO.n)])      # midway between two sectors
        hdr.append(float(_sdf([H2], pts)[:, 0].max()))
    _assert(max(hdr) < -0.5, "S2 each header is a full ring (hydrogen at every azimuth)", f"{hdr}")
    # S2b: connectivity in the voxel grid, from the port to every orifice, through the
    # whole circuit.
    lab = _h2_labels()
    port = lab[_idx(_PORT)]
    reached = [lab[_idx(p)] == port for p in _orifices(1.3)]
    _assert(port > 0 and all(reached), f"S2b the port's hydrogen reaches all {len(reached)} orifices (voxels, 6-connected)",
            f"{sum(reached)} reached")
    through = [lab[_idx(_sector(c, k)[0])] == port for c in (GEO.core.hdr_in, GEO.core.hdr_out) for k in range(GEO.n)]
    _assert(all(through), "S2b ... and so are both headers' rings, at every azimuth (so the hydrogen crosses the lattice)",
            f"{sum(through)} of {len(through)}")


def test_s2c_circuit_order():
    """One circuit, in series: cut the hydrogen at one station and the port no
    longer reaches the orifices. Stations, in the order the hydrogen meets them:
    the spike jacket, the precooler core, cowl layer A, layer B, the nozzle's
    layer A. Each cut is a thin shell of the stated place (the bore is spared)."""
    inside, d_top, _ = _core()
    st = GEO.stations
    cuts = {
        "the spike jacket": _cylinder(199.5, 200.5, 3.5),
        "the precooler core (mid-thickness)": inside & (np.abs(d_top - 0.5 * GEO.core.t_vert / math.sqrt(1 + GEO.core.slope ** 2)) < 0.7),
        "cowl layer A": _cylinder(140.0, 141.0, 19.0),
        "layer B (isolator)": _cylinder(110.0, 111.0, 23.0),
        "layer B (nozzle)": _cylinder(30.0, 31.0, 28.0),
        "the nozzle's layer A": _cylinder(60.0, 61.0, 18.0),
    }
    rows = []
    for name, mask in cuts.items():
        lab = _h2_labels(mask)
        port = lab[_idx(_PORT)]
        rows.append((name, int(sum(lab[_idx(p)] == port for p in _orifices(1.3)))))
    _assert(all(n == 0 for _, n in rows), "S2c cut the hydrogen at any of the six stations and no orifice is reached",
            ", ".join(f"{k}: {n}" for k, n in rows if n))


def test_s3_port():
    inl = GEO.inlet
    wall = _inlet_world([(inl.stub[0] + 0.5 * (sj.STUB_R + sj.INLET_R) + 0.2, sj.STUB_TOP - 1.0)])
    d = _sdf([H2, STRUCT], np.vstack([np.array(_PORT)[None], wall]))
    plug = _sdf([STRUCT], [(0.0, 0.1, 0.0), (5.0, 0.1, 0.0), (0.0, 20.0, 0.0)])[:, 0]
    _assert(d[0, 0] < 0 and d[1, 1] < 0 and (plug < 0).all(),
            "S3 the supply port is the open top of the fuel fitting's bore, in a solid stub; the plug has no port on the bed face",
            f"port hydrogen {d[0, 0]:+.2f}, stub wall {d[1, 1]:+.2f}, plug {plug.round(2)}")


def test_s4_orifices():
    ins = _sdf([H2], _orifices(1.3))[:, 0]
    out = _sdf([AIR, STRUCT], _orifices(-0.6))
    _assert((ins < 0).all(), f"S4 hydrogen just inside all {len(ins)} orifices (4 leaves on each of {GEO.strut.n} struts)",
            f"{np.round(ins, 2)}")
    _assert(((out[:, 0] < 0) & (out[:, 1] > 0)).all(), "S4 air just outside every orifice, no wall across it")


def test_s5_skins():
    """The jackets' and tubes' hydrogen keeps a skin to the air and to the outside (grid
    distances, 0.3 mm voxels, so the bars are 0.6 and 1.0 mm against nominal 0.8 and 1.4)."""
    g, _ = _voxels()
    h2 = g == 2
    inside, _, _ = _core()
    yy = VOX_LO[1] + (np.arange(VOX_N[1]) + 0.5) * VOX_H
    near = np.zeros(VOX_N, bool)
    # Not at: the core and its headers (they open into the lattice by design), the
    # orifices, and the bore (its port is the way in).
    for c in (GEO.core.hdr_in, GEO.core.hdr_out):
        near |= _cylinder(c[1] - 6.0, c[1] + 6.0, c[0] - 4.0, c[0] + 4.0)
    near |= inside
    near |= _cylinder(GEO.strut.y_tip - 1.0, GEO.strut.feed[0][1] + 6.0, sj.R_CB - 2.0, GEO.strut.feed[0][0] + 1.0)    # the struts
    near |= _cylinder(-1.0, 1e9, 0.0, sj.BORE_R + 1.5)
    nx, ny, nz = VOX_N
    X, Z = np.meshgrid(VOX_LO[0] + (np.arange(nx) + 0.5) * VOX_H, VOX_LO[2] + (np.arange(nz) + 0.5) * VOX_H, indexing="ij")
    for th in (GEO.inlet.theta, GEO.inlet.tap_theta):                    # the two fittings' bores
        sx, sz = GEO.inlet.stub[0] * math.cos(th), GEO.inlet.stub[0] * math.sin(th)
        near |= (np.hypot(X - sx, Z - sz) < sj.STUB_R + 1.0)[:, None, :] & (yy < sj.STUB_TOP + 5.0)[None, :, None]
        near |= _cylinder(-1.0, 14.0, GEO.inlet.stub[0] - 12.0, GEO.inlet.stub[0] + 4.0) & \
            (np.hypot(X - GEO.inlet.stub[0] * math.cos(th), Z - GEO.inlet.stub[0] * math.sin(th)) < 14.0)[:, None, :]
    jac = h2 & ~near
    d_air = ndimage.distance_transform_edt(g != 3) * VOX_H
    d_out = ndimage.distance_transform_edt(g != 0) * VOX_H
    _assert(float(d_air[jac].min()) >= 0.6, "S5 the jackets' and channels' hydrogen keeps >= 0.6 mm of skin to the air",
            f"{d_air[jac].min():.2f} mm")
    _assert(float(d_out[jac].min()) >= 0.6, "S5 ... and >= 0.6 mm to the outside (the spike's skin above the lip is 0.8)",
            f"{d_out[jac].min():.2f} mm")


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
    closes = abs((t[4] - t[0]) * c_h2 - a["load_kw"]) < 1e-6
    _assert(closes and abs(a["dT_air"] * a["m_air"] * sj.CP_AIR_HOT / 1e3 - a["q_pc_kw"]) < 1e-9,
            "S7 the heat balance closes: hydrogen's rise = spike + precooler + cowl + combustor and nozzle; air's drop = precooler")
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


def _ceilings(poly):
    """The edges of a polygon of revolution whose cavity lies below them (ceilings), as
    angles from horizontal."""
    v = np.asarray(poly, float)
    area = 0.5 * np.sum(v[:, 0] * np.roll(v[:, 1], -1) - np.roll(v[:, 0], -1) * v[:, 1])
    out = []
    for a, b in zip(v, np.roll(v, -1, axis=0)):
        d = b - a
        n = np.array([d[1], -d[0]]) * (1.0 if area > 0 else -1.0)            # outward normal
        if n[1] > 1e-9 * np.linalg.norm(n):
            out.append(math.degrees(math.atan2(abs(d[1]), abs(d[0]))))
    return out


def test_s10_slopes():
    worst = 90.0
    for piece in GEO.tubes.values():
        d = np.diff(np.array(piece), axis=0)
        worst = min(worst, float(np.degrees(np.arctan2(np.abs(d[:, 1]), np.abs(d[:, 0]))).min()))
    _assert(worst >= MIN_SLOPE, f"S10 every channel segment >= {MIN_SLOPE:g}° from horizontal", f"min {worst:.1f}°")
    c = GEO.core
    face = math.degrees(math.atan(c.slope))
    side = math.degrees(math.atan2(c.hdr_a[1], c.hdr_a[0]))
    _assert(face >= MIN_SLOPE and side >= MIN_SLOPE,
            f"S10 the core's faces and both headers' sides are >= {MIN_SLOPE:g}° from horizontal",
            f"faces {face:.1f}°, header sides {side:.1f}°")
    S = GEO.strut
    top = math.degrees(math.atan2(S.outline[2][1] - S.outline[3][1], S.outline[2][0] - S.outline[3][0]))
    feed = math.degrees(math.atan2(abs(S.feed[1][1] - S.feed[0][1]), abs(S.feed[1][0] - S.feed[0][0])))
    branch = 90.0 - S.tree["branch_angle_deg"]
    wedge = sj.STRUT_SWEEP_DEG
    _assert(min(top, feed, branch, wedge) >= MIN_SLOPE,
            f"S10 each strut's top edge, feed, tree branches and trailing edge are >= {MIN_SLOPE:g}° from horizontal "
            f"(and its leaves are vertical)", f"top {top:.0f}°, feed {feed:.0f}°, branches {branch:.0f}°, trailing edge {wedge:.0f}°")
    roofs = {name: min(_ceilings(GEO.coolant[name]), default=90.0) for name in ("spike", "chamber", "nozzle_a")}   # the layers' other tops open into the chamber
    _assert(all(a >= MIN_SLOPE for a in roofs.values()),
            f"S10 every jacket cavity's roof (spike arch, hairpin chamber, nozzle layer A, ...) is >= {MIN_SLOPE:g}° from horizontal",
            ", ".join(f"{k} {a:.0f}°" for k, a in roofs.items()))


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
    _assert(first.sum() * VOX_H ** 2 > 0.8 * math.pi * (sj.R_CB ** 2 + (GEO.casing[0][0] ** 2 - GEO.outer[-1][0] ** 2)),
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
    for r, th, y in ((13.5, 0.4, c.y_top(13.5) - 6.0), (13.5, 0.9, c.y_top(13.5) - 2.0), (13.5, 1.0, c.y_top(13.5) - 24.0),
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
    port = lab[_idx(_PORT)]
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


def test_s19_wide_air_inlet():
    """The air's passages are wider than the hydrogen's where it enters the core (no stall at
    the lattice's top face), easing to equal shares deeper in."""
    c = GEO.core
    cs = 1.0 / math.sqrt(1.0 + c.slope ** 2)
    rng = np.random.default_rng(11)
    out = []
    for lo, hi in ((1.0, 5.0), (14.0, 18.0)):
        r = rng.uniform(9.9, 17.1, 40000)
        th = rng.uniform(0.0, 2.0 * math.pi, 40000)
        y = c.y_top(r) - rng.uniform(lo, hi, 40000) / cs
        d = _sdf(OBJS, np.column_stack([r * np.cos(th), y, r * np.sin(th)]))
        out.append((float((d[:, 2] < 0).mean()), float((d[:, 0] < 0).mean())))
    (a_in, h_in), (a_deep, h_deep) = out
    _assert(a_in > 1.3 * h_in and a_in > 0.30 and abs(a_deep - h_deep) < 0.1 * a_deep,
            "S19 the air's share is >= 1.3x the hydrogen's and over 30% of the core just inside the top face, and equal deep in",
            f"inlet air {100 * a_in:.0f}% / hydrogen {100 * h_in:.0f}%, deep {100 * a_deep:.0f}% / {100 * h_deep:.0f}%")


def test_s20_jacket_sheet_grade():
    """The jackets' gyroid sheet is thicker (a bigger share of its cavity is solid) where the heat flux
    peaks: at the lip and throat and at the injector station, than along the isolator."""
    from example_scramjet_injector import _np_polygon
    rng = np.random.default_rng(5)

    def solid_share(y_lo, y_hi, names):
        pts = []
        while len(pts) < 30000:
            r, y = rng.uniform(4.0, 33.0), rng.uniform(y_lo, y_hi)
            if any(_np_polygon(np.array([r]), np.array([y]), GEO.sheet_zones[n])[0] < -0.3 for n in names):
                th = rng.uniform(0.0, 2.0 * math.pi)
                pts.append((r * math.cos(th), y, r * math.sin(th)))
        d = _sdf(OBJS, np.array(pts))
        return float((d[:, 1] < 0).mean())

    lip = solid_share(GEO.y_lip - 15.0, GEO.y_lip - 3.0, ("spike", "cowl_a", "cowl_b"))
    inj = solid_share(GEO.stations["i0"][1] - 8.0, GEO.stations["i0"][1] - 1.0, ("nozzle_a", "cowl_b"))
    mid = solid_share(105.0, 125.0, ("cowl_b", "spike"))
    nozzle = solid_share(25.0, 45.0, ("nozzle_a", "cowl_b"))
    _assert(lip > 1.1 * mid and inj > 1.1 * nozzle,
            "S20 the jackets' sheet is denser at the lip/throat and the injector station than elsewhere",
            f"lip {100 * lip:.0f}% vs isolator {100 * mid:.0f}%, injectors {100 * inj:.0f}% vs nozzle {100 * nozzle:.0f}%")


def test_s21_struts():
    """The injector struts: four of them 90° apart, thin plates across the combustor whose
    trailing edge rises from the centre-body (its lowest point is on the wall), each with a
    PlanarFractal inside whose four leaves open on that edge and share the fuel."""
    S = GEO.strut
    # The plate: 3.4 mm thick, from the centre-body to the cowl, at 0, 90, 180 and 270°.
    th = 0.5 * math.pi
    te = lambda uu: np.interp(uu, [S.outline[0][0], S.outline[1][0]], [S.outline[0][1], S.outline[1][1]])
    tp = lambda uu: np.interp(uu, [S.outline[3][0], S.outline[2][0]], [S.outline[3][1], S.outline[2][1]])

    def at(lateral):
        return np.array([[uu * math.cos(k * th) - lateral * math.sin(k * th), 0.5 * (te(uu) + tp(uu)),
                          uu * math.sin(k * th) + lateral * math.cos(k * th)] for k in range(S.n) for uu in (10.5, 14.0)])

    d_in, d_out = _sdf([STRUCT, AIR], at(0.5 * sj.STRUT_T * 0.9)), _sdf([STRUCT, AIR], at(0.5 * sj.STRUT_T * 1.4))
    _assert((d_in[:, 0] < 0).all() and (d_out[:, 1] < 0).all() and S.n == 4,
            "S21 four struts, each a plate 3.4 mm thick: solid just inside its face, air just outside it")
    # Its sloped trailing edge: the lowest point of the strut is where it meets the centre-body.
    lowest = min(y for _, y in S.outline)
    _assert(abs(lowest - S.outline[0][1]) < 1e-9 and abs(S.outline[0][0] - (sj.R_CB - 1.0)) < 1e-9
            and S.outline[1][1] > S.outline[0][1],
            "S21 the trailing edge's lowest point is at the centre-body, so no layer of the strut bridges the span",
            f"lowest {lowest:.1f}")
    # The tree: PlanarFractal's four leaves, on its pitch, and the leaf shares sum to one.
    tree = PlanarFractal(**S.tree)
    leaves = np.array(tree.leaf_positions()) + S.r_m
    split = sj.strut_flow_split(GEO)
    _assert(np.allclose(leaves, S.leaf_u, atol=1e-6) and abs(sum(split) - 1.0) < 1e-9 and min(split) > 0.1,
            "S21 the tree is a PlanarFractal with four leaves on a uniform pitch, none starved of fuel",
            f"leaves {np.round(leaves, 2)}, shares {np.round(split, 2)}")
    # The tree's path to each leaf: the same up to the fork, then the leaf's own length.
    fork = sum(tree.dx)
    lengths = [S.y_root - fork - y for y in S.leaf_exit_y]
    _assert(min(lengths) >= 1.5, "S21 the shortest leaf is at least 1.5 mm long", f"{min(lengths):.1f} mm")


def test_s22_inlet_flange_fittings():
    """The side inlet: a threaded stub standing on a bolted flange at the nozzle exit; a
    conduit 55° from horizontal through the casing, across the nozzle in a swept pylon, to the bore
    on the axis; a second threaded fitting that taps layer B; the flange's bolt holes."""
    inl = GEO.inlet
    # The conduit's slope, and the pylon's lowest point: on the casing, so its layers grow from there.
    (u0, y0), (u1, y1) = inl.conduit
    slope = math.degrees(math.atan2(y1 - y0, u0 - u1))
    low = min(range(4), key=lambda i: inl.pylon[i][1])
    _assert(slope >= MIN_SLOPE and inl.pylon[low][0] == max(p[0] for p in inl.pylon),
            f"S22 the inlet's conduit rises {slope:.0f}° from horizontal (>= {MIN_SLOPE:g}°) and its pylon's lowest point is on the casing")
    # A thread whose lower flank is self-supporting.
    flank = math.degrees(math.atan2(0.667 * sj.THREAD_PITCH, sj.THREAD_D))
    _assert(flank >= MIN_SLOPE, f"S22 the thread's lower flank is {flank:.0f}° from horizontal (>= {MIN_SLOPE:g}°)")
    # Both stubs: bore open at the top, solid wall round it, a ridge of thread on the outside.
    ok = []
    for th, r_ in ((inl.theta, inl.stub[0]), (inl.tap_theta, inl.stub[0])):
        def at(rr, yy, dth=0.0):
            return [(rr * math.cos(th + dth), yy, rr * math.sin(th + dth))]
        bore = _sdf([H2], at(r_, sj.STUB_TOP - 1.0))[0, 0] < 0
        wall = _sdf([STRUCT], at(r_ + 0.5 * (sj.STUB_R + sj.INLET_R) + 0.2, sj.STUB_TOP - 1.0))[0, 0] < 0
        # The thread: a radial line at the stub's mid-height over a full pitch has solid out to the crest and
        # air at the root only up to the core: the outer surface's radius varies by THREAD_D.
        radii = []
        for yy in np.linspace(14.0, 14.0 + sj.THREAD_PITCH, 24):
            rr = np.linspace(r_ + sj.STUB_R - 0.2, r_ + sj.STUB_R + sj.THREAD_D + 0.2, 60)
            d = _sdf([STRUCT], np.array([(x * math.cos(th), yy, x * math.sin(th)) for x in rr]))[:, 0]
            radii.append(rr[d < 0].max() if (d < 0).any() else rr[0])
        ok.append(bore and wall and max(radii) - min(radii) > 0.5 * sj.THREAD_D)
    _assert(all(ok), "S22 both threaded stubs are open at the top, walled round the bore, and threaded outside", f"{ok}")
    # The tap's conduit reaches layer B: hydrogen at its end.
    end = np.array([[inl.tap[1][0] * math.cos(inl.tap_theta), inl.tap[1][1], inl.tap[1][0] * math.sin(inl.tap_theta)]])
    _assert(_sdf([H2], end)[0, 0] < 0, "S22 the tap's conduit opens into layer B")
    # The flange: a ring on the bed, bolt holes through it.
    th = np.pi / sj.N_BOLTS + 2.0 * np.pi * np.arange(sj.N_BOLTS) / sj.N_BOLTS
    holes = np.array([(sj.R_BOLT * math.cos(a), 4.0, sj.R_BOLT * math.sin(a)) for a in th])
    bosses = np.array([((sj.R_BOLT + 3.0) * math.cos(a), 4.0, (sj.R_BOLT + 3.0) * math.sin(a)) for a in th])
    ring = np.array([((sj.FLANGE_R_IN + sj.R_FLANGE) / 2.0 * math.cos(0.0), 2.0, (sj.FLANGE_R_IN + sj.R_FLANGE) / 2.0 * math.sin(0.0))])
    d_h, d_b, d_r = _sdf([STRUCT], holes)[:, 0], _sdf([STRUCT], bosses)[:, 0], _sdf([STRUCT], ring)[:, 0]
    _assert((d_h > 0).all() and (d_b < 0).all() and (d_r < 0).all(),
            f"S22 a flange ring on the bed with {sj.N_BOLTS} bolt bosses, each bored through",
            f"holes {d_h.round(2)}, bosses {d_b.round(2)}")


def test_s23_air_temperature_and_camera():
    """S23  The airflow is coloured by its temperature, point by point: hot at the inlet, cooler across
    the core and cooler at the walls (the jackets pre-condition it) than mid-stream above the core, hot again
    under the struts. The default camera is close in (nearer than the overview)."""
    c = GEO.core
    y_in = 0.5 * (GEO.y_lip + c.y_top(c.r_in))                     # between the lip and the core: the jackets' run
    ys = [GEO.y_lip - 1.0, c.y_top(c.r_in) + 0.5, c.y_bot(c.r_out) - 0.5, GEO.strut.y_tip + 1.0]
    r_air = 0.5 * (c.r_in + c.r_out)
    pts = np.array([[r_air, y, 0.0] for y in ys], np.float32)
    col = _material_colours(AIR, pts)
    _assert(len({tuple(np.round(x, 3)) for x in col}) >= 3 and col[3][2] > col[0][2], "S23 the airflow's colour varies with position (temperature)", f"{col.round(2).tolist()}")
    # Wall vs mid-stream at the jackets' run: sample across the air passage at y_in, along +x.
    rs = np.linspace(0.0, GEO.core.r_out, 400)
    d = _sdf([AIR], np.column_stack([rs, np.full_like(rs, y_in), np.zeros_like(rs)]))[:, 0]
    inside = np.nonzero(d < -0.5)[0]
    near_wall = _material_colours(AIR, np.array([[rs[inside[-1]], y_in, 0.0]], np.float32))[0]
    mid = _material_colours(AIR, np.array([[rs[inside[len(inside) // 2]], y_in, 0.0]], np.float32))[0]
    _assert(not np.allclose(near_wall, mid, atol=1e-3), "S23 the air at the wall is at another temperature than mid-stream (the jackets act)",
            f"wall {near_wall.round(3)}, mid {mid.round(3)}")
    def _dist(cam):
        return float(np.linalg.norm(np.array(cam.default_pos.to_list() if hasattr(cam.default_pos, "to_list") else cam.default_pos, float)
                                    - np.array(cam.default_target.to_list() if hasattr(cam.default_target, "to_list") else cam.default_target, float)))
    near, far = _dist(sj.cutaway_camera(GEO)), _dist(sj.cutaway_camera(GEO, overview=True))
    _assert(near < 0.75 * far, f"S23 the default camera is close in ({near:.0f} vs {far:.0f} mm overview)")


def _material_colours(obj, pts):
    pts = np.ascontiguousarray(pts, np.float32)
    out = np.zeros((len(pts), 3), np.float32)
    key = ("mat", id(obj))
    if key not in _KERNELS:
        @ti.kernel
        def run(p: ti.types.ndarray(dtype=ti.math.vec3, ndim=1), o: ti.types.ndarray(dtype=ti.math.vec3, ndim=1)):
            for i in range(p.shape[0]):
                o[i] = obj.get_material(p[i]).color
        _KERNELS[key] = (run, obj)
    _KERNELS[key][0](pts, out)
    return out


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
    test_s2c_circuit_order()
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
    test_s19_wide_air_inlet()
    test_s20_jacket_sheet_grade()
    test_s21_struts()
    test_s22_inlet_flange_fittings()
    test_s23_air_temperature_and_camera()
    print()
    if _failures:
        print(f"FAILED  {len(_failures)} test(s):")
        for f in _failures:
            print(f"  - {f}")
        sys.exit(1)
    print("All scramjet tests passed.")
    sys.exit(0)
