#!/usr/bin/env python3
"""
test_example_mesh_lattice_mould.py — scan to SLS lattice part and printed sand mould
===================================================================================
Examples/Advanced/example_mesh_lattice_mould.py, on NumPy or WGSL (no Taichi):

S1  Every part is a CustomSDF reading the bunny as an input,
    its NumPy and WGSL forms agree, and it is positive outside its bounds
S2  Every part's field is LIPSCHITZ-Lipschitz (measured), so the tracer can't
    tunnel; this also catches a non-monotonic import field
S3  Powder escape (lattice): no sealed void pocket anywhere in the part, on
    two voxel grids; the void is one labyrinth and the two escape holes are
    its only way out (plug them and it is exactly one sealed pocket)
S4  Printable (lattice): one solid, no islands; the thinnest strut at least
    MIN_FEATURE (skeleton of the densest and sparsest strut levels); the skin
    at least SKIN thick; the insert holes in solid bosses with at least 2 mm
    of wall
S5  Against the same bunny sintered solid: at least 2x lighter, and at least
    as stiff per gram in bending (both ways) and compression
S6  The casting: the cavity holds the scan grown by the shrinkage, upside
    down, with the machining stock on the base; the metal is one body from basin to
    cavity, riser and vents; each ingate runs from the runner into the
    cavity; the filter seat fits the standard filter with its clearance and a
    ledge under it
S7  Printable (mould): drag and cope are each one solid; every cavity and
    channel in each opens to the outside, so loose sand drains; at least
    SAND_WALL of sand from any cavity or channel to the sides and bottom; the
    locating cones clear their sockets
S8  Against the conventional top-poured mould: metal enters the cavity under
    Campbell's 0.5 m/s (from the choke and ingate areas measured off the
    field), the baseline's falling stream is over it, and at least 2x faster;
    the sleeved riser out-lasts the casting (modulus at least 1.2x, from its
    measured diameter) and holds the feed metal it needs; it stands wholly on
    the base face over the hot spot (the mould is poured upside down), its
    sleeve clears the casting and it stays inside the cope

Run:
    python Tests/run_tests.py example_mesh_lattice_mould
    python Tests/test_example_mesh_lattice_mould.py
"""

import copy
import math
import os
import sys

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "Examples", "Advanced"))
os.chdir(ROOT)   # the example reads its STL by a repo-relative path

import numpy as np
from scipy import ndimage

import example_mesh_lattice_mould as E
from fluidform.custom_sdf import CustomSDF

PASS = "\033[32mPASS\033[0m"
FAIL = "\033[31mFAIL\033[0m"
_failures = []


def _assert(cond, label, detail=""):
    if cond:
        print(f"  {PASS}  {label}" + (f"  ({detail})" if detail else ""))
    else:
        _failures.append(label)
        print(f"  {FAIL}  {label}" + (f": {detail}" if detail else ""))


def _backend():
    try:
        from fluidform.ir import wgsl_run
        return "wgsl" if wgsl_run.available() else "numpy"
    except Exception:
        return "numpy"


BACKEND = _backend()
G = E.build_design()
OBJS, _ = E.build_objects(cutaway=False, design=G)
PART = {o.part: o for o in OBJS}
NAMES = {E.LATTICE: "lattice", E.CASTING: "casting", E.DRAG: "drag", E.COPE: "cope"}
RNG = np.random.default_rng(3)


def _grid(lo, hi, h, offset=0.0):
    ax = [np.arange(lo[i] + offset, hi[i], h) for i in range(3)]
    P = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)
    return ax, P, tuple(len(a) for a in ax)


# What the process can resolve. A sintering laser spot is about 0.4-0.5 mm, so a sealed void
# thinner than MIN_GAP everywhere (its field never above MIN_GAP / 2) is fused shut rather than
# a pocket of loose powder, and a loose piece thinner than MIN_FEATURE everywhere never prints.
# The voxel scans only count what is at least that thick: near-tangent contacts otherwise show
# up as one-voxel "pockets" and "islands" a few microns thick that come and go with the grid.
MIN_GAP = 0.5


def _field(part, P):
    return part.local(P, backend=BACKEND)


def _sealed(f, h):
    """Void components (field > 0) that don't reach the edge of the grid and are at least
    MIN_GAP thick somewhere: their volumes (mm^3), and how many thinner ones were left out."""
    lab, n = ndimage.label(f > 0)
    edge = set(np.unique(np.concatenate([lab[0].ravel(), lab[-1].ravel(), lab[:, 0].ravel(), lab[:, -1].ravel(),
                                         lab[:, :, 0].ravel(), lab[:, :, -1].ravel()]))) - {0}
    ids = [i for i in range(1, n + 1) if i not in edge]
    if not ids:
        return [], 0
    thick = np.asarray(ndimage.maximum(f, lab, ids)) >= 0.5 * MIN_GAP
    vols = np.asarray(ndimage.sum(np.ones_like(lab), lab, ids)) * h ** 3
    return list(vols[thick]), int((~thick).sum())


def _pieces(f, h):
    """Solid components (field < 0) besides the largest that are at least MIN_FEATURE thick
    somewhere: their volumes (mm^3), and how many thinner ones were left out."""
    lab, n = ndimage.label(f < 0)
    if n <= 1:
        return [], 0
    ids = np.arange(1, n + 1)
    vols = np.asarray(ndimage.sum(np.ones_like(lab), lab, ids)) * h ** 3
    keep = ids != ids[np.argmax(vols)]
    thick = np.asarray(ndimage.maximum(-f, lab, ids)) >= 0.5 * E.MIN_FEATURE
    return list(vols[keep & thick]), int((keep & ~thick).sum())


def _thin_note(n_thin, what):
    return f"; {n_thin} sub-resolution {what} ignored" if n_thin else ""


def test_parity():
    print("\nS1  CustomSDF, NumPy vs WGSL, bounds")
    for key, o in PART.items():
        _assert(isinstance(o, CustomSDF) and o.to_ir() is not None,
                f"{NAMES[key]}: a CustomSDF with the bunny as input")
        lo, hi = map(np.asarray, o.sdf_bounds())
        P = lo - 2.0 + RNG.random((150_000, 3)) * (hi - lo + 4.0)
        if BACKEND == "wgsl":
            a = o.local(P, "numpy")
            b = o.local(P, "wgsl")
            err = np.abs(a - b)
            _assert(err.max() < 1e-4, f"{NAMES[key]}: NumPy and WGSL agree", f"max {err.max():.1e} mm")
        Q = lo + RNG.random((20_000, 3)) * (hi - lo)
        ax = RNG.integers(0, 3, len(Q))
        side = RNG.random(len(Q)) < 0.5
        Q[np.arange(len(Q)), ax] = np.where(side, lo[ax] - 0.3, hi[ax] + 0.3)
        _assert(o.local(Q, "numpy").min() > 0.0, f"{NAMES[key]}: positive outside its bounds")


def test_lipschitz():
    print("\nS2  Lipschitz")
    for key, o in PART.items():
        lo, hi = map(np.asarray, o.sdf_bounds())
        P = lo + RNG.random((300_000, 3)) * (hi - lo)
        if key == E.LATTICE:      # crowd the samples into the part, where the input matters
            P = np.concatenate([P, G.lo + RNG.random((300_000, 3)) * (G.hi - G.lo)])
        D = RNG.normal(size=P.shape)
        D /= np.linalg.norm(D, axis=1)[:, None]
        h = 0.05
        r = np.abs(o.local(P + h * D, "numpy") - o.local(P, "numpy")) / h
        _assert(r.max() <= o.LIPSCHITZ + 1e-3, f"{NAMES[key]}: |grad| <= {o.LIPSCHITZ}", f"max {r.max():.3f}")


def test_powder():
    print("\nS3  Powder escape (lattice)")
    lat = PART[E.LATTICE]
    for h, off in ((0.5, 0.0), (0.45, 0.21)):
        ax, P, shape = _grid(G.lo - 2.0, G.hi + 2.0, h, off)
        vols, thin = _sealed(_field(lat, P).reshape(shape), h)
        _assert(not vols, f"no sealed pockets ({h} mm grid)",
                ((f"{len(vols)} sealed, {sum(vols):.1f} mm^3" if vols else "") + _thin_note(thin, "slivers")).lstrip("; "))
    g2 = copy.copy(G)
    g2.holes = []
    plugged = E.BunnyPart(E.LATTICE, g2, (0.0, 0.0, 0.0), cutaway=False)
    ax, P, shape = _grid(G.lo - 2.0, G.hi + 2.0, 0.5)
    vols, thin = _sealed(plugged.local(P, BACKEND).reshape(shape), 0.5)
    _assert(len(vols) == 1, "the void is one labyrinth, reached only through the escape holes",
            f"{len(vols)} sealed with the holes plugged, {sum(vols) / 1e3:.0f} cm^3")


def test_lattice_printable():
    print("\nS4  Printable (lattice)")
    lat = PART[E.LATTICE]
    h = 0.5
    ax, P, shape = _grid(G.lo - 2.0, G.hi + 2.0, h)
    vols, thin = _pieces(_field(lat, P).reshape(shape), h)
    _assert(not vols, "one solid, no islands",
            ((f"{len(vols) + 1} pieces, smallest {min(vols):.2f} mm^3" if vols else "") + _thin_note(thin, "specks")).lstrip("; "))

    from skimage.morphology import skeletonize
    hh = 0.08
    a = np.arange(-0.75 * E.CELL, 0.75 * E.CELL, hh)
    X, Y, Z = np.meshgrid(a, a, a, indexing="ij")
    q = E._K
    gy = np.sin(q * X) * np.cos(q * Y) + np.sin(q * Y) * np.cos(q * Z) + np.sin(q * Z) * np.cos(q * X)
    m = slice(len(a) // 6, len(a) - len(a) // 6)
    thin = []
    for tau in (E.TAU_DEEP, E.TAU_DEEP - E.TAU_GRADE):
        S = gy > tau                                       # skimage 0.21 skeletonizes 3D to 0/255 uint8, not bool
        edt = ndimage.distance_transform_edt(S) * hh
        thin.append(2.0 * edt[m, m, m][skeletonize(S)[m, m, m].astype(bool)].min())
    _assert(min(thin) >= E.MIN_FEATURE, f"struts at least {E.MIN_FEATURE} mm",
            f"thinnest {thin[0]:.2f} mm deep, {thin[1]:.2f} mm under the skin")

    # Skin: from points on the outer surface (away from the holes), SKIN inward is still solid.
    B = E._bunny_fn(G.bunny)
    S = G.lo + RNG.random((60_000, 3)) * (G.hi - G.lo)
    for _ in range(6):
        gr = np.stack([(B(S + 1e-3 * e) - B(S - 1e-3 * e)) / 2e-3 for e in np.eye(3)], 1)
        S = S - B(S)[:, None] * gr / np.maximum((gr ** 2).sum(1, keepdims=True), 1e-9)
    gr = np.stack([(B(S + 1e-3 * e) - B(S - 1e-3 * e)) / 2e-3 for e in np.eye(3)], 1)
    n_ = gr / np.linalg.norm(gr, axis=1)[:, None]
    feats = [(x, z, 0.5 * E.ESCAPE_D) for x, z in G.holes] + [(x, z, 0.5 * E.INSERT_D) for x, z in G.bosses]
    keep = (np.abs(B(S)) < 1e-2) & (S[:, 1] > 0.5)
    for x, z, r in feats:
        keep &= np.hypot(S[:, 0] - x, S[:, 2] - z) > r + 3.0
    S, n_ = S[keep], n_[keep]
    inner = lat.local(S - n_ * (0.9 * E.SKIN), "numpy")
    _assert((inner < 0).mean() > 0.999, f"skin at least {0.9 * E.SKIN:.1f} mm everywhere",
            f"{(inner >= 0).sum()} of {len(S)} surface points thinner")

    ok = True
    for x, z in G.bosses:
        t = np.linspace(0, 2 * np.pi, 72, endpoint=False)
        ys = np.linspace(0.5, E.INSERT_DEPTH + 1.5, 10)
        T, Yy = np.meshgrid(t, ys)
        r = 0.5 * E.INSERT_D + 2.0
        ring = np.stack([x + r * np.cos(T.ravel()), Yy.ravel(), z + r * np.sin(T.ravel())], 1)
        hole = np.stack([np.full(10, x), np.linspace(0.5, E.INSERT_DEPTH - 0.5, 10), np.full(10, z)], 1)
        ok &= (lat.local(ring, "numpy") < 0).all() and (lat.local(hole, "numpy") > 0).all()
    _assert(ok, "M4 insert holes open, in solid bosses with 2 mm of wall")


def test_lattice_headline():
    print("\nS5  Against the bunny sintered solid")
    m = E.lattice_model(G)
    _assert(m["mass_ratio"] >= 2.0, "at least 2x lighter", f"{m['mass_g']:.0f} g vs {m['solid_mass_g']:.0f} g, "
            f"{m['mass_ratio']:.2f}x")
    sp = m["specific_ratio"]
    _assert(min(sp.values()) >= 1.0, "at least as stiff per gram in bending and compression",
            ", ".join(f"{k} {v:.2f}x" for k, v in sp.items()))


def _metal_grid(h=1.0):
    lo = np.array([G.block_lo[0], G.y_well_bot, G.block_lo[2]]) - 2.0
    hi = np.array([G.block_hi[0], G.y_level, G.block_hi[2]]) + 2.0
    return _grid(lo, hi, h)


def test_casting():
    print("\nS6  The casting")
    metal = PART[E.CASTING]
    B = E._bunny_fn(G.bunny)
    Q = G.lo + RNG.random((80_000, 3)) * (G.hi - G.lo)
    Q = Q[B(Q) < -0.05]
    pose = lambda q: E.flip(q, G.flip_h) * E.SHRINK          # the bunny's frame to the mould's (poured upside down)
    _assert((metal.local(pose(Q), "numpy") < 0).all(), f"the cavity holds the scan grown {100 * (E.SHRINK - 1):.1f}%, upside down")
    foot = Q[(Q[:, 1] < 1.0) & (B(Q + np.array([0.0, 1.0, 0.0])) < -1.0)][:500]
    st = foot.copy()
    st[:, 1] = -0.5 * E.STOCK
    _assert(len(st) > 0 and (metal.local(pose(st), "numpy") < 0).all(), f"{E.STOCK:g} mm machining stock on the base")

    ax, P, shape = _metal_grid()
    solid = (_field(metal, P) < 0).reshape(shape)
    lab, n = ndimage.label(solid)
    _assert(n == 1, "the metal is one body: basin, sprue, filter, runner, ingates, cavity, riser, vents",
            f"{n} pieces" if n != 1 else "")
    ok = True
    for (x, z), yt in zip(G.gates, G.gate_tops):
        ys = np.linspace(G.y_well_bot + E.RUNNER_H - 0.5, yt + 0.5, 80)
        ok &= (metal.local(np.stack([np.full_like(ys, x), ys, np.full_like(ys, z)], 1), "numpy") < 0).all()
    _assert(ok, "each ingate runs from the runner into the cavity")

    drag = PART[E.DRAG]
    fs, ft = E.FILTER
    c = np.array([G.sprue_x, G.y_p - 0.5 * (ft + E.FILTER_CLEAR), G.sprue_z])
    corners = np.array([[sx * (0.5 * fs + 0.2), sy * (0.5 * ft), sz * (0.5 * fs + 0.2)]
                        for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) + c
    walls = np.array([[sx * (0.5 * fs + E.FILTER_CLEAR + 0.3), 0.0, 0.0] for sx in (-1, 1)] +
                     [[0.0, 0.0, sz * (0.5 * fs + E.FILTER_CLEAR + 0.3)] for sz in (-1, 1)]) + c
    # The ledge round the well, except where the runner leaves it (+x).
    ledge = np.array([[-(0.5 * fs - 0.5 * E.FILTER_LEDGE), -0.5 * ft - E.FILTER_CLEAR - 0.6, 0.0]] +
                     [[0.0, -0.5 * ft - E.FILTER_CLEAR - 0.6, sz * (0.5 * fs - 0.5 * E.FILTER_LEDGE)] for sz in (-1, 1)]) + c
    _assert((drag.local(corners, "numpy") > 0).all() and (drag.local(walls, "numpy") < 0).all()
            and (drag.local(ledge, "numpy") < 0).all(),
            f"filter seat fits {fs:g} x {fs:g} x {ft:g} mm with {E.FILTER_CLEAR} mm clearance, on a ledge")


def test_mould_printable():
    print("\nS7  Printable (mould)")
    h = 1.0
    for key in (E.DRAG, E.COPE):
        o = PART[key]
        lo, hi = map(np.asarray, o.sdf_bounds())
        ax, P, shape = _grid(lo, hi, h)
        f = _field(o, P).reshape(shape)
        lab, n = ndimage.label(f < 0)
        _assert(n == 1, f"{NAMES[key]}: one solid", f"{n} pieces" if n != 1 else "")
        vols, thin = _sealed(f, h)       # strict here: any sealed void at all
        _assert(not vols and not thin, f"{NAMES[key]}: every cavity and channel opens to the outside (loose sand drains)",
                f"{len(vols) + thin} sealed" if vols or thin else "")
    # Sand round the voids: the metal (the casting part, which is every void below the metal
    # level) voxelised at 0.5 mm in a band inside each side face and the bottom; the wall is the
    # least distance from a metal voxel to that face. (The field off the import grid is only a
    # lower bound, so it can't be read as a distance there.)
    metal = PART[E.CASTING]
    lo = np.array([G.block_lo[0], G.y_well_bot - 2.0, G.block_lo[2]])
    hi = np.array([G.block_hi[0], G.y_level + 1.0, G.block_hi[2]])
    band, h, wall = E.SAND_WALL + 2.0, 0.5, np.inf
    for axis, side in ((0, -1), (0, 1), (2, -1), (2, 1), (1, -1)):
        a, b = lo.copy(), hi.copy()
        if axis == 1:
            a[1] = G.block_lo[1]
            b[1] = a[1] + band
        elif side < 0:
            b[axis] = a[axis] + band
        else:
            a[axis] = b[axis] - band
        # 2 mm first: the field is a lower bound, so a node reading over 1.8 mm has no metal in
        # its 2 mm cell; only the other cells are scanned at 0.5 mm.
        ax, P, shape = _grid(a, b, 2.0, 1.0)
        P = P[_field(metal, P) < 1.8]
        sub = np.stack(np.meshgrid(*[np.arange(-0.75, 1.0, h)] * 3, indexing="ij"), -1).reshape(-1, 3)
        P = (P[:, None, :] + sub[None]).reshape(-1, 3)
        if len(P):
            P = P[_field(metal, P) < 0]
        if len(P):
            face = G.block_lo[axis] if side < 0 else G.block_hi[axis]
            wall = min(wall, np.abs(P[:, axis] - face).min())
    _assert(wall >= E.SAND_WALL - h, f"at least {E.SAND_WALL:g} mm of sand to the sides and bottom", f"least {wall:.1f} mm")
    drag, cope = PART[E.DRAG], PART[E.COPE]
    ok = True
    for x, z in G.keys:
        t = np.linspace(0, 2 * np.pi, 36, endpoint=False)
        for fr in (0.1, 0.5, 0.9):
            y = G.y_p + fr * E.KEY_H
            r = E.KEY_R0 + (E.KEY_R1 - E.KEY_R0) * (y - G.y_p + 1.0) / (E.KEY_H + 1.0)
            ring = np.stack([x + (r - 0.3) * np.cos(t), np.full_like(t, y), z + (r - 0.3) * np.sin(t)], 1)
            ok &= (drag.local(ring, "numpy") < 0).all() and (cope.local(ring, "numpy") > 0).all()
    _assert(ok, f"locating cones stand on the drag and clear their sockets ({E.KEY_CLEAR} mm)")


def _slice_area(part, center, half, y, h=0.1):
    a = np.arange(-half, half, h) + 0.5 * h
    X, Z = np.meshgrid(a + center[0], a + center[1], indexing="ij")
    P = np.stack([X.ravel(), np.full(X.size, y), Z.ravel()], 1)
    return float((part.local(P, "numpy") < 0).sum()) * h * h


def test_casting_headline():
    print("\nS8  Against the conventional top-poured mould")
    metal = PART[E.CASTING]
    a_c = _slice_area(metal, (G.sprue_x, G.sprue_z), G.r_choke + 2.0, G.y_choke + 0.5)
    yg = 0.5 * (G.y_well_bot + E.RUNNER_H + G.y_p)
    a_g = sum(_slice_area(metal, g_, 0.5 * max(E.GATE_W, G.gate_l) + 1.5, yg) for g_ in G.gates)
    q = E.CD * a_c * 1e-6 * math.sqrt(2.0 * E.G * (G.y_level - G.y_choke) * 1e-3)
    v = q / (a_g * 1e-6)
    base = E.conventional_top_pour(G)
    _assert(v <= E.V_CRIT, f"metal enters the cavity under {E.V_CRIT} m/s",
            f"{v:.2f} m/s from a {a_c:.0f} mm^2 choke and {a_g:.0f} mm^2 of ingates")
    _assert(base["v_entry"] > E.V_CRIT and base["v_entry"] / v >= 2.0, "the top-poured stream is over it, at least 2x faster",
            f"{base['v_entry']:.2f} m/s after a {base['fall_mm']:.0f} mm fall, {base['v_entry'] / v:.1f}x")
    # The riser's diameter, measured inside the sleeve; its modulus and volume from that.
    a_r = _slice_area(metal, G.riser_xz, 0.5 * G.riser_d + 2.0, G.riser_sleeve_y + 0.5, h=0.25)
    d_r = 2.0 * math.sqrt(a_r / math.pi)
    m_r, vol_r = E.riser_modulus(d_r, 0.0, G.riser_shoulder - G.riser_sleeve_y)
    m_c = G.volume_mm3 / G.area_mm2
    need = E.SHRINK_VOL * G.v_cavity / (E.SLEEVE_EFF - E.SHRINK_VOL)
    _assert(m_r >= E.MOD_FACTOR * m_c and vol_r >= need, "the sleeved riser out-lasts the casting and holds its feed metal",
            f"{d_r:.1f} mm: modulus {m_r:.1f} vs {m_c:.1f} mm; {vol_r / 1e3:.0f} cm^3 vs {need / 1e3:.0f} needed")
    # It stands on the base face over the thickest section; nothing of it hangs below the face;
    # the sleeve's seat stays clear of the casting.
    hot_ok = math.hypot(G.hot[0] - G.riser_xz[0], G.hot[2] - G.riser_xz[1]) <= 0.5 * G.riser_d - 8.0 \
        and G.hot[1] < G.riser_sleeve_y
    a = np.linspace(0.0, 2.0 * math.pi, 72, endpoint=False)
    ring = np.stack([G.riser_xz[0] + (0.5 * G.riser_d - 0.5) * np.cos(a), np.full_like(a, G.riser_sleeve_y - 0.6),
                     G.riser_xz[1] + (0.5 * G.riser_d - 0.5) * np.sin(a)], 1)
    hot_ok &= bool(metal.local(ring, "numpy").max() < 0)    # just under the face: casting all round
    rng = np.random.default_rng(3)
    n = 20000
    ang = rng.uniform(0.0, 2.0 * math.pi, n)
    rad = 0.5 * G.riser_d + rng.uniform(0.3, E.SLEEVE_T, n)
    ys = rng.uniform(G.riser_sleeve_y + 0.3, G.riser_shoulder, n)
    P = np.stack([G.riser_xz[0] + rad * np.cos(ang), ys, G.riser_xz[1] + rad * np.sin(ang)], 1)
    clear = (metal.local(P, "numpy") > 0).all()
    inside = G.riser_apex + E.SLEEVE_T < G.cope_top
    _assert(hot_ok and clear and inside, "the riser stands on the base face over the hot spot, its sleeve clears the casting, "
            "it stays in the cope",
            f"axis {math.hypot(G.hot[0] - G.riser_xz[0], G.hot[2] - G.riser_xz[1]):.1f} mm off the hot spot; "
            f"apex {G.riser_apex:.0f} mm, cope top {G.cope_top:.0f} mm")


if __name__ == "__main__":
    print(f"(backend: {BACKEND})")
    for t in (test_parity, test_lipschitz, test_powder, test_lattice_printable, test_lattice_headline,
              test_casting, test_mould_printable, test_casting_headline):
        t()
    print()
    if _failures:
        print(f"{len(_failures)} failure(s)")
        sys.exit(1)
    print("all passed")
