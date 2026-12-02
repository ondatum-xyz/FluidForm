#!/usr/bin/env python3
"""
test_example_scan_to_casting.py — scan to an A356 casting through a printed sand mould
=====================================================================================
Examples/Advanced/example_scan_to_casting.py, on NumPy or WGSL (no Taichi):

S1  Every part is a CustomSDF reading the bunny as an input,
    its NumPy and WGSL forms agree, and it is positive outside its bounds
S2  Every part's field is LIPSCHITZ-Lipschitz (measured), so the tracer can't
    tunnel; this also catches a non-monotonic import field
S3  The casting: the cavity holds the scan grown by the shrinkage, upside
    down; the datum face is the scan's full section DATUM_CUT above its base,
    with STOCK of machining stock under it over exactly that outline; the
    metal is one body from basin to cavity, riser and vents; each ingate runs
    from the runner into the cavity; the filter seat fits the standard filter
    with its clearance and a ledge under it
S4  Printable (mould): drag and cope are each one solid; every cavity and
    channel in each opens to the outside, so loose sand drains; at least
    SAND_WALL of sand from any cavity or channel to the sides and bottom; the
    locating cones clear their sockets
S5  Against the conventional top-poured mould: metal enters the cavity under
    Campbell's 0.5 m/s (from the choke and ingate areas measured off the
    field), the baseline's falling stream is over it, and at least 2x faster;
    the sleeved riser out-lasts the casting (modulus at least 1.2x, from its
    measured diameter) and holds FEED_MARGIN x the feed metal it needs; it
    stands wholly on the stock face over the hot spot (the mould is poured
    upside down), its sleeve clears the casting and it stays inside the cope
S6  --render: the full look on a dark backdrop, no bed, box or floor; the cope
    turned over beside the drag, both cut through the gating, the casting
    lifted clear of the drag's cones, sand and metal in their own colours

Run:
    python Tests/run_tests.py example_scan_to_casting
    python Tests/test_example_scan_to_casting.py
"""

import math
import os
import sys

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "Examples", "Advanced"))
os.chdir(ROOT)   # the example reads its STL by a repo-relative path

import numpy as np
from scipy import ndimage

import example_scan_to_casting as E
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
NAMES = {E.CASTING: "casting", E.DRAG: "drag", E.COPE: "cope"}
RNG = np.random.default_rng(3)


def _grid(lo, hi, h, offset=0.0):
    ax = [np.arange(lo[i] + offset, hi[i], h) for i in range(3)]
    P = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)
    return ax, P, tuple(len(a) for a in ax)


def _field(part, P):
    return part.local(P, backend=BACKEND)


def _sealed(f, h):
    """Void components (field > 0) that don't reach the edge of the grid: their volumes
    (mm^3) where they are at least half a voxel thick somewhere, and how many thinner
    ones there were."""
    lab, n = ndimage.label(f > 0)
    edge = set(np.unique(np.concatenate([lab[0].ravel(), lab[-1].ravel(), lab[:, 0].ravel(), lab[:, -1].ravel(),
                                         lab[:, :, 0].ravel(), lab[:, :, -1].ravel()]))) - {0}
    ids = [i for i in range(1, n + 1) if i not in edge]
    if not ids:
        return [], 0
    thick = np.asarray(ndimage.maximum(f, lab, ids)) >= 0.5 * h
    vols = np.asarray(ndimage.sum(np.ones_like(lab), lab, ids)) * h ** 3
    return list(vols[thick]), int((~thick).sum())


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
        D = RNG.normal(size=P.shape)
        D /= np.linalg.norm(D, axis=1)[:, None]
        h = 0.05
        r = np.abs(o.local(P + h * D, "numpy") - o.local(P, "numpy")) / h
        _assert(r.max() <= o.LIPSCHITZ + 1e-3, f"{NAMES[key]}: |grad| <= {o.LIPSCHITZ}", f"max {r.max():.3f}")


def _metal_grid(h=1.0):
    lo = np.array([G.block_lo[0], G.y_well_bot, G.block_lo[2]]) - 2.0
    hi = np.array([G.block_hi[0], G.y_level, G.block_hi[2]]) + 2.0
    return _grid(lo, hi, h)


def test_casting():
    print("\nS3  The casting")
    metal = PART[E.CASTING]
    B = E._bunny_fn(G.bunny)
    Q = G.lo + RNG.random((80_000, 3)) * (G.hi - G.lo)
    Q = Q[B(Q) < -0.05]
    pose = lambda q: E.flip(q, G.flip_h) * E.SHRINK          # the bunny's frame to the mould's (poured upside down)
    _assert((metal.local(pose(Q), "numpy") < 0).all(), f"the cavity holds the scan grown {100 * (E.SHRINK - 1):.1f}%, upside down")
    # The datum face: the scan's section at DATUM_CUT, run STOCK down as stock over exactly that outline.
    a = np.linspace(-60.0, 60.0, 241)
    X, Z = np.meshgrid(a, a, indexing="ij")
    on = lambda y: np.stack([X.ravel(), np.full(X.size, y), Z.ravel()], 1)
    sec = B(on(E.DATUM_CUT))
    inner, outer = sec < -0.6, sec > 0.6
    # Leave out the riser's and the vents' footprints: they stand on the stock face (above it as poured).
    clear = np.ones(X.size, bool)
    for (x, z), r in [(G.riser_xz, 0.5 * G.riser_d)] + [((vx, vz), E.VENT_R) for vx, vz, _ in G.vents]:
        clear &= np.hypot(X.ravel() - x / E.SHRINK, Z.ravel() + z / E.SHRINK) > r / E.SHRINK + 1.0
    y_low = E.DATUM_CUT - E.STOCK
    m_in = metal.local(pose(on(y_low + 0.3)), "numpy")
    m_out = metal.local(pose(on(y_low - 0.3)), "numpy")
    _assert((m_in[inner] < 0).all() and (m_in[outer & clear] > 0).all() and (m_out[clear] > 0).all(),
            f"{E.STOCK:g} mm stock under a datum face cut {E.DATUM_CUT:g} mm into the base, over the face's outline",
            f"face {G.datum_area / 100:.1f} cm^2, stock {G.stock_mm3 / 1e3:.1f} cm^3")
    fin = E.finished_field(B, on(E.DATUM_CUT - 0.3))
    _assert((fin > 0).all() and abs(G.datum_area - (sec < 0).sum() * 0.25) < 0.02 * G.datum_area,
            "the finished part stops flat at the datum face, the scan's full section there")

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
    print("\nS4  Printable (mould)")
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
    print("\nS5  Against the conventional top-poured mould")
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
    _assert(m_r >= E.MOD_FACTOR * m_c and vol_r >= E.FEED_MARGIN * need,
            f"the sleeved riser out-lasts the casting and holds {E.FEED_MARGIN:g}x its feed metal",
            f"{d_r:.1f} mm: modulus {m_r:.1f} vs {m_c:.1f} mm; {vol_r / 1e3:.0f} cm^3 vs {need / 1e3:.0f} needed, "
            f"{vol_r / need:.2f}x")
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
    _assert(hot_ok and clear and inside, "the riser stands on the stock face over the hot spot, its sleeve clears the casting, "
            "it stays in the cope",
            f"axis {math.hypot(G.hot[0] - G.riser_xz[0], G.hot[2] - G.riser_xz[1]):.1f} mm off the hot spot; "
            f"apex {G.riser_apex:.0f} mm, cope top {G.cope_top:.0f} mm")


def test_render_setup():
    print("\nS6  --render")
    seen = {}

    def fake_save(self, path, **kw):
        seen.update(mode=self.render_mode, bbox=self.show_bbox, floor=self.show_floor, bv=self.build_volume,
                    bg=tuple(self.background_color), objs={o.part: o for o in self.objects})

    orig = E.Scene.save_image
    E.Scene.save_image = fake_save
    try:
        E.render("unused.png", quick=True)
    finally:
        E.Scene.save_image = orig
    _assert(seen.get("mode") == "full" and not seen["bbox"] and not seen["floor"] and seen["bv"] is None
            and max(seen["bg"]) < 0.1, "full look on a dark backdrop, no bed, bounding box or floor")
    o = seen["objs"]
    drag, cope, cast = o[E.DRAG], o[E.COPE], o[E.CASTING]
    _assert(tuple(cope.orientation) == E.TURNED and tuple(drag.orientation) == (0.0, 0.0, 0.0, 1.0)
            and drag.cutaway and cope.cutaway and not cast.cutaway,
            "the cope turned over beside the drag, both cut through the gating, the casting whole")
    lo_d, hi_d = E._framing([drag])
    lo_k, hi_k = E._framing([cope])
    lo_c, _ = E._framing([cast])
    _assert(lo_k[0] > hi_d[0] and lo_c[1] > hi_d[1] and abs(lo_d[1] + 2.0) < 1e-6 and abs(lo_k[1] + 2.0) < 1e-6,
            "both halves on the plate side by side, the casting lifted clear of the drag",
            f"casting {lo_c[1] - hi_d[1]:.0f} mm above the drag's cones")
    _assert(tuple(cast.material.color) != tuple(drag.material.color) and cast.material.metallic > 0.5
            and drag.material.metallic == 0.0, "sand and metal in their own colours")
    # The cut, through the parts' own placement: each half is open on the camera's side (+z) of
    # the gating's plane and sand behind it, at a point in the solid sand of its -x wall.
    ok = []
    for part, y in ((drag, 0.5 * (G.block_lo[1] + G.y_p)), (cope, 0.5 * (G.y_p + G.cope_top))):
        x = G.block_lo[0] + 0.5 * E.SAND_WALL
        pts = np.array([[x, y, G.sprue_z - 3.0], [x, y, G.sprue_z + 3.0]])
        w = part.to_world(pts)
        front, back = (pts[0], pts[1]) if w[0, 2] > w[1, 2] else (pts[1], pts[0])
        f = part.local(np.array([front, back]), BACKEND)
        ok.append(f[0] > 0 and f[1] < 0)
    _assert(all(ok), "each half's section faces the camera", f"drag {ok[0]}, cope {ok[1]}")


if __name__ == "__main__":
    print(f"(backend: {BACKEND})")
    for t in (test_parity, test_lipschitz, test_casting, test_mould_printable, test_casting_headline,
              test_render_setup):
        t()
    print()
    if _failures:
        print(f"{len(_failures)} failure(s)")
        sys.exit(1)
    print("all passed")
