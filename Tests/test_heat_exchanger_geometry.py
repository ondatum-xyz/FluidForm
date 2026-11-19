#!/usr/bin/env python3
"""
test_heat_exchanger_geometry.py — main.py's gyroid heat exchanger geometry
==========================================================================
Samples the four analytic parts built by `main.build_heat_exchanger_objects()`
(hot fluid, cold fluid, housing, gyroid wall) on the GPU (WGSL), or on NumPy
without wgpu (no Taichi), and checks the properties the design depends on.
Built uncut (cutaway=False), the way it prints.

H0  Every part is a CustomSDF (no Native part), and its NumPy and WGSL
    forms agree

H1  Along each cold port's axis (the inlet at +x/+z, the outlet diagonally
    opposite at -x/-z), from the pipe end down to the plenum's
    equator, the cold fluid is continuous (no gap at the mouth) and never
    meets the hot fluid, the wall or the housing's solid
H1b Seen from above, each cold boss is no wider than the body (the header ridge)
H2  The same holds along lines near each cold bore's wall, above the mouth
H3  Along each hot port's axis, the hot fluid is continuous and clear of
    the cold fluid and the housing
H4  Hot and cold fluid never overlap, and neither overlaps the wall or the
    housing (random sampling, denser round the ports)
H5  Each cold header (the collar round each plenum) is open cold channel
    all the way round
H6  Each bolt hole passes cleanly through the plate, in a counterbored
    boss (solid floor and wall), with a clear column above it for the
    screw head and driver: the part bolts down from above
H7  The flange underside is flat on the print bed (Y = 0), nothing below
H8  Every part's SDF stays inside the bounds it reports (else the BVH
    culls it)
H9  Hot and cold circuits each connect port to port, and the hot stream's
    narrowest cross-section through the core is close to its port's
    (needs scipy; skipped without it)
H10 Every part's SDF is continuous across the x = 0 plane, between the
    two cold ports' frames
H11 Round the top of each plenum, the cold header's ceiling (the housing,
    with no gyroid wall under it) is steep enough to print unsupported
H13 The printing support (the housing below the equator, less a plain
    round shell with the same fittings on the same mounting plate: the
    keels, feet and rib) is under a budget, 25% below the saddle-and-spine
    design it replaced (40,600 mm³)
H13b The mounting plate's own volume (reference shell with it, less
    without) and the housing total stay under budgets (+10% of measured)
H14 The mounting frame: a beam along each bolt line to its plenum's foot,
    a gusset rising from each boss, the feet standing on the plate, a
    window open through the plate each side of the rib, and a solid rim
H12 The housing prints as it stands: layer by layer, every solid voxel
    lies within the self-supporting angle of solid in the layer below
    (the cavity counted as solid: its ceilings are the core's job). This
    catches overhanging edges and islands as well as faces, like the flat
    edge each hot nut's outer face used to hang off the rib's sides
H15 No closed cells: every pocket of space in the part (anything that's
    neither housing nor gyroid wall) connects to the outside, i.e. to a
    port. A sealed pocket would trap unfused powder and be dead volume
    that neither stream can reach. Voxelised at 0.2 mm, 26-connected
    (the 0.6 mm wall is wider than a voxel's diagonal, so space can't leak
    through it); single-voxel specks at narrow necks are ignored. Checks
    itself by planting a sealed void in the grid first. The example seals
    its core at build time (`_seal_closed_cells`); H15b checks the seal on a
    second design too (5 mm cells), where the unsealed core has the most
    pockets

H12, H13 and H15 voxelise the whole part (tens of millions of samples): they
run on the GPU and are skipped on NumPy.

Run:
    python Tests/run_tests.py heat_exchanger
    python Tests/test_heat_exchanger_geometry.py
"""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

import main as hx
from fluidform.custom_sdf import CustomSDF
from fluidform.ir import nodes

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


# ---------------------------------------------------------------------------
# Fixture: the part, and every SDF evaluated at once.
# ---------------------------------------------------------------------------

def _backend():
    try:
        from fluidform.ir import wgsl_run
        return "wgsl" if wgsl_run.available() else "numpy"
    except Exception:
        return "numpy"


BACKEND = _backend()
_HOT, _COLD, _HOUSING, _WALL = 0, 1, 2, 3
OBJS = hx.build_heat_exchanger_objects(cutaway=False)
HOT, COLD, HOUSING, WALL = OBJS
P = HOT  # every part carries the same dimensions


def _evaluate(tree, world):
    """An IR tree's SDF at world points, on the GPU or NumPy."""
    if BACKEND == "wgsl":
        from fluidform.ir import wgsl_run
        return np.asarray(wgsl_run.compile(tree).evaluate(world), np.float32)
    from fluidform.ir import numpy_eval
    return np.asarray(numpy_eval.evaluate(tree, world), np.float32)


def sample(local, objs=OBJS) -> np.ndarray:
    """SDFs (hot, cold, housing, wall) at points given in the part's local
    frame (origin at the core centre)."""
    local = np.asarray(local, np.float64).reshape(-1, 3)
    world = local + np.array([0.0, P.y0, 0.0])
    return np.stack([_evaluate(o.to_ir(), world) for o in objs], 1)


def voxels(tree, lo, n, h, y0) -> np.ndarray:
    """`tree`'s SDF (float32) at the voxel centres lo + (i + 0.5) h of an
    n[0] x n[1] x n[2] grid in the local frame, slab by slab in x."""
    ys = lo[1] + (np.arange(n[1]) + 0.5) * h + y0
    zs = lo[2] + (np.arange(n[2]) + 0.5) * h
    Y, Z = (a.ravel() for a in np.meshgrid(ys, zs, indexing="ij"))
    out = np.empty(tuple(int(v) for v in n), np.float32)
    step = max(1, (1 << 22) // len(Y))
    for i in range(0, int(n[0]), step):
        xs = lo[0] + (np.arange(i, min(i + step, int(n[0]))) + 0.5) * h
        pts = np.column_stack([np.repeat(xs, len(Y)), np.tile(Y, len(xs)), np.tile(Z, len(xs))])
        out[i:i + len(xs)] = _evaluate(tree, pts).reshape(len(xs), int(n[1]), int(n[2]))
    return out


def _gpu_only(label) -> bool:
    if BACKEND != "wgsl":
        print(f"  SKIP  {label} (voxelises the part: needs the GPU, wgpu)")
        return True
    return False


def test_h0_custom_sdf_parts():
    rng = np.random.default_rng(11)
    for o in OBJS:
        _assert(isinstance(o, CustomSDF) and not any(isinstance(nd, nodes.Native) for nd in nodes.walk(o.to_ir())),
                f"{o.name}: a CustomSDF, no Native part")
        if BACKEND != "wgsl":
            continue
        lo = np.array(o.bounds_min) + [0.0, P.y0, 0.0]
        hi = np.array(o.bounds_max) + [0.0, P.y0, 0.0]
        pts = rng.uniform(lo, hi, (300_000, 3))
        a = np.asarray(o.evaluate(pts, backend="numpy"), float)
        # Half the samples near the surface, where the detail is.
        pts = np.vstack([pts[:20_000], pts[np.argsort(np.abs(a))[:20_000]]])
        a = np.asarray(o.evaluate(pts, backend="numpy"), float)
        w = np.asarray(o.evaluate(pts, backend="wgsl"), float)
        tol = 1e-5 * np.maximum(1.0, np.abs(a)) + 4e-7 * np.abs(pts).max(axis=1)
        err = float(np.max(np.abs(a - w) / tol))
        _assert(err < 1.0, f"{o.name}: NumPy and WGSL agree", f"{err:.2f} of the f32 tolerance")


def _line(a, b, n):
    t = np.linspace(0.0, 1.0, n)[:, None]
    return np.asarray(a) * (1 - t) + np.asarray(b) * t


# ---------------------------------------------------------------------------
# Ports
# ---------------------------------------------------------------------------

def test_h1_cold_axis_continuous():
    for sx in (1, -1):
        pts = _line((sx * P.xp, P.cold_pipe_end - 0.1, sx * P.cold_z), (sx * P.xp, 0.0, sx * P.cold_z), 2000)
        o = sample(pts)
        _assert(o[:, _COLD].max() < 0, f"cold axis x={sx * P.xp:+.0f}: cold fluid continuous",
                f"max cold SDF {o[:, _COLD].max():.4f}")
        clear = min(o[:, _HOT].min(), o[:, _HOUSING].min(), o[:, _WALL].min())
        _assert(clear > 0, f"cold axis x={sx * P.xp:+.0f}: clear of hot / housing / wall",
                f"min other SDF {clear:.4f}")


def test_h1b_cold_boss_within_barrel():
    # Seen from above, each cold boss (fillet included) is no wider than the
    # body: nothing of the housing below the nut lies beyond the header's
    # ridge in z, bar the fillet's slight bulge (under an eighth of the
    # fillet, by design) where boss and barrel run nearly parallel.
    edge = P.reach + P.boss_blend / 8.0
    nut_bottom = P.cold_nut_mid - P.cold_nut_half
    for sx in (1, -1):
        xs, ys = np.meshgrid(np.linspace(P.xp - 12, P.xp + 12, 49), np.linspace(-5, nut_bottom, 60))
        for z in (edge, edge + 1.0):
            pts = np.stack([sx * xs.ravel(), ys.ravel(), np.full(xs.size, sx * z)], 1)
            d = sample(pts)[:, _HOUSING].min()
            _assert(d > 0, f"cold boss x={sx * P.xp:+.0f}: not proud of the barrel at |z|={z:.1f}",
                    f"housing SDF {d:.3f}")


def test_h2_cold_bore_wall_lines():
    bad = []
    for sx in (1, -1):
        for ang in np.linspace(0, 2 * np.pi, 16, endpoint=False):
            dx, dz = 0.9 * P.cold_r * math.cos(ang), 0.9 * P.cold_r * math.sin(ang)
            pts = _line((sx * P.xp + dx, P.cold_pipe_end - 0.1, sx * P.cold_z + dz),
                        (sx * P.xp + dx, P.cold_mouth_y, sx * P.cold_z + dz), 400)
            o = sample(pts)
            if o[:, _COLD].max() >= 0 or o[:, _HOUSING].min() <= 0 or o[:, _HOT].min() <= 0:
                bad.append(f"x{sx:+d} ang {ang:.2f}")
    _assert(not bad, "cold bores: lines near the bore wall stay cold, clear of housing / hot",
            ", ".join(bad))


def test_h3_hot_axis_continuous():
    for sx in (1, -1):
        pts = _line((sx * (P.hot_pipe_end - 0.5), 0, 0), (sx * (P.half_len - 3.0), 0, 0), 800)
        o = sample(pts)
        _assert(o[:, _HOT].max() < 0, f"hot axis {sx:+d}: hot fluid continuous",
                f"max hot SDF {o[:, _HOT].max():.4f}")
        clear = min(o[:, _COLD].min(), o[:, _HOUSING].min())
        _assert(clear > 0, f"hot axis {sx:+d}: clear of cold / housing", f"min {clear:.4f}")


# ---------------------------------------------------------------------------
# Partition
# ---------------------------------------------------------------------------

def test_h4_no_overlaps():
    rng = np.random.default_rng(0)
    lo = np.array([-P.hot_pipe_end, P.base_top - P.flange_t, -40.0])
    hi = np.array([P.hot_pipe_end, P.cold_pipe_end, 40.0])
    batches = [rng.uniform(lo, hi, (400_000, 3)) for _ in range(3)]
    for sx in (1, -1):
        batches.append(np.array([sx * P.xp, 8.0, sx * 0.7 * P.cold_z]) + rng.uniform(-16, 16, (400_000, 3)))
        batches.append(np.array([sx * P.half_len, 0.0, 0.0]) + rng.uniform(-14, 14, (300_000, 3)))
    counts = dict(hot_cold=0, hot_wall=0, cold_wall=0, fluid_housing=0)
    for pts in batches:
        o = sample(pts)
        neg = o < 0
        counts["hot_cold"] += int((neg[:, _HOT] & neg[:, _COLD]).sum())
        counts["hot_wall"] += int((neg[:, _HOT] & neg[:, _WALL]).sum())
        counts["cold_wall"] += int((neg[:, _COLD] & neg[:, _WALL]).sum())
        counts["fluid_housing"] += int(((neg[:, _HOT] | neg[:, _COLD] | neg[:, _WALL])
                                        & neg[:, _HOUSING]).sum())
    for k, v in counts.items():
        _assert(v == 0, f"no {k.replace('_', '/')} overlap", f"{v} samples")


def test_h5_header_cold_all_round():
    # Each cold header (the pointed collar round each plenum) is open cold
    # channel all the way round.
    ang = np.linspace(0, 2 * np.pi, 720, endpoint=False)
    for sx in (1, -1):
        # (Not right at the housing: the fluid rounds off within edge_round of it.)
        for rho in (P.plenum_r + 0.2 * P.header_h, P.plenum_r + 0.45 * P.header_h):
            pts = np.stack([np.full_like(ang, sx * P.xp), rho * np.sin(ang), rho * np.cos(ang)], 1)
            o = sample(pts)
            _assert(o[:, _COLD].max() < 0,
                    f"header x={sx * P.xp:+.0f}: channel at rho={rho:.1f} is cold all round",
                    f"cold on {np.mean(o[:, _COLD] < 0) * 100:.0f}% of the circumference")


# ---------------------------------------------------------------------------
# Mounting base
# ---------------------------------------------------------------------------

def test_h6_bolt_holes():
    top_of_part = HOUSING.bounds_max[1] - P.y0
    for sx in (1, -1):
        for sz in (1, -1):
            cx, cz = sx * P.bolt_x, sz * P.bolt_z
            tag = f"bolt hole ({cx:+.1f}, {cz:+.1f})"
            axis = _line((cx, P.base_top - P.flange_t - 1.0, cz), (cx, top_of_part + 1.0, cz), 400)
            _assert(sample(axis).min() > 0, f"{tag}: clear through the plate and up past the part")
            ring = [(cx + (P.bolt_r + 0.6) * math.cos(a), P.base_top - 0.5 * P.flange_t,
                     cz + (P.bolt_r + 0.6) * math.sin(a)) for a in np.linspace(0, 2 * np.pi, 24)]
            _assert(sample(ring)[:, _HOUSING].max() < 0, f"{tag}: solid plate round the hole")
            # The screw head bears on the counterbore floor (the plate top),
            # inside a boss whose wall stands round it.
            floor = [(cx + r * math.cos(a), P.base_top - 0.3, cz + r * math.sin(a))
                     for r in (P.bolt_r + 0.5, P.cbore_r - 0.5) for a in np.linspace(0, 2 * np.pi, 24)]
            _assert(sample(floor)[:, _HOUSING].max() < 0, f"{tag}: solid counterbore floor")
            wall = [(cx + (P.boss_r - 0.6) * math.cos(a), P.base_top + 0.5 * P.boss_h,
                     cz + (P.boss_r - 0.6) * math.sin(a)) for a in np.linspace(0, 2 * np.pi, 24)]
            _assert(sample(wall)[:, _HOUSING].max() < 0, f"{tag}: boss wall round the counterbore")
            # Bolted from above: the head (counterbore Ø) and a hex key or
            # driver have a clear column from the counterbore floor up past
            # the top of the part.
            col = [(cx + r * math.cos(a), y, cz + r * math.sin(a))
                   for r in np.linspace(0.0, P.cbore_r - 0.2, 5)
                   for a in np.linspace(0, 2 * np.pi, 24)
                   for y in np.linspace(P.base_top + 0.3, top_of_part + 1.0, 60)]
            _assert(sample(col).min() > 0, f"{tag}: head and driver clear from the counterbore up")


def test_h7_flat_on_bed():
    bed = P.base_top - P.flange_t  # local y of the print bed
    _assert(abs(bed + P.y0) < 1e-4, "flange underside is at world Y = 0",
            f"bed at world Y = {bed + P.y0:.4f}")
    g = np.stack(np.meshgrid(np.linspace(-80, 80, 321), np.linspace(-45, 45, 181)), -1).reshape(-1, 2)
    on = sample(np.stack([g[:, 0], np.full(len(g), bed + 0.05), g[:, 1]], 1))[:, _HOUSING] < 0
    below = sample(np.stack([g[:, 0], np.full(len(g), bed - 0.05), g[:, 1]], 1)).min()
    _assert(on.sum() > 1000, "flange has a contact patch on the bed", f"{on.sum()} cells")
    _assert(below > 0, "nothing below the bed", f"min SDF {below:.4f}")
    # Flat: wherever the flange sits, the housing's SDF at the bed plane
    # is ~0 (surface), never positive (a gap) or deep (a step).
    at = sample(np.stack([g[on, 0], np.full(int(on.sum()), bed), g[on, 1]], 1))[:, _HOUSING]
    _assert(np.abs(at).max() < 0.06, "flange underside is one flat plane",
            f"max |SDF| on the bed plane {np.abs(at).max():.4f}")


# ---------------------------------------------------------------------------
# Bounds and connectivity
# ---------------------------------------------------------------------------

def test_h8_parts_inside_their_bounds():
    rng = np.random.default_rng(1)
    pts = rng.uniform([-110, -50, -60], [110, 90, 60], (1_500_000, 3)).astype(np.float32)
    o = sample(pts)
    for k, obj in enumerate(OBJS):
        outside = np.any((pts < np.array(obj.bounds_min)) | (pts > np.array(obj.bounds_max)), 1)
        n = int((outside & (o[:, k] < 0)).sum())
        _assert(n == 0, f"{obj.name}: inside its reported bounds", f"{n} solid samples outside")


def test_h10_continuous_across_mirror_plane():
    # The two cold ports are one port's formulas evaluated in two frames;
    # the result must be a true union, not a fold that jumps at x = 0 (a
    # jump there overestimates distance, and rays step through ports).
    rng = np.random.default_rng(3)
    yz = rng.uniform([-35, -40], [60, 40], (300_000, 2))
    a = sample(np.c_[np.full(len(yz), 1e-3), yz])
    b = sample(np.c_[np.full(len(yz), -1e-3), yz])
    jump = np.abs(a - b).max(0)
    for k, obj in enumerate(OBJS):
        _assert(jump[k] < 0.01, f"{obj.name}: SDF continuous across x = 0", f"jump {jump[k]:.4f}")


def test_h11_header_self_supporting():
    # Round the top of each plenum, the housing's inner surface over the
    # cold header is its ceiling, and the header is open channel with no
    # gyroid wall to prop it: it must be steep enough to print on its own.
    # Sample the housing's surface there and check its downward-facing
    # normals stay within the self-supporting angle (45° from horizontal).
    rng = np.random.default_rng(5)
    n = 200_000
    # The flanks are designed at the self-supporting angle exactly (45°),
    # so allow 1° for the finite-difference normals.
    lim = math.sin(math.radians(46.0))
    for sx in (1, -1):
        a = rng.uniform(-1.2, 1.2, n) * P.header_h
        # The header proper: from just above its mouth in the core's
        # surface (the core's own ceiling round the mouth is propped by the
        # gyroid wall, like the rest of it) out past its ridge.
        rho = P.plenum_r + rng.uniform(0.1, 1.3, n) * P.header_h
        phi = rng.uniform(-np.radians(40), np.radians(40), n)
        pts = np.stack([sx * P.xp + a, rho * np.cos(phi), rho * np.sin(phi)], 1)
        d = sample(pts)[:, _HOUSING]
        near = np.abs(d) < 0.05
        p0 = pts[near]
        e = 0.02
        g = np.stack([sample(p0 + np.array(off))[:, _HOUSING] - sample(p0 - np.array(off))[:, _HOUSING]
                      for off in ((e, 0, 0), (0, e, 0), (0, 0, e))], 1)
        g /= np.linalg.norm(g, axis=1, keepdims=True) + 1e-12
        # The housing SDF's gradient points out of the solid, into the
        # header: a ceiling where it points down.
        frac = np.mean(g[:, 1] < -lim)
        _assert(frac < 0.02, f"header x={sx * P.xp:+.0f}: ceiling self-supporting",
                f"{frac * 100:.1f}% of {len(p0)} surface samples overhang past 45°")


def _occupancy(lo, n, h):
    """Local-frame voxel centres: 1 housing, 2 cavity (the housing's
    cavity: core, both ports' bores, as in its SDF), 0 air."""
    cavity = hx.HeatExchangerPart(hx._CAVITY, HOUSING.spec)
    g = np.where(voxels(cavity.to_ir(), lo, n, h, P.y0) < 0.0, 2, 0).astype(np.uint8)
    g[voxels(HOUSING.to_ir(), lo, n, h, P.y0) < 0.0] = 1
    return g


def test_h12_prints_as_it_stands():
    try:
        from scipy import ndimage
    except ImportError:
        print("  SKIP  layer printability (scipy not installed)")
        return
    if _gpu_only("layer printability"):
        return
    # Layers h apart, each checked against the layer k below: a voxel is
    # supported if it's within k*h / tan(45°) of solid there, plus a
    # voxel's slack for sampling. Checking k layers down, not one, keeps the
    # allowance above a voxel, so faces right at the angle don't alias. The
    # grid starts a fraction of a voxel under the bed, so no layer of
    # centres sits on the bed or flange-top planes.
    h, k = 0.4, 4
    lo = np.array(HOUSING.bounds_min) - np.array([0.0, P.y0, 0.0]) - 1.0
    hi = np.array(HOUSING.bounds_max) - np.array([0.0, P.y0, 0.0]) + 1.0
    lo[1] = P.base_top - P.flange_t - 0.27 * h
    n = np.ceil((hi - lo) / h).astype(int)
    g = _occupancy(lo, n, h)
    allow = k * h / math.tan(math.radians(45.0)) + 0.75 * h
    bad = []
    for j in range(k, n[1]):
        cur = g[:, j, :] == 1
        if cur.any():
            dist = ndimage.distance_transform_edt(g[:, j - k, :] == 0) * h
            for i, kk in zip(*np.nonzero(cur & (dist > allow))):
                bad.append((lo[0] + (i + 0.5) * h, lo[1] + (j + 0.5) * h, lo[2] + (kk + 0.5) * h))
    _assert(not bad, "housing: every layer supported within 45° of the one below",
            f"{len(bad)} unsupported voxels, e.g. local {np.round(bad[:3], 1).tolist()}")


_SUPPORT = {}


def _support_report():
    if not _SUPPORT:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from measure_hx_support import support_report
        _SUPPORT.update(support_report(hx, h=0.5))
    return _SUPPORT


def test_h13_support_volume_budget():
    if _gpu_only("support volume"):
        return
    r = _support_report()
    legacy = 40600.0   # the H-shaped spine flange, full-width rib and 50 mm feet, measured at h = 0.5
    _assert(r["support"] < 0.75 * legacy, "support volume at least 25% under the old design",
            f"{r['support']:.0f} mm³ (old {legacy:.0f})")
    _assert(r["support"] > 0.0, "support volume is measured (the reference shell is inside the housing)",
            f"{r['support']:.0f} mm³")


MOUNT_BUDGET = 34830.0   # measured 31,661 mm³ at h = 0.5, plus 10%


def test_h13b_mount_volume_budget():
    # Measured at 5fbac63 (h = 0.5): housing total 125,670 mm³.
    if _gpu_only("mount volume"):
        return
    r = _support_report()
    _assert(r["mount"] > 0.0, "mount volume is measured (the plate is in the reference shell)",
            f"{r['mount']:.0f} mm³")
    _assert(r["mount"] < MOUNT_BUDGET, "mounting plate within its volume budget",
            f"{r['mount']:.0f} mm³ (budget {MOUNT_BUDGET:.0f})")
    _assert(r["housing_total"] < 1.10 * 125670.0, "housing total within 10% of its measured volume",
            f"{r['housing_total']:.0f} mm³")


def test_h14_mounting_frame():
    mid = P.base_top - 0.5 * P.flange_t
    bed = P.base_top - P.flange_t
    for sx in (1, -1):
        for sz in (1, -1):
            # A solid beam along each bolt line, boss to plenum centre line,
            # and a gusset rising from the boss's inner edge into the keel.
            beam = _line((sx * P.bolt_x, mid, sz * (P.bolt_z - P.bolt_r - 0.6)), (sx * P.bolt_x, mid, 0.0), 200)
            _assert(sample(beam)[:, _HOUSING].max() < 0,
                    f"bolt ({sx * P.bolt_x:+.0f}, {sz * P.bolt_z:+.1f}): beam to its foot")
            z_g = sz * (P.bolt_z - P.boss_r - 1.0)
            web = _line((sx * P.bolt_x, P.base_top + P.boss_h + 0.5, z_g),
                        (sx * P.bolt_x, P.base_top + P.boss_h + 6.0, sz * (P.bolt_z - P.boss_r - 8.0)), 50)
            _assert(sample(web)[:, _HOUSING].max() < 0,
                    f"bolt ({sx * P.bolt_x:+.0f}, {sz * P.bolt_z:+.1f}): gusset rises from the boss")
    # The feet stand on the plate under each plenum.
    for sx in (1, -1):
        _assert(sample([(sx * P.xp, P.base_top + 0.3, 0.0)])[0, _HOUSING] < 0,
                f"foot at x={sx * P.xp:+.0f} stands on the plate")
    # A lightening window each side of the rib, open through the plate.
    for sz in (1, -1):
        hole = _line((0.0, bed - 0.5, sz * 0.5 * P.plate_hz), (0.0, P.base_top + 0.5, sz * 0.5 * P.plate_hz), 40)
        _assert(sample(hole)[:, _HOUSING].min() > 0, f"window at z={sz * 0.5 * P.plate_hz:+.0f} open through the plate")
    # The rim is solid all round.
    rim = [(sx * x, mid, sz * (P.plate_hz - 3.0)) for x in np.linspace(0, P.plate_hx - P.plate_round, 20)
           for sx in (1, -1) for sz in (1, -1)]
    rim += [(sx * (P.plate_hx - 3.0), mid, sz * z) for z in np.linspace(0, P.plate_hz - P.plate_round, 20)
            for sx in (1, -1) for sz in (1, -1)]
    _assert(sample(rim)[:, _HOUSING].max() < 0, "plate rim solid all round")


def closed_cells(g, lo, h, min_voxels=3):
    """Pockets of space in the voxel grid `g` (1 = space) that don't reach
    the grid's boundary (outside the part), largest first, as
    (voxels, mm³, local centre). Pockets under `min_voxels` are ignored."""
    from scipy import ndimage
    lab, n = ndimage.label(g, structure=np.ones((3, 3, 3)))
    edge = set()
    for face in (lab[0], lab[-1], lab[:, 0], lab[:, -1], lab[:, :, 0], lab[:, :, -1]):
        edge.update(np.unique(face).tolist())
    sizes = np.bincount(lab.ravel(), minlength=n + 1)
    ids = [c for c in range(1, n + 1) if c not in edge and sizes[c] >= min_voxels]
    ids.sort(key=lambda c: -sizes[c])
    centres = ndimage.center_of_mass(g, lab, ids) if ids else []
    return [(int(sizes[c]), sizes[c] * h ** 3, lo + (np.asarray(m) + 0.5) * h) for c, m in zip(ids, centres)]


def _space_grid(part, housing=HOUSING, wall=WALL):
    """Space (1) / solid (0) voxels at 0.2 mm over the core, its headers
    and every fitting; the housing's outside reaches the box's faces, and
    so does every port's bore. The solid (housing or wall) is grown by
    0.05 mm to close the cosmetic 0.02 mm gap between the wall's edge and
    the housing. Returns (grid, lo, h)."""
    h = 0.2
    lo = np.array([-(part.collar_end + 1.0), -(part.reach + 3.0), -(part.reach + 4.0)])
    hi = np.array([part.collar_end + 1.0, part.boss_end + 1.0, part.reach + 4.0])
    n = np.ceil((hi - lo) / h).astype(int)
    solid = nodes.Union(housing.to_ir(), wall.to_ir())
    return (voxels(solid, lo, n, h, part.y0) >= 0.05).astype(np.uint8), lo, h


def test_h15_no_closed_cells():
    import importlib.util
    if importlib.util.find_spec("scipy") is None:
        print("  SKIP  closed cells (scipy not installed)")
        return
    if _gpu_only("closed cells"):
        return
    g, lo, h = _space_grid(P)

    # Self-check: a 1 mm void sealed inside the solid wall of the inlet's
    # hex nut, between its bore and its flats, must be found.
    planted = g.copy()
    r = P.cold_r + 0.5 * (P.cold_nut_apothem - P.cold_r)
    c = np.round((np.array([P.xp, P.cold_nut_mid, P.cold_z + r]) - lo) / h).astype(int)
    assert g[c[0] - 4:c[0] + 5, c[1] - 4:c[1] + 5, c[2] - 4:c[2] + 5].max() == 0, "planted void isn't in solid"
    planted[c[0] - 2:c[0] + 3, c[1] - 2:c[1] + 3, c[2] - 2:c[2] + 3] = 1
    found = closed_cells(planted, lo, h)
    _assert(any(np.linalg.norm(m - (lo + (c + 0.5) * h)) < 0.5 and v == 125 for v, _, m in found),
            "closed-cell check finds a planted 1 mm void")

    _assert_no_cells(closed_cells(g, lo, h), "no closed cells: every pocket reaches a port (no trapped powder)")

    # H15b: the build-time seal on a second design.
    hot5, _, housing5, wall5 = hx.build_heat_exchanger_objects(cutaway=False, cell_size=5.0)
    g5, lo5, h5 = _space_grid(hot5, housing5, wall5)
    _assert_no_cells(closed_cells(g5, lo5, h5), "5 mm cells: no closed cells (the seal holds on another design)")


def _assert_no_cells(cells, label):
    detail = "; ".join(f"{mm3:.2f} mm³ at local ({m[0]:.1f}, {m[1]:.1f}, {m[2]:.1f})" for _, mm3, m in cells[:6])
    _assert(not cells, label, f"{len(cells)} sealed pocket(s), {sum(mm3 for _, mm3, _ in cells):.1f} mm³: {detail}")


def test_h9_circuits_connected():
    try:
        from scipy import ndimage
    except ImportError:
        print("  SKIP  circuit connectivity (scipy not installed)")
        return
    st = 0.5
    xs = np.arange(-P.hot_pipe_end + 1, P.hot_pipe_end - 1, st)
    ys = np.arange(-27, P.cold_pipe_end - 1, st)
    zs = np.arange(-27, 27, st)
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    o = sample(np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1))
    iy0, iz0 = np.argmin(abs(ys)), np.argmin(abs(zs))

    lab, _ = ndimage.label((o[:, _HOT] < 0).reshape(X.shape))
    a, b = lab[1, iy0, iz0], lab[-2, iy0, iz0]
    _assert(a > 0 and a == b, "hot circuit connects inlet to outlet")
    area = (lab == a).sum(axis=(1, 2)) * st * st
    throat = area[abs(xs) < P.half_len].min()
    port = math.pi * (0.98 * P.hot_r) ** 2
    _assert(throat > 0.75 * port, "hot stream's narrowest core cross-section ≥ 75% of its port's",
            f"{throat:.0f} mm² vs port {port:.0f} mm²")

    lab, _ = ndimage.label((o[:, _COLD] < 0).reshape(X.shape))
    iy = np.argmin(abs(ys - (P.cold_pipe_end - 2)))
    a = lab[np.argmin(abs(xs - P.xp)), iy, np.argmin(abs(zs - P.cold_z))]
    b = lab[np.argmin(abs(xs + P.xp)), iy, np.argmin(abs(zs + P.cold_z))]
    _assert(a > 0 and a == b, "cold circuit connects inlet to outlet")


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("Gyroid heat exchanger geometry tests")
    print("=" * 60)

    test_h0_custom_sdf_parts()
    test_h1_cold_axis_continuous()
    test_h1b_cold_boss_within_barrel()
    test_h2_cold_bore_wall_lines()
    test_h3_hot_axis_continuous()
    test_h4_no_overlaps()
    test_h5_header_cold_all_round()
    test_h6_bolt_holes()
    test_h7_flat_on_bed()
    test_h8_parts_inside_their_bounds()
    test_h9_circuits_connected()
    test_h10_continuous_across_mirror_plane()
    test_h11_header_self_supporting()
    test_h12_prints_as_it_stands()
    test_h13_support_volume_budget()
    test_h14_mounting_frame()
    test_h15_no_closed_cells()

    print()
    if _failures:
        print(f"FAILED  {len(_failures)} test(s):")
        for f in _failures:
            print(f"  - {f}")
        sys.exit(1)
    else:
        print("All heat exchanger geometry tests passed.")
        sys.exit(0)
