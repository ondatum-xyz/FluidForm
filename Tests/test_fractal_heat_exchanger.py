#!/usr/bin/env python3
"""
test_fractal_heat_exchanger.py — FractalManifold SDF and the fractal HX example
===============================================================================
FractalManifold (fluidform/FractalManifold.py)

F1  Murray's law holds at every split: r_parent**n == sum(r_child**n)
F2  2**K tubes on a uniform grid at the reported pitch, and every
    inlet-to-tube path has the same length
F3  The folded SDF (O(levels)) equals a brute-force union of every capsule
    (O(branches)) with blending off: mirrored, unmirrored, 3 and 7 levels
F4  Blended, it stays within the blend band of the exact SDF, and stays
    1-Lipschitz (safe to sphere-trace)
F5  The example's laminar estimate: K = 1 matches a hand Hagen–Poiseuille
    sum, and Murray's exponent 3 gives the lowest ΔP of any exponent at the
    same channel volume
F6  The SDF is positive everywhere outside the reported bounds
F7  min_clearance is the tube-to-tube gap on the default tree, and bad
    parameters raise

Example (Examples/Advanced/example_fractal_heat_exchanger.py), built uncut:

E1  Hot fluid, cold fluid, wall and housing never overlap, and inside the
    housing's cavity every point belongs to one of hot, wall or cold
E2  Every channel's centreline, through the whole tree, is hot fluid,
    sealed from the cold fluid and the housing by the wall
E3  Along each cold port's axis, from its end into the cavity, it's open
    cold fluid clear of the housing; between neighbouring tubes too
E4  Nothing is below the bed (y = 0) and the base plate sits flat on it
E5  The housing prints as it stands: every downward-facing surface above
    the bed is at least 45° from horizontal (less 2° for sampling)
E6  Every part's SDF is positive outside the bounds it reports (else the
    BVH culls it)
E7  A tree too dense for its walls is rejected

Run:
    python Tests/run_tests.py fractal_heat_exchanger
    python Tests/test_fractal_heat_exchanger.py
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

from fluidform.FractalManifold import FractalManifold, FractalTreeSpec
import example_fractal_heat_exchanger as fhx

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


def _eval_sdf(objs, pts) -> np.ndarray:
    """SDFs of `objs` at world points, shape (n, len(objs)). One kernel per
    object set, compiled once."""
    pts = np.ascontiguousarray(np.asarray(pts, np.float32).reshape(-1, 3))
    out = np.zeros((len(pts), len(objs)), np.float32)
    key = tuple(id(o) for o in objs)
    if key not in _KERNELS:
        @ti.kernel
        def run(p: ti.types.ndarray(dtype=ti.math.vec3, ndim=1),
                o: ti.types.ndarray(dtype=ti.f32, ndim=2)):
            for i in range(p.shape[0]):
                for j in ti.static(range(len(objs))):
                    o[i, j] = objs[j].SDF(p[i])

        _KERNELS[key] = (run, objs)  # keep objs alive so ids stay unique
    _KERNELS[key][0](pts, out)
    return out


def _brute(spec: FractalTreeSpec, P: np.ndarray) -> np.ndarray:
    """Union of every capsule, then the flat end faces, in float64."""
    d = np.full(len(P), np.inf)
    for s in spec.segments():
        a, b, r = s["a"], s["b"], s["r"]
        ab = b - a
        h = np.clip(np.einsum("ij,j->i", P - a, ab) / ab.dot(ab), 0.0, 1.0)
        d = np.minimum(d, np.linalg.norm(P - a - h[:, None] * ab, axis=1) - r)
    d = np.maximum(d, np.abs(P[:, 1]) - spec.end_y)
    if not spec.mirror:
        d = np.maximum(d, -P[:, 1])
    return d


def _box_samples(lo, hi, n, pad=0.0, seed=0):
    lo, hi = np.asarray(lo) - pad, np.asarray(hi) + pad
    return lo + (hi - lo) * np.random.default_rng(seed).random((n, 3))


# ---------------------------------------------------------------------------
# FractalManifold
# ---------------------------------------------------------------------------

def test_f1_murray():
    for n in (3.0, 2.0, 7.0 / 3.0):
        s = FractalTreeSpec(murray_exponent=n)
        chain = [s.stem_radius] + s.radii
        err = max(abs(p ** n - 2.0 * c ** n) / p ** n for p, c in zip(chain, chain[1:]))
        _assert(err < 1e-12, f"F1 Murray's law at every split (n = {n:.3g})", f"rel err {err:.2e}")


def test_f2_grid_and_paths():
    s = FractalTreeSpec()
    tubes = s.tube_positions()
    _assert(len(tubes) == 64 and len(np.unique(tubes.round(6), axis=0)) == 64,
            "F2 64 distinct tubes")
    px, pz = s.tube_pitch
    xs, zs = np.unique(tubes[:, 0].round(6)), np.unique(tubes[:, 1].round(6))
    _assert(len(xs) == 8 and len(zs) == 8 and np.allclose(np.diff(xs), px)
            and np.allclose(np.diff(zs), pz), "F2 tubes on a uniform 8 x 8 grid at the reported pitch",
            f"x {np.diff(xs)}, z {np.diff(zs)}")
    _assert(abs(2 * xs.max() - s.width) < 1e-9, "F2 tube grid spans `width` along X")

    # Path length to each leaf, walking the segment list from the root.
    segs = s.segments(collector=False)
    by_start = {}
    for g in segs:
        by_start.setdefault(tuple(g["a"].round(9)), []).append(g)
    lengths = []

    def walk(node, acc):
        kids = [g for g in by_start.get(tuple(node.round(9)), []) if g["level"] >= 0]
        if not kids:
            lengths.append(acc)
        for g in kids:
            if g["level"] == s.levels:
                lengths.append(acc)
            else:
                walk(g["b"], acc + np.linalg.norm(g["b"] - g["a"]))

    walk(np.array([0.0, s.root_y, 0.0]), 0.0)
    lengths = np.array(lengths)
    _assert(len(lengths) == 64 and np.ptp(lengths) < 1e-9,
            "F2 every inlet-to-tube path has the same length", f"spread {np.ptp(lengths):.2e}")


def test_f3_fold_exact():
    for kw in (dict(), dict(levels=3), dict(mirror=False), dict(levels=7, branch_angle_deg=60.0)):
        m = FractalManifold(blend=0.0, **kw)
        P = _box_samples(*m.spec.bounds(), 30000, pad=4.0, seed=1)
        # Also hug the channels, where the fold matters most.
        segs = m.spec.segments()
        rng = np.random.default_rng(2)
        idx = rng.integers(len(segs), size=20000)
        t = rng.random(20000)[:, None]
        near = np.array([segs[i]["a"] for i in idx]) * (1 - t) + np.array([segs[i]["b"] for i in idx]) * t
        near += rng.normal(scale=1.5, size=near.shape)
        P = np.vstack([P, near])
        got = _eval_sdf([m], P)[:, 0]
        err = np.abs(got - _brute(m.spec, P)).max()
        _assert(err < 1e-3, f"F3 folded SDF == brute-force union {kw or '(default)'}",
                f"max |err| {err:.2e} mm over {len(P)} points")


def test_f4_blended_bounded_and_lipschitz():
    m = FractalManifold()  # blend 0.6
    exact = FractalManifold(blend=0.0)
    P = _box_samples(*m.spec.bounds(), 40000, seed=3)
    d = _eval_sdf([m, exact], P)
    band = m.spec.blend * m.spec.stem_radius
    dev = np.abs(d[:, 0] - d[:, 1]).max()
    _assert(dev <= band, "F4 blended SDF within blend * r_stem of the exact one",
            f"max dev {dev:.3f} > {band:.3f}")
    rng = np.random.default_rng(4)
    A = P[:20000]
    B = A + rng.normal(size=A.shape) * 0.5
    dA, dB = _eval_sdf([m], A)[:, 0], _eval_sdf([m], B)[:, 0]
    ratio = (np.abs(dA - dB) / np.linalg.norm(A - B, axis=1)).max()
    _assert(ratio <= 1.01, "F4 blended SDF is 1-Lipschitz", f"max slope {ratio:.3f}")


def test_f5_hydraulics():
    # K = 1, mirrored: stem x2, level 0 x2 (two branches, half flow each), tubes.
    s = FractalTreeSpec(levels=1, inlet_diameter=10.0, width=40.0, tube_length=30.0, inlet_length=15.0)
    mu, Q = 1.002e-3, 1.0 / 60000.0

    def R(L, r):
        return 8 * mu * (L * 1e-3) / (math.pi * (r * 1e-3) ** 4)

    br = math.hypot(s.lengths[0], s.drops[0])
    hand = 2 * R(15.0, 5.0) * Q + 2 * R(br, s.radii[0]) * Q / 2 + R(30.0, s.radii[0]) * Q / 2
    got = fhx.laminar_estimate(s, 1.0)["dp_pa"]
    _assert(abs(got - hand) / hand < 1e-9, "F5 K = 1 ΔP matches a hand Hagen–Poiseuille sum",
            f"{got} vs {hand}")

    base = FractalTreeSpec()
    h3, v3 = fhx.laminar_estimate(base), base.channel_volume()
    _assert(h3["dp_pa"] < h3["dp_uniform_pa"], "F5 Murray tree beats a uniform-radius tree of equal volume")
    worse = []
    for n in (2.0, 2.5, 2.8, 3.2, 3.5, 4.0):
        trial = FractalTreeSpec(murray_exponent=n)
        # Scale every radius (via the inlet) to the n = 3 tree's channel volume.
        k = math.sqrt(v3 / trial.channel_volume())
        trial = FractalTreeSpec(murray_exponent=n, inlet_diameter=base.inlet_diameter * k)
        assert abs(trial.channel_volume() / v3 - 1) < 1e-9
        worse.append(fhx.laminar_estimate(trial)["dp_pa"] > h3["dp_pa"])
    _assert(all(worse), "F5 exponent 3 has the lowest ΔP at equal channel volume", str(worse))


def test_f6_outside_bounds():
    m = FractalManifold(center=ti.Vector([3.0, 50.0, -2.0]))
    lo, hi = np.array(m.bounds_min), np.array(m.bounds_max)
    c = np.array([3.0, 50.0, -2.0])
    P = _box_samples(lo + c, hi + c, 60000, pad=15.0, seed=5)
    outside = np.any((P < lo + c) | (P > hi + c), axis=1)
    d = _eval_sdf([m], P[outside])[:, 0]
    _assert(d.min() > 0.0, "F6 SDF positive outside the reported bounds", f"min {d.min():.3f}")


def test_f7_clearance_and_validation():
    s = FractalTreeSpec()
    gap = s.tube_pitch[1] - 2 * s.tube_radius
    _assert(abs(s.min_clearance() - gap) < 0.05,
            "F7 default clearance is the tube-to-tube gap", f"{s.min_clearance():.3f} vs {gap:.3f}")
    bad = 0
    for kw in (dict(levels=0), dict(branch_angle_deg=90.0), dict(width=-1.0), dict(murray_exponent=0.0)):
        try:
            FractalTreeSpec(**kw)
        except ValueError:
            bad += 1
    _assert(bad == 4, "F7 invalid parameters raise ValueError")
    try:
        FractalManifold(spec=s, levels=4)
        _assert(False, "F7 spec= and spec keywords together raise")
    except TypeError:
        _assert(True, "F7 spec= and spec keywords together raise")


# ---------------------------------------------------------------------------
# The example exchanger (uncut)
# ---------------------------------------------------------------------------

OBJS, GEO = fhx.build_fractal_hx_objects(cutaway=False)
HOT, COLD, HOUSING, WALL = OBJS
CENTER = np.array([0.0, GEO.end_y, 0.0])


def sample(local) -> np.ndarray:
    """(hot, cold, housing, wall) at points in the exchanger's local frame."""
    return _eval_sdf(OBJS, np.asarray(local) + CENTER)


def _cavity_np(P):
    d_rect = fhx._rect_np(P[:, 0], P[:, 2], GEO.hx, GEO.hz, GEO.corner_r)
    d_roof = fhx._roof_np(P[:, 0], P[:, 1], P[:, 2], GEO.hx, GEO.hz, GEO.shoulder_y,
                          GEO.roof_c / GEO.roof_s, GEO.roof_s)
    return np.maximum(d_rect, d_roof)


def test_e1_partition():
    lo, hi = HOUSING.bounds_min, HOUSING.bounds_max
    P = _box_samples(lo, hi, 150000, seed=6)
    # Denser near the tree, where the parts meet.
    segs = GEO.tree.segments()
    rng = np.random.default_rng(7)
    idx = rng.integers(len(segs), size=100000)
    t = rng.random(100000)[:, None]
    near = np.array([segs[i]["a"] for i in idx]) * (1 - t) + np.array([segs[i]["b"] for i in idx]) * t
    near += rng.normal(scale=2.0, size=near.shape)
    P = np.vstack([P, near])
    o = sample(P)
    tol = 0.05
    inside = (o < -tol).sum(axis=1)
    _assert(inside.max() <= 1, "E1 hot, cold, housing and wall never overlap",
            f"{(inside > 1).sum()} points inside two parts")
    # Every cavity point (clear of the shoulder fillet) is hot, wall or cold.
    cav = _cavity_np(P) < -GEO.shoulder_k / 6.0 - tol
    gaps = (o[cav][:, [0, 1, 3]].min(axis=1) > tol).sum()
    _assert(gaps == 0, "E1 no voids in the cavity (each point hot, wall or cold)", f"{gaps} voids")


def test_e2_hot_sealed():
    pts, rads = [], []
    t = np.linspace(0.0, 1.0, 12)[:, None]
    for s in GEO.tree.segments():
        a, b = s["a"], s["b"]
        p = a * (1 - t) + b * t
        p = p[np.abs(p[:, 1]) < GEO.end_y - 0.5]
        pts.append(p)
        rads.append(np.full(len(p), s["r"]))
    P, R = np.vstack(pts), np.concatenate(rads)
    o = sample(P)
    # Clear by half a radius, or by the distance to the flat end faces.
    margin = np.minimum(0.5 * R, GEO.end_y - np.abs(P[:, 1])) - 1e-3
    _assert(np.all(o[:, 0] < -margin), "E2 every channel centreline is hot fluid",
            f"worst hot SDF + margin {(o[:, 0] + margin).max():.3f}")
    _assert(np.all(o[:, 1] > margin) and np.all(o[:, 2] > margin) and np.all(o[:, 3] > 0.0),
            "E2 centrelines clear of the cold fluid, housing and wall",
            f"min cold {(o[:, 1] - margin).min():.3f}, housing {(o[:, 2] - margin).min():.3f}, "
            f"wall {o[:, 3].min():.3f}")
    # Through the ends of both fittings: hot at the face, housing round it.
    for y in (GEO.end_y - 0.2, -GEO.end_y + 0.2):
        o = sample([[0.0, y, 0.0], [GEO.tree.stem_radius + 1.0, y, 0.0]])
        _assert(o[0, 0] < 0 and o[1, 2] < 0, f"E2 hot port open at y = {y:+.1f}, housing round it")


def test_e3_cold_open():
    s, c = GEO.roof_s, GEO.roof_c
    for side in (1.0, -1.0):
        along = np.linspace(-4.0, GEO.cold_len - 0.3, 400)
        P = np.stack([side * (GEO.cold_mouth_x + along * c), -side * GEO.cold_mouth_y + along * s,
                      np.zeros_like(along)], axis=1)
        o = sample(P)
        name = "inlet (+X, low)" if side > 0 else "outlet (-X, high)"
        _assert(np.all(o[:, 1] < 0) and np.all(o[:, 2] > 0) and np.all(o[:, 0] > 0),
                f"E3 cold {name} open from its end into the cavity",
                f"cold max {o[:, 1].max():.3f}, housing min {o[:, 2].min():.3f}")
    tubes = GEO.tree.tube_positions()
    px, pz = GEO.tree.tube_pitch
    mids = tubes[:8] + np.array([0.0, pz / 2.0])
    P = np.column_stack([mids[:, 0], np.zeros(len(mids)), mids[:, 1]])
    _assert(np.all(sample(P)[:, 1] < 0), "E3 cold fluid between neighbouring tubes")


def test_e4_bed():
    rng = np.random.default_rng(8)
    lo, hi = np.array(HOUSING.bounds_min), np.array(HOUSING.bounds_max)
    xz = lo[[0, 2]] + (hi - lo)[[0, 2]] * rng.random((20000, 2))
    below = np.column_stack([xz[:, 0], np.full(len(xz), -GEO.end_y - 0.3), xz[:, 1]])
    _assert(sample(below).min() > 0, "E4 nothing below the bed")
    # Plate underside: solid on the bed across its footprint, except the
    # outlet bore and bolt holes.
    pts = below.copy()
    pts[:, 1] = -GEO.end_y + 0.3
    in_plate = fhx._rect_np(pts[:, 0], pts[:, 2], GEO.plate_hx, GEO.plate_hz, 6.0) < -0.5
    o = sample(pts[in_plate])
    ok = (o[:, 2] < 0) | (o[:, 0] < 0.5)
    r_xz = np.minimum(np.hypot(np.abs(pts[in_plate][:, 0]) - (GEO.plate_hx - 5.0), pts[in_plate][:, 2]),
                      np.hypot(pts[in_plate][:, 0], np.abs(pts[in_plate][:, 2]) - (GEO.plate_hz - 5.0)))
    ok |= r_xz < GEO.bolt_r + 0.3
    _assert(ok.all(), "E4 base plate flat on the bed", f"{(~ok).sum()} holes in the footprint")


def test_e5_housing_self_supporting():
    try:
        from scipy import ndimage
    except ImportError:
        print("  SKIP  E5 layer printability (scipy not installed)")
        return
    # As test_heat_exchanger_geometry's H12: layers h apart, each checked
    # against the layer k below. A voxel is supported if it's within
    # k*h / tan(45°) of solid there, plus a voxel's slack for sampling.
    # This judges edges and islands, not just faces: a hip roof's corner
    # edge overhangs more than either face it joins. The grid starts a
    # fraction of a voxel above the bed.
    h, k = 0.4, 4
    lo = np.array(HOUSING.bounds_min) - 1.0
    hi = np.array(HOUSING.bounds_max) + 1.0
    lo[1] = -GEO.end_y + 0.27 * h
    n = np.ceil((hi - lo) / h).astype(int)
    xs, zs = lo[0] + (np.arange(n[0]) + 0.5) * h, lo[2] + (np.arange(n[2]) + 0.5) * h
    X, Z = np.meshgrid(xs, zs, indexing="ij")
    allow = k * h / math.tan(math.radians(45.0)) + 0.75 * h
    layers, bad = [], []
    for j in range(n[1]):
        y = lo[1] + (j + 0.5) * h
        P = np.column_stack([X.ravel(), np.full(X.size, y), Z.ravel()])
        layers.append(sample(P)[:, 2].reshape(X.shape) < 0.0)
        if j >= k and layers[j].any():
            dist = ndimage.distance_transform_edt(~layers[j - k]) * h
            for i, kk in zip(*np.nonzero(layers[j] & (dist > allow))):
                bad.append((xs[i], y, zs[kk]))
    _assert(not bad, "E5 housing: every layer supported within 45° of the one below",
            f"{len(bad)} unsupported voxels, e.g. local {np.round(bad[:3], 1).tolist()}")


def test_e6_parts_inside_bounds():
    for obj in OBJS:
        lo, hi = np.array(obj.bounds_min) + CENTER, np.array(obj.bounds_max) + CENTER
        P = _box_samples(lo, hi, 60000, pad=10.0, seed=10)
        out = np.any((P < lo) | (P > hi), axis=1)
        d = _eval_sdf([obj], P[out])[:, 0]
        _assert(d.min() > 0, f"E6 {obj.display_name} inside its bounds", f"min {d.min():.3f}")


def test_e7_rejects_dense_tree():
    try:
        fhx.design(levels=7, inlet_diameter=16.0)
        _assert(False, "E7 a tree too dense for its walls raises ValueError")
    except ValueError:
        _assert(True, "E7 a tree too dense for its walls raises ValueError")


if __name__ == "__main__":
    print("=" * 60)
    print("Fractal manifold / fractal heat exchanger tests")
    print("=" * 60)
    test_f1_murray()
    test_f2_grid_and_paths()
    test_f3_fold_exact()
    test_f4_blended_bounded_and_lipschitz()
    test_f5_hydraulics()
    test_f6_outside_bounds()
    test_f7_clearance_and_validation()
    test_e1_partition()
    test_e2_hot_sealed()
    test_e3_cold_open()
    test_e4_bed()
    test_e5_housing_self_supporting()
    test_e6_parts_inside_bounds()
    test_e7_rejects_dense_tree()
    print()
    if _failures:
        print(f"FAILED  {len(_failures)} test(s):")
        for f in _failures:
            print(f"  - {f}")
        sys.exit(1)
    print("All fractal heat exchanger tests passed.")
    sys.exit(0)
