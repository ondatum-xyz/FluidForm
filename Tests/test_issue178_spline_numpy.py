#!/usr/bin/env python3
"""
test_issue178_spline_numpy.py — Issue #178 regression: Spline construction
in NumPy builds the tube it describes.

Background
----------
`Spline.__init__` built its Catmull-Rom spine, radii, tangents,
parallel-transport frames and BVH with Python-scope ti.Vector arithmetic and
wrote its fields one element at a time. An 80-point spline at
subdivisions=40 (~3,200 spine points) took ~22 s to construct. #178 ported
the maths to NumPy float64.

This suite used to compare against a frozen copy of the pre-#178 Taichi
construction; with Taichi gone (0.4.0) it checks each case against brute
force instead: the spine is a chain through the control points, the frames
are orthonormal and perpendicular to the spine with no flips, every segment
sits in exactly one BVH leaf whose box (and its ancestors') contains it, the
grid box contains the tube, the baked ``sdf_field`` equals the minimum over
*every* segment of the tapered-capsule distance at each cell centre, and
``evaluate()`` matches that brute-force tube to within the grid's
interpolation error. A `Sweep` (which reuses Spline's construction with
adaptive=True) is checked the same way, minus the bake (its own).

The bakes (``fluidform.segment_bake``) are checked on both backends -- the
WGSL compute pass when there is a GPU, and the NumPy fallback always: the
Spline cases, ``LineSegments`` (random segments, some zero-length, odd and
tiny grids) and ``Sweep`` (sphere and box cross-sections) each against the
brute-force minimum over every segment at every cell centre, and the NumPy
bake alone on two dense inputs (a jittered 3-D wireframe, a chain of
segments much shorter than a cell).

Usage
-----
    python Tests/test_issue178_spline_numpy.py
    python -m pytest Tests/test_issue178_spline_numpy.py -v
"""

import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from fluidform import primitives, segment_bake
from fluidform.primitives import Box, LineSegments, Sphere, Spline, Sweep, _capsule_dist
from fluidform.vec import as_vec

PASS = "\033[32mPASS\033[0m"
FAIL = "\033[31mFAIL\033[0m"

_failures: list[str] = []

GRID_RES = 24
N_SAMPLES = 4096


def _assert(cond: bool, name: str, detail: str = "") -> None:
    if cond:
        print(f"  {PASS}  {name}")
    else:
        msg = f"{name}: {detail}" if detail else name
        print(f"  {FAIL}  {msg}")
        _failures.append(msg)


def _brute_tube(obj, pts):
    """Min over every segment of the tapered-capsule distance (float64)."""
    a = obj.seg_a.astype(np.float64)
    b = obj.seg_b.astype(np.float64)
    ra = obj.seg_r_a.astype(np.float64)
    rb = obj.seg_r_b.astype(np.float64)
    out = np.full(len(pts), np.inf)
    for c0 in range(0, len(pts), 2048):
        p = pts[c0:c0 + 2048, None, :]                       # (m, 1, 3)
        ba = b - a                                           # (s, 3)
        bb = np.einsum("ij,ij->i", ba, ba)
        pa = p - a
        h = np.clip(np.einsum("mij,ij->mi", pa, ba) / np.where(bb > 0, bb, 1.0), 0.0, 1.0)
        h = np.where(bb > 0, h, 0.0)
        d = np.linalg.norm(pa - ba * h[..., None], axis=2) - (ra * (1 - h) + rb * h)
        out[c0:c0 + 2048] = d.min(axis=1)
    return out


def _check_construction(obj, closed, ctrl=None, subdivisions=None):
    """Spine chain, frames, BVH and grid box of a Spline/Sweep."""
    n = obj.num_segments
    _assert(n >= 1 and len(obj.seg_a) == n == len(obj.seg_b) == len(obj.seg_r_a) == len(obj.seg_r_b),
            "segment arrays sized num_segments", f"{n}")
    _assert(np.array_equal(obj.seg_b[:-1], obj.seg_a[1:]) and np.array_equal(obj.seg_r_b[:-1], obj.seg_r_a[1:]),
            "segments form one chain (end of each = start of the next)")
    if closed:
        _assert(np.allclose(obj.seg_b[-1], obj.seg_a[0]), "closed: the chain returns to its start")
    if ctrl is not None and subdivisions is not None:
        knots = np.vstack([obj.seg_a, obj.seg_b[-1:]])[::subdivisions].astype(np.float64)
        want = np.asarray(ctrl, np.float64)
        k = min(len(knots), len(want))
        _assert(np.abs(knots[:k] - want[:k]).max() < 1e-5,
                "uniform spine passes through every control point",
                f"max diff {np.abs(knots[:k] - want[:k]).max():.2e}")

    # Frames: unit, orthogonal to each other and to the spine's tangent (the
    # central difference at each interior spine point), and transported
    # without flips (consecutive normals agree in sign).
    spine = np.vstack([obj.seg_a, obj.seg_b[-1:]]).astype(np.float64)
    nrm, bnr = obj.seg_n_a.astype(np.float64)[1:], obj.seg_b_a.astype(np.float64)[1:]
    tan = spine[2:] - spine[:-2]
    ln = np.linalg.norm(tan, axis=1)
    good = np.all(np.isfinite(nrm), axis=1) & np.all(np.isfinite(bnr), axis=1) & (ln > 1e-6)
    _assert(good.any() or len(spine) < 3, "finite frames along the spine")
    if good.any():
        nn, bb, tt = nrm[good], bnr[good], tan[good] / ln[good, None]
        _assert(np.abs(np.linalg.norm(nn, axis=1) - 1).max() < 1e-5
                and np.abs(np.linalg.norm(bb, axis=1) - 1).max() < 1e-5, "frames are unit length")
        _assert(np.abs(np.einsum("ij,ij->i", nn, bb)).max() < 1e-5, "normal is perpendicular to binormal")
        dev = max(np.abs(np.einsum("ij,ij->i", nn, tt)).max(), np.abs(np.einsum("ij,ij->i", bb, tt)).max())
        _assert(dev < 1e-4, "frames are perpendicular to the spine tangent", f"max |dot| {dev:.2e}")
        if len(nn) > 1:
            _assert(np.einsum("ij,ij->i", nn[:-1], nn[1:]).min() > 0.0, "no frame flips along the spine")

    # BVH: every segment in exactly one leaf; boxes contain their segments.
    leaves = obj.bvh_seg[obj.bvh_seg >= 0]
    _assert(sorted(leaves.tolist()) == list(range(n)), "every segment is in exactly one BVH leaf")
    lo = np.minimum(obj.seg_a, obj.seg_b)
    hi = np.maximum(obj.seg_a, obj.seg_b)
    ok = True

    def walk(i):
        nonlocal ok
        if obj.bvh_seg[i] >= 0:
            s = obj.bvh_seg[i]
            ok &= bool(np.all(obj.bvh_min[i] <= lo[s] + 1e-6) and np.all(obj.bvh_max[i] >= hi[s] - 1e-6))
            return lo[s], hi[s]
        boxes = [walk(c) for c in (obj.bvh_left[i], obj.bvh_right[i]) if c >= 0]
        mn = np.min([bx[0] for bx in boxes], axis=0)
        mx = np.max([bx[1] for bx in boxes], axis=0)
        ok &= bool(np.all(obj.bvh_min[i] <= mn + 1e-6) and np.all(obj.bvh_max[i] >= mx - 1e-6))
        return mn, mx
    walk(0)
    _assert(ok, "each BVH box contains its subtree's segments")

    r = float(max(obj.seg_r_a.max(), obj.seg_r_b.max()))
    gmin, gmax = np.asarray(obj.grid_min), np.asarray(obj.grid_max)
    _assert(np.all(gmin <= lo.min(axis=0) - r) and np.all(gmax >= hi.max(axis=0) + r),
            "grid box contains the whole tube")
    _assert(np.allclose(np.asarray(obj.grid_size), gmax - gmin)
            and np.allclose(np.asarray(obj.inv_grid_size) * (gmax - gmin), 1.0),
            "grid_size / inv_grid_size agree with the box")


def _check_field(obj):
    res = obj.grid_res
    gmin = np.asarray(obj.grid_min, np.float64)
    gsize = np.asarray(obj.grid_size, np.float64)
    centres = _cell_centres(obj)
    want = _brute_tube(obj, centres).reshape(res, res, res)
    d = float(np.abs(obj.sdf_field.astype(np.float64) - want).max())
    _assert(obj.sdf_field.shape == (res, res, res) and d <= 1e-4,
            "baked sdf_field = brute-force min over every segment at the cell centres", f"max diff {d}")

    # evaluate() inside the grid: the brute-force tube up to trilinear error
    # near the surface. The field the renderer marches is clamped (a step
    # bound) further out, so there it only has to stay a lower bound.
    rng = np.random.default_rng(178)
    pts = gmin + (0.05 + 0.9 * rng.random((N_SAMPLES, 3))) * gsize
    got = np.asarray(obj.evaluate(pts), np.float64)
    want = _brute_tube(obj, pts)
    cell = float(np.linalg.norm(gsize / res))
    band = np.abs(want) < 0.5
    err = np.abs(got - want)[band]
    _assert(np.all(np.isfinite(got)) and band.sum() > 50 and err.max() <= cell,
            f"evaluate() matches the brute-force tube near the surface ({band.sum()} of {N_SAMPLES} points)",
            f"max diff {err.max() if err.size else float('nan'):.4f} vs cell diagonal {cell:.4f}")
    _assert(np.all(got <= want + cell), "and is a lower bound everywhere",
            f"max excess {np.max(got - want):.4f}")
    _assert(np.all(got[want < -cell] < 0) and np.all(got[want > cell] > 0),
            "inside/outside agree away from the surface")


def _wave(n, closed_loop=False):
    if closed_loop:
        return [[3.0 * math.cos(2 * math.pi * i / n), 3.0 * math.sin(2 * math.pi * i / n),
                 0.5 * math.sin(4 * math.pi * i / n)] for i in range(n)]
    return [[math.cos(i * 0.3) * 5.0, math.sin(i * 0.2) * 3.0, i * 0.1] for i in range(n)]


CASES = [
    ("open uniform, constant radius, 6 pts",
     dict(points=_wave(6), radius=0.3, subdivisions=12)),
    ("open uniform, per-point radii, 40 pts",
     dict(points=_wave(40), radii=[0.1 + 0.01 * i for i in range(40)], subdivisions=10)),
    ("open uniform, 2 points",
     dict(points=[[0.0, 0.0, 0.0], [1.0, 2.0, 0.5]], radius=0.2, subdivisions=8)),
    ("closed=True uniform, 8 pts",
     dict(points=_wave(8, True), radius=0.25, closed=True, subdivisions=10)),
    ("auto-closing uniform, per-point radii incl. duplicate end",
     dict(points=_wave(10, True) + [_wave(10, True)[0]],
          radii=[0.2 + 0.02 * i for i in range(10)] + [0.2], subdivisions=6)),
    ("open adaptive, 12 pts",
     dict(points=_wave(12), radius=0.3, adaptive=True, tolerance=0.01)),
    ("closed adaptive, per-point radii",
     dict(points=_wave(9, True), radii=[0.2 + 0.05 * (i % 3) for i in range(9)],
          closed=True, adaptive=True, tolerance=0.02)),
    ("open adaptive, 2 points",
     dict(points=[[0.0, 0.0, 0.0], [0.0, 0.0, 3.0]], radius=0.2, adaptive=True)),
    ("degenerate: collinear along +y (frame 'up' fallback)",
     dict(points=[[0.0, float(i), 0.0] for i in range(5)], radius=0.2, subdivisions=5)),
    ("degenerate: collinear, adaptive",
     dict(points=[[float(i), float(i), 0.0] for i in range(4)], radius=0.2, adaptive=True)),
    ("degenerate: repeated interior point",
     dict(points=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 1.0, 0.0]],
          radius=0.2, subdivisions=6)),
]


def _backends():
    """The bake backends to check: NumPy always, WGSL when there is a GPU."""
    from fluidform.ir import wgsl_run
    return ["numpy"] + (["wgsl"] if wgsl_run.available() else [])


def _cell_centres(obj):
    res = obj.grid_res
    gmin = np.asarray(obj.grid_min, np.float64)
    gsize = np.asarray(obj.grid_size, np.float64)
    ax = [gmin[k] + (np.arange(res) + 0.5) / res * gsize[k] for k in range(3)]
    return np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)


def test_spline_cases():
    for backend in _backends():
        segment_bake.BACKEND = backend
        try:
            _spline_cases(backend)
        finally:
            segment_bake.BACKEND = "auto"


def _spline_cases(backend):
    for label, kw in CASES:
        kw = dict(kw, grid_res=GRID_RES)
        print(f"\n[{label}] ({backend} bake)")
        with np.errstate(all="ignore"):
            obj = Spline(**kw)
        closed = bool(kw.get("closed")) or (
            len(kw["points"]) > 2 and np.linalg.norm(np.subtract(kw["points"][0], kw["points"][-1])) < 1e-4)
        uniform = not kw.get("adaptive", False)
        ctrl = kw["points"][:-1] if closed and not kw.get("closed") else kw["points"]
        with np.errstate(all="ignore"):
            _check_construction(obj, closed, ctrl if uniform else None,
                                kw.get("subdivisions", 40) if uniform else None)
            _check_field(obj)


def test_sweep_construction():
    # Sweep's construction is Spline.__init__ with radius=max_r*max(radii)
    # and adaptive=True; only its bake differs.
    print("\n[Sweep construction]")
    path = _wave(10)
    sw = Sweep(path, Sphere(center=as_vec([0.0, 0.0, 0.0]), radius=0.3), radii=[1.0 + 0.1 * i for i in range(10)],
               grid_res=GRID_RES)
    ref = Spline(path, radius=sw.radius, radii=[1.0 + 0.1 * i for i in range(10)],
                 adaptive=True, tolerance=0.05, grid_res=GRID_RES)
    with np.errstate(all="ignore"):
        _check_construction(sw, False)
    _assert(ref.num_segments == sw.num_segments, "same segments as the equivalent adaptive Spline")
    for f in ("seg_a", "seg_b", "seg_r_a", "seg_r_b", "seg_n_a", "seg_b_a", "bvh_min", "bvh_max"):
        _assert(np.array_equal(getattr(ref, f), getattr(sw, f)), f"{f} matches the Spline's")
    _assert(np.allclose(np.asarray(ref.grid_min), np.asarray(sw.grid_min)), "grid_min matches the Spline's")


def test_line_segments_bake():
    rng = np.random.default_rng(1780)
    for backend in _backends():
        segment_bake.BACKEND = backend
        try:
            print(f"\n[LineSegments bake] ({backend})")
            worst = 0.0
            for trial in range(12):
                n = int(rng.integers(1, 40))
                res = [1, 2, 5, 13, 24][trial % 5]
                v = rng.uniform(-3.0, 3.0, (2 * n, 3))
                if trial % 4 == 0:
                    v[1::2] = v[0::2]                     # zero-length segments
                t = float(rng.uniform(0.01, 0.5))
                obj = LineSegments(v, np.arange(2 * n).reshape(-1, 2), thickness=t, grid_res=res)
                a, b = obj.seg_a.astype(np.float64), obj.seg_b.astype(np.float64)
                d = _capsule_dist(a, b, np.full(n, t), np.full(n, t))
                p = _cell_centres(obj)
                want = np.min([d(p, np.full(len(p), s)) for s in range(n)], axis=0)
                worst = max(worst, float(np.abs(obj.sdf_field.reshape(-1) - want).max()))
            _assert(worst <= 1e-4, "sdf_field = brute-force min over every tube (12 random sets, grids 1-24)",
                    f"max diff {worst}")
        finally:
            segment_bake.BACKEND = "auto"


def test_dense_numpy_bake():
    # The NumPy bake on the inputs 0.4.1 sped it up for: a dense wireframe
    # (segments a few cells long, many near every cell, a far field round
    # it) and a chain of segments much shorter than a cell, each against the
    # brute-force minimum over every segment.
    print("\n[dense inputs, NumPy bake]")
    rng = np.random.default_rng(4178)
    k = np.arange(9) * 0.7
    X, Y, Z = np.meshgrid(k, k, k, indexing="ij")
    v = np.stack([X, Y, Z], -1).reshape(-1, 3) + rng.normal(0, 0.05, (729, 3))
    idx = np.arange(729).reshape(9, 9, 9)
    pairs = np.concatenate([np.stack([idx[:-1].ravel(), idx[1:].ravel()], 1),
                            np.stack([idx[:, :-1].ravel(), idx[:, 1:].ravel()], 1),
                            np.stack([idx[:, :, :-1].ravel(), idx[:, :, 1:].ravel()], 1)])
    t = np.linspace(0, 6 * math.pi, 1500)
    chain = np.stack([np.cos(t), 0.05 * t, np.sin(t)], 1)
    cases = [("wireframe, 1944 segments, 32^3", v, pairs, 0.08, 32),
             ("chain of 1499 tiny segments, 28^3", chain, np.stack([np.arange(1499), np.arange(1, 1500)], 1),
              0.1, 28)]
    segment_bake.BACKEND = "numpy"
    try:
        for label, verts, ind, thick, res in cases:
            obj = LineSegments(verts, ind, thickness=thick, grid_res=res)
            a, b = obj.seg_a.astype(np.float64), obj.seg_b.astype(np.float64)
            n = len(a)
            d = _capsule_dist(a, b, np.full(n, thick), np.full(n, thick))
            p = _cell_centres(obj)
            want = np.full(len(p), np.inf)
            for s0 in range(0, n, 64):
                for s in range(s0, min(n, s0 + 64)):
                    want = np.minimum(want, d(p, np.full(len(p), s)))
            diff = float(np.abs(obj.sdf_field.reshape(-1).astype(np.float64) - want).max())
            _assert(diff <= 1e-5, f"{label}: sdf_field = brute-force min", f"max diff {diff}")
    finally:
        segment_bake.BACKEND = "auto"


def test_sweep_bake():
    # The swept distance is Sweep.bake_sdf's own per-segment function; grab it
    # from the bake call and take the minimum over every segment by brute force.
    path = _wave(8)
    shapes = [("sphere", Sphere(center=as_vec([0.0, 0.0, 0.0]), radius=0.3)),
              ("box", Box(center=as_vec([0.0, 0.0, 0.0]), bounds=as_vec([0.3, 0.15, 0.2])))]
    for backend in _backends():
        segment_bake.BACKEND = backend
        try:
            for name, prim in shapes:
                print(f"\n[Sweep bake, {name} section] ({backend})")
                seen = {}
                real = primitives._bake_segments

                def spy(*args):
                    seen["dist"] = args[5]
                    return real(*args)
                with np.errstate(all="ignore"):
                    sw = Sweep(path, prim, radii=[1.0 + 0.1 * i for i in range(8)], grid_res=GRID_RES)
                    primitives._bake_segments = spy
                    try:
                        sw.bake_sdf()
                    finally:
                        primitives._bake_segments = real
                    p = _cell_centres(sw)
                    ds = np.array([seen["dist"](p, np.full(len(p), s)) for s in range(sw.num_segments)])
                    want = np.min(np.where(np.isnan(ds), np.inf, ds), axis=0)
                d = float(np.abs(sw.sdf_field.reshape(-1).astype(np.float64) - want).max())
                _assert(d <= 1e-4, "sdf_field = brute-force min of the swept section over every segment",
                        f"max diff {d}")
        finally:
            segment_bake.BACKEND = "auto"


def main() -> int:
    test_spline_cases()
    test_sweep_construction()
    test_line_segments_bake()
    test_dense_numpy_bake()
    test_sweep_bake()

    print()
    if _failures:
        print(f"FAILED: {len(_failures)} test(s) failed:")
        for f in _failures:
            print(f"  - {f}")
        return 1
    print("All tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
