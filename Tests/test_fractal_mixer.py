#!/usr/bin/env python3
"""
test_fractal_mixer.py — the fractal micromixer example
======================================================
Example (Examples/Advanced/example_fractal_mixer.py), built uncut:

M1  Sample, reagent, mixed fluid and body never overlap
M2  The fluids are connected as designed, in 3D: the sample tree and the
    reagent tree each touch the chamber, and the three together are one
    piece; neither tree touches the other except through the chamber
M3  The three ports are open: from each port's end face, straight along
    its axis, it's clear air outside the body, then channel
M4  Sample jets and reagent jets alternate across the chamber (every
    sample jet's nearest neighbour among the 32 jets is a reagent jet)
M5  The mixing estimate is consistent (residence = volume / flow, 1 s of
    diffusion needs ~45 um, it scales with flow). (Equal path lengths are
    FractalManifold's own test, F2.)
M6  Every part's SDF is positive outside the bounds it reports
M7  A single-level tree (a row, not a staggered grid) is refused

Run:
    python Tests/run_tests.py fractal_mixer
    python Tests/test_fractal_mixer.py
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

import example_fractal_mixer as fm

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
    key = tuple(id(o) for o in objs)
    if key not in _KERNELS:
        @ti.kernel
        def run(p: ti.types.ndarray(dtype=ti.math.vec3, ndim=1), o: ti.types.ndarray(dtype=ti.f32, ndim=2)):
            for i in range(p.shape[0]):
                for j in ti.static(range(len(objs))):
                    o[i, j] = objs[j].SDF(p[i])
        _KERNELS[key] = (run, objs)
    _KERNELS[key][0](pts, out)
    return out


OBJS, GEO = fm.build_mixer_objects(cutaway=False)
SAMPLE, REAGENT, MIXED, BODY = OBJS
G = GEO


def _grid(h):
    x0, x1 = G.body_x0 - 1, G.body_x1 + G.collar_len + 1
    y1 = G.top_y + G.collar_len + 1
    z1 = G.body_hz + 1
    xs, ys, zs = np.arange(x0, x1, h), np.arange(-y1, y1, h), np.arange(-z1, z1, h)
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    return xs, ys, zs, np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])


def test_m1_m2_partition_and_connectivity():
    h = 0.4
    xs, ys, zs, P = _grid(h)
    d = np.concatenate([_sdf(OBJS, P[i:i + 400000]) for i in range(0, len(P), 400000)])
    inside = d < 0
    overlap = int((inside.sum(axis=1) > 1).sum())
    # Surfaces are shared by construction; a voxel centre inside two parts
    # by more than a voxel means a real overlap.
    deep = int(((d < -h).sum(axis=1) > 1).sum())
    _assert(deep == 0, "M1 sample, reagent, mixed fluid and body never overlap",
            f"{deep} voxels deep in two parts ({overlap} within a voxel of a shared face)")
    shape = (len(xs), len(ys), len(zs))
    s, r, m = (inside[:, k].reshape(shape) for k in range(3))
    fluid = s | r | m
    lab, n = ndimage.label(fluid)
    _assert(n == 1, "M2 sample + reagent + mixed fluid are one connected piece", f"{n} pieces")
    # Dilate the mixed fluid by a voxel: it must touch both trees.
    grown = ndimage.binary_dilation(m, iterations=2)
    _assert((grown & s).any() and (grown & r).any(), "M2 both trees reach the chamber")
    # Without the chamber the trees are separate pieces.
    apart = ndimage.binary_dilation(m, iterations=2)
    st = s & ~apart
    rt = r & ~apart
    _assert(not (ndimage.binary_dilation(st, iterations=2) & rt).any(), "M2 the trees meet only through the chamber")


def test_m3_ports_open():
    ox, oz = G.offset
    top = G.top_y
    ok = True
    detail = []
    for name, axis_pts, obj in (
        ("sample", [(-ox, top + t, -oz) for t in (0.5, 2.0, 4.0)], SAMPLE),
        ("reagent", [(ox, -top - t, oz) for t in (0.5, 2.0, 4.0)], REAGENT),
        ("outlet", [(G.out_x + t, 0.0, 0.0) for t in (0.5, 2.0, 4.0)], MIXED),
    ):
        d = _sdf([BODY], axis_pts)[:, 0]
        clear = bool((d > 0).all())        # air in the bore, not body
        # And just inside the end face, the channel itself.
        inner = (-ox, top - 0.5, -oz) if name == "sample" else (ox, -top + 0.5, oz) if name == "reagent" else (G.out_x - 0.5, 0, 0)
        dc = _sdf([obj], [inner])[0, 0]
        ok &= clear and dc < 0
        detail.append(f"{name}: bore clear {clear}, channel {dc:+.2f}")
    _assert(ok, "M3 each port is an open bore, then channel", "; ".join(detail))


def test_m4_alternating_jets():
    tree = G.tree
    ox, oz = G.offset
    pts = tree.tube_positions()          # (n, 3) in the tree's frame, y = 0
    a = np.column_stack([pts[:, 0] - ox, pts[:, 1] - oz])
    b = np.column_stack([pts[:, 0] + ox, pts[:, 1] + oz])
    allj = np.vstack([a, b])
    lab = np.array([0] * len(a) + [1] * len(b))
    bad = 0
    for i in range(len(allj)):
        dd = np.linalg.norm(allj - allj[i], axis=1)
        dd[i] = np.inf
        near = np.flatnonzero(dd < dd.min() + 1e-6)
        if (lab[near] == lab[i]).any():
            bad += 1
    _assert(bad == 0, "M4 every jet's nearest neighbours are the other fluid's", f"{bad} of {len(allj)} jets")


def test_m5_paths_and_estimate():
    tree = G.tree
    est = fm.mixing_estimate(G, 1.0)
    vol = 2 * G.hx * 2 * G.hz * G.gap * 1e-9
    q = 2e-6 / 60.0
    _assert(abs(est["t_res_s"] - vol / q) / (vol / q) < 1e-9, "M5 residence time is chamber volume over total flow")
    _assert(abs(est["w_for_1s_um"] - 44.7) < 0.2, "M5 1 s of diffusion needs ~44.7 um (sqrt(2 D t))",
            f"{est['w_for_1s_um']:.1f}")
    # Doubling the flow halves the residence time and doubles the jet speed.
    e2 = fm.mixing_estimate(G, 2.0)
    _assert(abs(e2["t_res_s"] * 2 - est["t_res_s"]) < 1e-9 and abs(e2["v_tube_mm_s"] / est["v_tube_mm_s"] - 2) < 1e-9,
            "M5 the estimate scales with flow")


def test_m6_bounds():
    """Bounds are in each part's local frame (the BVH offsets and rotates
    them): sample a shell of points outside the box in that frame, map them
    to world, and check the SDF is positive."""
    rng = np.random.default_rng(5)
    bad = []
    for o in OBJS:
        lo, hi = (np.array(v) for v in (o.bounds_min, o.bounds_max)) if hasattr(o, "bounds_min") \
            else (np.array(v) for v in o.aabb_hint())
        pts = []
        while len(pts) < 3000:
            p = rng.uniform(lo - 6, hi + 6)
            if np.all(p > lo - 0.2) and np.all(p < hi + 0.2):
                continue
            pts.append(p)
        pts = np.array(pts)
        if isinstance(o, fm.MixerPart):
            world = pts
        else:
            c = np.array([float(o.center[0]), float(o.center[1]), float(o.center[2])])
            flip = float(o.orientation[0]) == 1.0                 # the reagent: 180° about X
            world = pts * np.array([1.0, -1.0, -1.0]) + c if flip else pts + c
        if (_sdf([o], world)[:, 0] < 0).any():
            bad.append(o.name)
    _assert(not bad, "M6 every part's SDF is positive outside its reported bounds", str(bad))


def test_m7_refusals():
    try:
        fm.design(levels=1)
        _assert(False, "M7 a one-level tree is refused")
    except ValueError:
        _assert(True, "M7 a one-level tree is refused")


if __name__ == "__main__":
    print("=" * 60)
    print("Fractal micromixer tests")
    print("=" * 60)
    test_m1_m2_partition_and_connectivity()
    test_m3_ports_open()
    test_m4_alternating_jets()
    test_m5_paths_and_estimate()
    test_m6_bounds()
    test_m7_refusals()
    print()
    if _failures:
        print(f"FAILED  {len(_failures)} test(s):")
        for f in _failures:
            print(f"  - {f}")
        sys.exit(1)
    print("All fractal micromixer tests passed.")
    sys.exit(0)
