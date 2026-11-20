#!/usr/bin/env python3
"""
test_example_mesh_lattice_mould.py — the imported-mesh lattice and mould example
==============================================================================
Examples/Advanced/example_mesh_lattice_mould.py, on NumPy or WGSL (no Taichi):

M1  Every part is a CustomSDF reading the bunny as an input: no Native part,
    and its NumPy and WGSL forms agree
M2  Every part's SDF is positive outside the bounds it reports
M3  The lattice part: a solid skin just under the bunny's surface, nothing
    outside it, an open Gyroid inside, the powder holes open through the
    base, and the cut-away quarter empty
M4  The mould: the bunny's cavity is open in both halves, the block is solid
    round it, the drag ends at the parting plane and the cope starts there,
    the keys stand proud on the drag into sockets in the cope, and the sprue
    and vents run from the cavity out through the top

Run:
    python Tests/run_tests.py example_mesh_lattice_mould
    python Tests/test_example_mesh_lattice_mould.py
"""

import os
import sys

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "Examples", "Advanced"))
os.chdir(ROOT)   # the example reads its STL by a repo-relative path

import numpy as np

import example_mesh_lattice_mould as E
from fluidform.custom_sdf import CustomSDF
from fluidform.ir import nodes

PASS = "\033[32mPASS\033[0m"
FAIL = "\033[31mFAIL\033[0m"
_failures = 0


def _assert(cond, label, detail=""):
    global _failures
    if cond:
        print(f"  {PASS} {label}")
    else:
        _failures += 1
        print(f"  {FAIL} {label}  {detail}")


def _backend():
    try:
        from fluidform.ir import wgsl_run
        return "wgsl" if wgsl_run.available() else "numpy"
    except Exception:
        return "numpy"


BACKEND = _backend()
OBJS, G = E.build_objects(cutaway=True, grid_res=96)
LAT, DRAG, COPE = OBJS
BUNNY = LAT.bunny


def sdf(obj, pts):
    """The part's signed distance at world points, on the GPU (WGSL) or, without wgpu, NumPy."""
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
    return np.asarray(obj.evaluate(pts, backend=BACKEND), dtype=np.float64)


def _box(o):
    lo, hi = (np.array(v, float) for v in o.sdf_bounds())
    c = np.array([o.ox, o.oy, 0.0])
    return lo + c, hi + c


def _surface_points(n, depth, rng):
    """World-frame points (in the bunny's own frame) at signed distance about `depth` from its surface."""
    P = rng.uniform(G.lo - 3, G.hi + 3, size=(400000, 3))
    d = BUNNY.evaluate(P)
    return P[np.abs(d - depth) < 0.15][:n]


def test_custom_and_bounds():
    print("\nM1/M2  CustomSDF parts with the bunny as input, NumPy = WGSL, bounds")
    rng = np.random.default_rng(7)
    for o in OBJS:
        tree = o.to_ir()
        cust = [x for x in nodes.walk(tree) if isinstance(x, nodes.Custom)]
        _assert(isinstance(o, CustomSDF) and not any(isinstance(x, nodes.Native) for x in nodes.walk(tree))
                and len(cust) == 1 and len(cust[0].inputs) == 1,
                f"{o.name}: a CustomSDF with the bunny as its input, no Native part")
        lo, hi = _box(o)
        ext = hi - lo
        pts = rng.uniform(lo - 0.2 * ext, hi + 0.2 * ext, size=(30000, 3))
        near = rng.uniform(lo, hi, size=(200000, 3))
        dn = o.evaluate(near, backend="numpy")
        pts = np.vstack([pts, near[np.argsort(np.abs(dn))[:30000]]])
        if BACKEND == "wgsl":
            a = o.evaluate(pts, backend="numpy")
            w = np.asarray(o.evaluate(pts, backend="wgsl"), float)
            # the bunny is a trilinear grid: f32 interpolation adds ~1e-4 mm
            err = float(np.max(np.abs(a - w) / (2e-4 + 1e-5 * np.abs(a))))
            _assert(err < 1.0, f"{o.name}: NumPy and WGSL agree", f"{err:.2f} of the tolerance")
        out = pts[np.any((pts < lo - 0.01) | (pts > hi + 0.01), axis=1)]
        d = sdf(o, out)
        _assert(np.all(d > 0.0), f"{o.name}: positive outside its bounds", f"min {d.min():.4f}")


def test_lattice():
    print("\nM3  The lattice part")
    rng = np.random.default_rng(3)
    shift = np.array([LAT.ox, LAT.oy, 0.0])
    def keep(P):
        """Away from the cut-away quarter and the powder holes."""
        ok = np.minimum(P[:, 0], P[:, 2]) < -1.0
        for hx, hz in G.powder_holes:
            ok &= (np.hypot(P[:, 0] - hx, P[:, 2] - hz) > 4.0) | (P[:, 1] > G.skin + 8.0)
        return P[ok]
    skin = keep(_surface_points(3000, -0.5 * G.skin, rng))
    outside = keep(_surface_points(3000, 1.0, rng))
    d = sdf(LAT, skin + shift)
    _assert(np.all(d < 0.0), "the skin is solid just under the surface", f"{np.mean(d >= 0):.3%} open")
    d = sdf(LAT, outside + shift)
    _assert(np.all(d > 0.0), "nothing outside the bunny", f"{np.mean(d <= 0):.3%} solid")
    deep = keep(_surface_points(3000, -10.0, rng))
    d = sdf(LAT, deep + shift)
    _assert(0.15 < np.mean(d < 0.0) < 0.85, "an open Gyroid deep inside (part solid, part empty)",
            f"{np.mean(d < 0):.2f} solid")
    holes = np.array([(hx, G.skin * 0.5 + G.lo[1], hz) for hx, hz in G.powder_holes])
    holes = holes[np.minimum(holes[:, 0], holes[:, 2]) < 0]
    d = sdf(LAT, holes + shift)
    _assert(np.all(d > 0.0), "the powder holes are open through the base skin", f"min {d.min():+.3f}")
    q = _surface_points(4000, -0.5 * G.skin, rng)
    q = q[(q[:, 0] > 2.0) & (q[:, 2] > 2.0)]
    d = sdf(LAT, q + shift)
    _assert(len(q) > 20 and np.all(d > 0.0), "the +X/+Z quarter is cut away", f"{len(q)} points, min {d.min():+.3f}")


def test_mould():
    print("\nM4  The mould")
    rng = np.random.default_rng(5)
    inside = _surface_points(4000, -2.0, rng)
    lower, upper = inside[inside[:, 1] < G.part_y - 1], inside[inside[:, 1] > G.part_y + 1]
    upper = upper[upper[:, 2] < G.sprue[2] - 1]                        # the cope's section removes z > sprue
    sd = np.array([DRAG.ox, DRAG.oy, 0.0])
    sc = np.array([COPE.ox, COPE.oy, 0.0])
    d = sdf(DRAG, lower + sd)
    _assert(np.all(d > 0.0), "the bunny's cavity is open in the drag", f"min {d.min():+.3f}")
    d = sdf(COPE, upper + sc)
    _assert(np.all(d > 0.0), "and in the cope", f"min {d.min():+.3f}")
    shell = _surface_points(4000, 3.0, rng)
    # solid block round the cavity, away from the channels and the keys
    clear = np.ones(len(shell), bool)
    for cx, cz, _, r in DRAG.channels:
        clear &= np.hypot(shell[:, 0] - cx, shell[:, 2] - cz) > max(r, G.cup_r) + 2
    shell = shell[clear]
    lo_s, hi_s = shell[shell[:, 1] < G.part_y - 1], shell[shell[:, 1] > G.part_y + 1]
    hi_s = hi_s[hi_s[:, 2] < G.sprue[2] - 1]
    d1, d2 = sdf(DRAG, lo_s + sd), sdf(COPE, hi_s + sc)
    _assert(np.all(d1 < 0.0) and np.all(d2 < 0.0), "the block is solid round the cavity",
            f"drag {np.mean(d1 >= 0):.2%}, cope {np.mean(d2 >= 0):.2%} open")
    cx, cz = 0.5 * (G.b_lo[0] + G.b_hi[0]), G.b_lo[2] + 2.0                  # near the front face, clear of the bunny
    p = np.array([(cx, G.part_y - 1.0, cz), (cx, G.part_y + 1.0, cz)])
    dd, dc = sdf(DRAG, p + sd), sdf(COPE, p + sc)
    _assert(dd[0] < 0 and dd[1] > 0 and dc[0] > 0 and dc[1] < 0,
            "the drag ends at the parting plane and the cope starts there", f"drag {dd}, cope {dc}")
    k = np.array([(kx, G.part_y + 0.5 * G.key_r, kz) for kx, kz in G.keys])
    dd, dc = sdf(DRAG, k + sd), sdf(COPE, k + sc)
    _assert(np.all(dd < 0) and np.all(dc > 0), "the keys stand proud on the drag into sockets in the cope",
            f"drag {dd.max():+.3f}, cope {dc.min():+.3f}")
    for i, (cx, cz, y0, r) in enumerate(COPE.channels):
        ys = np.linspace(max(y0, G.part_y + 1.0), G.b_hi[1] - 0.5, 12)
        pts = np.column_stack([np.full_like(ys, cx), ys, np.full_like(ys, cz)])
        pts = pts[pts[:, 2] < G.sprue[2] - 0.5] if i else pts - np.array([0.0, 0.0, 0.5])
        d = sdf(COPE, pts + sc)
        _assert(np.all(d > 0.0), f"{'the sprue' if i == 0 else f'vent {i}'} runs open out through the top",
                f"min {d.min():+.3f}")


if __name__ == "__main__":
    test_custom_and_bounds()
    test_lattice()
    test_mould()
    print(f"\n{'All passed' if _failures == 0 else f'{_failures} failure(s)'}")
    sys.exit(1 if _failures else 0)
