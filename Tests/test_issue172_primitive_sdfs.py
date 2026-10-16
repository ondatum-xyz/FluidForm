#!/usr/bin/env python3
"""
test_issue172_primitive_sdfs.py — Issue #172 regression: Pyramid, Pipe and
Octahedron are exact SDFs of their documented shapes, on both the
primitive's own SDF() and the GPU dispatch (evaluate_single_sdf).

Background
----------
test_primitive_dispatch_parity listed these three as KNOWN mismatches:
- Pyramid.SDF was a plane-intersection bound with a base 2*base_size
  across. The dispatch (what renders) was the exact SDF at base_size across.
- Pipe's dispatch treated `radius` as the OUTER radius. Pipe.SDF,
  aabb_hint, the wiki and the examples all treat it as the mean
  (mid-wall) radius.
- Octahedron.SDF had a `return` inside a non-static `if`, so it did not
  compile.

Parity alone can't say which side is right, so this compares both paths
with brute-force ground truth: the distance to the pyramid's and
octahedron's faces as triangles, and the 2D annulus x slab for the Pipe.
Each shape is checked at 4,000 points spread inside, near and far from
the surface.

Usage
-----
    python Tests/test_issue172_primitive_sdfs.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import taichi as ti

ti.init(arch=ti.cpu, offline_cache=False)

from fluidform.primitives import Octahedron, Pipe, Pyramid
from fluidform.scene_renderer import Scene

PASS = "\033[32mPASS\033[0m"
FAIL = "\033[31mFAIL\033[0m"

_failures: list[str] = []
TOL = 2e-4
N = 4000


def _assert(cond: bool, name: str, detail: str = "") -> None:
    if cond:
        print(f"  {PASS}  {name}")
    else:
        msg = f"{name}: {detail}" if detail else name
        print(f"  {FAIL}  {msg}")
        _failures.append(msg)


# ── brute-force ground truth ───────────────────────────────────────────────

def _point_triangle_dist(p, a, b, c):
    """Unsigned distance from points p (N,3) to triangle abc (Ericson)."""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = ap @ ab, ap @ ac
    bp = p - b
    d3, d4 = bp @ ab, bp @ ac
    cp = p - c
    d5, d6 = cp @ ab, cp @ ac
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2
    with np.errstate(divide="ignore", invalid="ignore"):
        denom = 1.0 / (va + vb + vc)
        v = vb * denom
        w = vc * denom
        closest = a + ab * v[:, None] + ac * w[:, None]           # interior
        # edges / vertices
        m = (d1 <= 0) & (d2 <= 0); closest[m] = a
        m = (d3 >= 0) & (d4 <= d3); closest[m] = b
        m = (d6 >= 0) & (d5 <= d6); closest[m] = c
        m = (vc <= 0) & (d1 >= 0) & (d3 <= 0)
        closest[m] = a + ab * (d1 / (d1 - d3))[m, None]
        m = (vb <= 0) & (d2 >= 0) & (d6 <= 0)
        closest[m] = a + ac * (d2 / (d2 - d6))[m, None]
        m = (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0)
        closest[m] = b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)))[m, None]
    return np.linalg.norm(p - closest, axis=1)


def _convex_sdf(p, verts, tris):
    """Exact SDF of a convex polytope given outward-wound triangles."""
    d = np.min([_point_triangle_dist(p, verts[i], verts[j], verts[k]) for i, j, k in tris], axis=0)
    centroid = verts.mean(axis=0)
    inside = np.ones(len(p), bool)
    for i, j, k in tris:
        n = np.cross(verts[j] - verts[i], verts[k] - verts[i])
        if n @ (centroid - verts[i]) > 0:
            n = -n
        with np.errstate(all="ignore"):
            inside &= (p - verts[i]) @ n <= 0
    return np.where(inside, -d, d)


def pyramid_truth(p, h, base):
    hb, y0, y1 = base * 0.5, -h * 0.5, h * 0.5
    v = np.array([[-hb, y0, -hb], [hb, y0, -hb], [hb, y0, hb], [-hb, y0, hb], [0, y1, 0]])
    tris = [(0, 1, 2), (0, 2, 3), (0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)]
    return _convex_sdf(p, v, tris)


def octahedron_truth(p, s):
    v = np.array([[s, 0, 0], [-s, 0, 0], [0, s, 0], [0, -s, 0], [0, 0, s], [0, 0, -s]], float)
    tris = [(a, b, c) for a in (0, 1) for b in (2, 3) for c in (4, 5)]
    return _convex_sdf(p, v, tris)


def pipe_truth(p, h, r, t):
    radial = np.hypot(p[:, 0], p[:, 2])
    dr = np.abs(radial - r) - t * 0.5
    dy = np.abs(p[:, 1]) - h * 0.5
    return np.minimum(np.maximum(dr, dy), 0.0) + np.hypot(np.maximum(dr, 0), np.maximum(dy, 0))


# ── the two implementations ────────────────────────────────────────────────

CASES = [
    ("Pyramid(height=4, base_size=2)", Pyramid(height=4.0, base_size=2.0),
     lambda p: pyramid_truth(p, 4.0, 2.0), 4.0),
    ("Pyramid(height=8, base_size=4)", Pyramid(height=8.0, base_size=4.0),
     lambda p: pyramid_truth(p, 8.0, 4.0), 6.0),
    ("Pipe(height=6, radius=2, thickness=0.5)", Pipe(height=6.0, radius=2.0, thickness=0.5),
     lambda p: pipe_truth(p, 6.0, 2.0, 0.5), 5.0),
    ("Octahedron(size=2)", Octahedron(center=ti.Vector([0.0, 0.0, 0.0]), size=2.0),
     lambda p: octahedron_truth(p, 2.0), 4.0),
]
SCENE = Scene(name="issue172", res=(16, 16), objects=[c[1] for c in CASES], headless=True)
SCENE.sync_objects_to_gpu()


@ti.kernel
def _dispatch(s: ti.template(), idx: ti.i32, pts: ti.types.ndarray(dtype=ti.math.vec3, ndim=1),
              out: ti.types.ndarray(dtype=ti.f32, ndim=1)):
    for i in pts:
        out[i] = s.evaluate_single_sdf(idx, pts[i], 0.0)


def _own(obj, pts):
    @ti.kernel
    def k(a: ti.types.ndarray(dtype=ti.math.vec3, ndim=1), b: ti.types.ndarray(dtype=ti.f32, ndim=1)):
        for i in a:
            b[i] = obj.SDF(a[i])

    out = np.zeros(len(pts), np.float32)
    k(pts, out)
    return out


def test_exact():
    # macOS Accelerate's matmul raises spurious FP warnings on finite
    # inputs (see #184); the ground truth below is checked, not trusted.
    np.seterr(all="ignore")
    rng = np.random.default_rng(172)
    for idx, (label, obj, truth, extent) in enumerate(CASES):
        print(f"\n[{label}]")
        pts = rng.uniform(-extent, extent, (N, 3)).astype(np.float32)
        want = truth(pts.astype(np.float64))
        disp = np.zeros(N, np.float32)
        _dispatch(SCENE, idx, pts, disp)
        own = _own(obj, pts)
        for path, got in (("SDF()", own), ("dispatch", disp)):
            err = np.abs(got - want)
            k = int(err.argmax())
            _assert(err.max() < TOL, f"{path} is exact",
                    f"max |err| {err.max():.5f} at {np.round(pts[k], 3)} (got {got[k]:.4f}, true {want[k]:.4f})")
        lo, hi = obj.aabb_hint()
        inside = want <= 0
        tight = np.all(pts[inside] >= np.array(lo) - 1e-6) and np.all(pts[inside] <= np.array(hi) + 1e-6)
        _assert(tight, "aabb_hint contains every inside point")


def main() -> int:
    test_exact()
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
