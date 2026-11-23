#!/usr/bin/env python3
"""
test_issue177_leaf_boxes.py — Issue #177 regression: a local-frame
grid-backed object's scene box is its own box placed by center/orientation,
not a rotation-safe cube.

Background
----------
Scene._object_world_aabb gave every grid-backed object with a `center`
(Polyhedron, RevolutionSolid, evolving sections, the fractal manifold) a
cube of half-size |(max - min) / 2| about its centre, whatever its
orientation: up to 5x the volume of the real box (a 101 mm tall evolving
section got a 125 mm cube). That box is the object's leaf in `scene_aabb`,
which sizes the scene grid, the slice range, mesh exports and the
voxelizer. (The WGSL renderer's BVH already used the IR's 8-corner bounds.)
It is now the local box's 8 corners rotated and translated: the exact box
when unrotated.

Checks
------
1  Unrotated: the leaf box is the local box plus the centre
2  Rotated: the leaf box is the 8 rotated corners' box, smaller than the cube
3  The leaf box contains the IR's proven bounds (or, where those are looser,
   every sampled point inside the solid)

Usage
-----
    python Tests/test_issue177_leaf_boxes.py
"""

import math
import os
import sys
import types

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "Examples", "Basic"))

import numpy as np

from fluidform import primitives as P
from fluidform.ir import analysis, numpy_eval
from fluidform.scene_renderer import Scene

PASS = "\033[32mPASS\033[0m"
FAIL = "\033[31mFAIL\033[0m"

_failures: list[str] = []
Q45 = (0.0, math.sin(math.pi / 8), 0.0, math.cos(math.pi / 8))       # 45 deg about y
QX30 = (math.sin(math.pi / 12), 0.0, 0.0, math.cos(math.pi / 12))     # 30 deg about x


def _assert(cond: bool, name: str, detail: str = "") -> None:
    if cond:
        print(f"  {PASS}  {name}")
    else:
        msg = f"{name}: {detail}" if detail else name
        print(f"  {FAIL}  {msg}")
        _failures.append(msg)


def _leaf(obj):
    """Scene._object_leaf_aabb without building a Scene (no build volume)."""
    fake = types.SimpleNamespace(build_volume=None)
    fake._unbounded_fallback_aabb_np = types.MethodType(Scene._unbounded_fallback_aabb_np, fake)
    fake._object_world_aabb = types.MethodType(Scene._object_world_aabb, fake)
    return Scene._object_leaf_aabb(fake, obj)


def _local_box(obj):
    lo = getattr(obj, "grid_min", None)
    hi = getattr(obj, "grid_max", None)
    if lo is None:
        lo, hi = obj.bounds_min, obj.bounds_max
    return np.asarray([float(v) for v in lo]), np.asarray([float(v) for v in hi])


def _rotate(q, v):
    q = np.asarray(q, float)
    uv = np.cross(q[:3], v)
    return v + 2.0 * (q[3] * uv + np.cross(q[:3], uv))


def _objects():
    import example_evolving_section as ev
    import example_fractal_manifold as fm
    tet = [(0, 0, 0), (20, 0, 0), (0, 10, 0), (0, 0, 5)]
    prof = [(10.0, -20.0), (12.0, 0.0), (10.0, 20.0)]
    objs = {
        "Polyhedron": P.Polyhedron(tet, center=(5, 1, -2)),
        "Polyhedron, 45 deg about y": P.Polyhedron(tet, center=(5, 1, -2), orientation=Q45),
        "RevolutionSolid": P.RevolutionSolid(prof, center=(3, 0, 0)),
        "RevolutionSolid, 30 deg about x": P.RevolutionSolid(prof, center=(3, 0, 0), orientation=QX30),
        "FractalManifold": fm.build_manifold(),
    }
    for i, o in enumerate(ev.build_objects(ev.build_section())):
        objs[f"{type(o).__name__} {i}"] = o
    return objs


def test_boxes():
    rng = np.random.default_rng(177)
    for name, obj in _objects().items():
        lo, hi, unb = _leaf(obj)
        llo, lhi = _local_box(obj)
        c = np.asarray([float(v) for v in obj.center])
        q = np.asarray([float(v) for v in obj.orientation])
        corners = np.array([[(llo, lhi)[b >> i & 1][i] for i in range(3)] for b in range(8)])
        world = np.array([_rotate(q, k) for k in corners]) + c
        _assert(not unb and np.allclose(lo, world.min(0)) and np.allclose(hi, world.max(0)),
                f"{name}: leaf box = the local box's 8 placed corners", f"{lo} {hi}")
        if np.allclose(q, (0, 0, 0, 1)):
            _assert(np.allclose(lo, c + llo) and np.allclose(hi, c + lhi), f"{name}: unrotated, the exact box")
        cube = 2.0 * np.linalg.norm((lhi - llo) / 2.0)
        _assert(np.prod(hi - lo) < cube ** 3, f"{name}: smaller than the old cube "
                f"({np.prod(hi - lo):.4g} vs {cube ** 3:.4g} mm^3)")
        tree = obj.to_ir()
        b = analysis.finite_bounds(tree)
        if b is not None and (lo <= np.asarray(b[0]) + 1e-6).all() and (hi >= np.asarray(b[1]) - 1e-6).all():
            _assert(True, f"{name}: contains the IR's proven bounds")
            continue
        # the IR bound is looser (a smooth-min allowance, say): no solid point may be outside the leaf box
        span = (np.asarray(b[0]), np.asarray(b[1])) if b is not None else (lo - 5.0, hi + 5.0)
        pts = rng.uniform(span[0] - 1.0, span[1] + 1.0, (2_000_000, 3))
        out = ~(((pts >= lo) & (pts <= hi)).all(axis=1))
        with np.errstate(all="ignore"):
            d = numpy_eval.evaluate(tree, pts[out])
        _assert(float(d.min()) > 0.0, f"{name}: no solid outside the leaf box "
                f"({out.sum()} samples, min distance {d.min():.3f})")


def main() -> int:
    test_boxes()
    if _failures:
        print(f"\n{len(_failures)} failure(s)")
        return 1
    print("\nall passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
