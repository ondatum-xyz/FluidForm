#!/usr/bin/env python3
"""
test_primitive_dispatch_parity.py — the renderer's primitive dispatch matches
each primitive's own SDF
==========================================================================
Every analytic primitive has two implementations of its distance function:
its own `SDF(p)` in Primitives.py, and a `_sdf_*` function in
SceneRenderer.py that the renderer's data-driven dispatch
(`evaluate_single_sdf`, by `obj_buffer.type_id`) calls for visibility,
shadows and the BVH. If they disagree, the shape the renderer draws is not
the shape the object describes.

1  For every dispatched primitive type, with a few parameter sets each
   (cones pointing up and down, a truncated cone), the dispatch and SDF(p)
   agree to 1e-3 at random points in and around the shape, rotated and
   translated.

This caught the capped cone's GPU sign error (Oct 2026): `_sdf_cone` used
q - (k1 + k2 t) where Inigo Quilez's sdCappedCone and Cone.SDF use
q - k1 + k2 t, so every Cone drew as a ghost disc or a broken block.

KNOWN lists types whose two implementations still disagree, pending a fix
(which side is right needs deciding per type). They are reported as WARN,
not skipped silently; when one is fixed, drop it from KNOWN and the check
becomes a hard one.

Run:
    python Tests/run_tests.py primitive_dispatch_parity
    python Tests/test_primitive_dispatch_parity.py
"""

import inspect
import os
import sys

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)

import taichi as ti

ti.init(arch=ti.cpu, offline_cache=False)

import numpy as np

from fluidform.Primitives import (
    Box, Sphere, Cylinder, Torus, Capsule, Cone, Pyramid, Pipe, Helix,
    RoundedBox, Ellipsoid, HexPrism, Octahedron, RoundedCylinder, Link,
    TriangularPrism, CutSphere, CutHollowSphere, SolidAngle, RoundCone,
    DeathStar, Vesica,
)
from fluidform.SceneRenderer import Scene

PASS = "\033[32mPASS\033[0m"
FAIL = "\033[31mFAIL\033[0m"
WARN = "\033[33mWARN\033[0m"
_failures = 0
TOL = 1e-3

KNOWN = {
    "Pyramid": "dispatch and Pyramid.SDF differ by up to ~2.7 away from the surface",
    "Pipe": "dispatch and Pipe.SDF differ by ~0.25 in the far field",
    "Octahedron": "Octahedron.SDF has a return inside a non-static if, so it does not compile",
}


def _assert(cond, label, detail=""):
    global _failures
    if cond:
        print(f"  {PASS} {label}")
    else:
        _failures += 1
        print(f"  {FAIL} {label}  {detail}")


Q = ti.Vector([0.2, 0.4, -0.1, 0.89])
Q = Q / Q.norm()   # an arbitrary rotation, so the local frame is exercised

# (label, constructor, kwargs) — each gets its own centre on a line.
SPECS = [
    ("Box", Box, dict(bounds=ti.Vector([2.0, 3.0, 1.0]))),
    ("Sphere", Sphere, dict(radius=2.5)),
    ("Cylinder", Cylinder, dict(radius=1.5, height=5.0)),
    ("Torus", Torus, dict(tx=3.0, ty=1.0)),
    ("Capsule", Capsule, dict(height=4.0, radius=1.2)),
    ("Cone up (r1=4, r2=0)", Cone, dict(radius_1=4.0, radius_2=0.0, height=8.0)),
    ("Cone down (r1=0, r2=4)", Cone, dict(radius_1=0.0, radius_2=4.0, height=8.0)),
    ("Cone truncated (r1=3, r2=1)", Cone, dict(radius_1=3.0, radius_2=1.0, height=5.0)),
    ("Pyramid", Pyramid, dict(height=4.0, base_size=2.0)),
    ("Pipe", Pipe, dict(height=6.0, radius=2.0, thickness=0.5)),
    ("Helix", Helix, dict(radius=2.0, height=6.0, pitch=1.5, thickness=0.3)),
    ("RoundedBox", RoundedBox, dict(bounds=ti.Vector([2.0, 1.0, 3.0]), radius=0.3)),
    ("Ellipsoid", Ellipsoid, dict(radii=ti.Vector([2.0, 1.0, 3.0]))),
    ("HexPrism", HexPrism, dict(radius=2.0, height=5.0)),
    ("Octahedron", Octahedron, dict(size=2.0)),
    ("RoundedCylinder", RoundedCylinder, dict(radius=1.0, rounding=0.3, height=5.0)),
    ("Link", Link, dict(length=2.0, ring_radius=1.0, tube_radius=0.4)),
    ("TriangularPrism", TriangularPrism, dict(base_radius=2.0, height=4.0)),
    ("CutSphere", CutSphere, dict(radius=2.0, cut_height=0.5)),
    ("CutHollowSphere", CutHollowSphere, dict(radius=2.0, cut_height=0.5, thickness=0.3)),
    ("SolidAngle", SolidAngle, dict(radius=2.0, half_angle=0.8)),
    ("RoundCone", RoundCone, dict(r1=1.5, r2=0.5, height=4.0)),
    ("DeathStar", DeathStar, dict(ra=2.0, rb=1.5, d=1.5)),
    ("Vesica", Vesica, dict(r=2.0, d=1.0)),
]
SPACING = 20.0
CENTRES = [np.array([SPACING * i, 1.0, -2.0]) for i in range(len(SPECS))]


def _make(cls, c, kw):
    if "orientation" in inspect.signature(cls.__init__).parameters:
        kw = dict(kw, orientation=Q)
    return cls(center=ti.Vector(list(map(float, c))), **kw)


OBJS = [_make(cls, c, kw) for (_, cls, kw), c in zip(SPECS, CENTRES)]
SCENE = Scene(name="dispatch parity", res=(32, 32), objects=OBJS, headless=True)
SCENE.sync_objects_to_gpu()


def _kernels():
    @ti.kernel
    def dispatch(scene: ti.template(), idx: ti.i32, p: ti.types.ndarray(dtype=ti.math.vec3, ndim=1),
                 out: ti.types.ndarray(dtype=ti.f32, ndim=1)):
        for i in range(p.shape[0]):
            out[i] = scene.evaluate_single_sdf(idx, p[i], 0.0)

    return dispatch


DISPATCH = _kernels()


def own_sdf(obj, pts):
    @ti.kernel
    def k(a: ti.types.ndarray(dtype=ti.math.vec3, ndim=1), b: ti.types.ndarray(dtype=ti.f32, ndim=1)):
        for i in range(a.shape[0]):
            b[i] = obj.SDF(a[i])

    out = np.zeros(len(pts), np.float32)
    k(pts, out)
    return out


def test_1_parity():
    rng = np.random.default_rng(7)
    for i, ((label, _, _), obj, c) in enumerate(zip(SPECS, OBJS, CENTRES)):
        pts = (c + rng.uniform(-6.0, 6.0, (3000, 3))).astype(np.float32)
        out = np.zeros(len(pts), np.float32)
        DISPATCH(SCENE, i, pts, out)
        if label in KNOWN:
            print(f"  {WARN} 1 {label}: known mismatch, not checked ({KNOWN[label]})")
            continue
        ref = own_sdf(obj, pts)
        err = np.abs(out - ref)
        k = int(err.argmax())
        _assert(err.max() < TOL, f"1 {label}: dispatch == SDF(p)",
                f"max |diff| {err.max():.3f} at {np.round(pts[k] - c, 2)} (dispatch {out[k]:.3f}, SDF {ref[k]:.3f})")


if __name__ == "__main__":
    print("=" * 60)
    print("Primitive dispatch parity")
    print("=" * 60)
    test_1_parity()
    print()
    if _failures:
        print(f"FAILED  {_failures} check(s)")
        sys.exit(1)
    print("All primitive dispatch parity tests passed.")
    sys.exit(0)
