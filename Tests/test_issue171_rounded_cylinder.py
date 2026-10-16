#!/usr/bin/env python3
"""
test_issue171_rounded_cylinder.py — Issue #171 regression: RoundedCylinder
is `radius` wide and `height` tall, as documented.

Background
----------
RoundedCylinder used IQ's sdRoundedCylinder verbatim. Its outer radius is
``2*ra`` and its height grows by ``2*rb``, so
``RoundedCylinder(radius=3, rounding=1, height=8)`` was 12 across and 10
tall instead of 6 x 8. The primitive's SDF, the GPU dispatch
(``_sdf_rounded_cylinder``, type_id 20) and ``aabb_hint`` all now use the
documented outer dimensions with the rounding inset.

This probes both SDF paths at known points: side wall, top face, the
rounded corner, the centre and the axis above the top. It also checks
aabb_hint is tight.

Usage
-----
    python Tests/test_issue171_rounded_cylinder.py
"""

import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import taichi as ti

ti.init(arch=ti.cpu, offline_cache=False)

from fluidform.primitives import RoundedCylinder
from fluidform.scene_renderer import Scene

PASS = "\033[32mPASS\033[0m"
FAIL = "\033[31mFAIL\033[0m"

_failures: list[str] = []

R, RB, H = 3.0, 1.0, 8.0     # the issue's example
HH = H * 0.5

# (label, local point, exact distance)
PROBES = [
    ("side wall",                 (R, 0.0, 0.0), 0.0),
    ("side wall, rotated in xz",  (R / math.sqrt(2), 1.0, R / math.sqrt(2)), 0.0),
    ("top face",                  (0.0, HH, 0.0), 0.0),
    ("bottom face",               (0.5, -HH, 0.0), 0.0),
    ("rounded corner (45 deg)",   (R - RB + RB / math.sqrt(2), HH - RB + RB / math.sqrt(2), 0.0), 0.0),
    ("2 outside the side wall",   (R + 2.0, 0.0, 0.0), 2.0),
    ("on axis, 1.5 above top",    (0.0, HH + 1.5, 0.0), 1.5),
    ("centre (inside)",           (0.0, 0.0, 0.0), -R),
    ("outside the corner",        (R - RB + 2.0, HH - RB + 2.0, 0.0), math.sqrt(8.0) - RB),
    # The old SDF's surface: 2*radius out on the side wall.
    ("old side wall at 2*radius", (2.0 * R, 0.0, 0.0), R),
]


def _assert(cond: bool, name: str, detail: str = "") -> None:
    if cond:
        print(f"  {PASS}  {name}")
    else:
        msg = f"{name}: {detail}" if detail else name
        print(f"  {FAIL}  {msg}")
        _failures.append(msg)


@ti.kernel
def _probe_prim(obj: ti.template(), pts: ti.types.ndarray(dtype=ti.math.vec3, ndim=1),
                out: ti.types.ndarray(dtype=ti.f32, ndim=1)):
    for i in pts:
        out[i] = obj.SDF(pts[i])


@ti.kernel
def _probe_dispatch(s: ti.template(), pts: ti.types.ndarray(dtype=ti.math.vec3, ndim=1),
                    out: ti.types.ndarray(dtype=ti.f32, ndim=1)):
    for i in pts:
        out[i] = s._sdf_rounded_cylinder(pts[i], ti.math.vec4(R, RB, H, 0.0))


def test_probes():
    obj = RoundedCylinder(center=ti.Vector([0.0, 0.0, 0.0]), radius=R, rounding=RB, height=H)
    scene = Scene(headless=True, res=(16, 16))
    pts = np.array([p for _, p, _ in PROBES], dtype=np.float32)
    prim = np.zeros(len(pts), dtype=np.float32)
    disp = np.zeros(len(pts), dtype=np.float32)
    _probe_prim(obj, pts, prim)
    _probe_dispatch(scene, pts, disp)
    for path, vals in (("RoundedCylinder.SDF", prim), ("_sdf_rounded_cylinder", disp)):
        print(f"\n[{path}]")
        for (label, _, want), got in zip(PROBES, vals):
            _assert(abs(got - want) < 1e-5, f"{label}: {want:+.4f}", f"got {got:+.6f}")


def test_aabb_hint_is_tight():
    print("\n[aabb_hint]")
    obj = RoundedCylinder(center=ti.Vector([0.0, 0.0, 0.0]), radius=R, rounding=RB, height=H)
    mn, mx = obj.aabb_hint()
    _assert(tuple(mn) == (-R, -HH, -R) and tuple(mx) == (R, HH, R),
            "aabb_hint is (+-radius, +-height/2, +-radius)", f"got {mn}, {mx}")


def main() -> int:
    test_probes()
    test_aabb_hint_is_tight()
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
