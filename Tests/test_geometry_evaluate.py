"""
Tests/test_geometry_evaluate.py
===============================
`GeometryObject.evaluate(points)`: the way to sample an object's SDF
(stage 1 of Docs/plans/taichi_removal.md). It goes through the IR on NumPy
or WGSL, and must agree with the closed-form distances written out here
(the Taichi `.SDF` oracle this used to compare with is gone).

  E1  library primitives and CSG: NumPy and WGSL agree with the closed forms
      (float32 tolerance on WGSL); a box agrees to float64 precision
  E2  a user class with its own SDF method raises the direct_sdf TypeError
  E3  a bad backend name raises
  E4  physics `region_distance` samples through evaluate(), takes a plain
      callable, and raises the direct_sdf TypeError for a user SDF class

Run standalone:
    python Tests/test_geometry_evaluate.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fluidform.geometry_object import GeometryObject
from fluidform.primitives import Box, Cylinder, Sphere, Torus

_results = []


def check(name, ok, detail=""):
    _results.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


V = lambda *a: [float(x) for x in a]


def _smin(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
    return b + (a - b) * h - k * h * (1.0 - h)


def _ref_box(p):
    q = np.abs(p) - np.array([1.0, 0.5, 0.7])
    return np.linalg.norm(np.maximum(q, 0.0), axis=1) + np.minimum(q.max(axis=1), 0.0)


def _ref_sphere(p):
    return np.linalg.norm(p - np.array([0.4, 0.1, 0.0]), axis=1) - 0.6


def _ref_cylinder(p):
    d = np.stack([np.hypot(p[:, 0], p[:, 2]) - 0.5, np.abs(p[:, 1]) - 0.6], axis=1)
    return np.minimum(d.max(axis=1), 0.0) + np.linalg.norm(np.maximum(d, 0.0), axis=1)


REFERENCE = {   # closed forms of cases(), float64; CSG with the default blend k = 0.1
    "box": _ref_box,
    "torus": lambda p: np.hypot(np.hypot(p[:, 0], p[:, 2]) - 1.0, p[:, 1]) - 0.3,
    "cylinder": _ref_cylinder,
    "union": lambda p: _smin(_ref_box(p), _ref_sphere(p), 0.1),
    "subtraction": lambda p: -_smin(-_ref_box(p), _ref_sphere(p), 0.1),
    "intersection": lambda p: -_smin(-_ref_box(p), -_ref_sphere(p), 0.1),
}


def reference_values(name, pts):
    """The closed-form distance of cases()[name] at each point (the oracle)."""
    return REFERENCE[name](np.asarray(pts, np.float64))


def cases():
    box = lambda: Box(center=V(0, 0, 0), bounds=V(1.0, 0.5, 0.7))
    sph = lambda: Sphere(center=V(0.4, 0.1, 0), radius=0.6)
    return {
        "box": box(),
        "torus": Torus(center=V(0, 0, 0), tx=1.0, ty=0.3),
        "cylinder": Cylinder(center=V(0, 0, 0), radius=0.5, height=1.2),
        "union": box().union(sph()),
        "subtraction": box().subtraction(sph()),
        "intersection": box().intersection(sph()),
    }


def test_backends():
    print("E1 evaluate vs the closed forms")
    pts = np.random.default_rng(7).uniform(-2.0, 2.0, (800, 3))
    try:
        from fluidform.ir import wgsl_run
        have_wgsl = wgsl_run.available()
    except Exception:
        have_wgsl = False
    q = np.abs(pts) - np.array([1.0, 0.5, 0.7])
    closed = np.linalg.norm(np.maximum(q, 0.0), axis=1) + np.minimum(q.max(axis=1), 0.0)
    err = float(np.abs(cases()["box"].evaluate(pts) - closed).max())
    check("box: numpy == the closed form", err < 1e-12, f"max err {err:.1e}")
    for name, obj in cases().items():
        ref = reference_values(name, pts)
        err = float(np.abs(obj.evaluate(pts) - ref).max())
        check(f"{name}: numpy", err < 1e-9, f"max err {err:.1e}")
        if have_wgsl:
            err = float(np.abs(obj.evaluate(pts, backend="wgsl") - ref).max())
            check(f"{name}: wgsl", err < 5e-4, f"max err {err:.1e}")
    if have_wgsl:
        # more points than one dispatch can hold (65535 workgroups of 64)
        big = np.random.default_rng(1).uniform(-2.0, 2.0, (4_400_000, 3))
        obj = cases()["union"]
        got = obj.evaluate(big, backend="wgsl")
        want = obj.evaluate(big[::997])
        err = float(np.abs(got[::997] - want).max())
        check("4.4M points in one call (chunked dispatch)", len(got) == len(big) and err < 5e-4, f"max err {err:.1e}")
        tail = float(np.abs(got[-1000:] - obj.evaluate(big[-1000:])).max())
        check("... including the last chunk", tail < 5e-4, f"max err {tail:.1e}")
    else:
        print("  [SKIP] wgsl: wgpu not available")


def test_errors():
    print("E2/E3 failure modes")

    class Custom(GeometryObject):
        direct_sdf = True

        def SDF(self, p):
            return p.norm() - 1.0

    c = Custom()
    try:
        c.evaluate(np.zeros((1, 3)))
        check("a user SDF method raises the direct_sdf TypeError", False)
    except TypeError as e:
        check("a user SDF method raises the direct_sdf TypeError", "CustomSDF" in str(e))
    try:
        Sphere(center=V(0, 0, 0), radius=1.0).evaluate(np.zeros((1, 3)), backend="cuda")
        check("a bad backend raises", False)
    except ValueError:
        check("a bad backend raises", True)


def test_region_distance():
    print("E4 physics region_distance")
    from fluidform.physics.loads import region_distance
    pts = np.random.default_rng(11).uniform(-2.0, 2.0, (300, 3))
    obj = cases()["union"]
    err = float(np.abs(region_distance(obj, pts) - reference_values("union", pts)).max())
    check("library object: matches its closed form", err < 2e-4, f"max err {err:.1e}")

    class Ball(GeometryObject):
        direct_sdf = True

        def SDF(self, p):
            return p.norm() - 1.0

    try:
        region_distance(Ball(), pts)
        check("a user SDF class raises the direct_sdf TypeError", False)
    except TypeError as e:
        check("a user SDF class raises the direct_sdf TypeError", "CustomSDF" in str(e))
    got = region_distance(lambda p: np.linalg.norm(p, axis=1) - 1.0, pts)
    check("a plain callable region", float(np.abs(got - (np.linalg.norm(pts, axis=1) - 1.0)).max()) < 1e-12)


if __name__ == "__main__":
    test_backends()
    test_region_distance()
    test_errors()
    failed = _results.count(False)
    print(f"\n{len(_results) - failed}/{len(_results)} checks passed")
    sys.exit(1 if failed else 0)
