"""
Tests/test_geometry_evaluate.py
===============================
`GeometryObject.evaluate(points)`: the Taichi-free way to sample an object's
SDF (stage 1 of Docs/plans/taichi_removal.md). It goes through the IR on NumPy
or WGSL, and must agree with the object's Taichi `.SDF` (lowered from the
same IR) and, for a box, with the closed form.

  E1  library primitives and CSG: NumPy and WGSL agree with `.SDF` in float32;
      a box agrees with its closed-form distance
  E2  a user class with its own Taichi SDF raises the direct_sdf TypeError
  E3  a bad backend name raises
  E4  physics `region_distance` samples through evaluate(), takes a plain
      callable, and raises the direct_sdf TypeError for a user Taichi class

Run standalone:
    python Tests/test_geometry_evaluate.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import taichi as ti

ti.init(arch=ti.cpu, offline_cache=False, log_level=ti.ERROR)

from fluidform.geometry_object import GeometryObject
from fluidform.primitives import Box, Cylinder, Sphere, Torus

_results = []


def check(name, ok, detail=""):
    _results.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


V = lambda *a: ti.Vector([float(x) for x in a])


def taichi_values(obj, pts):
    """The object's own `.SDF` at each point (the oracle)."""
    n = len(pts)
    p = ti.ndarray(ti.f32, shape=(n, 3))
    out = ti.ndarray(ti.f32, shape=n)
    p.from_numpy(pts.astype(np.float32))

    @ti.kernel
    def run(p: ti.types.ndarray(), out: ti.types.ndarray()):
        for i in range(p.shape[0]):
            out[i] = obj.SDF(ti.Vector([p[i, 0], p[i, 1], p[i, 2]]))

    run(p, out)
    return out.to_numpy()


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
    print("E1 evaluate vs the Taichi .SDF")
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
        ref = taichi_values(obj, pts)
        err = float(np.abs(obj.evaluate(pts) - ref).max())
        check(f"{name}: numpy", err < 2e-4, f"max err {err:.1e}")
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

    @ti.data_oriented
    class Custom(GeometryObject):
        direct_sdf = True

        @ti.func
        def SDF(self, p):
            return p.norm() - 1.0

    c = Custom()
    try:
        c.evaluate(np.zeros((1, 3)))
        check("a user Taichi SDF raises the direct_sdf TypeError", False)
    except TypeError as e:
        check("a user Taichi SDF raises the direct_sdf TypeError", "CustomSDF" in str(e))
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
    err = float(np.abs(region_distance(obj, pts) - taichi_values(obj, pts)).max())
    check("library object: matches the Taichi SDF", err < 2e-4, f"max err {err:.1e}")

    @ti.data_oriented
    class Ball(GeometryObject):
        direct_sdf = True

        @ti.func
        def SDF(self, p):
            return p.norm() - 1.0

    try:
        region_distance(Ball(), pts)
        check("a user Taichi class raises the direct_sdf TypeError", False)
    except TypeError as e:
        check("a user Taichi class raises the direct_sdf TypeError", "CustomSDF" in str(e))
    got = region_distance(lambda p: np.linalg.norm(p, axis=1) - 1.0, pts)
    check("a plain callable region", float(np.abs(got - (np.linalg.norm(pts, axis=1) - 1.0)).max()) < 1e-12)


if __name__ == "__main__":
    test_backends()
    test_region_distance()
    test_errors()
    failed = _results.count(False)
    print(f"\n{len(_results) - failed}/{len(_results)} checks passed")
    sys.exit(1 if failed else 0)
