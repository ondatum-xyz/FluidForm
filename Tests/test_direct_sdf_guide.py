"""
Tests/test_direct_sdf_guide.py
==============================
The code in Docs/DIRECT_SDF_TO_IR.md, run: a user `direct_sdf` class is a
`Native` node; the composed equivalent is pure IR with the same field; a
subclass keeps its IR form unless it overrides `SDF`; bounds need `center` plus
`aabb_hint` (or a declared box); `Native` is refused by the WGSL and Slang
backends and its parts can be listed.

  G1  the direct class vs the composed shape: same field, different IR
  G2  subclass without / with an SDF override
  G3  bounds: aabb_hint + center, aabb_hint without center, set_sdf_bounds
  G4  the backends: composed runs on WGSL (and Slang), Native is refused
  G5  IR operators on top of a Native, and listing the opaque parts

Run standalone:
    python Tests/test_direct_sdf_guide.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import taichi as ti

ti.init(arch=ti.cpu, offline_cache=False, log_level=ti.ERROR)

from fluidform import ir
from fluidform.geometry_object import GeometryObject
from fluidform.ir import analysis, numpy_eval, wgsl_emit
from fluidform.primitives import Box, Cylinder

RNG = np.random.default_rng(5)
_results = []


def check(name, ok, detail=""):
    _results.append(bool(ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


# --- the guide's code ------------------------------------------------------

@ti.data_oriented
class Washer(GeometryObject):
    direct_sdf = True

    def __init__(self, outer, inner, height, center=ti.Vector([0.0, 0.0, 0.0])):
        super().__init__()
        self.outer, self.inner, self.height, self.center = outer, inner, height, center
        self.grid_min = (-outer, -height / 2, -outer)
        self.grid_max = (outer, height / 2, outer)

    @ti.func
    def _cyl(self, q, r, hh):
        d = ti.abs(ti.Vector([ti.Vector([q.x, q.z]).norm(), q.y])) - ti.Vector([r, hh])
        return ti.min(ti.max(d.x, d.y), 0.0) + ti.Vector([ti.max(d.x, 0.0), ti.max(d.y, 0.0)]).norm()

    @ti.func
    def SDF(self, p):
        q = p - self.center
        return ti.max(self._cyl(q, self.outer, self.height * 0.5),
                      -self._cyl(q, self.inner, self.height))

    def aabb_hint(self):
        return ((-self.outer, -self.height / 2, -self.outer), (self.outer, self.height / 2, self.outer))


def washer(outer, inner, height, center=(0.0, 0.0, 0.0)):
    c = ti.Vector(center)
    return Cylinder(outer, height, center=c).subtraction(Cylinder(inner, 2 * height, center=c), k=0)


class MyBox(Box):
    pass


class OddBox(Box):
    @ti.func
    def SDF(self, p):
        return Box.SDF(self, p)


class NoCenter(GeometryObject):
    direct_sdf = True

    @ti.func
    def SDF(self, p):
        return p.norm() - 1.0

    def aabb_hint(self):
        return ((-1.0, -1.0, -1.0), (1.0, 1.0, 1.0))


def class_sdf(obj, pts):
    @ti.kernel
    def run(p: ti.types.ndarray(dtype=ti.math.vec3, ndim=1), out: ti.types.ndarray(dtype=ti.f32, ndim=1)):
        for i in range(p.shape[0]):
            out[i] = obj.SDF(p[i])

    out = np.empty(len(pts), np.float32)
    run(np.ascontiguousarray(pts, np.float32), out)
    return out


def test_equivalence():
    print("G1 the direct class and the composed shape")
    direct, composed = Washer(2.0, 0.8, 0.5), washer(2.0, 0.8, 0.5)
    td, tc = direct.to_ir(), composed.to_ir()
    pts = RNG.uniform(-3, 3, (3000, 3))
    err = np.abs(class_sdf(direct, pts) - numpy_eval.evaluate(tc, pts)).max()
    check("same field (max difference < 1e-5)", err < 1e-5, f"{err:.1e}")
    check("the class is Native, the composition has none",
          isinstance(td, ir.Native) and not any(isinstance(x, ir.Native) for x in ir.walk(tc)),
          f"{type(td).__name__} vs {type(tc).__name__}")
    check("only the composition is supported by the WGSL emitter",
          not wgsl_emit.supported(td) and wgsl_emit.supported(tc))
    moved = washer(2.0, 0.8, 0.5, center=(1.0, 2.0, 3.0))
    err = np.abs(class_sdf(Washer(2.0, 0.8, 0.5, ti.Vector([1.0, 2.0, 3.0])), pts)
                 - numpy_eval.evaluate(moved.to_ir(), pts)).max()
    check("and with a centre", err < 1e-5, f"{err:.1e}")


def test_subclass():
    print("G2 subclasses")
    c, b = ti.Vector([0.0, 0.0, 0.0]), ti.Vector([1.0, 1.0, 1.0])
    check("a subclass that does not override SDF is IR (no Native)",
          not any(isinstance(x, ir.Native) for x in ir.walk(MyBox(c, b).to_ir())))
    check("one that overrides SDF is Native", isinstance(OddBox(c, b).to_ir(), ir.Native))


def test_bounds():
    print("G3 bounds")
    w = Washer(2.0, 0.8, 0.5).to_ir()
    lo, hi = analysis.bounds(w)
    check("aabb_hint with a centre gives the IR a box", np.allclose(lo, [-2, -0.25, -2]) and np.allclose(hi, [2, 0.25, 2]))
    o = NoCenter()
    check("aabb_hint without a centre gives none (unbounded)", analysis.bounds(o.to_ir()) is None
          and o.sdf_bounds_hint() is None)
    o.set_sdf_bounds((-1, -1, -1), (1, 1, 1))
    check("set_sdf_bounds declares a world box", o.sdf_bounds_hint() == ((-1.0, -1.0, -1.0), (1.0, 1.0, 1.0)))


def test_backends():
    print("G4 backends")
    from fluidform.ir import wgsl_run
    td, tc = Washer(2.0, 0.8, 0.5).to_ir(), washer(2.0, 0.8, 0.5).to_ir()
    try:
        wgsl_run.compile(td)
        refused = False
    except NotImplementedError as e:
        refused = "no WGSL form" in str(e)
    check("the WGSL runner refuses a Native tree", refused)
    if not wgsl_run.available():
        print("  [SKIP] no wgpu adapter")
        return
    pts = RNG.uniform(-3, 3, (2000, 3))
    err = np.abs(wgsl_run.compile(tc).evaluate(pts) - numpy_eval.evaluate(tc, pts)).max()
    check("the composition evaluates on WGSL", err < 5e-4, f"{err:.1e}")
    try:
        from fluidform.ir import slang_run
        if slang_run.available():
            err = np.abs(slang_run.compile(tc).evaluate(pts) - numpy_eval.evaluate(tc, pts)).max()
            check("and on Slang", err < 5e-4, f"{err:.1e}")
    except ImportError:
        print("  [SKIP] Slang: slangpy is not installed")


def test_operators():
    print("G5 operators over a Native, listing the opaque parts")
    t = Washer(2.0, 0.8, 0.5).apply_twist(0.3).to_ir()
    check("apply_twist over a Native is a Twist over it", isinstance(t, ir.Twist) and isinstance(t.child, ir.Native))
    check("its Lipschitz constant counts only the stretch the IR adds (native = 1)",
          1.0 < analysis.lipschitz(t, analysis.bounds(t), native=1.0) < float("inf"))
    check("and is unknown otherwise", analysis.lipschitz(t, analysis.bounds(t)) == float("inf"))
    check("ir.walk lists the opaque parts", [type(x).__name__ for x in ir.walk(t) if isinstance(x, ir.Native)] == ["Native"])


if __name__ == "__main__":
    test_equivalence()
    test_subclass()
    test_bounds()
    test_backends()
    test_operators()
    failed = _results.count(False)
    print(f"\n{len(_results) - failed}/{len(_results)} checks passed")
    sys.exit(1 if failed else 0)
