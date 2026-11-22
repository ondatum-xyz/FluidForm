"""
Tests/test_direct_sdf_guide.py
==============================
The code in Docs/DIRECT_SDF_TO_IR.md, run: a user `direct_sdf` class (its own
Taichi `SDF`) raises a TypeError that names CustomSDF, in a Scene, as a CSG
operand and from to_ir(); the composed equivalent and the CustomSDF version
have the same field; a subclass keeps its IR form unless it overrides `SDF`.

  G1  the composed shape vs the CustomSDF washer: same field, pure IR
  G2  subclass without / with an SDF override
  G3  the refusal: to_ir(), Scene(objects=...), replace_objects, a CSG operand,
      an operator on top, an .SDF set on an object
  G4  the backends: the composition runs on WGSL (and Slang)

Run standalone:
    python Tests/test_direct_sdf_guide.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import taichi as ti

ti.init(arch=ti.cpu, offline_cache=False, log_level=ti.ERROR)

from fluidform import CustomSDF
from fluidform.geometry_object import GeometryObject
from fluidform.ir import analysis, numpy_eval
from fluidform.primitives import Box, Cylinder, Sphere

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

    @ti.func
    def SDF(self, p):
        q = p - self.center
        return q.norm() - self.outer


def washer(outer, inner, height, center=(0.0, 0.0, 0.0)):
    c = ti.Vector(center)
    return Cylinder(outer, height, center=c).subtraction(Cylinder(inner, 2 * height, center=c), k=0)


class MyBox(Box):
    pass


class OddBox(Box):
    @ti.func
    def SDF(self, p):
        return Box.SDF(self, p)


def _np_cyl(q, r, hh):
    d = np.abs(np.stack([np.linalg.norm(q[:, [0, 2]], axis=1), q[:, 1]], 1)) - np.array([r, hh])
    return np.minimum(np.maximum(d[:, 0], d[:, 1]), 0.0) + np.linalg.norm(np.maximum(d, 0.0), axis=1)


class CustomWasher(CustomSDF):
    HELPERS = """
fn PFX_cyl(q: vec3<f32>, r: f32, hh: f32) -> f32 {
    let d = abs(vec2<f32>(length(q.xz), q.y)) - vec2<f32>(r, hh);
    return min(max(d.x, d.y), 0.0) + length(max(d, vec2<f32>(0.0)));
}"""
    WGSL = "return max(PFX_cyl(p, k[0], k[2] * 0.5), -PFX_cyl(p, k[1], k[2]));"
    LIPSCHITZ, EXACT = 1.0, True

    def __init__(self, outer, inner, height, **kw):
        super().__init__(**kw)
        self.outer, self.inner, self.height = outer, inner, height

    def sdf_params(self):
        return (self.outer, self.inner, self.height)

    def sdf_numpy(self, p, k):
        return np.maximum(_np_cyl(p, k[0], k[2] / 2), -_np_cyl(p, k[1], k[2]))

    def sdf_bounds(self):
        return (-self.outer, -self.height / 2, -self.outer), (self.outer, self.height / 2, self.outer)


def refused(fn):
    """Whether fn() raises the direct_sdf TypeError (it names CustomSDF)."""
    try:
        fn()
    except TypeError as e:
        return "CustomSDF" in str(e)
    return False


def test_equivalence():
    print("G1 the composed shape and the CustomSDF washer")
    composed, custom = washer(2.0, 0.8, 0.5), CustomWasher(2.0, 0.8, 0.5)
    tc, tu = composed.to_ir(), custom.to_ir()
    pts = RNG.uniform(-3, 3, (3000, 3))
    err = np.abs(numpy_eval.evaluate(tc, pts) - numpy_eval.evaluate(tu, pts)).max()
    check("same field (max difference < 1e-6)", err < 1e-6, f"{err:.1e}")
    lo, hi = analysis.bounds(tc)
    check("and has bounds", np.all(np.asarray(lo) <= [-2, -0.25, -2]) and np.all(np.asarray(hi) >= [2, 0.25, 2]))
    moved, moved_c = washer(2.0, 0.8, 0.5, center=(1.0, 2.0, 3.0)), CustomWasher(2.0, 0.8, 0.5, center=(1.0, 2.0, 3.0))
    err = np.abs(numpy_eval.evaluate(moved.to_ir(), pts) - numpy_eval.evaluate(moved_c.to_ir(), pts)).max()
    check("and with a centre", err < 1e-6, f"{err:.1e}")


def test_subclass():
    print("G2 subclasses")
    c, b = ti.Vector([0.0, 0.0, 0.0]), ti.Vector([1.0, 1.0, 1.0])
    tree = MyBox(c, b).to_ir()
    pts = RNG.uniform(-2, 2, (500, 3))
    err = np.abs(numpy_eval.evaluate(tree, pts) - Box(c, b).evaluate(pts)).max()
    check("a subclass that does not override SDF keeps the Box form", err < 1e-9, f"{err:.1e}")
    check("one that overrides SDF raises", refused(lambda: OddBox(c, b).to_ir()))


def test_refusal():
    print("G3 the refusal")
    from fluidform import Scene
    check("to_ir() raises, naming CustomSDF", refused(lambda: Washer(2.0, 0.8, 0.5).to_ir()))
    check("Scene(objects=...) raises", refused(lambda: Scene(headless=True, objects=[Washer(2.0, 0.8, 0.5)])))
    s = Scene(headless=True, objects=[Sphere(center=ti.Vector([0.0, 0.0, 0.0]), radius=1.0)])
    check("replace_objects raises", refused(lambda: s.replace_objects([Washer(2.0, 0.8, 0.5)])))
    check("and leaves the scene as it was", len(s.objects) == 1 and isinstance(s.objects[0], Sphere))
    check("a CSG operand raises", refused(
        lambda: Box(ti.Vector([0.0, 0.0, 0.0]), ti.Vector([1.0, 1.0, 1.0])).union(Washer(2.0, 0.8, 0.5)).to_ir()))
    check("an operator on top raises", refused(lambda: Washer(2.0, 0.8, 0.5).apply_twist(0.3).to_ir()))
    o = Sphere(center=ti.Vector([0.0, 0.0, 0.0]), radius=1.0)

    @ti.func
    def mine(p):
        return p.norm() - 2.0

    o.SDF = mine
    check("an .SDF set on an object raises", refused(o.to_ir))

    from fluidform.ir.from_objects import DirectSDFError
    from fluidform.infills import Gyroid
    from fluidform.primitives import Primitives

    class TaggedBox(Box):        # plain Python methods that share hook names
        def _field(self, key):
            return key

        def to_local(self, p):
            return p

    c, b = ti.Vector([0.0, 0.0, 0.0]), ti.Vector([1.0, 1.0, 1.0])
    pts = RNG.uniform(-2, 2, (200, 3))
    check("a plain method named like a hook (_field, to_local) keeps the Box form",
          np.abs(TaggedBox(c, b).evaluate(pts) - Box(c, b).evaluate(pts)).max() < 1e-9)

    class Swirl(Gyroid):
        @ti.func
        def apply_coords(self, p):
            return p

    check("a hook given as a @ti.func (apply_coords) raises", refused(lambda: Swirl(1.7, 0.2).to_ir()))
    check("a bare GeometryObject / Primitives gets the CustomSDF guidance, not 'degenerate input'",
          refused(GeometryObject().to_ir) and refused(Primitives().to_ir))
    check("the error is a DirectSDFError (a TypeError)",
          issubclass(DirectSDFError, TypeError) and not refused(lambda: (_ for _ in ()).throw(TypeError("x"))))

    class Unset(Box):            # an unrelated TypeError from to_ir()
        def to_ir(self):
            return float(None)

    try:
        s2 = Scene(headless=True, objects=[Unset(c, b)])
        ok = len(s2.objects) == 1
    except DirectSDFError:
        ok = False
    check("an unrelated TypeError in to_ir() doesn't abort Scene()", ok)


def test_backends():
    print("G4 backends")
    from fluidform.ir import wgsl_run
    tc = washer(2.0, 0.8, 0.5).to_ir()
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


if __name__ == "__main__":
    test_equivalence()
    test_subclass()
    test_refusal()
    test_backends()
    failed = _results.count(False)
    print(f"\n{len(_results) - failed}/{len(_results)} checks passed")
    sys.exit(1 if failed else 0)
