"""
Tests/test_sdf_ir_routing.py
============================
SDF IR phase 2 (Docs/SDF_IR.md): GeometryObject operators build IR.

Every case is built twice, with IR routing on (the default) and off
(the old closures), and both `.SDF`s are evaluated in Taichi kernels at the
same points.

  R1  IR-routed == closure-built SDF, for every operator the IR describes
      (union / subtraction / intersection, apply_twist, apply_shear,
      as_surface, thicken), on IR primitives and on Native ones (classes
      the IR doesn't describe), mixed with closure operators
  R2  to_ir() describes the IR-only cases fully (no Native) and the NumPy
      reference agrees with the Taichi .SDF
  R3  composition semantics match the closures: an operand is captured at
      composition time; attributes (center, radius) are read at trace time
  R4  routing off leaves no IR state; the GPU CSG bookkeeping (csg_type,
      csg_other, csg_k, sync hazard) is identical either way

Run standalone:
    python Tests/test_sdf_ir_routing.py
"""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import taichi as ti

ti.init(arch=ti.cpu, offline_cache=False)

import fluidform as ff
from fluidform import ir
from fluidform.ir import numpy_eval

RNG = np.random.default_rng(7)
PTS = (RNG.uniform(-4, 4, (8_000, 3)) + (0.3, -0.2, 0.4)).astype(np.float32)
Q = ti.Vector([0.0, math.sin(0.3), 0.0, math.cos(0.3)])

_results = []


def check(name, ok, detail=""):
    _results.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def V(*a):
    return ti.Vector([float(x) for x in a])


def box(c=(0.3, -0.2, 0.4), b=(1.5, 2.0, 1.0)):
    return ff.Box(center=V(*c), bounds=V(*b), orientation=Q)


def sphere(c=(0.8, 0.5, 0.0), r=1.2):
    return ff.Sphere(center=V(*c), radius=r)


def gyroid(**kw):
    return ff.Gyroid(period=1.6, thickness=0.3, center=V(0.3, -0.2, 0.4), **kw)


def cylinder():
    return ff.Cylinder(radius=0.9, height=3.0, center=V(-0.5, 0.0, 0.2), orientation=Q)


def helix():
    return ff.Helix(radius=0.8, height=3.0, pitch=1.0, thickness=0.15, center=V(-0.5, 0.0, 0.2), orientation=Q)


@ti.data_oriented
class UserCylinder(ff.Cylinder):
    """A user-defined primitive: its own SDF, so the IR cannot describe it (a Native part)."""
    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        p_local = self.to_local(p, self.center, self.orientation)
        d = ti.abs(ti.Vector([ti.Vector([p_local.x, p_local.z]).norm(), p_local.y])) - ti.Vector([self.radius, self.height * 0.5])
        return ti.min(ti.max(d.x, d.y), 0.0) + ti.Vector([ti.max(d.x, 0.0), ti.max(d.y, 0.0)]).norm()


def user_cylinder():
    return UserCylinder(radius=0.9, height=3.0, center=V(-0.5, 0.0, 0.2), orientation=Q)


def evaluate(obj):
    @ti.kernel
    def run(p: ti.types.ndarray(dtype=ti.math.vec3, ndim=1),
            out: ti.types.ndarray(dtype=ti.f32, ndim=1)):
        for i in range(p.shape[0]):
            out[i] = obj.SDF(p[i])

    out = np.empty(len(PTS), dtype=np.float32)
    run(PTS, out)
    return out


def wobble(obj):
    """A closure operator of the old kind (every library operator is an IR node
    now): wraps ``obj.SDF`` in a user @ti.func, which the IR sees as Native."""
    base = obj.SDF

    @ti.func
    def wrapped(p: ti.math.vec3) -> ti.f32:
        return base(p) + 0.05 * ti.sin(3.0 * p.x)
    obj.SDF = wrapped
    return obj


def built(make, routing):
    ir.set_routing(routing)
    try:
        return make()
    finally:
        ir.set_routing(True)


# (name, factory, fully described by IR nodes?)
CASES = [
    ("box.apply_twist", lambda: box().apply_twist(0.4), True),
    ("box.apply_twist(axis=2)", lambda: box().apply_twist(-0.6, axis=2), True),
    ("sphere.union(box, k)", lambda: sphere().union(box(), k=0.3), True),
    ("box.subtraction(sphere)", lambda: box().subtraction(sphere(), k=0.0), True),
    ("gyroid.intersection(box) twisted",
     lambda: box().intersection(gyroid(), k=0.15).apply_twist(0.4), True),
    ("sheet gyroid, inverted", lambda: gyroid(lattice_type="sheet", invert=True)
     .intersection(sphere(r=2.5), k=0.0), True),
    ("box.apply_shear", lambda: box().apply_shear(k_xy=0.3, k_zx=-0.2, k_yz=0.1), True),
    ("sphere.as_surface", lambda: sphere().as_surface(), True),
    ("box.thicken", lambda: box().thicken(0.2), True),
    ("as_surface().thicken()", lambda: sphere().as_surface().thicken(0.3), True),
    ("chained union/subtract/twist",
     lambda: box().union(sphere(), k=0.2).subtraction(sphere((0, 0, 1.0), 0.7), k=0.1)
     .apply_twist(0.25), True),
    ("operand is itself composed",
     lambda: box().union(sphere().apply_twist(0.5), k=0.2), True),
    # A Native base: a class the IR doesn't describe, and ported ones for contrast.
    ("user-defined primitive.apply_twist", lambda: user_cylinder().apply_twist(0.5), False),
    ("helix.apply_twist", lambda: helix().apply_twist(0.5), True),
    ("cylinder.apply_twist", lambda: cylinder().apply_twist(0.5), True),
    ("GyroidShell.intersection(box)",
     lambda: ff.GyroidShell(period=1.6, thickness=0.2, center=V(0, 0, 0))
     .intersection(box(), k=0.1), True),
    ("cylindrical gyroid", lambda: gyroid().set_cylindrical().intersection(box(), k=0.0), True),
    ("CircularGyroid.intersection(box)",
     lambda: ff.CircularGyroid(period=1.6, thickness=0.2, center=V(0, 0, 0), ref_radius=2.0)
     .intersection(box(), k=0.1), True),
    # A hand-written closure operator before / after / inside IR ones.
    ("closure then twist", lambda: wobble(sphere(r=0.4)).apply_twist(0.3), False),
    # Two IR ops after a closure op: the second must keep the first (the
    # snapshot taken while recording used to see only the closure).
    ("closure, twist, union", lambda: wobble(sphere(r=0.4)).apply_twist(0.3)
     .union(box(), k=0.2), False),
    ("twist then closure", lambda: wobble(sphere(r=0.4).apply_twist(0.3)), False),
    ("twist, closure, union",
     lambda: wobble(box(b=(2.0, 0.3, 0.3)).apply_twist(0.5)).union(sphere(), k=0.2), False),
    ("union with a closure operand",
     lambda: box().union(wobble(sphere(r=0.3)), k=0.0), False),
    # Ported operators.
    ("tile then twist", lambda: sphere(r=0.4).tile(1.5, 1.5, 1.5).apply_twist(0.3), True),
    ("twist then tile", lambda: sphere(r=0.4).apply_twist(0.3).tile(1.5, None, 1.5), True),
    ("twist, bend, union",
     lambda: box(b=(2.0, 0.3, 0.3)).apply_twist(0.5).apply_bend(0.3).union(sphere(), k=0.2), True),
    ("union with a tiled operand",
     lambda: box().union(sphere(r=0.3).tile(1.0, 1.0, 1.0), k=0.0), True),
]


def test_equivalence():
    print("R1/R2 IR routing vs closures")
    for name, make, pure in CASES:
        new, old = built(make, True), built(make, False)
        d_new, d_old = evaluate(new), evaluate(old)
        err = float(np.abs(d_new - d_old).max())
        scale = max(1.0, float(np.abs(d_old).max()))
        check(f"R1 {name}", err <= 1e-6 * scale,
              f"max |IR - closure| {err:.1e}, {float((d_old < 0).mean()):.0%} inside")
        tree = new.to_ir()
        natives = [nd for nd in ir.walk(tree) if isinstance(nd, ir.Native)]
        if pure:
            ref = numpy_eval.evaluate(tree, PTS)
            e = float(np.abs(ref - d_new).max())
            check(f"R2 {name}: fully IR, NumPy agrees", not natives and e <= 2e-5 * scale,
                  f"max err {e:.1e}")
        else:
            check(f"R2 {name}: has Native part", bool(natives), f"{len(natives)} Native")


def test_semantics():
    print("R3 composition semantics")
    for routing in (True, False):
        tag = "IR" if routing else "closures"
        ir.set_routing(routing)
        try:
            # Operand captured at composition time: later ops on it don't leak.
            b, s = box(), sphere()
            a = b.union(s, k=0.2)
            ref = evaluate(built(lambda: box().union(sphere(), k=0.2), routing))
            s.apply_twist(1.0)
            check(f"{tag}: operand's later twist doesn't change the union",
                  np.array_equal(evaluate(a), ref))
            # Attributes are read at trace time (a fresh kernel sees the edit).
            t = box().apply_twist(0.4)
            t.center = V(1.0, 1.0, 1.0)
            moved = evaluate(t)
            expect = evaluate(built(lambda: box(c=(1, 1, 1)).apply_twist(0.4), routing))
            check(f"{tag}: moving a twisted box moves it and its pivot",
                  float(np.abs(moved - expect).max()) <= 1e-6)
        finally:
            ir.set_routing(True)
    tree = box().union(sphere(), k=0.2).to_ir()
    check("to_ir() of a Box ∪ Sphere", isinstance(tree, ir.Union)
          and isinstance(tree.a.child, ir.Box) and isinstance(tree.b.child, ir.Sphere),
          repr(tree)[:70] + "...")
    check("to_ir() of a plain primitive", isinstance(sphere().to_ir().child, ir.Sphere))
    t = wobble(sphere(r=0.4)).apply_twist(0.3).union(box(), k=0.2).to_ir()
    check("to_ir() after a closure op: Union(Twist(Native), ...)",
          isinstance(t, ir.Union) and isinstance(t.a, ir.Twist) and isinstance(t.a.child, ir.Native))
    # Undo restores an object with `del obj.SDF` and re-applies its CSG op:
    # the ops recorded before must not come back.
    u = box().apply_twist(0.4).union(sphere(), k=0.2)
    del u.SDF
    u.csg_type, u.csg_other, u.csg_k = 0, None, 0.0
    check("del obj.SDF: to_ir() is the bare primitive", isinstance(u.to_ir(), ir.Transform))
    u.subtraction(sphere(), k=0.1)
    check("del obj.SDF, then a CSG op: only that op",
          np.array_equal(evaluate(u), evaluate(built(lambda: box().subtraction(sphere(), k=0.1), False))))
    hx = user_cylinder().to_ir()
    check("to_ir() of a user-defined primitive: Native with aabb_hint bounds",
          isinstance(hx, ir.Native) and hx.bounds is not None)
    check("to_ir() of a Helix: Transform(Helix)",
          isinstance(helix().to_ir(), ir.Transform) and isinstance(helix().to_ir().child, ir.Helix))
    check("to_ir() of a Cylinder: Transform(Cylinder)",
          isinstance(cylinder().to_ir(), ir.Transform) and isinstance(cylinder().to_ir().child, ir.Cylinder))


def test_bookkeeping():
    print("R4 routing off / CSG bookkeeping")
    old = built(lambda: box().apply_twist(0.4).union(sphere(), k=0.2), False)
    check("routing off records no IR ops", old._ir_ops == () and old._ir_sdf_func is None)
    for routing in (True, False):
        a = built(lambda: box().union(sphere(), k=0.2), routing)
        check(f"routing={routing}: csg_type/csg_k set",
              a.csg_type == 1 and a.csg_k == 0.2 and isinstance(a.csg_other, ff.Sphere))
        chained = built(lambda: box().union(sphere()).subtraction(sphere()), routing)
        check(f"routing={routing}: chained CSG still flags the sync hazard",
              chained._csg_sync_error is not None)
    a = box().apply_twist(0.4)
    check("IR-routed SDF is an instance attribute (type_id 33 dispatch)", "SDF" in vars(a))


if __name__ == "__main__":
    test_equivalence()
    test_semantics()
    test_bookkeeping()
    failed = _results.count(False)
    print(f"\n{len(_results) - failed}/{len(_results)} checks passed")
    sys.exit(1 if failed else 0)
