"""
Tests/test_sdf_ir_nodes.py
==========================
SDF IR: the closed-form primitives and the level-set / strut lattices
(everything in `fluidform.primitives` and `fluidform.infills` with a formula
the IR can write down).

  N1  mapping: every class becomes its IR node through `to_ir()`, with the
      object's own centre and orientation; a subclass that changes the SDF or
      a lattice's coordinate map raises the direct_sdf TypeError, an unknown
      coord_type has no IR form
  N2  NumPy reference and the object's Taichi `.SDF` vs the hand-written
      Taichi SDFs these classes had before plan step 5 (values frozen in
      Tests/goldens/sdf/ir_nodes_taichi_reference.npz, from main at 47cab3c);
      the field-backed classes against their own Taichi `SDF`
  N3  Taichi lowering (parameter field and specialised) vs the reference,
      and a value edit reuses the compiled program
  N4  analysis: sampled points of every sublevel set lie inside `bounds`;
      sampled finite-difference gradients stay below `lipschitz`
  N5  operators on these classes: the object's `.SDF` and NumPy match the
      closure path they replaced (frozen in the same file) and have proven
      bounds (so the renderer can cull them)
  N6  WGSL (needs wgpu): the emitted code against the reference

Run standalone:
    python Tests/test_sdf_ir_nodes.py
"""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import taichi as ti

ti.init(arch=ti.cpu, offline_cache=False, log_level=ti.ERROR)

import fluidform as ff
from fluidform import infills as I
from fluidform import primitives as P
from fluidform.ir import analysis, nodes as n, numpy_eval, taichi_lower

RNG = np.random.default_rng(31)
_results = []


def check(name, ok, detail=""):
    _results.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def V(*a):
    return ti.Vector([float(x) for x in a])


C = (0.3, -0.2, 0.4)
Q = (0.0, math.sin(0.4), 0.0, math.cos(0.4))
PTS = RNG.uniform(-2.6, 2.6, (6_000, 3)).astype(np.float32)

def _tapered(c, q):
    t = P.Thread("M3", length=3.0, center=c, orientation=q)
    t.taper_r = 0.06  # the database's tapered entries are all too wide for the test box
    return t


# A tetrahedron (a hull with no coplanar facets to merge)
HULL = [(1.2, 1.0, 1.0), (1.0, -1.1, -1.0), (-1.0, 1.0, -1.2), (-1.0, -1.0, 1.1)]
PATH = [(-1, 0, 0), (0, 1, 0.5), (1, 0, 0), (1.5, -1, 0.3)]
PROFILE = [(0.3, -1.0), (1.0, -0.5), (1.0, 0.5), (0.3, 1.0)]


def _mesh():
    import tempfile
    import trimesh
    from fluidform.mesh_object import MeshObject
    m = trimesh.creation.icosphere(subdivisions=2, radius=0.9)
    m.apply_scale([1.2, 0.8, 1.0])
    with tempfile.TemporaryDirectory() as d:
        m.export(f"{d}/m.stl")
        return MeshObject(f"{d}/m.stl", grid_res=24)


# name -> (class instance placed at C rotated by Q, expected IR node type)
def objects():
    c, q = V(*C), V(*Q)
    return {
        "Torus": (P.Torus(c, 1.2, 0.35, orientation=q), n.Torus),
        "Cylinder": (P.Cylinder(0.9, 1.7, c, q), n.Cylinder),
        "Pipe": (P.Pipe(1.6, 0.9, 0.3, c, q), n.Pipe),
        "RoundedBox": (P.RoundedBox(c, V(1.0, 0.7, 0.5), 0.2, q), n.RoundedBox),
        "Ellipsoid": (P.Ellipsoid(c, V(1.2, 0.6, 0.9), q), n.Ellipsoid),
        "HexPrism": (P.HexPrism(c, 1.0, 1.4, q), n.HexPrism),
        "Octahedron": (P.Octahedron(c, 1.1, q), n.Octahedron),
        "RoundedCylinder": (P.RoundedCylinder(c, 1.0, 0.25, 1.5, q), n.RoundedCylinder),
        "Link": (P.Link(c, 0.5, 0.8, 0.2, q), n.Link),
        "TriangularPrism": (P.TriangularPrism(c, 1.0, 1.4, q), n.TriangularPrism),
        "CutSphere": (P.CutSphere(c, 1.0, 0.3, q), n.CutSphere),
        "CutSphere (past a hemisphere)": (P.CutSphere(c, 1.0, -0.4, q), n.CutSphere),
        "CutHollowSphere": (P.CutHollowSphere(c, 1.0, 0.3, 0.1, q), n.CutHollowSphere),
        "SolidAngle": (P.SolidAngle(c, 1.0, 0.7, q), n.SolidAngle),
        "RoundCone": (P.RoundCone(c, 0.6, 0.3, 1.5, q), n.RoundCone),
        "Capsule": (P.Capsule(1.2, 0.4, c, q), n.RoundCone),
        "Cone": (P.Cone(0.8, 0.3, 1.6, c, q), n.Cone),
        "Cone (apex up)": (P.Cone(0.2, 0.9, 1.6, c, q), n.Cone),
        "Pyramid": (P.Pyramid(1.5, 1.2, c, q), n.Pyramid),
        "DeathStar": (P.DeathStar(c, 1.0, 0.6, 0.9, q), n.DeathStar),
        "Vesica": (P.Vesica(c, 1.0, 0.5, q), n.Vesica),
        "Vesica (thin)": (P.Vesica(c, 1.0, 0.9, q), n.Vesica),
        "Helix": (P.Helix(1.0, 2.4, 0.9, 0.2, c, q), n.Helix),
        "Thread (M3 external)": (P.Thread("M3", length=3.0, center=c, orientation=q), n.Thread),
        "Thread (M3 internal)": (P.Thread("M3", length=3.0, external=False, center=c, orientation=q), n.Thread),
        "Thread (Whitworth G1/4 BSP)": (P.Thread("G1/4 BSP", length=3.0, center=c, orientation=q), n.Thread),
        "Thread (tapered)": (_tapered(c, q), n.Thread),
        "Polyhedron": (P.Polyhedron(HULL, c, q, grid_res=24), n.GridSDF),
        "Spline": (P.Spline(PATH, radius=0.3, grid_res=24), n.GridSDF),
        "Sweep": (P.Sweep(PATH, P.Sphere(center=V(0, 0, 0), radius=0.4), grid_res=24), n.GridSDF),
        "LineSegments": (P.LineSegments(np.array(PATH, dtype=float), np.array([[0, 1], [1, 2], [2, 3]]),
                                        thickness=0.15, grid_res=32), n.GridSDF),
        "RevolutionSolid": (P.RevolutionSolid(PROFILE, center=c, orientation=q, grid_res=24), n.GridSDF),
        "MeshObject": (_mesh(), n.GridSDF),
        "SchwarzP": (I.SchwarzP(1.7, 0.2, c, q), n.SchwarzP),
        "SchwarzD (sheet)": (I.SchwarzD(1.7, 0.2, c, q, lattice_type="sheet"), n.SchwarzD),
        "SchwarzD (inverted)": (I.SchwarzD(1.7, 0.2, c, q, invert=True), n.SchwarzD),
        "Lidinoid": (I.Lidinoid(1.7, 0.2, c, q), n.Lidinoid),
        "Neovius": (I.Neovius(1.7, 0.2, c, q), n.Neovius),
        "FischerKoch (sheet)": (I.FischerKoch(1.7, 0.2, c, q, lattice_type="sheet"), n.FischerKoch),
        "SplitP": (I.SplitP(1.7, 0.2, c, q), n.SplitP),
        "Gyroid": (I.Gyroid(1.7, 0.2, c, q), n.Gyroid),
        "GyroidShell": (I.GyroidShell(1.7, 0.3, c, q), n.GyroidShell),
        "Gyroid (cylindrical)": (I.Gyroid(1.7, 0.2, c, q).set_cylindrical(), n.Gyroid),
        "SchwarzP (polar, sheet)": (I.SchwarzP(1.7, 0.2, c, q, lattice_type="sheet").set_polar(), n.SchwarzP),
        "GyroidShell (cylindrical)": (I.GyroidShell(1.7, 0.3, c, q).set_cylindrical(), n.GyroidShell),
        "GridLattice (cylindrical)": (I.GridLattice(1.7, 0.15, c, q).set_cylindrical(), n.GridLattice),
        "GridLattice (polar, diagonal)": (I.GridLattice(1.7, 0.15, c, q, grid_type="diagonal").set_polar(), n.GridLattice),
        "CircularGyroid": (I.CircularGyroid(1.7, 0.2, c, q, ref_radius=2.0), n.CurvilinearGyroid),
        "CircularGyroid (sheet, inverted)": (I.CircularGyroid(1.7, 0.2, c, q, ref_radius=2.0, lattice_type="sheet", invert=True), n.CurvilinearGyroid),
        "SphericalGyroid": (I.SphericalGyroid(1.7, 0.2, c, q, ref_radius=2.0), n.CurvilinearGyroid),
        "BlendedGyroid": (I.BlendedGyroid(1.7, 0.2, (0.5, 0.3, 0.2), c, q, ref_radius=2.0), n.CurvilinearGyroid),
        "BlendedGyroid (planar + spherical)": (I.BlendedGyroid(1.7, 0.2, (1.0, 0.0, 1.0), c, q, ref_radius=2.0), n.CurvilinearGyroid),
        "GridLattice (orthogonal)": (I.GridLattice(1.7, 0.15, c, q), n.GridLattice),
        "GridLattice (diagonal)": (I.GridLattice(1.7, 0.15, c, q, grid_type="diagonal"), n.GridLattice),
        "GridLattice (reinforced)": (I.GridLattice(1.7, 0.15, c, q, grid_type="reinforced"), n.GridLattice),
    }


def class_sdf(obj, pts=PTS):
    @ti.kernel
    def run(p: ti.types.ndarray(dtype=ti.math.vec3, ndim=1),
            out: ti.types.ndarray(dtype=ti.f32, ndim=1)):
        for i in range(p.shape[0]):
            out[i] = obj.SDF(p[i])

    out = np.empty(len(pts), dtype=np.float32)
    run(np.ascontiguousarray(pts, dtype=np.float32), out)
    return out


def raises(fn, exc, text=""):
    try:
        fn()
    except Exception as e:  # noqa: BLE001
        return isinstance(e, exc) and text in str(e)
    return False


REF = np.load(Path(__file__).resolve().parent / "goldens" / "sdf" / "ir_nodes_taichi_reference.npz")


def local_node(tree):
    """The primitive under the Transform that `to_ir()` places it with."""
    return tree.child if isinstance(tree, n.Transform) else tree


def _with_coord_type(obj, v):
    obj.coord_type = v
    return obj


def test_mapping(objs):
    print("N1 class -> IR node")
    for name, (obj, want) in objs.items():
        tree = obj.to_ir()
        node = local_node(tree)
        check(f"{name}: {want.__name__}", type(node) is want)
    # one structure per STATIC field, the same structure whatever the values
    a, b = n.GridLattice(1.0, 0.1, 0), n.GridLattice(2.0, 0.3, 0)
    check("same structure, different values: one structural key",
          n.structural_key(a) == n.structural_key(b))
    check("a different strut kind: a different key",
          n.structural_key(a) != n.structural_key(n.GridLattice(1.0, 0.1, 2)))

    class Fancy(P.Torus):  # overrides the SDF: the IR must not describe it
        @ti.func
        def SDF(self, p: ti.math.vec3) -> ti.f32:
            return P.Torus.SDF(self, p) + 0.1

    check("a subclass with its own SDF raises the direct_sdf TypeError",
          raises(lambda: Fancy(V(*C), 1.2, 0.35).to_ir(), TypeError, "CustomSDF"))
    class Swirl(I.Gyroid):  # a lattice with its own coordinate map
        @ti.func
        def apply_coords(self, p: ti.math.vec3) -> ti.math.vec3:
            return ti.Vector([p.x + 0.3 * p.y, p.y, p.z])

    check("a lattice with its own apply_coords raises the direct_sdf TypeError",
          raises(lambda: Swirl(1.7, 0.2, V(*C)).to_ir(), TypeError, "CustomSDF"))
    check("a lattice with an unknown coord_type has no IR form",
          raises(lambda: _with_coord_type(I.Gyroid(1.7, 0.2, V(*C)), 3).to_ir(), ValueError))
    check("a cylindrical lattice is the same node with coords = 1",
          local_node(I.Gyroid(1.7, 0.2, V(*C)).set_cylindrical().to_ir()).coords == 1)
    check("coords is STATIC: another coordinate system, another structure",
          n.structural_key(n.Gyroid(1.0, 0.1)) != n.structural_key(n.Gyroid(1.0, 0.1, coords=1)))
    # the object's own numbers are what the tree holds
    t = P.Torus(V(1, 2, 3), 1.5, 0.25).to_ir()
    check("centre and radii come from the object",
          t.center == (1.0, 2.0, 3.0) and (t.child.major, t.child.minor) == (1.5, 0.25))


def test_numpy_vs_class(objs):
    print("N2 NumPy reference and the object's .SDF vs the pre-step-5 Taichi SDFs")
    for name, (obj, _) in objs.items():
        key = "class:" + name
        if key in REF:   # an analytic class: its old hand-written Taichi SDF, frozen
            pts = REF["points"]
            want = REF[key].astype(np.float64)
            got_ti = class_sdf(obj, pts)
        else:            # field-backed: its Taichi SDF is still its own
            pts = PTS
            want = class_sdf(obj, pts).astype(np.float64)
            got_ti = want
        got = numpy_eval.evaluate(obj.to_ir(), pts.astype(np.float64))
        tol = 2e-5 * max(1.0, float(np.abs(want).max()))
        e_np, e_ti = float(np.abs(got - want).max()), float(np.abs(got_ti - want).max())
        check(name, e_np <= tol and e_ti <= tol, f"numpy {e_np:.1e}, .SDF {e_ti:.1e}")


def test_taichi_lowering(objs):
    print("N3 Taichi lowering")
    for name, (obj, _) in objs.items():
        tree = obj.to_ir()
        want = numpy_eval.evaluate(tree, PTS.astype(np.float64))
        live = taichi_lower.compile(tree).evaluate(PTS)
        baked = taichi_lower.compile(tree, specialize=True).evaluate(PTS)
        tol = 2e-5 * max(1.0, float(np.abs(want).max()))
        check(name, float(np.abs(live - want).max()) <= tol and float(np.abs(baked - want).max()) <= tol,
              f"live {np.abs(live - want).max():.1e}, specialised {np.abs(baked - want).max():.1e}")
    # editing a value reuses the program
    a = n.Torus(1.2, 0.35).at(C)
    prog = taichi_lower.compile(a)
    prog.evaluate(PTS)
    before = prog.compile_count
    b = n.Torus(0.8, 0.5).at((0.1, 0.2, 0.3), Q)
    again = taichi_lower.compile(b)
    got = again.evaluate(PTS)
    check("a value edit reuses the compiled program",
          again.program is prog.program and again.compile_count == before)
    check("... and the new values take effect",
          float(np.abs(got - numpy_eval.evaluate(b, PTS.astype(np.float64))).max()) < 2e-5)


def sample_gradient(tree, pts, h=1e-6):
    f0 = numpy_eval.evaluate(tree, pts)
    g = np.stack([(numpy_eval.evaluate(tree, pts + h * np.eye(3)[i]) - f0) / h for i in range(3)], axis=1)
    return f0, np.linalg.norm(g, axis=1)


def test_analysis(objs):
    print("N4 bounds and Lipschitz constants")
    pts = RNG.uniform(-3.0, 3.0, (120_000, 3))
    for name, (obj, _) in objs.items():
        tree = local_node(obj.to_ir())  # in its own frame
        d = numpy_eval.evaluate(tree, pts)
        parts = []
        ok = True
        for level in (0.0, 0.3):
            b = analysis.bounds(tree, level)
            inside = d <= level
            if b is None:
                parts.append(f"level {level}: unbounded")
                continue
            lo, hi = b
            out = inside & ~(((pts >= lo - 1e-9) & (pts <= hi + 1e-9)).all(axis=1))
            ok &= not out.any()
            parts.append(f"level {level}: {int(inside.sum())} inside, {int(out.sum())} outside the box")
        if isinstance(tree, n.Thread) and not tree.external:
            check(f"{name}: unbounded (the solid is the whole slab outside the pocket)",
                  analysis.bounds(tree) is None)
            continue
        if isinstance(tree, (n.Gyroid, n.SchwarzP, n.SchwarzD, n.Lidinoid, n.Neovius,
                             n.FischerKoch, n.SplitP, n.GridLattice, n.CurvilinearGyroid, n.GyroidShell)):
            check(f"{name}: unbounded, as an infinite lattice", analysis.bounds(tree) is None)
            continue
        check(f"{name}: bounds hold", ok, "; ".join(parts))
    for name, (obj, _) in objs.items():
        tree = local_node(obj.to_ir())
        lip = analysis.lipschitz(tree, native=math.nan)
        if (isinstance(tree, (n.Ellipsoid, n.Helix, n.Thread, n.CurvilinearGyroid, n.GridSDF))
                or getattr(tree, "coords", 0) != 0):
            check(f"{name}: no proven Lipschitz constant", math.isnan(lip))
            continue
        pts_l = RNG.uniform(-3.0, 3.0, (60_000, 3))
        _, grad = sample_gradient(tree, pts_l)
        grad = grad[np.isfinite(grad)]
        check(f"{name}: sampled |grad| {grad.max():.3f} <= L = {lip:.3f}", grad.max() <= lip * 1.002 + 1e-4)
    # the two lattices whose level sets are steeper than their scale assumes
    check("Lidinoid and Neovius overestimate distance (L > 1), as the renderer already assumes",
          analysis.lipschitz(n.Lidinoid(1.0, 0.1)) > 1.0 and analysis.lipschitz(n.Neovius(1.0, 0.1)) > 1.0)
    check("the Gyroid's constant is unchanged", abs(analysis.lipschitz(n.Gyroid(1.0, 0.1)) - 0.5 * math.sqrt(3)) < 1e-12)
    # What the library's own aabb_hint says about the two solids whose box was wrong.
    hex_ = P.HexPrism(V(0, 0, 0), 1.0, 1.4)
    hint = hex_.aabb_hint()
    wide = float(numpy_eval.evaluate(n.HexPrism(1.0, 1.4), np.array([[1.1, 0.0, 0.0]]))[0])
    check("HexPrism is wider than its aabb_hint (a vertex at x = 2r/sqrt(3)); the IR bound covers it",
          hint[1][0] < 2.0 / math.sqrt(3) and wide < 0.0
          and analysis.bounds(n.HexPrism(1.0, 1.4))[1][0] >= 2.0 / math.sqrt(3) - 1e-12)
    ves = P.Vesica(V(0, 0, 0), 1.0, 0.5)
    tip = math.sqrt(1.0 - 0.25)
    check("Vesica's tips lie beyond its aabb_hint in y; the IR bound covers them",
          ves.aabb_hint()[1][1] < tip and analysis.bounds(n.Vesica(1.0, 0.5))[1][1] >= tip - 1e-12)


def test_routing(objs):
    print("N5 operators on these classes")
    cases = {
        "Cylinder.apply_twist": lambda: P.Cylinder(0.9, 2.6, V(*C), V(*Q)).apply_twist(0.5),
        "Torus.union(Box, k)": lambda: P.Torus(V(0, 0, 0), 1.0, 0.3).union(
            ff.Box(center=V(0.5, 0, 0), bounds=V(0.4, 0.4, 0.4)), k=0.2),
        "SchwarzP.intersection(Sphere)": lambda: I.SchwarzP(1.6, 0.25, V(*C)).intersection(
            ff.Sphere(center=V(0, 0, 0), radius=2.0), k=0.1),
        "Pipe.apply_shear": lambda: P.Pipe(2.0, 1.0, 0.3, V(*C), V(*Q)).apply_shear(k_xy=0.3, k_zx=-0.2),
        "Octahedron.thicken": lambda: P.Octahedron(V(*C), 1.2).as_surface().thicken(0.2),
        "GridLattice.intersection(Box)": lambda: I.GridLattice(1.2, 0.12, V(*C)).intersection(
            ff.Box(center=V(0, 0, 0), bounds=V(1.5, 1.5, 1.5)), k=0.0),
        "Polyhedron.apply_twist": lambda: P.Polyhedron(HULL, V(*C), V(*Q), grid_res=24).apply_twist(0.3),
        "RevolutionSolid.union(Sphere)": lambda: P.RevolutionSolid(PROFILE, V(*C), grid_res=24).union(
            ff.Sphere(center=V(0, 0, 0), radius=0.8), k=0.2),
        "Spline.intersection(Box)": lambda: P.Spline(PATH, radius=0.3, grid_res=24).intersection(
            ff.Box(center=V(0, 0, 0), bounds=V(1.2, 1.2, 1.2)), k=0.0),
        "RoundCone twisted + unioned": lambda: P.RoundCone(V(0, 0, 0), 0.6, 0.3, 2.0).apply_twist(0.4).union(
            ff.Sphere(center=V(0.8, 0.5, 0), radius=0.7), k=0.15),
    }
    pts = REF["points_ops"]
    for name, make in cases.items():
        new = make()
        b = REF["closure:" + name].astype(np.float64)
        tree = new.to_ir()
        a, a_np = class_sdf(new, pts), numpy_eval.evaluate(tree, pts.astype(np.float64))
        scale = max(1.0, float(np.abs(b).max()))
        err, err_np = float(np.abs(a - b).max()), float(np.abs(a_np - b).max())
        check(f"{name}: .SDF and NumPy == the old closure", err <= 1e-6 * scale and err_np <= 2e-5 * scale,
              f".SDF {err:.1e}, numpy {err_np:.1e}")
        check(f"{name}: bounds proven (the renderer can cull it)", analysis.finite_bounds(tree) is not None)


def test_wgsl(objs):
    print("N6 WGSL")
    try:
        from fluidform.ir import wgsl_run
        wgsl_run.compile(n.Sphere(1.0)).evaluate(np.zeros((1, 3)))
    except Exception as e:  # no wgpu, or no adapter
        print(f"  [SKIP] needs wgpu and an adapter ({type(e).__name__})")
        return
    pts = RNG.uniform(-3.5, 3.5, (20_000, 3))
    for name, (obj, _) in objs.items():
        tree = obj.to_ir()
        want = numpy_eval.evaluate(tree, pts)
        got = wgsl_run.compile(tree).evaluate(pts)
        err = np.abs(got - want)
        check(name, bool((err <= 2e-4 + 2e-5 * np.abs(want)).all()), f"max err {err.max():.1e}")
    from fluidform.ir import wgsl_emit
    check("the emitted text depends on structure only",
          wgsl_emit.emit_sdf(n.Torus(1, 2)) == wgsl_emit.emit_sdf(n.Torus(3, 4))
          and wgsl_emit.emit_sdf(n.GridLattice(1, .1, 0)) != wgsl_emit.emit_sdf(n.GridLattice(1, .1, 1)))


if __name__ == "__main__":
    objs = objects()
    test_mapping(objs)
    test_numpy_vs_class(objs)
    test_taichi_lowering(objs)
    test_analysis(objs)
    test_routing(objs)
    test_wgsl(objs)
    failed = _results.count(False)
    print(f"\n{len(_results) - failed}/{len(_results)} checks passed")
    sys.exit(1 if failed else 0)
