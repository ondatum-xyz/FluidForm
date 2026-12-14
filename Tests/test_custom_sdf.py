"""CustomSDF and the ``Custom`` IR node: a user shape written as WGSL plus
NumPy, with no Taichi (step 6 of Docs/plans/after_0.2.0.md).

  C1  the NumPy and WGSL forms agree, and match the composed (library) shape
  C2  parameters are live: changing one changes the field, not the compiled structure
  C3  IR operators compose on top (twist, a smooth union), NumPy and WGSL agree
  C4  in a Scene: render_image, closest_point, the mesh export, the grid bake, the voxelizer
  C5  two objects whose helpers share a name, and two classes in one scene, compile together
  C6  the analyses: bounds, a smooth union needing EXACT, the Lipschitz constant
  C7  refusals: a wrong-shaped NumPy result, no WGSL string
  C8  inputs: a formula reading other shapes' distances (a sphere, a nested CustomSDF,
      an imported mesh) agrees on NumPy and WGSL, keeps the inputs' params live, and draws
  C9  a body that only indexes k reads the parameter buffer in place (no private copy),
      nested and computed indices included; one that passes k whole keeps the copy
  C10 sdf_formula: one Python function is the NumPy and the WGSL form (they agree, and
      match the WGSL-plus-NumPy washer); parameters stay live and read the buffer in
      place; an attribute the formula reads is baked in and changing it changes the
      text; inputs; a Python loop unrolls; in a Scene
  C11 sdf_formula's errors name the class and say what to write: a Python if on the
      point, a NumPy function, indexing the point, returning a vector, giving the
      formula both ways; arithmetic with a NumPy number is fine
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fluidform import formula as F
from fluidform import ir
from fluidform.custom_sdf import CustomSDF
from fluidform.ir import analysis, numpy_eval
from fluidform.primitives import Cylinder, Sphere
from fluidform.scene_renderer import Camera, Scene

_results = []
V = lambda *a: [float(x) for x in a]
RNG = np.random.default_rng(6)


def check(name, ok, detail=""):
    _results.append(bool(ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def _wgpu():
    try:
        from fluidform.ir import wgsl_run
        return bool(wgsl_run.available())
    except Exception:
        return False


def _np_cyl(q, r, hh):
    d = np.abs(np.stack([np.linalg.norm(q[:, [0, 2]], axis=1), q[:, 1]], 1)) - np.array([r, hh])
    return np.minimum(np.maximum(d[:, 0], d[:, 1]), 0.0) + np.linalg.norm(np.maximum(d, 0.0), axis=1)


class Washer(CustomSDF):
    HELPERS = """
fn PFX_cyl(q: vec3<f32>, r: f32, hh: f32) -> f32 {
    let d = abs(vec2<f32>(length(q.xz), q.y)) - vec2<f32>(r, hh);
    return min(max(d.x, d.y), 0.0) + length(max(d, vec2<f32>(0.0)));
}"""
    WGSL = "return max(PFX_cyl(p, k[0], k[2] * 0.5), -PFX_cyl(p, k[1], k[2]));"
    LIPSCHITZ = 1.0
    EXACT = True

    def __init__(self, outer, inner, height, **kw):
        super().__init__(**kw)
        self.outer, self.inner, self.height = outer, inner, height

    def sdf_params(self):
        return (self.outer, self.inner, self.height)

    def sdf_numpy(self, p, k):
        return np.maximum(_np_cyl(p, k[0], k[2] / 2), -_np_cyl(p, k[1], k[2]))

    def sdf_bounds(self):
        return (-self.outer, -self.height / 2, -self.outer), (self.outer, self.height / 2, self.outer)


class Ball(CustomSDF):
    """A second class whose helper has the same name as the washer's, with another body."""
    HELPERS = "fn PFX_cyl(q: vec3<f32>, r: f32) -> f32 { return length(q) - r; }"
    WGSL = "return PFX_cyl(p, k[0]);"

    def __init__(self, r, **kw):
        super().__init__(**kw)
        self.r = r

    def sdf_params(self):
        return (self.r,)

    def sdf_numpy(self, p, k):
        return np.linalg.norm(p, axis=1) - k[0]

    def sdf_bounds(self):
        return (-self.r,) * 3, (self.r,) * 3


def _composed(outer, inner, height, center=(0.0, 0.0, 0.0)):
    c = V(*center)
    return Cylinder(outer, height, center=c).subtraction(Cylinder(inner, 2 * height, center=c), k=0)


def test_forms():
    print("C1 the two forms")
    w = Washer(10, 5, 4, center=(1.0, 0.0, 0.0))
    check("to_ir is a Custom under the placement", isinstance(w.to_ir(), ir.Transform)
          and isinstance(w.to_ir().child, ir.Custom))
    pts = RNG.uniform(-14, 14, (4000, 3))
    ref = numpy_eval.evaluate(_composed(10, 5, 4, (1.0, 0.0, 0.0)).to_ir(), pts)
    a = w.evaluate(pts)
    check("NumPy form equals the composed shape", float(np.abs(a - ref).max()) < 1e-9, f"{np.abs(a - ref).max():.1e}")
    if _wgpu():
        b = w.evaluate(pts, backend="wgsl")
        check("WGSL form equals the NumPy form", float(np.abs(b - a).max()) < 2e-5, f"{np.abs(b - a).max():.1e}")
    # orientation applies for you
    w.orientation = V(0.0, 0.0, np.sin(np.pi / 4), np.cos(np.pi / 4))   # 90 degrees about z
    ref = numpy_eval.evaluate(ir.Transform(ir.Custom(Washer.WGSL, w.sdf_numpy, w.sdf_params()), (1.0, 0.0, 0.0),
                                           (0.0, 0.0, float(np.sin(np.pi / 4)), float(np.cos(np.pi / 4)))), pts)
    check("orientation is applied to the local frame", float(np.abs(w.evaluate(pts) - ref).max()) < 1e-9)


def test_live():
    print("C2 live parameters")
    w = Washer(10, 5, 4)
    k0 = ir.structural_key(w.to_ir())
    p = np.array([[10.5, 0.0, 0.0]])
    d0 = float(w.evaluate(p)[0])
    w.outer = 12.0
    check("a parameter changes the field", abs(float(w.evaluate(p)[0]) - d0) > 1.0, f"{d0:.2f} -> {float(w.evaluate(p)[0]):.2f}")
    check("and not the structure (no recompile)", ir.structural_key(w.to_ir()) == k0)
    check("param_values follow the attributes", ir.param_values(w.to_ir())[-3:] == [12.0, 5.0, 4.0])


def test_operators():
    print("C3 operators on top")
    w = Washer(10, 5, 4, color=(0.8, 0.3, 0.2))
    w.apply_twist(0.05)
    s = Sphere(center=V(8, 0, 0), radius=4)
    w.union(s, k=1.0)
    tree = w.to_ir()
    check("the tree is a Union over a Twist over the Custom",
          isinstance(tree, ir.Union) and isinstance(tree.a, ir.Twist) and any(isinstance(x, ir.Custom) for x in ir.walk(tree)))
    pts = RNG.uniform(-14, 14, (3000, 3))
    ref_obj = _composed(10, 5, 4)
    ref_obj.apply_twist(0.05)
    ref_obj.union(Sphere(center=V(8, 0, 0), radius=4), k=1.0)
    ref = numpy_eval.evaluate(ref_obj.to_ir(), pts)
    check("twist and smooth union equal the composed shape's", float(np.abs(w.evaluate(pts) - ref).max()) < 1e-9)
    if _wgpu():
        b = w.evaluate(pts, backend="wgsl")
        check("on WGSL too", float(np.abs(b - w.evaluate(pts)).max()) < 5e-5, f"{np.abs(b - w.evaluate(pts)).max():.1e}")


def _scene(objs, res=(96, 54)):
    sc = Scene(name="cs", res=res, objects=objs, headless=True, camera=Camera((0, 25, 40), (0, 0, 0)))
    sc.show_bbox = sc.show_floor = False
    return sc


def test_scene():
    print("C4 in a Scene")
    if not _wgpu():
        print("  [SKIP] wgpu unavailable")
        return
    w = Washer(10, 5, 4, color=(0.8, 0.3, 0.2))
    sc = _scene([w])
    img = np.asarray(sc.render_image(samples=4))[..., :3]
    check("render_image draws it (not the plain backdrop)", float(np.abs(img - img[0, 0]).max()) > 0.1)
    got = sc.closest_point((20.0, 0.0, 0.0))
    check("closest_point: the outer wall", abs(got["dist"] - 10.0) < 1e-3 and got["obj_id"] == 0, str(got["dist"]))
    from fluidform.marching_cubes import MarchingCubes
    m = MarchingCubes.mesh_scene(sc, 64)
    check("the mesh export is a watertight washer", m is not None and m.is_watertight and abs(m.volume - np.pi * (100 - 25) * 4) / (np.pi * 75 * 4) < 0.1,
          None if m is None else f"{len(m.faces)} faces, volume {m.volume:.0f} vs {np.pi * 75 * 4:.0f}")
    from fluidform.voxelizer import SceneVoxeliser
    v = SceneVoxeliser(sc, 48)
    v.voxelise()
    n = int(v.to_numpy_rgba()[..., 3].astype(bool).sum())
    check("the voxelizer fills it", n > 500, f"{n} voxels")
    sc.bake_sdf_grid()
    check("the grid bake runs", True)
    w.outer = 12.0
    check("a live parameter reaches the next evaluation", abs(float(w.evaluate(np.array([[11.0, 0.0, 0.0]]))[0]) + 1.0) < 1e-6)


def test_names():
    print("C5 helpers that share a name")
    if not _wgpu():
        print("  [SKIP] wgpu unavailable")
        return
    a, b, c = Washer(10, 5, 4, center=(-20.0, 0.0, 0.0)), Washer(6, 2, 4, center=(20.0, 0.0, 0.0)), Ball(5.0)
    sc = _scene([a, b, c])
    pts = RNG.uniform(-30, 30, (3000, 3))
    want = np.minimum(np.minimum(a.evaluate(pts), b.evaluate(pts)), c.evaluate(pts))
    from fluidform import scene_sampling
    got = scene_sampling.sample_points(sc, pts, backend="wgsl")
    check("two washers and a ball: one program, the union's field", got is not None and float(np.abs(got - want).max()) < 5e-5,
          None if got is None else f"{np.abs(got - want).max():.1e}")
    sc.render_image(samples=1)
    check("the scene draws", True)


def test_analysis():
    print("C6 the analyses")
    w = Washer(10, 5, 4)
    tree = w.to_ir()
    lo, hi = analysis.bounds(tree)
    check("bounds are the solid's box", np.allclose(lo, [-10, -2, -10]) and np.allclose(hi, [10, 2, 10]))
    lo2, hi2 = analysis.bounds(tree, 1.5)
    check("an EXACT field grows the box with the level", np.allclose(lo2, [-11.5, -3.5, -11.5]))

    class Loose(Washer):
        EXACT = False
        LIPSCHITZ = None
    t = Loose(10, 5, 4).to_ir()
    check("without EXACT a level above 0 has no box", analysis.bounds(t, 1.5) is None and analysis.bounds(t) is not None)
    check("Lipschitz: declared, else the caller's assumption", analysis.lipschitz(tree) == 1.0
          and analysis.lipschitz(t, native=1.0) == 1.0 and analysis.lipschitz(t) == float("inf"))


def test_refusals():
    print("C7 refusals")
    node = ir.Custom("return 0.0;", lambda p, k: np.zeros(len(p) + 1))
    try:
        numpy_eval.evaluate(node, np.zeros((3, 3)))
        check("a wrong-shaped NumPy result raises", False)
    except ValueError as e:
        check("a wrong-shaped NumPy result raises", "shape" in str(e))

    class NoWgsl(CustomSDF):
        pass
    try:
        NoWgsl().to_ir()
        check("a class with no WGSL string raises", False)
    except TypeError as e:
        check("a class with no WGSL string raises", "WGSL" in str(e))

class Skinned(CustomSDF):
    """A skin of k[0] inside input 0, filled with a gyroid whose wall thickens with
    depth below input 0's surface, minus input 1 if there is one. The helper samples
    input 0 off the point, so inputs are callable from helpers too."""
    HELPERS = """
fn PFX_depth(q: vec3<f32>) -> f32 { return -0.5 * (PFX_in0(q + vec3<f32>(0.1, 0.0, 0.0)) + PFX_in0(q - vec3<f32>(0.1, 0.0, 0.0))); }"""
    WGSL = """
    let d = PFX_in0(p);
    let g = sin(p.x) * cos(p.y) + sin(p.y) * cos(p.z) + sin(p.z) * cos(p.x);
    let t = 0.2 + 0.05 * clamp(PFX_depth(p), 0.0, 4.0);
    var r = max(d, min(-(d + k[0]), abs(g) - t));
    CUT
    return r;"""

    def __init__(self, inputs, skin, **kw):
        super().__init__(**kw)
        self.inputs, self.skin = tuple(inputs), skin
        if len(self.inputs) > 1:
            self.WGSL = Skinned.WGSL.replace("CUT", "r = max(r, -PFX_in1(p));")
        else:
            self.WGSL = Skinned.WGSL.replace("CUT", "")

    def sdf_inputs(self):
        return self.inputs

    def sdf_params(self):
        return (self.skin,)

    def sdf_numpy(self, p, k, *ins):
        d = ins[0](p)
        e = np.array([0.1, 0.0, 0.0])
        depth = -0.5 * (ins[0](p + e) + ins[0](p - e))
        g = np.sin(p[:, 0]) * np.cos(p[:, 1]) + np.sin(p[:, 1]) * np.cos(p[:, 2]) + np.sin(p[:, 2]) * np.cos(p[:, 0])
        r = np.maximum(d, np.minimum(-(d + k[0]), np.abs(g) - (0.2 + 0.05 * np.clip(depth, 0.0, 4.0))))
        if len(ins) > 1:
            r = np.maximum(r, -ins[1](p))
        return r

    def sdf_bounds(self):
        return None


def test_inputs():
    print("C8 inputs")
    ball = Sphere(center=V(1.0, 0.0, 0.0), radius=8.0)
    hole = Washer(5, 2, 20, center=(1.0, 0.0, 0.0))
    s = Skinned((ball, hole), 1.0)
    tree = s.to_ir()
    node = next(x for x in ir.walk(tree) if isinstance(x, ir.Custom) and x.inputs)
    check("the Custom carries its inputs as children", len(node.inputs) == 2 and node.children() == node.inputs
          and sum(isinstance(x, ir.Custom) for x in ir.walk(tree)) == 2)
    pts = RNG.uniform(-10, 10, (6000, 3))
    db, dh = ball.evaluate(pts), hole.evaluate(pts)
    e = np.array([0.1, 0.0, 0.0])
    depth = -0.5 * (ball.evaluate(pts + e) + ball.evaluate(pts - e))
    g = np.sin(pts[:, 0]) * np.cos(pts[:, 1]) + np.sin(pts[:, 1]) * np.cos(pts[:, 2]) + np.sin(pts[:, 2]) * np.cos(pts[:, 0])
    want = np.maximum(np.maximum(db, np.minimum(-(db + 1.0), np.abs(g) - (0.2 + 0.05 * np.clip(depth, 0.0, 4.0)))), -dh)
    a = s.evaluate(pts)
    check("NumPy reads the inputs' own fields", float(np.abs(a - want).max()) < 1e-9, f"{np.abs(a - want).max():.1e}")
    if _wgpu():
        w = s.evaluate(pts, backend="wgsl")
        check("WGSL equals NumPy (a library input and a nested CustomSDF, read from a helper too)",
              float(np.abs(w - a).max()) < 5e-5, f"{np.abs(w - a).max():.1e}")
    k0 = ir.structural_key(s.to_ir())
    vals = ir.param_values(s.to_ir())
    # Transform (7) and the skin, then the ball (its placement and radius), then the washer
    check("params: the Custom's own, then its inputs' in pre-order",
          vals[7] == 1.0 and vals[8:11] == [1.0, 0.0, 0.0] and vals[15] == 8.0 and vals[-3:] == [5.0, 2.0, 20.0], str(vals[:16]))
    ball.radius = 9.0
    hole.inner = 3.0
    check("an input's params are live: the field changes", float(np.abs(s.evaluate(pts) - a).max()) > 0.5)
    check("and the structure doesn't", ir.structural_key(s.to_ir()) == k0)
    if _wgpu():
        a2 = s.evaluate(pts)
        w2 = s.evaluate(pts, backend="wgsl")
        check("WGSL follows the new values", float(np.abs(w2 - a2).max()) < 5e-5, f"{np.abs(w2 - a2).max():.1e}")
    # placement: the inputs are read in the Custom's frame
    moved = Skinned((ir.Sphere(8.0),), 1.0, center=(5.0, 0.0, 0.0))
    ref = Skinned((ir.Sphere(8.0),), 1.0).evaluate(pts - np.array([5.0, 0.0, 0.0]))
    check("an IR-node input sits in the object's frame", float(np.abs(moved.evaluate(pts) - ref).max()) < 1e-9)
    if not _wgpu():
        print("  [SKIP] wgpu unavailable: the mesh input and the scene")
        return
    from fluidform.mesh_object import MeshObject
    stl = Path(__file__).resolve().parents[1] / "Examples" / "Models" / "Stanford_Bunny_sample.stl"
    bunny = MeshObject(mesh_path=str(stl), grid_res=48, up_axis="z", place_on_floor=True)
    bunny.printed = False
    lo, hi = (np.array(v, float) for v in analysis.bounds(bunny.to_ir()))
    m = Skinned((bunny,), 1.5)
    P = RNG.uniform(lo, hi, (20000, 3))
    a = m.evaluate(P)
    w = m.evaluate(P, backend="wgsl")
    check("a mesh (grid) input: WGSL equals NumPy", float(np.abs(w - a).max()) < 1e-3, f"{np.abs(w - a).max():.1e}")
    sc = _scene([m, bunny], res=(64, 36))
    img = np.asarray(sc.render_image(samples=1))[..., :3]
    check("the scene with a mesh input draws", float(np.abs(img - img[0, 0]).max()) > 0.05)


class Picker(CustomSDF):
    """A ball whose radius is picked by a computed, nested index: k[u32(k[0])]."""
    WGSL = """
    let i = u32(k[0]);
    return length(p) - k[i] * k [ 4 ];"""
    LIPSCHITZ = 1.0
    EXACT = True

    def __init__(self, pick, **kw):
        super().__init__(**kw)
        self.pick = pick

    def sdf_params(self):
        return [float(self.pick), 3.0, 5.0, 7.0, 1.0]

    def sdf_numpy(self, p, k):
        return np.linalg.norm(p, axis=1) - k[int(k[0])] * k[4]

    def sdf_bounds(self):
        r = 7.0
        return (-r, -r, -r), (r, r, r)


def test_direct_params():
    print("C9 direct parameter reads")
    from fluidform.ir import wgsl_emit
    buf = wgsl_emit.PARAM_BUFFER
    got = wgsl_emit._index_params("return k[0] + k[ 1 ];", 5)
    check("indexed k reads the buffer", got == f"return {buf}[b + 5u + u32(0)] + {buf}[b + 5u + u32( 1 )];", got)
    got = wgsl_emit._index_params("return k[u32(k[2])];", 0)
    check("a nested index is rewritten inside out", got == f"return {buf}[b + 0u + u32(u32({buf}[b + 0u + u32(2)]))];", got)
    check("k passed whole keeps the copy", wgsl_emit._index_params("return PFX_f(p, k);", 0) is None)
    check("names that only contain k are left alone",
          wgsl_emit._index_params("let kk = k[0]; let s = v.k; return kk;", 0) == f"let kk = {buf}[b + 0u + u32(0)]; let s = v.k; return kk;")
    src = wgsl_emit.emit_sdf(Picker(2).to_ir()) if hasattr(wgsl_emit, "emit_sdf") else ""
    check("the emitted shape declares no private k", "var k" not in src)
    if not _wgpu():
        print("  [SKIP] wgpu unavailable")
        return
    for pick in (1, 3):
        b = Picker(pick)
        pts = RNG.uniform(-8, 8, (2000, 3))
        err = float(np.abs(np.asarray(b.evaluate(pts, backend="wgsl"), float) - b.evaluate(pts, backend="numpy")).max())
        check(f"computed index {pick}: WGSL matches NumPy", err < 1e-5, f"{err:.1e}")


class FWasher(CustomSDF):
    """The washer from one Python function (the same field as ``Washer``)."""
    LIPSCHITZ = 1.0
    EXACT = True

    def __init__(self, outer, inner, height, **kw):
        super().__init__(**kw)
        self.outer, self.inner, self.height = outer, inner, height

    def sdf_params(self):
        return (self.outer, self.inner, self.height)

    @staticmethod
    def _cyl(p, r, hh):
        d = abs(F.vec2(F.length(p.xz), p.y)) - F.vec2(r, hh)
        return F.min(F.max(d.x, d.y), 0.0) + F.length(F.max(d, 0.0))

    def sdf_formula(self, p, k):
        return F.max(self._cyl(p, k[0], k[2] * 0.5), -self._cyl(p, k[1], k[2]))

    def sdf_bounds(self):
        return (-self.outer, -self.height / 2, -self.outer), (self.outer, self.height / 2, self.outer)


class FSkinned(CustomSDF):
    """A skin inside an input shape, rippled by ``lobes`` sine terms (a static: the loop unrolls)."""

    def __init__(self, shape, skin, lobes=3, **kw):
        super().__init__(**kw)
        self.shape, self.skin, self.lobes = shape, skin, lobes

    def sdf_inputs(self):
        return (self.shape,)

    def sdf_params(self):
        return (self.skin,)

    def sdf_formula(self, p, k, shape):
        d = shape(p)
        g = 0.0
        for i in range(self.lobes):
            g = g + F.sin(p.x * (i + 1)) * F.cos(p.y * (i + 1))
        ripple = F.smoothstep(-1.0, 1.0, g) * 0.1
        return F.select(F.max(d, -(d + k[0])), d - ripple, p.z > 0.0)


def test_formula():
    print("C10 sdf_formula: one Python function")
    w, ref = FWasher(10, 5, 4, center=(1.0, 0.0, 0.0)), Washer(10, 5, 4, center=(1.0, 0.0, 0.0))
    node = w.custom_ir()
    check("the node is a Custom with traced WGSL text", isinstance(node, ir.Custom) and "return" in node.wgsl
          and "k[0]" in node.wgsl, node.wgsl.strip().splitlines()[-1])
    pts = RNG.uniform(-14, 14, (40_000, 3))
    a, b = numpy_eval.evaluate(w.to_ir(), pts), numpy_eval.evaluate(ref.to_ir(), pts)
    check("NumPy matches the WGSL-plus-NumPy washer", np.abs(a - b).max() < 1e-12, f"max diff {np.abs(a - b).max():.1e}")
    check("a second custom_ir() is the same node (nothing recompiles)",
          w.custom_ir() == node and ir.structural_key(w.to_ir()) == ir.structural_key(w.to_ir()))
    k0 = ir.structural_key(w.to_ir())
    w.outer = 12
    a2 = numpy_eval.evaluate(w.to_ir(), pts)
    check("a parameter is live: the field changes, the structure does not",
          ir.structural_key(w.to_ir()) == k0 and np.abs(a2 - a).max() > 0.5)
    w.outer = 10
    from fluidform.ir import wgsl_emit
    src = wgsl_emit.emit_nodes(w.to_ir(), "ir")
    check("the traced body reads the parameter buffer in place (no private copy of k)", "var k = array" not in src)

    ball = Sphere(center=V(0.0, 0.0, 0.0), radius=8.0)
    s = FSkinned(ball, 1.5, lobes=3)
    t3 = s.custom_ir().wgsl
    s.lobes = 2
    t2 = s.custom_ir().wgsl
    check("a Python loop on an attribute unrolls, and changing the attribute changes the text",
          t3.count("sin(") == 3 and t2.count("sin(") == 2 and "PFX_in0(p)" in t3)
    s.lobes = 3
    if not _wgpu():
        print("  [SKIP] wgpu unavailable (the NumPy-vs-WGSL and Scene checks)")
        return
    from fluidform.ir import wgsl_run
    g = wgsl_run.compile(w.to_ir()).evaluate(pts)
    check("NumPy and WGSL agree", np.abs(g - a).max() < 2e-4, f"max diff {np.abs(g - a).max():.1e}")
    a = numpy_eval.evaluate(s.to_ir(), pts)
    g = wgsl_run.compile(s.to_ir()).evaluate(pts)
    off = np.abs(pts[:, 2]) > 1e-3        # the select switches at z = 0: float32 points there may fall either side
    check("with an input, a loop, smoothstep and select: NumPy and WGSL agree",
          np.abs(g - a)[off].max() < 2e-4, f"max diff {np.abs(g - a)[off].max():.1e}")
    class Vocab(CustomSDF):          # not a distance: every function of fluidform.formula the others don't use
        def sdf_params(self):
            return (0.07,)

        def sdf_formula(self, p, k):
            u = p * k[0]                                     # within (-1, 1)
            a = F.tan(u.x) + F.asin(u.y) + F.atan(u.z) + F.acos(u.x) + F.atan2(u.y, u.z)
            b = F.log(2.0 + u.x) + F.exp(u.y) + F.pow(2.0 + u.z, 1.5) + F.sqrt(2.0 + u.x)
            c = F.sign(u.y + 0.013) + F.step(0.21, u.z) + F.fract(u.x * 3.0) + F.floor(u.y * 3.0) + F.ir_round(u.z * 3.3)
            d = F.dot(u, F.cross(u, F.vec3(0.0, 1.0, 0.0)) + F.normalize(u + 2.0)) + F.mix(u.x, u.y, 0.25)
            return a + b + c + d + F.clamp(u.x, -0.2, 0.3) + F.length(F.vec4(u, 1.0).xw)

    v = Vocab()
    a, g = numpy_eval.evaluate(v.to_ir(), pts), wgsl_run.compile(v.to_ir()).evaluate(pts)
    u = pts.astype(np.float32).astype(np.float64) * 0.07       # away from the steps (sign, step, floor, round)
    edge = np.minimum.reduce([np.abs(u[:, 1] + 0.013), np.abs(u[:, 2] - 0.21), np.abs(u[:, 0] * 3 - np.round(u[:, 0] * 3)),
                              np.abs(u[:, 1] * 3 - np.round(u[:, 1] * 3)), np.abs(u[:, 2] * 3.3 % 1.0 - 0.5)])
    ok = edge > 1e-4
    check("the rest of the vocabulary (tan, asin, atan, log, exp, pow, sign, step, fract, floor, cross ...) agrees",
          np.isfinite(a).all() and np.abs(g - a)[ok].max() < 2e-3, f"max diff {np.abs(g - a)[ok].max():.1e}")
    sc_f, sc_w = _scene([FWasher(10, 5, 4, color=(0.8, 0.3, 0.2))]), _scene([Washer(10, 5, 4, color=(0.8, 0.3, 0.2))])
    img_f = np.asarray(sc_f.render_image(samples=4))[..., :3]
    img_w = np.asarray(sc_w.render_image(samples=4))[..., :3]
    diff = float(np.abs(img_f - img_w).mean())
    check("in a Scene it draws, and the picture is the WGSL washer's",
          float(np.abs(img_f - img_f[0, 0]).max()) > 0.1 and diff < 0.01, f"mean pixel difference {diff:.4f}")
    got = sc_f.closest_point((20.0, 0.0, 0.0))
    check("closest_point: the outer wall", abs(got["dist"] - 10.0) < 1e-3, str(got["dist"]))

def test_formula_errors():
    print("C11 sdf_formula's errors")

    def raises(body, *needles, exc=F.TraceError):
        cls = type("Shape", (FWasher,), {"sdf_formula": body})
        try:
            cls(10, 5, 4).to_ir()
        except exc as e:
            return "Shape.sdf_formula" in str(e) and all(x in str(e) for x in needles), str(e)[:90]
        except Exception as e:  # the wrong kind of error
            return False, f"{type(e).__name__}: {e}"[:90]
        return False, "no error"

    check("a Python if on the point says to use select", *raises(lambda self, p, k: p.x if p.y > 0 else p.z, "select"))
    check("np.sin names the function and fluidform.formula", *raises(lambda self, p, k: np.sin(p.x), "np.sin", "fluidform.formula"))
    check("np.linalg.norm on the point says NumPy's functions run on NumPy only",
          *raises(lambda self, p, k: np.linalg.norm(p) - k[0], "fluidform.formula"))
    check("indexing the point says p.x, p.y, p.z", *raises(lambda self, p, k: p[:, 0] - k[0], "p.x"))
    check("returning a vector says a formula returns a distance", *raises(lambda self, p, k: p.xz, "distance", "vec2"))
    check("an array constant says arrays have no place in the GPU's copy",
          *raises(lambda self, p, k: p.x - np.array([1.0, 2.0]), "array"))

    class Both(FWasher):
        WGSL = "return 0.0;"
    try:
        Both(10, 5, 4).to_ir()
        check("sdf_formula and WGSL together raise", False)
    except TypeError as e:
        check("sdf_formula and WGSL together raise", "both" in str(e))

    class NpNumbers(FWasher):
        def sdf_formula(self, p, k):
            return np.float64(2.0) * p.x - np.float32(1.0) + k[0] * np.float64(0.0)
    try:
        text = NpNumbers(10, 5, 4).custom_ir().wgsl
        check("arithmetic with a NumPy number is fine", "2.0 * p.x - 1.0" in text, text.strip())
    except Exception as e:
        check("arithmetic with a NumPy number is fine", False, f"{type(e).__name__}: {e}"[:90])


if __name__ == "__main__":
    test_forms()
    test_live()
    test_operators()
    test_scene()
    test_names()
    test_analysis()
    test_refusals()
    test_inputs()
    test_direct_params()
    test_formula()
    test_formula_errors()
    failed = _results.count(False)
    print(f"\n{len(_results) - failed}/{len(_results)} checks passed")
    sys.exit(1 if failed else 0)
