"""
Tests/test_wgsl_bake.py
=======================
Taichi-only (``direct_sdf``) parts baked into grids for the WGSL renderer
(``fluidform.ir.bake``), with the Docs/DIRECT_SDF_TO_IR.md washer as the user class.

  B1  the baked field matches the class's Taichi field inside the box (to a
      cell) and stays a lower bound on it outside
  B2  a loose box is tightened to the surface before the fine pass; a box the
      part reaches past is grown on those sides (the box's face would draw as a wall)
  B3  ``wgsl_tree``: a Native leaf under IR operators is swapped, the rest kept;
      a second call reuses the bake (same grid, same structure)
  B4  the backend check: a bounded Native is drawable, an unbounded one is not
  B9  ``set_sdf_bounds`` is the box a class with no grid_min / grid_max bakes over, and
      is dropped when the object moves or its SDF changes
  B5  a scene of the class path-traces as the composed (exact IR) washer does,
      and the WGSL window takes it
  B6  the path tracer marches as far as the scene reaches (the baked examples
      include a 2 m pipe row seen from 1.5 m; t_max was a fixed 1000)
  B7  a ``get_material`` override (the micromixer's CFD colouring) baked as a
      paint: its colours at the grid, the cache, and the render's red-to-blue grade
      following the column (the override grades along x)
  B8  glass that overlaps an opaque part keeps its tint: baking two parts that
      touch (a fluid in a channel) shrinks the thin one and grows the other, so
      a ray in the glass meets the wall before the glass's own surface. A blue
      rod 0.02 wider than its bore shows at least as much blue as one that
      fits, in the path tracer and the window's glass shading

Needs wgpu (skips without it). Run standalone:
    python Tests/test_wgsl_bake.py
"""
import dataclasses
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import taichi as ti

ti.init(arch=ti.gpu, offline_cache=True, log_level=ti.ERROR)

from fluidform.geometry_object import GeometryObject, Material
from fluidform.ir import bake, nodes as n, numpy_eval, taichi_lower
from fluidform.primitives import Cylinder, Sphere

_results = []
RNG = np.random.default_rng(11)
C = (1.0, 0.5, -0.5)


def check(name, ok, detail=""):
    _results.append(bool(ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


@ti.data_oriented
class Washer(GeometryObject):
    """The guide's direct_sdf washer."""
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


@ti.data_oriented
class Blob(GeometryObject):
    """A direct_sdf class with no box at all: no center, hint or grid attributes."""
    direct_sdf = True

    @ti.func
    def SDF(self, p):
        return p.norm() - 1.0


@ti.data_oriented
class Graded(Washer):
    """The washer, red at -x grading to blue at +x."""

    @ti.func
    def get_material(self, p: ti.math.vec3) -> Material:
        m = self.material
        t = ti.math.clamp((p.x - self.center[0]) / (2.0 * self.outer) + 0.5, 0.0, 1.0)
        m.color = ti.Vector([0.9, 0.15, 0.1]) * (1.0 - t) + ti.Vector([0.1, 0.2, 0.9]) * t
        return m


@ti.data_oriented
class _Uniform(Washer):
    """An override that returns the base material everywhere (as a class that
    colours only some of its parts does for the rest)."""

    @ti.func
    def get_material(self, p: ti.math.vec3) -> Material:
        return self.material


def _washer():
    return Washer(1.2, 0.6, 0.8, center=ti.Vector(list(C)))


def _composed():
    c = ti.Vector(list(C))
    return Cylinder(1.2, 0.8, center=c).subtraction(Cylinder(0.6, 1.6, center=c), k=0)


def _class_field(obj, pts):
    return taichi_lower.compile(obj.to_ir()).evaluate(pts)


def test_field():
    print("B1 the baked field")
    w = _washer()
    tree = bake.wgsl_tree(w)
    check("the Native became a grid", isinstance(tree, n.GridSDF))
    h = 1.0 / min(tree.gscale)
    lo, hi = np.asarray(tree.gmin), np.asarray(tree.gmax)
    pts = RNG.uniform(lo, hi, (20000, 3)).astype(np.float32)
    err = np.abs(numpy_eval.evaluate(tree, pts) - _class_field(w, pts))
    check("inside the box: within a cell", err.max() < h, f"max {err.max():.4f}, cell {h:.4f}")
    far = RNG.uniform(-8, 8, (20000, 3)).astype(np.float32)
    far = far[np.any((far < lo) | (far > hi), axis=1)]
    gap = numpy_eval.evaluate(tree, far) - _class_field(w, far)
    check("outside: a lower bound", gap.max() <= 1e-4, f"max over {gap.max():.2e}")


def test_tighten():
    print("B2 a loose box")
    w = _washer()
    native = w.to_ir()
    g = bake.bake(native, np.full(3, -40.0), np.full(3, 40.0))
    lo, hi = np.asarray(g.gmin), np.asarray(g.gmax)
    want_lo, want_hi = np.array(C) - (1.2, 0.4, 1.2), np.array(C) + (1.2, 0.4, 1.2)
    h = 1.0 / min(g.gscale)
    check("the box holds the washer", (lo <= want_lo).all() and (hi >= want_hi).all())
    check("and not much more", (want_lo - lo).max() < 4.0 and (hi - want_hi).max() < 4.0,
          f"{np.round(lo, 2)} .. {np.round(hi, 2)}")
    check("so the cells are fine", h < 0.05, f"cell {h:.4f}")
    g = bake.bake(native, np.array(C) - (1.2, 0.4, 1.2), np.array(C) + (0.3, 0.4, 1.2))   # +x short by 0.9
    lo, hi = np.asarray(g.gmin), np.asarray(g.gmax)
    check("a box the part reaches past grows to hold it", (hi >= want_hi).all() and (lo <= want_lo).all()
          and g.margin > 0.0 and not bake._faces_reached(g.grid.array()).any(),
          f"{np.round(lo, 2)} .. {np.round(hi, 2)}, margin {g.margin:.3f}")
    pts = RNG.uniform(lo, hi, (4000, 3))
    err = np.abs(numpy_eval.evaluate(g, pts) - taichi_lower.compile(native).evaluate(pts.astype(np.float32)))
    h = 1.0 / min(g.gscale)
    check("and inside it the field is the washer's, not a wall", float(err.max()) < h, f"max {err.max():.4f}, cell {h:.4f}")


def test_tree():
    print("B3 wgsl_tree")
    s = Sphere(center=ti.Vector([C[0], C[1] + 1.0, C[2]]), radius=0.5)
    obj = s.union(_washer(), k=0.1)
    tree = bake.wgsl_tree(obj)
    kinds = [type(nd).__name__ for nd in n.walk(tree)]
    check("Native swapped, IR kept", "Native" not in kinds and "GridSDF" in kinds and "Sphere" in kinds, str(kinds))
    again = bake.wgsl_tree(obj)
    g1 = [nd.grid for nd in n.walk(tree) if isinstance(nd, n.GridSDF)]
    g2 = [nd.grid for nd in n.walk(again) if isinstance(nd, n.GridSDF)]
    check("the bake is reused", g1 == g2 and n.structural_key(tree) == n.structural_key(again))
    g = next((nd for nd in n.walk(tree) if isinstance(nd, n.GridSDF)), None)
    lo, hi = (np.asarray(g.gmin), np.asarray(g.gmax)) if g else (np.zeros(3), np.zeros(3))
    pts = RNG.uniform(lo, hi, (5000, 3)).astype(np.float32)   # outside it the grid is only a lower bound
    exact = numpy_eval.evaluate(Sphere(center=ti.Vector([C[0], C[1] + 1.0, C[2]]), radius=0.5).union(_composed(), k=0.1).to_ir(), pts)
    err = np.abs(numpy_eval.evaluate(tree, pts) - exact)
    check("the union's field in the grid's box", err.max() < 1.0 / min(g.gscale) if g else False,
          f"max {err.max():.4f}")


class _FakeScene:
    has_field = False

    def __init__(self, objs):
        self.objects = objs


def test_backend():
    print("B4 the backend check")
    from fluidform import viewer
    check("a bounded Native is drawable", viewer.unsupported(_FakeScene([_washer()])) is None)
    why = viewer.unsupported(_FakeScene([Blob()]))
    check("an unbounded one is not", why is not None and "Blob" in why, why)


@ti.data_oriented
class _Placed(Blob):
    """A box-less class with a position, so a certificate has a placement to go stale."""

    def __init__(self):
        super().__init__()
        self.center = ti.Vector([0.0, 0.0, 0.0])


def test_certificate():
    print("B9 set_sdf_bounds is the bake's box")
    from fluidform import viewer
    b = Blob()
    check("a class with no box is unbounded", bool(bake.unbounded(b, b.to_ir())))
    b.set_sdf_bounds((-1.2, -1.2, -1.2), (1.2, 1.2, 1.2))
    check("a declared world box bounds it", not bake.unbounded(b, b.to_ir()) and viewer.unsupported(_FakeScene([b])) is None)
    lo, hi = bake.box(b, b.to_ir(), True)
    check("the bake's box is the declared one", np.allclose(lo, -1.2) and np.allclose(hi, 1.2), f"{lo} {hi}")
    tree = bake.wgsl_tree(b)
    check("the Native is baked to a grid", not bake.natives(tree) and any(isinstance(t, n.GridSDF) for t in _walk(tree)))
    pts = RNG.uniform(-0.99, 0.99, (4000, 3))        # inside the box once it is tightened to the surface
    exact = np.linalg.norm(pts, axis=1) - 1.0
    got = numpy_eval.evaluate(tree, pts)
    cell = 2.4 / 200
    check("the baked field is the sphere's to a cell where the box holds it", np.abs(got - exact).max() < 2 * cell,
          f"max {np.abs(got - exact).max():.4f} (cell {cell:.4f})")
    far = RNG.uniform(-3.0, 3.0, (4000, 3))
    far = far[np.abs(far).max(axis=1) > 1.3]
    check("and a lower bound outside it", bool((numpy_eval.evaluate(tree, far) <= np.linalg.norm(far, axis=1) - 1.0 + 1e-4).all()))
    w = _washer()
    w.set_sdf_bounds((-9, -9, -9), (9, 9, 9))
    lo, hi = bake.box(w, w.to_ir(), True)
    check("grid_min / grid_max win over a certificate", np.allclose(lo, np.array(C) + [-1.2, -0.4, -1.2]) and np.allclose(hi, np.array(C) + [1.2, 0.4, 1.2]), f"{lo} {hi}")
    p = _Placed()
    p.set_sdf_bounds((-1.2, -1.2, -1.2), (1.2, 1.2, 1.2))
    ok_before = not bake.unbounded(p, p.to_ir())
    p.center = ti.Vector([5.0, 0.0, 0.0])
    check("moving the object drops the certificate", ok_before and bool(bake.unbounded(p, p.to_ir())))
    s = Blob()
    s.set_sdf_bounds((-1.2, -1.2, -1.2), (1.2, 1.2, 1.2))
    s.SDF = Sphere(center=[0.0, 0.0, 0.0], radius=1.0).SDF
    check("so does replacing its SDF", bool(bake.unbounded(s, s.to_ir())))


def _walk(t):
    yield t
    for c in getattr(t, "CHILDREN", ()):
        v = getattr(t, c)
        for x in (v if isinstance(v, (list, tuple)) else [v]):
            if x is not None:
                yield from _walk(x)


def test_render():
    print("B5 rendering")
    try:
        from fluidform.ir import wgsl_run
        if not wgsl_run.available():
            raise RuntimeError
    except Exception:
        print("  [SKIP] wgpu unavailable")
        return
    from fluidform.scene_renderer import Camera, Scene
    cam = Camera(pos=(4.0, 3.5, -5.0), target=C)
    from fluidform.geometry_object import Material
    imgs = []
    for obj in (_washer(), _composed()):
        obj.material = Material(color=ti.Vector([0.1, 0.1, 0.1]), metallic=0.0, roughness=0.5, alpha=1.0)  # stands out
        sc = Scene(name="b", res=(160, 100), camera=cam, objects=[obj], headless=True)
        imgs.append(sc.render_image(samples=32, seed=0, backend="wgsl"))
    cover = np.mean(np.abs(imgs[1] - imgs[1][0, 0]).max(axis=2) > 0.2)
    check("the washer is in view", cover > 0.1, f"{100 * cover:.0f}% of the image")
    d = np.abs(imgs[0] - imgs[1])
    check("the class renders as the composed washer", d.mean() < 0.01 and np.mean(d.max(axis=2) > 0.1) < 0.01,
          f"mean {d.mean():.4f}, {100 * np.mean(d.max(axis=2) > 0.1):.2f}% px off by > 0.1")
    import test_wgsl_viewer as TV
    sc, win, vw = TV._scene([_washer()])
    TV._frame(sc, win, 3)
    check("the WGSL window takes it", vw.session.samples_per_pixel > 0)


def test_reach():
    print("B6 a scene past 1000 units")
    try:
        from fluidform.ir import wgsl_run
        if not wgsl_run.available():
            raise RuntimeError
    except Exception:
        print("  [SKIP] wgpu unavailable")
        return
    from fluidform.geometry_object import Material
    from fluidform.scene_renderer import Scene
    s = Sphere(center=ti.Vector([1800.0, 0.0, 0.0]), radius=300.0)   # nearest point 1500 away
    s.material = Material(color=ti.Vector([0.1, 0.1, 0.1]), metallic=0.0, roughness=0.5, alpha=1.0)
    sc = Scene(name="far", res=(80, 50), objects=[s], headless=True)
    img = sc.render_image(samples=4, camera=((0.0, 0.0, 0.0), (1800.0, 0.0, 0.0)), backend="wgsl")
    cover = np.mean(np.abs(img - img[0, 0]).max(axis=2) > 0.2)
    check("a sphere 1500 units away is drawn", cover > 0.05, f"{100 * cover:.1f}% of the image")


def test_paint():
    print("B7 a get_material override")
    g = Graded(1.2, 0.6, 0.8, center=ti.Vector(list(C)))
    g.material = Material(color=ti.Vector([0.5, 0.5, 0.5]), alpha=1.0, roughness=0.6)
    check("an override is found, the plain class has none", bake.custom_material(g) and not bake.custom_material(_washer()))
    q = bake.paint(g)
    nx, ny, nz = q.image.shape[:3]
    xs = np.linspace(q.lo[0], q.hi[0], nx)
    t = np.clip((xs - C[0]) / 2.4 + 0.5, 0.0, 1.0)
    want = np.outer(1 - t, [0.9, 0.15, 0.1]) + np.outer(t, [0.1, 0.2, 0.9])
    got = q.image[:, ny // 2, nz // 2, 0, :3]
    check("the colour at the grid is the override's", np.abs(got - want).max() < 1e-5
          and np.allclose(q.image[..., 1, 3], 0.6) and np.allclose(q.image[..., 2, 0], 1.0),
          f"max {np.abs(got - want).max():.2e}")
    check("the box holds the part", all(q.lo[i] <= C[i] - 1.2 and q.hi[i] >= C[i] + 1.2 for i in (0, 2)), f"{q.lo} {q.hi}")
    check("a second call reuses it", bake.paint(g) is q)
    g.material = Material(color=ti.Vector([0.5, 0.5, 0.5]), alpha=1.0, roughness=0.2)
    q2 = bake.paint(g)
    check("a new base material re-bakes", q2 is not q and np.allclose(q2.image[..., 1, 3], 0.2))
    check("an override that never varies gives no paint", bake.paint(_Uniform(1.2, 0.6, 0.8)) is None)
    try:
        from fluidform.ir import wgsl_run
        if not wgsl_run.available():
            raise RuntimeError
    except Exception:
        print("  [SKIP] wgpu unavailable")
        return
    from fluidform.scene_renderer import Camera, Scene
    sc = Scene(name="p", res=(160, 100), objects=[g], headless=True, camera=Camera((C[0], C[1] + 3, C[2] + 4), C))
    sc.show_bbox = sc.show_floor = False
    a = sc.render_image(samples=16, backend="wgsl")
    part = np.abs(a - a[0, 0]).max(axis=2) > 0.05
    left, right = a[:, :60][part[:, :60]], a[:, 100:][part[:, 100:]]
    check("rendered: red on the left, blue on the right", left[:, 0].mean() > left[:, 2].mean() + 0.1
          and right[:, 2].mean() > right[:, 0].mean() + 0.1)
    # the grade runs along x (Graded.get_material): blue-minus-red climbs steadily with the column
    cols = np.nonzero(part)[1].astype(np.float64)
    grade = (a[..., 2] - a[..., 0])[part]
    corr = float(np.corrcoef(cols, grade)[0, 1])
    check("and the grade follows the column across the part", corr > 0.9, f"correlation {corr:.3f} over {part.sum()} px")


def test_overlap():
    print("B8 glass overlapping an opaque part")
    try:
        from fluidform.ir import wgsl_run
        if not wgsl_run.available():
            raise RuntimeError
    except Exception:
        print("  [SKIP] wgpu unavailable")
        return
    from fluidform.ir.from_scene import wgsl_inputs
    from fluidform.primitives import Box
    from fluidform.scene_renderer import Camera, Scene
    blue = {}
    for r in (0.6, 0.62):
        o = ti.Vector([0.0, 0.0, 0.0])
        steel = Box(center=o, bounds=ti.Vector([1.5, 1.0, 1.5])).subtraction(Cylinder(0.6, 3.0, center=o), k=0)
        steel.material = Material(color=ti.Vector([0.6, 0.63, 0.68]), alpha=1.0, metallic=1.0, roughness=0.38)
        rod = Cylinder(r, 2.0, center=o)
        rod.material = Material(color=ti.Vector([0.04, 0.5, 1.0]), alpha=0.45, roughness=0.0, ior=1.33)
        eye, at = (0.0, 3.5, 2.2), (0.0, 0.6, 0.0)
        sc = Scene(name="rod", res=(160, 100), camera=Camera(eye, at), objects=[rod, steel], headless=True)
        sc.show_bbox = sc.show_floor = False
        path = sc.render_image(samples=32, seed=0, backend="wgsl")
        ws, mats, lights, env = wgsl_inputs(sc)
        # lit by the backdrop (light_color None): the steel bore seen through the overlapping
        # glass is a mirror, and Classic's dark light environment (#255) would leave it near
        # black, its blue tint under the fixed threshold; this check is about the overlap, not the theme
        env = dataclasses.replace(env, light_color=None, light_zenith=None)
        shade = ws.render(np.array(eye), np.array(at), mats, lights, env, (160, 100),
                          glass=True, shadows=True, max_bounces=4)
        blue[r] = [int((im[..., 2] - im[..., 0] > 0.2).sum()) for im in (path, shade)]
    for k, kind in enumerate(("path tracer", "glass shading")):
        fit, over = blue[0.6][k], blue[0.62][k]
        check(f"{kind}: the overlapping rod is as blue as the fitted one", fit > 200 and over >= 0.9 * fit,
              f"{over} vs {fit} blue px")


if __name__ == "__main__":
    test_field()
    test_tighten()
    test_tree()
    test_backend()
    test_certificate()
    test_render()
    test_reach()
    test_paint()
    test_overlap()
    failed = _results.count(False)
    print(f"\n{len(_results) - failed}/{len(_results)} checks passed")
    sys.exit(1 if failed else 0)
