"""
Tests/test_wgsl_bake.py
=======================
Taichi-only (``direct_sdf``) parts baked into grids for the WGSL renderer
(``fluidform.ir.bake``), with the Docs/DIRECT_SDF_TO_IR.md washer as the user class.

  B1  the baked field matches the class's Taichi field inside the box (to a
      cell) and stays a lower bound on it outside
  B2  a loose box is tightened to the surface before the fine pass
  B3  ``wgsl_tree``: a Native leaf under IR operators is swapped, the rest kept;
      a second call reuses the bake (same grid, same structure)
  B4  the backend check: a bounded Native is drawable, an unbounded one is not
  B5  a scene of the class path-traces as the composed (exact IR) washer does,
      and the WGSL window takes it
  B6  the path tracer marches as far as the scene reaches (the baked examples
      include a 2 m pipe row seen from 1.5 m; t_max was a fixed 1000)

Needs wgpu (skips without it). Run standalone:
    python Tests/test_wgsl_bake.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import taichi as ti

ti.init(arch=ti.gpu, offline_cache=True, log_level=ti.ERROR)

from fluidform.geometry_object import GeometryObject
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


if __name__ == "__main__":
    test_field()
    test_tighten()
    test_tree()
    test_backend()
    test_render()
    test_reach()
    failed = _results.count(False)
    print(f"\n{len(_results) - failed}/{len(_results)} checks passed")
    sys.exit(1 if failed else 0)
