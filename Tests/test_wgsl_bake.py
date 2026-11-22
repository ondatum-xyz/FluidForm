"""
Tests/test_wgsl_bake.py
=======================
What the WGSL renderer still bakes (``fluidform.ir.bake``), and the scene reach.
Shapes are never baked from Taichi any more (a user ``direct_sdf`` class raises,
plan step 5); a class's ``get_material`` override still is.

  B6  the path tracer marches as far as the scene reaches (the baked examples
      include a 2 m pipe row seen from 1.5 m; t_max was a fixed 1000)
  B7  a ``get_material`` override (the micromixer's CFD colouring) baked as a
      paint: its colours at the grid, the cache, and the render's red-to-blue grade
      following the column (the override grades along x)
  B8  glass that overlaps an opaque part keeps its tint: a blue rod 0.02 wider
      than its bore shows at least as much blue as one that fits, in the path
      tracer and the window's glass shading

Needs wgpu for the renders (skips without it). Run standalone:
    python Tests/test_wgsl_bake.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import taichi as ti

ti.init(arch=ti.gpu, offline_cache=True, log_level=ti.ERROR)

from fluidform.geometry_object import Material
from fluidform.ir import bake
from fluidform.primitives import Cylinder, Sphere

_results = []
C = (1.0, 0.5, -0.5)


def check(name, ok, detail=""):
    _results.append(bool(ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


@ti.data_oriented
class Graded(Cylinder):
    """A cylinder, red at -x grading to blue at +x."""

    @ti.func
    def get_material(self, p: ti.math.vec3) -> Material:
        m = self.material
        t = ti.math.clamp((p.x - self.center[0]) / (2.0 * self.radius) + 0.5, 0.0, 1.0)
        m.color = ti.Vector([0.9, 0.15, 0.1]) * (1.0 - t) + ti.Vector([0.1, 0.2, 0.9]) * t
        return m


@ti.data_oriented
class _Uniform(Cylinder):
    """An override that returns the base material everywhere (as a class that
    colours only some of its parts does for the rest)."""

    @ti.func
    def get_material(self, p: ti.math.vec3) -> Material:
        return self.material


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
    g = Graded(1.2, 0.8, center=ti.Vector(list(C)))
    g.material = Material(color=ti.Vector([0.5, 0.5, 0.5]), alpha=1.0, roughness=0.6)
    check("an override is found, the plain class has none", bake.custom_material(g) and not bake.custom_material(Cylinder(1.2, 0.8)))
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
    check("an override that never varies gives no paint", bake.paint(_Uniform(1.2, 0.8)) is None)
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
        # This is about where the rays go, not how bright the lighting is: the
        # blue test below is an absolute colour difference, so give it the
        # bright, backdrop-lit scene it was tuned on (Classic's own lighting is
        # dimmer since issue #255).
        sc.set_light_env(1.0)
        sc.set_skylight(intensity=0.4)
        path = sc.render_image(samples=32, seed=0, backend="wgsl")
        ws, mats, lights, env = wgsl_inputs(sc)
        shade = ws.render(np.array(eye), np.array(at), mats, lights, env, (160, 100),
                          glass=True, shadows=True, max_bounces=4)
        blue[r] = [int((im[..., 2] - im[..., 0] > 0.2).sum()) for im in (path, shade)]
    for k, kind in enumerate(("path tracer", "glass shading")):
        fit, over = blue[0.6][k], blue[0.62][k]
        check(f"{kind}: the overlapping rod is as blue as the fitted one", fit > 200 and over >= 0.9 * fit,
              f"{over} vs {fit} blue px")


if __name__ == "__main__":
    test_reach()
    test_paint()
    test_overlap()
    failed = _results.count(False)
    print(f"\n{len(_results) - failed}/{len(_results)} checks passed")
    sys.exit(1 if failed else 0)
