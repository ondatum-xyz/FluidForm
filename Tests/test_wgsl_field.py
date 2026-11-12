"""
Tests/test_wgsl_field.py
========================
A Scene's point-cloud field (``Scene(field=PointCloudField)``) off Taichi's
renderer: field-driven lattices as ``FieldThickness`` / ``FieldBlend`` IR nodes
(``ir.scene_field.with_field``) and the field's volumetric view in the WGSL
editor overlay.

  F1  the nodes on NumPy, Taichi and WGSL match ``Scene.rendered_sdf`` (Taichi's
      renderer) for a thickness-driven gyroid and a type-driven Schwarz P; with
      the influence off they are the plain lattice; the shell and the grid
      lattice ignore the field, as the renderer does
  F2  the Field tab: strength is a parameter (same structure), influence on/off
      a structure; ``update_field`` bumps ``version``
  F3  a field-driven lattice path-traces through WGSL with the field
  F4  the window follows the Field tab and ``update_field``; a field scene opens
      the WGSL window
  F5  Show Volumetric draws the field's heat map over the scene
  F6  ``scene_sampling.sample_grid`` (exports) samples the field-driven lattice

Needs wgpu (skips without it). Run standalone:
    python Tests/test_wgsl_field.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import taichi as ti

ti.init(arch=ti.gpu, offline_cache=True, log_level=ti.ERROR)

from fluidform.field import PointCloudField
from fluidform.infills import GridLattice, Gyroid, GyroidShell, SchwarzP
from fluidform.ir import nodes as n, numpy_eval, scene_field, taichi_lower
from fluidform.point_cloud import PointCloud
from fluidform.primitives import Box
from fluidform.scene_renderer import Scene

_results = []
RNG = np.random.default_rng(0)
V = lambda *a: ti.Vector([float(x) for x in a])


def check(name, ok, detail=""):
    _results.append(bool(ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def _wgpu():
    try:
        from fluidform.ir import wgsl_run
        return wgsl_run.available()
    except Exception:
        return False


def _field(scale=6.0):
    pc = PointCloud(max_points=300, center=(0, 0, 0))
    pts = (RNG.standard_normal((300, 3)) * scale).astype(np.float32)
    pc.load_from_numpy(pts, np.ones((300, 3), np.float32))
    f = PointCloudField(res=(32, 32, 32), bounds_min=(-20, -20, -20), bounds_max=(20, 20, 20), sigma=2.0)
    f.update_field(pc.points, pc.current_count[None])
    return f, pc


def _rendered(sc, pts):
    sc.sync_objects_to_gpu()
    sc._build_bvh()
    sc.sync_uniforms()

    @ti.kernel
    def k(p: ti.types.ndarray(dtype=ti.math.vec3, ndim=1), out: ti.types.ndarray(dtype=ti.f32, ndim=1)):
        for i in range(p.shape[0]):
            out[i] = sc.rendered_sdf(p[i])

    out = np.empty(len(pts), np.float32)
    k(pts, out)
    return out


def test_nodes():
    print("F1 the nodes vs Taichi's renderer")
    fld, _ = _field()
    pts = RNG.uniform(-15, 15, (4000, 3)).astype(np.float32)
    cases = [("thickness-driven gyroid", Gyroid(period=6.0, thickness=0.4, center=V(1, 0.5, -0.5)).set_field_driven(), n.FieldThickness),
             ("type-driven Schwarz P", SchwarzP(period=7.0, thickness=0.3).set_field_type_driven(), n.FieldBlend),
             ("shell (not driven)", GyroidShell(period=6.0, thickness=0.5).set_field_driven(), n.Transform),
             ("grid lattice (not driven)", GridLattice(period=5.0, thickness=0.5).set_field_driven(), n.Transform)]
    for name, obj, kind in cases:
        sc = Scene(name="f", res=(64, 40), objects=[obj], headless=True, field=fld)
        want = _rendered(sc, pts)
        tree = scene_field.with_field(obj.to_ir(), sc)
        errs = [np.abs(numpy_eval.evaluate(tree, pts.astype(np.float64)) - want).max(),
                np.abs(taichi_lower.compile(tree).evaluate(pts) - want).max()]
        if _wgpu():
            from fluidform.ir import wgsl_run
            errs.append(np.abs(wgsl_run.WgslScene([tree]).evaluate(pts)[0] - want).max())
        check(f"{name}: {kind.__name__}, matches on every backend", type(tree) is kind and max(errs) < 1e-4,
              " ".join(f"{e:.1e}" for e in errs))
    obj = Gyroid(period=6.0, thickness=0.4).set_field_driven()
    sc = Scene(name="f", res=(64, 40), objects=[obj], headless=True, field=fld)
    sc.enable_field_influence[None] = 0
    off = scene_field.with_field(obj.to_ir(), sc)
    plain = Gyroid(period=6.0, thickness=0.4).to_ir()
    d = np.abs(numpy_eval.evaluate(off, pts.astype(np.float64)) - numpy_eval.evaluate(plain, pts.astype(np.float64))).max()
    check("influence off: the plain lattice (and Taichi agrees)", off.field is None and d < 1e-9
          and np.abs(_rendered(sc, pts) - numpy_eval.evaluate(off, pts.astype(np.float64))).max() < 1e-4, f"{d:.1e}")


def test_state():
    print("F2 the Field tab and update_field")
    fld, pc = _field()
    obj = Gyroid(period=6.0, thickness=0.4).set_field_driven()
    sc = Scene(name="f", res=(64, 40), objects=[obj], headless=True, field=fld)
    a = scene_field.with_field(obj.to_ir(), sc)
    sc.field_influence_strength[None] = 0.5
    b = scene_field.with_field(obj.to_ir(), sc)
    check("strength: a parameter", n.structural_key(a) == n.structural_key(b) and b.strength == 0.5)
    sc.enable_field_influence[None] = 0
    c = scene_field.with_field(obj.to_ir(), sc)
    check("influence off: another structure", n.structural_key(c) != n.structural_key(a))
    v0 = fld.version
    fld.update_field(pc.points, pc.current_count[None])
    check("update_field bumps version", fld.version == v0 + 1)


def _scene(fld, objs=None, res=(160, 100)):
    from fluidform.geometry_object import Material
    g = Gyroid(period=5.0, thickness=0.35).set_field_driven()
    obj = Box(center=V(0, 0, 0), bounds=V(9, 9, 9)).intersection(g)
    obj.material = Material(color=V(0.15, 0.15, 0.15), metallic=0.0, roughness=0.6, alpha=1.0)
    from fluidform.scene_renderer import Camera
    return Scene(name="f", res=res, objects=objs or [obj], headless=True, field=fld,
                 camera=Camera(pos=(22.0, 16.0, 26.0), target=(0.0, 0.0, 0.0)))


def test_render():
    print("F3 a field-driven lattice through the WGSL path tracer")
    # (Taichi's own path tracer is no reference here: it draws a lattice inside CSG
    # through its IR entries, which never had the field; F1 checks the field against
    # its rendered_sdf, which has it)
    if not _wgpu():
        print("  [SKIP] wgpu unavailable")
        return
    fld, _ = _field()
    sc = _scene(fld)
    blocks = lambda im: im.reshape(20, 5, 32, 5, 3).mean(axis=(1, 3))   # 5x5 means: the noise averages out
    w = blocks(sc.render_image(samples=16, seed=0, backend="wgsl"))
    w2 = blocks(sc.render_image(samples=16, seed=1, backend="wgsl"))
    sc.enable_field_influence[None] = 0
    plain = blocks(sc.render_image(samples=16, seed=0, backend="wgsl"))
    noise, e = np.abs(w - w2).mean(), np.abs(w - plain).mean()
    check("the field changes the picture, well past the noise", e > 3 * noise, f"{e:.4f} vs noise {noise:.4f}")


def test_window():
    print("F4 the window follows the field")
    if not _wgpu():
        print("  [SKIP] wgpu unavailable")
        return
    import test_wgsl_viewer as TV
    fld, pc = _field()
    sc0 = _scene(fld)
    from fluidform import viewer
    check("a field scene is one the WGSL window draws", viewer.unsupported(sc0) is None)
    sc, win, vw = TV._scene(sc0.objects)
    # TV._scene builds its own Scene: give it the field (as Scene(field=...) does)
    sc.field_obj, sc.has_field = fld, True
    sc._scene_dirty = True
    TV._frame(sc, win, 2)
    tree = vw.sync.ws.layout.trees[0]
    check("the window's tree has the field", any(isinstance(x, n.FieldThickness) and x.field is not None for x in n.walk(tree)))
    sc.field_influence_strength[None] = 0.5
    vw._view_t = -1e9            # the next frame polls the Taichi fields
    vw._full_t = -1e9
    sess = vw.session
    TV._frame(sc, win, 2)
    ft = [x for x in n.walk(vw.sync.ws.layout.trees[0]) if isinstance(x, n.FieldThickness)][0]
    check("strength: no new session", vw.session is sess and abs(ft.strength - 0.5) < 1e-6, f"{ft.strength}")
    sc.enable_field_influence[None] = 0
    vw._view_t = vw._full_t = -1e9
    TV._frame(sc, win, 2)
    ft = [x for x in n.walk(vw.sync.ws.layout.trees[0]) if isinstance(x, n.FieldThickness)][0]
    check("influence off: rebuilt without the field", ft.field is None)


def test_volume():
    print("F5 Show Volumetric")
    if not _wgpu():
        print("  [SKIP] wgpu unavailable")
        return
    fld, _ = _field(scale=4.0)
    sc = _scene(fld, objs=[Box(center=V(0, -30, 0), bounds=V(1, 1, 1))])
    off = sc.render_image(samples=4, seed=0, backend="wgsl")
    sc.show_field_volumetric[None] = 1
    sc.field_viz_density[None] = 1.0
    on = sc.render_image(samples=4, seed=0, backend="wgsl")
    tint = (on - off)
    colored = np.mean(np.abs(tint).max(axis=2) > 0.1)
    check("the heat map shows", colored > 0.05, f"{100 * colored:.0f}% of the image")
    check("as Taichi's heat-map colours (blue/green/red, no grey)", np.mean(np.ptp(on, axis=2)[np.abs(tint).max(axis=2) > 0.1]) > 0.1)


def test_sampling():
    print("F6 scene sampling")
    fld, _ = _field()
    sc = _scene(fld)
    from fluidform import scene_sampling
    g = scene_sampling.sample_grid(sc, (-6.0, -6.0, -6.0), 0.5, (25, 25, 25), backend="numpy")
    ax = np.arange(25) * 0.5 - 6.0
    pts = np.stack(np.meshgrid(ax, ax, ax, indexing="ij"), -1).reshape(-1, 3).astype(np.float32)
    want = _rendered(sc, pts).reshape(25, 25, 25)
    check("matches Taichi's renderer", g is not None and np.abs(g - want).max() < 1e-4,
          "" if g is None else f"{np.abs(g - want).max():.1e}")


if __name__ == "__main__":
    if "--only" in sys.argv:
        globals()[sys.argv[-1]]()
        sys.exit(_results.count(False) > 0)
    test_nodes()
    test_state()
    test_render()
    test_window()
    test_volume()
    test_sampling()
    failed = _results.count(False)
    print(f"\n{len(_results) - failed}/{len(_results)} checks passed")
    sys.exit(1 if failed else 0)
