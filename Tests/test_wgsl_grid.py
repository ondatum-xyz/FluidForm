"""
Tests/test_wgsl_grid.py
=======================
The scene's baked grid in the WGSL renderer (Docs/plans/baked_grid_wgsl.md,
step 2): ``WgslScene(trees, grid=scene_grid(scene), grid_store=scene.grid_store)``.

  W1  layout: the grid is object len(trees); grid-only marches the grid alone,
      the analytic layer marches it with every object; the objects' own tree
      (the owner query) follows the marched one; no grid leaves it as before
  W2  the field: the grid where Taichi samples it, the box distance plus a
      voxel outside it; with the analytic layer the minimum with the objects
  W3  a grid hit takes the nearest object's material (two colours)
  W4  grid normals: a face lit head-on shades as the analytic face does
  W5  a cached, unedited scene path-traces as the analytic scene does, and an
      edited one as Taichi's grid render (whose grid shading is grainy, so
      the tolerance is wider)
  W6  edits: new samples and a new box re-render without a recompile
  W7  the device grants the 10 storage buffers the path kernel binds

Needs wgpu (skips without it). Run standalone:
    python Tests/test_wgsl_grid.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import taichi as ti

ti.init(arch=ti.gpu, offline_cache=True, log_level=ti.ERROR)

from fluidform.grid_store import scene_grid
from fluidform.primitives import Box, Sphere
from fluidform.scene_renderer import Scene
from fluidform.scene_sampling import grid_values

_results = []


def check(name, ok, detail=""):
    _results.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


V = lambda *a: ti.Vector([float(x) for x in a])
CAM, TGT = (3.0, 2.2, -4.5), (0.3, 0.0, 0.0)


def _objects():
    return [Box(center=V(0, 0, 0), bounds=V(1.0, 0.6, 0.8)), Sphere(center=V(1.2, 0.4, 0.0), radius=0.5)]


def _scene(edit=None, sdf_cache=False, res=(64, 64)):
    objs = _objects()
    sc = Scene(name="g", res=res, objects=objs, background_color=[0.1, 0.1, 0.12], headless=True,
               sdf_cache=sdf_cache)
    sc.sync_objects_to_gpu()
    if edit:
        edit(sc)
    sc._ensure_grid_clean()
    return sc, objs


def _shading(sc, objs):
    from fluidform.ir.wgsl_scene import Environment, Light, Material
    sc.sync_uniforms()
    u = sc.uniforms[None]
    g = lambda v: tuple(float(x) for x in (v.to_numpy() if hasattr(v, "to_numpy") else v))
    lights = [Light(g(sc.lights[i].pos), g(sc.lights[i].color), float(sc.lights[i].intensity),
                    int(sc.lights[i].type)) for i in range(sc.num_lights)]
    env = Environment(g(u.bg_color), g(u.sky_zenith_color), bool(u.use_gradient),
                      bool(u.skylight_enabled), g(u.skylight_color), float(u.skylight_intensity))
    mats = [Material(g(o.material.color), float(o.material.metallic), float(o.material.roughness),
                     float(o.material.emissivity), g(o.material.radiance), float(o.material.alpha),
                     float(o.material.ior)) for o in objs]
    return mats, lights, env


def _wgsl(wgsl_run, sc, objs, analytic=None):
    gr = scene_grid(sc)
    if gr is not None and analytic is not None:
        gr.analytic = analytic
    trees = [o.to_ir() for o in objs]
    if gr is None:
        return wgsl_run.WgslScene(trees)
    return wgsl_run.WgslScene(trees, grid=gr, grid_store=sc.grid_store)


def test_layout(wgsl_run):
    print("W1 layout")
    sc, objs = _scene(lambda s: s.offset(0.15))
    ws = _wgsl(wgsl_run, sc, objs)
    L = ws.layout
    check("the grid is object len(trees), with an OBJ row of its own",
          L.grid_obj == 2 and L.n_objects == 3 and int(L.obj_table[2, 0]) == L.grid_group)
    leaves = lambda rows: sorted(int(r[7]) for r in rows.view(np.int32) if r[3] < 0)
    check("grid-only marches the grid alone", leaves(L.nodes[:L.n_nodes]) == [2] and L.n_unbounded == 0)
    check("the objects' own tree follows it", L.resolve_root == L.n_nodes
          and leaves(L.nodes[L.n_nodes:]) == [0, 1])
    wa = _wgsl(wgsl_run, sc, objs, analytic=True)
    check("the analytic layer marches the grid and every object",
          leaves(wa.layout.nodes[:wa.layout.n_nodes]) == [0, 1, 2])
    plain = wgsl_run.WgslScene([o.to_ir() for o in objs])
    check("no grid: no owner tree, the config as before",
          plain.layout.resolve_root == -1 and plain._cfg()[37] == -1 and plain.layout.n_objects == 2)


def test_field(wgsl_run):
    print("W2 the field")
    sc, objs = _scene(lambda s: s.offset(0.15))
    gr = scene_grid(sc)
    ws = _wgsl(wgsl_run, sc, objs)
    rng = np.random.default_rng(1)
    lo, hi = np.array(gr.lo), np.array(gr.hi)
    inside = (lo + rng.random((4000, 3)) * (hi - lo)).astype(np.float32)
    d, ids = ws.evaluate(inside)
    want = grid_values(sc.grid_store.array, lo, hi, inside)
    check("inside the box: Taichi's grid sample", float(np.abs(d - want).max()) < 1e-5 and set(ids) == {2},
          f"max {np.abs(d - want).max():.1e}")
    out = (lo - 1.0 + rng.random((2000, 3)) * (hi - lo + 2.0)).astype(np.float32)
    out = out[~np.all((out >= lo) & (out <= hi), axis=1)]
    d, _ = ws.evaluate(out)
    box = np.linalg.norm(np.maximum(np.maximum(lo - out, out - hi), 0.0), axis=1) + gr.tap
    check("outside: the box distance plus a voxel", float(np.abs(d - box).max()) < 1e-4)
    wa = _wgsl(wgsl_run, sc, objs, analytic=True)
    da, _ = wa.evaluate(inside)
    plain, _ = wgsl_run.WgslScene([o.to_ir() for o in objs]).evaluate(inside)
    # (evaluate's box pruning is exact for the minimum only outside every solid)
    outside = np.minimum(want, plain) >= 0.0
    check("the analytic layer: min(grid, objects)",
          float(np.abs(da - np.minimum(want, plain))[outside].max()) < 1e-4, f"{int(outside.sum())} points")


def test_owner_and_normals(wgsl_run):
    print("W3-W4 owners and normals")
    from fluidform.ir.wgsl_scene import Environment, Light, Material
    sc, objs = _scene(lambda s: s.offset(0.15))
    ws = _wgsl(wgsl_run, sc, objs)
    red, blue = Material((0.9, 0.1, 0.1)), Material((0.1, 0.1, 0.9))
    env = Environment(skylight_enabled=False, bg_color=(0, 0, 0), use_gradient=False)
    res = (96, 80)
    img = ws.render(CAM, TGT, [red, blue], [Light((0.3, 1.0, -0.6))], env, res=res, t_max=50)
    _, ids, _ = ws.trace(CAM, TGT, res=res, t_max=50)
    _, own, _ = wgsl_run.WgslScene([o.to_ir() for o in objs]).trace(CAM, TGT, res=res, t_max=50)
    hit = (ids == 2) & (own >= 0)
    lit = hit & (img.sum(-1) > 0.05)
    redder = img[..., 0] > img[..., 2]
    agree = float((redder[lit] == (own[lit] == 0)).mean())
    check("every hit is a grid hit", bool((ids[ids >= 0] == 2).all()))
    # (by the seam the offset surface and the analytic ray's first object can differ)
    check("a grid hit takes the nearest object's colour", agree > 0.95, f"{agree:.3f} of {int(lit.sum())} pixels")
    # head-on: the box's front face (z = -0.95 after the offset) under a light along -z
    cam, tgt = (0.0, 0.0, -4.0), (0.0, 0.0, 0.0)
    head_on = [Light((0.0, 0.0, -1.0))]
    a = ws.render(cam, tgt, [red, blue], head_on, env, res=(9, 9), t_max=50, shadows=True)[4, 4]
    want = wgsl_run.WgslScene([o.to_ir() for o in objs]).render(
        cam, tgt, [red, blue], head_on, env, res=(9, 9), t_max=50, shadows=True)[4, 4]
    check("a face lit head-on shades as the analytic face (normal and shadow)",
          float(np.abs(a - want).max()) < 2e-3, f"{a.round(3)} vs {want.round(3)}")


def test_path_trace(wgsl_run):
    print("W5 path tracing against the analytic scene and Taichi")
    res, n = (128, 96), 64
    sc, objs = _scene(sdf_cache=True)
    mats, lights, env = _shading(sc, objs)
    grid = _wgsl(wgsl_run, sc, objs).path_trace(CAM, TGT, mats, lights, env, res, samples=n)
    plain = wgsl_run.WgslScene([o.to_ir() for o in objs]).path_trace(CAM, TGT, mats, lights, env, res, samples=n)
    d = grid - plain
    check("a cached, unedited scene path-traces as the analytic one", abs(float(d.mean())) < 2e-3
          and float(np.abs(d).mean()) < 5e-3, f"signed {d.mean():+.4f} MAE {np.abs(d).mean():.4f}")
    sc, objs = _scene(lambda s: s.shell(0.2), res=res)
    mats, lights, env = _shading(sc, objs)
    u = sc.uniforms[None]
    cv, ct = ti.Vector(list(CAM)), ti.Vector(list(TGT))
    sc.render_visibility(cv, ct, 1, int(u.has_bv), u.bv_center, u.bv_bounds, 1, 1, 1)
    sc._rt_clear()
    for k in range(n):
        sc.render_raytrace_sample(cv, ct, k, 1, 3)
    sc._rt_tonemap()
    taichi = sc.pixels_accum.to_numpy().astype(np.float32)
    img = _wgsl(wgsl_run, sc, objs).path_trace(CAM, TGT, mats, lights, env, res, samples=n)
    d = img - taichi
    check("a shelled scene path-traces as Taichi's grid render", abs(float(d.mean())) < 0.01
          and float(np.abs(d).mean()) < 0.02, f"signed {d.mean():+.4f} MAE {np.abs(d).mean():.4f}")


def test_edits(wgsl_run):
    print("W6 edits without a recompile")
    from fluidform.ir.wgsl_scene import Light, Material
    sc, objs = _scene(lambda s: s.offset(0.15))
    ws = _wgsl(wgsl_run, sc, objs)
    m = [Material(), Material()]
    before = ws.render(CAM, TGT, m, [Light((0.3, 1.0, -0.6))], res=(48, 40), t_max=50)
    _, ids0, _ = ws.trace(CAM, TGT, res=(48, 40), t_max=50)
    pipes = set(ws._pipelines)
    sc.offset(0.3)                    # new samples, same box: uploaded on the next dispatch
    after = ws.render(CAM, TGT, m, [Light((0.3, 1.0, -0.6))], res=(48, 40), t_max=50)
    _, ids1, _ = ws.trace(CAM, TGT, res=(48, 40), t_max=50)
    check("an edit's samples reach the GPU (the part grew)", int((ids1 >= 0).sum()) > int((ids0 >= 0).sum())
          and float(np.abs(after - before).max()) > 0.05)
    gr = scene_grid(sc)
    gr.analytic = True
    ws.set_grid(gr)
    ws.render(CAM, TGT, m, [Light((0.3, 1.0, -0.6))], res=(48, 40), t_max=50)
    check("new samples and a new mode: no new pipeline", set(ws._pipelines) == pipes)


def test_limits(wgsl_run):
    print("W7 device limits")
    lim = wgsl_run._get_device().limits
    n = lim.get("max-storage-buffers-per-shader-stage", 0)
    check("10 storage buffers per stage", n >= 10, f"{n}")


if __name__ == "__main__":
    try:
        from fluidform.ir import wgsl_run
        if not wgsl_run.available():
            raise RuntimeError("no wgpu adapter")
    except Exception as e:
        print(f"  [SKIP] wgpu unavailable ({e})")
        sys.exit(0)
    test_layout(wgsl_run)
    test_field(wgsl_run)
    test_owner_and_normals(wgsl_run)
    test_path_trace(wgsl_run)
    test_edits(wgsl_run)
    test_limits(wgsl_run)
    failed = _results.count(False)
    print(f"\n{len(_results) - failed}/{len(_results)} checks passed")
    sys.exit(1 if failed else 0)
