"""
Tests/test_wgsl_grid.py
=======================
The scene's baked grid in the WGSL renderer (Docs/plans/baked_grid_wgsl.md,
step 2): ``WgslScene(trees, grid=scene_grid(scene), grid_store=scene.grid_store)``.

  W1  layout: the grid is object len(trees); grid-only marches the grid alone,
      the analytic layer marches it with every object; the objects' own tree
      (the owner query) follows the marched one; no grid leaves it as before
  W2  the field: the grid as scene_sampling.grid_values samples it, the box distance
      plus a voxel outside it; with the analytic layer the minimum with the objects
  W3  a grid hit takes the nearest object's material (two colours)
  W4  grid normals: a face lit head-on shades as the analytic face does
  W5  a cached, unedited scene path-traces as the analytic scene does, and a
      shelled one as the analytic shell (|d| - half of the union)
  W6  edits: new samples and a new box re-render without a recompile
  W7  the device grants the 10 storage buffers the path kernel binds
  W8  a non-bakeable object (a fine gyroid cut by a box, written box-first) is marched
      from its formula beside the grid, with the uncached render's depth

Needs wgpu (skips without it). Run standalone:
    python Tests/test_wgsl_grid.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fluidform.vec import Vec
from fluidform import ir
from fluidform.grid_store import scene_grid
from fluidform.primitives import Box, Sphere
from fluidform.scene_renderer import Scene
from fluidform.scene_sampling import grid_values

_results = []


def check(name, ok, detail=""):
    _results.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


V = lambda *a: Vec([float(x) for x in a])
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
    from fluidform.ir.from_scene import wgsl_inputs
    _, mats, lights, env = wgsl_inputs(sc)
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
    check("inside the box: the grid's NumPy sample (scene_sampling.grid_values)", float(np.abs(d - want).max()) < 1e-5 and set(ids) == {2},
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
    print("W5 path tracing against the analytic scene")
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
    img = _wgsl(wgsl_run, sc, objs).path_trace(CAM, TGT, mats, lights, env, res, samples=n)
    # the same shell, analytic: |d| - 0.1 of the union (a wall of 0.2, centred on the surface)
    shelled = ir.Shell(objs[0].to_ir().union(objs[1].to_ir()), 0.1)
    ref = wgsl_run.WgslScene([shelled]).path_trace(CAM, TGT, mats[:1], lights, env, res, samples=n)
    d = img - ref
    check("a shelled scene path-traces as the analytic shell", abs(float(d.mean())) < 1e-3
          and float(np.abs(d).mean()) < 1e-3, f"signed {d.mean():+.4f} MAE {np.abs(d).mean():.4f}")
    plain = wgsl_run.WgslScene([o.to_ir() for o in objs]).path_trace(CAM, TGT, mats, lights, env, res, samples=n)
    check("... which is not the unshelled scene (the check has teeth)",
          float(np.abs(plain - ref).mean()) > 3 * float(np.abs(d).mean()),
          f"shell vs solid MAE {np.abs(plain - ref).mean():.4f}")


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


def test_non_bakeable(wgsl_run):
    print("W8 a non-bakeable object is drawn from its formula, not from the grid")
    from fluidform.infills import Gyroid
    from fluidform.ir.from_scene import wgsl_inputs
    cam, tgt, res = (9.0, 7.0, -12.0), (0.0, 0.0, 0.0), (96, 80)
    # A 2 mm gyroid is finer than the grid resolves; written box-first it used to count as bakeable.
    make = lambda: Box(center=V(0, 0, 0), bounds=V(4, 4, 4)).intersection(Gyroid(period=2.0, thickness=0.25))
    plain = Scene(name="p", res=res, objects=[make()], headless=True)
    plain.sync_objects_to_gpu()
    t0, id0, _ = wgsl_inputs(plain)[0].trace(cam, tgt, res=res, t_max=80)
    for label, edit in (("box-first", None), ("with a bakeable sphere beside it", "sphere")):
        objs = [make()] + ([Sphere(center=V(0, 6.0, 0), radius=1.0)] if edit else [])
        sc = Scene(name="c", res=res, objects=objs, headless=True, sdf_cache=True)
        sc.sync_objects_to_gpu()
        ws = wgsl_inputs(sc)[0]
        L = ws.layout
        leaves = sorted(int(r[7]) for r in L.nodes[:L.n_nodes].view(np.int32) if r[3] < 0)
        marched = sorted(leaves + [int(i) for i in L.unbounded[:L.n_unbounded]])
        check(f"{label}: the lattice is marched beside the grid, baked objects are not",
              sc.analytic_objects() == (0,) and marched == [0, L.grid_obj], f"marched {marched}")
        t, ids, _ = ws.trace(cam, tgt, res=res, t_max=80)
        hit = id0 == 0
        if edit:
            ref = Scene(name="r", res=res, objects=[make(), Sphere(center=V(0, 6.0, 0), radius=1.0)], headless=True)
            ref.sync_objects_to_gpu()
            tr, idr, _ = wgsl_inputs(ref)[0].trace(cam, tgt, res=res, t_max=80)
            hit = idr == 0
            want = tr
        else:
            want = t0
        err = float(np.abs(t - want)[hit].mean())
        check(f"{label}: its depth is the uncached render's (0.04 mean error on main, from the grid's copy)",
              500 < hit.sum() < hit.size and bool(np.all(ids[hit] == 0)) and err < 0.02, f"mean |dt| {err:.4f} over {int(hit.sum())} px")


if __name__ == "__main__":
    try:
        from fluidform.ir import wgsl_run
        if not wgsl_run.available():
            raise RuntimeError("no wgpu adapter")
    except Exception as e:
        print(f"  [SKIP] wgpu unavailable ({e})")
        sys.exit(77)   # run_tests.py reports SKIP
    test_layout(wgsl_run)
    test_field(wgsl_run)
    test_owner_and_normals(wgsl_run)
    test_path_trace(wgsl_run)
    test_edits(wgsl_run)
    test_limits(wgsl_run)
    test_non_bakeable(wgsl_run)
    failed = _results.count(False)
    print(f"\n{len(_results) - failed}/{len(_results)} checks passed")
    sys.exit(1 if failed else 0)
