"""
Tests/test_wgsl_thin_wall.py
============================
Rays and light through thin walls on the WGSL renderer (issue #286).

  T1  a baked shell half a cell thick round an emissive red core (bake.bake, as a
      direct_sdf part is baked): the grid holds the wall (bake.keep_thin), so no
      camera ray reaches the core (trace, relaxed and not), the path tracer shows no
      red, and the shell casts its full shadow on the floor; without keep_thin the
      core shows through (the test bites); a solid sphere and a shell two cells
      thick bake to the same samples as before
  T2  shadow rays converge: the infill_gyroid and composite_three goldens' scenes
      path-trace as with a 1024-step shadow march (SHADOW_STEPS was 48 and a ray
      out of steps counted as lit: light leaked through the lattice)
  T3  the trace kernel's hits on an over-estimating field (the scene grid's
      smoothstep-trilinear samples) lie on the surface: a sample under it after
      one over it is closed in on by secant steps, not taken where it landed

Needs wgpu (skips without it). Run standalone:
    python Tests/test_wgsl_thin_wall.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import taichi as ti

ti.init(arch=ti.gpu, offline_cache=True, log_level=ti.ERROR)

from fluidform.ir import bake, numpy_eval
from fluidform.ir import nodes as n
from fluidform.ir import wgsl_scene as ws

_results = []


def check(name, ok, detail=""):
    _results.append(bool(ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


R = 1.0
CELLS = 48 ** 3                 # a cell of 0.05 over the shell's box
CAM, TGT = (0.0, 1.6, -3.2), (0.0, -0.2, 0.0)
RES = (160, 120)
BOX = (np.full(3, -R - 0.1), np.full(3, R + 0.1))


def _shell(cells_thick):
    """The shell of ``cells_thick`` cells (the cell as the bake will choose it) and its bake."""
    h = (float(np.prod(BOX[1] - BOX[0])) / CELLS) ** (1.0 / 3.0)
    tree = n.Shell(n.Sphere(R), 0.5 * cells_thick * h)
    return tree, bake.bake(tree, *BOX, cells=CELLS)


def _render(wgsl_run, shell):
    """(trace ids, path-traced image) of the shell over a floor round a red emissive core,
    lit by a low sun so the shadow falls beside it."""
    floor = n.Transform(n.Box((4.0, 0.05, 4.0)), (0.0, -1.3, 0.0))
    core = n.Sphere(0.5)
    sc = wgsl_run.WgslScene([shell, floor, core])
    mats = [ws.Material(color=(0.7, 0.7, 0.7)), ws.Material(color=(0.6, 0.6, 0.6)),
            ws.Material(color=(1.0, 0.0, 0.0), emissivity=1.0)]
    lights = [ws.Light(pos=(-1.0, 0.8, 0.6), intensity=2.0, type=1)]
    env = ws.Environment(skylight_enabled=False)
    img = np.asarray(sc.path_trace(CAM, TGT, mats, lights, env, RES, samples=8, seed=0))
    ids = {r: sc.trace(CAM, TGT, res=RES, t_max=20.0, relaxed=r)[1] for r in (False, True)}
    return ids, img


def _erode(mask, k):
    """``mask`` less its pixels within ``k`` (4-neighbour steps) of its outside."""
    m = mask.copy()
    for _ in range(k):
        m[1:-1, 1:-1] &= m[:-2, 1:-1] & m[2:, 1:-1] & m[1:-1, :-2] & m[1:-1, 2:]
        m[[0, -1], :] = False
        m[:, [0, -1]] = False
    return m


def _red(img):
    return (img[..., 0] > 0.3) & (img[..., 1] < 0.1) & (img[..., 2] < 0.1)


def test_thin_shell(wgsl_run):
    print("T1 a baked shell half a cell thick round a cavity")
    tree, g = _shell(0.5)
    cell = 1.0 / min(g.gscale)
    thick = 2.0 * tree.half / cell
    ids, img = _render(wgsl_run, g)
    for relaxed, i in ids.items():
        check(f"relaxed={relaxed}: no camera ray reaches the core", int((i == 2).sum()) == 0,
              f"{int((i == 2).sum())} pixels, wall {thick:.2f} cells")
    check("the path tracer shows no red (no ray through the wall)", int(_red(img).sum()) == 0,
          f"{int(_red(img).sum())} pixels")
    ids_x, img_x = _render(wgsl_run, tree)
    floor = ids_x[False] == 1
    lum, lum_x = img.mean(-1), img_x.mean(-1)
    lit = 0.5 * np.percentile(lum_x[floor], 90)
    # the exact shell's shadow, less 2 pixels round its edge (the baked wall is within
    # half a cell of the true one)
    shade = _erode(floor & (lum_x < lit), 2)
    leak = shade & (lum > lit)
    check("the shell casts its full shadow (no floor pixel the exact shell shadows is lit)",
          shade.sum() > 200 and int(leak.sum()) == 0, f"{int(shade.sum())} shadowed, {int(leak.sum())} lit")
    orig = bake.keep_thin
    try:
        bake.keep_thin = lambda *a, **k: 0
        _, g0 = _shell(0.5)
    finally:
        bake.keep_thin = orig
    ids0, img0 = _render(wgsl_run, g0)
    leak0 = shade & (img0.mean(-1) > lit)
    check("without keep_thin the core shows through and light leaks (the bake lost the wall)",
          int((ids0[False] == 2).sum()) > 100 and int(_red(img0).sum()) > 100 and int(leak0.sum()) > 100,
          f"{int((ids0[False] == 2).sum())} trace, {int(_red(img0).sum())} red, {int(leak0.sum())} lit pixels")
    pushed = int((g.grid._array != g0.grid._array).sum())
    check("keep_thin pushed vertices of the thin wall under it", pushed > 0, f"{pushed}")
    for name, t in (("a solid sphere", n.Sphere(R)), ("a shell two cells thick", n.Shell(n.Sphere(R), cell))):
        a = bake.bake(t, *BOX, cells=CELLS).grid._array
        try:
            bake.keep_thin = lambda *a, **k: 0
            b = bake.bake(t, *BOX, cells=CELLS).grid._array
        finally:
            bake.keep_thin = orig
        check(f"{name} bakes to the same samples", np.array_equal(a, b), f"{int((a != b).sum())} differ")


def _golden(name, steps=None, min_step=None):
    from Tests.goldens.harness import render_scene
    from Tests.goldens.scenes import SCENES
    old = ws.SHADOW_STEPS, ws.SHADOW_MIN_STEP
    try:
        if steps:
            ws.SHADOW_STEPS, ws.SHADOW_MIN_STEP = steps, min_step
        return render_scene(next(s for s in SCENES if s.name == name))
    finally:
        ws.SHADOW_STEPS, ws.SHADOW_MIN_STEP = old


def test_shadow_convergence(wgsl_run):
    print("T2 shadow rays converge on the lattice goldens")
    check("a ray out of steps counts as shadowed", ws.SHADOW_EXHAUSTED == 0.0, f"{ws.SHADOW_EXHAUSTED}")
    for name in ("infill_gyroid", "composite_three"):
        a, ref = _golden(name), _golden(name, 1024, 0.0005)
        d = np.abs(a - ref).max(-1)
        n_px = int((d > 2 / 255).sum())
        check(f"{name}: as a 1024-step shadow march (<= 20 pixels over 2/255)", n_px <= 20,
              f"{n_px} pixels, max {d.max():.3f}")


def test_trace_refine(wgsl_run):
    print("T3 trace hits on an over-estimating field")
    from fluidform.grid_store import scene_grid
    from fluidform.ir.from_scene import wgsl_inputs
    from fluidform.primitives import Box, Sphere
    from fluidform.scene_renderer import Scene
    from fluidform.scene_sampling import grid_values
    V = lambda *a: ti.Vector([float(x) for x in a])
    objs = [Box(center=V(0, 0, 0), bounds=V(1.0, 0.6, 0.8)), Sphere(center=V(1.2, 0.4, 0.0), radius=0.5)]
    sc = Scene(name="t", res=(64, 64), objects=objs, headless=True, sdf_cache=True)
    sc.sync_objects_to_gpu()
    sc._ensure_grid_clean()
    w, *_ = wgsl_inputs(sc)
    gr = scene_grid(sc)
    res = (200, 150)
    for relaxed in (False, True):
        depth, ids, _ = w.trace(CAM, TGT, res=res, t_max=20.0, relaxed=relaxed)
        hit = np.argwhere(ids >= 0)
        pts = np.array([o + depth[i, j] * d for (i, j) in hit for o, d in [w.pixel_ray(CAM, TGT, res, i, j)]])
        f = np.abs(np.asarray(grid_values(sc.grid_store.array, gr.lo, gr.hi, pts)))
        check(f"relaxed={relaxed}: every hit within the hit tolerance of the surface (|f| <= 0.0011)",
              len(hit) > 1000 and f.max() <= 0.0011, f"{len(hit)} hits, max |f| {f.max():.5f}")


if __name__ == "__main__":
    try:
        from fluidform.ir import wgsl_run
        if not wgsl_run.available():
            raise RuntimeError("no wgpu adapter")
    except Exception as e:
        print(f"  [SKIP] wgpu unavailable ({e})")
        sys.exit(0)
    test_thin_shell(wgsl_run)
    test_shadow_convergence(wgsl_run)
    test_trace_refine(wgsl_run)
    failed = _results.count(False)
    print(f"\n{len(_results) - failed}/{len(_results)} checks passed")
    sys.exit(1 if failed else 0)
