"""
Tests/test_sdf_ir_wgsl_scene.py
===============================
SDF IR phase 4, part 2: a multi-object scene on the WGSL backend.

  M1  layout (no wgpu): objects of one structure share a group and get their
      own slot ranges; the BVH has every bounded object in exactly one leaf
      and boxes that contain their children; unbounded objects are listed;
      a Native part is rejected
  M2  field: the BVH-pruned scene field equals a linear scan of the objects,
      and (without warps) the NumPy minimum, with the right object id
  M3  tracing: eight thin twisted ribbons (one share group) against the
      brute-force march, with and without ray-aware culling; ray-aware
      culling hits the same pixels in fewer steps
  M4  sharing and edits: eight ribbons emit the same shader as two; editing
      one object rewrites buffers only (no new pipeline) and moves only it
  M5  against the Taichi renderer: a mixed scene (a twisted column, an
      off-origin sheared block, a sphere, a floor) hits the same pixels with
      the same object ids as `render_visibility`
  M8  leaf lists: per-tile and per-ray lists give the same hits, ids and
      steps as the ray-aware BVH walk; a tile with too many leaves and a ray
      crossing too many fall back to the walk; the lists are rebuilt for
      each camera and after an edit
  M6  shading (no Taichi): a diffuse sphere's centre pixel and the
      background equal the shading formulas evaluated in NumPy; emission adds;
      a metal reflects; a point light falls off with distance squared
  M8  shadow rays against analytic occlusion (floor + sphere, sun and point light)
  M10 relaxed tracing: against a brute-force march and against the same kernel with omega
      capped at 1; fewer steps; the 64-object grid that exposed a skipped-object bug
  M9  glass: the Fresnel series through a sphere's centre (NumPy), ior 1 invisible,
      opaque scenes unchanged, and a glass sphere over emissive surfaces against
      Taichi's path tracer
  M11 the closed-form primitives and lattices: a scene with one of each new
      node against the NumPy field, the brute-force march, and (as twisted
      class objects, so they route through the IR) `render_visibility`
  M12 grid-backed primitives (GridSDF): their sampled data rides in the parameter
      buffer; against the NumPy field, a brute-force march and `render_visibility`
  M13 bend, tile and the patterns (Bend, Tile, Pattern*): bounded and infinite
      objects in one scene, against NumPy and the Taichi renderer
  M14 section solids (SectionSolid): Splitting, Maze and Fingering in one scene,
      their tables in the shared parameter buffer; against NumPy and the Taichi renderer
  M15 stacked same-axis twists: the per-point guard (one twist of rate sum(k_i)),
      sampled balls free of solid, never shorter than the constant guard's step
  M7  shading against Taichi: the same scene, lights, materials and
      environment through `render_raytrace_motion` + `_rt_tonemap`: images
      agree to within float error except a few silhouette pixels

M2-M5 need the optional `wgpu` package (M5 also Taichi); otherwise skipped.

Run standalone:
    python Tests/test_sdf_ir_wgsl_scene.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fluidform import ir
from fluidform.ir import analysis, numpy_eval, wgsl_scene
from fluidform.ir.wgsl_scene import Environment, Light, Material

RNG = np.random.default_rng(31)
_results = []


def check(name, ok, detail=""):
    _results.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def ribbon(y, k=1.2):
    # apply_twist pivots about the object's centre
    return ir.Box((3.0, 0.03, 1.2)).at((0, y, 0)).twist(k, axis=0, pivot=(0, y, 0))


def ribbons(n=8):
    return [ribbon(-0.9 + 1.8 * i / max(n - 1, 1)) for i in range(n)]


def test_layout():
    print("M1 layout")
    rs = ribbons(5)
    trees = rs + [ir.Sphere(1.0).at((3, 0, 0)), ir.Sphere(0.5).at((-3, 0, 0))]
    L = wgsl_scene.SceneLayout(trees)
    check("five ribbons and two spheres: 2 groups", len(L.groups) == 2, f"{len(L.groups)}")
    check("ribbons share a group, spheres share the other",
          len(set(L.group_of[:5])) == 1 and len(set(L.group_of[5:])) == 1 and L.group_of[0] != L.group_of[5])
    ends = [b + L.groups[g].n_params + (wgsl_scene.GUARD_SLOTS if L.groups[g].guarded else 0)
            for b, g in zip(L.base, L.group_of)]
    check("slot ranges tile the buffer without overlap",
          L.base[0] == 0 and ends[:-1] == L.base[1:] and ends[-1] == L.n_slots)
    check("a ribbon's slots hold its values then its guard",
          np.allclose(L.params[L.base[0]:L.base[0] + L.groups[0].n_params],
                      ir.param_values(trees[0]), atol=1e-6))
    # BVH invariants
    nodes = L.nodes[:L.n_nodes]
    ints = nodes.view(np.int32)
    leaves = [int(ints[k, 7]) for k in range(L.n_nodes) if ints[k, 3] < 0]
    check("every bounded object is in exactly one leaf", sorted(leaves) == list(range(len(trees))))
    ok = True
    for k in range(L.n_nodes):
        if ints[k, 3] >= 0:
            for c in (ints[k, 3], ints[k, 7]):
                ok &= bool((nodes[c, 0:3] >= nodes[k, 0:3] - 1e-6).all()
                           and (nodes[c, 4:7] <= nodes[k, 4:7] + 1e-6).all())
    check("interior boxes contain their children", ok)
    check("depth fits the traversal stack", _depth(ints, 0) <= wgsl_scene.BVH_STACK)
    # An unbounded object (a bare gyroid) goes in the flat list
    L2 = wgsl_scene.SceneLayout([ir.Gyroid(1.0, 0.2), ir.Sphere(1.0)])
    check("an unbounded object is listed outside the BVH",
          list(L2.unbounded) == [0] and L2.n_nodes == 1)
    try:
        wgsl_scene.SceneLayout([ir.Sphere(1.0).union(ir.Native(lambda p: p.norm()))])
        raised = False
    except NotImplementedError:
        raised = True
    check("a Native part is rejected", raised)


def _depth(ints, k):
    if ints[k, 3] < 0:
        return 1
    return 1 + max(_depth(ints, int(ints[k, 3])), _depth(ints, int(ints[k, 7])))


def _linear(scene):
    """Same scene with every object in the always-evaluated list: no BVH."""
    scene.layout.bounds = [None] * len(scene.layout.trees)
    scene.layout.build_bvh()
    scene._upload()
    return scene


def test_field(wgsl_run):
    print("M2 field")
    C = (0.3, -0.2, 0.4)
    plain = [ir.Sphere(1.0).at((3, 0, 0)), ir.Box((1.0, 0.7, 0.5)).at((-3, 0.5, 0), (0, 0.2, 0, 0.98)),
             ir.Sphere(0.8).at((0, 2.5, 0)).union(ir.Box((0.5, 0.5, 0.5)).at((0.4, 2.5, 0)), k=0.3),
             ir.Box((6, 0.2, 3)).at((0, -2.5, 0)), ir.Sphere(0.6).at(C)]
    pts = RNG.uniform(-7, 7, (20_000, 3))
    s = wgsl_run.WgslScene(plain)
    d, ids = s.evaluate(pts)
    ref = np.stack([numpy_eval.evaluate(t, pts) for t in plain])
    check("no warps: equals the NumPy minimum", float(np.abs(d - ref.min(axis=0)).max()) < 5e-4,
          f"max err {np.abs(d - ref.min(axis=0)).max():.1e}")
    srt = np.sort(ref, axis=0)
    clear = (srt[1] - srt[0]) > 1e-2
    check("... with the right object id", bool((ids[clear] == ref.argmin(axis=0)[clear]).all()))
    dl, _ = _linear(wgsl_run.WgslScene(plain)).evaluate(pts)
    check("BVH-pruned field equals a linear scan", float(np.abs(d - dl).max()) < 1e-6)
    warped = ribbons(4) + [
        ir.Box((1.0, 1.0, 1.0)).at((0, 0, 0)).shear((0.4, 0, 0, 0, 0, 0), pivot=(0, 0, 0)),
        ir.Box((0.6, 2.0, 0.6)).at((-3, 0, 0)).twist(0.3, axis=1, pivot=(-3, 0, 0)),
        ir.Sphere(1.0).at((3, 0, 0))]
    s = wgsl_run.WgslScene(warped)
    d, ids = s.evaluate(pts)
    lin = _linear(wgsl_run.WgslScene(warped))
    dl, _ = lin.evaluate(pts)
    diff = d - dl
    # Inside an object's guard margin its scaled field can be below its box
    # distance, so a linear scan sees it where BVH pruning (box distance
    # against the best so far) drops it: the BVH value is never smaller, and
    # equal everywhere outside the margin zones. Both are lower bounds on the
    # distance to the scene; the BVH's is the tighter one.
    L = s.layout
    in_zone = np.zeros(len(pts), bool)
    for i in range(len(L.trees)):
        g = L.groups[L.group_of[i]]
        if g.guarded:
            lo, hi = L.bounds[i]
            margin = L.params[L.base[i] + g.n_params + 6]
            box = np.linalg.norm(np.maximum(np.maximum(lo - pts, pts - hi), 0), axis=1)
            in_zone |= box <= margin
    check("warped scene: the BVH field is never below a linear scan's",
          float(diff.min()) > -1e-5, f"min diff {diff.min():.1e}")
    check("... and equals it outside the guard margin zones",
          float(np.abs(diff[~in_zone]).max()) < 1e-5,
          f"{int((np.abs(diff) > 1e-5).sum())} of {len(pts)} points differ, all in a zone")


def test_twist_stack(wgsl_run):
    print("M15 stacked same-axis twists: per-point guard")
    box = lambda: ir.Box((2.5, 0.05, 1.0)).at((0.5, 0, 0))
    for name, k1, k2 in (("twists add", 1.2, 0.5), ("twists cancel", 1.2, -1.1)):
        tree = box().twist(k2, axis=0).twist(k1, axis=0)
        s = wgsl_run.WgslScene([tree])
        g = s.layout.groups[s.layout.group_of[0]]
        check(f"{name}: per-point guard", g.twist_point)
        lo, hi, margin, inv_l = analysis.guard_values(tree)
        pts = RNG.uniform(np.asarray(lo) - margin, np.asarray(hi) + margin, (6_000, 3))
        got, _ = s.evaluate(pts)
        ok = got > 1e-4
        p, d = pts[ok], got[ok]
        u = RNG.normal(size=(len(p), 48, 3))
        u *= (RNG.uniform(0, 1, (len(p), 48, 1)) ** (1 / 3)) / np.linalg.norm(u, axis=-1, keepdims=True)
        q = p[:, None, :] + 0.999 * d[:, None, None] * u
        inside = numpy_eval.evaluate(tree, q.reshape(-1, 3)).reshape(len(p), 48) < -1e-5
        check(f"{name}: no solid within the guarded distance", not inside.any(),
              f"{int(inside.any(axis=1).sum())} of {len(p)} balls")
        const = numpy_eval.evaluate(tree, pts) * inv_l
        near = np.abs(const) < 0.2
        check(f"{name}: never shorter than the constant guard's step",
              bool((np.abs(got[near]) >= np.abs(const[near]) - 1e-4).all()),
              f"median x{np.median(np.abs(got[near]) / np.maximum(np.abs(const[near]), 1e-9)):.2f}")
    shear = box().twist(0.5, axis=0).shear((0.3, 0, 0, 0, 0, 0))
    g = wgsl_run.WgslScene([shear]).layout.groups[0]
    check("a shear over a twist keeps the constant guard", g.guarded and not g.twist_point)


def test_twist_chain(wgsl_run):
    print("M15b twists about different axes: per-point guard")
    box = lambda: ir.Box((2.5, 0.05, 1.0)).at((0.5, 0, 0))
    ribbon = lambda: ir.Box((3.0, 0.03, 1.2))  # the bench's ribbon: long in x
    for name, twists, make, gains in (("x then y", [(0.8, 0), (0.5, 1)], box, False),
                                      ("y then z", [(0.6, 1), (-0.7, 2)], box, False),
                                      ("z, x, y", [(0.5, 2), (0.9, 0), (0.4, 1)], box, False),
                                      ("ribbon, x then y", [(0.8, 0), (0.5, 1)], ribbon, True)):
        tree = make()
        for k, ax in reversed(twists):
            tree = tree.twist(k, axis=ax)
        s = wgsl_run.WgslScene([tree])
        g = s.layout.groups[s.layout.group_of[0]]
        check(f"{name}: per-point chain guard", g.twist_point and analysis.point_guard(tree) == "chain")
        lo, hi, margin, inv_l = analysis.guard_values(tree)
        pts = RNG.uniform(np.asarray(lo) - margin, np.asarray(hi) + margin, (6_000, 3))
        got, _ = s.evaluate(pts)
        ok = got > 1e-4
        p, d = pts[ok], got[ok]
        u = RNG.normal(size=(len(p), 48, 3))
        u *= (RNG.uniform(0, 1, (len(p), 48, 1)) ** (1 / 3)) / np.linalg.norm(u, axis=-1, keepdims=True)
        q = p[:, None, :] + 0.999 * d[:, None, None] * u
        inside = numpy_eval.evaluate(tree, q.reshape(-1, 3)).reshape(len(p), 48) < -1e-5
        check(f"{name}: no solid within the guarded distance", not inside.any(),
              f"{int(inside.any(axis=1).sum())} of {len(p)} balls")
        const = numpy_eval.evaluate(tree, pts) * inv_l
        near = np.abs(const) < 0.2
        ratio = float(np.median(np.abs(got[near]) / np.maximum(np.abs(const[near]), 1e-9)))
        check(f"{name}: never shorter than the constant guard's step",
              bool((np.abs(got[near]) >= np.abs(const[near]) - 1e-4).all()), f"median x{ratio:.2f}")
        if gains:
            raw = numpy_eval.evaluate(tree, pts)
            close = np.abs(raw) < 0.2  # near the surface the stretch is local; far out the cap applies
            gain = float(np.median(np.abs(got[close]) / np.maximum(np.abs(const[close]), 1e-9)))
            check(f"{name}: near the surface, longer than the constant guard's step", gain > 1.5,
                  f"median x{gain:.2f} of {int(close.sum())} points")


def _aces_gamma(c):
    c = np.asarray(c, np.float64)
    x = np.clip((c * (2.51 * c + 0.03)) / (c * (2.43 * c + 0.59) + 0.14), 0, 1)
    return x ** (1 / 2.2)


def _ambient(dirv, env):
    t = np.clip(dirv[1], 0, 1) ** 0.6
    return np.asarray(env.bg_color) * (1 - t) + np.asarray(env.sky_zenith_color) * t if env.use_gradient \
        else np.asarray(env.bg_color)


def test_shading(wgsl_run):
    print("M6 shading")
    cam, tgt, res = np.array([0.0, 0.0, -5.0]), np.zeros(3), (41, 41)
    ci, cj = res[0] // 2, res[1] // 2
    env = Environment(bg_color=(0.2, 0.3, 0.4), sky_zenith_color=(0.5, 0.4, 0.3), use_gradient=True,
                      skylight_enabled=True, skylight_color=(0.6, 0.6, 0.6), skylight_intensity=0.5)
    sky = np.asarray(env.skylight_color) * env.skylight_intensity
    sphere = ir.Sphere(1.0)
    alb = np.array([0.7, 0.4, 0.2])
    sun = Light(pos=(0, 0, -1), color=(1.0, 0.9, 0.8), intensity=2.0, type=1)
    w = wgsl_run.WgslScene([sphere])
    img = w.render(cam, tgt, [Material(color=tuple(alb), metallic=0, roughness=0.5)], [sun], env, res)
    # centre pixel: ray along +z hits (0,0,-1), n = (0,0,-1), light along n
    n = np.array([0, 0, -1.0])
    f_d = 0.04 + 0.96 * (1 - 1.0) ** 5
    want = alb / 3.14159 * np.asarray(sun.color) * sun.intensity * 1.0 \
        + (_ambient(n, env) + sky) * alb * (1 - f_d) * 0.15
    check("diffuse sphere, centre pixel = Lambert + 0.15 ambient (NumPy)",
          float(np.abs(img[ci, cj] - _aces_gamma(want)).max()) < 2e-3,
          f"{np.round(img[ci, cj], 4)} vs {np.round(_aces_gamma(want), 4)}")
    # a corner ray misses: background (gradient + skylight, no sun disk off-axis)
    rd = np.array([(0 - 0.5 * res[0]) / res[1], (0 - 0.5 * res[1]) / res[1], 1.5])
    rd = rd / np.linalg.norm(rd)
    rd = np.array([-rd[0] * 1.0, rd[1], rd[2]])  # right = -x for a +z camera
    want_bg = _ambient(rd, env) + sky
    sun_dot = float(rd @ (np.array(sun.pos) / np.linalg.norm(sun.pos)))
    check("a miss is the background: gradient plus skylight",
          sun_dot < 0.98 and float(np.abs(img[0, 0] - _aces_gamma(want_bg)).max()) < 2e-3,
          f"{np.round(img[0, 0], 4)} vs {np.round(_aces_gamma(want_bg), 4)}")
    emit = w.render(cam, tgt, [Material(color=tuple(alb), emissivity=0.5, radiance=(1.0, 0.0, 0.0))],
                    [sun], env, res)
    want_e = want + np.array([5.0, 0.0, 0.0])
    check("emission adds radiance * emissivity * 10",
          float(np.abs(emit[ci, cj] - _aces_gamma(want_e)).max()) < 2e-3)
    # point light: radiance / dist^2 -> doubling the distance quarters the direct term
    def direct(dist):
        pl = Light(pos=(0, 0, -1 - dist), color=(1, 1, 1), intensity=4.0, type=0)
        no_amb = Environment(bg_color=(0, 0, 0), sky_zenith_color=(0, 0, 0), skylight_enabled=False)
        im = w.render(cam, tgt, [Material(color=(1, 1, 1))], [pl], no_amb, res)
        return im[ci, cj]
    # invert the tone map to get linear light back, then compare
    def lin(v):
        y = np.asarray(v, np.float64) ** 2.2
        # ACES inverse by bisection per channel
        lo, hi = np.zeros(3), np.full(3, 50.0)
        for _ in range(60):
            mid = (lo + hi) / 2
            f = (mid * (2.51 * mid + 0.03)) / (mid * (2.43 * mid + 0.59) + 0.14)
            lo, hi = np.where(f < y, mid, lo), np.where(f < y, hi, mid)
        return lo
    a, b = lin(direct(1.0)), lin(direct(2.0))
    # the light is `dist` from the sphere's pole: 1 -> 2 should quarter it
    check("a point light falls off with distance squared (distance 1 vs 2: ratio 4)",
          abs(a[0] / b[0] - 4.0) < 0.1, f"ratio {a[0] / b[0]:.3f}")
    metal = w.render(cam, tgt, [Material(color=(0.9, 0.9, 0.9), metallic=1.0, roughness=0.3)], [sun], env, res)
    check("a metal is lit by the GGX term (not Lambert)",
          float(np.abs(metal[ci, cj] - img[ci, cj]).max()) > 0.02)


def test_shading_taichi(wgsl_run):
    print("M7 shading against Taichi")
    try:
        import taichi as ti
        ti.init(arch=ti.cpu, offline_cache=False, log_level=ti.WARN)
        from fluidform.primitives import Box, Sphere
        from fluidform.scene_renderer import Scene
    except Exception as e:
        print(f"  [SKIP] Taichi not importable ({e})")
        return
    V = lambda *a: ti.Vector([float(x) for x in a])
    objs = [Box(center=V(-3, 0, 0), bounds=V(0.6, 2.0, 0.6)).apply_twist(0.3, axis=1),
            Box(center=V(0, 0, 0), bounds=V(1.0, 1.0, 1.0)).apply_shear(k_xy=0.4),
            Sphere(center=V(3, 0, 0), radius=1.0), Box(center=V(0, -2.5, 0), bounds=V(6, 0.2, 3))]
    for o, c, (m, r) in zip(objs, [(0.8, 0.3, 0.2), (0.2, 0.6, 0.9), (0.9, 0.8, 0.3), (0.5, 0.5, 0.5)],
                            [(0, 0.5), (0, 0.4), (1, 0.3), (0, 0.9)]):
        o.material.color, o.material.metallic, o.material.roughness = V(*c), m, r
    res, cam, tgt = (160, 100), np.array([0, 2, -10.0]), np.zeros(3)
    lights = [{'pos': V(5, 8, -6), 'color': V(1, 0.95, 0.9), 'intensity': 2.0, 'type': 'directional'},
              {'pos': V(-4, 4, -3), 'color': V(0.6, 0.7, 1.0), 'intensity': 15.0, 'type': 'point'}]
    sc = Scene(objects=objs, res=res, headless=True, build_volume=None, sdf_cache=False, lights=lights)
    sc._build_bvh()
    sc.sync_uniforms()
    u = sc.uniforms[None]
    sc.render_raytrace_motion(V(*cam), V(*tgt), 1, False)
    sc._rt_tonemap()
    ti.sync()
    ref = sc.pixels_accum.to_numpy()
    L = [Light(tuple(sc.lights[i].pos.to_numpy()), tuple(sc.lights[i].color.to_numpy()),
               float(sc.lights[i].intensity), int(sc.lights[i].type)) for i in range(sc.num_lights)]
    env = Environment(tuple(u.bg_color), tuple(u.sky_zenith_color), bool(u.use_gradient),
                      bool(u.skylight_enabled), tuple(u.skylight_color), float(u.skylight_intensity))
    mats = [Material(tuple(o.material.color.to_numpy()), float(o.material.metallic),
                     float(o.material.roughness), float(o.material.emissivity),
                     tuple(o.material.radiance.to_numpy())) for o in objs]
    img = wgsl_run.WgslScene([o.to_ir() for o in objs]).render(cam, tgt, mats, L, env, res)
    err = np.abs(img - ref).max(axis=2)
    check("mean absolute error vs render_raytrace_motion < 5e-4", float(err.mean()) < 5e-4,
          f"{err.mean():.1e}")
    check("... p99 < 2e-3", float(np.percentile(err, 99)) < 2e-3, f"{np.percentile(err, 99):.1e}")
    check("... and under 0.2% of pixels differ by more than 0.02 (silhouettes)",
          float((err > 0.02).mean()) < 0.002, f"{int((err > 0.02).sum())} of {err.size}")


def test_leaf_lists(wgsl_run):
    print("M8 leaf lists")
    res = (80, 50)
    cam, tgt = np.array([2.5, 1.5, -7.0]), np.zeros(3)
    s = wgsl_run.WgslScene(ribbons(8))
    a = s.trace(cam, tgt, res, ray_aware=True, leaf_lists=False)
    b = s.trace(cam, tgt, res, leaf_lists=True)
    check("eight ribbons: lists give the same hits, ids and steps as the BVH walk",
          bool(((a[0] >= 0) == (b[0] >= 0)).all()) and bool((a[1] == b[1]).all())
          and int(np.abs(a[2] - b[2]).max()) == 0, f"{int(((a[0] >= 0) ^ (b[0] >= 0)).sum())} differ")
    # another camera: lists are rebuilt per trace
    cam2 = np.array([-4.0, 3.0, -6.0])
    a2 = s.trace(cam2, tgt, res, ray_aware=True, leaf_lists=False)
    b2 = s.trace(cam2, tgt, res, leaf_lists=True)
    check("a second camera: still identical", bool(((a2[0] >= 0) == (b2[0] >= 0)).all())
          and bool((a2[1] == b2[1]).all()))
    s.set_tree(2, ir.Box((3.0, 0.03, 1.2)).at((0, 1.4, 0)).twist(0.5, axis=0, pivot=(0, 1.4, 0)))
    a3 = s.trace(cam, tgt, res, ray_aware=True, leaf_lists=False)
    b3 = s.trace(cam, tgt, res, leaf_lists=True)
    check("after an edit: still identical (and different from before the edit)",
          bool(((a3[0] >= 0) == (b3[0] >= 0)).all()) and bool((a3[1] == b3[1]).all())
          and int(((a3[0] >= 0) ^ (a[0] >= 0)).sum()) > 0)
    # Fallbacks. A column of spheres along the view axis: every central tile holds
    # all of them. 30 (< TILE_CAP) cross a central ray (> RAY_CAP): the ray walks
    # the BVH; 100 (> TILE_CAP): the tile does.
    for n_spheres, what in ((30, "a ray crossing more than RAY_CAP leaves"),
                            (100, "a tile with more than TILE_CAP leaves")):
        col = [ir.Sphere(0.4).at((0.0, 0.0, 2.0 * k)) for k in range(n_spheres)]
        sc = wgsl_run.WgslScene(col)
        cam_c, tgt_c = np.array([0.0, 0.0, -10.0]), np.array([0.0, 0.0, 0.0])
        cfg = sc._camera_cfg(cam_c, tgt_c, res, 400.0, 1e-3, 512)
        buf = sc._build_tiles(cfg, res)
        raw = np.frombuffer(sc.device.queue.read_buffer(buf), np.int32).reshape(-1, 1 + wgsl_scene.TILE_CAP)
        counts = raw[:, 0]
        if n_spheres == 30:
            expect = int(counts.max()) == 30 and 30 > wgsl_scene.RAY_CAP and 30 < wgsl_scene.TILE_CAP
        else:
            expect = int(counts.min()) == -1
        check(f"{what}: the fallback is exercised (tile counts: max {int(counts.max())}, min {int(counts.min())})",
              expect)
        u = sc.trace(cam_c, tgt_c, res, t_max=400.0, ray_aware=True, leaf_lists=False)
        v = sc.trace(cam_c, tgt_c, res, t_max=400.0, leaf_lists=True)
        hit = u[0] >= 0
        check(f"{what}: same result as the walk",
              bool((hit == (v[0] >= 0)).all()) and bool((u[1] == v[1]).all()) and hit.any(),
              f"{int(hit.sum())} hits")
    # An unbounded object is always evaluated, in or out of the lists.
    mixed = ribbons(3) + [ir.Gyroid(1.5, 0.15)]
    sm = wgsl_run.WgslScene(mixed)
    check("(the gyroid has no finite bounds)", len(sm.layout.unbounded) == 1)
    um = sm.trace(cam, tgt, res, ray_aware=True, leaf_lists=False)
    vm = sm.trace(cam, tgt, res, leaf_lists=True)
    check("an unbounded object is always evaluated: lists equal the walk",
          bool((um[1] == vm[1]).all()) and bool(((um[0] >= 0) == (vm[0] >= 0)).all()) and bool((um[0] >= 0).any()))


def _first_hits(trees, cam, rd, t_max=16.0, step=0.004):
    truth = np.full(len(rd), np.inf)
    for t in np.arange(step, t_max, step):
        d = np.min([numpy_eval.evaluate(tr, cam + t * rd) for tr in trees], axis=0)
        truth[(d <= 0) & np.isinf(truth)] = t
    return truth


def _rays(res, cam, tgt):
    i, j = np.meshgrid(np.arange(res[0]), np.arange(res[1]), indexing="ij")
    uv = np.stack([(i - 0.5 * res[0]) / res[1], (j - 0.5 * res[1]) / res[1]], -1)
    fwd = (tgt - cam) / np.linalg.norm(tgt - cam)
    right = np.cross(fwd, [0, 1, 0])
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    rd = uv[..., :1] * right + uv[..., 1:] * up + 1.5 * fwd
    return (rd / np.linalg.norm(rd, axis=-1, keepdims=True)).reshape(-1, 3)


def test_trace(wgsl_run):
    print("M3 tracing eight ribbons")
    res = (80, 50)
    cam, tgt = np.array([2.5, 1.5, -7.0]), np.zeros(3)
    rs = ribbons(8)
    rd = _rays(res, cam, tgt)
    truth = _first_hits(rs, cam, rd).reshape(res)
    hit = np.isfinite(truth)
    s = wgsl_run.WgslScene(rs)
    check("eight ribbons: one share group", s.n_groups == 1)
    out = {}
    for ra in (False, True):
        d, ids, steps = s.trace(cam, tgt, res, ray_aware=ra, leaf_lists=False)
        out[ra] = (d >= 0, ids, steps)
        got = d >= 0
        tun = int((hit & got & (d > truth + 0.05)).sum())
        miss = int((hit & ~got).sum())
        check(f"ray_aware={ra}: <= 0.5% tunnelled or missed", tun + miss <= 0.005 * hit.sum(),
              f"{hit.sum()} hits: {tun} tunnelled, {miss} missed")
    a, b = out[False], out[True]
    check("ray-aware culling hits the same pixels (<= 0.2% differ)",
          int((a[0] ^ b[0]).sum()) <= 0.002 * a[0].sum(), f"{int((a[0] ^ b[0]).sum())} differ")
    check("... and the same objects", float((a[1][a[0] & b[0]] == b[1][a[0] & b[0]]).mean()) > 0.999)
    check("... in fewer steps", b[2].mean() < a[2].mean(),
          f"mean {a[2].mean():.1f} -> {b[2].mean():.1f}")
    # ids against the exact field at the hit point
    d, ids, _ = s.trace(cam, tgt, res, leaf_lists=False)
    ii, jj = np.nonzero(d >= 0)
    pos = cam + d[ii, jj, None] * rd.reshape(*res, 3)[ii, jj]
    nearest = np.stack([numpy_eval.evaluate(t, pos) for t in rs]).argmin(axis=0)
    check("hit ids name the nearest ribbon (>= 99%)", float((ids[ii, jj] == nearest).mean()) >= 0.99,
          f"{(ids[ii, jj] == nearest).mean():.4f}")


def test_sharing(wgsl_run):
    print("M4 sharing and edits")
    two = wgsl_scene.emit_scene(wgsl_scene.SceneLayout(ribbons(2)), "trace")
    eight = wgsl_scene.emit_scene(wgsl_scene.SceneLayout(ribbons(8)), "trace")
    check("eight ribbons emit the same shader text as two", two == eight)
    rs = ribbons(4)
    s = wgsl_run.WgslScene(rs)
    res, cam, tgt = (80, 50), np.array([2.5, 1.5, -7.0]), np.zeros(3)
    d0, id0, _ = s.trace(cam, tgt, res)
    pipes = dict(s._pipelines)
    edited = ir.Box((3.0, 0.03, 1.2)).at((0, 1.4, 0)).twist(0.5, axis=0, pivot=(0, 1.4, 0))
    s.set_tree(1, edited)
    d1, id1, _ = s.trace(cam, tgt, res)
    check("an edit reuses the compiled pipelines", s._pipelines == pipes and all(
        s._pipelines[k] is pipes[k] for k in pipes))
    hit = d1 >= 0
    changed = (id0 != id1) | (np.abs(d0 - d1) > 1e-3)
    check("... and changes the picture only where object 1 was or is",
          bool((~changed | (id0 == 1) | (id1 == 1)).all()))
    truth = _first_hits([rs[0], edited, rs[2], rs[3]], cam, _rays(res, cam, tgt)).reshape(res)
    th = np.isfinite(truth)
    miss = int((th & ~hit).sum())
    tun = int((th & hit & (d1 > truth + 0.05)).sum())
    check("... and the edited scene matches the brute-force march",
          miss + tun <= 0.005 * th.sum(), f"{th.sum()} hits: {tun} tunnelled, {miss} missed")
    try:
        s.set_tree(0, ir.Sphere(1.0))
        raised = False
    except ValueError:
        raised = True
    check("a different structure is refused", raised)


def test_taichi(wgsl_run):
    print("M5 against the Taichi renderer")
    try:
        import taichi as ti
        ti.init(arch=ti.cpu, offline_cache=False, log_level=ti.WARN)
        from fluidform.primitives import Box, Sphere
        from fluidform.scene_renderer import Scene
    except Exception as e:
        print(f"  [SKIP] Taichi not importable ({e})")
        return
    V = lambda *a: ti.Vector([float(x) for x in a])
    objs = [Box(center=V(-3, 0, 0), bounds=V(0.6, 2.0, 0.6)).apply_twist(0.3, axis=1),
            Box(center=V(0, 0, 0), bounds=V(1.0, 1.0, 1.0)).apply_shear(k_xy=0.4),
            Sphere(center=V(3, 0, 0), radius=1.0), Box(center=V(0, -2.5, 0), bounds=V(6, 0.2, 3))]
    res, cam, tgt = (160, 100), np.array([0, 2, -10.0]), np.zeros(3)
    sc = Scene(objects=objs, res=res, headless=True, build_volume=None, sdf_cache=False)
    sc._build_bvh()
    sc.sync_uniforms()
    u = sc.uniforms[None]
    sc.taa_jitter[None] = ti.Vector([0.0, 0.0])
    sc.render_visibility(V(*cam), V(*tgt), sc.oob_mode, u.has_bv, u.bv_center, u.bv_bounds, 1, 0, 1)
    vid = sc.vis_id.to_numpy()
    th = vid >= 0
    s = wgsl_run.WgslScene([o.to_ir() for o in objs])
    check("four objects, four groups (no sharing here)", s.n_groups == 4)
    for ra, ll in ((False, False), (True, False), (True, True)):
        d, ids, _ = s.trace(cam, tgt, res, ray_aware=ra, leaf_lists=ll)
        wh = d >= 0
        both = th & wh
        ra = f"{ra}, leaf_lists={ll}"
        check(f"ray_aware={ra}: same pixels as render_visibility (<= 1% differ)",
              int((th ^ wh).sum()) <= 0.01 * th.sum(), f"{th.sum()} vs {wh.sum()}, {int((th ^ wh).sum())} differ")
        check(f"ray_aware={ra}: same object ids (>= 99.9% of shared hits)",
              float((vid[both] == ids[both]).mean()) >= 0.999, f"{(vid[both] == ids[both]).mean():.4f}")


def _sphere_blocks(p, ldir, c, r, reach=np.inf):
    """True where the segment p + t*ldir, 0 < t < reach, meets the sphere."""
    oc = p - c
    b = oc @ ldir if oc.ndim == 1 else np.einsum("ij,j->i", oc, ldir) if ldir.ndim == 1 else (oc * ldir).sum(-1)
    cc = (oc * oc).sum(-1) - r * r
    disc = b * b - cc
    t = -b - np.sqrt(np.maximum(disc, 0))
    return (disc > 0) & (t > 0) & (t < reach)


def test_shadows(wgsl_run):
    print("M8 shadow rays against analytic occlusion")
    cam, tgt, res = np.array([0.0, 4.0, -6.0]), np.array([0.0, 0.3, 0.0]), (120, 80)
    c, r = np.array([0.0, 0.7, 0.0]), 0.7
    floor = ir.Box((15.0, 0.1, 15.0)).at((0, -0.1, 0))     # half-extents: top face at y = 0
    ball = ir.Sphere(r).at(tuple(c))
    s = wgsl_run.WgslScene([floor, ball])
    dark = Environment(bg_color=(0, 0, 0), sky_zenith_color=(0, 0, 0), skylight_enabled=False)
    mats = [Material(color=(0.8, 0.8, 0.8)), Material(color=(0.8, 0.8, 0.8))]
    rd = _rays(res, cam, tgt)
    ts = -cam[1] / rd[:, 1]
    on_floor = (rd[:, 1] < 0)
    pts = cam + ts[:, None] * rd
    for name, light in (("sun", Light(pos=(0.6, 1.0, -0.4), intensity=3.0, type=1)),
                        ("point", Light(pos=(1.2, 3.0, -1.0), intensity=30.0, type=0))):
        if light.type == 1:
            ldir = np.asarray(light.pos) / np.linalg.norm(light.pos)
            reach = np.inf
            ld = np.broadcast_to(ldir, pts.shape)
        else:
            dv = np.asarray(light.pos) - pts
            reach = np.linalg.norm(dv, axis=-1)
            ld = dv / reach[:, None]
        occluded = _sphere_blocks(pts + 1e-4 * np.array([0, 1.0, 0]), ld, c, r, reach) & on_floor
        # distance of the ray to the sphere's silhouette: skip a thin band at the shadow edge
        oc = pts - c
        b = (oc * ld).sum(-1)
        miss = np.sqrt(np.maximum((oc * oc).sum(-1) - b * b, 0)) - r
        edge = np.abs(miss) < 0.04
        lit = s.render(cam, tgt, mats, [light], dark, res, shadows=False).reshape(-1, 3).mean(-1)
        shd = s.render(cam, tgt, mats, [light], dark, res, shadows=True).reshape(-1, 3).mean(-1)
        d, ids, _ = s.trace(cam, tgt, res, t_max=64.0)
        fl = (ids.reshape(-1) == 0) & on_floor & ~edge
        want_dark = occluded & fl
        want_lit = ~occluded & fl
        got_dark = shd < 0.02
        bad = int((got_dark != want_dark)[fl].sum())
        check(f"{name}: floor shadow matches the analytic shadow (<= 0.5% of floor pixels differ)",
              bad <= 0.005 * fl.sum() and want_dark.sum() > 100,
              f"{bad} of {int(fl.sum())} differ, {int(want_dark.sum())} in shadow")
        check(f"{name}: unshadowed pixels are untouched by the shadow pass",
              float(np.abs(shd - lit)[want_lit].max()) < 1e-3)
        check(f"{name}: without shadows nothing on the floor is dark",
              int((lit[fl] < 0.02).sum()) == 0 or light.type == 0)
    # a second view: the shadow does not depend on the camera
    cam2 = np.array([4.0, 3.0, 4.0])
    sh2 = s.render(cam2, tgt, mats, [Light(pos=(0.6, 1.0, -0.4), intensity=3.0, type=1)], dark, res, shadows=True)
    check("a second camera also shows the shadow", float((sh2.mean(-1) < 0.02).sum()) > 200)

    # warped occluders: twisted ribbons over a floor, against a brute-force march
    # of the exact field from each floor point toward the sun
    rib = [ribbon(0.8 + 0.5 * k) for k in range(3)]
    s2 = wgsl_run.WgslScene([floor] + rib)
    sun = Light(pos=(0.3, 1.0, -0.5), intensity=3.0, type=1)
    ldir = np.asarray(sun.pos) / np.linalg.norm(sun.pos)
    mats2 = [Material(color=(0.8, 0.8, 0.8))] * 4
    shd2 = s2.render(cam, tgt, mats2, [sun], dark, res, shadows=True).reshape(-1, 3).mean(-1)
    d2, ids2, _ = s2.trace(cam, tgt, res, t_max=64.0)
    fl2 = np.flatnonzero((ids2.reshape(-1) == 0) & on_floor)
    sel = fl2[::3]
    o = pts[sel] + 0.01 * np.array([0, 1.0, 0])
    truth = np.zeros(len(sel), bool)
    for tt in np.arange(0.02, 7.0, 0.01):
        q = o + tt * ldir
        dd = np.min([numpy_eval.evaluate(tr, q) for tr in rib], axis=0)
        truth |= dd <= 0
    got = shd2[sel] < 0.02
    # ignore the rim: floor points whose truth flips under a 2 cm shift of the origin
    o2 = o + 0.02 * np.array([1.0, 0, 0])
    truth2 = np.zeros(len(sel), bool)
    for tt in np.arange(0.02, 7.0, 0.01):
        q = o2 + tt * ldir
        dd = np.min([numpy_eval.evaluate(tr, q) for tr in rib], axis=0)
        truth2 |= dd <= 0
    firm = truth == truth2
    bad = int(((got != truth) & firm).sum())
    check("twisted ribbons cast the brute-force shadow (<= 1% of firm floor points differ)",
          bad <= 0.01 * firm.sum() and truth.sum() > 50,
          f"{bad} of {int(firm.sum())} differ, {int(truth.sum())} in shadow")

    # more leaves along one shadow ray than SHADOW_CAP: the ray walks the BVH and
    # must give the same answer as a scene whose rays keep a list
    many = [ir.Sphere(0.12).at((0.4 * k * ldir[0] + 0.0, 0.5 + 0.4 * k * ldir[1], 0.4 * k * ldir[2]))
            for k in range(wgsl_scene.SHADOW_CAP + 4)]
    s3 = wgsl_run.WgslScene([floor] + many)
    m3 = [Material(color=(0.8, 0.8, 0.8))] * len(s3.layout.trees)
    a3 = s3.render(cam, tgt, m3, [sun], dark, res, shadows=True).mean(-1)
    d3, i3, _ = s3.trace(cam, tgt, res, t_max=64.0)
    fl3 = (i3.reshape(-1) == 0) & on_floor
    ldirs = np.broadcast_to(ldir, pts.shape)
    occ3 = np.zeros(len(pts), bool)
    for k in range(wgsl_scene.SHADOW_CAP + 4):
        ck = np.array([0.4 * k * ldir[0], 0.5 + 0.4 * k * ldir[1], 0.4 * k * ldir[2]])
        occ3 |= _sphere_blocks(pts + 1e-4 * np.array([0, 1.0, 0]), ldirs, ck, 0.12)
    got3 = a3.reshape(-1) < 0.02
    bad3 = int(((got3 != occ3) & fl3).sum())
    check("a ray crossing more than SHADOW_CAP leaves still finds its occluders (BVH fall-back)",
          occ3[fl3].sum() > 5 and bad3 <= 3, f"{bad3} differ, {int(occ3[fl3].sum())} in shadow")



def _glass_centre(R0, tint, bg, max_b):
    """Whitted walk of the ray through a glass sphere's centre (normal
    incidence everywhere, so one reflectance R0 at every interface), as
    ``_GLASS_FN`` does it with the skylight on: an escaped ray adds the
    background, a ray out of bounces adds it too."""
    def walk(entering, depth, w):
        last = depth + 1 >= max_b
        tot = np.zeros(3)
        if entering:
            tot += w * R0 * bg                                  # reflected back to the camera
            wt = w * (1 - R0)
            tot += wt * bg if last else walk(False, depth + 1, wt)
        else:
            tot += w * (1 - R0) * np.asarray(tint) * bg         # leaves the sphere
            wr = w * R0
            tot += wr * bg if last else walk(False, depth + 1, wr)
        return tot
    return walk(True, 0, 1.0)


def test_glass(wgsl_run):
    print("M9 glass")
    cam, tgt, res = np.array([0.0, 0.0, -5.0]), np.zeros(3), (41, 41)
    ci, cj = res[0] // 2, res[1] // 2
    env = Environment(bg_color=(0.2, 0.3, 0.4), use_gradient=False, skylight_enabled=True,
                      skylight_color=(0.6, 0.6, 0.6), skylight_intensity=0.5)
    bg = np.asarray(env.bg_color) + np.asarray(env.skylight_color) * env.skylight_intensity
    tint, ior = (0.9, 1.0, 0.8), 1.5
    ball = ir.Sphere(1.0)
    w = wgsl_run.WgslScene([ball])
    R0 = ((1 - ior) / (1 + ior)) ** 2
    for mb in (2, 3, 5):
        img = w.render(cam, tgt, [Material(color=tint, alpha=0.2, ior=ior)], [], env, res,
                       glass=True, max_bounces=mb)
        want = _aces_gamma(_glass_centre(R0, tint, bg, mb))
        check(f"centre ray through a glass sphere, {mb} bounces: Fresnel series and tint (NumPy)",
              float(np.abs(img[ci, cj] - want).max()) < 2e-3,
              f"{np.round(img[ci, cj], 4)} vs {np.round(want, 4)}")
    clear = w.render(cam, tgt, [Material(color=(1, 1, 1), alpha=0.2, ior=1.0)], [], env, res,
                     glass=True, max_bounces=3)
    check("ior 1 and no tint is invisible (the background everywhere)",
          float(np.abs(clear - _aces_gamma(bg)).max()) < 2e-3, f"{np.abs(clear - _aces_gamma(bg)).max():.1e}")
    a = w.render(cam, tgt, [Material(color=tint, alpha=0.2, ior=ior)], [], env, res, glass=True, max_bounces=3)
    b = w.render(cam, tgt, [Material(color=tint, alpha=0.2, ior=ior)], [], env, res, glass=False)
    check("glass=False shades the same object as an opaque surface (differs)",
          float(np.abs(a - b).max()) > 0.02)
    # opaque scenes are untouched by the glass kernel
    floor = ir.Box((15.0, 0.1, 15.0)).at((0, -0.1, 0))
    s2 = wgsl_run.WgslScene([floor, ir.Sphere(0.7).at((0, 0.7, 0))])
    sun = Light(pos=(0.6, 1.0, -0.4), intensity=3.0, type=1)
    m2 = [Material(color=(0.8, 0.8, 0.8))] * 2
    c2, t2, r2 = np.array([0.0, 4.0, -6.0]), np.array([0.0, 0.3, 0.0]), (60, 40)
    x = s2.render(c2, t2, m2, [sun], env, r2, shadows=True)
    y = s2.render(c2, t2, m2, [sun], env, r2, shadows=True, glass=True)
    check("with no glass in the scene, glass=True renders the same image",
          float(np.abs(x - y).max()) < 1e-6)
    # per-ray leaf lists change nothing: glass over a floor with a wall of small spheres
    # behind it, and a column of more leaves than GLASS_CAP along the central ray
    cols = [ir.Sphere(0.15).at((0.0, 0.0, 2.0 + 0.5 * k)) for k in range(wgsl_scene.GLASS_CAP + 6)]
    scn = wgsl_run.WgslScene([ball] + cols + [ir.Box((15.0, 0.1, 15.0)).at((0, -1.2, 0))])
    mats = [Material(color=tint, alpha=0.2, ior=ior)] + [Material(color=(0.9, 0.3, 0.2))] * len(cols) \
        + [Material(color=(0.7, 0.7, 0.7))]
    sun2 = Light(pos=(0.3, 1.0, -0.6), intensity=3.0, type=1)
    for sh in (False, True):
        a = scn.render(cam, tgt, mats, [sun2], env, (80, 80), 64.0, glass=True, shadows=sh, glass_lists=True)
        b = scn.render(cam, tgt, mats, [sun2], env, (80, 80), 64.0, glass=True, shadows=sh, glass_lists=False)
        check(f"glass rays with leaf lists give the BVH walk's image (shadows={sh}; the central ray "
              f"crosses {len(cols)} > GLASS_CAP leaves)",
              float(np.abs(a - b).max()) < 1e-4, f"max diff {np.abs(a - b).max():.1e}")
    a = scn.render(cam, tgt, mats, [sun2], env, (80, 80), 64.0, glass=True, glass_lists=True)
    plain = scn.render(cam, tgt, mats, [sun2], env, (80, 80), 64.0, glass=False)
    check("... and the glass is visible in that scene", float(np.abs(a - plain).max()) > 0.05)
    # a glass sphere over an emissive floor and an emissive wall, against Taichi's path
    # tracer (its sampling is the Fresnel coin the kernel replaces by weights)
    try:
        import taichi as ti
        ti.init(arch=ti.cpu, offline_cache=False, log_level=ti.WARN)
        from fluidform.primitives import Box, Sphere
        from fluidform.scene_renderer import Scene
    except Exception as e:
        print(f"  [SKIP] Taichi not importable ({e})")
        return
    V = lambda *a: ti.Vector([float(x) for x in a])
    floor_t = Box(center=V(0, -0.1, 0), bounds=V(15, 0.1, 15))
    ball_t = Sphere(center=V(0, 1, 0), radius=1.0)
    wall_t = Box(center=V(0, 1, 4), bounds=V(2.5, 1, 0.2))
    for o, rad in ((floor_t, (0.7, 0.7, 0.7)), (wall_t, (0.9, 0.2, 0.2))):
        o.material.color, o.material.emissivity, o.material.radiance = V(0, 0, 0), 0.1, V(*rad)
    ball_t.material.alpha, ball_t.material.ior, ball_t.material.color = 0.2, 1.5, V(0.9, 1.0, 0.9)
    objs = [floor_t, ball_t, wall_t]
    res3, cam3, tgt3 = (80, 60), np.array([0.0, 1.6, -3.6]), np.array([0.0, 1.0, 0.0])
    sc = Scene(objects=objs, res=res3, headless=True, build_volume=None, sdf_cache=False,
               background_color=[0.2, 0.3, 0.4], use_gradient=False)
    sc.skylight_enabled[None] = 0
    sc._build_bvh()
    sc.sync_uniforms()
    sc.set_render_mode(1)
    sc.sync_uniforms()
    sc._rt_clear()
    for f in range(192):
        sc.render_raytrace_sample(V(*cam3), V(*tgt3), f, 1, sc.rt_max_bounces)
    sc._rt_tonemap()
    ti.sync()
    ref = sc.pixels_accum.to_numpy()
    u = sc.uniforms[None]
    env3 = Environment(tuple(u.bg_color), tuple(u.sky_zenith_color), bool(u.use_gradient),
                       bool(u.skylight_enabled), tuple(u.skylight_color), float(u.skylight_intensity))
    mats = [Material(tuple(o.material.color.to_numpy()), float(o.material.metallic),
                     float(o.material.roughness), float(o.material.emissivity),
                     tuple(o.material.radiance.to_numpy()), float(o.material.alpha),
                     float(o.material.ior)) for o in objs]
    w3 = wgsl_run.WgslScene([o.to_ir() for o in objs])
    img3 = w3.render(cam3, tgt3, mats, [], env3, res3, glass=True, max_bounces=sc.rt_max_bounces)
    ids3 = w3.trace(cam3, tgt3, res3, t_max=64.0)[1]
    err = np.abs(img3 - ref).max(axis=2)
    # Taichi jitters each sample inside the pixel, the kernel does not: leave out pixels
    # within 2 of an edge of the reference
    edge = np.zeros(err.shape, bool)
    for ax in (0, 1):
        dd = np.abs(np.diff(ref, axis=ax)).max(axis=2) > 0.03
        if ax == 0:
            edge[1:] |= dd
            edge[:-1] |= dd
        else:
            edge[:, 1:] |= dd
            edge[:, :-1] |= dd
    far = edge.copy()
    for dx in range(-2, 3):
        for dy in range(-2, 3):
            far |= np.roll(np.roll(edge, dx, 0), dy, 1)
    inner = ~far
    glass_px = (ids3 == 1) & inner
    check("glass over emissive surfaces vs Taichi's path tracer: interior mean error < 2e-3",
          float(err[inner].mean()) < 2e-3 and glass_px.sum() > 100,
          f"{err[inner].mean():.1e} over {int(inner.sum())} pixels ({int(glass_px.sum())} behind the sphere)")
    check("... and no interior pixel is off by more than 0.05 (sampling noise)",
          float(err[inner].max()) < 0.05, f"max {err[inner].max():.3f}")
    # WGSL leaves pow(x, y) undefined for x < 0. A near head-on ray has cos_i a rounding
    # step above 1, and software Vulkan (lavapipe) returned NaN, which tonemapped to a black
    # pixel; Metal tolerates it. Keep Schlick's base clamped.
    check("... and Schlick's pow base is clamped to >= 0 (lavapipe gave NaN at cos > 1)",
          "pow(1.0 - cos" not in Path(wgsl_scene.__file__).read_text())
    off3 = w3.render(cam3, tgt3, mats, [], env3, res3, glass=False)
    check("... where treating the sphere as opaque is wrong (the check has teeth)",
          float(np.abs(off3 - ref).max(axis=2)[glass_px].mean()) > 20 * float(err[glass_px].mean()))


def _mixed_grid():
    objs = []
    for i in range(4):
        for j in range(4):
            for k in range(4):
                c = (2.2 * (i - 1.5), 2.2 * (j - 1.5), 2.2 * (k - 1.5))
                m = (i + j + k) % 3
                if m == 0:
                    objs.append(ir.Sphere(0.8).at(c))
                elif m == 1:
                    objs.append(ir.Box((0.6, 0.6, 0.6)).at(c).twist(0.5, axis=1, pivot=c))
                else:
                    objs.append(ir.Box((0.6, 0.5, 0.7)).at(c).shear((0.3, 0, 0, 0, 0, 0), pivot=c))
    return objs


def test_relaxed(wgsl_run):
    print("M10 relaxed tracing")
    flags = wgsl_scene.SceneLayout([ir.Box((1, 1, 1)), ir.Box((1, 1, 1)).subtract(ir.Sphere(0.5)),
                                    ir.Box((1, 1, 1)).intersect(ir.Gyroid(1.7, 0.25)).twist(0.2),
                                    ir.Box((1, 1, 1)).union(ir.Sphere(0.5), k=0.2)]).obj_table[:, 2]
    check("subtract and intersect objects are flagged unrelaxable, others are not",
          list(flags) == [0, 1, 1, 0], str(list(flags)))
    # eight thin twisted ribbons against the brute-force march
    res, cam, tgt = (120, 75), np.array([2.5, 1.5, -7.0]), np.zeros(3)
    rib = ribbons(8)
    s = wgsl_run.WgslScene(rib)
    truth = _first_hits(rib, cam, _rays(res, cam, tgt), t_max=16.0).reshape(res)
    hit = np.isfinite(truth)
    d0, _, s0 = s.trace(cam, tgt, res, relaxed=True, omega_max=1.0)
    d1, _, s1 = s.trace(cam, tgt, res, relaxed=True)
    tun = int((hit & (d1 >= 0) & (d1 > truth + 0.05)).sum())
    mis = int((hit & (d1 < 0)).sum())
    check("ribbons: relaxed hits match the brute-force march (<= 0.5% tunnelled or missed)",
          tun + mis <= 0.005 * hit.sum(), f"{hit.sum()} hits: {tun} tunnelled, {mis} missed")
    check("ribbons: same pixels as the unrelaxed kernel (<= 0.1% differ)",
          int(((d0 >= 0) ^ (d1 >= 0)).sum()) <= 0.001 * (d0 >= 0).sum(),
          f"{int(((d0 >= 0) ^ (d1 >= 0)).sum())} of {int((d0 >= 0).sum())}")
    check("ribbons: at least 10% fewer steps than the same kernel unrelaxed",
          s1.mean() <= 0.9 * s0.mean(), f"{s0.mean():.2f} -> {s1.mean():.2f} ({100 * (1 - s1.mean() / s0.mean()):.0f}% fewer)")
    # the BVH-walk fallback relaxes too
    dw0, _, sw0 = s.trace(cam, tgt, res, leaf_lists=False, ray_aware=False)
    dw1, _, sw1 = s.trace(cam, tgt, res, leaf_lists=False, ray_aware=False, relaxed=True)
    check("... and so does the BVH walk (same pixels, fewer steps)",
          int(((dw0 >= 0) ^ (dw1 >= 0)).sum()) <= 0.001 * (dw0 >= 0).sum() and sw1.mean() < 0.9 * sw0.mean(),
          f"{sw0.mean():.2f} -> {sw1.mean():.2f}")
    # 64 mixed objects: a ray's leaf list must keep the objects its last step crossed, or
    # relaxation tunnels (1.3% of the hits before the fix)
    grid = _mixed_grid()
    g = wgsl_run.WgslScene(grid)
    cam2, res2 = np.array([9.0, 7.0, -14.0]), (200, 125)
    e0, _, t0 = g.trace(cam2, tgt, res2, 64.0, relaxed=True, omega_max=1.0)
    e1, _, t1 = g.trace(cam2, tgt, res2, 64.0, relaxed=True)
    lost, extra = int(((e0 >= 0) & (e1 < 0)).sum()), int(((e0 < 0) & (e1 >= 0)).sum())
    check("64 mixed objects: relaxed loses and gains <= 0.05% of the hits",
          lost <= 0.0005 * (e0 >= 0).sum() and extra <= 0.0005 * (e0 >= 0).sum(),
          f"{lost} lost, {extra} gained of {int((e0 >= 0).sum())}")
    both = (e0 >= 0) & (e1 >= 0)
    check("... at the same depths (99.9% within 0.05)",
          float((np.abs(e0 - e1)[both] < 0.05).mean()) >= 0.999,
          f"{(np.abs(e0 - e1)[both] < 0.05).mean():.4f}")
    check("... in fewer steps", t1.mean() < t0.mean(), f"{t0.mean():.2f} -> {t1.mean():.2f}")
    # a subtract/intersect object is never relaxed: its steps are the unrelaxed kernel's
    ci = [ir.Box((1.6, 1.6, 1.6)).intersect(ir.Gyroid(1.7, 0.25)),
          ir.Box((1.0, 1.0, 1.0)).subtract(ir.Sphere(0.8)).at((3.5, 0, 0))]
    sc = wgsl_run.WgslScene(ci)
    cam3, tgt3, res3 = np.array([1.0, 1.5, -7.0]), np.array([1.5, 0, 0.0]), (100, 60)
    f0 = sc.trace(cam3, tgt3, res3, 30.0, relaxed=True, omega_max=1.0)
    f1 = sc.trace(cam3, tgt3, res3, 30.0, relaxed=True)
    check("CSG intersect/subtract objects: relaxed steps equal the unrelaxed kernel's",
          np.array_equal(f0[2], f1[2]) and np.array_equal(f0[0] >= 0, f1[0] >= 0))


def _node_grid():
    """One of each new bounded node on a 5x5 grid, a TPMS lattice and a grid lattice clipped by boxes."""
    N = ir
    shapes = [N.Torus(0.7, 0.25), N.Cylinder(0.5, 0.8), N.Pipe(0.9, 0.5, 0.15), N.RoundedBox((0.5, 0.4, 0.3), 0.1),
              N.Ellipsoid((0.7, 0.4, 0.5)), N.RoundedCylinder(0.5, 0.12, 0.8), N.Link(0.3, 0.45, 0.12),
              N.RoundCone(0.4, 0.2, 0.9), N.Cone(0.5, 0.15, 0.9), N.Pyramid(0.9, 0.7), N.HexPrism(0.5, 0.7),
              N.Octahedron(0.7), N.TriangularPrism(0.5, 0.7), N.CutSphere(0.6, 0.2), N.CutHollowSphere(0.6, 0.2, 0.08),
              N.SolidAngle(0.7, 0.7), N.DeathStar(0.6, 0.35, 0.5), N.Vesica(0.7, 0.3),
              N.Helix(0.45, 1.2, 0.6, 0.1), N.Thread(0.5, 0.6, 0.4, 0.02, 0.1)]
    objs = []
    for k, sh in enumerate(shapes):
        i, j = k % 5, k // 5
        objs.append(sh.at((-4.0 + 2.0 * i, 3.2 - 1.6 * j, 0.0), (0.0, 0.2, 0.0, np.sqrt(1 - 0.04))))
    box = N.Box((0.8, 0.8, 0.8))
    lattices = [N.Gyroid(0.9, 0.2), N.SchwarzP(0.9, 0.2), N.Neovius(0.9, 0.2), N.FischerKoch(0.9, 0.2),
                N.GridLattice(0.7, 0.12, 2), N.GyroidShell(0.9, 0.2), N.Gyroid(0.9, 0.2, coords=1),
                N.CurvilinearGyroid(0.9, 0.2, 6.0, 0.0, 0.25, 0.0, 1.0, 0.0, mask=2)]
    for k, lat in enumerate(lattices, start=len(shapes)):
        objs.append(box.intersect(lat).at((-4.0 + 2.0 * (k % 5), 3.2 - 1.6 * (k // 5), 0.0)))
    return objs


def test_new_nodes(wgsl_run):
    print("M11 the new nodes")
    objs = _node_grid()
    s = wgsl_run.WgslScene(objs)
    pts = RNG.uniform([-5.5, -4.5, -1.5], [5.5, 4.5, 1.5], (20_000, 3))
    d, ids = s.evaluate(pts)
    ref = np.stack([numpy_eval.evaluate(t, pts) for t in objs])
    lo = ref.min(axis=0)
    dl, il = _linear(wgsl_run.WgslScene(objs)).evaluate(pts)
    check(f"{len(objs)} objects: the unpruned field equals the NumPy minimum",
          float(np.abs(dl - lo).max()) < 5e-4, f"max err {np.abs(dl - lo).max():.1e}")
    # TriangularPrism's SDF under-estimates distance (a lower bound), so box-distance
    # pruning may return more than the linear minimum away from the surface; it
    # must never return less, and must agree near the surface where tracing looks.
    near = lo < 0.05
    check("the BVH-pruned field is never below the minimum", float((d - lo).min()) > -5e-4,
          f"min diff {(d - lo).min():.1e}")
    check("... and equals it within 0.05 of a surface", float(np.abs(d - lo)[near].max()) < 5e-4,
          f"{int(near.sum())} points, max err {np.abs(d - lo)[near].max():.1e}")
    srt = np.sort(ref, axis=0)
    clear = near & ((srt[1] - srt[0]) > 1e-2)
    check("... with the right object id", bool((ids[clear] == ref.argmin(axis=0)[clear]).all()))
    check("every new node is bounded (the BVH holds them all)", len(s.layout.unbounded) == 0,
          f"{len(s.layout.unbounded)} unbounded")
    # the BVH-pruned field is still a lower bound's worth of correct where it matters: the march
    res, cam, tgt = (120, 90), np.array([0.0, 0.0, -13.0]), np.array([0.0, 0.0, 0.0])
    rd = _rays(res, cam, tgt)
    truth = _first_hits(objs, cam, rd, t_max=18.0, step=0.01).reshape(res)
    hit = np.isfinite(truth)
    for ra, ll in ((False, False), (True, False), (True, True)):
        dd, ii, _ = s.trace(cam, tgt, res, 24.0, ray_aware=ra, leaf_lists=ll)
        got = dd >= 0
        tun = int((hit & got & (dd > truth + 0.08)).sum())
        miss = int((hit & ~got).sum())
        check(f"trace ray_aware={ra}, leaf_lists={ll}: <= 1% tunnelled or missed against the brute-force march",
              tun + miss <= 0.01 * hit.sum(), f"{hit.sum()} hits: {tun} tunnelled, {miss} missed")
    dr, _, _ = s.trace(cam, tgt, res, 24.0, relaxed=True)
    check("relaxed tracing hits the same pixels (<= 0.5% differ)",
          int(((dr >= 0) ^ (dd >= 0)).sum()) <= 0.005 * hit.sum())


def test_new_nodes_taichi(wgsl_run):
    print("M11 the new nodes against the Taichi renderer")
    try:
        import taichi as ti
        ti.init(arch=ti.cpu, offline_cache=False, log_level=ti.WARN)
        from fluidform import primitives as P
        from fluidform import infills as I
        from fluidform.scene_renderer import Scene
    except Exception as e:
        print(f"  [SKIP] Taichi not importable ({e})")
        return
    V = lambda *a: ti.Vector([float(x) for x in a])
    q = V(0.0, 0.0, 0.0, 1.0)
    objs = [P.Torus(V(-4.5, 1.5, 0), 0.9, 0.3, orientation=q).apply_twist(0.2, axis=1),
            P.HexPrism(V(-1.5, 1.5, 0), 0.6, 0.8, q).apply_twist(0.3, axis=1),
            P.Pipe(1.4, 0.7, 0.2, V(1.5, 1.5, 0), q).apply_twist(0.2, axis=0),
            P.RoundedBox(V(4.5, 1.5, 0), V(0.7, 0.5, 0.4), 0.15, q).apply_twist(0.3, axis=1),
            P.Cone(0.7, 0.2, 1.4, V(-4.5, -1.5, 0), q).apply_twist(0.3, axis=1),
            P.TriangularPrism(V(-1.5, -1.5, 0), 0.7, 1.0, q).apply_twist(0.3, axis=1),
            P.Octahedron(V(1.5, -1.5, 0), 0.9, q).apply_twist(0.3, axis=1),
            P.Helix(0.7, 1.6, 0.8, 0.12, V(-3.0, 0.0, 0), q).apply_twist(0.2, axis=1),
            P.Thread("M3", length=1.5, center=V(3.0, 0.0, 0), orientation=q).apply_twist(0.2, axis=1),
            I.Gyroid(1.0, 0.2, V(4.5, -1.5, 0), q).intersection(P.Box(center=V(4.5, -1.5, 0), bounds=V(0.8, 0.8, 0.8)))]
    res, cam, tgt = (160, 100), np.array([0, 0, -12.0]), np.zeros(3)
    sc = Scene(objects=objs, res=res, headless=True, build_volume=None, sdf_cache=False)
    sc._build_bvh()
    sc.sync_uniforms()
    u = sc.uniforms[None]
    sc.taa_jitter[None] = ti.Vector([0.0, 0.0])
    sc.render_visibility(V(*cam), V(*tgt), sc.oob_mode, u.has_bv, u.bv_center, u.bv_bounds, 1, 0, 1)
    vid = sc.vis_id.to_numpy()
    th = vid >= 0
    trees = [o.to_ir() for o in objs]
    check("the twisted classes route through the IR (finite bounds, no Native part)",
          all(ir.analysis.finite_bounds(t) is not None for t in trees))
    s = wgsl_run.WgslScene(trees)
    for ra, ll in ((False, False), (True, True)):
        d, ids, _ = s.trace(cam, tgt, res, ray_aware=ra, leaf_lists=ll)
        wh = d >= 0
        both = th & wh
        check(f"ray_aware={ra}, leaf_lists={ll}: same pixels as render_visibility (<= 1% differ)",
              int((th ^ wh).sum()) <= 0.01 * th.sum(), f"{th.sum()} vs {wh.sum()}, {int((th ^ wh).sum())} differ")
        check(f"ray_aware={ra}, leaf_lists={ll}: same object ids (>= 99.9% of shared hits)",
              float((vid[both] == ids[both]).mean()) >= 0.999, f"{(vid[both] == ids[both]).mean():.4f}")


def _stl_mesh():
    """A squashed icosphere MeshObject (vertex-sampled grid; sits at the origin)."""
    import tempfile
    import trimesh
    from fluidform.mesh_object import MeshObject
    m = trimesh.creation.icosphere(subdivisions=2, radius=0.9)
    m.apply_scale([1.2, 0.8, 1.0])
    with tempfile.TemporaryDirectory() as d:
        m.export(f"{d}/m.stl")
        return MeshObject(f"{d}/m.stl", grid_res=24)


def test_grid_nodes(wgsl_run):
    print("M12 grid-backed primitives (GridSDF): the data rides in the parameter buffer")
    try:
        import taichi as ti
        ti.init(arch=ti.cpu, offline_cache=False, log_level=ti.WARN)
        from fluidform import primitives as P
    except Exception as e:
        print(f"  [SKIP] Taichi not importable ({e})")
        return
    V = lambda *a: ti.Vector([float(x) for x in a])
    q = V(0.0, 0.38, 0.0, 0.925)
    hull = [(1.2, 1.0, 1.0), (1.0, -1.1, -1.0), (-1.0, 1.0, -1.2), (-1.0, -1.0, 1.1)]
    objs = [P.Polyhedron(hull, V(-3.5, 0.0, 0.0), q, grid_res=24),
            P.RevolutionSolid([(0.3, -1.0), (1.0, -0.5), (1.0, 0.5), (0.3, 1.0)], V(0.0, -2.2, 0.0), grid_res=24),
            P.Spline([(2, -1, 0), (3, 1, 0.5), (4, 0, 0), (4.5, -1, 0.3)], radius=0.3, grid_res=24),
            P.Sphere(center=V(0.0, 2.6, 0.0), radius=0.7),
            _stl_mesh()]
    objs[1].union(P.Sphere(center=V(0.9, -2.2, 0.0), radius=0.5), k=0.2)  # an operator makes it an IR object
    objs[4].union(P.Sphere(center=V(0.0, 1.0, 0.0), radius=0.3), k=0.1)
    trees = [o.to_ir() for o in objs]
    s = wgsl_run.WgslScene(trees)
    pts = RNG.uniform([-5.5, -3.0, -2.0], [6.0, 3.5, 2.0], (20_000, 3))
    d, ids = s.evaluate(pts)
    ref = np.stack([numpy_eval.evaluate(t, pts) for t in trees])
    lo = ref.min(axis=0)
    dl, _ = _linear(wgsl_run.WgslScene(trees)).evaluate(pts)
    check("four grids and a sphere: the unpruned field equals the NumPy minimum (grid data in the buffer)",
          float(np.abs(dl - lo).max()) < 5e-3, f"max err {np.abs(dl - lo).max():.1e}")
    near = lo < 0.05
    check("... the pruned field agrees near surfaces", float(np.abs(d - lo)[near].max()) < 5e-3,
          f"{int(near.sum())} points")
    padded = trees
    sp = wgsl_run.WgslScene(padded)
    res, cam, tgt = (120, 80), np.array([0.5, 0.5, -11.0]), np.array([0.5, 0.0, 0.0])
    rd = _rays(res, cam, tgt)
    truth = _first_hits(padded, cam, rd, t_max=18.0, step=0.01).reshape(res)
    hit = np.isfinite(truth)
    for ra, ll in ((False, False), (True, True)):
        dd, ii, _ = sp.trace(cam, tgt, res, 24.0, ray_aware=ra, leaf_lists=ll)
        got = dd >= 0
        tun = int((hit & got & (dd > truth + 0.08)).sum())
        miss = int((hit & ~got).sum())
        check(f"trace ray_aware={ra}, leaf_lists={ll}: <= 2% tunnelled or missed", tun + miss <= 0.02 * hit.sum(),
              f"{hit.sum()} hits: {tun} tunnelled, {miss} missed")
    check("the grids sit once each after the slots", len(s.layout.grid_offsets) == 4
          and len(s.layout.params) == s.layout.n_slots + sum(
              g.array().size + 4 * g.n_planes for g in s.layout.grid_offsets))


def test_grid_taichi(wgsl_run):
    print("M12 grid-backed primitives against the Taichi renderer")
    try:
        import taichi as ti
        ti.init(arch=ti.cpu, offline_cache=False, log_level=ti.WARN)
        from fluidform import primitives as P
        from fluidform.scene_renderer import Scene
    except Exception as e:
        print(f"  [SKIP] Taichi not importable ({e})")
        return
    V = lambda *a: ti.Vector([float(x) for x in a])
    q = V(0.0, 0.38, 0.0, 0.925)
    hull = [(1.2, 1.0, 1.0), (1.0, -1.1, -1.0), (-1.0, 1.0, -1.2), (-1.0, -1.0, 1.1)]
    objs = [P.Polyhedron(hull, V(-3.5, 0.0, 0.0), q, grid_res=24).apply_twist(0.2, axis=1),
            P.RevolutionSolid([(0.3, -1.0), (1.0, -0.5), (1.0, 0.5), (0.3, 1.0)], V(0.0, -2.2, 0.0), grid_res=24
                              ).union(P.Sphere(center=V(0.9, -2.2, 0.0), radius=0.5), k=0.2),
            P.Spline([(2, -1, 0), (3, 1, 0.5), (4, 0, 0), (4.5, -1, 0.3)], radius=0.3, grid_res=24
                     ).apply_twist(0.2, axis=1),
            _stl_mesh().apply_twist(0.2, axis=1)]
    res, cam, tgt = (160, 100), np.array([0.5, 0.0, -12.0]), np.array([0.5, 0.0, 0.0])
    sc = Scene(objects=objs, res=res, headless=True, build_volume=None, sdf_cache=False)
    sc._build_bvh()
    sc.sync_uniforms()
    u = sc.uniforms[None]
    sc.taa_jitter[None] = ti.Vector([0.0, 0.0])
    sc.render_visibility(V(*cam), V(*tgt), sc.oob_mode, u.has_bv, u.bv_center, u.bv_bounds, 1, 0, 1)
    vid = sc.vis_id.to_numpy()
    th = vid >= 0
    s = wgsl_run.WgslScene([o.to_ir() for o in objs])
    for ra, ll in ((False, False), (True, True)):
        d, ids, _ = s.trace(cam, tgt, res, ray_aware=ra, leaf_lists=ll)
        wh = d >= 0
        both = th & wh
        check(f"ray_aware={ra}, leaf_lists={ll}: same pixels as render_visibility (<= 3% differ: silhouettes of thin tubes)",
              int((th ^ wh).sum()) <= 0.03 * th.sum(), f"{th.sum()} vs {wh.sum()}, {int((th ^ wh).sum())} differ")
        check(f"ray_aware={ra}, leaf_lists={ll}: same object ids (>= 99.9% of shared hits)",
              float((vid[both] == ids[both]).mean()) >= 0.999, f"{(vid[both] == ids[both]).mean():.4f}")


def _domain_objects(ff, P, V, twist=True):
    objs = [ff.Box(center=V(-3.2, 0.0, 0.0), bounds=V(1.2, 0.25, 0.3)).apply_bend(0.6),
            ff.Sphere(center=V(1.4, 0.0, 0.0), radius=0.4).apply_pattern_circular(5),
            ff.Sphere(center=V(0.0, -3.0, 0.0), radius=0.35).tile(period_x=1.8, period_z=1.8),
            (P.Torus(V(0.0, 2.2, 0.0), 0.7, 0.2).apply_twist(0.3) if twist else P.Torus(V(0.0, 2.2, 0.0), 0.7, 0.2)
             ).apply_pattern_grid((1.8, 1.8, 1.8), (3, 1, 1))]
    if twist:  # a rough surface is steeper than a distance: the scene guards it, as it does a twist
        objs.append(ff.Sphere(center=V(4.4, 1.0, 0.0), radius=0.6).surface_roughen(2.0, 0.05, 3))
    return objs


def test_domain_nodes(wgsl_run):
    print("M13 bend, tile and the patterns: bounded and infinite objects in one scene")
    try:
        import taichi as ti
        ti.init(arch=ti.cpu, offline_cache=False, log_level=ti.WARN)
        import fluidform as ff
        from fluidform import primitives as P
        from fluidform.ir import analysis as ir_analysis
    except Exception as e:
        print(f"  [SKIP] Taichi not importable ({e})")
        return
    V = lambda *a: ti.Vector([float(x) for x in a])
    objs = _domain_objects(ff, P, V, twist=False)  # a twist or a roughen rescales the scene field (the guard)
    trees = [o.to_ir() for o in objs]
    check("the infinite tile has no bounds, the others do",
          [ir_analysis.finite_bounds(t) is not None for t in trees] == [True, True, False, True])
    s = wgsl_run.WgslScene(trees)
    pts = RNG.uniform([-6.0, -4.0, -4.0], [6.0, 4.0, 4.0], (20_000, 3))
    d, ids = s.evaluate(pts)
    ref = np.stack([numpy_eval.evaluate(t, pts) for t in trees])
    lo = ref.min(axis=0)
    dl, _ = _linear(wgsl_run.WgslScene(trees)).evaluate(pts)
    ok = np.abs(dl - lo) < 5e-3
    check("the unpruned field equals the NumPy minimum (all but fold-edge points)", float(ok.mean()) >= 0.999,
          f"{float(ok.mean()):.4f} within tolerance")
    near = lo < 0.05
    ok = np.abs(d - lo)[near] < 5e-3
    check("... the pruned field agrees near surfaces", float(ok.mean()) >= 0.999, f"{int(near.sum())} points")


def test_domain_taichi(wgsl_run):
    print("M13 bend, tile and the patterns against the Taichi renderer")
    try:
        import taichi as ti
        ti.init(arch=ti.cpu, offline_cache=False, log_level=ti.WARN)
        import fluidform as ff
        from fluidform import primitives as P
        from fluidform.scene_renderer import Scene
    except Exception as e:
        print(f"  [SKIP] Taichi not importable ({e})")
        return
    V = lambda *a: ti.Vector([float(x) for x in a])
    objs = _domain_objects(ff, P, V)
    res, cam, tgt = (160, 100), np.array([0.0, 0.0, -13.0]), np.array([0.0, -0.5, 0.0])
    sc = Scene(objects=objs, res=res, headless=True, build_volume=None, sdf_cache=False)
    sc._build_bvh()
    sc.sync_uniforms()
    u = sc.uniforms[None]
    sc.taa_jitter[None] = ti.Vector([0.0, 0.0])
    sc.render_visibility(V(*cam), V(*tgt), sc.oob_mode, u.has_bv, u.bv_center, u.bv_bounds, 1, 0, 1)
    vid = sc.vis_id.to_numpy()
    th = vid >= 0
    s = wgsl_run.WgslScene([o.to_ir() for o in objs])
    for ra, ll in ((False, False), (True, True)):
        d, ids, _ = s.trace(cam, tgt, res, 200.0, ray_aware=ra, leaf_lists=ll)  # past the tile floor, which runs to the horizon
        wh = d >= 0
        both = th & wh
        check(f"ray_aware={ra}, leaf_lists={ll}: same pixels as render_visibility (<= 3% differ)",
              int((th ^ wh).sum()) <= 0.03 * th.sum(), f"{th.sum()} vs {wh.sum()}, {int((th ^ wh).sum())} differ")
        check(f"ray_aware={ra}, leaf_lists={ll}: same object ids (>= 99.9% of shared hits)",
              float((vid[both] == ids[both]).mean()) >= 0.999, f"{(vid[both] == ids[both]).mean():.4f}")


def _section_objects(ff, V):
    from fluidform.evolving_section import (EvolvingSection, FingeringSection, MazeSection,
                                            SplittingSection)
    return [EvolvingSection(SplittingSection(levels=2, width=8.0, start_diameter=3.0), 12.0, band=(None, 0.0),
                            center=V(-13.0, 0.0, 0.0)),
            EvolvingSection(MazeSection(radius=6.0, cell=2.0, channel_width=0.8, hub_diameter=2.0, seed=3), 12.0,
                            band=(0.0, 0.5), center=V(0.0, 0.0, 0.0)),
            EvolvingSection(FingeringSection(radius=5.0, levels=2, branching=2, bake_res=64, bake_stations=21,
                                             bake_levels=(-0.35, 0.35)), 12.0, band=(-0.35, 0.35),
                            center=V(13.0, 0.0, 0.0))]


def test_section_nodes(wgsl_run):
    print("M14 section solids (Splitting, Maze, Fingering): their tables share one parameter buffer")
    try:
        import taichi as ti
        ti.init(arch=ti.cpu, offline_cache=False, log_level=ti.WARN)
        import fluidform as ff
        from fluidform.ir import analysis as ir_analysis
    except Exception as e:
        print(f"  [SKIP] Taichi not importable ({e})")
        return
    V = lambda *a: ti.Vector([float(x) for x in a])
    objs = _section_objects(ff, V)
    trees = [o.to_ir() for o in objs]
    check("each is bounded", all(ir_analysis.finite_bounds(t) is not None for t in trees))
    s = wgsl_run.WgslScene(trees)
    pts = RNG.uniform([-22.0, -3.0, -8.0], [22.0, 15.0, 8.0], (20_000, 3))
    d, ids = s.evaluate(pts)
    ref = np.stack([numpy_eval.evaluate(t, pts) for t in trees])
    lo = ref.min(axis=0)
    dl, _ = _linear(wgsl_run.WgslScene(trees)).evaluate(pts)
    ok = np.abs(dl - lo) < 5e-3
    check("the unpruned field equals the NumPy minimum", float(ok.mean()) >= 0.999, f"{float(ok.mean()):.4f} within tolerance")
    near = lo < 0.05
    ok = np.abs(d - lo)[near] < 5e-3
    check("... the pruned field agrees near surfaces", float(ok.mean()) >= 0.999, f"{int(near.sum())} points")


def test_section_taichi(wgsl_run):
    print("M14 section solids against the Taichi renderer and a brute-force march")
    try:
        import taichi as ti
        ti.init(arch=ti.cpu, offline_cache=False, log_level=ti.WARN)
        import fluidform as ff
        from fluidform.scene_renderer import Scene
    except Exception as e:
        print(f"  [SKIP] Taichi not importable ({e})")
        return
    V = lambda *a: ti.Vector([float(x) for x in a])
    objs = _section_objects(ff, V)
    res, cam, tgt = (80, 50), np.array([0.0, 6.0, -36.0]), np.array([0.0, 6.0, 0.0])
    sc = Scene(objects=objs, res=res, headless=True, build_volume=None, sdf_cache=False)
    sc._build_bvh()
    sc.sync_uniforms()
    u = sc.uniforms[None]
    sc.taa_jitter[None] = ti.Vector([0.0, 0.0])
    sc.render_visibility(V(*cam), V(*tgt), sc.oob_mode, u.has_bv, u.bv_center, u.bv_bounds, 1, 0, 1)
    vid = sc.vis_id.to_numpy()
    th = vid >= 0
    trees = [o.to_ir() for o in objs]
    truth = np.full(res[0] * res[1], np.inf)
    rd = _rays(res, cam, tgt)
    for t in np.arange(25.0, 52.0, 0.03):
        dd = np.min([numpy_eval.evaluate(tr, cam + t * rd) for tr in trees], axis=0)
        truth[(dd <= 0) & np.isinf(truth)] = t
    tt = np.isfinite(truth).reshape(res)
    s = wgsl_run.WgslScene(trees)
    for ra, ll in ((False, False), (True, True)):
        d, ids, _ = s.trace(cam, tgt, res, 80.0, ray_aware=ra, leaf_lists=ll)
        wh = d >= 0
        both = th & wh
        miss = int((tt & ~wh).sum())
        extra = int((~tt & wh).sum())
        # The baked (Fingering) band is a conservative distance, so a ray can
        # stop a bake-error short of a face: extra hits, never missed ones.
        check(f"ray_aware={ra}, leaf_lists={ll}: no hit of the brute-force march is missed",
              miss <= 0.005 * tt.sum(), f"{tt.sum()} hits, {miss} missed, {extra} stopped early")
        check(f"ray_aware={ra}, leaf_lists={ll}: stopped-early hits stay below 15% of the hits",
              extra <= 0.15 * tt.sum())
        check(f"ray_aware={ra}, leaf_lists={ll}: same object ids as render_visibility (>= 99.9% of shared hits)",
              float((vid[both] == ids[both]).mean()) >= 0.999, f"{(vid[both] == ids[both]).mean():.4f}")
    check("render_visibility finds the brute-force hits too (<= 3% missed)",
          int((tt & ~th).sum()) <= 0.03 * tt.sum(), f"{int((tt & ~th).sum())} of {tt.sum()} missed")


if __name__ == "__main__":
    test_layout()
    try:
        from fluidform.ir import wgsl_run
        if not wgsl_run.available():
            raise RuntimeError("no wgpu adapter")
    except Exception as e:
        print(f"  [SKIP] M2-M5: wgpu unavailable ({e})")
    else:
        test_field(wgsl_run)
        test_trace(wgsl_run)
        test_sharing(wgsl_run)
        test_taichi(wgsl_run)
        test_leaf_lists(wgsl_run)
        test_shading(wgsl_run)
        test_shading_taichi(wgsl_run)
        test_shadows(wgsl_run)
        test_glass(wgsl_run)
        test_relaxed(wgsl_run)
        test_new_nodes(wgsl_run)
        test_new_nodes_taichi(wgsl_run)
        test_grid_nodes(wgsl_run)
        test_grid_taichi(wgsl_run)
        test_domain_nodes(wgsl_run)
        test_domain_taichi(wgsl_run)
        test_section_nodes(wgsl_run)
        test_section_taichi(wgsl_run)
        test_twist_stack(wgsl_run)
        test_twist_chain(wgsl_run)
    failed = _results.count(False)
    print(f"\n{len(_results) - failed}/{len(_results)} checks passed")
    sys.exit(1 if failed else 0)
