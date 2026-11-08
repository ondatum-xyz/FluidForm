"""
Tests/test_sdf_ir_render.py
===========================
SDF IR phase 3 (Docs/SDF_IR.md): the renderer uses the IR's metadata.

  P1  bounds: an IR-built object gets its IR-proven bounds as a certificate
      (sdf_bounds_hint), so its BVH leaf is bounded and rays can be culled
      against it; the bounds follow edits; GPU-CSG objects get none
  P2  step guard: twisted/sheared IR-built fields are scaled by 1/L inside
      their bounds (plus margin) and replaced by the box distance outside,
      which makes them conservative (|grad| <= 1, never above the distance
      to the solid)
  P3  no tunnelling: the visibility pass, against a brute-force march of the
      exact field, on thin strongly twisted ribbons (which tunnel without
      the guard: checked with IR routing off)
  P4  rerouting: CSG followed by a warp, chained CSG and a composed operand
      render their whole IR-built SDF (the obj_buffer CSG slot used to drop
      everything but base ∘ operand); composing after the scene collected
      its objects keeps the old encoding (with a warning)
  P5  live edits: a fully-IR object reads its values from Scene.ir_params,
      so moving / resizing / rotating it renders after a sync with no
      recompile (closures stay baked: checked with routing off), and its BVH
      bounds are those of what was uploaded; a Native part keeps the old
      baked behaviour with no certified bounds
  P6  the SDF-cache bake is unguarded: grid edits (offset, shell) read it
      as distances, and near the surface the twisted field is close to one
  P7  per-point twist guard: no solid within the guarded distance, before
      and after an edit; steps at least as long as the constant guard's
  P7b stacked same-axis twists: the same guard with the summed rate; different
      axes or a shear keep the constant; pivots off one axis line disable the bound
  P8  shared dispatch: live objects of one structure compile one block
      (Scene._ir_groups), each reads its own parameter slots, and editing one
      changes only that one, with no recompile

Run standalone:
    python Tests/test_sdf_ir_render.py
"""
import logging
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import taichi as ti

ti.init(arch=ti.cpu, offline_cache=False)

from fluidform import ir
from fluidform.ir import numpy_eval
from fluidform.primitives import Box, Sphere
from fluidform.scene_renderer import Scene, _ir_guard_values

RNG = np.random.default_rng(11)
_results = []


def check(name, ok, detail=""):
    _results.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def V(*a):
    return ti.Vector([float(x) for x in a])


def built(make, routing):
    ir.set_routing(routing)
    try:
        return make()
    finally:
        ir.set_routing(True)


def scene_of(objs, res=(8, 8)):
    s = Scene(objects=objs, res=res, headless=True, build_volume=None, sdf_cache=False)
    s._build_bvh()
    return s


def sample(obj, pts):
    @ti.kernel
    def run(p: ti.types.ndarray(dtype=ti.math.vec3, ndim=1),
            out: ti.types.ndarray(dtype=ti.f32, ndim=1)):
        for i in range(p.shape[0]):
            out[i] = obj.SDF(p[i])

    out = np.empty(len(pts), np.float32)
    run(np.ascontiguousarray(pts, np.float32), out)
    return out


@ti.kernel
def scene_sdf(scene: ti.template(), p: ti.types.ndarray(dtype=ti.math.vec3, ndim=1),
              out: ti.types.ndarray(dtype=ti.f32, ndim=1)):
    for i in range(p.shape[0]):
        d, _ = scene.scene_sdf_with_id(p[i], 1, 0.)
        out[i] = d


def scene_field(scene, pts):
    out = np.empty(len(pts), np.float32)
    scene_sdf(scene, np.ascontiguousarray(pts, np.float32), out)
    return out


def ribbon(y=0.0, k=1.2):
    return Box(center=V(0, y, 0), bounds=V(3.0, 0.03, 1.2)).apply_twist(k, axis=0)


def test_bounds():
    print("P1 IR bounds as a certificate")
    t = Box(center=V(1, 0, 0), bounds=V(2.0, 0.3, 0.6)).apply_twist(0.8, axis=0)
    hint = t.sdf_bounds_hint()
    lo, hi = np.asarray(hint[0]), np.asarray(hint[1])
    pts = RNG.uniform(lo - 1, hi + 1, (100_000, 3))
    solid = pts[sample(t, pts) <= 0]
    escaped = int(((solid < lo - 1e-5) | (solid > hi + 1e-5)).any(axis=1).sum())
    check("twisted box: hint contains its solid", hint is not None and escaped == 0,
          f"{len(solid)} solid samples, {escaped} outside")
    s = scene_of([t])
    check("twisted box: BVH leaf is bounded (ray-cullable)", not s._object_leaf_aabb(t)[2])
    old = built(lambda: Box(center=V(1, 0, 0), bounds=V(2.0, 0.3, 0.6)).apply_twist(0.8, axis=0), False)
    check("routing off: no hint, leaf unbounded (as before)",
          old.sdf_bounds_hint() is None and scene_of([old])._object_leaf_aabb(old)[2])
    t.center = V(5, 0, 0)
    moved = t.sdf_bounds_hint()
    check("hint follows a move", np.allclose(np.asarray(moved[0]) - lo, (4, 0, 0)))
    u = Box(center=V(0, 0, 0), bounds=V(1, 1, 1)).union(Sphere(center=V(1, 0, 0), radius=0.5))
    check("single GPU-slot CSG object: no IR hint", u.sdf_bounds_hint() is None)
    explicit = Box(center=V(0, 0, 0), bounds=V(1, 1, 1)).apply_twist(0.2)
    explicit.set_sdf_bounds((-9, -9, -9), (9, 9, 9))
    check("an explicit set_sdf_bounds wins", explicit.sdf_bounds_hint()[0] == (-9, -9, -9))


def test_guard():
    print("P2 step guard")
    plain = Box(center=V(0, 0, 0), bounds=V(1, 1, 1)).apply_twist(0.0)
    check("no stretch: no correction", _ir_guard_values(plain.to_ir()) is None)
    for name, obj in [("twisted ribbon", ribbon()),
                      ("sheared box", Box(center=V(0.5, 0, 0), bounds=V(1, 0.5, 0.5))
                       .apply_shear(k_xy=0.9, k_zx=-0.4)),
                      ("twisted Box∩Sphere then union", Box(center=V(0, 0, 0), bounds=V(1.5, 0.2, 0.8))
                       .apply_twist(0.9, axis=0).union(Sphere(center=V(0, 1, 0), radius=0.4), k=0.2))]:
        lo, hi, margin, inv_l = _ir_guard_values(obj.to_ir())
        lo, hi = np.asarray(lo), np.asarray(hi)
        s = scene_of([obj])
        # Inside the guarded region the scene field is d/L, so its gradient
        # is at most 1; everywhere it never exceeds the distance to the box
        # outside it (a bound on the distance to the solid).
        # (Stencils stay clear of the region's edge, where the field switches
        # to the box distance: a jump, harmless to sphere tracing since both
        # sides bound the distance, but not a gradient.)
        h = 1e-3
        pts = RNG.uniform(lo - margin, hi + margin, (40_000, 3))
        edge = np.linalg.norm(np.maximum(np.maximum(lo - pts, pts - hi), 0), axis=1)
        pts = pts[edge < margin - 2 * h]
        g = np.stack([(scene_field(s, pts + e) - scene_field(s, pts - e)) / (2 * h)
                      for e in np.eye(3) * h], 1)
        gmax = float(np.linalg.norm(g, axis=1).max())
        far = RNG.uniform(lo - 6, hi + 6, (20_000, 3))
        box_d = np.linalg.norm(np.maximum(np.maximum(lo - far, far - hi), 0), axis=1)
        out = box_d > margin
        check(f"{name}: guarded, 1/L = {inv_l:.3f}", inv_l < 1.0 and s._ir_entries[0].guarded)
        check(f"{name}: scaled field's |grad| {gmax:.3f} <= 1", gmax <= 1.0 + 2e-3)
        check(f"{name}: outside, the field is the box distance",
              np.allclose(scene_field(s, far[out]), box_d[out], atol=1e-5))


def _visibility(scene, cam, tgt):
    scene._build_bvh()
    scene.sync_uniforms()
    u = scene.uniforms[None]
    scene.taa_jitter[None] = ti.Vector([0.0, 0.0])
    scene.render_visibility(V(*cam), V(*tgt), scene.oob_mode, u.has_bv, u.bv_center,
                            u.bv_bounds, 1, 0, 1)
    return scene.vis_id.to_numpy(), scene.vis_depth.to_numpy()


def _rays(res, cam, tgt):
    """render_visibility's primary rays at zero jitter."""
    i, j = np.meshgrid(np.arange(res[0]), np.arange(res[1]), indexing="ij")
    uv = np.stack([(i - 0.5 * res[0]) / res[1], (j - 0.5 * res[1]) / res[1]], -1)
    fwd = (tgt - cam) / np.linalg.norm(tgt - cam)
    right = np.cross(fwd, [0, 1, 0])
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    rd = uv[..., :1] * right + uv[..., 1:] * up + 1.5 * fwd
    return (rd / np.linalg.norm(rd, axis=-1, keepdims=True)).reshape(-1, 3)


def _first_hits(trees, cam, rd, t_max=16.0, step=0.004):
    truth = np.full(len(rd), np.inf)
    for t in np.arange(step, t_max, step):
        d = np.min([numpy_eval.evaluate(tr, cam + t * rd) for tr in trees], axis=0)
        truth[(d <= 0) & np.isinf(truth)] = t
    return truth


def test_no_tunnelling():
    print("P3 visibility pass vs a brute-force march (thin twisted ribbons)")
    res = (80, 50)
    cam, tgt = np.array([2.5, 1.5, -7.0]), np.zeros(3)
    make = lambda: [ribbon(y) for y in (-0.9, -0.3, 0.3, 0.9)]
    objs = make()
    truth = _first_hits([o.to_ir() for o in objs], cam, _rays(res, cam, tgt)).reshape(res)
    hit = np.isfinite(truth)
    for routing in (True, False):
        o = objs if routing else built(make, False)
        vid, depth = _visibility(scene_of(o, res), cam, tgt)
        both = hit & (vid >= 0)
        tunnelled = int((both & (depth > truth + 0.05)).sum())
        missed = int((hit & (vid < 0)).sum())
        bad = (tunnelled + missed) / hit.sum()
        detail = f"{hit.sum()} hits: {tunnelled} tunnelled, {missed} missed"
        if routing:
            check("IR routing: <= 0.5% tunnelled or missed", bad <= 0.005, detail)
        else:
            check("routing off (no guard) tunnels: > 5%, the bug this fixes", bad > 0.05, detail)


def test_rerouting():
    print("P4 rerouting compositions the CSG slot can't hold")
    pts = RNG.uniform(-3, 3, (6_000, 3))
    cases = {
        "union then twist": lambda: Box(center=V(0, 0, 0), bounds=V(2, 0.3, 0.6))
        .union(Sphere(center=V(0, 1, 0), radius=0.5), k=0.0).apply_twist(0.8, axis=0),
        "chained CSG": lambda: Box(center=V(0, 0, 0), bounds=V(2, 0.3, 0.6))
        .union(Sphere(center=V(0, 1, 0), radius=0.5)).subtraction(Sphere(center=V(1.5, 0, 0), radius=0.6)),
        "composed operand": lambda: Box(center=V(0, 0, 0), bounds=V(1, 1, 1))
        .subtraction(Sphere(center=V(1, 0, 0), radius=0.6).union(Sphere(center=V(-1, 0, 0), radius=0.6))),
        "intersection then thicken": lambda: Box(center=V(0, 0, 0), bounds=V(1.5, 1.5, 1.5))
        .intersection(Sphere(center=V(0, 0, 0), radius=1.8)).thicken(0.1),
    }
    for name, make in cases.items():
        obj = make()
        s = scene_of([obj])
        want, got = sample(obj, pts), scene_field(s, pts)
        far = np.abs(want) > 1e-3
        bad = int((np.sign(got[far]) != np.sign(want[far])).sum())
        check(f"{name}: scene field has .SDF's sign everywhere", bad == 0, f"{bad} mismatches")
    old = built(cases["union then twist"], False)
    want, got = sample(old, pts), scene_field(scene_of([old]), pts)
    far = np.abs(want) > 1e-3
    check("routing off: union-then-twist renders untwisted (the old bug)",
          int((np.sign(got[far]) != np.sign(want[far])).sum()) > 0)
    single = Box(center=V(0, 0, 0), bounds=V(1, 1, 1)).union(Sphere(center=V(1, 0, 0), radius=0.5))
    s = scene_of([single])
    check("single CSG op still uses the GPU slot",
          not s._ir_rerouted(single) and s.grid_objects == [])

    # Composed after the scene collected its objects: old encoding, a
    # warning, no crash; replace_objects() picks up the whole composition.
    late = Box(center=V(0, 0, 0), bounds=V(2, 0.3, 0.6))
    late.union(Sphere(center=V(0, 1, 0), radius=0.5), k=0.0)
    s = scene_of([late])
    late.apply_twist(0.8, axis=0)
    records = []
    handler = logging.Handler()
    handler.emit = records.append
    logging.getLogger("fluidform").addHandler(handler)
    try:
        s.sync_objects_to_gpu()
    finally:
        logging.getLogger("fluidform").removeHandler(handler)
    check("composed after collection: syncs with a warning",
          any("re-create" in r.getMessage().lower() for r in records))
    s = scene_of([late])
    want, got = sample(late, pts), scene_field(s, pts)
    far = np.abs(want) > 1e-3
    check("a scene built afterwards renders the whole composition",
          int((np.sign(got[far]) != np.sign(want[far])).sum()) == 0)


def _compiles(kernel):
    return len(kernel._primal.compiled_kernels)


def test_live_edits():
    print("P5 live edits")
    pts = RNG.uniform(-5, 7, (6_000, 3))
    for routing in (True, False):
        tag = "IR" if routing else "closures"
        obj = built(lambda: Box(center=V(0, 0, 0), bounds=V(1.5, 0.3, 0.6)).apply_twist(0.8, axis=0)
                    .union(Sphere(center=V(0, 1, 0), radius=0.5), k=0.2), routing)
        s = scene_of([obj], res=(32, 24)) if routing else None
        if not routing:
            obj = built(lambda: Box(center=V(0, 0, 0), bounds=V(1.5, 0.3, 0.6)).apply_twist(0.8, axis=0),
                        False)
            s = scene_of([obj], res=(32, 24))
        scene_field(s, pts)
        _visibility(s, (2, 2, -8), (0, 0, 0))
        n_sdf, n_vis = _compiles(scene_sdf), _compiles(Scene.render_visibility)
        # Move, rotate and resize the base box, then sync (as the UI does).
        obj.center = V(2.0, 0.5, 0.0)
        obj.orientation = V(0.0, np.sin(0.4), 0.0, np.cos(0.4))
        obj.bounds = V(1.0, 0.4, 0.9)
        s.sync_objects_to_gpu()
        s._build_bvh()
        want, got = sample(obj, pts), scene_field(s, pts)
        _visibility(s, (2, 2, -8), (0, 0, 0))
        far = np.abs(want) > 1e-3
        bad = int((np.sign(got[far]) != np.sign(want[far])).sum())
        same_kernels = (_compiles(scene_sdf), _compiles(Scene.render_visibility)) == (n_sdf, n_vis)
        if routing:
            check(f"{tag}: edit renders after sync", bad == 0, f"{bad} sign mismatches")
            check(f"{tag}: ... with no recompile", same_kernels)
            lo, hi = s._object_world_aabb(obj)[:2]
            solid = pts[want <= 0]
            check(f"{tag}: BVH bounds are the uploaded shape's",
                  not s._object_world_aabb(obj)[2]
                  and not ((solid < lo - 1e-5) | (solid > hi + 1e-5)).any())
        else:
            check(f"{tag}: edit doesn't reach the compiled kernel (baked, as before)", bad > 0)
    # A Native part (a user-defined primitive isn't an IR node): baked, never certified.
    from fluidform.primitives import Cylinder

    @ti.data_oriented
    class UserCylinder(Cylinder):
        @ti.func
        def SDF(self, p: ti.math.vec3) -> ti.f32:
            return ti.Vector([p.x, p.z]).norm() - self.radius

    cyl = UserCylinder(radius=0.5, height=2.0, center=V(0, 0, 0)).apply_twist(0.5)
    s = scene_of([cyl])
    check("Native part: not live, BVH leaf unbounded",
          not s._ir_entries[0].live and s._object_world_aabb(cyl)[2])


def _ball_free(tree, pts, d, n=48):
    """Points where the scene's field claims a solid-free ball of radius d
    but some sample inside it is solid (what lets a march tunnel)."""
    ok = d > 1e-4
    pts, d = pts[ok], d[ok]
    u = RNG.normal(size=(len(pts), n, 3))
    u *= (RNG.uniform(0, 1, (len(pts), n, 1)) ** (1 / 3)) / np.linalg.norm(u, axis=-1, keepdims=True)
    q = pts[:, None, :] + 0.999 * d[:, None, None] * u
    inside = numpy_eval.evaluate(tree, q.reshape(-1, 3)).reshape(len(pts), n) < -1e-5
    return int(inside.any(axis=1).sum()), len(pts)


def test_point_guard():
    print("P7 per-point twist guard")
    obj = Box(center=V(0.5, 0, 0), bounds=V(2.5, 0.05, 1.0)).apply_twist(1.2, axis=0)
    s = scene_of([obj], res=(32, 24))
    entry = s._ir_entries[0]
    check("root twist: per-point guard", entry.twist_point)
    nested = Box(center=V(0, 0, 0), bounds=V(1, 0.3, 0.3)).apply_twist(0.5).apply_shear(k_xy=0.3)
    check("twist over a shear: constant guard", not scene_of([nested])._ir_entries[0].twist_point)
    for when in ("built", "after an edit"):
        if when != "built":
            n_sdf = _compiles(scene_sdf)
            obj.center = V(-1.0, 0.7, 0.4)
            obj.orientation = V(0.0, np.sin(0.3), 0.0, np.cos(0.3))
            obj.bounds = V(2.0, 0.08, 1.4)
            s.sync_objects_to_gpu()
            s._build_bvh()
        tree = obj.to_ir()
        lo, hi, margin, inv_l = _ir_guard_values(tree)
        pts = RNG.uniform(np.asarray(lo) - margin, np.asarray(hi) + margin, (8_000, 3))
        got = scene_field(s, pts)
        bad, n = _ball_free(tree, pts, got)
        check(f"{when}: no solid within the guarded distance", bad == 0, f"{bad} of {n} balls")
        # Tighter than the constant guard somewhere near the surface.
        const = numpy_eval.evaluate(tree, pts) * inv_l
        near = np.abs(const) < 0.2
        check(f"{when}: steps at least as long as the constant guard's, longer near the axis",
              (np.abs(got[near]) >= np.abs(const[near]) - 1e-5).all()
              and float(np.median(np.abs(got[near]) / np.maximum(np.abs(const[near]), 1e-9))) > 1.2)
        if when != "built":
            check("... with no recompile", _compiles(scene_sdf) == n_sdf)


def test_twist_stack_guard():
    print("P7b stacked same-axis twists: per-point guard")
    base = lambda: Box(center=V(0.5, 0, 0), bounds=V(2.5, 0.05, 1.0))
    cases = [("twists add", 1.2, 0.5, 0.5), ("twists cancel", 1.2, -1.1, 0.5)]
    for name, k1, k2, _ in cases:
        obj = base().apply_twist(k2, axis=0).apply_twist(k1, axis=0)
        s = scene_of([obj], res=(32, 24))
        check(f"{name}: per-point guard", s._ir_entries[0].twist_point)
        tree = obj.to_ir()
        lo, hi, margin, inv_l = _ir_guard_values(tree)
        pts = RNG.uniform(np.asarray(lo) - margin, np.asarray(hi) + margin, (8_000, 3))
        got = scene_field(s, pts)
        bad, n = _ball_free(tree, pts, got)
        check(f"{name}: no solid within the guarded distance", bad == 0, f"{bad} of {n} balls")
        const = numpy_eval.evaluate(tree, pts) * inv_l
        near = np.abs(const) < 0.2
        ratio = float(np.median(np.abs(got[near]) / np.maximum(np.abs(const[near]), 1e-9)))
        check(f"{name}: never shorter than the constant guard's step",
              (np.abs(got[near]) >= np.abs(const[near]) - 1e-5).all(), f"median x{ratio:.2f}")
    from fluidform.ir import analysis
    check("twists on different axes, or over a shear, keep the constant guard",
          analysis.twist_chain(base().apply_twist(0.5, axis=0).apply_twist(0.4, axis=1).to_ir()) is None
          and analysis.twist_chain(base().apply_twist(0.5).apply_shear(k_xy=0.3).to_ir()) is None)
    # Pivots off one axis line: the radius is not preserved, so the child bound is disabled
    # and the guard falls back to the constant L (its value can change at run time).
    tree = ir.Twist(ir.Twist(ir.Box((1.0, 0.1, 1.0)), 0.5, (0.0, 0.7, 0.0), 0), 0.5, (0.0, 0.0, 0.0), 0)
    region = (np.array([-3.0, -3.0, -3.0]), np.array([3.0, 3.0, 3.0]))
    check("pivots off one axis line: the child bound is disabled (1e30)",
          analysis.twist_chain_child_lipschitz(tree, region) >= 1e30)
    on_axis = ir.Twist(ir.Twist(ir.Box((1.0, 0.1, 1.0)), 0.5, (0.7, 0.2, 0.0), 0), 0.5, (0.3, 0.2, 0.0), 0)
    check("pivots on one axis line: a finite child bound",
          analysis.twist_chain_child_lipschitz(on_axis, region) < 1e3)


def test_twist_chain_guard():
    print("P7c twists about different axes: per-point guard")
    base = lambda: Box(center=V(0.5, 0, 0), bounds=V(2.5, 0.05, 1.0))
    from fluidform.ir import analysis
    ribbon = lambda: Box(center=V(0, 0, 0), bounds=V(3.0, 0.03, 1.2))  # the bench's ribbon: long in x
    cases = [("x then y", [(0.8, 0), (0.5, 1)], base, False), ("y then z", [(0.6, 1), (-0.7, 2)], base, False),
             ("z, x, y", [(0.5, 2), (0.9, 0), (0.4, 1)], base, False),
             ("ribbon, x then y", [(0.8, 0), (0.5, 1)], ribbon, True)]
    for name, twists, make, gains in cases:
        obj = make()
        for k, ax in reversed(twists):
            obj = obj.apply_twist(k, axis=ax)
        s = scene_of([obj], res=(32, 24))
        tree = obj.to_ir()
        check(f"{name}: per-point chain guard", s._ir_entries[0].twist_point
              and analysis.point_guard(tree) == "chain")
        lo, hi, margin, inv_l = _ir_guard_values(tree)
        pts = RNG.uniform(np.asarray(lo) - margin, np.asarray(hi) + margin, (8_000, 3))
        got = scene_field(s, pts)
        bad, n = _ball_free(tree, pts, got)
        check(f"{name}: no solid within the guarded distance", bad == 0, f"{bad} of {n} balls")
        const = numpy_eval.evaluate(tree, pts) * inv_l
        near = np.abs(const) < 0.2
        ratio = float(np.median(np.abs(got[near]) / np.maximum(np.abs(const[near]), 1e-9)))
        check(f"{name}: never shorter than the constant guard's step",
              (np.abs(got[near]) >= np.abs(const[near]) - 1e-5).all(), f"median x{ratio:.2f}")
        if gains:
            raw = numpy_eval.evaluate(tree, pts)
            close = np.abs(raw) < 0.2  # near the surface the stretch is local; far out the cap applies
            gain = float(np.median(np.abs(got[close]) / np.maximum(np.abs(const[close]), 1e-9)))
            check(f"{name}: near the surface, longer than the constant guard's step", gain > 1.5,
                  f"median x{gain:.2f} of {int(close.sum())} points")
    check("twists on one axis keep the closed-form guard",
          analysis.point_guard(base().apply_twist(0.5, axis=0).apply_twist(0.4, axis=0).to_ir()) == "axis")
    check("a shear in the stack keeps the constant guard",
          analysis.point_guard(base().apply_shear(k_xy=0.3).apply_twist(0.5).apply_twist(0.4, axis=0).to_ir()) is None)


def test_bake_unguarded():
    print("P6 SDF-cache bake")
    obj = Box(center=V(0, 0, 0), bounds=V(2.0, 0.3, 0.6)).apply_twist(1.2, axis=0)
    s = Scene(objects=[obj], res=(8, 8), headless=True, build_volume=None, sdf_cache=True)
    s._build_bvh()
    s._update_grid_bounds()
    s.bake_sdf_grid()
    grid = s.sdf_grid.to_numpy()
    res = np.asarray(grid.shape)
    gmin, gsize = s.grid_bounds_min[None].to_numpy(), s.grid_size[None].to_numpy()
    idx = RNG.integers(0, res, (20_000, 3))
    pos = gmin + idx / (res - 1.0) * gsize
    want = numpy_eval.evaluate(obj.to_ir(), pos)
    err = float(np.abs(grid[tuple(idx.T)] - want).max())
    check("baked grid holds the unguarded field", err <= 1e-4, f"max err {err:.1e}")
    p = np.asarray([[0.0, 0.0, 0.0]], np.float32)
    check("... while the analytic field stays guarded",
          scene_field(s, p)[0] > numpy_eval.evaluate(obj.to_ir(), p)[0])


def test_shared_dispatch():
    print("P8 shared dispatch")
    pts = RNG.uniform(-5, 9, (6_000, 3))
    ribbons = [ribbon(y=2.0 * i, k=0.6 + 0.2 * i) for i in range(3)]
    odd = Box(center=V(0, -3, 0), bounds=V(1.0, 0.5, 0.5)).apply_twist(0.5, axis=1)
    s = scene_of(ribbons + [odd], res=(32, 24))
    live = [e for e in s._ir_entries if e is not None and e.live]
    check("all four are live", len(live) == 4)
    check("three ribbons share one group, the other axis gets its own",
          len({e.group for e in live[:3]}) == 1 and len(s._ir_groups) == 2,
          f"{len(s._ir_groups)} groups")
    check("each object keeps its own slot range",
          len({e.offset for e in live}) == 4)
    def mismatches():
        want = np.min([sample(o, pts) for o in ribbons + [odd]], axis=0)
        got = scene_field(s, pts)
        far = np.abs(want) > 1e-3
        return int((np.sign(got[far]) != np.sign(want[far])).sum())
    check("every object renders its own shape", mismatches() == 0)
    _visibility(s, (2, 2, -8), (0, 0, 0))
    n_sdf, n_vis = _compiles(scene_sdf), _compiles(Scene.render_visibility)
    # Move and resize one ribbon of the group; the others must not follow.
    ribbons[1].center = V(1.0, 5.0, 0.5)
    ribbons[1].bounds = V(2.0, 0.05, 0.8)
    s.sync_objects_to_gpu()
    s._build_bvh()
    check("an edit to one sharer changes only that one", mismatches() == 0)
    _visibility(s, (2, 2, -8), (0, 0, 0))
    check("... with no recompile",
          (_compiles(scene_sdf), _compiles(Scene.render_visibility)) == (n_sdf, n_vis))


if __name__ == "__main__":
    test_bounds()
    test_guard()
    test_no_tunnelling()
    test_rerouting()
    test_live_edits()
    test_point_guard()
    test_twist_stack_guard()
    test_twist_chain_guard()
    test_bake_unguarded()
    test_shared_dispatch()
    failed = _results.count(False)
    print(f"\n{len(_results) - failed}/{len(_results)} checks passed")
    sys.exit(1 if failed else 0)
