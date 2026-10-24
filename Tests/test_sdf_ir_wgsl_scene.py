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

M2-M5 need the optional `wgpu` package (M5 also Taichi); otherwise skipped.

Run standalone:
    python Tests/test_sdf_ir_wgsl_scene.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fluidform import ir
from fluidform.ir import numpy_eval, wgsl_scene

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
        d, ids, steps = s.trace(cam, tgt, res, ray_aware=ra)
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
    d, ids, _ = s.trace(cam, tgt, res)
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
    for ra in (False, True):
        d, ids, _ = s.trace(cam, tgt, res, ray_aware=ra)
        wh = d >= 0
        both = th & wh
        check(f"ray_aware={ra}: same pixels as render_visibility (<= 1% differ)",
              int((th ^ wh).sum()) <= 0.01 * th.sum(), f"{th.sum()} vs {wh.sum()}, {int((th ^ wh).sum())} differ")
        check(f"ray_aware={ra}: same object ids (>= 99.9% of shared hits)",
              float((vid[both] == ids[both]).mean()) >= 0.999, f"{(vid[both] == ids[both]).mean():.4f}")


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
    failed = _results.count(False)
    print(f"\n{len(_results) - failed}/{len(_results)} checks passed")
    sys.exit(1 if failed else 0)
