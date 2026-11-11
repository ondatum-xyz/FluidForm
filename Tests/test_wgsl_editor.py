"""
Tests/test_wgsl_editor.py
=========================
The editor's view state in the WGSL renderer (``wgsl_scene.Editor``): the
build volume's frame and floor, the slice planes, the build-volume clip
(``oob_mode`` 0) and the picked object's tint.

  E1  cuts: slice states 1 (below), 2 (above), 3 (a 0.025 slab) and the
      box and cylinder clip raise each object's field as Scene.apply_slicing
      and the oob clip do; no editor leaves it unchanged
  E2  a camera ray stops at a slice's cut face, and the cut face is lit
      (its normal is the plane's)
  E3  the overlay pass draws what Taichi's composite_overlays draws: frame,
      floor and plane over a box and a cylinder volume, contours on a slice,
      and a plane clipped to the scene box without a volume
  E4  an object in front of the volume hides the overlays
  E5  the picked object is tinted on the display; changing only the pick
      re-tints without a restart
  E6  from_scene.editor reads a Scene's volume, slices, clip and pick

Needs wgpu (skips without it). Run standalone:
    python Tests/test_wgsl_editor.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import taichi as ti

ti.init(arch=ti.gpu, offline_cache=True, log_level=ti.ERROR)

from fluidform.primitives import Box, Sphere
from fluidform.scene_renderer import BuildVolume, Scene

_results = []


def check(name, ok, detail=""):
    _results.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


V = lambda *a: ti.Vector([float(x) for x in a])
CAM, TGT = (22.0, 14.0, -26.0), (0.0, 0.0, 0.0)
RES = (120, 75)


def _objects():
    return [Sphere(center=V(0, 2, 0), radius=4.0), Box(center=V(7, 0, 2), bounds=V(2, 3, 2))]


def _aces_gamma(x):
    x = np.clip((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0)
    return np.power(np.maximum(x, 0.0), 1.0 / 2.2)


def test_cuts(wgsl_run, W):
    print("E1 cuts")
    objs = _objects()
    ws = wgsl_run.WgslScene([o.to_ir() for o in objs])
    pts = np.array([[7, 0, 2], [8.5, 0, 2], [0, 5, 0], [0, 1, 0], [0, 2.51, 0], [0, -6.1, 0]], np.float32)
    base = ws.evaluate(pts)[0]
    ws.set_editor(W.Editor())
    check("an empty editor changes nothing", np.array_equal(ws.evaluate(pts)[0], base))

    def plane(p, n, pos):
        return pts @ np.asarray(n, np.float32) - pos

    pd = plane(pts, (0, 1, 0), 2.5)
    for state, want in ((1, np.maximum(base, pd)), (2, np.maximum(base, -pd)),
                        (3, np.maximum(base, np.abs(pd) - 0.025))):
        ws.set_editor(W.Editor(slices=(W.Slice((0, 1, 0), 2.5, state, 1),)))
        got = ws.evaluate(pts)[0]
        check(f"slice state {state}", np.allclose(got, want, atol=1e-5), f"{np.abs(got - want).max():.2e}")
    ws.set_editor(W.Editor(slices=(W.Slice((0, 1, 0), 2.5, 1, 1), W.Slice((1, 0, 0), 7.5, 2, 0))))
    want = np.maximum(np.maximum(base, pd), -plane(pts, (1, 0, 0), 7.5))
    check("two slices (one without visuals) both cut", np.allclose(ws.evaluate(pts)[0], want, atol=1e-5))

    box = np.abs(pts - np.array([1, 0, 0], np.float32)) - np.array([7.0, 6.0, 5.0], np.float32)
    d_box = np.linalg.norm(np.maximum(box, 0), axis=1) + np.minimum(box.max(axis=1), 0)
    ws.set_editor(W.Editor(W.BuildVolume((1, 0, 0), (7, 6, 5)), clip=True))
    got = ws.evaluate(pts)[0]
    check("box volume clip", np.allclose(got, np.maximum(base, d_box), atol=1e-5), f"{got}")
    ws.set_editor(W.Editor(W.BuildVolume((1, 0, 0), (7, 6, 5)), clip=False))
    check("a volume without clip cuts nothing", np.array_equal(ws.evaluate(pts)[0], base))
    q = pts - np.array([0, 0, 0], np.float32)
    dc = np.stack([np.linalg.norm(q[:, [0, 2]], axis=1) - 8.0, np.abs(q[:, 1]) - 6.0], axis=1)
    d_cyl = np.minimum(dc.max(axis=1), 0) + np.linalg.norm(np.maximum(dc, 0), axis=1)
    ws.set_editor(W.Editor(W.BuildVolume((0, 0, 0), (8, 6, 8), shape=1), clip=True))
    got = ws.evaluate(pts)[0]
    check("cylinder volume clip", np.allclose(got, np.maximum(base, d_cyl), atol=1e-5))


def test_cut_hits(wgsl_run, W):
    print("E2 cut faces")
    objs = _objects()
    ws = wgsl_run.WgslScene([o.to_ir() for o in objs])
    cam, tgt = (0.0, 20.0, 0.01), (0.0, 0.0, 0.0)
    t_plain = ws.trace(cam, tgt, res=(10, 10), t_max=60)[0][5, 5]       # pixel (5, 5): the axis
    ws.set_editor(W.Editor(slices=(W.Slice((0, 1, 0), 2.5, 1, 0),)))    # no visuals: the face alone
    t_cut = ws.trace(cam, tgt, res=(10, 10), t_max=60)[0][5, 5]
    check("a ray stops on the sphere's top without the slice", abs(t_plain - 14.0) < 0.01, f"{t_plain:.4f}")
    check("and on the cut face with it", abs(t_cut - 17.5) < 0.01, f"{t_cut:.4f}")
    L = [W.Light((0.0, 1.0, 0.0), intensity=2.0)]
    env = W.Environment(skylight_enabled=False)
    m = [W.Material((0.8, 0.8, 0.8))] * 2
    img = ws.render(cam, tgt, m, L, env, res=(10, 10), t_max=60, shadows=True)
    lit = img[5, 5]
    # the cut face is a horizontal plane under an overhead light: Lambert 0.8/pi * 2, mapped
    want = _aces_gamma(np.full(3, 0.8 / 3.14159 * 2.0))
    check("the cut face is lit as a face up to the light (plane normal, no self-shadow)",
          np.abs(lit - want).max() < 0.01, f"{lit} vs {want}")


def _taichi_overlay(sc):
    """Taichi's overlay pass over a black frame with no depth (every pixel a miss)."""
    sc.sync_uniforms()
    sc._rt_clear()
    sc.rt_primary_depth.fill(1e30)
    sc.composite_overlays(V(*CAM), V(*TGT), 1, True)
    return _aces_gamma(sc.rt_accum.to_numpy())


def _wgsl_overlay(wgsl_run, W, sc, objs):
    """The WGSL shading kernel with every pixel a miss, a black sky and no lights: the overlay alone."""
    from fluidform.ir.from_scene import editor
    ws = wgsl_run.WgslScene([o.to_ir() for o in objs])
    ws.set_editor(editor(sc))
    env = W.Environment((0, 0, 0), (0, 0, 0), False, False)
    mat, e = ws._shade_inputs([W.Material()] * len(objs), [], env)
    cfg = ws._camera_cfg(CAM, TGT, RES, 1000.0, 1e-3, 0)
    cfg[27] = len(mat)
    n = RES[0] * RES[1]
    hits = np.tile(np.array([0.0, -1.0, 0.0, 0.0], np.float32), (n, 1))
    out = ws._encode("shade", cfg, n, inp=hits, extra=[(7, np.concatenate([mat, e]))])
    return ws._read(out).reshape(n, 4)[:, :3].reshape(RES[0], RES[1], 3)


def _scene(bv=None, slices=()):
    objs = _objects()
    sc = Scene(name="e", res=RES, objects=objs, headless=True, build_volume=bv)
    for k, (n, pos, state, vis) in enumerate(slices):
        sc.slices[k].data = ti.Vector([*n, pos])
        sc.slices[k].state = state
        sc.slices[k].visuals = vis
    sc.sync_objects_to_gpu()
    return sc, objs


def test_overlays(wgsl_run, W):
    print("E3 overlays vs Taichi's composite_overlays")
    cases = [
        ("box volume, frame and floor", BuildVolume((0, 0, 0), (24, 12, 20)), ()),
        ("cylinder volume", BuildVolume((0, 0, 0), (20, 12, 20), shape="cylinder"), ()),
        ("a slice plane", BuildVolume((0, 0, 0), (24, 12, 20)), (((0.0, 1.0, 0.0), 2.5, 1, 1),)),
        ("slice contours", BuildVolume((0, 0, 0), (24, 12, 20)), (((0.0, 0.0, 1.0), 0.5, 1, 3),)),
        ("a plane in the scene box, no volume", None, (((0.0, 1.0, 0.0), 1.0, 1, 1),)),
    ]
    for name, bv, slices in cases:
        sc, objs = _scene(bv, slices)
        a = _taichi_overlay(sc)
        b = _wgsl_overlay(wgsl_run, W, sc, objs)
        d = np.abs(a - b)
        drawn = (a.max(axis=2) > 0.02).mean()
        off = (d.max(axis=2) > 0.05).mean()
        check(f"{name}: matches", d.mean() < 0.002 and off < 0.005,
              f"MAE {d.mean():.5f}, {100 * off:.2f}% of pixels off, {100 * drawn:.0f}% drawn")


def test_occlusion(wgsl_run, W):
    print("E4 occlusion")
    near = Sphere(center=V(14, 9, -16), radius=3.0)       # between the camera and the volume
    objs = [near]
    ws = wgsl_run.WgslScene([o.to_ir() for o in objs])
    m = [W.Material((0.7, 0.2, 0.2))]
    L = [W.Light((0.3, 1.0, -0.6))]
    plain = ws.render(CAM, TGT, m, L, res=RES, t_max=200)
    hit = ws.trace(CAM, TGT, res=RES, t_max=200)[1] >= 0
    ws.set_editor(W.Editor(W.BuildVolume((0, 0, 0), (12, 6, 10), bbox_color=(1, 1, 0), floor_color=(0, 1, 0),
                                         bbox_alpha=1.0, floor_alpha=1.0)))
    over = ws.render(CAM, TGT, m, L, res=RES, t_max=200)
    changed = np.abs(over - plain).max(axis=2) > 1e-6
    check("the overlay draws somewhere", changed.mean() > 0.05, f"{changed.mean():.2f}")
    check("but not over the object in front", not (changed & hit).any(), f"{(changed & hit).sum()} pixels")


def test_pick(wgsl_run, W):
    print("E5 picked object")
    objs = _objects()
    ws = wgsl_run.WgslScene([o.to_ir() for o in objs])
    m = [W.Material((0.5, 0.5, 0.5)), W.Material((0.3, 0.3, 0.6))]
    L = [W.Light((0.3, 1.0, -0.6))]
    sess = ws.session(RES, m, L, max_bounces=2)
    ws.set_editor(W.Editor())
    for _ in range(12):     # past the coarse passes: every pixel shows its own samples
        sess.frame(CAM, TGT)
    plain = sess.image()
    owner = ws.trace(CAM, TGT, res=RES, t_max=200)[1]
    counts = sess.sample_counts.copy()
    sess.set_editor(W.Editor(highlight=1))
    tinted = sess.image()
    check("re-tinted without a restart", np.array_equal(sess.sample_counts, counts))
    want = plain * 0.5 + np.array([1.0, 0.82, 0.22]) * 0.5
    on = np.abs(tinted - want).max(axis=2) < 1e-4
    same = np.abs(tinted - plain).max(axis=2) < 1e-6
    box = owner == 1
    # the tint follows the first (jittered) sample's object, the reference an unjittered
    # trace: they may disagree on the box's outline only
    pad = np.pad(owner, 1, mode="edge")
    edge = np.zeros_like(box)
    for di, dj in ((0, 1), (2, 1), (1, 0), (1, 2)):
        edge |= pad[di:di + owner.shape[0], dj:dj + owner.shape[1]] != owner
    check("the picked object's pixels are tinted", on[box & ~edge].all() and on[box].mean() > 0.8,
          f"{on[box].mean():.3f}; inside {on[box & ~edge].mean():.3f}")
    check("the rest are not", same[~box & ~edge].all(), f"{same[~box & ~edge].mean():.3f}")
    sess.set_editor(W.Editor(W.BuildVolume((0, 0, 0), (24, 12, 20)), highlight=1))
    sess.frame(CAM, TGT)
    check("any other change restarts", sess.sample_counts.max() <= 1, f"{sess.sample_counts.max()}")


def test_from_scene(W):
    print("E6 from_scene.editor")
    from fluidform.ir.from_scene import editor
    sc, _ = _scene(BuildVolume((1, 2, 3), (10, 8, 6), shape="cylinder"),
                   (((0.0, 1.0, 0.0), 2.5, 1, 3), ((1.0, 0.0, 0.0), -1.0, 0, 1), ((0.0, 0.0, 1.0), 0.5, 3, 1)))
    sc.oob_mode = 0
    sc.picked_object_id = 1
    sc.show_floor = False
    sc.sync_uniforms()
    e = editor(sc)
    v = e.volume
    check("volume", v is not None and np.allclose(v.center, (1, 2, 3)) and np.allclose(v.bounds, (5, 4, 3))
          and v.shape == 1, f"{v}")
    check("clip, floor, pick", e.clip and not e.show_floor and e.show_bbox and e.highlight == 1)
    check("only the active slices", [(s.pos, s.state, s.visuals) for s in e.slices] == [(2.5, 1, 3), (0.5, 3, 1)],
          f"{e.slices}")
    sc.oob_mode = 1
    sc.picked_object_id = -1
    e = editor(sc)
    check("no clip, no pick", not e.clip and e.highlight == -1)


if __name__ == "__main__":
    try:
        from fluidform.ir import wgsl_run
        if not wgsl_run.available():
            raise RuntimeError("no wgpu adapter")
    except Exception as e:
        print(f"  [SKIP] wgpu unavailable ({e})")
        sys.exit(0)
    from fluidform.ir import wgsl_scene as W
    test_cuts(wgsl_run, W)
    test_cut_hits(wgsl_run, W)
    test_overlays(wgsl_run, W)
    test_occlusion(wgsl_run, W)
    test_pick(wgsl_run, W)
    test_from_scene(W)
    failed = _results.count(False)
    print(f"\n{len(_results) - failed}/{len(_results)} checks passed")
    sys.exit(1 if failed else 0)
