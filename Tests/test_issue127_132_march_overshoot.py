#!/usr/bin/env python3
"""
test_issue127_132_march_overshoot.py — Issues #127/#132: rays stepping
through a surface
==========================================================================
Root cause, shared by both issues: the Direct marcher (_trace_primary_hit)
and the Ray Traced one (render_raytrace_sample) took a hit only at
|d| < 0.001 and always stepped forward by |d|. An SDF that over-estimates
distance even slightly (a mesh's trilinear grid; fBm displacement, far
more) stepped the ray past the surface by more than that tolerance, and
the ray walked on through the interior: it hit the back wall from inside
(a back-facing normal, a black speck) or came out the far side (a
pinhole). Grazing rays also ran out of steps creeping toward a surface
within a fraction of a pixel of it.

1  Direct: a roughened sphere (example_noise's "fine grain" settings),
   every pixel's _trace_primary_hit against a fine reference march (half
   steps, 20000-step budget): no pixel misses that the reference hits, and
   hits land on the reference's surface, not on the back wall behind it
   (normal facing away from the eye)
2  Ray Traced: the same sphere, one sample; no background shows through
   the reference's silhouette
3  An exact SDF (a sphere and a box) against analytic ray intersections:
   the same pixels hit, bar the silhouette edge, at the same depth, so
   the refine only acts where the march stepped through

(On the CPU backend a fine-grain noise surface also gets ~2% of correct,
on-surface hits with a back-facing forward-difference normal, on main as
well; Metal gets none. That's the normal estimate, not the march, so the
back-facing check only counts hits behind the surface.)

Run:
    python Tests/run_tests.py issue127_132_march_overshoot
    python Tests/test_issue127_132_march_overshoot.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import taichi as ti

ti.init(arch=ti.cpu, offline_cache=False)

from fluidform.primitives import Box, Sphere
from fluidform.scene_renderer import TILE_SIZE, Scene

PASS = "\033[32mPASS\033[0m"
FAIL = "\033[31mFAIL\033[0m"
_failures = 0
W, H = 160, 120


def _assert(cond, label, detail=""):
    global _failures
    if cond:
        print(f"  {PASS} {label}")
    else:
        _failures += 1
        print(f"  {FAIL} {label}  {detail}")


_hit = ti.field(ti.i32, shape=(W, H, 2))   # production id, reference id
_val = ti.field(ti.f32, shape=(W, H, 3))   # production t, reference t, n · view


@ti.kernel
def _classify(s: ti.template(), cam_pos: ti.math.vec3, cam_t: ti.math.vec3, grid_on: ti.template()):
    u = s.uniforms[None]
    mn, mx = s.get_scene_bounds(u.has_bv, u.bv_center, u.bv_bounds)
    s._build_tile_lists(cam_pos, cam_t, 0.0)
    for i, j in ti.ndrange(W, H):
        rd = s._primary_ray_dir(cam_pos, cam_t, i, j)
        hit, t, d_hit = s._trace_primary_hit(cam_pos, rd, mn, mx, 0, s.has_analytic_layer[None],
                                             s.use_sdf_cache[None], i // TILE_SIZE, j // TILE_SIZE,
                                             grid_on)
        _hit[i, j, 0] = hit
        _val[i, j, 0] = t
        if hit >= 0:
            _val[i, j, 2] = s.get_normal_forward_diff(cam_pos + rd * t, hit, d_hit).dot(-rd)
        t_enter, _ = s.intersect_aabb(cam_pos, rd, mn, mx)
        tr = ti.max(t_enter, 0.005)
        ref = -1
        for _step in range(20000):
            dr, o = s.scene_sdf_with_id_bvh(cam_pos + rd * tr, 0, tr)
            if ti.abs(dr) < 0.001:
                ref = o
                break
            tr += ti.max(ti.abs(dr) * 0.5, 0.0005)
            if tr > 5000.0:
                break
        _hit[i, j, 1] = ref
        _val[i, j, 1] = tr


def _run(scene, cam, tgt):
    cam, tgt = ti.Vector(cam), ti.Vector(tgt)
    scene.render_raster(cam, tgt, 1)  # BVH, uniforms, compile
    # grid_on is passed the way render_raster passes it to the Direct
    # kernel (#143): the scene's SDF-cache preference, as a template.
    _classify(scene, cam, tgt, bool(scene._sdf_cache_pref))
    return _hit.to_numpy(), _val.to_numpy()


def _rough_scene():
    s = Sphere(center=ti.Vector([0.0, 0.0, 0.0]), radius=5.0)
    s.surface_roughen(scale=1.5, magnitude=0.3, octaves=4)
    return Scene(name="test_issue127_rough", res=(W, H), headless=True, objects=[s],
                 background_color=[0.0, 0.0, 1.0], use_gradient=False)


ROUGH = _rough_scene()
CAM, TGT = [0.0, 4.0, 15.0], [0.0, 0.0, 0.0]


def test_direct_rough():
    print("\n1  Direct: a roughened sphere against a fine reference march")
    I, F = _run(ROUGH, CAM, TGT)
    prod, ref = I[..., 0], I[..., 1]
    n_ref = int((ref >= 0).sum())
    holes = int(((prod < 0) & (ref >= 0)).sum())
    both = (prod >= 0) & (ref >= 0)
    behind_mask = both & (F[..., 0] > F[..., 1] + 0.01)
    back = int((behind_mask & (F[..., 2] < 0.0)).sum())
    behind = int((both & (F[..., 0] > F[..., 1] + 0.5)).sum())
    _assert(n_ref > 4000, "the sphere fills a good part of the frame", f"{n_ref} px")
    # Before the fix: about 12% holes, 18% back-facing, all of those far behind.
    _assert(holes <= max(2, n_ref // 2000), "no see-through pixels", f"{holes} of {n_ref}")
    _assert(back <= max(2, n_ref // 2000), "no hits on the back wall, behind the surface", f"{back} of {n_ref}")
    _assert(behind <= max(2, n_ref // 2000), "hits land on the reference's surface, not behind it",
            f"{behind} of {n_ref}")


def test_rt_rough():
    print("\n2  Ray Traced: no background through the roughened sphere")
    I, _ = _hit.to_numpy(), None
    ref = I[..., 1] >= 0
    cam, tgt = ti.Vector(CAM), ti.Vector(TGT)
    ROUGH._rt_clear()
    ROUGH.render_raytrace_sample(cam, tgt, 0, 1, 1)
    ROUGH._rt_tonemap()
    px = ROUGH.pixels_accum.to_numpy()
    bg = px[2, 2]  # a corner: background (after tonemapping)
    blue = np.abs(px - bg).max(-1) < 0.01
    # Camera rays are jittered within the pixel: leave out the silhouette edge.
    from scipy import ndimage
    holes = int((blue & ndimage.binary_erosion(ref, iterations=2)).sum())
    _assert(not ref[2, 2] and int((blue & ~ref).sum()) > 0.9 * int((~ref).sum()), "the background shows round it",
            f"{int((blue & ~ref).sum())} of {int((~ref).sum())}")
    _assert(holes <= max(2, int(ref.sum()) // 2000), "none shows through it", f"{holes} of {int(ref.sum())}")


def _analytic_hits(cam, tgt):
    """Each pixel's ray (as _primary_ray_dir) against the exact scene:
    nearest t (inf for a miss) and the cosine to its surface normal."""
    cam, tgt = np.array(cam, float), np.array(tgt, float)
    fwd = (tgt - cam) / np.linalg.norm(tgt - cam)
    right = np.cross(fwd, [0.0, 1.0, 0.0]); right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    i, j = np.meshgrid(np.arange(W), np.arange(H), indexing="ij")
    rd = (((i - 0.5 * W) / H)[..., None] * right + ((j - 0.5 * H) / H)[..., None] * up + 1.5 * fwd)
    rd /= np.linalg.norm(rd, axis=-1, keepdims=True)
    t = np.full((W, H), np.inf); cos = np.zeros((W, H))
    # Sphere at (-3, 0, 0), r 2.5.
    oc = cam - np.array([-3.0, 0.0, 0.0])
    b = rd @ oc; disc = b * b - (oc @ oc - 2.5 ** 2)
    ts = np.where(disc >= 0, -b - np.sqrt(np.maximum(disc, 0)), np.inf)
    ts[ts <= 0] = np.inf
    n = cam + rd * np.where(np.isfinite(ts), ts, 0)[..., None] - np.array([-3.0, 0.0, 0.0])
    cs = -(rd * n).sum(-1) / 2.5
    # Box at (3, 0, 0), half extents 2.
    lo, hi = np.array([1.0, -2.0, -2.0]), np.array([5.0, 2.0, 2.0])
    with np.errstate(divide="ignore", invalid="ignore"):
        t0, t1 = (lo - cam) / rd, (hi - cam) / rd
    tn = np.minimum(t0, t1).max(-1); tf = np.maximum(t0, t1).min(-1)
    tb = np.where((tn <= tf) & (tn > 0), tn, np.inf)
    axis = np.argmax(np.minimum(t0, t1), -1)
    cb = np.abs(np.take_along_axis(rd, axis[..., None], -1)[..., 0])
    use_s = ts <= tb
    t = np.where(use_s, ts, tb); cos = np.where(use_s, cs, cb)
    return t, cos


def test_exact_unchanged():
    print("\n3  An exact SDF against analytic intersections")
    scene = Scene(name="test_issue127_exact", res=(W, H), headless=True,
                  objects=[Sphere(center=ti.Vector([-3.0, 0.0, 0.0]), radius=2.5),
                           Box(center=ti.Vector([3.0, 0.0, 0.0]), bounds=ti.Vector([2.0, 2.0, 2.0]))])
    I, F = _run(scene, CAM, TGT)
    hit = I[..., 0] >= 0
    t_ref, cos = _analytic_hits(CAM, TGT)
    want = np.isfinite(t_ref)
    from scipy import ndimage
    edge = want ^ ndimage.binary_erosion(want)
    edge |= ndimage.binary_dilation(want) & ~want
    differ = (hit != want) & ~edge
    _assert(int(differ.sum()) == 0, "the same pixels hit (the silhouette edge aside)",
            f"{int(differ.sum())} differ off the edge, {int(((hit != want) & edge).sum())} on it")
    # The hit tolerance is 0.001 of distance to the surface, so up to
    # 0.001 / cos along the ray.
    face_on = hit & want & (cos > 0.2)
    excess = float((np.abs(F[..., 0] - t_ref) * cos)[face_on].max())
    _assert(excess < 0.0012, "at the same depth: within the 0.001 hit tolerance", f"worst {excess:.4f} along the normal")


def main() -> int:
    test_direct_rough()
    test_rt_rough()
    test_exact_unchanged()
    print(f"\n{'All passed' if _failures == 0 else f'{_failures} failed'}")
    return 1 if _failures else 0


if __name__ == "__main__":
    sys.exit(main())
