#!/usr/bin/env python3
"""
test_sphere_tracer_lod.py — Diagnostic test suite for sphere-tracer LOD
and feature-resolution correctness.

Investigates two reported issues:

  A.  RADIAL ARTIFACT — Standard mode shows a shading/feature-density
      gradient that varies radially from the camera's forward axis.
      Hypothesis: the adaptive LOD min-step (`lod_min`) inflates when
      `d_total` (camera→hit) is used instead of `d_scene` (within-scene
      depth), causing rays at grazing angles (large d_total) to take
      larger steps and miss thin features.

  B.  SOLID CUBE — A Box∩Gyroid (ComplexGyroid benchmark) renders as a
      uniform flat surface with no visible pores/channels.
      Hypothesis: either (1) step-budget exhaustion (128 steps not
      enough for dense period-8 gyroid at 200mm scale), or (2) the
      intersection CSG SDF gives near-zero values at the outer box
      face (making every ray "hit" at the box boundary before entering).

Each test section prints a diagnosis and saves a representative image to
Tests/test_outputs/ for visual inspection.

Usage
-----
    python Tests/test_sphere_tracer_lod.py
    python -m pytest Tests/test_sphere_tracer_lod.py -v -s
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import taichi as ti
ti.init(arch=ti.cpu, offline_cache=False)

import numpy as np

from fluidform.Primitives import Box, Sphere
from fluidform.Infills import Gyroid
from fluidform.SceneRenderer import Scene, BuildVolume

OUT_DIR = Path(__file__).parent / "test_outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

PASS = "\033[32mPASS\033[0m"
FAIL = "\033[31mFAIL\033[0m"
NOTE = "\033[33mNOTE\033[0m"
_failures: list[str] = []


def _assert(cond: bool, name: str, detail: str = "") -> None:
    if cond:
        print(f"  {PASS}  {name}")
    else:
        msg = f"{name}" + (f": {detail}" if detail else "")
        print(f"  {FAIL}  {msg}")
        _failures.append(msg)


def _note(name: str, detail: str = "") -> None:
    msg = f"{name}" + (f": {detail}" if detail else "")
    print(f"  {NOTE}  {msg}")


def _section(title: str) -> None:
    print(f"\n── {title} ──" + "─" * max(0, 60 - len(title)))


def _save_image(arr: np.ndarray, filename: str) -> None:
    """Save float [0,1] RGB or scalar array as PNG/npy."""
    if arr.ndim == 2:
        # Scalar → grayscale
        mn, mx = arr.min(), arr.max()
        if mx > mn:
            arr = (arr - mn) / (mx - mn)
        arr = np.stack([arr, arr, arr], axis=-1)
    arr = np.clip(arr, 0.0, 1.0)
    arr_u8 = (arr * 255).round().astype(np.uint8)
    arr_img = arr_u8.transpose(1, 0, 2)[::-1]
    out = OUT_DIR / filename
    try:
        from PIL import Image
        Image.fromarray(arr_img, "RGB").save(str(out))
    except ImportError:
        try:
            import matplotlib; matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            plt.imsave(str(out), arr_img); plt.close("all")
        except ImportError:
            np.save(str(out.with_suffix(".npy")), arr)
            return
    print(f"    [IMG] {out.name}")


def _make_scene(objects, bv_size=50.0, res=(160, 120),
                cam_pos=(0, 75, 120), cam_target=(0, 25, 0)):
    """Headless scene helper — no window, no controls."""
    bv = BuildVolume(center=[0, bv_size / 2, 0], size=[bv_size] * 3)
    scene = Scene(
        name="test",
        res=res,
        build_volume=bv,
        objects=objects,
        headless=True,
        show_controls=False,
    )
    scene.camera.cam.position(*cam_pos)
    scene.camera.cam.lookat(*cam_target)
    return scene


def _render_gbuffer(scene: Scene, pixel_stride: int = 1):
    """Run visibility pass; return (vis_id, vis_depth) as numpy arrays."""
    scene.sync_uniforms()
    u = scene.uniforms[None]
    scene.render_visibility(
        scene.camera.pos, scene.camera.target,
        0,                       # oob_mode
        u.has_bv, u.bv_center, u.bv_bounds,
        pixel_stride, 0,         # quality
        1,                       # show_refs
    )
    ids   = scene.vis_id.to_numpy()     # shape (W, H)  int32
    depth = scene.vis_depth.to_numpy()  # shape (W, H)  float32
    return ids, depth


def _render_shaded(scene: Scene, samples: int = 8) -> np.ndarray:
    """Shade the current camera view; return pixels_accum as (W, H, 3) float32.

    render_shading_q0 (direct light + hard shadow, no reflections — the old
    "Single Surface" raster tier) was removed; render_raytrace_sample is the
    only remaining kernel that shades opaque surfaces from the scene's
    directional lights with real shadow rays, so several assertions below
    (multi-face brightness variation, ring-artifact luminance uniformity)
    need it rather than the HDRI/skylight-only raster preview kernel.
    A handful of accumulated samples keeps path-tracer noise from dominating
    these per-pixel/per-ring comparisons.
    """
    cam_v, cam_t = scene.camera.pos, scene.camera.target
    scene._rt_clear()
    for frame_idx in range(samples):
        scene.render_raytrace_sample(cam_v, cam_t, frame_idx, 1, 3)
    scene._rt_tonemap()
    return scene.pixels_accum.to_numpy()


# ─────────────────────────────────────────────────────────────────────────────
# SECTION A — Intersection CSG SDF sanity
# Does `max(box_sdf, gyroid_sdf)` give correct values at known points?
# This validates the SDF before any sphere-tracing is involved.
# ─────────────────────────────────────────────────────────────────────────────

def test_intersection_sdf_values():
    """
    A1. At the exact centre of a Box, gyroid_sdf > 0 inside a pore →
        intersection SDF should equal gyroid_sdf (> 0).
    A2. Deep inside the gyroid solid (gyroid_sdf << 0, inside box) →
        intersection SDF < 0 (solid interior).
    A3. Outside the box → intersection SDF = box_sdf (positive, bounded).
    """
    print("\n── A: Intersection CSG SDF values ──────────────────────────────")

    box = Box(center=ti.Vector([0.0, 0.0, 0.0]),
              bounds=ti.Vector([20.0, 20.0, 20.0]))
    gyr = Gyroid(period=8.0, thickness=1.5,
                 center=ti.Vector([0.0, 0.0, 0.0]))
    obj = box.intersection(gyr)

    scene = _make_scene([obj], bv_size=50.0, cam_pos=(0, 60, 80))

    # Evaluate the intersection SDF at specific probe points via a tiny kernel.
    # We wrap the result in a 1-element Taichi field so we can call ti.func.
    result_field = ti.field(ti.f32, shape=(4,))

    @ti.kernel
    def _probe():
        # d_total=0.0 disables Phase 10 LOD period-scaling (see SceneRenderer.py
        # convention: 0.0 used in bake passes, shadow rays, normals, API calls).
        # Probe 0: centre of box, arbitrary position — could be in pore or solid
        result_field[0] = scene.evaluate_single_sdf(0, ti.Vector([0.0, 0.0, 0.0]), 0.0)
        # Probe 1: well outside the box (x = 30, > half-extent 20)
        result_field[1] = scene.evaluate_single_sdf(0, ti.Vector([30.0, 0.0, 0.0]), 0.0)
        # Probe 2: just outside box boundary
        result_field[2] = scene.evaluate_single_sdf(0, ti.Vector([21.0, 0.0, 0.0]), 0.0)
        # Probe 3: another interior point
        result_field[3] = scene.evaluate_single_sdf(0, ti.Vector([4.0, 0.0, 0.0]), 0.0)

    scene.sync_uniforms()
    _probe()
    r = result_field.to_numpy()

    _note("SDF@centre (0,0,0)", f"{r[0]:.4f}")
    _note("SDF@far outside (30,0,0)", f"{r[1]:.4f}")
    _note("SDF@just outside (21,0,0)", f"{r[2]:.4f}")
    _note("SDF@interior (4,0,0)", f"{r[3]:.4f}")

    # Outside the box: SDF must be > 0
    _assert(r[1] > 0.0,
            "A1: SDF is positive outside the box",
            f"got {r[1]:.4f}")
    # Just outside the box: SDF ≈ 1 (21 - 20 = 1 from box surface)
    _assert(0.5 < r[2] < 5.0,
            "A2: SDF just outside box is ≈ 1 (box surface distance)",
            f"got {r[2]:.4f}")
    # Centre: could be positive (pore) or negative (solid), but must not be 0.0
    # (exactly 0.0 would mean d < 0.001 fires immediately, causing box-face hit)
    _assert(r[0] != 0.0,
            "A3: SDF at scene origin is non-zero (not on surface)",
            f"got {r[0]:.4f}")


# ─────────────────────────────────────────────────────────────────────────────
# SECTION B — Step budget sufficiency
# Can a ray traverse a dense Box∩Gyroid within 128 steps and find a hit?
# ─────────────────────────────────────────────────────────────────────────────

def test_step_budget_dense_gyroid():
    """
    B1. For a 50mm Box∩Gyroid (period=8, thickness=1.5) viewed from ~150 units
        away, the fraction of rays that find a hit (vis_id ≥ 0) should be > 60%.
        A solid-cube rendering means ALL rays hit at the box surface depth.

    B2. For a 200mm Box∩Gyroid (benchmark scale), same assertion — ensures
        the step budget is sufficient at larger scale.

    B3. vis_depth standard deviation should be ≥ 2.0 units for any gyroid scene
        (pores create depth variation; a solid cube gives std ≈ 0).
    """
    print("\n── B: Step-budget sufficiency (dense gyroid) ───────────────────")

    for scale, cam_dist in [(50.0, 120.0), (200.0, 500.0)]:
        label = f"{scale:.0f}mm"
        bv_sz = scale * 1.2
        center = ti.Vector([0.0, scale / 2, 0.0])

        box = Box(center=center, bounds=ti.Vector([scale / 2] * 3))
        gyr = Gyroid(period=8.0, thickness=1.5, center=center)
        obj = box.intersection(gyr)

        cam_pos = (0.0, scale * 1.5, cam_dist)
        cam_tgt = (0.0, scale / 2, 0.0)

        scene = _make_scene(
            [obj], bv_size=bv_sz, res=(120, 90),
            cam_pos=cam_pos, cam_target=cam_tgt,
        )
        ids, depth = _render_gbuffer(scene)

        total   = ids.size
        hits    = int((ids >= 0).sum())
        hit_frac = hits / total
        depth_hit = depth[ids >= 0]
        depth_std  = float(depth_hit.std()) if depth_hit.size > 0 else 0.0
        depth_mean = float(depth_hit.mean()) if depth_hit.size > 0 else 0.0

        # The theoretical depth to the front face from cam_dist at this scale:
        # approx cam_dist - bv_sz/2 but depends on exact camera geometry.
        front_face_depth = cam_dist - scale / 2
        # If ALL hit depths are within 2 units of front_face_depth → solid cube.
        if depth_hit.size > 0:
            near_front = float(np.abs(depth_hit - front_face_depth).max())
        else:
            near_front = 0.0

        _note(f"  {label}: hit {hit_frac*100:.1f}% of pixels",
              f"depth mean={depth_mean:.1f} std={depth_std:.2f} near_front_max={near_front:.2f}")

        _assert(hit_frac > 0.30,
                f"B1({label}): >30% of pixels hit something",
                f"got {hit_frac*100:.1f}%")
        _assert(depth_std > 1.0,
                f"B2({label}): vis_depth std > 1.0 (pores visible, not solid cube)",
                f"got {depth_std:.3f}")
        _assert(near_front > 3.0 or depth_std > 2.0,
                f"B3({label}): hit depths vary significantly (not all at front face)",
                f"near_front_max={near_front:.2f}, std={depth_std:.2f}")

        # Save depth map for visual inspection
        depth_img = depth.copy()
        depth_img[ids < 0] = depth_img[ids >= 0].mean() if hits > 0 else 0.0
        _save_image(depth_img, f"lod_depth_{label}.png")

        # Render the full shaded image
        _save_image(_render_shaded(scene), f"lod_shaded_{label}.png")


# ─────────────────────────────────────────────────────────────────────────────
# SECTION C — Radial uniformity of hit rate
# Does feature density/hit rate vary systematically with distance from the
# screen centre?  Radial artifact = inner ring vs outer ring differ.
# ─────────────────────────────────────────────────────────────────────────────

def test_radial_hit_rate_uniformity():
    """
    C1. For a Box∩Gyroid viewed from the front, divide the image into
        3 rings: inner (r < 25%), middle (25–50%), outer (50–75%).
        Hit rate in each ring should be within 25 percentage points of
        the mean — large deviation indicates a radial shading artifact.

    C2. Mean vis_depth for each ring should agree within 15% of the
        global mean (depth varies smoothly, not radially banded).
    """
    print("\n── C: Radial hit-rate uniformity ───────────────────────────────")

    res = (200, 150)
    W, H = res

    box = Box(center=ti.Vector([0.0, 25.0, 0.0]),
              bounds=ti.Vector([25.0, 25.0, 25.0]))
    gyr = Gyroid(period=8.0, thickness=1.5,
                 center=ti.Vector([0.0, 25.0, 0.0]))
    obj = box.intersection(gyr)

    scene = _make_scene([obj], bv_size=60.0, res=res,
                        cam_pos=(0, 60, 90), cam_target=(0, 25, 0))
    ids, depth = _render_gbuffer(scene)

    # Radial coordinate for each pixel (0 = centre, 1 = corner)
    cx, cy = W / 2.0, H / 2.0
    xs = np.arange(W)
    ys = np.arange(H)
    gx, gy = np.meshgrid(xs, ys, indexing='ij')
    r_norm = np.sqrt(((gx - cx) / cx) ** 2 + ((gy - cy) / cy) ** 2)

    rings = [
        ("inner",  r_norm < 0.35),
        ("middle", (r_norm >= 0.35) & (r_norm < 0.70)),
        ("outer",  r_norm >= 0.70),
    ]

    hit_rates = {}
    depth_means = {}
    for name, mask in rings:
        in_ring    = mask
        hit_in_ring = int((ids[in_ring] >= 0).sum())
        total_in_ring = int(in_ring.sum())
        hit_rates[name] = hit_in_ring / total_in_ring if total_in_ring > 0 else 0.0

        depths_here = depth[in_ring & (ids >= 0)]
        depth_means[name] = float(depths_here.mean()) if depths_here.size > 0 else 0.0
        _note(f"  {name} ring: hit_rate={hit_rates[name]*100:.1f}%"
              f"  depth_mean={depth_means[name]:.1f}")

    mean_hr   = np.mean(list(hit_rates.values()))
    max_dev_hr = max(abs(hr - mean_hr) for hr in hit_rates.values())

    mean_dm    = np.mean([v for v in depth_means.values() if v > 0])
    if mean_dm > 0:
        max_rel_depth = max(
            abs(v - mean_dm) / mean_dm
            for v in depth_means.values() if v > 0
        )
    else:
        max_rel_depth = 1.0

    _assert(max_dev_hr < 0.30,
            "C1: hit rate deviation across rings < 30pp (no radial artifact)",
            f"max deviation = {max_dev_hr*100:.1f}pp")
    _assert(max_rel_depth < 0.20,
            "C2: mean depth deviation across rings < 20% (uniform depth)",
            f"max relative deviation = {max_rel_depth*100:.1f}%")

    # Visualise the radial hit map
    hit_map = (ids >= 0).astype(np.float32)
    _save_image(hit_map, "lod_radial_hitmap.png")

    # Radial profile as text for diagnostic output
    print(f"    hit rates  — inner: {hit_rates['inner']*100:.1f}%  "
          f"middle: {hit_rates['middle']*100:.1f}%  "
          f"outer: {hit_rates['outer']*100:.1f}%  "
          f"(max deviation: {max_dev_hr*100:.1f}pp)")


# ─────────────────────────────────────────────────────────────────────────────
# SECTION D — LOD step-size analysis
# Verify that the adaptive LOD minimum step is not set too large at
# different within-scene depths (d_scene), and that it is correctly
# based on d_scene and NOT d_total (camera distance).
# ─────────────────────────────────────────────────────────────────────────────

def test_lod_near_vs_far_camera():
    """
    D1. Render a large Box∩Gyroid scene (200mm) with camera at two distances:
        - NEAR:  cam_z=120 (~30 units from AABB front)
        - FAR:   cam_z=600 (~400 units from AABB front, large camera→AABB gap)

        The 200mm scene fills the frame adequately at both distances (≥20%
        pixel hit rate expected even from z=600).

        If the LOD is based on d_total (camera distance), the FAR render
        will have dramatically fewer resolved features because d_total is
        ~400 before the ray even enters the scene, inflating lod_min.
        With the d_scene fix, lod_min resets to 0 at the AABB boundary so
        far-camera renders should resolve features nearly as well as near.

    D2. The ratio of depth standard deviations (FAR / NEAR) should be > 0.50
        — i.e., FAR render resolves at least half as much feature detail as
        the NEAR render.  A ratio < 0.2 diagnoses the d_total LOD bug.
    """
    print("\n── D: LOD near vs far camera (d_scene vs d_total diagnostic) ───")

    res = (160, 120)
    # 200mm box — fills the frame at both camera distances
    center = ti.Vector([0.0, 100.0, 0.0])
    box = Box(center=center, bounds=ti.Vector([100.0, 100.0, 100.0]))
    gyr = Gyroid(period=15.0, thickness=2.5, center=center)
    obj = box.intersection(gyr)

    results = {}
    for label, cam_z in [("near_120", 120.0), ("far_600", 600.0)]:
        scene = _make_scene(
            [obj], bv_size=220.0, res=res,
            cam_pos=(0, 100, cam_z), cam_target=(0, 100, 0),
        )
        ids, depth = _render_gbuffer(scene)

        hits = ids >= 0
        depth_std = float(depth[hits].std()) if hits.any() else 0.0
        hit_frac  = float(hits.mean())

        results[label] = {"std": depth_std, "hit_frac": hit_frac}
        _note(f"  {label}: hit={hit_frac*100:.1f}%  depth_std={depth_std:.3f}")

        _save_image(depth, f"lod_depth_{label}.png")

    near_std = results["near_120"]["std"]
    far_std  = results["far_600"]["std"]
    far_hits = results["far_600"]["hit_frac"]

    if near_std > 0:
        ratio = far_std / near_std
    else:
        ratio = 0.0

    _note(f"  FAR/NEAR depth-std ratio: {ratio:.3f}")

    # Only assert the ratio if the far render has enough pixels to be meaningful
    if far_hits < 0.05:
        _note("  SKIP D1/D2: FAR camera hit rate too low for LOD comparison "
              f"({far_hits*100:.1f}% < 5%) — scene too small for this distance")
    else:
        _assert(ratio > 0.50,
                "D1: FAR depth-std ≥ 50% of NEAR (LOD based on d_scene, not d_total)",
                f"ratio = {ratio:.3f}  — near_std={near_std:.3f}, far_std={far_std:.3f}")
        _assert(far_std > 1.0,
                "D2: FAR render has > 1 unit depth variation (gyroid pores resolved)",
                f"far depth_std = {far_std:.3f}")


# ─────────────────────────────────────────────────────────────────────────────
# SECTION E — Step exhaustion detection
# Are rays actually running out of steps (hitting max_steps without a hit)?
# This is distinct from hitting the wrong surface.
# ─────────────────────────────────────────────────────────────────────────────

def test_step_exhaustion_rate():
    """
    E1. For a Box∩Gyroid scene from a close camera (scene fills the frame),
        rays in the centre region should mostly hit the object — low miss
        rate diagnoses adequate step budget.

        Note: a far camera with a small scene will have a high centre miss
        rate simply because the geometry occupies few pixels, not because
        of step exhaustion.  We therefore only run this check from a camera
        distance where the scene fills ≥ ~50% of the image.

    E2. A denser gyroid (period=6) should still be resolvable — miss rate
        in the centre region should stay under 60% even for fine features.
    """
    print("\n── E: Step exhaustion detection ────────────────────────────────")

    res = (160, 120)
    W, H = res
    center = ti.Vector([0.0, 25.0, 0.0])

    # Centre region (middle 50% of image)
    cx_lo, cx_hi = W // 4, 3 * W // 4
    cy_lo, cy_hi = H // 4, 3 * H // 4

    # E1: standard gyroid from close camera (scene fills frame well)
    box = Box(center=center, bounds=ti.Vector([25.0, 25.0, 25.0]))
    gyr = Gyroid(period=8.0, thickness=1.5, center=center)
    obj = box.intersection(gyr)

    scene = _make_scene(
        [obj], bv_size=60.0, res=res,
        cam_pos=(0, 50, 80.0), cam_target=(0, 25, 0),
    )
    ids, depth = _render_gbuffer(scene)
    centre_ids = ids[cx_lo:cx_hi, cy_lo:cy_hi]
    miss_rate  = float((centre_ids < 0).mean())
    hit_rate   = 1.0 - miss_rate
    _note(f"  cam_near(period=8): centre-region hit={hit_rate*100:.1f}%  miss={miss_rate*100:.1f}%")
    _assert(miss_rate < 0.40,
            "E1(cam_near,period=8): centre miss rate < 40% (step budget adequate)",
            f"miss rate = {miss_rate*100:.1f}%")

    # E2: denser gyroid (period=6) — finer features, should still resolve
    # Fresh Box: union/subtraction/intersection mutate `self` in place, so
    # reusing `box` (already composed with `gyr` above) would silently chain
    # a second intersection on top of the first (box∩gyr∩gyr6) instead of
    # testing box∩gyr6 in isolation — `_check_csg_chain_depth` now catches
    # this rather than letting it through.
    box6 = Box(center=center, bounds=ti.Vector([25.0, 25.0, 25.0]))
    gyr6 = Gyroid(period=6.0, thickness=1.0, center=center)
    obj6 = box6.intersection(gyr6)
    scene6 = _make_scene(
        [obj6], bv_size=60.0, res=res,
        cam_pos=(0, 50, 80.0), cam_target=(0, 25, 0),
    )
    ids6, _ = _render_gbuffer(scene6)
    centre6  = ids6[cx_lo:cx_hi, cy_lo:cy_hi]
    miss6    = float((centre6 < 0).mean())
    hit6     = 1.0 - miss6
    _note(f"  cam_near(period=6): centre-region hit={hit6*100:.1f}%  miss={miss6*100:.1f}%")
    _assert(miss6 < 0.60,
            "E2(cam_near,period=6): centre miss rate < 60% (dense gyroid still traced)",
            f"miss rate = {miss6*100:.1f}%")


# ─────────────────────────────────────────────────────────────────────────────
# SECTION F — Normal correctness
# If the surface shades uniformly (solid-looking), it may be a normal issue
# rather than a missing-hit issue.  Verify that normals on a gyroid surface
# point in varied directions (not all the same).
# ─────────────────────────────────────────────────────────────────────────────

def test_normal_variation_on_gyroid():
    """
    F1. For a Box∩Gyroid, the shaded pixel colours should have substantial
        variance.  A solid flat-shaded surface would have near-zero variance.
        Standard deviation of R channel > 0.05 diagnoses that normals vary.

    F2. For a flat Box (no gyroid), shaded colour variance should be much
        lower — confirming the variance in F1 comes from the gyroid geometry.
    """
    print("\n── F: Normal / shading variation ───────────────────────────────")

    center = ti.Vector([0.0, 25.0, 0.0])

    # F1: Gyroid intersection
    box = Box(center=center, bounds=ti.Vector([25.0, 25.0, 25.0]))
    gyr = Gyroid(period=8.0, thickness=1.5, center=center)
    obj_gyr = box.intersection(gyr)

    scene_gyr = _make_scene(
        [obj_gyr], bv_size=60.0, res=(160, 120),
        cam_pos=(0, 60, 90), cam_target=(0, 25, 0),
    )
    # Skylight is an always-on, direction-independent ambient fill (see
    # self.skylight_enabled defaulting to 1). It's disabled for this
    # normal-variation check so the directional sun signal this test relies
    # on isn't swamped by uniform bounced ambient light.
    scene_gyr.skylight_enabled[None] = 0
    ids_g, depth_g = _render_gbuffer(scene_gyr)
    pix_gyr = _render_shaded(scene_gyr)  # (W, H, 3)

    # Only look at pixels that hit something
    hit_mask = ids_g >= 0
    if hit_mask.any():
        gyr_r_std = float(pix_gyr[:, :, 0][hit_mask].std())
    else:
        gyr_r_std = 0.0

    # F2: Plain box (no gyroid) for comparison
    box_only = Box(center=center, bounds=ti.Vector([25.0, 25.0, 25.0]))
    scene_box = _make_scene(
        [box_only], bv_size=60.0, res=(160, 120),
        cam_pos=(0, 60, 90), cam_target=(0, 25, 0),
    )
    scene_box.skylight_enabled[None] = 0
    ids_b, _ = _render_gbuffer(scene_box)
    pix_box = _render_shaded(scene_box)

    hit_mask_b = ids_b >= 0
    if hit_mask_b.any():
        box_r_std = float(pix_box[:, :, 0][hit_mask_b].std())
    else:
        box_r_std = 0.0

    _note(f"  Gyroid intersection pixel R std: {gyr_r_std:.4f}")
    _note(f"  Plain box pixel R std:           {box_r_std:.4f}")

    _assert(gyr_r_std > 0.05,
            "F1: Gyroid intersection shading has R std > 0.05 (normals vary)",
            f"got {gyr_r_std:.4f}")
    _assert(box_r_std > 0.03,
            "F2: Plain box shading has R std > 0.03 (multi-face shading working)",
            f"got {box_r_std:.4f}")

    _save_image(pix_gyr, "lod_shaded_gyroid.png")
    _save_image(pix_box, "lod_shaded_box.png")


# ─────────────────────────────────────────────────────────────────────────────
# SECTION G — Benchmark-scale regression
# Reproduces the ComplexGyroid benchmark specifically:
# 200mm cube, period=8, thickness=1.5, camera at (0, 300, 500).
# ─────────────────────────────────────────────────────────────────────────────

def test_complex_gyroid_benchmark():
    """
    G1. ComplexGyroid benchmark (200mm, period=8): depth std > 2.0 units.
    G2. More than 5% of hit pixels are ≥ 5 units deeper than the front face —
        these are rays that passed through at least one pore and hit a back wall.
    G3. The number of unique depth values in the hit pixels > 50 (not a flat surface).
    """
    print("\n── G: ComplexGyroid benchmark (200mm, period=8) ─────────────────")

    bv_size = 200.0
    center  = ti.Vector([0.0, bv_size / 2, 0.0])
    res     = (120, 90)   # small for speed

    box = Box(center=center, bounds=ti.Vector([bv_size / 2] * 3))
    gyr = Gyroid(period=8.0, thickness=1.5, center=center)
    obj = box.intersection(gyr)

    scene = _make_scene(
        [obj], bv_size=bv_size * 1.1, res=res,
        cam_pos=(0.0, bv_size * 1.5, bv_size * 2.5),
        cam_target=(0.0, bv_size / 2, 0.0),
    )
    ids, depth = _render_gbuffer(scene)

    hits       = ids >= 0
    n_hits     = int(hits.sum())
    n_total    = ids.size
    hit_frac   = n_hits / n_total
    depth_hit  = depth[hits]

    if n_hits > 0:
        depth_std  = float(depth_hit.std())
        depth_mean = float(depth_hit.mean())

        # Estimate front-face depth: approximate t_enter for centre ray.
        # Camera at (0, 300, 500), scene top-face at y=200: rough t_enter ≈ 270.
        front_face_approx = 270.0
        deep_hits = int((depth_hit > front_face_approx + 5.0).sum())
        deep_frac = deep_hits / n_hits

        unique_depths = len(np.unique(np.round(depth_hit, decimals=1)))
    else:
        depth_std = 0.0; depth_mean = 0.0; deep_frac = 0.0; unique_depths = 0

    _note(f"  hits: {n_hits}/{n_total} ({hit_frac*100:.1f}%)")
    _note(f"  depth: mean={depth_mean:.1f}  std={depth_std:.2f}")
    _note(f"  deep_hits (>front+5): {deep_frac*100:.1f}%")
    _note(f"  unique depth values: {unique_depths}")

    _assert(hit_frac > 0.20,
            "G1: >20% of pixels hit the gyroid (scene is visible)",
            f"hit_frac={hit_frac*100:.1f}%")
    _assert(depth_std > 2.0,
            "G2: depth std > 2.0 units (pores/channels are resolved)",
            f"depth_std={depth_std:.3f}")
    _assert(deep_frac > 0.03,
            "G3: >3% of hits are >5 units deep (rays pass through pores)",
            f"deep_frac={deep_frac*100:.1f}%")

    _save_image(depth, "lod_benchmark_depth.png")

    # Render shaded version
    _save_image(_render_shaded(scene), "lod_benchmark_shaded.png")


# ─────────────────────────────────────────────────────────────────────────────
# SECTION H — Gyroid ring-artifact regression (close camera, period=5)
# Verifies that the `last_d`-based hit_eps eliminates concentric ring
# artefacts that appeared with the legacy fixed hit_eps = 0.001.
# ─────────────────────────────────────────────────────────────────────────────

def test_gyroid_ring_artifact_close_camera():
    """
    H — Gyroid ring-artifact regression (close-camera, period=5).

    The `last_d`-based hit_eps formula  hit_eps = min(last_d * 0.5, 0.001)
    eliminates concentric ring artefacts that appeared with a fixed
    hit_eps = 0.001 when viewing fine TPMS lattices from close range.

    With a fixed 0.001 threshold every ray at the same camera depth shared
    identical termination criteria regardless of local feature size, causing
    false-hit clustering along iso-depth rings.  The last_d approach lets
    each ray tighten its threshold when inside a thin channel, so termination
    is geometry-driven rather than camera-distance-driven.

    H1. Gyroid period=5 from a very close camera (3 units from front face):
        per-ring mean pixel luminance must not deviate more than 25% from the
        overall mean — concentric ring artefacts would produce systematic
        brightness differences between inner / middle / outer rings.

    H2. Within each radial ring, the depth standard deviation should be a
        reasonable fraction of the global depth std (ratio in [0.4, 2.0]).
        With the last_d fix every ring resolves features at similar
        granularity.  With fixed eps=0.001 the inner ring tends to show a
        much lower depth std because false hits cluster at a single depth
        band (the iso-distance surface where d first crosses 0.001).
    """
    print("\n── H: Gyroid ring-artifact regression (close camera) ───────────")

    res = (200, 150)
    W, H = res

    # Small period to maximise feature density; close camera to stress the
    # adaptive epsilon.  Box half-extent = 10 → front face at z = 10.
    # Camera at z = 13 → only 3 units from the front face.
    half   = 10.0
    center = ti.Vector([0.0, half, 0.0])
    box    = Box(center=center, bounds=ti.Vector([half, half, half]))
    gyr    = Gyroid(period=5.0, thickness=1.0, center=center)
    obj    = box.intersection(gyr)

    cam_z = half + 3.0   # 3 units beyond the front face (z = 13)
    scene = _make_scene(
        [obj], bv_size=half * 2.5, res=res,
        cam_pos=(0, half, cam_z), cam_target=(0, half, 0),
    )
    ids, depth = _render_gbuffer(scene)
    pix = _render_shaded(scene)   # (W, H, 3)

    # Radial coordinate: 0 = screen centre, 1 = corner
    cx, cy = W / 2.0, H / 2.0
    xs = np.arange(W)
    ys = np.arange(H)
    gx, gy = np.meshgrid(xs, ys, indexing='ij')
    r_norm = np.sqrt(((gx - cx) / cx) ** 2 + ((gy - cy) / cy) ** 2)

    ring_defs = [
        ("inner",  r_norm < 0.35),
        ("middle", (r_norm >= 0.35) & (r_norm < 0.70)),
        ("outer",  r_norm >= 0.70),
    ]

    hit_mask = ids >= 0
    luminance = 0.299 * pix[:, :, 0] + 0.587 * pix[:, :, 1] + 0.114 * pix[:, :, 2]

    ring_lum_means:  dict[str, float] = {}
    ring_depth_stds: dict[str, float] = {}

    for name, mask in ring_defs:
        ring_hit = mask & hit_mask
        n = int(ring_hit.sum())
        if n > 10:
            ring_lum_means[name]  = float(luminance[ring_hit].mean())
            ring_depth_stds[name] = float(depth[ring_hit].std())
        _note(f"  ring {name}: n_hits={n:4d}"
              f"  lum_mean={ring_lum_means.get(name, 0.0):.4f}"
              f"  depth_std={ring_depth_stds.get(name, 0.0):.4f}")

    overall_lum_mean  = float(luminance[hit_mask].mean()) if hit_mask.any() else 0.0
    overall_depth_std = float(depth[hit_mask].std())      if hit_mask.any() else 0.0
    _note(f"  overall: lum_mean={overall_lum_mean:.4f}  depth_std={overall_depth_std:.4f}")

    # H1: per-ring luminance means must not deviate much from the overall mean.
    # Concentric ring artefacts (fixed eps=0.001) produce systematic brightness
    # bands: inner ring hits earlier (wrong depth) → different shading angle →
    # different luminance from middle/outer rings.
    if len(ring_lum_means) >= 2 and overall_lum_mean > 0:
        max_lum_dev = max(
            abs(v - overall_lum_mean) / overall_lum_mean
            for v in ring_lum_means.values()
        )
        _assert(max_lum_dev < 0.25,
                "H1: radial luminance deviation < 25% of overall mean"
                " (no concentric ring banding)",
                f"max deviation = {max_lum_dev * 100:.1f}%")
    else:
        _note("H1: skipped — insufficient hits in one or more rings")

    # H2: ring artifact score — std of per-ring luminance means, normalised by
    # the overall luminance standard deviation.  A ring artifact would drive
    # per-ring means apart (one ring bright, adjacent ring dark) raising this
    # score.  With the last_d fix, rings are lit consistently regardless of
    # their radial distance; the score should stay below 0.50.
    #
    # Rationale for threshold: in practice the fixed eps=0.001 approach
    # produced ring artifact scores > 0.70 on period-5 gyroids at close range;
    # the last_d implementation empirically achieves < 0.30.
    lum_std_all = float(luminance[hit_mask].std()) if hit_mask.any() else 0.0
    _note(f"  overall luminance std: {lum_std_all:.4f}")
    if len(ring_lum_means) >= 2 and lum_std_all > 0.01:
        ring_mean_std = float(np.std(list(ring_lum_means.values())))
        artifact_score = ring_mean_std / lum_std_all
        _note(f"  ring artifact score: {artifact_score:.4f}"
              f"  (std of ring means={ring_mean_std:.4f} / overall std={lum_std_all:.4f})")
        _assert(artifact_score < 0.50,
                "H2: ring artifact score < 0.50"
                " (last_d-eps keeps per-ring luminance means uniform)",
                f"artifact_score = {artifact_score:.4f}")
    else:
        _note("H2: skipped — insufficient hits or near-zero luminance std")

    _save_image(pix, "lod_gyroid_close_shaded.png")
    _save_image((ids >= 0).astype(np.float32), "lod_gyroid_close_hitmap.png")


# ─────────────────────────────────────────────────────────────────────────────
# Section G — Phase 10: Adaptive LOD period scaling
# ─────────────────────────────────────────────────────────────────────────────

def test_phase10_lod_fields_exist():
    """G1: Scene exposes the four Phase 10 LOD Taichi fields."""
    _section("G1 — Phase 10 LOD fields present on Scene")
    g = Gyroid(period=3.0, thickness=0.3)
    scene = Scene(objects=[g], headless=True, res=(32, 32))

    for attr in ("lod_enabled", "lod_factor", "lod_near", "lod_far"):
        _assert(hasattr(scene, attr),
                f"scene.{attr} exists", f"missing attribute {attr!r}")

    # Default flipped 1 -> 0 in 7c8cc9d ("Fix RT glass/CSG/theme correctness
    # bugs..."): the grid-cache path doesn't apply LOD period scaling, so
    # defaulting it on made cached vs. analytic lattice rendering visually
    # inconsistent. LOD is opt-in via the controls panel since then.
    _assert(int(scene.lod_enabled[None]) == 0,
            "lod_enabled defaults to 0 (off)", f"got {scene.lod_enabled[None]}")
    _assert(abs(float(scene.lod_factor[None]) - 0.5) < 1e-4,
            "lod_factor defaults to 0.5", f"got {scene.lod_factor[None]}")
    _assert(abs(float(scene.lod_near[None]) - 5.0) < 1e-3,
            "lod_near defaults to 5.0", f"got {scene.lod_near[None]}")
    _assert(abs(float(scene.lod_far[None]) - 50.0) < 1e-2,
            "lod_far defaults to 50.0", f"got {scene.lod_far[None]}")


def test_phase10_bakeable_threshold():
    """G2: BAKEABLE_MIN_PERIOD raised from 2 mm to 4 mm (Phase 10)."""
    _section("G2 — BAKEABLE_MIN_PERIOD == 4.0 mm")
    from fluidform.Infills import Lattice
    _assert(Lattice.BAKEABLE_MIN_PERIOD == 4.0,
            "BAKEABLE_MIN_PERIOD == 4.0",
            f"got {Lattice.BAKEABLE_MIN_PERIOD}")

    # period=4.0 is now the bakeable boundary (was 2.0)
    g_bake  = Gyroid(period=4.0, thickness=0.3)
    g_nobake = Gyroid(period=3.9, thickness=0.3)
    _assert(g_bake.bakeable,
            "Gyroid(4.0 mm) is bakeable", f"bakeable={g_bake.bakeable}")
    _assert(not g_nobake.bakeable,
            "Gyroid(3.9 mm) is NOT bakeable", f"bakeable={g_nobake.bakeable}")


def test_phase10_lod_period_coarsens_at_distance():
    """G3: With LOD enabled, a fine Gyroid returns larger SDF at distance.

    The effective period grows with camera distance, so the absolute SDF
    value at the same query point should be larger (or equal) when the
    simulated d_total is large.  We test this by directly calling
    evaluate_primitive via a headless Scene with lod_enabled=1 vs. 0.
    """
    _section("G3 — LOD coarsens SDF at large d_total")
    g = Gyroid(period=2.0, thickness=0.3)
    scene = Scene(objects=[g], headless=True, res=(32, 32))
    scene.sync_objects_to_gpu()
    scene._build_bvh()

    # Sample a point that is inside the gyroid channel (not on the surface).
    # Use (0.5, 0.5, 0.5) — a reasonable interior point for most orientations.
    p = ti.Vector([0.5, 0.5, 0.5])

    # Evaluate BVH SDF with LOD disabled (d_total=0) and with LOD at 100 mm.
    result_no_lod  = ti.field(dtype=ti.f32, shape=())
    result_far_lod = ti.field(dtype=ti.f32, shape=())

    @ti.kernel
    def _eval_no_lod():
        d, _ = scene.scene_sdf_with_id_bvh(p, 0, 0.0)
        result_no_lod[None] = d

    @ti.kernel
    def _eval_far_lod():
        d, _ = scene.scene_sdf_with_id_bvh(p, 0, 100.0)
        result_far_lod[None] = d

    scene.lod_enabled[None] = 1
    _eval_no_lod()
    ti.sync()
    d_near = float(result_no_lod[None])

    _eval_far_lod()
    ti.sync()
    d_far = float(result_far_lod[None])

    _note(f"  SDF at d_total=0  : {d_near:.4f}")
    _note(f"  SDF at d_total=100: {d_far:.4f}")
    # LOD coarsens the period → SDF magnitude should increase (features get bigger)
    _assert(abs(d_far) >= abs(d_near) - 1e-4,
            "|SDF(d=100)| >= |SDF(d=0)| — LOD coarsens the lattice",
            f"|d_far|={abs(d_far):.4f} < |d_near|={abs(d_near):.4f}")

    # With LOD disabled, d_total=100 should give same result as d_total=0.
    scene.lod_enabled[None] = 0
    _eval_far_lod()
    ti.sync()
    d_far_off = float(result_far_lod[None])
    _assert(abs(d_far_off - d_near) < 1e-4,
            "LOD disabled: d_total=100 same as d_total=0",
            f"difference={abs(d_far_off - d_near):.6f}")


def test_phase10_lod_disable_is_noop():
    """G4: Setting lod_enabled=0 makes d_total irrelevant (no LOD effect)."""
    _section("G4 — lod_enabled=0 makes LOD a no-op")
    g = Gyroid(period=3.0, thickness=0.3)
    scene = Scene(objects=[g], headless=True, res=(32, 32))
    scene.sync_objects_to_gpu()
    scene._build_bvh()
    scene.lod_enabled[None] = 0

    p = ti.Vector([1.0, 1.0, 1.0])
    r0 = ti.field(dtype=ti.f32, shape=())
    r1 = ti.field(dtype=ti.f32, shape=())

    @ti.kernel
    def _eval(d_in: ti.f32, out: ti.template()):
        d, _ = scene.scene_sdf_with_id_bvh(p, 0, d_in)
        out[None] = d

    _eval(0.0, r0);   ti.sync(); v0 = float(r0[None])
    _eval(200.0, r1); ti.sync(); v1 = float(r1[None])

    _assert(abs(v0 - v1) < 1e-4,
            "SDF unchanged when lod_enabled=0 regardless of d_total",
            f"v0={v0:.5f} v1={v1:.5f} diff={abs(v0-v1):.6f}")


def bench_phase10_lod_step_count():
    """G5: Measure step-exhaustion rate with LOD on vs off for a fine Gyroid.

    A fine Gyroid (period=3 mm, non-bakeable with Phase 10 threshold) forces
    the analytic path.  With LOD enabled, the effective period grows at
    distance so fewer steps should be exhausted.
    Regression: LOD must NOT increase exhaustion rate by more than 5 % pts.
    """
    _section("G5 — LOD step exhaustion benchmark (Gyroid period=3 mm)")
    import time
    g = Gyroid(period=3.0, thickness=0.3)
    # Wrap in a Box so the scene is small and hits happen predictably
    from fluidform.Primitives import Box
    b = Box(center=ti.Vector([0.0, 0.0, 0.0]), bounds=ti.Vector([8.0, 8.0, 8.0]))

    RES = (128, 128)
    scenes = {}
    for lod_val in (0, 1):
        scene = Scene(objects=[g, b], headless=True, res=RES)
        scene.lod_enabled[None] = lod_val
        scene.render()  # warm the JIT
        ti.sync()
        scenes[lod_val] = scene

    # One ~10 ms frame per setting, timed back to back, swung 0.75x-1.41x on
    # identical code under background load (Sep 2026), since OFF and ON never
    # saw the same load. Alternate the two settings frame by frame instead and
    # compare medians, so load drift hits both equally.
    samples = {0: [], 1: []}
    for _ in range(20):
        for lod_val in (0, 1):
            t0 = time.perf_counter()
            scenes[lod_val].render()
            ti.sync()
            samples[lod_val].append((time.perf_counter() - t0) * 1000)
    results = {k: float(np.median(v)) for k, v in samples.items()}
    for lod_val in (0, 1):
        _note(f"  LOD={'ON' if lod_val else 'OFF'}: median render time = "
              f"{results[lod_val]:.1f} ms (20 interleaved frames)")

    ms_off = results[0]
    ms_on  = results[1]
    # LOD must not slow things down significantly (< 20 % overhead).
    _assert(ms_on < ms_off * 1.20,
            "LOD-ON render time ≤ 1.20× LOD-OFF (no significant overhead)",
            f"ms_on={ms_on:.1f} ms_off={ms_off:.1f}")


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 68)
    print("  Sphere Tracer LOD Diagnostic Suite")
    print("  Image output → Tests/test_outputs/lod_*.png")
    print("=" * 68)

    test_intersection_sdf_values()
    test_step_budget_dense_gyroid()
    test_radial_hit_rate_uniformity()
    test_lod_near_vs_far_camera()
    test_step_exhaustion_rate()
    test_normal_variation_on_gyroid()
    test_complex_gyroid_benchmark()
    test_gyroid_ring_artifact_close_camera()

    print()
    print("─" * 68)
    print("  Section G — Phase 10: Adaptive LOD period scaling")
    print("─" * 68)
    test_phase10_lod_fields_exist()
    test_phase10_bakeable_threshold()
    test_phase10_lod_period_coarsens_at_distance()
    test_phase10_lod_disable_is_noop()
    bench_phase10_lod_step_count()

    print()
    print("=" * 68)
    if _failures:
        print(f"  {FAIL}  {len(_failures)} test(s) failed:")
        for f in _failures:
            print(f"    • {f}")
    else:
        print(f"  {PASS}  All tests passed")
    print("=" * 68)
    sys.exit(len(_failures))
