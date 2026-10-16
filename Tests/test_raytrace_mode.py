#!/usr/bin/env python3
"""
test_raytrace_mode.py — Progressive ray trace rendering mode correctness tests.

Exercises the path-tracing pipeline end-to-end:

  1.  _rt_clear() zeroes rt_accum and rt_sample_count
  2.  render_raytrace_sample() increments sample count by 1 per call
  3.  rt_accum contains non-zero values after at least one sample
  4.  _rt_tonemap() output is in [0, 1] (no HDR blowout)
  5.  _rt_tonemap() output contains no NaN / Inf values
  6.  Multiple calls accumulate correctly (sample count = N after N calls)
  7.  _rt_clear() resets between independent renders
  8.  set_render_mode(1) resets _rt_frame_count to 0
  9.  Object pixels brighter than background after convergence
 10.  Background (miss) pixels close to configured bg_colour
 11.  ACES tonemap clamps HDR values: a very bright emissive object stays ≤ 1.0
 12.  Progressive convergence: per-pixel variance decreases with more samples
 13.  BSDF paths — diffuse sphere, metallic sphere, glass sphere produce
      distinct pixel distributions
 14.  PNG exports at samples 1, 5, 20 (showing noise-to-quality progression)

Usage
-----
    python Tests/test_raytrace_mode.py
    python -m pytest Tests/test_raytrace_mode.py -v
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import taichi as ti
ti.init(arch=ti.cpu, offline_cache=False)

import numpy as np

from fluidform.primitives import Box, Sphere
from fluidform.scene_renderer import Scene

# ── Output directory for PNG exports ──────────────────────────────────────────
OUT_DIR = Path(__file__).parent / "test_outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Test infrastructure ────────────────────────────────────────────────────────
PASS = "\033[32mPASS\033[0m"
FAIL = "\033[31mFAIL\033[0m"
_failures: list[str] = []


def _assert(cond: bool, name: str, detail: str = "") -> None:
    if cond:
        print(f"  {PASS}  {name}")
    else:
        msg = f"{name}: {detail}" if detail else name
        print(f"  {FAIL}  {msg}")
        _failures.append(msg)


# ── PNG export helper ──────────────────────────────────────────────────────────

def _save_png(pixels: np.ndarray, filename: str) -> Path:
    """
    Save a (W, H, 3) float32 pixel array as a PNG.
    Clips to [0, 1], converts to uint8, transposes to (H, W, 3).
    Falls back to .npy if no image library is available.
    """
    arr     = np.clip(pixels, 0.0, 1.0)
    arr_u8  = (arr * 255).round().astype(np.uint8)
    arr_img = arr_u8.transpose(1, 0, 2)[::-1]   # (W,H,3) → (H,W,3), flip Y

    out_path = OUT_DIR / filename
    try:
        from PIL import Image
        Image.fromarray(arr_img, mode="RGB").save(str(out_path))
    except ImportError:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            plt.imsave(str(out_path), arr_img)
            plt.close("all")
        except ImportError:
            npy_path = out_path.with_suffix(".npy")
            np.save(str(npy_path), arr)
            print(f"    [PNG] no image lib; saved → {npy_path.name}")
            return npy_path

    print(f"    [PNG] saved → {out_path.name}")
    return out_path


# ── Scene / render helpers ─────────────────────────────────────────────────────

# Small resolution for speed (RT tests run N samples, so keep it lean)
RES    = (96, 96)
CX, CY = RES[0] // 2, RES[1] // 2

CAM_POS    = (0.0, 0.0, -25.0)
CAM_TARGET = (0.0, 0.0,   0.0)

BG = [0.02, 0.02, 0.04]


def _mat(**kw):
    defaults = dict(
        color=(0.7, 0.5, 0.3),
        alpha=1.0,
        metallic=0.0,
        roughness=0.5,
        ior=1.5,
        diffusivity=1.0,
        emissivity=0.0,
        radiance=(1.0, 1.0, 1.0),
    )
    defaults.update(kw)
    return defaults


def _make_scene(objects: list,
                bg: list | None = None,
                theme: str = "Dark",
                res: tuple | None = None) -> Scene:
    return Scene(
        name="test_raytrace",
        res=res if res is not None else RES,
        objects=objects,
        background_color=bg if bg is not None else BG,
        headless=True,
        theme=theme,
    )


def _run_samples(scene: Scene,
                 n: int,
                 cam_pos:    tuple = CAM_POS,
                 cam_target: tuple = CAM_TARGET,
                 reset: bool = True) -> np.ndarray:
    """
    Run N RT samples then tonemap.  Returns pixels_accum as (W, H, 3) float32.
    If *reset* is True, clears the accumulation buffers first.

    The RT kernel itself does its own sphere tracing and never touches
    vis_id / vis_depth, so it doesn't need a visibility pass to render. But
    several tests read scene.vis_id afterwards as a hit/miss mask (see e.g.
    test_rt_object_visible_after_convergence) — without populating it first
    it stays at its Taichi zero-init default, which is indistinguishable
    from a valid hit id, so every pixel silently reads as "hit". One
    render_visibility() call here (matching the same camera) gives an
    accurate G-buffer for masking, at a single frame's cost rather than
    once per RT sample.
    """
    if reset:
        scene._rt_clear()
        scene._rt_frame_count = 0

    scene.sync_uniforms()
    u  = scene.uniforms[None]
    cp = ti.Vector(list(cam_pos))
    ct = ti.Vector(list(cam_target))

    scene.render_visibility(
        cp, ct,
        1, int(u.has_bv), u.bv_center, u.bv_bounds,
        1, 0, 1,
    )

    for idx in range(n):
        scene.render_raytrace_sample(cp, ct, scene._rt_frame_count, 1, scene.rt_max_bounces)
        scene._rt_frame_count += 1

    scene._rt_tonemap()
    return scene.pixels_accum.to_numpy()


def _sample_count(scene: Scene) -> np.ndarray:
    return scene.rt_sample_count.to_numpy()   # (W, H) int32


def _aces_tonemap_np(x: np.ndarray) -> np.ndarray:
    """Numpy replica of Scene._aces_tonemap — must match SceneRenderer.py exactly."""
    a, b, c, d, e = 2.51, 0.03, 2.43, 0.59, 0.14
    return np.clip((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0)


def _expected_miss_color(scene: Scene, miss_mask: np.ndarray,
                          cam_pos, cam_target) -> np.ndarray:
    """Predict the tonemapped colour miss pixels should converge to.

    get_background() (SceneRenderer.py) doesn't just return bg_color — it
    blends toward a zenith colour by ray elevation and adds a skylight
    ambient fill on top (both intentional, documented features). Comparing
    a rendered, ACES+gamma tonemapped pixel directly against the raw linear
    bg_color ignores both and is off by roughly a stop even when the
    renderer is doing exactly what it's designed to do. This replicates the
    same linear-space math (sky gradient + skylight; no HDRI/sun-glow/
    build-volume — none apply to these tests) per missed ray direction,
    then applies the identical ACES + gamma-2.2 encode _rt_tonemap() uses.
    """
    cam_pos    = np.array(cam_pos, dtype=np.float64)
    cam_target = np.array(cam_target, dtype=np.float64)
    W, H = RES

    fwd   = cam_target - cam_pos
    fwd   = fwd / np.linalg.norm(fwd)
    right = np.cross(fwd, np.array([0.0, 1.0, 0.0]))
    right = right / np.linalg.norm(right)
    up_v  = np.cross(right, fwd)

    ii, jj = np.meshgrid(np.arange(W), np.arange(H), indexing="ij")
    uv_x = (ii - 0.5 * W) / H
    uv_y = (jj - 0.5 * H) / H
    rd = (uv_x[..., None] * right + uv_y[..., None] * up_v + 1.5 * fwd)
    rd = rd / np.linalg.norm(rd, axis=-1, keepdims=True)

    bg_color = np.array(scene.active_theme_bg.to_numpy(), dtype=np.float64)
    col = np.broadcast_to(bg_color, rd.shape).copy()

    if int(scene.hdri_enabled[None]) == 0:
        sky_t = np.clip(rd[..., 1], 0.0, 1.0) ** 0.6
        sky_zenith = np.array(scene.active_theme_sky.to_numpy(), dtype=np.float64)
        col = col * (1.0 - sky_t[..., None]) + sky_zenith * sky_t[..., None]

    if int(scene.skylight_enabled[None]) == 1:
        skylight_color     = np.array(scene.skylight_color[None].to_numpy(), dtype=np.float64)
        skylight_intensity = float(scene.skylight_intensity[None])
        col = col + skylight_color * skylight_intensity

    expected_linear = col[miss_mask].mean(axis=0)
    tonemapped = _aces_tonemap_np(expected_linear)
    return np.power(np.maximum(tonemapped, 0.0), 1.0 / 2.2)


def _rt_accum(scene: Scene) -> np.ndarray:
    return scene.rt_accum.to_numpy()           # (W, H, 3) float32


# ── Test functions ─────────────────────────────────────────────────────────────

def test_rt_clear_zeroes_buffers():
    """_rt_clear() must zero both rt_accum and rt_sample_count."""
    print("\n[test_rt_clear_zeroes_buffers]")
    sphere = Sphere(radius=4.0, center=[0, 0, 0], **_mat())
    scene  = _make_scene([sphere])

    # Accumulate a sample then clear
    _run_samples(scene, n=1, reset=True)
    scene._rt_clear()

    accum = _rt_accum(scene)
    samps = _sample_count(scene)

    _assert(np.all(accum == 0.0),   "_rt_clear zeroes rt_accum",
            f"non-zero sum={float(np.sum(np.abs(accum))):.4f}")
    _assert(np.all(samps == 0),     "_rt_clear zeroes rt_sample_count",
            f"max count={int(samps.max())}")


def test_rt_sample_increments_count():
    """After one render_raytrace_sample call every pixel should have count = 1."""
    print("\n[test_rt_sample_increments_count]")
    sphere = Sphere(radius=4.0, center=[0, 0, 0], **_mat())
    scene  = _make_scene([sphere])
    _run_samples(scene, n=1, reset=True)

    samps = _sample_count(scene)
    _assert(int(samps.min()) == 1 and int(samps.max()) == 1,
            "sample count = 1 after one call",
            f"min={samps.min()}, max={samps.max()}")


def test_rt_accum_nonzero_after_sample():
    """rt_accum must contain at least some non-zero values after one sample."""
    print("\n[test_rt_accum_nonzero_after_sample]")
    sphere = Sphere(radius=4.0, center=[0, 0, 0], **_mat(color=(0.8, 0.4, 0.1)))
    scene  = _make_scene([sphere])
    _run_samples(scene, n=1, reset=True)

    accum      = _rt_accum(scene)
    n_nonzero  = int(np.sum(accum > 0.0))
    _assert(n_nonzero > 0,
            "rt_accum has non-zero values after one sample",
            f"all zero ({accum.shape[0]*accum.shape[1]} pixels)")


def test_rt_tonemap_range():
    """pixels_accum must be in [0, 1] after _rt_tonemap()."""
    print("\n[test_rt_tonemap_range]")
    # Use an emissive object to stress-test HDR clamping
    sphere = Sphere(radius=4.0, center=[0, 0, 0],
                    **_mat(emissivity=100.0, radiance=(1.0, 1.0, 1.0)))
    scene  = _make_scene([sphere])
    pixels = _run_samples(scene, n=3, reset=True)

    n_over  = int(np.sum(pixels > 1.0 + 1e-4))
    n_under = int(np.sum(pixels < 0.0 - 1e-4))
    _assert(n_over  == 0, "no pixels above 1.0 after tonemap",
            f"{n_over} violations")
    _assert(n_under == 0, "no pixels below 0.0 after tonemap",
            f"{n_under} violations")


def test_rt_tonemap_no_nan_inf():
    """_rt_tonemap() must never produce NaN or Inf."""
    print("\n[test_rt_tonemap_no_nan_inf]")
    sphere = Sphere(radius=4.0, center=[0, 0, 0], **_mat())
    scene  = _make_scene([sphere])
    pixels = _run_samples(scene, n=5, reset=True)

    n_bad = int(np.sum(~np.isfinite(pixels)))
    _assert(n_bad == 0, "no NaN/Inf in tonemapped pixels",
            f"found {n_bad} bad values")


def test_rt_multiple_samples_accumulate():
    """After N calls, every pixel should have sample_count = N."""
    print("\n[test_rt_multiple_samples_accumulate]")
    N = 7
    sphere = Sphere(radius=4.0, center=[0, 0, 0], **_mat())
    scene  = _make_scene([sphere])
    _run_samples(scene, n=N, reset=True)

    samps = _sample_count(scene)
    _assert(int(samps.min()) == N and int(samps.max()) == N,
            f"sample count = {N} after {N} calls",
            f"min={samps.min()}, max={samps.max()}")


def test_rt_clear_resets_between_renders():
    """_rt_clear() between renders should give same result as fresh start."""
    print("\n[test_rt_clear_resets_between_renders]")
    sphere = Sphere(radius=4.0, center=[0, 0, 0], **_mat())
    scene  = _make_scene([sphere])

    # First render: 3 samples
    _run_samples(scene, n=3, reset=True)
    samps_after_3 = _sample_count(scene).copy()

    # Clear and re-run 3 samples
    _run_samples(scene, n=3, reset=True)
    samps_after_clear = _sample_count(scene).copy()

    _assert(np.array_equal(samps_after_3, samps_after_clear),
            "sample counts identical after clear+re-run",
            f"max diff = {int(np.max(np.abs(samps_after_3.astype(int) - samps_after_clear.astype(int))))}")


def test_set_render_mode_resets_frame_count():
    """set_render_mode(1) must reset _rt_frame_count to 0."""
    print("\n[test_set_render_mode_resets_frame_count]")
    sphere = Sphere(radius=3.0, center=[0, 0, 0], **_mat())
    scene  = _make_scene([sphere])

    _run_samples(scene, n=5, reset=True)
    assert scene._rt_frame_count == 5, "pre-condition: frame count should be 5"

    scene.set_render_mode(1)
    _assert(scene._rt_frame_count == 0,
            "set_render_mode(1) resets _rt_frame_count to 0",
            f"got {scene._rt_frame_count}")


def test_rt_object_visible_after_convergence():
    """
    After enough samples the object should be visible — mean pixel value
    over hit pixels should exceed background mean by a meaningful margin.

    Uses a dedicated camera position rather than the module default CAM_POS
    (0,0,-25). All three "Dark" theme lights (directional pointing toward
    +x+y+z, and point lights on the +z / near-overhead side — see
    fluidform/assets/themes.py) graze or miss the hemisphere CAM_POS looks
    at entirely, so that view is lit only by ambient/skylight and is
    indistinguishable from (or even dimmer than) the background — verified
    by direct measurement, not renderer noise. This camera instead looks
    from roughly the lights' direction so the visible hemisphere gets real
    direct light (issue #46).
    """
    print("\n[test_rt_object_visible_after_convergence]")
    BG_C = [0.01, 0.01, 0.01]
    LIT_CAM_POS = (15.0, 20.0, 15.0)
    sphere = Sphere(radius=5.0, center=[0, 0, 0],
                    **_mat(color=(0.8, 0.5, 0.2), roughness=0.6))
    scene  = _make_scene([sphere], bg=BG_C)
    pixels = _run_samples(scene, n=20, cam_pos=LIT_CAM_POS, reset=True)

    vis    = scene.vis_id.to_numpy()
    hit    = vis >= 0
    miss   = vis <  0

    if hit.sum() == 0 or miss.sum() == 0:
        _assert(False, "object_visible: scene has no hit or no miss pixels")
        return

    hit_lum  = float(np.mean(pixels[hit]))
    miss_lum = float(np.mean(pixels[miss]))

    _assert(hit_lum > miss_lum + 0.05,
            "object pixels brighter than background after 20 samples",
            f"hit_lum={hit_lum:.4f}, miss_lum={miss_lum:.4f}")


def test_rt_background_pixels():
    """
    Miss pixels should tonemap close to the renderer's own predicted
    background (bg_color + sky gradient + skylight, ACES+gamma tonemapped —
    see _expected_miss_color), not the raw linear bg_color. Comparing
    against raw bg_color conflates the deliberate skylight/gradient design
    (get_background()) with gamma encoding (pow(x, 1/2.2) alone turns a
    linear ~0.06 into a displayed ~0.28), so it was failing even when the
    renderer was doing exactly what it's designed to do.
    """
    print("\n[test_rt_background_pixels]")
    BG_C = [0.02, 0.02, 0.04]
    cam_pos = (0, 0, -60)
    # Tiny sphere so most pixels are background
    sphere = Sphere(radius=0.5, center=[0, 0, 0], **_mat())
    scene  = _make_scene([sphere], bg=BG_C)
    pixels = _run_samples(scene, n=10, reset=True, cam_pos=cam_pos)

    vis  = scene.vis_id.to_numpy()
    miss = vis < 0
    if miss.sum() == 0:
        _assert(False, "background_pixels: no miss pixels")
        return

    expected = _expected_miss_color(scene, miss, cam_pos, CAM_TARGET)
    miss_col = pixels[miss].mean(axis=0)
    mae      = float(np.abs(miss_col - expected).mean())
    _assert(mae < 0.03,
            "miss pixels converge to the renderer's predicted background (MAE < 0.03)",
            f"MAE={mae:.4f}, got {miss_col}, expected {expected}")


def test_rt_aces_clamps_hdr():
    """
    A very bright emissive source (emissivity=1000) must be tonemapped ≤ 1.0.
    """
    print("\n[test_rt_aces_clamps_hdr]")
    sphere = Sphere(radius=4.0, center=[0, 0, 0],
                    **_mat(color=(1.0, 1.0, 1.0),
                           emissivity=1000.0,
                           radiance=(1.0, 1.0, 1.0)))
    scene  = _make_scene([sphere])
    pixels = _run_samples(scene, n=5, reset=True)

    max_val = float(pixels.max())
    _assert(max_val <= 1.0 + 1e-4,
            "ACES tonemap clamps extreme HDR to ≤ 1.0",
            f"max value = {max_val:.6f}")


def test_rt_convergence_reduces_variance():
    """
    Genuine Monte Carlo convergence check (issue #47).

    The original version of this test compared *spatial* variance (across
    pixels of a single frame) at 1 vs. 30 samples and expected it to shrink.
    That's wrong: spatial variance across a shaded sphere's surface is
    dominated by real signal (Lambertian falloff, specular highlights) that
    doesn't shrink with more samples — only the per-pixel *noise* does.
    With signal >> noise even at N=1, the two spatial-variance measurements
    were statistically indistinguishable, so the test failed independent of
    any renderer bug.

    This version instead re-renders a small fixed patch from scratch several
    times (each render draws fresh `ti.random()` noise — `_rt_clear` doesn't
    reset the RNG stream) and compares the *trial-to-trial* variance of the
    patch's mean linear radiance at low vs. high samples-per-render. That
    directly measures the Var(mean) ~ sigma^2/N shrinkage Monte Carlo
    predicts, independent of spatial signal variance. A small low-res scene
    keeps the O(trials * samples) cost down.
    """
    print("\n[test_rt_convergence_reduces_variance]")
    small_res = (24, 24)
    sphere = Sphere(radius=5.0, center=[0, 0, 0],
                    **_mat(color=(0.6, 0.6, 0.8), roughness=0.5))
    scene = _make_scene([sphere], res=small_res)

    cx, cy = small_res[0] // 2, small_res[1] // 2
    patch = (slice(cx - 2, cx + 3), slice(cy - 2, cy + 3))  # 5x5 centre patch

    def _trial_patch_mean(n: int) -> float:
        scene._rt_clear()
        scene._rt_frame_count = 0
        scene.sync_uniforms()
        cp = ti.Vector(list(CAM_POS))
        ct = ti.Vector(list(CAM_TARGET))
        for _ in range(n):
            scene.render_raytrace_sample(cp, ct, scene._rt_frame_count, 1, scene.rt_max_bounces)
            scene._rt_frame_count += 1
        accum  = scene.rt_accum.to_numpy()
        counts = np.maximum(scene.rt_sample_count.to_numpy(), 1)
        linear = accum / counts[..., None]
        return float(linear[patch].mean())

    N_TRIALS = 12
    means_1 = [_trial_patch_mean(1) for _ in range(N_TRIALS)]
    means_8 = [_trial_patch_mean(8) for _ in range(N_TRIALS)]

    var_1 = float(np.var(means_1))
    var_8 = float(np.var(means_8))

    _assert(var_8 < var_1,
            f"trial-to-trial MC variance of patch mean shrinks with more samples/render",
            f"var(N=1)={var_1:.6f}, var(N=8)={var_8:.6f} over {N_TRIALS} trials each")


def test_rt_diffuse_vs_metallic():
    """
    A highly metallic sphere and a diffuse sphere should produce different
    mean pixel colours (metallic reflects scene colour; diffuse modulates
    material colour by the BSDF).
    """
    print("\n[test_rt_diffuse_vs_metallic]")
    N = 15
    col = (0.8, 0.5, 0.1)

    diff_s = Sphere(radius=4.0, center=[0, 0, 0], **_mat(color=col, metallic=0.0, roughness=0.6))
    meta_s = Sphere(radius=4.0, center=[0, 0, 0], **_mat(color=col, metallic=1.0, roughness=0.05))

    scene_diff = _make_scene([diff_s])
    scene_meta = _make_scene([meta_s])

    pix_d = _run_samples(scene_diff, n=N, reset=True)
    pix_m = _run_samples(scene_meta, n=N, reset=True)

    vis_d = scene_diff.vis_id.to_numpy()
    vis_m = scene_meta.vis_id.to_numpy()

    if (vis_d >= 0).sum() == 0 or (vis_m >= 0).sum() == 0:
        _assert(False, "diffuse_vs_metallic: sphere not visible in one scene")
        return

    mean_d = pix_d[vis_d >= 0].mean(axis=0)
    mean_m = pix_m[vis_m >= 0].mean(axis=0)

    channel_diff = float(np.abs(mean_d - mean_m).mean())
    _assert(channel_diff > 0.01,
            f"diffuse and metallic spheres produce distinct pixel colours (Δ > 0.01)",
            f"mean_diff={mean_d}, mean_meta={mean_m}, Δ={channel_diff:.4f}")


def test_rt_glass_sphere_transmits_background():
    """
    A glass sphere (alpha < 1, low roughness) should transmit background light.
    Its mean pixel value should differ from both a fully opaque and a miss pixel.
    """
    print("\n[test_rt_glass_sphere_transmits_background]")
    BG_C = [0.6, 0.6, 0.6]   # bright background so transmission is detectable
    glass = Sphere(radius=4.0, center=[0, 0, 0],
                   **_mat(color=(0.9, 0.9, 1.0), alpha=0.1, ior=1.5, metallic=0.0))
    opaque = Sphere(radius=4.0, center=[0, 0, 0],
                    **_mat(color=(0.0, 0.0, 0.0), alpha=1.0))

    scene_glass  = _make_scene([glass],  bg=BG_C)
    scene_opaque = _make_scene([opaque], bg=BG_C)

    pix_g = _run_samples(scene_glass,  n=15, reset=True)
    pix_o = _run_samples(scene_opaque, n=15, reset=True)

    vis_g = scene_glass.vis_id.to_numpy()
    vis_o = scene_opaque.vis_id.to_numpy()
    hit_g = vis_g >= 0
    hit_o = vis_o >= 0

    if hit_g.sum() == 0 or hit_o.sum() == 0:
        _assert(False, "glass test: sphere not visible")
        return

    lum_glass  = float(np.mean(pix_g[hit_g]))
    lum_opaque = float(np.mean(pix_o[hit_o]))

    # The glass sphere should be noticeably brighter than the opaque black one
    # because it transmits the bright background.
    _assert(lum_glass > lum_opaque + 0.05,
            "glass sphere transmits more background than opaque black sphere",
            f"glass_lum={lum_glass:.4f}, opaque_lum={lum_opaque:.4f}")


# ── PNG exports ────────────────────────────────────────────────────────────────

def export_raytrace_pngs():
    """
    Export PNG snapshots showing the progressive refinement of the path tracer.
    Samples 1, 5, 20 are saved for each scenario so the noise-to-quality
    arc can be compared visually.
    """
    print("\n[export_raytrace_pngs]")

    # ── Scene 1: diffuse sphere (shows noise convergence clearly) ──────────────
    sphere = Sphere(radius=5.0, center=[0, 0, 0],
                    **_mat(color=(0.6, 0.4, 0.9), roughness=0.6))
    scene = _make_scene([sphere], theme="Dark")

    for n, tag in [(1, "001"), (5, "005"), (20, "020")]:
        pix = _run_samples(scene, n=n, reset=True)
        _save_png(pix, f"raytrace_diffuse_s{tag}.png")

    # ── Scene 2: metallic sphere ───────────────────────────────────────────────
    metal = Sphere(radius=5.0, center=[0, 0, 0],
                   **_mat(color=(0.9, 0.7, 0.2), metallic=1.0, roughness=0.05))
    scene_m = _make_scene([metal], theme="Dark")

    for n, tag in [(1, "001"), (5, "005"), (20, "020")]:
        pix = _run_samples(scene_m, n=n, reset=True)
        _save_png(pix, f"raytrace_metallic_s{tag}.png")

    # ── Scene 3: glass sphere on bright background ─────────────────────────────
    glass = Sphere(radius=5.0, center=[0, 0, 0],
                   **_mat(color=(0.9, 0.9, 1.0), alpha=0.1, ior=1.5, metallic=0.0))
    scene_g = _make_scene([glass], bg=[0.5, 0.5, 0.6], theme="Classic")

    for n, tag in [(1, "001"), (5, "005"), (20, "020")]:
        pix = _run_samples(scene_g, n=n, reset=True)
        _save_png(pix, f"raytrace_glass_s{tag}.png")

    # ── Scene 4: emissive sphere (self-lit; shows ACES HDR handling) ──────────
    emitter = Sphere(radius=4.0, center=[0, 0, 0],
                     **_mat(color=(1.0, 0.6, 0.1),
                            emissivity=5.0,
                            radiance=(1.0, 0.7, 0.3)))
    scene_e = _make_scene([emitter], bg=[0.02, 0.02, 0.02], theme="Dark")

    for n, tag in [(1, "001"), (5, "005"), (20, "020")]:
        pix = _run_samples(scene_e, n=n, reset=True)
        _save_png(pix, f"raytrace_emissive_s{tag}.png")

    # ── Scene 5: multi-object scene (3 spheres) ────────────────────────────────
    objects = [
        Sphere(radius=3.0, center=[-7, 0, 0],
               **_mat(color=(0.9, 0.2, 0.2), roughness=0.5)),
        Sphere(radius=3.0, center=[ 0, 0, 0],
               **_mat(color=(0.8, 0.8, 0.1), metallic=0.8, roughness=0.1)),
        Sphere(radius=3.0, center=[ 7, 0, 0],
               **_mat(color=(0.2, 0.5, 0.9), alpha=0.15, ior=1.5)),
    ]
    scene_multi = _make_scene(objects, theme="Dark")

    for n, tag in [(1, "001"), (5, "005"), (20, "020")]:
        pix = _run_samples(scene_multi, n=n, reset=True)
        _save_png(pix, f"raytrace_multi_s{tag}.png")

    _assert(True, "all raytrace PNGs exported successfully")


# ── Main ───────────────────────────────────────────────────────────────────────

def main() -> int:
    print("=" * 62)
    print("test_raytrace_mode.py — Progressive ray trace correctness")
    print(f"Output directory: {OUT_DIR}")
    print("=" * 62)

    test_rt_clear_zeroes_buffers()
    test_rt_sample_increments_count()
    test_rt_accum_nonzero_after_sample()
    test_rt_tonemap_range()
    test_rt_tonemap_no_nan_inf()
    test_rt_multiple_samples_accumulate()
    test_rt_clear_resets_between_renders()
    test_set_render_mode_resets_frame_count()
    test_rt_object_visible_after_convergence()
    test_rt_background_pixels()
    test_rt_aces_clamps_hdr()
    test_rt_convergence_reduces_variance()
    test_rt_diffuse_vs_metallic()
    test_rt_glass_sphere_transmits_background()
    export_raytrace_pngs()

    print()
    print("─" * 62)
    n_fail = len(_failures)
    if n_fail == 0:
        print("Results: all tests passed")
    else:
        print(f"Results: {n_fail} failure(s)")
        for f in _failures:
            print(f"  • {f}")
    print("─" * 62)
    return 1 if n_fail > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
