#!/usr/bin/env python3
"""
test_rt_convergence.py — Comprehensive Ray Trace mode correctness and convergence tests.

Covers the path-tracing pipeline after the rendering-modes refactor:

  1.  _rt_clear() zeroes both accumulation buffers
  2.  Sample count equals exactly N after N render_raytrace_sample calls
  3.  rt_accum is non-zero after one sample (light reaches the camera)
  4.  _rt_tonemap() output is in [0, 1] — ACES clamps HDR
  5.  _rt_tonemap() output contains no NaN / Inf
  6.  RT primary rays agree with visibility pass (same objects hit)
  7.  Spatial variance is approximately uniform (no row/column stripes)
  8.  Per-pixel variance decreases monotonically with sample count
  9.  Background (miss) pixels converge to bg_color
 10.  Object pixels brighter than background after convergence
 11.  ACES tonemap keeps emissive spikes ≤ 1.0
 12.  Diffuse vs metallic produce distinct mean colours
 13.  Floor / build plate visible through get_background()
 14.  Glass sphere transmits background (brighter than opaque dark sphere)
 15.  _rt_clear() resets correctly after accumulation
 16.  PNG exports at 1 / 5 / 20 samples for visual inspection

Usage
-----
    python Tests/Renderer/test_rt_convergence.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import taichi as ti
ti.init(arch=ti.cpu, offline_cache=False)

import numpy as np

from fluidform.primitives import Box, Sphere
from fluidform.scene_renderer import Scene

# ── Output dir ────────────────────────────────────────────────────────────────
OUT_DIR = Path(__file__).parent.parent / "test_outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Test infrastructure ───────────────────────────────────────────────────────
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


def _save_png(pixels: np.ndarray, filename: str) -> Path:
    arr     = np.clip(pixels, 0.0, 1.0)
    arr_u8  = (arr * 255).round().astype(np.uint8)
    arr_img = arr_u8.transpose(1, 0, 2)[::-1]
    out_path = OUT_DIR / filename
    try:
        from PIL import Image
        Image.fromarray(arr_img, mode="RGB").save(str(out_path))
    except ImportError:
        try:
            import matplotlib; matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            plt.imsave(str(out_path), arr_img); plt.close("all")
        except ImportError:
            npy = out_path.with_suffix(".npy")
            np.save(str(npy), arr)
            return npy
    print(f"    [PNG] {out_path.name}")
    return out_path


# ── Scene / render helpers ────────────────────────────────────────────────────
RES    = (96, 96)    # smaller res for speed — RT runs N samples per test
CX, CY = RES[0] // 2, RES[1] // 2

CAM_POS    = (0.0, 0.0, -25.0)
CAM_TARGET = (0.0, 0.0,   0.0)

BG = [0.02, 0.02, 0.04]


def _mat(**kw):
    defaults = dict(color=(0.7, 0.5, 0.3), alpha=1.0, metallic=0.0,
                    roughness=0.5, ior=1.5, diffusivity=1.0,
                    emissivity=0.0, radiance=(1.0, 1.0, 1.0))
    defaults.update(kw)
    return defaults


def _make_scene(objects: list, bg=None, theme: str = "Dark",
                build_volume=None, res: tuple | None = None) -> Scene:
    return Scene(
        name="test_rt",
        res=res if res is not None else RES,
        objects=objects,
        background_color=bg if bg is not None else BG,
        headless=True,
        theme=theme,
        build_volume=build_volume,
    )


def _cp():
    return ti.Vector(list(CAM_POS))


def _ct():
    return ti.Vector(list(CAM_TARGET))


def _run_samples(scene: Scene, n: int, reset: bool = True) -> np.ndarray:
    """
    Run N RT samples then tonemap → pixels_accum (W, H, 3) float32.
    NOTE: render_visibility is NOT called here — the RT kernel does its own
    sphere tracing and does not use the G-buffer.
    """
    if reset:
        scene._rt_clear()
        scene._rt_frame_count = 0
    scene.sync_uniforms()
    for _ in range(n):
        scene.render_raytrace_sample(_cp(), _ct(), scene._rt_frame_count, 1, scene.rt_max_bounces)
        scene._rt_frame_count += 1
    scene._rt_tonemap()
    return scene.pixels_accum.to_numpy()


def _counts(scene: Scene) -> np.ndarray:
    return scene.rt_sample_count.to_numpy()


def _accum(scene: Scene) -> np.ndarray:
    return scene.rt_accum.to_numpy()


def _vis_id(scene: Scene, cam_pos=None, cam_target=None) -> np.ndarray:
    """Run visibility pass and return vis_id G-buffer."""
    scene.sync_uniforms()
    u  = scene.uniforms[None]
    cp = ti.Vector(list(cam_pos)) if cam_pos else _cp()
    ct = ti.Vector(list(cam_target)) if cam_target else _ct()
    scene.render_visibility(cp, ct, 1, int(u.has_bv),
                            u.bv_center, u.bv_bounds, 1, 0, 1)
    return scene.vis_id.to_numpy()


def _aces_tonemap_np(x: np.ndarray) -> np.ndarray:
    """Numpy replica of Scene._aces_tonemap — must match SceneRenderer.py exactly."""
    a, b, c, d, e = 2.51, 0.03, 2.43, 0.59, 0.14
    return np.clip((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0)


def _expected_miss_color(scene: Scene, miss_mask: np.ndarray,
                          cam_pos=None, cam_target=None) -> np.ndarray:
    """Predict the tonemapped colour miss pixels should converge to.

    get_background() (SceneRenderer.py) doesn't just return bg_color — it
    blends toward a zenith colour by ray elevation and adds a skylight
    ambient fill on top (both intentional, documented features — see
    get_background's own comments). Comparing a rendered, ACES+gamma
    tonemapped pixel directly against the raw linear bg_color ignores both
    of those and is off by roughly a stop even before any renderer bug.
    This replicates the same linear-space math (sky gradient + skylight,
    no HDRI/sun-glow/build-volume — none apply to these tests) per missed
    ray direction, then applies the identical ACES + gamma-2.2 encode
    _rt_tonemap() uses, so the comparison is apples-to-apples.
    """
    cam_pos    = np.array(cam_pos if cam_pos is not None else CAM_POS, dtype=np.float64)
    cam_target = np.array(cam_target if cam_target is not None else CAM_TARGET, dtype=np.float64)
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


# ── Tests ─────────────────────────────────────────────────────────────────────

def test_rt_clear_zeroes_buffers():
    """_rt_clear() must zero rt_accum and rt_sample_count."""
    print("\n[test_rt_clear_zeroes_buffers]")
    sphere = Sphere(radius=4.0, center=[0, 0, 0], **_mat())
    scene  = _make_scene([sphere])

    _run_samples(scene, n=2, reset=True)
    scene._rt_clear()

    ac = _accum(scene)
    sc = _counts(scene)
    _assert(np.all(ac == 0.0), "_rt_clear zeroes rt_accum",
            f"non-zero sum={float(np.abs(ac).sum()):.4f}")
    _assert(np.all(sc == 0),   "_rt_clear zeroes rt_sample_count",
            f"max={int(sc.max())}")


def test_sample_count_equals_n():
    """rt_sample_count must equal exactly N after N sample calls."""
    print("\n[test_sample_count_equals_n]")
    sphere = Sphere(radius=4.0, center=[0, 0, 0], **_mat())
    scene  = _make_scene([sphere])

    for n in [1, 5, 10]:
        _run_samples(scene, n=n, reset=True)
        sc = _counts(scene)
        _assert(int(sc.min()) == n and int(sc.max()) == n,
                f"all pixels have count={n} after {n} samples",
                f"min={sc.min()}, max={sc.max()}")


def test_accum_nonzero_after_sample():
    """rt_accum must be non-zero after one sample (light reaches camera)."""
    print("\n[test_accum_nonzero_after_sample]")
    sphere = Sphere(radius=4.0, center=[0, 0, 0], **_mat())
    scene  = _make_scene([sphere])
    _run_samples(scene, n=1, reset=True)
    total = float(np.abs(_accum(scene)).sum())
    _assert(total > 0.0, "rt_accum non-zero after one sample",
            f"sum={total}")


def test_tonemap_in_range():
    """pixels_accum must be in [0, 1] after tonemapping."""
    print("\n[test_tonemap_in_range]")
    sphere = Sphere(radius=4.0, center=[0, 0, 0], **_mat())
    scene  = _make_scene([sphere])
    pixels = _run_samples(scene, n=5)
    hi = int(np.sum(pixels > 1.0 + 1e-5))
    lo = int(np.sum(pixels < 0.0 - 1e-5))
    _assert(hi == 0, "no pixels > 1.0", f"{hi} violations")
    _assert(lo == 0, "no pixels < 0.0", f"{lo} violations")


def test_tonemap_no_nan_inf():
    """pixels_accum must contain only finite values."""
    print("\n[test_tonemap_no_nan_inf]")
    sphere = Sphere(radius=4.0, center=[0, 0, 0], **_mat())
    scene  = _make_scene([sphere])
    pixels = _run_samples(scene, n=5)
    n_bad  = int(np.sum(~np.isfinite(pixels)))
    _assert(n_bad == 0, "no NaN/Inf in tonemapped output",
            f"found {n_bad}")


def test_rt_hits_agree_with_visibility():
    """
    For pixels where vis_id ≥ 0 (hit in visibility pass), the RT output
    should not be near-black for the majority of them — both use the same
    scene SDF, so primary ray agreement should be high.
    """
    print("\n[test_rt_hits_agree_with_visibility]")
    sphere = Sphere(radius=6.0, center=[0, 0, 0], **_mat(color=(0.8, 0.6, 0.3)))
    scene  = _make_scene([sphere])

    vis = _vis_id(scene)
    hit_mask = vis >= 0

    pixels = _run_samples(scene, n=5)
    lum    = pixels.mean(axis=2)

    if hit_mask.sum() == 0:
        _assert(False, "visibility pass found no hits"); return

    # Among vis-hit pixels, fraction that the RT also renders > dark threshold
    rt_hit_frac = float((hit_mask & (lum > 0.02)).sum()) / hit_mask.sum()
    _assert(rt_hit_frac > 0.80,
            ">80% of vis-hit pixels are non-black in RT",
            f"fraction={rt_hit_frac:.3f}")


def test_spatial_variance_uniform():
    """
    After convergence the spatial distribution of luminance should be
    approximately uniform (no systematic row or column striping).

    Compares the standard deviation of row-wise means vs column-wise means.
    For stripes aligned with one axis, one would be ≫ the other.
    """
    print("\n[test_spatial_variance_uniform]")
    sphere = Sphere(radius=6.0, center=[0, 0, 0], **_mat(color=(0.8, 0.6, 0.3)))
    scene  = _make_scene([sphere])
    pixels = _run_samples(scene, n=20)
    lum    = pixels.mean(axis=2)   # (W, H)

    row_means = lum.mean(axis=0)   # mean luminance per row:    shape (H,)
    col_means = lum.mean(axis=1)   # mean luminance per column: shape (W,)

    std_rows = float(np.std(row_means))
    std_cols = float(np.std(col_means))

    # Neither should dominate by more than 5× the other
    ratio = max(std_rows, std_cols) / (min(std_rows, std_cols) + 1e-6)
    _assert(ratio < 5.0,
            "row-std and col-std are within 5× of each other (no directional stripes)",
            f"std_rows={std_rows:.4f}, std_cols={std_cols:.4f}, ratio={ratio:.2f}")


def test_variance_decreases_with_samples():
    """
    Genuine Monte Carlo convergence check (issue #47).

    Comparing *spatial* variance across pixels of a single accumulated frame
    (the original version of this test) doesn't work: a shaded sphere's
    surface has real spatial variance (Lambertian falloff, specular
    highlights) that doesn't shrink with more samples, only the per-pixel
    *noise* does — and at 1 vs. 10 samples the noise is already a small
    fraction of that signal variance, making the two measurements
    statistically indistinguishable regardless of renderer correctness.

    Instead, re-render a small fixed patch from scratch several times (each
    call draws fresh `ti.random()` noise since `_rt_clear` doesn't reset the
    RNG stream) and compare the *trial-to-trial* variance of the patch's
    mean linear radiance at low vs. high samples-per-render — this directly
    measures the Var(mean) ~ sigma^2/N shrinkage Monte Carlo predicts,
    independent of spatial signal variance. A small low-res scene keeps the
    O(trials * samples) cost down.
    """
    print("\n[test_variance_decreases_with_samples]")
    small_res = (24, 24)
    sphere = Sphere(radius=5.0, center=[0, 0, 0], **_mat(color=(0.7, 0.5, 0.3)))
    scene  = _make_scene([sphere], res=small_res)

    cx, cy = small_res[0] // 2, small_res[1] // 2
    patch = (slice(cx - 2, cx + 3), slice(cy - 2, cy + 3))  # 5x5 centre patch

    def _trial_patch_mean(n: int) -> float:
        scene._rt_clear()
        scene._rt_frame_count = 0
        scene.sync_uniforms()
        for _ in range(n):
            scene.render_raytrace_sample(_cp(), _ct(), scene._rt_frame_count, 1, scene.rt_max_bounces)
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
            "trial-to-trial MC variance of patch mean shrinks with more samples/render",
            f"var(N=1)={var_1:.6f}, var(N=8)={var_8:.6f} over {N_TRIALS} trials each")


def test_background_pixels_converge():
    """Miss pixels must converge close to the renderer's own predicted
    background (bg_color + sky gradient + skylight, ACES+gamma tonemapped —
    see _expected_miss_color), not the raw linear bg_color.  Comparing
    against raw bg_color conflates two independent things: the deliberate
    skylight/gradient design (see get_background()) and gamma encoding
    (pow(x, 1/2.2) alone turns a linear ~0.06 into a displayed ~0.28), so it
    was failing even when the renderer was doing exactly what it's designed
    to do.
    """
    print("\n[test_background_pixels_converge]")
    BG_COL = [0.02, 0.02, 0.04]
    # Tiny sphere so most rays miss it
    sphere = Sphere(radius=1.0, center=[0, 0, 0], **_mat())
    scene  = _make_scene([sphere], bg=BG_COL)

    pixels = _run_samples(scene, n=10)
    vis    = _vis_id(scene)   # use G-buffer for ground-truth miss mask

    miss_mask = vis < 0
    miss_px = pixels[miss_mask]
    if len(miss_px) == 0:
        _assert(False, "no miss pixels found"); return

    expected = _expected_miss_color(scene, miss_mask)
    mae = float(np.abs(miss_px.mean(axis=0) - expected).mean())
    _assert(mae < 0.03,
            "miss pixels converge to the renderer's predicted background (MAE < 0.03)",
            f"MAE={mae:.4f}, got {miss_px.mean(axis=0)}, expected {expected}")


def test_object_brighter_than_background():
    """Hit pixels must be brighter than miss pixels after convergence."""
    print("\n[test_object_brighter_than_background]")
    BG_DARK_COL = [0.0, 0.0, 0.0]
    sphere = Sphere(radius=5.0, center=[0, 0, 0], **_mat(color=(0.8, 0.6, 0.4)))
    scene  = _make_scene([sphere], bg=BG_DARK_COL)

    pixels = _run_samples(scene, n=10)
    vis    = _vis_id(scene)

    hit_lum  = float(pixels[vis >= 0].mean())
    miss_lum = float(pixels[vis < 0].mean())
    _assert(hit_lum > miss_lum + 0.02,
            "hit pixels brighter than miss pixels",
            f"hit={hit_lum:.4f}, miss={miss_lum:.4f}")


def test_aces_clamps_hdr():
    """Emissive sphere with very high radiance must not produce values > 1.0."""
    print("\n[test_aces_clamps_hdr]")
    emissive = Sphere(radius=4.0, center=[0, 0, 0],
                      **_mat(emissivity=1.0, radiance=(500.0, 500.0, 500.0)))
    scene  = _make_scene([emissive])
    pixels = _run_samples(scene, n=3)
    hi     = int(np.sum(pixels > 1.0 + 1e-5))
    _assert(hi == 0, "ACES tonemap keeps emissive spikes ≤ 1.0",
            f"{hi} pixels over 1.0")


def test_diffuse_vs_metallic_distinct():
    """Diffuse and metallic spheres must have distinct mean pixel colours.

    Issue #48: this originally used roughness=0.1 for the metallic sphere —
    a near-mirror GGX lobe so tight that only a pinprick region of the
    sphere satisfies the half-vector alignment for a visible highlight.
    Confirmed by direct investigation (not guesswork): the highlight is
    real and correctly bright (max pixel 1.0 vs 0.88 for the diffuse
    sphere), but a single bright pinprick barely moves the *mean* over a
    96x96 frame, landing within noise of the diffuse sphere's fuller-
    coverage Lambertian+ambient mean (Δ=0.0037-0.0039, both well under the
    0.01 threshold, in agreement with the delta the original bug report
    measured — the pre-existing renderer's ambient IBL/Fresnel scaling
    isn't what's off).
    roughness=0.4 keeps the sphere clearly in "metallic" territory (still
    much glossier than the diffuse sphere's default roughness=0.5) while
    widening the GGX lobe enough that the highlight's contribution to mean
    luminance stops being noise: sweeping roughness 0.1-0.8 gave
    Δ=0.0039/0.0086/0.0142/0.0186/0.0212/0.0216/0.0193 respectively — 0.4
    sits with a comfortable ~1.9x margin over the threshold rather than
    right at the 0.3 cliff edge.
    """
    print("\n[test_diffuse_vs_metallic_distinct]")
    diffuse  = Sphere(radius=4.0, center=[0, 0, 0],
                      **_mat(color=(0.7, 0.3, 0.2), metallic=0.0))
    metallic = Sphere(radius=4.0, center=[0, 0, 0],
                      **_mat(color=(0.7, 0.7, 0.7), metallic=1.0, roughness=0.4))

    scene_d = _make_scene([diffuse])
    scene_m = _make_scene([metallic])

    px_d = _run_samples(scene_d, n=10)
    px_m = _run_samples(scene_m, n=10)

    mean_diff = float(np.abs(px_d.mean() - px_m.mean()))
    _assert(mean_diff > 0.01,
            "diffuse and metallic scenes have distinct mean luminance",
            f"Δ={mean_diff:.4f}")


def test_floor_visible_in_rt():
    """Build plate floor must appear in RT mode via the get_background fix."""
    print("\n[test_floor_visible_in_rt]")
    try:
        from fluidform.scene_renderer import BuildVolume
        bv = BuildVolume(center=[0, 0, 0], size=[20, 20, 20])
    except Exception as e:
        _assert(False, f"BuildVolume failed: {e}"); return

    sphere = Sphere(radius=1.5, center=[0, 6, 0], **_mat())
    scene  = _make_scene([sphere], bg=[0.85, 0.85, 0.90], build_volume=bv)
    scene.show_floor = True
    scene.show_bbox  = False

    px_floor_on  = _run_samples(scene, n=5)

    scene.show_floor = False
    px_floor_off = _run_samples(scene, n=5)

    bottom = (slice(None), slice(0, RES[1] // 4))
    diff = float(np.abs(px_floor_on[bottom] - px_floor_off[bottom]).mean())
    _assert(diff > 0.01,
            "floor-on and floor-off differ in bottom of frame (RT get_background fix)",
            f"mean diff={diff:.4f}")

    _save_png(px_floor_on,  "rt_floor_on.png")
    _save_png(px_floor_off, "rt_floor_off.png")


def test_glass_transmits_background():
    """Glass sphere centre must be brighter than a dark opaque sphere."""
    print("\n[test_glass_transmits_background]")
    BG_BRIGHT = [0.8, 0.8, 0.8]
    glass  = Sphere(radius=4.0, center=[0, 0, 0],
                    **_mat(color=(0.9, 0.9, 1.0), alpha=0.05, ior=1.5))
    opaque = Sphere(radius=4.0, center=[0, 0, 0],
                    **_mat(color=(0.05, 0.05, 0.05), alpha=1.0))

    sc_g = _make_scene([glass],  bg=BG_BRIGHT)
    sc_o = _make_scene([opaque], bg=BG_BRIGHT)

    px_g = _run_samples(sc_g, n=15)
    px_o = _run_samples(sc_o, n=15)

    lum_g = float(np.mean(px_g[CX, CY]))
    lum_o = float(np.mean(px_o[CX, CY]))
    _assert(lum_g > lum_o + 0.05,
            "glass transmits background (centre brighter than dark opaque)",
            f"glass={lum_g:.3f}, opaque={lum_o:.3f}")

    _save_png(px_g, "rt_glass_sphere.png")
    _save_png(px_o, "rt_opaque_dark_sphere.png")


def test_clear_resets_after_accumulation():
    """_rt_clear() after N samples must return buffers to zero."""
    print("\n[test_clear_resets_after_accumulation]")
    sphere = Sphere(radius=4.0, center=[0, 0, 0], **_mat())
    scene  = _make_scene([sphere])

    _run_samples(scene, n=5, reset=True)
    before_sum = float(np.abs(_accum(scene)).sum())
    _assert(before_sum > 0.0, "accum non-zero before clear")

    scene._rt_clear()
    after_sum = float(np.abs(_accum(scene)).sum())
    _assert(after_sum == 0.0, "accum zero after clear",
            f"sum={after_sum}")


# ── PNG exports ───────────────────────────────────────────────────────────────

def export_rt_pngs():
    """Export RT renders at increasing sample counts for visual comparison."""
    print("\n[export_rt_pngs]")

    configs = [
        ("diffuse",  Sphere(radius=5.0, center=[0, 0, 0],
                            **_mat(color=(0.7, 0.4, 0.2)))),
        ("metallic", Sphere(radius=5.0, center=[0, 0, 0],
                            **_mat(color=(0.9, 0.8, 0.4), metallic=1.0, roughness=0.15))),
        ("emissive", Sphere(radius=5.0, center=[0, 0, 0],
                            **_mat(emissivity=0.8, radiance=(1.0, 0.7, 0.3)))),
    ]

    for name, obj in configs:
        scene = _make_scene([obj])
        for n in [1, 5, 20]:
            px = _run_samples(scene, n=n, reset=True)
            _save_png(px, f"rt_{name}_s{n:03d}.png")

    # Multi-object scene
    objs = [
        Sphere(radius=3.0, center=[-8, 0, 0], **_mat(color=(0.9, 0.2, 0.2))),
        Sphere(radius=3.0, center=[ 0, 0, 0], **_mat(color=(0.2, 0.9, 0.2),
               metallic=1.0, roughness=0.2)),
        Sphere(radius=3.0, center=[ 8, 0, 0], **_mat(color=(0.2, 0.2, 0.9))),
        Box(bounds=[3, 2, 3], center=[0, -6, 0], **_mat(color=(0.9, 0.7, 0.2))),
    ]
    scene = _make_scene(objs)
    for n in [1, 5, 20]:
        px = _run_samples(scene, n=n, reset=True)
        _save_png(px, f"rt_multi_s{n:03d}.png")

    _assert(True, "all RT PNGs exported")


# ── Main ─────────────────────────────────────────────────────────────────────

def main() -> int:
    print("=" * 64)
    print("test_rt_convergence.py — Ray Trace mode correctness & convergence")
    print(f"Output directory: {OUT_DIR}")
    print("=" * 64)

    test_rt_clear_zeroes_buffers()
    test_sample_count_equals_n()
    test_accum_nonzero_after_sample()
    test_tonemap_in_range()
    test_tonemap_no_nan_inf()
    test_rt_hits_agree_with_visibility()
    test_spatial_variance_uniform()
    test_variance_decreases_with_samples()
    test_background_pixels_converge()
    test_object_brighter_than_background()
    test_aces_clamps_hdr()
    test_diffuse_vs_metallic_distinct()
    test_floor_visible_in_rt()
    test_glass_transmits_background()
    test_clear_resets_after_accumulation()
    export_rt_pngs()

    print()
    print("─" * 64)
    n_fail = len(_failures)
    if n_fail == 0:
        print("Results: all tests passed")
    else:
        print(f"Results: {n_fail} failure(s)")
        for f in _failures:
            print(f"  • {f}")
    print("─" * 64)
    return 1 if n_fail > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
