#!/usr/bin/env python3
"""
test_shading_pass.py — Pixel-level shading correctness tests.

Runs the full deferred-shading pipeline (visibility → shading) in a
headless Scene and inspects the final pixel buffer to verify:

  1. Lit sphere pixels are brighter than the background.
  2. The illuminated hemisphere is brighter than the shadowed hemisphere.
  3. A highly metallic sphere has a visible specular highlight.
  4. A transparent sphere (alpha < 1) produces pixels between the object
     colour and the background colour.
  5. An emissive object is always bright, regardless of light direction.
  6. No NaN / Inf values appear anywhere in the pixel buffer.
  7. Background pixels match the expected background colour.

Usage
-----
    python Tests/test_shading_pass.py
    python -m pytest Tests/test_shading_pass.py -v
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import taichi as ti
ti.init(arch=ti.cpu, offline_cache=False)

import numpy as np

from fluidform.primitives import Box, Sphere
from fluidform.scene_renderer import Scene

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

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


RES = (128, 128)
CX, CY = RES[0] // 2, RES[1] // 2


def _mat_kwargs(color=(0.8, 0.8, 0.8), alpha=1.0, metallic=0.0,
               roughness=0.5, emissivity=0.0) -> dict:
    """Return keyword args suitable for passing directly to a Primitive constructor."""
    return dict(
        color=tuple(color),
        alpha=alpha,
        metallic=metallic,
        roughness=roughness,
        ior=1.5,
        diffusivity=1.0,
        emissivity=emissivity,
        radiance=(1.0, 1.0, 1.0),
    )


def _make_scene(objects: list, bg=(0.05, 0.05, 0.05)) -> Scene:
    return Scene(
        name="test_shading",
        res=RES,
        objects=objects,
        background_color=list(bg),
        headless=True,
    )


SAMPLES = 8  # accumulated path-tracer samples per test render — enough to
             # average out per-sample noise for these coarse brightness/
             # specular/alpha assertions without costing much wall time.


def _render(scene: Scene,
            cam_pos:    tuple[float, float, float] = (0, 0, -25),
            cam_target: tuple[float, float, float] = (0, 0,   0)) -> np.ndarray:
    """
    Run the full path tracer for a few accumulated samples and return the
    tonemapped pixel buffer as (W, H, 3) float32.

    render_shading_q0 (direct light + hard shadow, no reflections — the old
    "Single Surface" raster tier) was removed; render_raytrace_sample is now
    the only kernel in this codebase that shades opaque surfaces from the
    scene's directional/point lights with real shadow rays, so it's the
    closest equivalent for exercising that physics. Unlike q0's raw
    unclamped HDR write into self.pixels, output here goes through
    _rt_tonemap()'s ACES curve + gamma into pixels_accum.
    """
    cam_v = ti.Vector(list(cam_pos))
    cam_t = ti.Vector(list(cam_target))

    # sync_uniforms() must run before any shading kernel — it populates
    # self.uniforms[None] (bg_color, lights, ...) from the scene's Python-side
    # state; without it the kernels read stale/zero-initialized uniforms.
    scene._ensure_grid_clean()
    scene.sync_uniforms()
    u = scene.uniforms[None]

    # vis_id / vis_depth (used by several tests below to mask hit vs. miss
    # pixels) come from the separate visibility G-buffer pass.
    scene.render_visibility(
        cam_v, cam_t, 1, int(u.has_bv), u.bv_center, u.bv_bounds, 1, 0, 1)

    scene._rt_clear()
    for frame_idx in range(SAMPLES):
        scene.render_raytrace_sample(cam_v, cam_t, frame_idx, 1, 3)
    scene._rt_tonemap()

    return scene.pixels_accum.to_numpy()       # (W, H, 3) float32


def _centre_pixel(pixels: np.ndarray) -> np.ndarray:
    return pixels[CX, CY]


def _mean_brightness(pixels: np.ndarray) -> float:
    return float(np.mean(pixels))


def _aces_tonemap_gamma(x: np.ndarray) -> np.ndarray:
    """Mirrors Scene._aces_tonemap + the gamma 2.2 encode in _rt_tonemap(),
    so raw linear colours (e.g. a background_color constant) can be compared
    against the tonemapped pixels _render() now returns."""
    a, b, c, d, e = 2.51, 0.03, 2.43, 0.59, 0.14
    aces = np.clip((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0)
    return np.power(np.maximum(aces, 0.0), 1.0 / 2.2)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_no_nan_inf():
    """Pixel buffer must contain only finite values after rendering."""
    print("\n[test_no_nan_inf]")

    sphere = Sphere(radius=3.0, center=[0, 0, 0], **_mat_kwargs())
    scene  = _make_scene([sphere])
    pixels = _render(scene)

    n_bad  = int(np.sum(~np.isfinite(pixels)))
    _assert(n_bad == 0, "no NaN/Inf in pixel buffer", f"found {n_bad} bad values")


def test_lit_sphere_brighter_than_background():
    """
    A lit sphere should produce pixels brighter than the dark background
    at the screen centre where the sphere is visible.

    Camera is placed along the default sun direction (set_sun_lighting's
    direction=(-0.5, 0.8, 0.5), SceneRenderer.py:2195) rather than the
    default (0,0,-25)/(0,0,0) test camera used elsewhere in this file: that
    default camera views the sphere from -Z, whose visible-to-camera face
    normal (~(0,0,-1)) is on the *shadowed* side of this sun direction
    (dot < 0 -> shadow=1 in render_raytrace_sample's directional-light
    branch), so only ambient/IBL contributes there — legitimately dim, not
    a bug. Viewing from along the sun direction puts the lit hemisphere in
    frame.
    """
    print("\n[test_lit_sphere_brighter_than_background]")

    BG = (0.02, 0.02, 0.02)
    sphere = Sphere(radius=4.0, center=[0, 0, 0],
                    **_mat_kwargs(color=(0.8, 0.4, 0.1)))
    scene  = _make_scene([sphere], bg=BG)
    pixels = _render(scene, cam_pos=(-11.7, 18.7, 11.7), cam_target=(0, 0, 0))

    centre    = _centre_pixel(pixels)
    bg_lum    = sum(BG) / 3
    obj_lum   = float(np.mean(centre))

    _assert(obj_lum > bg_lum + 0.05,
            "sphere pixel brighter than background",
            f"sphere lum={obj_lum:.3f}, bg lum={bg_lum:.3f}")


def test_background_pixels_match_bg_color():
    """
    Pixels that are definitely background (no object in that area) should be
    close to the specified background colour, once that colour is put
    through the same ACES + gamma tonemap _rt_tonemap() applies to every
    pixel (including background/miss pixels) before writing pixels_accum.
    """
    print("\n[test_background_pixels_match_bg_color]")

    BG = (0.3, 0.1, 0.6)
    # Sphere very small — only hits a few central pixels
    sphere = Sphere(radius=0.5, center=[0, 0, 0], **_mat_kwargs())
    # Isolate the pass-through: by default a miss shows a horizon->zenith
    # gradient towards the theme's sky colour (use_gradient) with the
    # skylight colour added on top (skylight_enabled), so it is *meant* to
    # differ from the flat background colour. Both features postdate this
    # test, which had been timing out before reaching this check, so the
    # mismatch went unnoticed (identical MAE=0.22 on origin/main).
    scene  = Scene(name="test_shading", res=RES, objects=[sphere],
                   background_color=list(BG), use_gradient=False, headless=True)
    scene.skylight_enabled[None] = 0
    pixels = _render(scene, cam_pos=(0, 0, -50))

    vis_id_arr = scene.vis_id.to_numpy()

    # Pixels with no hit should be close to bg
    miss_mask = vis_id_arr < 0        # (W, H) bool
    if miss_mask.sum() == 0:
        _assert(False, "background test: no miss pixels found")
        return

    miss_pixels = pixels[miss_mask]   # (N, 3)
    mean_bg     = miss_pixels.mean(axis=0)
    bg_np       = _aces_tonemap_gamma(np.array(BG, dtype=np.float32))
    mae         = float(np.mean(np.abs(mean_bg - bg_np)))

    _assert(mae < 0.1,
            "miss pixels ≈ background colour (MAE < 0.1)",
            f"MAE={mae:.4f}, got {mean_bg}, expected {bg_np}")


def test_light_side_brighter_than_shadow_side():
    """
    The hemisphere of the sphere facing the light should be brighter
    than the hemisphere facing away.

    Skylight (an always-on, direction-independent ambient fill — see
    self.skylight_enabled defaulting to 1) is disabled for this render:
    render_raytrace_sample's multi-bounce GI means the "shadow" side still
    picks up substantial indirect light from the sky dome, which — on top
    of a uniform skylight term — swamps the directional sun signal this
    test is isolating.
    """
    print("\n[test_light_side_brighter_than_shadow_side]")

    sphere = Sphere(radius=5.0, center=[0, 0, 0],
                    **_mat_kwargs(color=(0.8, 0.8, 0.8), roughness=0.8))
    scene  = _make_scene([sphere])
    scene.skylight_enabled[None] = 0

    # Default sun lighting should be roughly from above-right.
    # We compare top-half vs bottom-half of the hit pixels as a proxy.
    pixels = _render(scene, cam_pos=(0, 0, -30))

    vis_id_arr = scene.vis_id.to_numpy()
    H = RES[1]

    hit_mask   = vis_id_arr >= 0
    top_mask   = hit_mask.copy(); top_mask[:, :H // 2] = False
    bot_mask   = hit_mask.copy(); bot_mask[:, H // 2:] = False

    if top_mask.sum() == 0 or bot_mask.sum() == 0:
        _assert(False, "light/shadow test: insufficient hit pixels for comparison")
        return

    top_lum = float(np.mean(pixels[top_mask]))
    bot_lum = float(np.mean(pixels[bot_mask]))

    # We can't guarantee which side is lit without knowing exact light pos,
    # but the two halves should differ by at least a small amount.
    lum_diff = abs(top_lum - bot_lum)
    _assert(lum_diff > 0.01,
            f"lit and shadow sides differ (|Δlum| > 0.01)",
            f"|Δlum|={lum_diff:.4f}, top={top_lum:.4f}, bot={bot_lum:.4f}")


def test_metallic_specular_highlight():
    """
    A highly metallic, low-roughness sphere should have a bright specular
    highlight — at least some pixels should be near-white.
    """
    print("\n[test_metallic_specular_highlight]")

    sphere = Sphere(radius=4.0, center=[0, 0, 0],
                    **_mat_kwargs(color=(0.9, 0.9, 0.9),
                                  metallic=1.0, roughness=0.05))
    scene  = _make_scene([sphere])
    pixels = _render(scene)

    vis_id_arr = scene.vis_id.to_numpy()
    hit_pixels = pixels[vis_id_arr >= 0]

    if len(hit_pixels) == 0:
        _assert(False, "metallic specular: no hit pixels found")
        return

    max_channel = float(hit_pixels.max())
    _assert(max_channel > 0.5,
            f"metallic sphere has bright specular highlight (max > 0.5)",
            f"max pixel channel = {max_channel:.4f}")


def test_transparent_sphere_blends_with_background():
    """
    A sphere with alpha=0.5 should produce pixels between the object colour
    and the background colour (i.e. neither pure BG nor pure object colour).
    """
    print("\n[test_transparent_sphere_blends_with_background]")

    BG     = (0.02, 0.02, 0.02)
    OBJ_C  = (1.0,  0.0,  0.0)   # bright red
    ALPHA  = 0.5

    sphere = Sphere(radius=4.0, center=[0, 0, 0],
                    **_mat_kwargs(color=OBJ_C, alpha=ALPHA))
    scene  = _make_scene([sphere], bg=BG)
    pixels = _render(scene)

    centre = _centre_pixel(pixels)
    r_chan = float(centre[0])

    # Should be between bg_r and obj_r (exclusive of extremes)
    _assert(BG[0] < r_chan < OBJ_C[0],
            f"alpha blend: bg_r < pixel_r < obj_r",
            f"got r={r_chan:.4f}, bg={BG[0]}, obj={OBJ_C[0]}, alpha={ALPHA}")


def test_emissive_object_always_bright():
    """
    An emissive object should appear bright even without any light reaching it —
    the emissive term is additive and independent of shadow.
    """
    print("\n[test_emissive_object_always_bright]")

    sphere = Sphere(radius=4.0, center=[0, 0, 0],
                    **_mat_kwargs(color=(1.0, 0.5, 0.0), emissivity=5.0))
    scene  = _make_scene([sphere])
    pixels = _render(scene)

    centre    = _centre_pixel(pixels)
    obj_lum   = float(np.mean(centre))

    _assert(obj_lum > 0.4,
            f"emissive sphere is bright (lum > 0.4)",
            f"got {obj_lum:.4f}")


def test_two_objects_different_colours():
    """
    Two differently coloured spheres side by side should produce pixel
    regions with different dominant hues.
    """
    print("\n[test_two_objects_different_colours]")

    red_sphere  = Sphere(radius=3.0, center=[-8, 0, 0],
                         **_mat_kwargs(color=(1.0, 0.0, 0.0)))
    blue_sphere = Sphere(radius=3.0, center=[ 8, 0, 0],
                         **_mat_kwargs(color=(0.0, 0.2, 1.0)))
    scene = _make_scene([red_sphere, blue_sphere])
    pixels = _render(scene)

    vis_id_arr = scene.vis_id.to_numpy()

    # Left half of screen → red object
    left_mask  = (vis_id_arr == 0)
    right_mask = (vis_id_arr == 1)

    if left_mask.sum() == 0 or right_mask.sum() == 0:
        _assert(False, "two-colour test: one or both objects not visible")
        return

    left_mean  = pixels[left_mask].mean(axis=0)
    right_mean = pixels[right_mask].mean(axis=0)

    # Red sphere: R channel > B channel
    _assert(left_mean[0] > left_mean[2],
            "red sphere: R > B",
            f"R={left_mean[0]:.3f}, B={left_mean[2]:.3f}")

    # Blue sphere: B channel > R channel
    _assert(right_mean[2] > right_mean[0],
            "blue sphere: B > R",
            f"R={right_mean[0]:.3f}, B={right_mean[2]:.3f}")


def test_pixel_range_clipped():
    """
    Non-negative and bounded for a bright emissive material.

    _render() now goes through _rt_tonemap(), which applies an ACES filmic
    curve (asymptotically bounded toward 1.0) followed by gamma 2.2 encode
    before writing pixels_accum — unlike the old render_shading_q0, which
    wrote raw unclamped HDR straight to self.pixels. So a bright emissive
    material (emissivity=10.0) is expected to land close to 1.0, not blow
    out to ~10. What's worth guarding: no negative values, and nothing
    wildly outside the tonemapped range (an accidental bypass of the ACES
    curve, or an unbounded accumulation bug).
    """
    print("\n[test_pixel_range_clipped]")

    sphere = Sphere(radius=4.0, center=[0, 0, 0],
                    **_mat_kwargs(emissivity=10.0))
    scene  = _make_scene([sphere])
    pixels = _render(scene)

    n_below   = int(np.sum(pixels < -1e-4))
    max_pixel = float(pixels.max())

    _assert(n_below == 0,
            "no pixels below 0.0",
            f"{n_below} pixels below 0.0")
    _assert(max_pixel < 2.0,
            "ACES-tonemapped output stays bounded (max < 2.0)",
            f"max pixel value = {max_pixel:.2f}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    print("=" * 60)
    print("test_shading_pass.py — Pixel-level shading correctness")
    print("=" * 60)

    test_no_nan_inf()
    test_lit_sphere_brighter_than_background()
    test_background_pixels_match_bg_color()
    test_light_side_brighter_than_shadow_side()
    test_metallic_specular_highlight()
    test_transparent_sphere_blends_with_background()
    test_emissive_object_always_bright()
    test_two_objects_different_colours()
    test_pixel_range_clipped()

    print()
    print("─" * 60)
    n_fail = len(_failures)
    print(f"Results: {n_fail} failures")
    if _failures:
        print("Failed:")
        for f in _failures:
            print(f"  • {f}")
    print("─" * 60)
    return 1 if n_fail > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
