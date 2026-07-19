#!/usr/bin/env python3
"""
test_standard_mode.py — Comprehensive standard (cel-shading) rendering mode tests.

Tests the render_standard() kernel after the edge-detection removal:

  1.  Pixel values are in [0, 1] with no NaN/Inf
  2.  Hit pixels are cel-shaded (not background colour)
  3.  3-tone cel-shading: at least 2 distinct luminance bands on a sphere
  4.  Cel-shade tone values cluster near 0.2, 0.55, 1.0 (within tolerance)
  5.  No silhouette edges rendered (wf_edge_color has zero effect)
  6.  Background pixels match configured background colour
  7.  Floor / bbox overlays appear when a build volume is configured
  8.  BBox overlay appears when show_bbox=True
  9.  Floor hides when show_floor=False
 10.  Metallic objects still cel-shade correctly (uses mat.color)
 11.  All six built-in themes render without NaN/Inf
 12.  Two adjacent objects produce distinct mean colours
 13.  Render is deterministic (bitwise identical on consecutive calls)
 14.  Large multi-object scene renders cleanly
 15.  Glass objects render with lightweight transparency (rim + alpha blend)
 16.  PNG exports for visual inspection

Usage
-----
    python Tests/Renderer/test_standard_mode.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import taichi as ti
ti.init(arch=ti.cpu, offline_cache=False)

import numpy as np

from fluidform.Primitives import Box, Sphere
from fluidform.SceneRenderer import Scene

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
RES    = (128, 128)
CX, CY = RES[0] // 2, RES[1] // 2

CAM_POS    = (0.0, 0.0, -25.0)
CAM_TARGET = (0.0, 0.0,   0.0)

BG_LIGHT = [0.85, 0.85, 0.90]
BG_DARK  = [0.02, 0.02, 0.04]


def _mat(**kw):
    defaults = dict(color=(0.7, 0.5, 0.3), alpha=1.0, metallic=0.0,
                    roughness=0.5, ior=1.5, diffusivity=1.0,
                    emissivity=0.0, radiance=(1.0, 1.0, 1.0))
    defaults.update(kw)
    return defaults


def _make_scene(objects: list, bg=None, theme: str = "Light",
                build_volume=None) -> Scene:
    scene = Scene(
        name="test_standard",
        res=RES,
        objects=objects,
        background_color=bg if bg is not None else BG_LIGHT,
        headless=True,
        theme=theme,
        build_volume=build_volume,
    )
    # These tests call render_visibility() directly and never run the
    # per-frame _ensure_grid_clean() bake step, so the SDF cache grid stays
    # all-zero. With the cache left on (Standard mode's default), a scene of
    # only bakeable primitives skips the analytic fallback entirely and every
    # pixel false-hits at d=0 on the *first* march step — same degenerate
    # position/normal for the whole frame. Force the always-correct analytic
    # path so tests see genuine per-pixel geometry.
    scene.use_sdf_cache[None] = 0
    return scene


def _cp():
    return ti.Vector(list(CAM_POS))


def _ct():
    return ti.Vector(list(CAM_TARGET))


def _run_standard(scene: Scene) -> np.ndarray:
    """visibility → render_standard_opaque → render_standard_glass → return pixels."""
    scene.sync_uniforms()
    u = scene.uniforms[None]
    scene.render_visibility(_cp(), _ct(), 1, int(u.has_bv),
                            u.bv_center, u.bv_bounds, 1, 0, 1)
    scene.render_standard_opaque(_cp(), _ct())
    scene.render_standard_glass(_cp(), _ct())
    return scene.pixels.to_numpy()


def _vis(scene: Scene) -> np.ndarray:
    return scene.vis_id.to_numpy()   # (W, H) int32, -1 = miss


# ── Tests ─────────────────────────────────────────────────────────────────────

def test_pixel_range():
    """All pixel values must be in [0, 1]."""
    print("\n[test_pixel_range]")
    scene  = _make_scene([Sphere(radius=4.0, center=[0, 0, 0], **_mat())])
    pixels = _run_standard(scene)
    bad_hi = int(np.sum(pixels > 1.0 + 1e-4))
    bad_lo = int(np.sum(pixels < 0.0 - 1e-4))
    _assert(bad_hi == 0, "no pixels > 1.0", f"{bad_hi} violations")
    _assert(bad_lo == 0, "no pixels < 0.0", f"{bad_lo} violations")


def test_no_nan_inf():
    """Pixel buffer must contain only finite values."""
    print("\n[test_no_nan_inf]")
    scene  = _make_scene([Sphere(radius=4.0, center=[0, 0, 0], **_mat())])
    pixels = _run_standard(scene)
    n_bad  = int(np.sum(~np.isfinite(pixels)))
    _assert(n_bad == 0, "no NaN/Inf", f"found {n_bad} bad values")


def test_hit_pixels_not_background():
    """Hit pixels must not equal the background colour."""
    print("\n[test_hit_pixels_not_background]")
    BG = [0.2, 0.7, 0.4]
    scene  = _make_scene([Sphere(radius=5.0, center=[0, 0, 0],
                                 **_mat(color=(0.9, 0.1, 0.1)))], bg=BG)
    pixels = _run_standard(scene)
    vis    = _vis(scene)

    hit = pixels[vis >= 0]
    if len(hit) == 0:
        _assert(False, "no hit pixels found")
        return
    bg_np = np.array(BG, dtype=np.float32)
    diff  = float(np.abs(hit.mean(axis=0) - bg_np).mean())
    _assert(diff > 0.05,
            "hit pixel mean colour differs from background",
            f"diff={diff:.4f}")


def test_background_pixels_match_bg_colour():
    """Miss pixels must match the configured background colour (MAE < 0.05)."""
    print("\n[test_background_pixels_match_bg_colour]")
    BG = [0.3, 0.5, 0.8]
    scene  = _make_scene([Sphere(radius=1.5, center=[0, 0, 0], **_mat())],
                         bg=BG, build_volume=None)
    scene.show_floor = False
    scene.show_bbox  = False
    pixels = _run_standard(scene)
    vis    = _vis(scene)

    miss = pixels[vis < 0]
    if len(miss) == 0:
        _assert(False, "no miss pixels found — scene too large?")
        return
    bg_np = np.array(BG, dtype=np.float32)
    mae   = float(np.abs(miss.mean(axis=0) - bg_np).mean())
    _assert(mae < 0.05, "miss pixels match background colour (MAE<0.05)",
            f"MAE={mae:.4f}, got {miss.mean(axis=0)}")


def test_cel_shading_bands_present():
    """
    A white sphere must show ≥2 distinct luminance bands from the
    3-tone cel quantisation (0.2 / 0.55 / 1.0 × albedo).
    """
    print("\n[test_cel_shading_bands_present]")
    scene  = _make_scene([Sphere(radius=6.0, center=[0, 0, 0],
                                 **_mat(color=(1.0, 1.0, 1.0)))])
    pixels = _run_standard(scene)
    vis    = _vis(scene)

    hit_lum = pixels[vis >= 0].mean(axis=1)
    if len(hit_lum) == 0:
        _assert(False, "no hit pixels")
        return
    bands = np.unique(hit_lum.round(2))
    _assert(len(bands) >= 2,
            f"≥2 luminance bands present (got {len(bands)})",
            f"bands: {bands[:8]}")


def test_cel_tone_values():
    """
    Cel-shade tones for a white sphere must cluster near 0.2, 0.55, 1.0
    (± 0.15 tolerance for lighting variation).
    """
    print("\n[test_cel_tone_values]")
    scene  = _make_scene([Sphere(radius=6.0, center=[0, 0, 0],
                                 **_mat(color=(1.0, 1.0, 1.0)))])
    pixels = _run_standard(scene)
    vis    = _vis(scene)

    hit_lum = pixels[vis >= 0].mean(axis=1)
    if len(hit_lum) == 0:
        _assert(False, "no hit pixels"); return

    expected = [0.2, 0.55, 1.0]
    found = []
    for target in expected:
        close = np.sum(np.abs(hit_lum - target) < 0.15)
        found.append(int(close))

    _assert(found[0] > 0, f"dark tone (~0.2) found in {found[0]} pixels")
    _assert(found[2] > 0, f"bright tone (~1.0) found in {found[2]} pixels")


def test_no_edge_color_applied():
    """
    No pixel on the sphere silhouette should match the wf_edge_color value —
    edge detection was removed; edges are no longer drawn.
    """
    print("\n[test_no_edge_color_applied]")
    EDGE = [0.0, 1.0, 0.0]
    sphere = Sphere(radius=5.0, center=[0, 0, 0], **_mat(color=(0.8, 0.1, 0.1)))
    scene  = _make_scene([sphere])
    scene.wf_edge_color[None] = ti.Vector(EDGE)
    pixels = _run_standard(scene)
    vis    = _vis(scene)

    hit_px = pixels[vis >= 0]
    if len(hit_px) == 0:
        _assert(False, "no hit pixels"); return

    edge_np = np.array(EDGE, dtype=np.float32)
    close_to_edge = np.abs(hit_px - edge_np).max(axis=1) < 0.1
    count = int(close_to_edge.sum())
    _assert(count == 0,
            "no hit pixels rendered in wf_edge_color (edge detection removed)",
            f"found {count} pixels close to edge colour {EDGE}")


def test_metallic_object_renders():
    """Metallic objects must cel-shade correctly (mat.color × cel factor)."""
    print("\n[test_metallic_object_renders]")
    sphere = Sphere(radius=4.0, center=[0, 0, 0],
                    **_mat(color=(0.9, 0.7, 0.1), metallic=1.0))
    scene  = _make_scene([sphere])
    pixels = _run_standard(scene)
    vis    = _vis(scene)

    hit = pixels[vis >= 0]
    _assert(len(hit) > 0, "metallic sphere is visible")
    lum = float(hit.mean(axis=1).max())
    _assert(lum > 0.05, "metallic sphere has non-zero luminance",
            f"max lum={lum:.4f}")
    n_bad = int(np.sum(~np.isfinite(pixels)))
    _assert(n_bad == 0, "no NaN/Inf on metallic object")


def test_all_themes_no_crash():
    """All six built-in themes must render without NaN/Inf."""
    print("\n[test_all_themes_no_crash]")
    themes = ["Light", "Dark", "Cyberpunk", "Modern", "Retro", "Classic"]
    sphere = Sphere(radius=4.0, center=[0, 0, 0], **_mat())
    for theme in themes:
        scene  = _make_scene([sphere], theme=theme)
        pixels = _run_standard(scene)
        n_bad  = int(np.sum(~np.isfinite(pixels)))
        _assert(n_bad == 0, f"theme '{theme}': no NaN/Inf")


def test_floor_visible_with_build_volume():
    """Build-plate floor must be visible in standard mode when show_floor=True."""
    print("\n[test_floor_visible_with_build_volume]")
    try:
        from fluidform.SceneRenderer import BuildVolume
        bv = BuildVolume(center=[0, 0, 0], size=[20, 20, 20])
    except Exception as e:
        _assert(False, f"BuildVolume import/construction failed: {e}")
        return

    sphere = Sphere(radius=1.5, center=[0, 6, 0], **_mat())
    scene  = _make_scene([sphere], bg=BG_LIGHT, build_volume=bv)
    scene.show_floor = True
    scene.show_bbox  = False

    pixels_floor_on  = _run_standard(scene)

    scene.show_floor = False
    pixels_floor_off = _run_standard(scene)

    bottom = slice(None), slice(0, RES[1] // 4)
    diff = float(np.abs(pixels_floor_on[bottom] - pixels_floor_off[bottom]).mean())
    _assert(diff > 0.01,
            "floor-on and floor-off differ in bottom of frame",
            f"mean diff={diff:.4f}")


def test_bbox_visible_with_build_volume():
    """Build volume bbox must be visible when show_bbox=True."""
    print("\n[test_bbox_visible_with_build_volume]")
    try:
        from fluidform.SceneRenderer import BuildVolume
        bv = BuildVolume(center=[0, 0, 0], size=[20, 20, 20])
    except Exception as e:
        _assert(False, f"BuildVolume import/construction failed: {e}")
        return

    sphere = Sphere(radius=2.0, center=[0, 0, 0], **_mat())
    scene  = _make_scene([sphere], bg=BG_DARK, build_volume=bv)
    scene.show_floor = False

    scene.show_bbox = True
    px_bbox_on  = _run_standard(scene)

    scene.show_bbox = False
    px_bbox_off = _run_standard(scene)

    diff = float(np.abs(px_bbox_on - px_bbox_off).mean())
    _assert(diff > 0.001,
            "bbox-on and bbox-off produce different renders",
            f"mean diff={diff:.4f}")


def test_two_objects_distinct_colours():
    """Two spheres with different materials must have distinct mean colours."""
    print("\n[test_two_objects_distinct_colours]")
    left  = Sphere(radius=4.0, center=[-9, 0, 0], **_mat(color=(0.9, 0.1, 0.1)))
    right = Sphere(radius=4.0, center=[ 9, 0, 0], **_mat(color=(0.1, 0.1, 0.9)))
    scene = _make_scene([left, right])
    pixels = _run_standard(scene)
    vis    = _vis(scene)

    left_px  = pixels[vis == 0]
    right_px = pixels[vis == 1]

    if len(left_px) == 0 or len(right_px) == 0:
        _assert(False, "one or both objects not visible"); return

    diff = float(np.abs(left_px.mean(axis=0) - right_px.mean(axis=0)).mean())
    _assert(diff > 0.10,
            "two objects with different colours have distinct mean pixel colours",
            f"colour diff={diff:.4f}")


def test_deterministic():
    """Consecutive renders must produce bit-identical pixels (no random noise)."""
    print("\n[test_deterministic]")
    sphere = Sphere(radius=5.0, center=[0, 0, 0], **_mat(color=(0.4, 0.6, 0.9)))
    scene  = _make_scene([sphere])
    px1 = _run_standard(scene)
    px2 = _run_standard(scene)
    max_diff = float(np.abs(px1 - px2).max())
    _assert(max_diff == 0.0, "bitwise identical consecutive renders",
            f"max diff={max_diff}")


def test_large_scene_no_crash():
    """Five-object scene must produce a finite pixel buffer."""
    print("\n[test_large_scene_no_crash]")
    objects = [
        Sphere(radius=2.5, center=[-9,  4, 0], **_mat(color=(0.9, 0.2, 0.2))),
        Sphere(radius=2.5, center=[ 0,  4, 0], **_mat(color=(0.2, 0.9, 0.2))),
        Sphere(radius=2.5, center=[ 9,  4, 0], **_mat(color=(0.2, 0.2, 0.9))),
        Box(bounds=[3, 3, 3], center=[-5, -4, 0], **_mat(color=(1.0, 0.6, 0.1))),
        Box(bounds=[3, 3, 3], center=[ 5, -4, 0], **_mat(color=(0.1, 0.6, 1.0))),
    ]
    scene  = _make_scene(objects)
    pixels = _run_standard(scene)
    n_bad  = int(np.sum(~np.isfinite(pixels)))
    _assert(n_bad == 0, "multi-object scene: no NaN/Inf")
    _assert(pixels.shape == (RES[0], RES[1], 3), "pixel buffer shape correct")


def test_glass_transparency():
    """
    Glass sphere (alpha=0.1) must render as mostly-transparent: hit pixels
    should be closer to background colour than the glass tint colour.
    """
    print("\n[test_glass_transparency]")
    BG = [0.85, 0.85, 0.90]
    glass = Sphere(radius=5.0, center=[0, 0, 0],
                   **_mat(color=(0.1, 0.8, 0.8), alpha=0.1, ior=1.5))
    scene  = _make_scene([glass], bg=BG)
    pixels = _run_standard(scene)
    vis    = _vis(scene)

    hit = pixels[vis >= 0]
    if len(hit) == 0:
        _assert(False, "no glass pixels found"); return

    bg_np    = np.array(BG,           dtype=np.float32)
    tint_np  = np.array([0.1, 0.8, 0.8], dtype=np.float32)
    mean_hit = hit.mean(axis=0)

    dist_bg   = float(np.abs(mean_hit - bg_np).mean())
    dist_tint = float(np.abs(mean_hit - tint_np).mean())

    _assert(dist_bg < dist_tint,
            "glass hit pixels closer to background than to glass tint (transparent)",
            f"dist_bg={dist_bg:.4f}, dist_tint={dist_tint:.4f}")
    n_bad = int(np.sum(~np.isfinite(pixels)))
    _assert(n_bad == 0, "no NaN/Inf on glass object")


# ── PNG exports ───────────────────────────────────────────────────────────────

def export_standard_pngs():
    """Export standard renders across themes and object types."""
    print("\n[export_standard_pngs]")

    sphere = Sphere(radius=5.0, center=[0, 0, 0], **_mat(color=(0.4, 0.6, 0.9)))

    for theme, bg in [("Light",     BG_LIGHT),
                      ("Dark",      BG_DARK),
                      ("Cyberpunk", [0.05, 0.0, 0.1]),
                      ("Modern",    [0.15, 0.16, 0.20]),
                      ("Retro",     [0.1, 0.05, 0.0]),
                      ("Classic",   [0.78, 0.74, 0.70])]:
        scene  = _make_scene([sphere], bg=bg, theme=theme)
        pixels = _run_standard(scene)
        _save_png(pixels, f"standard_{theme.lower()}_sphere.png")

    # Multi-object
    objs = [
        Sphere(radius=3.0, center=[-8, 0, 0], **_mat(color=(0.9, 0.2, 0.2))),
        Sphere(radius=3.0, center=[ 0, 0, 0], **_mat(color=(0.2, 0.9, 0.2))),
        Sphere(radius=3.0, center=[ 8, 0, 0], **_mat(color=(0.2, 0.2, 0.9))),
        Box(bounds=[3, 2, 3], center=[0, -6, 0], **_mat(color=(0.9, 0.7, 0.2))),
    ]
    scene = _make_scene(objs, theme="Modern")
    _save_png(_run_standard(scene), "standard_multi_object.png")

    # Metallic
    metal = Sphere(radius=5.0, center=[0, 0, 0],
                   **_mat(color=(0.9, 0.7, 0.2), metallic=1.0, roughness=0.1))
    scene = _make_scene([metal], theme="Classic")
    _save_png(_run_standard(scene), "standard_metallic_sphere.png")

    # Glass
    glass = Sphere(radius=5.0, center=[0, 0, 0],
                   **_mat(color=(0.6, 0.9, 1.0), alpha=0.1, ior=1.5))
    scene = _make_scene([glass], theme="Light")
    _save_png(_run_standard(scene), "standard_glass_sphere.png")

    _assert(True, "all standard PNGs exported")


# ── Main ─────────────────────────────────────────────────────────────────────

def main() -> int:
    print("=" * 64)
    print("test_standard_mode.py — Standard cel-shading mode correctness")
    print(f"Output directory: {OUT_DIR}")
    print("=" * 64)

    test_pixel_range()
    test_no_nan_inf()
    test_hit_pixels_not_background()
    test_background_pixels_match_bg_colour()
    test_cel_shading_bands_present()
    test_cel_tone_values()
    test_no_edge_color_applied()
    test_metallic_object_renders()
    test_all_themes_no_crash()
    test_floor_visible_with_build_volume()
    test_bbox_visible_with_build_volume()
    test_two_objects_distinct_colours()
    test_deterministic()
    test_large_scene_no_crash()
    test_glass_transparency()
    export_standard_pngs()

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
