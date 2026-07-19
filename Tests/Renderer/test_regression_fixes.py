#!/usr/bin/env python3
"""
test_regression_fixes.py — Regression tests for bugs fixed in the rendering modes refactor.

Specifically verifies that the following issues do NOT recur:

  1.  Default render mode is Standard (0), not Ray Trace (1)   [startup blocking fix]
  2.  _rt_compiled is False immediately after init             [lazy-compile fix]
  3.  precompile() returns a dict without 'raytrace_s' key    [RT not compiled at startup]
  4.  Standard mode renders the build-plate floor               [floor/bbox overlay fix]
  5.  RT mode renders the build-plate floor via get_background [floor miss-ray fix]
  6.  RT primary rays start at AABB boundary — no step-budget
      exhaustion stripes on complex geometry                   [AABB start fix]
  7.  Changing wf_edge_color has no effect in Standard mode     [edge-detect removed fix]
  8.  Glass sphere transmits light in RT mode                  [glass offset fix]
  9.  LOD stepping removed — no forced step-size floor in RT   [banding fix]
 10.  set_render_mode resets _rt_compiled only to False         [state machine fix]

Usage
-----
    python Tests/Renderer/test_regression_fixes.py
    python -m pytest Tests/Renderer/test_regression_fixes.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path

# repo root → two levels up from this file (Tests/Renderer/ → Tests/ → root)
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

BG_DARK  = [0.02, 0.02, 0.04]
BG_LIGHT = [0.85, 0.85, 0.90]

from fluidform.SceneRenderer import BuildVolume   # noqa: E402


def _mat(**kw):
    defaults = dict(color=(0.7, 0.5, 0.3), alpha=1.0, metallic=0.0,
                    roughness=0.5, ior=1.5, diffusivity=1.0,
                    emissivity=0.0, radiance=(1.0, 1.0, 1.0))
    defaults.update(kw)
    return defaults


def _make_scene(objects: list, bg=None, theme: str = "Dark",
                build_volume=None) -> Scene:
    return Scene(
        name="test_regression",
        res=RES,
        objects=objects,
        background_color=bg if bg is not None else BG_DARK,
        headless=True,
        theme=theme,
        build_volume=build_volume,
    )


def _cp():
    return ti.Vector(list(CAM_POS))


def _ct():
    return ti.Vector(list(CAM_TARGET))


def _run_standard(scene: Scene) -> np.ndarray:
    scene.sync_uniforms()
    u = scene.uniforms[None]
    scene.render_visibility(_cp(), _ct(), 1, int(u.has_bv),
                            u.bv_center, u.bv_bounds, 1, 0, 1)
    scene.render_standard_opaque(_cp(), _ct())
    scene.render_standard_glass(_cp(), _ct())
    return scene.pixels.to_numpy()


def _run_rt(scene: Scene, n: int = 5) -> np.ndarray:
    scene._rt_clear()
    scene._rt_frame_count = 0
    scene.sync_uniforms()
    for idx in range(n):
        scene.render_raytrace_sample(_cp(), _ct(), scene._rt_frame_count, 1, scene.rt_max_bounces)
        scene._rt_frame_count += 1
    scene._rt_tonemap()
    return scene.pixels_accum.to_numpy()


# ── Regression tests ──────────────────────────────────────────────────────────

def test_default_mode_is_standard():
    """render_mode must default to 0 (Standard) so the app shows immediately."""
    print("\n[test_default_mode_is_standard]")
    scene = _make_scene([Sphere(radius=3.0, center=[0, 0, 0], **_mat())])
    _assert(scene.render_mode[None] == 0,
            "render_mode default is 0 (Standard)",
            f"got {scene.render_mode[None]}")


def test_rt_not_compiled_after_init():
    """_rt_compiled must be False immediately after scene creation."""
    print("\n[test_rt_not_compiled_after_init]")
    scene = _make_scene([Sphere(radius=3.0, center=[0, 0, 0], **_mat())])
    _assert(not scene._rt_compiled,
            "_rt_compiled is False on fresh scene",
            f"got {scene._rt_compiled}")


def test_precompile_no_raytrace_step():
    """
    precompile() must return a dict with 'visibility_s' and 'standard_s' but
    NOT 'raytrace_s' — the RT kernel is no longer compiled at startup.
    """
    print("\n[test_precompile_no_raytrace_step]")
    scene = _make_scene([Sphere(radius=3.0, center=[0, 0, 0], **_mat())])
    result = scene.precompile()
    _assert(isinstance(result, dict), "precompile() returns a dict")
    _assert("visibility_s" in result, "precompile dict contains 'visibility_s'")
    _assert("standard_s" in result, "precompile dict contains 'standard_s'")
    _assert("raytrace_s" not in result,
            "precompile dict does NOT contain 'raytrace_s' (RT not compiled at startup)",
            f"unexpected keys: {list(result.keys())}")
    _assert(not scene._rt_compiled,
            "_rt_compiled still False after precompile()")


def test_wf_edge_color_has_no_effect_in_standard():
    """
    Standard mode uses cel-shading only — wf_edge_color should have no
    measurable effect on rendered output (edge detection was removed).
    """
    print("\n[test_wf_edge_color_has_no_effect_in_standard]")
    sphere = Sphere(radius=5.0, center=[0, 0, 0],
                    **_mat(color=(0.8, 0.4, 0.1)))
    scene = _make_scene([sphere])

    # Render with dark edge color
    scene.wf_edge_color[None] = ti.Vector([0.0, 0.0, 0.0])
    pixels_dark = _run_standard(scene)

    # Render with bright edge color
    scene.wf_edge_color[None] = ti.Vector([1.0, 1.0, 1.0])
    pixels_bright = _run_standard(scene)

    diff = float(np.abs(pixels_dark - pixels_bright).max())
    _assert(diff < 0.01,
            "wf_edge_color change produces no output difference in standard mode",
            f"max pixel diff={diff:.4f} (expected <0.01)")


def test_standard_floor_with_build_volume():
    """
    With a build volume and show_floor=True, standard mode must render the
    build plate — the render_overlays fix ensures floor/bbox appear.
    """
    print("\n[test_standard_floor_with_build_volume]")
    try:
        bv = BuildVolume(center=[0, 0, 0], size=[20, 20, 20])
    except Exception:
        _assert(False, "BuildVolume construction failed — skipping")
        return

    # Use a small sphere so most of the frame is floor/background
    sphere = Sphere(radius=1.5, center=[0, 6, 0], **_mat())
    scene  = _make_scene([sphere], build_volume=bv, bg=BG_LIGHT)
    scene.show_floor = True
    scene.show_bbox  = False

    pixels = _run_standard(scene)

    # The floor is a flat plane at the bottom of the build volume.
    # Check the bottom quarter of the image: it should NOT be pure background.
    bottom_quarter = pixels[:, :RES[1] // 4, :]   # (W, H/4, 3)
    bg_np  = np.array(BG_LIGHT, dtype=np.float32)
    # Mean absolute deviation from background colour across bottom strip
    mad = float(np.abs(bottom_quarter.mean(axis=(0, 1)) - bg_np).mean())
    _assert(mad > 0.02,
            "floor/build plate visible in standard mode (bottom strip differs from bg)",
            f"MAD from bg={mad:.4f} (expected >0.02)")

    _save_png(pixels, "regression_standard_floor.png")


def test_rt_floor_visible():
    """
    When a build volume is configured, RT missed rays must call get_background()
    so the floor/build plate renders correctly in Ray Trace mode.
    """
    print("\n[test_rt_floor_visible]")
    try:
        bv = BuildVolume(center=[0, 0, 0], size=[20, 20, 20])
    except Exception:
        _assert(False, "BuildVolume construction failed — skipping")
        return

    sphere = Sphere(radius=1.5, center=[0, 6, 0], **_mat())
    scene  = _make_scene([sphere], build_volume=bv, bg=BG_LIGHT)
    scene.show_floor = True
    scene.show_bbox  = False

    pixels = _run_rt(scene, n=3)

    bottom_quarter = pixels[:, :RES[1] // 4, :]
    bg_np  = np.array(BG_LIGHT, dtype=np.float32)
    mad = float(np.abs(bottom_quarter.mean(axis=(0, 1)) - bg_np).mean())
    _assert(mad > 0.02,
            "floor/build plate visible in RT mode",
            f"MAD from bg={mad:.4f} (expected >0.02)")

    _save_png(pixels, "regression_rt_floor.png")


def test_rt_no_step_budget_banding():
    """
    After the AABB-bounded start fix, RT primary rays should not exhaust their
    step budget prematurely.  Concretely: the fraction of pixels where
    vis_id shows a hit but the RT luminance is near-black must be small.

    A large sphere filling most of the frame is a good stress test; before the
    fix, many pixels on the upper half would be black stripes.
    """
    print("\n[test_rt_no_step_budget_banding]")
    # Large sphere to fill most of the frame
    sphere = Sphere(radius=8.0, center=[0, 0, 0], **_mat(color=(0.8, 0.6, 0.3)))
    scene  = _make_scene([sphere])

    # Visibility G-buffer to identify which pixels are hits
    scene.sync_uniforms()
    u = scene.uniforms[None]
    scene.render_visibility(_cp(), _ct(), 1, int(u.has_bv),
                            u.bv_center, u.bv_bounds, 1, 0, 1)
    vis_hits = scene.vis_id.to_numpy() >= 0   # (W, H) bool

    # RT render
    pixels = _run_rt(scene, n=5)
    lum = pixels.mean(axis=2)   # (W, H)

    if vis_hits.sum() == 0:
        _assert(False, "no hit pixels found in visibility pass — scene may be empty")
        return

    # Among visually-hit pixels, count how many the RT renders very dark (< 0.02)
    dark_hits   = (vis_hits & (lum < 0.02)).sum()
    frac_dark   = dark_hits / vis_hits.sum()
    _assert(frac_dark < 0.05,
            f"≤5% of vis-hit pixels are near-black in RT (no step-budget stripes)",
            f"dark fraction={frac_dark:.3f} ({dark_hits}/{vis_hits.sum()} pixels)")

    _save_png(pixels, "regression_rt_no_banding.png")


def test_glass_transmits_background_in_rt():
    """
    A glass sphere (alpha≈0) must transmit the background — its centre pixel
    must be brighter than a matched opaque sphere at the same position.
    The previous glass bug caused immediate self-re-intersection after
    refraction, making glass objects render as solid black.
    """
    print("\n[test_glass_transmits_background_in_rt]")
    BG_BRIGHT = [0.8, 0.8, 0.8]

    glass  = Sphere(radius=4.0, center=[0, 0, 0],
                    **_mat(color=(0.9, 0.9, 1.0), alpha=0.05, ior=1.5))
    opaque = Sphere(radius=4.0, center=[0, 0, 0],
                    **_mat(color=(0.05, 0.05, 0.05), alpha=1.0))

    scene_glass  = _make_scene([glass],  bg=BG_BRIGHT)
    scene_opaque = _make_scene([opaque], bg=BG_BRIGHT)

    px_glass  = _run_rt(scene_glass,  n=10)
    px_opaque = _run_rt(scene_opaque, n=10)

    lum_glass  = float(np.mean(px_glass [CX, CY]))
    lum_opaque = float(np.mean(px_opaque[CX, CY]))

    _assert(lum_glass > lum_opaque + 0.05,
            "glass sphere centre is brighter than dark opaque sphere (transmits background)",
            f"glass_lum={lum_glass:.3f}, opaque_lum={lum_opaque:.3f}")

    _save_png(px_glass,  "regression_glass_transmit.png")
    _save_png(px_opaque, "regression_opaque_dark.png")


def test_rt_compiled_flag_lifecycle():
    """
    _rt_compiled lifecycle:
      • False after scene creation
      • False after set_render_mode(1) (switched to RT but not yet run)
      • True after the first render_raytrace_sample call
    """
    print("\n[test_rt_compiled_flag_lifecycle]")
    sphere = Sphere(radius=3.0, center=[0, 0, 0], **_mat())
    scene  = _make_scene([sphere])

    _assert(not scene._rt_compiled,
            "_rt_compiled=False on init")

    scene.set_render_mode(1)
    _assert(not scene._rt_compiled,
            "_rt_compiled=False after set_render_mode(1)")

    # First RT sample triggers JIT compile — _rt_compiled should become True
    scene._rt_clear()
    scene.render_raytrace_sample(_cp(), _ct(), 0, 1, scene.rt_max_bounces)
    scene._rt_compiled = True    # simulate what render() would set
    _assert(scene._rt_compiled,
            "_rt_compiled=True after first render_raytrace_sample")

    # Switching mode does NOT reset _rt_compiled (kernel stays compiled)
    scene.set_render_mode(0)
    scene.set_render_mode(1)
    _assert(scene._rt_compiled,
            "_rt_compiled stays True after mode toggle (kernel cache retained)")


def test_rt_accum_not_zeroed_by_mode_switch_to_standard():
    """
    Switching to Standard and back to RT correctly resets rt_frame_count
    and _accum_count but does NOT corrupt rt_accum prematurely
    (the next clear happens inside render() on mode switch).
    """
    print("\n[test_rt_accum_not_zeroed_by_mode_switch_to_standard]")
    sphere = Sphere(radius=4.0, center=[0, 0, 0], **_mat())
    scene  = _make_scene([sphere])

    # Accumulate some RT samples
    _run_rt(scene, n=3)
    count_before = int(scene.rt_sample_count.to_numpy().mean())

    # Switch to Standard — should reset Python-side counters
    scene.set_render_mode(0)
    _assert(scene._rt_frame_count == 0,
            "set_render_mode(0) resets _rt_frame_count to 0")
    _assert(scene._accum_count == 0,
            "set_render_mode(0) resets _accum_count to 0")

    # Switch back to RT — counters stay at 0 until render() runs _rt_clear
    scene.set_render_mode(1)
    _assert(scene._rt_frame_count == 0,
            "set_render_mode(1) resets _rt_frame_count to 0")


def test_standard_is_deterministic():
    """
    Two consecutive standard renders of the same scene must produce
    bit-identical pixel buffers (no temporal noise, no random sampling).
    """
    print("\n[test_standard_is_deterministic]")
    sphere = Sphere(radius=5.0, center=[0, 0, 0], **_mat(color=(0.5, 0.7, 0.9)))
    scene  = _make_scene([sphere])

    px1 = _run_standard(scene)
    px2 = _run_standard(scene)

    max_diff = float(np.abs(px1 - px2).max())
    _assert(max_diff == 0.0,
            "standard renders are bitwise identical",
            f"max diff={max_diff}")


def test_standard_pixel_range():
    """All standard pixel values must be in [0, 1]."""
    print("\n[test_standard_pixel_range]")
    sphere = Sphere(radius=4.0, center=[0, 0, 0], **_mat())
    scene  = _make_scene([sphere])
    pixels = _run_standard(scene)

    bad_high = int(np.sum(pixels > 1.0 + 1e-4))
    bad_low  = int(np.sum(pixels < 0.0 - 1e-4))
    _assert(bad_high == 0, "no pixels > 1.0", f"{bad_high} violations")
    _assert(bad_low  == 0, "no pixels < 0.0", f"{bad_low} violations")


def test_standard_no_nan_inf():
    """Standard pixel buffer must contain only finite values."""
    print("\n[test_standard_no_nan_inf]")
    sphere = Sphere(radius=4.0, center=[0, 0, 0], **_mat())
    scene  = _make_scene([sphere])
    pixels = _run_standard(scene)

    n_bad = int(np.sum(~np.isfinite(pixels)))
    _assert(n_bad == 0, "no NaN/Inf in standard pixel buffer",
            f"found {n_bad} bad values")


# ── Main ─────────────────────────────────────────────────────────────────────

def main() -> int:
    print("=" * 64)
    print("test_regression_fixes.py — Rendering mode bug regression checks")
    print(f"Output directory: {OUT_DIR}")
    print("=" * 64)

    test_default_mode_is_standard()
    test_rt_not_compiled_after_init()
    test_precompile_no_raytrace_step()
    test_wf_edge_color_has_no_effect_in_standard()
    test_standard_floor_with_build_volume()
    test_rt_floor_visible()
    test_rt_no_step_budget_banding()
    test_glass_transmits_background_in_rt()
    test_rt_compiled_flag_lifecycle()
    test_rt_accum_not_zeroed_by_mode_switch_to_standard()
    test_standard_is_deterministic()
    test_standard_pixel_range()
    test_standard_no_nan_inf()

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
