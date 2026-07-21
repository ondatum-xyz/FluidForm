#!/usr/bin/env python3
"""
test_mode_switching.py — Render mode switching and state-machine tests.

Verifies the Standard ↔ Ray Trace state machine:

  1.  set_render_mode(0) stores 0, resets counters
  2.  set_render_mode(1) stores 1, resets counters
  3.  _rt_compiled starts False; survives mode toggles once set
  4.  Standard and RT produce distinct images of the same scene
  5.  Standard render is identical after RT→Standard toggle
  6.  RT accumulation counter resets cleanly on Standard→RT toggle
  7.  All built-in themes render cleanly in Standard mode
  8.  All built-in themes render cleanly in RT mode (basic sample)
  9.  ControlsWindow's render-quality slider uses current tier labels
 10.  Large scene (5 objects) renders in both modes without NaN/Inf
 11.  Mode switch mid-accumulation: rt_frame_count resets to 0
 12.  PNG exports — side-by-side standard vs RT for each built-in theme

Usage
-----
    python Tests/Renderer/test_mode_switching.py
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
from fluidform.Assets.Themes import themes as _THEMES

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
RES    = (96, 96)
CX, CY = RES[0] // 2, RES[1] // 2

CAM_POS    = (0.0, 0.0, -25.0)
CAM_TARGET = (0.0, 0.0,   0.0)

BG_DARK  = [0.02, 0.02, 0.04]
BG_LIGHT = [0.85, 0.85, 0.90]


def _mat(**kw):
    defaults = dict(color=(0.7, 0.5, 0.3), alpha=1.0, metallic=0.0,
                    roughness=0.5, ior=1.5, diffusivity=1.0,
                    emissivity=0.0, radiance=(1.0, 1.0, 1.0))
    defaults.update(kw)
    return defaults


def _make_scene(objects: list, bg=None, theme: str = "Dark") -> Scene:
    return Scene(
        name="test_switch",
        res=RES,
        objects=objects,
        background_color=bg if bg is not None else BG_DARK,
        headless=True,
        theme=theme,
    )


def _cp():
    return ti.Vector(list(CAM_POS))


def _ct():
    return ti.Vector(list(CAM_TARGET))


def _render_standard(scene: Scene) -> np.ndarray:
    scene.render_raster(_cp(), _ct(), 1)
    return scene.pixels_accum.to_numpy()


def _render_rt(scene: Scene, n: int = 5) -> np.ndarray:
    scene._rt_clear()
    scene._rt_frame_count = 0
    scene.sync_uniforms()
    for _ in range(n):
        scene.render_raytrace_sample(_cp(), _ct(), scene._rt_frame_count, 1, scene.rt_max_bounces)
        scene._rt_frame_count += 1
    scene._rt_tonemap()
    return scene.pixels_accum.to_numpy()


# ── Tests ─────────────────────────────────────────────────────────────────────

def test_set_render_mode_standard():
    """set_render_mode(0) must store 0 and reset counters."""
    print("\n[test_set_render_mode_standard]")
    scene = _make_scene([Sphere(radius=3.0, center=[0, 0, 0], **_mat())])
    scene.set_render_mode(0)
    _assert(scene.render_mode[None] == 0,
            "render_mode[None] == 0 after set_render_mode(0)",
            f"got {scene.render_mode[None]}")
    _assert(scene._rt_frame_count == 0, "_rt_frame_count == 0")
    _assert(scene._accum_count    == 0, "_accum_count == 0")


def test_set_render_mode_raytrace():
    """set_render_mode(1) must store 1 and reset counters."""
    print("\n[test_set_render_mode_raytrace]")
    scene = _make_scene([Sphere(radius=3.0, center=[0, 0, 0], **_mat())])
    scene.set_render_mode(1)
    _assert(scene.render_mode[None] == 1,
            "render_mode[None] == 1 after set_render_mode(1)",
            f"got {scene.render_mode[None]}")
    _assert(scene._rt_frame_count == 0, "_rt_frame_count == 0")
    _assert(scene._accum_count    == 0, "_accum_count == 0")


def test_rt_compiled_flag_not_reset_on_toggle():
    """
    Once _rt_compiled is set to True (simulating first RT use), mode toggles
    must not clear it — the compiled kernel should persist in cache.
    """
    print("\n[test_rt_compiled_flag_not_reset_on_toggle]")
    sphere = Sphere(radius=3.0, center=[0, 0, 0], **_mat())
    scene  = _make_scene([sphere])

    _assert(not scene._rt_compiled, "starts False")

    # Simulate first RT sample having run
    scene._rt_compiled = True
    scene.set_render_mode(0)   # switch to Standard
    _assert(scene._rt_compiled, "_rt_compiled still True after switch to Standard")

    scene.set_render_mode(1)   # switch back to RT
    _assert(scene._rt_compiled, "_rt_compiled still True after switch back to RT")


def test_modes_produce_distinct_images():
    """Standard and RT must produce visually different images of the same scene.

    Threshold lowered from the pre-tier-0-removal value: Standard is now
    render_raytrace_motion (flat HDRI/skylight ambient, no shadow rays)
    rather than the old cel-shaded kernel, so it's visually much closer to
    the full path tracer than before — this guards against a raster/RT
    dispatch bug collapsing to the same kernel entirely (diff ~= 0), not a
    specific magnitude of visual difference.
    """
    print("\n[test_modes_produce_distinct_images]")
    sphere = Sphere(radius=5.0, center=[0, 0, 0], **_mat(color=(0.7, 0.4, 0.2)))
    scene  = _make_scene([sphere])

    px_standard = _render_standard(scene)
    px_rt       = _render_rt(scene, n=5)

    diff = float(np.abs(px_standard - px_rt).mean())
    _assert(diff > 0.003,
            "Standard and RT produce distinct images (mean diff > 0.003)",
            f"mean diff={diff:.4f}")


def test_standard_identical_after_rt_toggle():
    """Standard render must be bitwise identical before and after an RT→Standard toggle."""
    print("\n[test_standard_identical_after_rt_toggle]")
    sphere = Sphere(radius=5.0, center=[0, 0, 0], **_mat(color=(0.5, 0.7, 0.9)))
    scene  = _make_scene([sphere])

    scene.set_render_mode(0)
    px_before = _render_standard(scene)

    # Toggle to RT, accumulate a few samples, then back to Standard
    scene.set_render_mode(1)
    _render_rt(scene, n=3)
    scene.set_render_mode(0)
    px_after = _render_standard(scene)

    max_diff = float(np.abs(px_before - px_after).max())
    _assert(max_diff == 0.0,
            "standard output identical before and after RT→Standard toggle",
            f"max diff={max_diff}")


def test_rt_counter_resets_cleanly():
    """
    After Cartoon→RT toggle, rt_frame_count must be 0 and accumulation
    buffers start clean.
    """
    print("\n[test_rt_counter_resets_cleanly]")
    sphere = Sphere(radius=4.0, center=[0, 0, 0], **_mat())
    scene  = _make_scene([sphere])

    # Run some RT frames
    _render_rt(scene, n=5)
    _assert(scene._rt_frame_count == 5, "frame count == 5 after 5 samples")

    # Switch away and back
    scene.set_render_mode(0)
    scene.set_render_mode(1)
    _assert(scene._rt_frame_count == 0,
            "rt_frame_count resets to 0 after Standard→RT toggle")
    _assert(scene._accum_count == 0, "_accum_count resets to 0")


def test_mid_accumulation_switch():
    """Switching to Cartoon mid-RT-accumulation then back gives a clean start."""
    print("\n[test_mid_accumulation_switch]")
    sphere = Sphere(radius=4.0, center=[0, 0, 0], **_mat())
    scene  = _make_scene([sphere])

    _render_rt(scene, n=10)
    count_mid = int(scene.rt_sample_count.to_numpy().mean())
    _assert(count_mid == 10, f"sample count = 10 mid-accumulation")

    scene.set_render_mode(0)    # switch to Standard
    scene.set_render_mode(1)    # back to RT
    # After set_render_mode the Python counter is 0
    _assert(scene._rt_frame_count == 0,
            "rt_frame_count == 0 after mid-accumulation mode switch")


def test_all_themes_standard():
    """All built-in themes must render standard mode without NaN/Inf."""
    print("\n[test_all_themes_standard]")
    sphere = Sphere(radius=4.0, center=[0, 0, 0], **_mat())
    for theme in _THEMES:
        scene  = _make_scene([sphere], theme=theme)
        pixels = _render_standard(scene)
        n_bad  = int(np.sum(~np.isfinite(pixels)))
        _assert(n_bad == 0, f"Standard/{theme}: no NaN/Inf", f"{n_bad} bad values")


def test_all_themes_rt():
    """All built-in themes must produce finite pixel values in RT mode."""
    print("\n[test_all_themes_rt]")
    sphere = Sphere(radius=4.0, center=[0, 0, 0], **_mat())
    for theme in _THEMES:
        scene  = _make_scene([sphere], theme=theme)
        pixels = _render_rt(scene, n=2)
        n_bad  = int(np.sum(~np.isfinite(pixels)))
        _assert(n_bad == 0, f"RT/{theme}: no NaN/Inf", f"{n_bad} bad values")


def test_large_scene_both_modes():
    """Five-object scene must produce finite pixels in both Cartoon and RT."""
    print("\n[test_large_scene_both_modes]")
    objects = [
        Sphere(radius=2.5, center=[-8,  4, 0], **_mat(color=(0.9, 0.2, 0.2))),
        Sphere(radius=2.5, center=[ 0,  4, 0], **_mat(color=(0.2, 0.9, 0.2))),
        Sphere(radius=2.5, center=[ 8,  4, 0], **_mat(color=(0.2, 0.2, 0.9))),
        Box(bounds=[3, 3, 3], center=[-5, -4, 0], **_mat(color=(1.0, 0.6, 0.1))),
        Box(bounds=[3, 3, 3], center=[ 5, -4, 0], **_mat(color=(0.1, 0.6, 1.0))),
    ]
    scene = _make_scene(objects)

    px_c = _render_standard(scene)
    px_r = _render_rt(scene, n=3)

    for px, label in [(px_c, "Standard"), (px_r, "RT")]:
        n_bad = int(np.sum(~np.isfinite(px)))
        _assert(n_bad == 0, f"large scene / {label}: no NaN/Inf",
                f"{n_bad} bad values")


def test_controls_window_labels():
    """
    ControlsWindow must expose the render-quality slider with the current
    tier labels (not the old "Standard"/"Ray Trace" mode buttons, nor the
    even older "Cartoon"/"Wireframe" labels).
    """
    print("\n[test_controls_window_labels]")
    try:
        import inspect
        from fluidform.controls import render_tab
        src = inspect.getsource(render_tab)
        _assert('"Reflections"' in src,
                "render_tab source contains 'Reflections' tier label")
        _assert('"Ray Traced"' in src,
                "render_tab source contains 'Ray Traced' tier label")
        _assert('"Cartoon"' not in src and "'Cartoon'" not in src,
                "render_tab source does NOT contain old 'Cartoon' label",
                "found 'Cartoon' in source")
        _assert('"Wireframe"' not in src and "'Wireframe'" not in src,
                "render_tab source does NOT contain old 'Wireframe' label",
                "found 'Wireframe' in source")
    except ImportError as e:
        _assert(False, f"render_tab import failed: {e}")


# ── PNG exports ───────────────────────────────────────────────────────────────

def export_comparison_pngs():
    """Export side-by-side Standard vs RT renders for visual comparison."""
    print("\n[export_comparison_pngs]")
    sphere = Sphere(radius=5.0, center=[0, 0, 0], **_mat(color=(0.4, 0.6, 0.9)))

    for theme in _THEMES:
        scene = _make_scene([sphere], bg=_THEMES[theme]['bg_color'], theme=theme)
        slug  = theme.lower().replace(' ', '_')

        px_standard = _render_standard(scene)
        _save_png(px_standard, f"compare_{slug}_standard.png")

        for n in [1, 5, 20]:
            px_rt = _render_rt(scene, n=n)
            _save_png(px_rt, f"compare_{slug}_rt_s{n:03d}.png")

    _assert(True, "comparison PNGs exported")


# ── Main ─────────────────────────────────────────────────────────────────────

def main() -> int:
    print("=" * 64)
    print("test_mode_switching.py — Render mode state machine tests")
    print(f"Output directory: {OUT_DIR}")
    print("=" * 64)

    test_set_render_mode_standard()
    test_set_render_mode_raytrace()
    test_rt_compiled_flag_not_reset_on_toggle()
    test_modes_produce_distinct_images()
    test_standard_identical_after_rt_toggle()
    test_rt_counter_resets_cleanly()
    test_mid_accumulation_switch()
    test_all_themes_standard()
    test_all_themes_rt()
    test_large_scene_both_modes()
    test_controls_window_labels()
    export_comparison_pngs()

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
