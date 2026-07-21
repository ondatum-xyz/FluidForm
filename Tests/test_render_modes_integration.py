#!/usr/bin/env python3
"""
test_render_modes_integration.py — Integration tests for the rendering mode system.

Tests the higher-level render mode machinery that sits above the individual
kernels: mode switching, set_render_mode(), PNG export at different sample
milestones, and side-by-side mode comparison renders.

  1.  Switching from Raster → Ray Trace resets all accumulation state
  2.  Switching from Ray Trace → Raster resets all accumulation state
  3.  Raster and Ray Trace produce visually distinct results for the
      same scene (their pixel mean values differ)
  4.  Raster output is pixel-stable across two consecutive renders
      (same inputs → deterministic shading)
  5.  RT sample counter increments correctly across set_render_mode calls
  6.  All six built-in themes render wireframe without errors or NaN
  7.  PNG side-by-side exports: wireframe vs. ray-trace (1 samp) vs.
      ray-trace (20 samps) for the same scene
  8.  Large scene (5 objects) renders in both modes without exception
  9.  Mode switch mid-accumulation produces clean restart (no ghost samples)
 10.  wf_edge_color and wf_base_color exposed cleanly on Scene instance

Usage
-----
    python Tests/test_render_modes_integration.py
    python -m pytest Tests/test_render_modes_integration.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import taichi as ti
ti.init(arch=ti.cpu, offline_cache=False)

import numpy as np

from fluidform.Primitives import Box, Sphere
from fluidform.SceneRenderer import Scene

# ── Output directory ───────────────────────────────────────────────────────────
OUT_DIR = Path(__file__).parent / "test_outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Infrastructure ─────────────────────────────────────────────────────────────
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


# ── Shared scene / render helpers ──────────────────────────────────────────────

RES    = (96, 96)
CX, CY = RES[0] // 2, RES[1] // 2
CAM_POS    = (0.0, 0.0, -25.0)
CAM_TARGET = (0.0, 0.0,   0.0)


def _mat(**kw):
    defaults = dict(color=(0.6, 0.5, 0.8), alpha=1.0, metallic=0.0,
                    roughness=0.5, ior=1.5, diffusivity=1.0,
                    emissivity=0.0, radiance=(1.0, 1.0, 1.0))
    defaults.update(kw)
    return defaults


def _make_scene(objects: list, bg=None, theme: str = "Dark") -> Scene:
    return Scene(
        name="test_integration",
        res=RES,
        objects=objects,
        background_color=bg if bg is not None else [0.02, 0.02, 0.04],
        headless=True,
        theme=theme,
    )


def _render_wireframe(scene: Scene,
                      cam_pos=CAM_POS, cam_target=CAM_TARGET) -> np.ndarray:
    """Renders raster mode (render_mode=0). Named _render_wireframe/pix_wf
    for historical reasons (this used to dispatch cel-shading); the
    mode-switching behaviour under test is unchanged by which kernel shades
    the raster tier. render_raster() tonemaps into pixels_accum (the RT
    motion-preview kernel), not self.pixels."""
    cp = ti.Vector(list(cam_pos))
    ct = ti.Vector(list(cam_target))
    scene.render_raster(cp, ct, 1)
    return scene.pixels_accum.to_numpy()


def _render_rt(scene: Scene, n: int,
               cam_pos=CAM_POS, cam_target=CAM_TARGET,
               reset: bool = True) -> np.ndarray:
    if reset:
        scene._rt_clear()
        scene._rt_frame_count = 0
    scene.sync_uniforms()
    u  = scene.uniforms[None]
    cp = ti.Vector(list(cam_pos))
    ct = ti.Vector(list(cam_target))
    for idx in range(n):
        scene.render_visibility(cp, ct, 1, int(u.has_bv),
                                u.bv_center, u.bv_bounds, 1, 0, 1)
        scene.render_raytrace_sample(cp, ct, scene._rt_frame_count, 1, scene.rt_max_bounces)
        scene._rt_frame_count += 1
    scene._rt_tonemap()
    return scene.pixels_accum.to_numpy()


# ── Tests ──────────────────────────────────────────────────────────────────────

def test_switch_wf_to_rt_resets_state():
    """Switching WF→RT via set_render_mode resets all accum state."""
    print("\n[test_switch_wf_to_rt_resets_state]")
    sphere = Sphere(radius=4.0, center=[0, 0, 0], **_mat())
    scene  = _make_scene([sphere])

    scene.set_render_mode(0)
    # Simulate that wireframe had been displayed
    scene._accum_count = 5   # artificially dirty

    scene.set_render_mode(1)
    _assert(scene.render_mode[None] == 1, "mode is Ray Trace after switch")
    _assert(scene._accum_count    == 0, "accum_count reset to 0")
    _assert(scene._rt_frame_count == 0, "rt_frame_count reset to 0")


def test_switch_rt_to_wf_resets_state():
    """Switching RT→WF via set_render_mode resets all accum state."""
    print("\n[test_switch_rt_to_wf_resets_state]")
    sphere = Sphere(radius=4.0, center=[0, 0, 0], **_mat())
    scene  = _make_scene([sphere])

    _render_rt(scene, n=5, reset=True)
    assert scene._rt_frame_count == 5, "pre-condition"

    scene.set_render_mode(0)
    _assert(scene.render_mode[None] == 0, "mode is Wireframe after switch")
    _assert(scene._rt_frame_count   == 0, "rt_frame_count reset after switch")
    _assert(scene._accum_count      == 0, "accum_count reset after switch")


def test_modes_produce_distinct_images():
    """
    Wireframe (raster) and Ray Trace renders of the same scene should
    produce different pixel buffers (different mean brightness).

    The raster tier is now render_raytrace_motion (HDRI/skylight-only, no
    shadow rays, single bounce) rather than the old cel-shaded Standard
    kernel, so it's visually much closer to the full path tracer than
    before — the gap this guards against is a raster/RT dispatch bug
    collapsing to the same kernel entirely (Δmean ≈ 0), not a specific
    magnitude of visual difference.
    """
    print("\n[test_modes_produce_distinct_images]")
    sphere = Sphere(radius=5.0, center=[0, 0, 0],
                    **_mat(color=(0.4, 0.7, 0.9)))
    scene  = _make_scene([sphere])

    pix_wf = _render_wireframe(scene)
    pix_rt = _render_rt(scene, n=10, reset=True)

    mean_wf = float(np.mean(pix_wf))
    mean_rt = float(np.mean(pix_rt))

    _assert(abs(mean_wf - mean_rt) > 0.003,
            "wireframe and ray-trace pixel means differ (|Δmean| > 0.003)",
            f"wf={mean_wf:.4f}, rt={mean_rt:.4f}")


def test_wireframe_is_deterministic():
    """
    Two consecutive wireframe renders with the same inputs produce identical
    pixel buffers (edge detection is fully deterministic).
    """
    print("\n[test_wireframe_is_deterministic]")
    sphere = Sphere(radius=5.0, center=[0, 0, 0], **_mat())
    scene  = _make_scene([sphere])

    pix_a = _render_wireframe(scene).copy()
    pix_b = _render_wireframe(scene).copy()

    max_diff = float(np.max(np.abs(pix_a.astype(np.float64) - pix_b.astype(np.float64))))
    _assert(max_diff == 0.0,
            "wireframe renders are bitwise identical on consecutive calls",
            f"max pixel diff = {max_diff}")


def test_rt_counter_survives_mode_toggle():
    """
    Switching WF→RT→WF→RT should keep accumulation clean on each RT entry.
    """
    print("\n[test_rt_counter_survives_mode_toggle]")
    sphere = Sphere(radius=4.0, center=[0, 0, 0], **_mat())
    scene  = _make_scene([sphere])

    # First RT run: 3 samples
    scene.set_render_mode(1)
    _render_rt(scene, n=3, reset=True)
    count_after_first = int(np.max(scene.rt_sample_count.to_numpy()))

    # Toggle to WF and back — RT should be cleanly reset
    scene.set_render_mode(0)
    scene.set_render_mode(1)
    count_after_switch = int(np.max(scene.rt_sample_count.to_numpy()))

    _assert(count_after_first == 3,
            "rt_sample_count = 3 after first RT run", f"got {count_after_first}")
    _assert(count_after_switch == 0,
            "rt_sample_count = 0 after mode toggle",  f"got {count_after_switch}")


def test_all_themes_wireframe():
    """
    All built-in themes should render wireframe without errors or NaN/Inf.
    """
    print("\n[test_all_themes_wireframe]")
    sphere = Sphere(radius=4.0, center=[0, 0, 0], **_mat())
    themes = ["Light", "Dark", "Cyberpunk", "Modern", "Retro", "Classic"]

    for theme in themes:
        scene  = _make_scene([sphere], theme=theme)
        pixels = _render_wireframe(scene)
        n_bad  = int(np.sum(~np.isfinite(pixels)))
        _assert(n_bad == 0,
                f"theme '{theme}': no NaN/Inf in wireframe pixels",
                f"found {n_bad} bad values")


def test_large_scene_both_modes():
    """
    A 5-object scene renders in both modes without exception, producing
    valid (finite, in-range) pixel buffers.
    """
    print("\n[test_large_scene_both_modes]")
    objects = [
        Sphere(radius=2.5, center=[-8,  4, -2], **_mat(color=(0.9, 0.2, 0.2))),
        Sphere(radius=2.5, center=[-4, -4,  2], **_mat(color=(0.2, 0.8, 0.2),
                                                        metallic=0.8, roughness=0.1)),
        Sphere(radius=2.5, center=[ 0,  4,  4], **_mat(color=(0.2, 0.2, 0.9))),
        Box(bounds=[3, 2, 3],   center=[ 5, -3, -3],
            **_mat(color=(0.9, 0.7, 0.1))),
        Box(bounds=[2.5, 3, 2], center=[-6,  0, -5],
            **_mat(color=(0.5, 0.9, 0.9), alpha=0.2, ior=1.5)),
    ]
    scene = _make_scene(objects, theme="Modern")

    # Wireframe
    pix_wf = _render_wireframe(scene)
    n_bad_wf = int(np.sum(~np.isfinite(pix_wf)))
    n_oor_wf = int(np.sum(pix_wf > 1.0 + 1e-4))
    _assert(n_bad_wf == 0, "large scene wireframe: no NaN/Inf")
    _assert(n_oor_wf == 0, "large scene wireframe: no out-of-range")

    # Ray Trace (10 samples)
    pix_rt = _render_rt(scene, n=10, reset=True)
    n_bad_rt = int(np.sum(~np.isfinite(pix_rt)))
    n_oor_rt = int(np.sum(pix_rt > 1.0 + 1e-4))
    _assert(n_bad_rt == 0, "large scene ray trace: no NaN/Inf")
    _assert(n_oor_rt == 0, "large scene ray trace: no out-of-range")


def test_mode_switch_mid_accumulation():
    """
    Switching mode mid-RT-accumulation then switching back should produce
    a clean restart (no residual samples from the first run).
    """
    print("\n[test_mode_switch_mid_accumulation]")
    sphere = Sphere(radius=4.0, center=[0, 0, 0], **_mat())
    scene  = _make_scene([sphere])

    # Run 5 RT samples
    _render_rt(scene, n=5, reset=True)
    count_before = int(np.max(scene.rt_sample_count.to_numpy()))

    # Switch to WF (triggers _rt_clear internally)
    scene.set_render_mode(0)
    _render_wireframe(scene)   # WF render

    # Switch back to RT — should start clean
    scene.set_render_mode(1)
    count_after_switch = int(np.max(scene.rt_sample_count.to_numpy()))

    _assert(count_before == 5, "5 samples before switch", f"got {count_before}")
    _assert(count_after_switch == 0,
            "sample count is 0 after mid-run mode switch",
            f"got {count_after_switch}")


def test_wireframe_fields_exposed():
    """
    wf_edge_color and wf_base_color should be directly settable on the
    Scene instance and reflected in the kernel output.
    """
    print("\n[test_wireframe_fields_exposed]")
    sphere = Sphere(radius=5.0, center=[0, 0, 0], **_mat())
    scene  = _make_scene([sphere])

    # Set a distinctive edge colour
    scene.wf_edge_color[None] = ti.Vector([1.0, 0.0, 0.0])   # pure red edges
    pixels = _render_wireframe(scene)
    vis    = scene.vis_id.to_numpy()

    # Find a silhouette edge pixel
    edge_pixels = []
    for x in range(1, RES[0] - 1):
        for y in range(1, RES[1] - 1):
            if vis[x, y] >= 0 and any(
                    vis[x2, y2] < 0
                    for x2, y2 in [(x+1,y),(x-1,y),(x,y+1),(x,y-1)]):
                edge_pixels.append((x, y))

    if not edge_pixels:
        _assert(False, "wireframe_fields: no edge pixels found on sphere silhouette")
        return

    # At least one edge pixel should have a high R channel (red edge colour)
    max_r = max(float(pixels[ex, ey, 0]) for ex, ey in edge_pixels[:30])
    _assert(max_r > 0.5,
            "custom red edge colour applied (max R > 0.5 on edge pixels)",
            f"max R channel on edges = {max_r:.4f}")


# ── PNG side-by-side comparison exports ────────────────────────────────────────

def export_comparison_pngs():
    """
    For the same representative scene, export:
      - wireframe.png
      - raytrace_s001.png  (1 sample  — noisy)
      - raytrace_s005.png  (5 samples — improving)
      - raytrace_s020.png  (20 samples — converging)

    Repeated for two themes (Dark + Cyberpunk) so the visual contrast
    between wireframe style and photorealism is easy to see.
    """
    print("\n[export_comparison_pngs]")

    for theme, bg in [("Dark", [0.03, 0.03, 0.06]),
                      ("Cyberpunk", [0.05, 0.0, 0.1])]:
        objects = [
            Sphere(radius=4.0, center=[-5, 1, 0],
                   **_mat(color=(0.9, 0.3, 0.1), roughness=0.4)),
            Sphere(radius=3.5, center=[ 5, 1, 0],
                   **_mat(color=(0.2, 0.5, 1.0), metallic=0.9, roughness=0.1)),
            Box(bounds=[4, 1.5, 4], center=[0, -4, 2],
                **_mat(color=(0.6, 0.6, 0.6), roughness=0.7)),
        ]
        scene = _make_scene(objects, bg=bg, theme=theme)
        slug  = theme.lower()

        # Wireframe
        pix_wf = _render_wireframe(scene)
        _save_png(pix_wf, f"comparison_{slug}_wireframe.png")

        # Ray Trace at 1 / 5 / 20 samples
        for n, tag in [(1, "001"), (5, "005"), (20, "020")]:
            pix_rt = _render_rt(scene, n=n, reset=True)
            _save_png(pix_rt, f"comparison_{slug}_rt_s{tag}.png")

    _assert(True, "all comparison PNGs exported successfully")


# ── Main ───────────────────────────────────────────────────────────────────────

def main() -> int:
    print("=" * 62)
    print("test_render_modes_integration.py — Mode switching & comparison")
    print(f"Output directory: {OUT_DIR}")
    print("=" * 62)

    test_switch_wf_to_rt_resets_state()
    test_switch_rt_to_wf_resets_state()
    test_modes_produce_distinct_images()
    test_wireframe_is_deterministic()
    test_rt_counter_survives_mode_toggle()
    test_all_themes_wireframe()
    test_large_scene_both_modes()
    test_mode_switch_mid_accumulation()
    test_wireframe_fields_exposed()
    export_comparison_pngs()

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
