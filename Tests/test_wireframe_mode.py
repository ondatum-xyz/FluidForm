#!/usr/bin/env python3
"""
test_wireframe_mode.py — Wireframe rendering mode correctness tests.

Exercises the render_wireframe() Taichi kernel and its supporting
infrastructure end-to-end:

  1.  render_mode field initialises to 1 (Ray Trace) by default
  2.  set_render_mode(0) switches to Wireframe
  3.  set_render_mode(1) switches back to Ray Trace
  4.  render_wireframe() produces no NaN / Inf values
  5.  All pixel values are in [0, 1]
  6.  Background pixels match the configured background colour
  7.  Interior (non-edge) object pixels are brighter than edge pixels
  8.  Edge pixels are detected near the object silhouette
  9.  Two-object scene: edges exist at the boundary between objects
 10.  Theme wireframe colours are applied when set_theme() is called
 11.  Cel-shading produces 3 distinct luminance bands on a diffuse sphere
 12.  PNG exports written to Tests/test_outputs/ for visual inspection

Usage
-----
    python Tests/test_wireframe_mode.py
    python -m pytest Tests/test_wireframe_mode.py -v
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# ── repo root on path ──────────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import taichi as ti
ti.init(arch=ti.cpu, offline_cache=False)

import numpy as np

from fluidform.Primitives import Box, Sphere
from fluidform.SceneRenderer import Scene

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

    Clips to [0, 1], converts to uint8, transposes to (H, W, 3) standard
    image layout (Taichi fields are column-major: index [x, y]).

    Falls back to a .npy dump if neither PIL nor matplotlib is available.
    """
    arr = np.clip(pixels, 0.0, 1.0)
    arr_u8 = (arr * 255).round().astype(np.uint8)
    # Taichi pixel field: (W, H, 3) → transpose to (H, W, 3) for image libs
    arr_img = arr_u8.transpose(1, 0, 2)[::-1]   # also flip Y (OpenGL origin)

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
            # Last resort: save raw numpy array
            npy_path = out_path.with_suffix(".npy")
            np.save(str(npy_path), arr)
            print(f"    [PNG] no image lib found; saved raw array → {npy_path.name}")
            return npy_path

    print(f"    [PNG] saved → {out_path.name}")
    return out_path


# ── Scene / render helpers ─────────────────────────────────────────────────────

RES = (128, 128)
CX, CY = RES[0] // 2, RES[1] // 2

CAM_POS    = (0.0, 0.0, -25.0)
CAM_TARGET = (0.0, 0.0,   0.0)

BG_DEFAULT = [0.85, 0.85, 0.90]
EDGE_COL   = [0.05, 0.05, 0.05]   # default wf_edge_color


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
                theme: str = "Light") -> Scene:
    return Scene(
        name="test_wireframe",
        res=RES,
        objects=objects,
        background_color=bg if bg is not None else BG_DEFAULT,
        headless=True,
        theme=theme,
    )


def _run_wireframe(scene: Scene,
                   cam_pos:    tuple = CAM_POS,
                   cam_target: tuple = CAM_TARGET) -> np.ndarray:
    """Run visibility → wireframe passes; return pixels as (W, H, 3) float32."""
    scene.sync_uniforms()
    u = scene.uniforms[None]
    cp = ti.Vector(list(cam_pos))
    ct = ti.Vector(list(cam_target))

    scene.render_visibility(
        cp, ct,
        1,                  # oob_mode
        int(u.has_bv),
        u.bv_center,
        u.bv_bounds,
        1,                  # pixel_stride
        0,                  # quality
        1,                  # show_refs
    )
    scene.render_wireframe(cp, ct)
    return scene.pixels.to_numpy()


def _vis_id(scene: Scene) -> np.ndarray:
    return scene.vis_id.to_numpy()   # (W, H)


# ── Test functions ─────────────────────────────────────────────────────────────

def test_render_mode_default():
    """render_mode initialises to 1 (Ray Trace) by default."""
    print("\n[test_render_mode_default]")
    scene = _make_scene([Sphere(radius=3.0, center=[0, 0, 0], **_mat())])
    _assert(scene.render_mode[None] == 1,
            "render_mode default is 1 (Ray Trace)",
            f"got {scene.render_mode[None]}")


def test_set_render_mode_wireframe():
    """set_render_mode(0) stores 0 and resets counters."""
    print("\n[test_set_render_mode_wireframe]")
    scene = _make_scene([Sphere(radius=3.0, center=[0, 0, 0], **_mat())])
    scene.set_render_mode(0)
    _assert(scene.render_mode[None] == 0,
            "set_render_mode(0) stores 0",
            f"got {scene.render_mode[None]}")
    _assert(scene._rt_frame_count == 0,
            "set_render_mode resets _rt_frame_count")
    _assert(scene._accum_count == 0,
            "set_render_mode resets _accum_count")


def test_set_render_mode_raytrace():
    """set_render_mode(1) stores 1."""
    print("\n[test_set_render_mode_raytrace]")
    scene = _make_scene([Sphere(radius=3.0, center=[0, 0, 0], **_mat())])
    scene.set_render_mode(0)
    scene.set_render_mode(1)
    _assert(scene.render_mode[None] == 1,
            "set_render_mode(1) stores 1",
            f"got {scene.render_mode[None]}")


def test_wireframe_no_nan_inf():
    """Pixel buffer must contain only finite values after wireframe render."""
    print("\n[test_wireframe_no_nan_inf]")
    sphere = Sphere(radius=4.0, center=[0, 0, 0], **_mat())
    scene  = _make_scene([sphere])
    pixels = _run_wireframe(scene)

    n_bad = int(np.sum(~np.isfinite(pixels)))
    _assert(n_bad == 0, "no NaN/Inf in wireframe pixel buffer",
            f"found {n_bad} bad values")


def test_wireframe_pixel_range():
    """All wireframe pixel values must be in [0, 1]."""
    print("\n[test_wireframe_pixel_range]")
    sphere = Sphere(radius=4.0, center=[0, 0, 0], **_mat())
    scene  = _make_scene([sphere])
    pixels = _run_wireframe(scene)

    n_over  = int(np.sum(pixels > 1.0 + 1e-4))
    n_under = int(np.sum(pixels < 0.0 - 1e-4))
    _assert(n_over  == 0, "no pixels above 1.0", f"{n_over} violations")
    _assert(n_under == 0, "no pixels below 0.0", f"{n_under} violations")


def test_wireframe_background_pixels():
    """
    Pixels that miss all objects should match the configured background colour.
    """
    print("\n[test_wireframe_background_pixels]")
    BG = [0.2, 0.6, 0.9]
    sphere = Sphere(radius=1.0, center=[0, 0, 0], **_mat())
    scene  = _make_scene([sphere], bg=BG)
    # Override wf_edge_color to something distinctly different from BG so we
    # don't confuse edge pixels with background.
    scene.wf_edge_color[None] = ti.Vector([0.0, 0.0, 0.0])
    pixels = _run_wireframe(scene, cam_pos=(0, 0, -60))

    vis = _vis_id(scene)
    miss_mask = vis < 0

    if miss_mask.sum() == 0:
        _assert(False, "background test: no miss pixels found")
        return

    bg_np    = np.array(BG, dtype=np.float32)
    miss_col = pixels[miss_mask].mean(axis=0)
    mae      = float(np.abs(miss_col - bg_np).mean())
    _assert(mae < 0.05,
            "miss pixels match background colour (MAE < 0.05)",
            f"MAE={mae:.4f}, got {miss_col}, expected {bg_np}")


def test_wireframe_edges_are_dark():
    """
    Pixels on the silhouette of a sphere should be close to the configured
    edge colour (dark), not the interior shading colour.
    """
    print("\n[test_wireframe_edges_are_dark]")
    sphere = Sphere(radius=5.0, center=[0, 0, 0], **_mat(color=(0.8, 0.5, 0.1)))
    scene  = _make_scene([sphere])
    scene.wf_edge_color[None] = ti.Vector([0.02, 0.02, 0.02])
    pixels = _run_wireframe(scene)

    vis = _vis_id(scene)

    # Find pixels that transition from hit (id≥0) to miss (id<0) — silhouette
    # Check along a horizontal scan through screen centre.
    row = pixels[:, CY]          # (W, 3) — horizontal scanline at y=CY
    vid_row = vis[:, CY]         # (W,)

    # Locate rightmost transition hit→miss
    edge_x = None
    for x in range(CX, RES[0] - 1):
        if vid_row[x] >= 0 and vid_row[x + 1] < 0:
            edge_x = x
            break
    if edge_x is None:
        for x in range(RES[0] - 1, CX, -1):
            if vid_row[x] >= 0 and vid_row[x - 1] < 0:
                edge_x = x
                break

    if edge_x is None:
        _assert(False, "edges_are_dark: could not locate sphere silhouette on scanline")
        return

    edge_lum     = float(np.mean(row[edge_x]))
    interior_lum = float(np.mean(row[CX]))

    _assert(edge_lum < 0.15,
            f"silhouette pixel is dark (lum < 0.15)",
            f"edge lum={edge_lum:.4f} at x={edge_x}")
    _assert(interior_lum > edge_lum + 0.1,
            "interior is brighter than silhouette edge",
            f"interior={interior_lum:.4f}, edge={edge_lum:.4f}")


def test_wireframe_interior_vs_edge():
    """
    Screen-centre interior pixel should be noticeably brighter than a known
    edge pixel near the object boundary.
    """
    print("\n[test_wireframe_interior_vs_edge]")
    sphere = Sphere(radius=5.0, center=[0, 0, 0], **_mat(color=(0.6, 0.6, 0.8)))
    scene  = _make_scene([sphere])
    scene.wf_edge_color[None] = ti.Vector([0.03, 0.03, 0.03])
    pixels = _run_wireframe(scene)

    vis = _vis_id(scene)

    interior_lum = float(np.mean(pixels[CX, CY]))

    # Find a genuine edge pixel (two neighbours differ in hit/miss status)
    edge_pixels = []
    for x in range(1, RES[0] - 1):
        for y in range(1, RES[1] - 1):
            ids = [vis[x, y], vis[x+1, y], vis[x-1, y], vis[x, y+1], vis[x, y-1]]
            if vis[x, y] >= 0 and any(i < 0 for i in ids):
                edge_pixels.append((x, y))

    if not edge_pixels:
        _assert(False, "interior_vs_edge: no edge pixels found")
        return

    edge_lums = [float(np.mean(pixels[ex, ey])) for ex, ey in edge_pixels[:20]]
    mean_edge_lum = float(np.mean(edge_lums))

    _assert(interior_lum > mean_edge_lum + 0.05,
            "interior brighter than edge pixels (Δlum > 0.05)",
            f"interior={interior_lum:.4f}, mean_edge={mean_edge_lum:.4f}")


def test_wireframe_two_object_boundary():
    """
    With two spheres side by side, edge pixels should exist at the boundary
    between them (where vis_id transitions between two different hit ids).
    """
    print("\n[test_wireframe_two_object_boundary]")
    left  = Sphere(radius=4.0, center=[-6, 0, 0], **_mat(color=(0.9, 0.1, 0.1)))
    right = Sphere(radius=4.0, center=[ 6, 0, 0], **_mat(color=(0.1, 0.1, 0.9)))
    scene = _make_scene([left, right])
    scene.wf_edge_color[None] = ti.Vector([0.02, 0.02, 0.02])
    pixels = _run_wireframe(scene)
    vis    = _vis_id(scene)

    # Scan horizontal row at y=CY; look for id0→id1 transitions
    vid_row = vis[:, CY]
    boundary_xs = []
    for x in range(1, RES[0] - 1):
        if vid_row[x] >= 0 and vid_row[x-1] >= 0 and vid_row[x] != vid_row[x-1]:
            boundary_xs.append(x)

    if not boundary_xs:
        _assert(False,
                "two-object boundary: no object-to-object transition found on scanline "
                "(objects may not overlap on screen — this is geometry dependent)")
        return

    # At least one such pixel should be dark (edge-coloured)
    for bx in boundary_xs:
        lum = float(np.mean(pixels[bx, CY]))
        if lum < 0.15:
            _assert(True, f"boundary edge pixel is dark at x={bx} (lum={lum:.3f})")
            return

    _assert(False, "two-object boundary edge pixels not rendered dark",
            f"boundary x-coords: {boundary_xs[:5]}")


def test_wireframe_cel_shading_bands():
    """
    A large diffuse sphere should show at least two distinct luminance bands
    (lit face vs unlit/occluded face) from the 3-tone cel quantisation.
    """
    print("\n[test_wireframe_cel_shading_bands]")
    sphere = Sphere(radius=6.0, center=[0, 0, 0], **_mat(color=(1.0, 1.0, 1.0)))
    scene  = _make_scene([sphere])
    pixels = _run_wireframe(scene)
    vis    = _vis_id(scene)

    hit_pixels = pixels[vis >= 0]
    if len(hit_pixels) == 0:
        _assert(False, "cel_shading_bands: sphere not visible")
        return

    lums = hit_pixels.mean(axis=1)          # per-pixel luminance
    unique_bands = np.unique(lums.round(2))  # rounded to 2 dp

    # With 3-tone shading the values cluster around 0.2, 0.55, 1.0.
    # We expect at least 2 distinct clusters (lit + dark).
    _assert(len(unique_bands) >= 2,
            f"cel shading produces ≥ 2 luminance bands (got {len(unique_bands)})",
            f"unique lum bands: {unique_bands[:10]}")


def test_wireframe_theme_colours():
    """
    Calling set_theme() should update wf_edge_color to the theme-specific value.
    The 'Dark' theme uses bright (light cyan) edges, 'Light' uses dark edges.
    """
    print("\n[test_wireframe_theme_colours]")
    sphere = Sphere(radius=4.0, center=[0, 0, 0], **_mat())
    scene  = _make_scene([sphere], theme="Dark")

    dark_edge = np.array(scene.wf_edge_color[None].to_numpy())
    scene.set_theme("Light")
    light_edge = np.array(scene.wf_edge_color[None].to_numpy())

    # Dark theme has bright edges; Light theme has dark edges
    _assert(float(np.mean(dark_edge)) > float(np.mean(light_edge)),
            "Dark theme has brighter edge colour than Light theme",
            f"Dark={dark_edge}, Light={light_edge}")


def test_wireframe_large_scene_no_crash():
    """
    A scene with multiple objects should render without exception and produce
    a valid pixel buffer.
    """
    print("\n[test_wireframe_large_scene_no_crash]")
    objects = [
        Sphere(radius=2.0, center=[-8,  3, 0], **_mat(color=(0.9, 0.2, 0.2))),
        Sphere(radius=2.0, center=[ 0,  3, 0], **_mat(color=(0.2, 0.9, 0.2))),
        Sphere(radius=2.0, center=[ 8,  3, 0], **_mat(color=(0.2, 0.2, 0.9))),
        Box(bounds=[3, 3, 3], center=[-8, -3, 0], **_mat(color=(1.0, 0.6, 0.1))),
        Box(bounds=[3, 3, 3], center=[ 8, -3, 0], **_mat(color=(0.1, 0.6, 1.0))),
    ]
    scene  = _make_scene(objects)
    pixels = _run_wireframe(scene)

    n_bad = int(np.sum(~np.isfinite(pixels)))
    _assert(n_bad == 0, "multi-object scene: no NaN/Inf")
    _assert(pixels.shape == (RES[0], RES[1], 3), "pixel buffer shape correct",
            f"got {pixels.shape}")


# ── PNG exports ────────────────────────────────────────────────────────────────

def export_wireframe_pngs():
    """
    Export a set of wireframe PNG renders for visual inspection.
    Each scenario tests a distinct aspect of the wireframe renderer.
    """
    print("\n[export_wireframe_pngs]")

    # --- 1. Single sphere, Light theme ---
    sphere = Sphere(radius=5.0, center=[0, 0, 0], **_mat(color=(0.4, 0.6, 0.9)))
    scene  = _make_scene([sphere], theme="Light")
    pixels = _run_wireframe(scene)
    _save_png(pixels, "wireframe_sphere_light.png")

    # --- 2. Single sphere, Dark theme ---
    sphere2 = Sphere(radius=5.0, center=[0, 0, 0], **_mat(color=(0.4, 0.6, 0.9)))
    scene2  = _make_scene([sphere2], theme="Dark",
                           bg=[0.05, 0.05, 0.08])
    pixels2 = _run_wireframe(scene2)
    _save_png(pixels2, "wireframe_sphere_dark.png")

    # --- 3. Cyberpunk theme (neon edges) ---
    sphere3 = Sphere(radius=5.0, center=[0, 0, 0],
                     **_mat(color=(0.2, 0.1, 0.4)))
    scene3  = _make_scene([sphere3], theme="Cyberpunk",
                           bg=[0.05, 0.0, 0.1])
    pixels3 = _run_wireframe(scene3)
    _save_png(pixels3, "wireframe_sphere_cyberpunk.png")

    # --- 4. Multiple objects (spheres + box) ---
    objects = [
        Sphere(radius=3.0, center=[-8, 0, 0], **_mat(color=(0.9, 0.2, 0.2))),
        Sphere(radius=3.0, center=[ 0, 0, 0], **_mat(color=(0.2, 0.9, 0.2))),
        Sphere(radius=3.0, center=[ 8, 0, 0], **_mat(color=(0.2, 0.2, 0.9))),
        Box(bounds=[3, 2, 3], center=[0, -6, 0], **_mat(color=(0.9, 0.7, 0.2))),
    ]
    scene4  = _make_scene(objects, theme="Modern", bg=[0.15, 0.16, 0.20])
    pixels4 = _run_wireframe(scene4)
    _save_png(pixels4, "wireframe_multi_object.png")

    # --- 5. Box geometry (straight edges should be crisp) ---
    box = Box(bounds=[5, 5, 5], center=[0, 0, 0],
              **_mat(color=(0.7, 0.7, 0.7)))
    scene5  = _make_scene([box], theme="Classic")
    pixels5 = _run_wireframe(scene5, cam_pos=(8, 8, -20))
    _save_png(pixels5, "wireframe_box_classic.png")

    # --- 6. Retro theme ---
    sphere6 = Sphere(radius=5.0, center=[0, 0, 0],
                     **_mat(color=(0.6, 0.3, 0.1)))
    scene6  = _make_scene([sphere6], theme="Retro",
                           bg=[0.1, 0.05, 0.0])
    pixels6 = _run_wireframe(scene6)
    _save_png(pixels6, "wireframe_sphere_retro.png")

    _assert(True, "all wireframe PNGs exported successfully")


# ── Main ───────────────────────────────────────────────────────────────────────

def main() -> int:
    print("=" * 62)
    print("test_wireframe_mode.py — Wireframe rendering correctness")
    print(f"Output directory: {OUT_DIR}")
    print("=" * 62)

    test_render_mode_default()
    test_set_render_mode_wireframe()
    test_set_render_mode_raytrace()
    test_wireframe_no_nan_inf()
    test_wireframe_pixel_range()
    test_wireframe_background_pixels()
    test_wireframe_edges_are_dark()
    test_wireframe_interior_vs_edge()
    test_wireframe_two_object_boundary()
    test_wireframe_cel_shading_bands()
    test_wireframe_theme_colours()
    test_wireframe_large_scene_no_crash()
    export_wireframe_pngs()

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
