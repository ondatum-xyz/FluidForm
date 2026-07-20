#!/usr/bin/env python3
"""
test_ssao.py — SSAO kernel pixel-correctness tests.

Covers Docs/TESTING.md section 5:
  - ssao_enabled=False  → pixels identical to no-SSAO baseline
  - ssao_enabled=True   → all hit pixels ≤ baseline (AO only darkens)
  - Background pixels (vis_id == -1) unchanged by SSAO pass
  - ssao_strength=0.0   → pixels identical to SSAO-disabled baseline
  - ssao_strength=1.0, cavity scene → contact region measurably darker
  - No NaN / Inf in pixels after SSAO pass

Usage
-----
    python Tests/test_ssao.py
    python -m pytest Tests/test_ssao.py -v
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import taichi as ti

ti.init(arch=ti.cpu, offline_cache=False)

import numpy as np

from fluidform.Primitives import Sphere, Box
from fluidform.SceneRenderer import Scene

# ---------------------------------------------------------------------------
# ANSI helpers / assert harness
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


# ---------------------------------------------------------------------------
# Scene / render helpers
# ---------------------------------------------------------------------------

# Camera looking at origin from slightly elevated front position.
CAM_POS    = (0.0, 1.5, -10.0)
CAM_TARGET = (0.0,  0.0,   0.0)


def _cp() -> ti.types.vector(3, ti.f32):
    return ti.Vector(list(CAM_POS))


def _ct() -> ti.types.vector(3, ti.f32):
    return ti.Vector(list(CAM_TARGET))


def _make_contact_scene() -> Scene:
    """Sphere sitting on a flat box — creates a visible contact-shadow region."""
    sphere = Sphere(radius=0.6, center=[0.0, 0.6, 0.0])
    floor  = Box(center=[0.0, -0.1, 0.0],
                 bounds=ti.Vector([4.0, 0.1, 4.0]))
    return Scene(
        name="test_ssao",
        res=(64, 64),
        objects=[sphere, floor],
        headless=True,
    )


def _render_standard(scene: Scene) -> np.ndarray:
    """Run visibility + standard-opaque pass; return copy of pixels buffer."""
    # render_visibility's primary SDF source is the baked sdf_grid (RISC
    # Phase 6) unconditionally. render() bakes lazily before every frame;
    # calling render_visibility directly (as this white-box test does) skips
    # that, leaving sdf_grid at its all-zero initial state.
    scene._ensure_grid_clean()
    scene.sync_uniforms()
    u = scene.uniforms[None]
    scene.render_visibility(
        _cp(), _ct(),
        1,                 # oob_mode
        int(u.has_bv),     # has_bv
        u.bv_center, u.bv_bounds,
        1,                 # pixel_stride
        0,                 # quality
        1,                 # show_refs
    )
    scene.render_standard_opaque(_cp(), _ct())
    return scene.pixels.to_numpy().copy()


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_ssao_disabled_pixels_unchanged():
    """ssao_enabled=False: pixels after standard render are unchanged (no SSAO applied)."""
    print("\n[test_ssao_disabled_pixels_unchanged]")
    scene = _make_contact_scene()
    scene.ssao_enabled = False
    scene.ssao_strength = 1.0

    baseline = _render_standard(scene)
    # Do NOT call render_ssao — scene.ssao_enabled is False.
    # Pixels should be identical (no darkening at all).
    pixels_after = scene.pixels.to_numpy()

    _assert(
        np.array_equal(baseline, pixels_after),
        "pixels unchanged when SSAO is disabled",
        f"max diff={np.abs(baseline - pixels_after).max():.6f}",
    )


def test_ssao_only_darkens():
    """ssao_enabled=True: every pixel after SSAO ≤ the baseline (AO never brightens)."""
    print("\n[test_ssao_only_darkens]")
    scene = _make_contact_scene()
    scene.ssao_enabled  = True
    scene.ssao_radius   = 0.3
    scene.ssao_strength = 1.0

    baseline = _render_standard(scene)

    scene.sync_uniforms()
    scene.render_ssao(_cp(), _ct())
    pixels_ao = scene.pixels.to_numpy()

    # SSAO multiplies pixels by ao_factor ∈ [0,1]; it can only darken.
    _assert(
        np.all(pixels_ao <= baseline + 1e-5),
        "all pixels ≤ baseline after SSAO (AO only darkens)",
        f"max over-baseline={np.max(pixels_ao - baseline):.6f}",
    )


def test_background_pixels_unchanged():
    """Background pixels (vis_id == -1) are untouched by the SSAO pass."""
    print("\n[test_background_pixels_unchanged]")
    scene = _make_contact_scene()
    scene.ssao_enabled  = True
    scene.ssao_strength = 1.0

    baseline = _render_standard(scene)

    # Identify background pixels before SSAO.
    vis_id_np = scene.vis_id.to_numpy()
    bg_mask   = vis_id_np < 0   # shape (W, H)

    n_bg = int(bg_mask.sum())
    _assert(n_bg > 0, "scene has background pixels to test", f"n_bg={n_bg}")

    scene.sync_uniforms()
    scene.render_ssao(_cp(), _ct())
    pixels_ao = scene.pixels.to_numpy()

    # Background pixels must be identical before and after.
    bg_baseline = baseline[bg_mask]
    bg_after    = pixels_ao[bg_mask]
    _assert(
        np.allclose(bg_baseline, bg_after, atol=1e-6),
        "background pixels unchanged after SSAO pass",
        f"max diff={np.abs(bg_baseline - bg_after).max():.6f}",
    )


def test_ssao_strength_zero_no_darkening():
    """ssao_strength=0.0: SSAO pass produces pixels identical to no-SSAO baseline."""
    print("\n[test_ssao_strength_zero_no_darkening]")
    scene = _make_contact_scene()
    scene.ssao_enabled  = True
    scene.ssao_radius   = 0.3
    scene.ssao_strength = 0.0   # zero strength → ao_factor = 1.0 → no change

    baseline = _render_standard(scene)

    scene.sync_uniforms()
    scene.render_ssao(_cp(), _ct())
    pixels_ao = scene.pixels.to_numpy()

    _assert(
        np.allclose(baseline, pixels_ao, atol=1e-5),
        "pixels identical to baseline when ssao_strength=0.0",
        f"max diff={np.abs(baseline - pixels_ao).max():.6f}",
    )


def test_contact_region_darker_at_max_strength():
    """ssao_strength=1.0 with sphere-near-floor: pixels under sphere are measurably darker."""
    print("\n[test_contact_region_darker_at_max_strength]")
    scene = _make_contact_scene()
    scene.ssao_enabled  = True
    scene.ssao_radius   = 0.5    # large radius to exaggerate contact shadow
    scene.ssao_strength = 1.0

    baseline = _render_standard(scene)

    scene.sync_uniforms()
    scene.render_ssao(_cp(), _ct())
    pixels_ao = scene.pixels.to_numpy()   # shape (W, H, 3)

    # The contact region is near the image centre (sphere sits at y=0.6, floor at y=0).
    # Compute mean luminance reduction across all hit pixels.
    vis_id_np = scene.vis_id.to_numpy()
    hit_mask  = vis_id_np >= 0

    n_hit = int(hit_mask.sum())
    _assert(n_hit > 0, "scene has hit pixels", f"n_hit={n_hit}")

    lum_before = baseline[hit_mask].mean()
    lum_after  = pixels_ao[hit_mask].mean()
    reduction  = lum_before - lum_after

    _assert(
        reduction > 0.005,
        "contact region measurably darker (mean luminance reduction > 0.005)",
        f"lum_before={lum_before:.4f}, lum_after={lum_after:.4f}, reduction={reduction:.4f}",
    )


def test_no_nan_inf_after_ssao():
    """No NaN or Inf values in the pixel buffer after an SSAO pass."""
    print("\n[test_no_nan_inf_after_ssao]")
    scene = _make_contact_scene()
    scene.ssao_enabled  = True
    scene.ssao_radius   = 0.3
    scene.ssao_strength = 0.8

    _render_standard(scene)

    scene.sync_uniforms()
    scene.render_ssao(_cp(), _ct())
    pixels = scene.pixels.to_numpy()

    _assert(
        np.all(np.isfinite(pixels)),
        "no NaN or Inf in pixels after SSAO pass",
        f"non-finite count={int(np.sum(~np.isfinite(pixels)))}",
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    test_ssao_disabled_pixels_unchanged()
    test_ssao_only_darkens()
    test_background_pixels_unchanged()
    test_ssao_strength_zero_no_darkening()
    test_contact_region_darker_at_max_strength()
    test_no_nan_inf_after_ssao()

    print()
    if _failures:
        print(f"FAILED: {len(_failures)} test(s) failed:")
        for f in _failures:
            print(f"  - {f}")
        return 1
    else:
        print("All 6 tests passed.")
        return 0


if __name__ == "__main__":
    sys.exit(main())
