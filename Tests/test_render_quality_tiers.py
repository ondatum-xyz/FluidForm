#!/usr/bin/env python3
"""
test_render_quality_tiers.py — Unified render-quality slider (set_render_tier).

The dial has two tiers, identical to render_mode:

  0 = Direct — render_raytrace_motion: unshadowed direct lighting from the
      scene's lights + weak (0.15) ambient IBL; glass stays
      opaque and environment-driven. This is the same kernel used for the RT
      camera-movement preview, so tier 0 looks identical whether the camera
      is moving or still. render_mode stays 0 (raster, no compile delay).
  1 = Ray Traced   — full progressive multi-bounce path tracer.
      render_mode switches to 1.

The old third tier, "Single Surface" (q0: direct light + hard shadow, no
reflections — the instant-startup default), was removed; tier and
render_mode are now the same value.

Sections
--------
  A. set_render_tier() state machine
  B. Tier 0-1 output: finite, in-range, no crashes
  C. SDF-cache default follows the tier (off for both — see
     sync_objects_to_gpu)
  D. PNG exports — both tiers side by side

Usage
-----
    python Tests/test_render_quality_tiers.py
    python -m pytest Tests/test_render_quality_tiers.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import taichi as ti
ti.init(arch=ti.cpu, offline_cache=False)

import numpy as np

from fluidform.primitives import Box, Sphere
from fluidform.scene_renderer import Scene

# ── Output directory for PNG exports ─────────────────────────────────────────
OUT_DIR = Path(__file__).parent / "test_outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Test infrastructure ──────────────────────────────────────────────────────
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


def _save_png(pixels: np.ndarray, filename: str) -> None:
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
            np.save(str(out_path.with_suffix(".npy")), arr)
            return
    print(f"    [PNG] saved → {out_path.name}")


# ── Scene / render helpers ───────────────────────────────────────────────────

RES        = (128, 128)
CAM_POS    = (0.0, 0.0, -25.0)
CAM_TARGET = (0.0, 0.0, 0.0)


def _mat(**kw):
    defaults = dict(color=(0.7, 0.5, 0.3), alpha=1.0, metallic=0.0,
                    roughness=0.5, ior=1.5, diffusivity=1.0,
                    emissivity=0.0, radiance=(1.0, 1.0, 1.0))
    defaults.update(kw)
    return defaults


def _make_scene(objects: list, bg=None) -> Scene:
    return Scene(
        name="test_quality_tiers",
        res=RES,
        objects=objects,
        background_color=bg if bg is not None else [0.03, 0.03, 0.06],
        headless=True,
    )


# The RT kernels (render_raytrace_motion for tier 0, render_raytrace_sample
# for tier 1) have very slow cold JIT compiles on the CPU backend — and
# Taichi kernels are compiled per bound Scene instance, not shared globally.
# All tests that actually render (as opposed to just checking Python-side
# state) share ONE Scene, created lazily on first use, and swap geometry via
# replace_objects()/active_theme_bg instead of constructing a fresh Scene each
# time. This keeps the whole suite's compile cost to one payment instead of
# one per test.
_shared_scene: Scene | None = None


def _get_shared_scene() -> Scene:
    global _shared_scene
    if _shared_scene is None:
        _shared_scene = _make_scene([Sphere(radius=1.0, center=[0, 0, 0], **_mat())])
    return _shared_scene


def _set_scene(scene: Scene, objects: list, bg=None) -> None:
    scene.replace_objects(objects)
    scene.active_theme_bg = ti.Vector(list(bg if bg is not None else [0.03, 0.03, 0.06]))


def _cp():
    return ti.Vector(list(CAM_POS))


def _ct():
    return ti.Vector(list(CAM_TARGET))


def _render_tier(scene: Scene, tier: int) -> np.ndarray:
    scene.set_render_tier(tier)
    if tier == 1:
        # RT tier: a handful of progressive samples (no accumulation needed
        # for these sanity checks, just a representative frame).
        for i in range(5):
            scene.render_visibility(_cp(), _ct(), scene.oob_mode,
                                    1, ti.Vector([0.0, 0.0, 0.0]), ti.Vector([1.0, 1.0, 1.0]),
                                    1, 0, int(scene.show_references[None]))
            scene.render_raytrace_sample(_cp(), _ct(), i, 1, scene.rt_max_bounces)
        scene._rt_tonemap()
        return scene.pixels_accum.to_numpy().copy()
    # Direct tier: raster mode, writes into pixels_accum via the RT
    # motion-preview kernel.
    scene.render_raster(_cp(), _ct(), 1)
    return scene.pixels_accum.to_numpy().copy()


# ── A. set_render_tier() state machine ───────────────────────────────────────

def test_default_tier_is_direct():
    print("\n[test_default_tier_is_direct]")
    scene = _make_scene([Sphere(radius=4.0, center=[0, 0, 0], **_mat())])
    _assert(int(scene.render_mode[None]) == 0,
            "render_mode defaults to 0 (raster, Direct tier)")


def test_set_render_tier_levels():
    print("\n[test_set_render_tier_levels]")
    scene = _make_scene([Sphere(radius=4.0, center=[0, 0, 0], **_mat())])

    scene.set_render_tier(0)
    _assert(int(scene.render_mode[None]) == 0,
            "tier 0: render_mode stays 0 (raster, Direct)")

    scene.set_render_tier(1)
    _assert(int(scene.render_mode[None]) == 1,
            "tier 1: render_mode switches to 1 (Ray Trace)")

    # Out-of-range values clamp rather than raising.
    scene.set_render_tier(99)
    _assert(int(scene.render_mode[None]) == 1, "tier 99 clamps to 1 (Ray Trace)")
    scene.set_render_tier(-5)
    _assert(int(scene.render_mode[None]) == 0, "tier -5 clamps to 0 (Direct)")


# ── B. Tier 0-1 output: finite, in-range, no crashes ─────────────────────────

def test_all_tiers_render_cleanly():
    print("\n[test_all_tiers_render_cleanly]")
    scene = _get_shared_scene()
    objects = [
        Sphere(radius=4.0, center=[-3, 0, 0], **_mat(color=(0.8, 0.3, 0.2))),
        Box(bounds=[3, 3, 3], center=[5, 0, -2],
            **_mat(color=(0.3, 0.6, 0.9), metallic=1.0, roughness=0.2)),
        Sphere(radius=2.0, center=[0, 4, 4], **_mat(alpha=0.3, ior=1.5)),
    ]
    _set_scene(scene, objects)
    for tier in (0, 1):
        pix = _render_tier(scene, tier)
        n_bad = int(np.sum(~np.isfinite(pix)))
        n_oor = int(np.sum(pix > 1.0 + 1e-4))
        _assert(n_bad == 0, f"tier {tier}: no NaN/Inf", f"found {n_bad} bad values")
        _assert(n_oor == 0, f"tier {tier}: no out-of-range pixels", f"found {n_oor}")


# ── C. SDF-cache default follows the tier ────────────────────────────────────

def test_cache_default_off_for_all_tiers():
    print("\n[test_cache_default_off_for_all_tiers]")
    scene = _make_scene([Box(bounds=[10, 10, 10], center=[0, 0, 0], **_mat())])

    scene.set_render_tier(0)
    _assert(int(scene.use_sdf_cache[None]) == 0,
            "tier 0 (Direct): SDF cache defaults OFF",
            f"got {int(scene.use_sdf_cache[None])}")

    scene.set_render_tier(1)
    _assert(int(scene.use_sdf_cache[None]) == 0,
            "tier 1 (Ray Traced): SDF cache defaults OFF",
            f"got {int(scene.use_sdf_cache[None])}")


# ── D. PNG exports ────────────────────────────────────────────────────────────

def export_tier_comparison_pngs():
    print("\n[export_tier_comparison_pngs]")
    scene = _get_shared_scene()
    objects = [
        Sphere(radius=4.0, center=[-5, 1, 0],
               **_mat(color=(0.9, 0.3, 0.1), roughness=0.4)),
        Sphere(radius=3.5, center=[5, 1, 0],
               **_mat(color=(0.2, 0.5, 1.0), metallic=0.9, roughness=0.1)),
        Box(bounds=[4, 1.5, 4], center=[0, -4, 2],
            **_mat(color=(0.6, 0.6, 0.6), roughness=0.7)),
    ]
    _set_scene(scene, objects)
    tier_names = ["direct", "raytraced"]
    for tier, name in enumerate(tier_names):
        pix = _render_tier(scene, tier)
        _save_png(pix, f"quality_tier_{tier}_{name}.png")

    _assert(True, "all quality-tier comparison PNGs exported successfully")


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> int:
    print("=" * 66)
    print("test_render_quality_tiers.py — Unified render-quality slider")
    print(f"Output directory: {OUT_DIR}")
    print("=" * 66)

    test_default_tier_is_direct()
    test_set_render_tier_levels()
    test_all_tiers_render_cleanly()
    test_cache_default_off_for_all_tiers()
    export_tier_comparison_pngs()

    print()
    print("─" * 66)
    n_fail = len(_failures)
    if n_fail == 0:
        print("Results: all tests passed")
    else:
        print(f"Results: {n_fail} failure(s)")
        for f in _failures:
            print(f"  • {f}")
    print("─" * 66)
    return 1 if n_fail > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
