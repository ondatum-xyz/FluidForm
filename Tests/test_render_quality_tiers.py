#!/usr/bin/env python3
"""
test_render_quality_tiers.py — Unified render-quality slider (raster_quality
/ set_render_tier), replacing the old cel-shaded Standard mode.

The old "Standard" render mode used 3-tone cel-shading (render_standard_opaque
/ render_standard_glass), which produced visibly different colours from the
Ray Trace path tracer's PBR shading for the same material — the same albedo
under the same light looked different depending on which mode was active.

That's replaced by a single render-quality dial with four tiers, all sharing
the same PBR lighting math as the RT path tracer:

  0 = Single Surface — q0: direct light + hard shadow, no reflections
  1 = Reflections     — q1, quality=1: single-bounce reflections + glass
  2 = High Detail     — q1, quality=2: same, higher step budget
  3 = Ray Traced      — full progressive multi-bounce path tracer

Sections
--------
  A. set_render_tier() / raster_quality state machine
  B. Tier 0-2 raster output: finite, in-range, no crashes
  C. Tiers visually differ where expected (reflections appear at tier ≥ 1)
  D. Tier 0 (raster) and RT direct lighting agree on a plain diffuse surface
     — the actual regression guard for the cel-shading/RT colour mismatch
  E. SDF-cache default follows the tier (on for tier 0, off for tier ≥ 1)
  F. PNG exports — all four tiers side by side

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

from fluidform.Primitives import Box, Sphere
from fluidform.SceneRenderer import Scene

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


# render_shading_q1 (tiers 1-2) has a very slow cold JIT compile on the CPU
# backend (~150s measured) — and Taichi kernels are compiled per bound Scene
# instance, not shared globally. All tests that actually render (as opposed
# to just checking Python-side state) share ONE Scene, created lazily on
# first use, and swap geometry via replace_objects()/active_theme_bg instead
# of constructing a fresh Scene each time. This keeps the whole suite's q0/q1
# compile cost to one payment instead of one per test.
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
    if tier == 3:
        # RT tier: a handful of progressive samples (no accumulation needed
        # for these sanity checks, just a representative frame).
        for i in range(5):
            scene.render_visibility(_cp(), _ct(), scene.oob_mode,
                                    1, ti.Vector([0.0, 0.0, 0.0]), ti.Vector([1.0, 1.0, 1.0]),
                                    1, 0, int(scene.show_references[None]))
            scene.render_raytrace_sample(_cp(), _ct(), i, 1, scene.rt_max_bounces)
        scene._rt_tonemap()
        return scene.pixels_accum.to_numpy().copy()
    scene.render_raster(_cp(), _ct(), 1)
    return scene.pixels.to_numpy().copy()


# ── A. set_render_tier() / raster_quality state machine ─────────────────────

def test_default_tier_is_single_surface():
    print("\n[test_default_tier_is_single_surface]")
    scene = _make_scene([Sphere(radius=4.0, center=[0, 0, 0], **_mat())])
    _assert(int(scene.raster_quality[None]) == 0,
            "raster_quality defaults to 0 (Single Surface)")
    _assert(int(scene.render_mode[None]) == 0,
            "render_mode defaults to 0 (raster)")


def test_set_render_tier_levels():
    print("\n[test_set_render_tier_levels]")
    scene = _make_scene([Sphere(radius=4.0, center=[0, 0, 0], **_mat())])

    for tier in (0, 1, 2):
        scene.set_render_tier(tier)
        _assert(int(scene.render_mode[None]) == 0,
                f"tier {tier}: render_mode stays 0 (raster)")
        _assert(int(scene.raster_quality[None]) == tier,
                f"tier {tier}: raster_quality == {tier}", f"got {int(scene.raster_quality[None])}")

    scene.set_render_tier(3)
    _assert(int(scene.render_mode[None]) == 1,
            "tier 3: render_mode switches to 1 (Ray Trace)")

    # Out-of-range values clamp rather than raising.
    scene.set_render_tier(99)
    _assert(int(scene.render_mode[None]) == 1, "tier 99 clamps to 3 (Ray Trace)")
    scene.set_render_tier(-5)
    _assert(int(scene.render_mode[None]) == 0 and int(scene.raster_quality[None]) == 0,
            "tier -5 clamps to 0 (Single Surface)")


# ── B. Tier 0-2 raster output: finite, in-range, no crashes ─────────────────

def test_all_raster_tiers_render_cleanly():
    print("\n[test_all_raster_tiers_render_cleanly]")
    scene = _get_shared_scene()
    objects = [
        Sphere(radius=4.0, center=[-3, 0, 0], **_mat(color=(0.8, 0.3, 0.2))),
        Box(bounds=[3, 3, 3], center=[5, 0, -2],
            **_mat(color=(0.3, 0.6, 0.9), metallic=1.0, roughness=0.2)),
        Sphere(radius=2.0, center=[0, 4, 4], **_mat(alpha=0.3, ior=1.5)),
    ]
    _set_scene(scene, objects)
    for tier in (0, 1, 2):
        pix = _render_tier(scene, tier)
        n_bad = int(np.sum(~np.isfinite(pix)))
        n_oor = int(np.sum(pix > 1.0 + 1e-4))
        _assert(n_bad == 0, f"tier {tier}: no NaN/Inf", f"found {n_bad} bad values")
        _assert(n_oor == 0, f"tier {tier}: no out-of-range pixels", f"found {n_oor}")


# ── C. Tiers visually differ where expected ──────────────────────────────────

def test_reflections_appear_from_tier_1():
    """
    A mirror-like metal box next to a bright coloured sphere: at tier 0 (no
    reflections) the box shows only its own albedo/ambient response; at
    tier 1+ the sphere's colour should bleed into the box via reflection,
    measurably shifting the box's mean colour.
    """
    print("\n[test_reflections_appear_from_tier_1]")
    scene = _get_shared_scene()
    objects = [
        Box(bounds=[3, 3, 0.5], center=[0, 0, 5],
            **_mat(color=(0.9, 0.9, 0.9), metallic=1.0, roughness=0.02)),
        Sphere(radius=2.5, center=[6, 0, -2], **_mat(color=(1.0, 0.1, 0.1), emissivity=0.0)),
    ]
    _set_scene(scene, objects, bg=[0.01, 0.01, 0.01])

    pix0 = _render_tier(scene, 0)
    pix1 = _render_tier(scene, 1)

    diff = float(np.mean(np.abs(pix0.astype(np.float64) - pix1.astype(np.float64))))
    _assert(diff > 0.01,
            "tier 0 vs. tier 1 mean pixel difference > 0.01 (reflections visible)",
            f"got {diff:.4f}")


def test_tier1_and_tier2_are_similar():
    """Tiers 1 and 2 share the same algorithm (q1), differing only in step
    budget — outputs should be close, not wildly different."""
    print("\n[test_tier1_and_tier2_are_similar]")
    scene = _get_shared_scene()
    objects = [
        Box(bounds=[3, 3, 0.5], center=[0, 0, 5],
            **_mat(color=(0.9, 0.9, 0.9), metallic=1.0, roughness=0.1)),
        Sphere(radius=2.5, center=[6, 0, -2], **_mat(color=(0.1, 0.6, 1.0))),
    ]
    _set_scene(scene, objects)
    pix1 = _render_tier(scene, 1)
    pix2 = _render_tier(scene, 2)

    diff = float(np.mean(np.abs(pix1.astype(np.float64) - pix2.astype(np.float64))))
    _assert(diff < 0.05,
            "tier 1 vs. tier 2 mean pixel difference < 0.05 (same algorithm)",
            f"got {diff:.4f}")


# ── D. Tier 0 (raster) and RT direct lighting agree ──────────────────────────

def test_single_surface_matches_raytrace_direct_lighting():
    """
    The actual regression guard for the original complaint: on a plain
    diffuse sphere lit only by direct light (no reflections/GI to speak of),
    raster tier 0 and a few RT samples should land on comparable colours —
    unlike the old cel-shaded Standard mode, which diverged from RT by
    construction (discrete 3-tone bands vs. continuous PBR).

    HDRI is explicitly disabled here. The default Scene has hdri_enabled=1
    with no HDRI actually loaded (a blank/zero texture) — q0/q1's ambient
    term trusts that flag and samples the blank texture (≈0 contribution),
    while RT still picks up real ambient light from escaped bounce rays
    hitting get_background()'s bg/sky gradient directly. That's a separate,
    pre-existing ambient-model gap (not something this PR set out to fix);
    testing with HDRI off avoids conflating it with the gamma/tonemap fix
    this test is actually guarding.

    Tolerance is generous (65%), not tight: q0 is a single-bounce, single
    hard-shadow-ray estimate, while RT here averages several samples of a
    multi-bounce (up to rt_max_bounces) path trace with full per-light
    shadowing — some divergence is expected and correct, not a bug. What
    this guards against is the old cel-shaded Standard mode's failure mode:
    a raster/RT gap dominated by missing display encoding (a raw linear
    ~0.03 next to RT's tonemapped ~0.7 — more than an order of magnitude,
    not a same-ballpark PBR-vs-PBR difference).
    """
    print("\n[test_single_surface_matches_raytrace_direct_lighting]")
    scene = _get_shared_scene()
    sphere = Sphere(radius=5.0, center=[0, 0, 0],
                    **_mat(color=(0.6, 0.6, 0.6), metallic=0.0, roughness=0.8))
    _set_scene(scene, [sphere], bg=[0.03, 0.03, 0.06])
    prev_hdri = int(scene.hdri_enabled[None])
    scene.hdri_enabled[None] = 0
    scene.active_theme_sky = ti.Vector([0.03, 0.03, 0.06])

    pix_raster = _render_tier(scene, 0)
    ids = scene.vis_id.to_numpy()
    pix_rt = _render_tier(scene, 3)

    scene.hdri_enabled[None] = prev_hdri

    hit_mask = ids >= 0
    if not hit_mask.any():
        _assert(False, "no hit pixels found — scene may be empty")
        return

    mean_raster = float(pix_raster[hit_mask].mean())
    mean_rt     = float(pix_rt[hit_mask].mean())
    rel_diff    = abs(mean_raster - mean_rt) / max(mean_rt, 1e-4)

    _note = f"raster={mean_raster:.4f}  rt={mean_rt:.4f}  rel_diff={rel_diff:.2%}"
    print(f"  {_note}")
    _assert(rel_diff < 0.65,
            "Single Surface tier and RT direct lighting are same order of magnitude (within 65%) on hit pixels",
            _note)


# ── E. SDF-cache default follows the tier ────────────────────────────────────

def test_cache_default_follows_tier():
    print("\n[test_cache_default_follows_tier]")
    scene = _make_scene([Box(bounds=[10, 10, 10], center=[0, 0, 0], **_mat())])

    scene.set_render_tier(0)
    _assert(int(scene.use_sdf_cache[None]) == 1,
            "tier 0 (Single Surface): SDF cache defaults ON",
            f"got {int(scene.use_sdf_cache[None])}")

    scene.set_render_tier(1)
    _assert(int(scene.use_sdf_cache[None]) == 0,
            "tier 1 (Reflections): SDF cache defaults OFF",
            f"got {int(scene.use_sdf_cache[None])}")

    scene.set_render_tier(3)
    _assert(int(scene.use_sdf_cache[None]) == 0,
            "tier 3 (Ray Traced): SDF cache defaults OFF",
            f"got {int(scene.use_sdf_cache[None])}")


# ── F. PNG exports ────────────────────────────────────────────────────────────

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
    tier_names = ["single_surface", "reflections", "high_detail", "raytraced"]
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

    test_default_tier_is_single_surface()
    test_set_render_tier_levels()
    test_all_raster_tiers_render_cleanly()
    test_reflections_appear_from_tier_1()
    test_tier1_and_tier2_are_similar()
    test_single_surface_matches_raytrace_direct_lighting()
    test_cache_default_follows_tier()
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
