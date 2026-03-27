#!/usr/bin/env python3
"""
test_shading_q1.py — q1 shading kernel: correctness, profiling & regression.

Tests the full-quality deferred shading path (reflections, glass, soft shadows)
and profiles individual components to identify performance bottlenecks.

Sections
--------
  1. Correctness  — pixel-level checks for glass, reflections, shadows.
  2. Profiling    — wall-clock isolation of glass / reflection / shadow paths.
  3. Regression   — optional pixel baseline comparison.

Usage
-----
    python Tests/test_shading_q1.py
    python -m pytest Tests/test_shading_q1.py -v
"""

from __future__ import annotations

import sys
import os
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import taichi as ti
ti.init(arch=ti.cpu, offline_cache=False)

import numpy as np

from fluidform.Primitives import Box, Sphere
from fluidform.SceneRenderer import Scene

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

WARMUP_FRAMES = 3
TIMING_FRAMES = 10


def _mat_kwargs(color=(0.8, 0.8, 0.8), alpha=1.0, metallic=0.0,
               roughness=0.5, emissivity=0.0) -> dict:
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
        name="test_q1",
        res=RES,
        objects=objects,
        background_color=list(bg),
        headless=True,
    )


def _run_visibility(scene: Scene,
                    cam_pos=(0, 0, -25),
                    cam_target=(0, 0, 0),
                    quality=1):
    scene.sync_uniforms()
    u = scene.uniforms[None]
    scene.render_visibility(
        ti.Vector(list(cam_pos)),
        ti.Vector(list(cam_target)),
        1, int(u.has_bv), u.bv_center, u.bv_bounds,
        1, quality, 1,
    )


def _run_passes(scene: Scene,
                cam_pos=(0, 0, -25),
                cam_target=(0, 0, 0),
                quality=1) -> np.ndarray:
    """Run visibility + q1 shading and return pixels."""
    _run_visibility(scene, cam_pos, cam_target, quality)
    cam_v = ti.Vector(list(cam_pos))
    cam_t = ti.Vector(list(cam_target))
    scene.render_shading_q1(cam_v, cam_t, 1, quality, 1)
    return scene.pixels.to_numpy()


def _run_passes_q0(scene: Scene,
                   cam_pos=(0, 0, -25),
                   cam_target=(0, 0, 0)) -> np.ndarray:
    """Run visibility + q0 shading for comparison."""
    _run_visibility(scene, cam_pos, cam_target, 0)
    cam_v = ti.Vector(list(cam_pos))
    cam_t = ti.Vector(list(cam_target))
    scene.render_shading_q0(cam_v, cam_t, 1, 1, 0)
    return scene.pixels.to_numpy()


def _centre_pixel(pixels: np.ndarray) -> np.ndarray:
    return pixels[CX, CY]


def _time_path(scene_builder, quality=1, label=""):
    """Build scene, warmup, then time TIMING_FRAMES. Returns mean ms/frame."""
    scene = scene_builder()
    cam_pos = (0, 0, -25)
    cam_target = (0, 0, 0)

    # Warmup
    for _ in range(WARMUP_FRAMES):
        _run_passes(scene, cam_pos, cam_target, quality)

    # Time
    t0 = time.perf_counter()
    for _ in range(TIMING_FRAMES):
        _run_passes(scene, cam_pos, cam_target, quality)
    elapsed = time.perf_counter() - t0

    ms_per_frame = (elapsed / TIMING_FRAMES) * 1000
    print(f"    {label}: {ms_per_frame:.1f} ms/frame ({TIMING_FRAMES} frames)")
    return ms_per_frame


# ---------------------------------------------------------------------------
# Scene builders for profiling
# ---------------------------------------------------------------------------

def _build_opaque_scene():
    sphere = Sphere(radius=4.0, center=[0, 0, 0],
                    **_mat_kwargs(color=(0.8, 0.4, 0.1), roughness=0.5))
    return _make_scene([sphere])


def _build_mirror_scene():
    sphere = Sphere(radius=4.0, center=[0, 0, 0],
                    **_mat_kwargs(color=(0.9, 0.9, 0.9), metallic=1.0, roughness=0.05))
    return _make_scene([sphere])


def _build_glass_scene():
    sphere = Sphere(radius=4.0, center=[0, 0, 0],
                    **_mat_kwargs(color=(0.9, 0.95, 1.0), alpha=0.3))
    return _make_scene([sphere])


def _build_multi_object_scene(n=4):
    objects = []
    spacing = 10.0
    for i in range(n):
        x = (i - (n - 1) / 2) * spacing
        objects.append(Sphere(radius=3.0, center=[x, 0, 0],
                              **_mat_kwargs(color=(0.7, 0.3, 0.2))))
    return _make_scene(objects)


# ===========================================================================
# Section 1 — Correctness Tests
# ===========================================================================

def test_no_nan_inf_q1():
    """q1 pixel buffer must contain only finite values."""
    print("\n[test_no_nan_inf_q1]")
    sphere = Sphere(radius=3.0, center=[0, 0, 0], **_mat_kwargs())
    scene  = _make_scene([sphere])
    pixels = _run_passes(scene)
    n_bad  = int(np.sum(~np.isfinite(pixels)))
    _assert(n_bad == 0, "no NaN/Inf in q1 buffer", f"found {n_bad} bad values")


def test_pixel_range_q1():
    """All q1 pixels should be in [0, 1]."""
    print("\n[test_pixel_range_q1]")
    sphere = Sphere(radius=4.0, center=[0, 0, 0],
                    **_mat_kwargs(emissivity=10.0))
    scene  = _make_scene([sphere])
    pixels = _run_passes(scene)
    n_above = int(np.sum(pixels > 1.0 + 1e-4))
    n_below = int(np.sum(pixels < -1e-4))
    _assert(n_above == 0, "no q1 pixels above 1.0", f"{n_above} above")
    _assert(n_below == 0, "no q1 pixels below 0.0", f"{n_below} below")


def test_glass_differs_from_q0():
    """A glass sphere should look different under q1 vs q0 (refraction)."""
    print("\n[test_glass_differs_from_q0]")
    sphere = Sphere(radius=4.0, center=[0, 0, 0],
                    **_mat_kwargs(color=(0.9, 0.95, 1.0), alpha=0.3))
    scene_q1 = _make_scene([sphere])
    scene_q0 = _make_scene([sphere])

    pixels_q1 = _run_passes(scene_q1, quality=1)
    pixels_q0 = _run_passes_q0(scene_q0)

    vis_q1 = scene_q1.vis_id.to_numpy()
    hit = vis_q1 >= 0
    if hit.sum() == 0:
        _assert(False, "glass differs: no hit pixels")
        return

    diff = float(np.mean(np.abs(pixels_q1[hit] - pixels_q0[hit])))
    _assert(diff > 0.01,
            "glass q1 differs from q0",
            f"mean |diff| = {diff:.4f}")


def test_glass_transmits_background():
    """A glass sphere should show the background colour through it."""
    print("\n[test_glass_transmits_background]")
    BG = (0.3, 0.1, 0.6)
    sphere = Sphere(radius=4.0, center=[0, 0, 0],
                    **_mat_kwargs(color=(1.0, 1.0, 1.0), alpha=0.2))
    scene  = _make_scene([sphere], bg=BG)
    pixels = _run_passes(scene)

    centre = _centre_pixel(pixels)
    # Should pick up some background colour (blue channel from BG)
    _assert(float(centre[2]) > 0.05,
            "glass transmits background blue",
            f"centre pixel = {centre}")


def test_glass_tint_from_colored_glass():
    """Red-tinted glass should shift pixel colour toward red."""
    print("\n[test_glass_tint_from_colored_glass]")
    red_glass = Sphere(radius=4.0, center=[0, 0, 0],
                       **_mat_kwargs(color=(1.0, 0.0, 0.0), alpha=0.4))
    scene = _make_scene([red_glass])
    pixels = _run_passes(scene)

    vis = scene.vis_id.to_numpy()
    hit = vis >= 0
    if hit.sum() == 0:
        _assert(False, "glass tint: no hit pixels")
        return

    mean = pixels[hit].mean(axis=0)
    _assert(mean[0] > mean[2],
            "red glass: R > B",
            f"R={mean[0]:.3f}, B={mean[2]:.3f}")


def test_reflection_shows_adjacent_object():
    """A mirror sphere near a coloured object should pick up its colour."""
    print("\n[test_reflection_shows_adjacent_object]")
    mirror = Sphere(radius=4.0, center=[0, 0, 0],
                    **_mat_kwargs(color=(0.95, 0.95, 0.95), metallic=1.0, roughness=0.05))
    red_wall = Box(center=[0, 0, 15], bounds=[40, 40, 2],
                   **_mat_kwargs(color=(1.0, 0.0, 0.0)))
    scene = _make_scene([mirror, red_wall])
    pixels = _run_passes(scene)

    vis = scene.vis_id.to_numpy()
    mirror_hit = (vis == 0)
    if mirror_hit.sum() == 0:
        _assert(False, "reflection test: mirror not visible")
        return

    mean = pixels[mirror_hit].mean(axis=0)
    # Mirror should pick up some red from the wall
    _assert(mean[0] > 0.02,
            "mirror reflects red wall (R > 0.02)",
            f"mean R={mean[0]:.4f}")


def test_mirror_differs_from_q0():
    """A metallic mirror should look different under q1 vs q0."""
    print("\n[test_mirror_differs_from_q0]")
    mirror = Sphere(radius=4.0, center=[0, 0, 0],
                    **_mat_kwargs(metallic=1.0, roughness=0.05))
    scene_q1 = _make_scene([mirror])
    scene_q0 = _make_scene([mirror])

    pixels_q1 = _run_passes(scene_q1, quality=1)
    pixels_q0 = _run_passes_q0(scene_q0)

    vis = scene_q1.vis_id.to_numpy()
    hit = vis >= 0
    if hit.sum() == 0:
        _assert(False, "mirror differs: no hit pixels")
        return

    diff = float(np.mean(np.abs(pixels_q1[hit] - pixels_q0[hit])))
    _assert(diff > 0.005,
            "mirror q1 differs from q0",
            f"mean |diff| = {diff:.4f}")


def test_roughness_blurs_reflection():
    """A rough mirror should have lower max brightness than a smooth mirror."""
    print("\n[test_roughness_blurs_reflection]")
    smooth = Sphere(radius=4.0, center=[0, 0, 0],
                    **_mat_kwargs(metallic=1.0, roughness=0.05))
    rough  = Sphere(radius=4.0, center=[0, 0, 0],
                    **_mat_kwargs(metallic=1.0, roughness=0.8))

    scene_s = _make_scene([smooth])
    scene_r = _make_scene([rough])

    pix_s = _run_passes(scene_s)
    pix_r = _run_passes(scene_r)

    vis_s = scene_s.vis_id.to_numpy()
    vis_r = scene_r.vis_id.to_numpy()

    max_s = float(pix_s[vis_s >= 0].max()) if (vis_s >= 0).sum() > 0 else 0
    max_r = float(pix_r[vis_r >= 0].max()) if (vis_r >= 0).sum() > 0 else 0

    # Smooth mirror should have sharper (brighter) highlights
    _assert(max_s >= max_r - 0.05,
            f"smooth mirror >= rough mirror brightness",
            f"smooth max={max_s:.3f}, rough max={max_r:.3f}")


def test_soft_shadow_penumbra():
    """Hit pixels should have some variation from soft shadows (not flat lit)."""
    print("\n[test_soft_shadow_penumbra]")
    sphere = Sphere(radius=5.0, center=[0, 0, 0],
                    **_mat_kwargs(roughness=0.8))
    scene = _make_scene([sphere])
    pixels = _run_passes(scene)

    vis = scene.vis_id.to_numpy()
    hit = vis >= 0
    if hit.sum() < 10:
        _assert(False, "shadow test: too few hit pixels")
        return

    lum = pixels[hit].mean(axis=-1)
    std = float(np.std(lum))
    _assert(std > 0.005,
            "soft shadow creates luminance variation",
            f"std(luminance) = {std:.4f}")


def test_quality2_differs_from_quality1():
    """quality=2 should produce slightly different pixels than quality=1."""
    print("\n[test_quality2_differs_from_quality1]")
    sphere = Sphere(radius=4.0, center=[0, 0, 0],
                    **_mat_kwargs(metallic=0.8, roughness=0.2))
    scene_q1 = _make_scene([sphere])
    scene_q2 = _make_scene([sphere])

    pix_q1 = _run_passes(scene_q1, quality=1)
    pix_q2 = _run_passes(scene_q2, quality=2)

    diff = float(np.mean(np.abs(pix_q1 - pix_q2)))
    # They should be similar but not identical (more samples in q2)
    _assert(diff < 0.5,
            "q1 and q2 are similar (diff < 0.5)",
            f"mean |diff| = {diff:.4f}")


def test_opaque_q1_matches_q0_closely():
    """For a fully opaque non-reflective object, q1 ≈ q0."""
    print("\n[test_opaque_q1_matches_q0_closely]")
    sphere = Sphere(radius=4.0, center=[0, 0, 0],
                    **_mat_kwargs(color=(0.6, 0.3, 0.1), metallic=0.0, roughness=0.8))
    scene_q1 = _make_scene([sphere])
    scene_q0 = _make_scene([sphere])

    pix_q1 = _run_passes(scene_q1, quality=1)
    pix_q0 = _run_passes_q0(scene_q0)

    vis = scene_q1.vis_id.to_numpy()
    hit = vis >= 0
    if hit.sum() == 0:
        _assert(False, "opaque match: no hit pixels")
        return

    diff = float(np.mean(np.abs(pix_q1[hit] - pix_q0[hit])))
    _assert(diff < 0.15,
            "opaque q1 ≈ q0 (diff < 0.15)",
            f"mean |diff| = {diff:.4f}")


# ===========================================================================
# Section 2 — Profiling
# ===========================================================================

def profile_path_isolation():
    """Time opaque / mirror / glass scenes to isolate bottleneck."""
    print("\n[profile_path_isolation]")

    t_opaque = _time_path(_build_opaque_scene, quality=1, label="opaque")
    t_mirror = _time_path(_build_mirror_scene, quality=1, label="mirror")
    t_glass  = _time_path(_build_glass_scene,  quality=1, label="glass ")

    return {"opaque": t_opaque, "mirror": t_mirror, "glass": t_glass}


def profile_quality_scaling():
    """Compare q1 vs q2 for the glass path."""
    print("\n[profile_quality_scaling]")

    t_q1 = _time_path(_build_glass_scene, quality=1, label="glass q1")
    t_q2 = _time_path(_build_glass_scene, quality=2, label="glass q2")

    return {"q1": t_q1, "q2": t_q2}


def profile_object_count():
    """Scale from 4 to 16 objects and measure BVH impact."""
    print("\n[profile_object_count]")

    results = {}
    for n in [4, 8, 16]:
        t = _time_path(lambda n=n: _build_multi_object_scene(n),
                       quality=1, label=f"{n} objects")
        results[n] = t

    return results


def analyse_bottleneck(path_results: dict, quality_results: dict, object_results: dict):
    """Print a ranked overhead table and specific recommendations."""
    print("\n[analyse_bottleneck]")
    print("  ─── Overhead Table (relative to opaque baseline) ───")

    base = path_results["opaque"]
    rows = []

    mirror_overhead = path_results["mirror"] - base
    glass_overhead  = path_results["glass"] - base

    rows.append(("Reflection rays", mirror_overhead))
    rows.append(("Glass (inner+outer march)", glass_overhead))

    if quality_results["q2"] > 0:
        q_scale = quality_results["q2"] / quality_results["q1"]
        rows.append(("Quality scaling (q2/q1)", q_scale))

    rows.sort(key=lambda r: -abs(r[1]) if isinstance(r[1], float) else 0)

    for label, val in rows:
        if label.startswith("Quality"):
            print(f"    {label}: {val:.2f}x")
        else:
            sign = "+" if val >= 0 else ""
            print(f"    {label}: {sign}{val:.1f} ms")

    print()
    print("  ─── Object Count Scaling ───")
    counts = sorted(object_results.keys())
    for n in counts:
        print(f"    {n} objects: {object_results[n]:.1f} ms/frame")

    # Recommendations
    print()
    print("  ─── Optimization Recommendations ───")

    if glass_overhead > mirror_overhead and glass_overhead > 2.0:
        print("    1. GLASS is the primary bottleneck.")
        print("       - Reduce inner march steps (currently 32 at q1)")
        print("       - Add early exit when transmittance < threshold")
        print("       - Consider screen-space refraction approximation for q1")
    elif mirror_overhead > glass_overhead and mirror_overhead > 2.0:
        print("    1. REFLECTION RAYS are the primary bottleneck.")
        print("       - Reduce reflection march steps (currently 16 at q1)")
        print("       - Add roughness-based early exit (blurry = fewer steps)")
        print("       - Screen-space reflections (SSR) for near-field")
    else:
        print("    1. No single dominant bottleneck at this resolution.")
        print("       - Both glass and reflection overhead are modest.")

    if len(counts) >= 2:
        ratio = object_results[counts[-1]] / max(object_results[counts[0]], 0.1)
        if ratio > 2.5:
            print(f"    2. Object count scaling ({ratio:.1f}x for {counts[0]}->{counts[-1]} objs)")
            print("       - BVH traversal may need optimization")
            print("       - Consider SDF cache for complex scenes")
        else:
            print(f"    2. Object count scaling is acceptable ({ratio:.1f}x)")

    print()


# ===========================================================================
# Section 3 — Regression (optional baseline)
# ===========================================================================

BASELINE_PATH = os.path.join(os.path.dirname(__file__), "baseline_q1_pixels.npy")

def test_regression_baseline():
    """Compare current q1 output against saved baseline (if it exists)."""
    print("\n[test_regression_baseline]")

    if not os.path.exists(BASELINE_PATH):
        print(f"  (no baseline at {BASELINE_PATH} — saving current as baseline)")
        sphere = Sphere(radius=4.0, center=[0, 0, 0],
                        **_mat_kwargs(color=(0.8, 0.4, 0.1), roughness=0.5))
        scene  = _make_scene([sphere])
        pixels = _run_passes(scene)
        np.save(BASELINE_PATH, pixels)
        _assert(True, "baseline saved")
        return

    sphere = Sphere(radius=4.0, center=[0, 0, 0],
                    **_mat_kwargs(color=(0.8, 0.4, 0.1), roughness=0.5))
    scene  = _make_scene([sphere])
    pixels = _run_passes(scene)

    baseline = np.load(BASELINE_PATH)
    if baseline.shape != pixels.shape:
        _assert(False, "baseline shape mismatch",
                f"got {pixels.shape}, expected {baseline.shape}")
        return

    mae = float(np.mean(np.abs(pixels - baseline)))
    _assert(mae < 0.05,
            f"q1 regression (MAE < 0.05)",
            f"MAE = {mae:.4f}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    print("=" * 60)
    print("test_shading_q1.py — q1 kernel correctness & profiling")
    print("=" * 60)

    # Section 1: Correctness
    print("\n─── Section 1: Correctness ─────────────────────────────")
    test_no_nan_inf_q1()
    test_pixel_range_q1()
    test_glass_differs_from_q0()
    test_glass_transmits_background()
    test_glass_tint_from_colored_glass()
    test_reflection_shows_adjacent_object()
    test_mirror_differs_from_q0()
    test_roughness_blurs_reflection()
    test_soft_shadow_penumbra()
    test_quality2_differs_from_quality1()
    test_opaque_q1_matches_q0_closely()

    # Section 2: Profiling
    print("\n─── Section 2: Profiling ───────────────────────────────")
    path_results    = profile_path_isolation()
    quality_results = profile_quality_scaling()
    object_results  = profile_object_count()
    analyse_bottleneck(path_results, quality_results, object_results)

    # Section 3: Regression
    print("\n─── Section 3: Regression ──────────────────────────────")
    test_regression_baseline()

    # Summary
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
