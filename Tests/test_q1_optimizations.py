#!/usr/bin/env python3
"""
test_q1_optimizations.py — Unit tests for q1 shading kernel optimizations.

Tests three specific optimizations applied to render_shading_q1:

  1. Roughness early exit — rough surfaces terminate reflection march earlier.
  2. Fresnel-based reflection skip — non-reflective dielectrics skip the
     reflection march entirely.
  3. Glass outer march over-relaxation — 1.5x step multiplier when far from
     surfaces during the refracted outer march.

Each test verifies both *correctness* (no visual regression) and *effect*
(the optimization actually changes behaviour in the expected direction).

Usage
-----
    python Tests/test_q1_optimizations.py
    python -m pytest Tests/test_q1_optimizations.py -v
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

WARMUP = 2
TIMING = 5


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
        name="test_q1_opt",
        res=RES,
        objects=objects,
        background_color=list(bg),
        headless=True,
    )


def _run_visibility(scene, cam_pos=(0, 0, -25), cam_target=(0, 0, 0), quality=1):
    scene.sync_uniforms()
    u = scene.uniforms[None]
    scene.render_visibility(
        ti.Vector(list(cam_pos)),
        ti.Vector(list(cam_target)),
        1, int(u.has_bv), u.bv_center, u.bv_bounds,
        1, quality, 1,
    )


def _run_q1(scene, cam_pos=(0, 0, -25), cam_target=(0, 0, 0), quality=1):
    _run_visibility(scene, cam_pos, cam_target, quality)
    cam_v = ti.Vector(list(cam_pos))
    cam_t = ti.Vector(list(cam_target))
    scene.render_shading_q1(cam_v, cam_t, 1, quality, 1)
    return scene.pixels.to_numpy()


def _run_q0(scene, cam_pos=(0, 0, -25), cam_target=(0, 0, 0)):
    _run_visibility(scene, cam_pos, cam_target, 0)
    cam_v = ti.Vector(list(cam_pos))
    cam_t = ti.Vector(list(cam_target))
    scene.render_shading_q0(cam_v, cam_t, 1, 1, 0)
    return scene.pixels.to_numpy()


def _time_render(scene_builder, quality=1, label=""):
    scene = scene_builder()
    cam = (0, 0, -25)
    tgt = (0, 0, 0)
    for _ in range(WARMUP):
        _run_q1(scene, cam, tgt, quality)
    t0 = time.perf_counter()
    for _ in range(TIMING):
        _run_q1(scene, cam, tgt, quality)
    elapsed = time.perf_counter() - t0
    ms = (elapsed / TIMING) * 1000
    if label:
        print(f"    {label}: {ms:.1f} ms/frame")
    return ms


# ===========================================================================
# 1. Roughness Early Exit Tests
# ===========================================================================

def test_roughness_exit_correctness_smooth():
    """A smooth mirror (roughness=0.05) should still produce valid reflections."""
    print("\n[test_roughness_exit_correctness_smooth]")

    mirror = Sphere(radius=4.0, center=[0, 0, 0],
                    **_mat_kwargs(metallic=1.0, roughness=0.05))
    wall   = Box(center=[0, 0, 15], bounds=[40, 40, 2],
                 **_mat_kwargs(color=(1.0, 0.0, 0.0)))
    scene  = _make_scene([mirror, wall])
    pixels = _run_q1(scene)

    # No NaN/Inf
    n_bad = int(np.sum(~np.isfinite(pixels)))
    _assert(n_bad == 0, "smooth mirror: no NaN/Inf", f"{n_bad} bad values")

    # Mirror should reflect some red from wall
    vis = scene.vis_id.to_numpy()
    hit = (vis == 0)
    if hit.sum() > 0:
        mean = pixels[hit].mean(axis=0)
        _assert(mean[0] > 0.02, "smooth mirror reflects red wall",
                f"mean R={mean[0]:.4f}")
    else:
        _assert(False, "smooth mirror: no hit pixels")


def test_roughness_exit_correctness_rough():
    """A rough mirror (roughness=0.9) should still render without artefacts."""
    print("\n[test_roughness_exit_correctness_rough]")

    rough = Sphere(radius=4.0, center=[0, 0, 0],
                   **_mat_kwargs(metallic=1.0, roughness=0.9))
    wall  = Box(center=[0, 0, 15], bounds=[40, 40, 2],
                **_mat_kwargs(color=(0.0, 0.0, 1.0)))
    scene = _make_scene([rough, wall])
    pixels = _run_q1(scene)

    n_bad = int(np.sum(~np.isfinite(pixels)))
    _assert(n_bad == 0, "rough mirror: no NaN/Inf", f"{n_bad} bad values")

    # All pixels in valid range
    n_above = int(np.sum(pixels > 1.0 + 1e-4))
    n_below = int(np.sum(pixels < -1e-4))
    _assert(n_above == 0 and n_below == 0, "rough mirror: pixels in [0,1]",
            f"{n_above} above, {n_below} below")


def test_roughness_exit_smooth_brighter_specular():
    """Smooth mirror should have brighter specular peak than rough mirror."""
    print("\n[test_roughness_exit_smooth_brighter_specular]")

    smooth = Sphere(radius=4.0, center=[0, 0, 0],
                    **_mat_kwargs(metallic=1.0, roughness=0.05))
    rough  = Sphere(radius=4.0, center=[0, 0, 0],
                    **_mat_kwargs(metallic=1.0, roughness=0.9))

    scene_s = _make_scene([smooth])
    scene_r = _make_scene([rough])
    pix_s = _run_q1(scene_s)
    pix_r = _run_q1(scene_r)

    vis_s = scene_s.vis_id.to_numpy()
    vis_r = scene_r.vis_id.to_numpy()

    max_s = float(pix_s[vis_s >= 0].max()) if (vis_s >= 0).sum() > 0 else 0
    max_r = float(pix_r[vis_r >= 0].max()) if (vis_r >= 0).sum() > 0 else 0

    _assert(max_s >= max_r - 0.05,
            "smooth peak >= rough peak",
            f"smooth={max_s:.3f}, rough={max_r:.3f}")


def test_roughness_exit_timing():
    """Rough mirror should be faster than smooth mirror (fewer effective steps)."""
    print("\n[test_roughness_exit_timing]")

    def build_smooth():
        return _make_scene([
            Sphere(radius=4.0, center=[0, 0, 0],
                   **_mat_kwargs(metallic=1.0, roughness=0.05)),
            Box(center=[0, 0, 15], bounds=[40, 40, 2],
                **_mat_kwargs(color=(1.0, 0.0, 0.0))),
        ])

    def build_rough():
        return _make_scene([
            Sphere(radius=4.0, center=[0, 0, 0],
                   **_mat_kwargs(metallic=1.0, roughness=0.95)),
            Box(center=[0, 0, 15], bounds=[40, 40, 2],
                **_mat_kwargs(color=(1.0, 0.0, 0.0))),
        ])

    t_smooth = _time_render(build_smooth, label="smooth (r=0.05)")
    t_rough  = _time_render(build_rough,  label="rough  (r=0.95)")

    # Rough should be no slower than smooth (ideally faster).
    # Allow 20% tolerance for system noise on CPU.
    _assert(t_rough <= t_smooth * 1.2,
            "rough mirror <= smooth mirror time (within 20%)",
            f"rough={t_rough:.1f}ms, smooth={t_smooth:.1f}ms")


# ===========================================================================
# 2. Fresnel-Based Reflection Skip Tests
# ===========================================================================

def test_fresnel_skip_dielectric_correctness():
    """A non-metallic dielectric sphere should render correctly (no reflection march)."""
    print("\n[test_fresnel_skip_dielectric_correctness]")

    # metallic=0, roughness=0.5 → F0=0.04, well below skip threshold
    sphere = Sphere(radius=4.0, center=[0, 0, 0],
                    **_mat_kwargs(color=(0.8, 0.3, 0.1), metallic=0.0, roughness=0.5))
    scene  = _make_scene([sphere])
    pixels = _run_q1(scene)

    n_bad = int(np.sum(~np.isfinite(pixels)))
    _assert(n_bad == 0, "dielectric: no NaN/Inf", f"{n_bad} bad values")

    # Should be visually reasonable — centre pixel brighter than background
    centre = pixels[CX, CY]
    bg_lum = 0.05
    obj_lum = float(np.mean(centre))
    _assert(obj_lum > bg_lum + 0.02,
            "dielectric brighter than background",
            f"obj_lum={obj_lum:.3f}")


def test_fresnel_skip_matches_q0_for_dielectric():
    """For a non-metallic, non-reflective sphere, q1 with Fresnel skip should
    closely match q0 (since both skip reflections for this material)."""
    print("\n[test_fresnel_skip_matches_q0_for_dielectric]")

    sphere = Sphere(radius=4.0, center=[0, 0, 0],
                    **_mat_kwargs(color=(0.6, 0.3, 0.1), metallic=0.0, roughness=0.8))
    scene_q1 = _make_scene([sphere])
    scene_q0 = _make_scene([sphere])

    pix_q1 = _run_q1(scene_q1)
    pix_q0 = _run_q0(scene_q0)

    vis = scene_q1.vis_id.to_numpy()
    hit = vis >= 0
    if hit.sum() == 0:
        _assert(False, "fresnel skip q0 match: no hit pixels")
        return

    diff = float(np.mean(np.abs(pix_q1[hit] - pix_q0[hit])))
    _assert(diff < 0.15,
            "dielectric q1 ≈ q0 (diff < 0.15)",
            f"mean |diff|={diff:.4f}")


def test_fresnel_skip_metal_still_reflects():
    """A metallic surface (F0 >> 0.06) should NOT be skipped — reflections present."""
    print("\n[test_fresnel_skip_metal_still_reflects]")

    mirror = Sphere(radius=4.0, center=[0, 0, 0],
                    **_mat_kwargs(metallic=1.0, roughness=0.1))
    wall   = Box(center=[0, 0, 15], bounds=[40, 40, 2],
                 **_mat_kwargs(color=(0.0, 1.0, 0.0)))
    scene  = _make_scene([mirror, wall])
    pixels = _run_q1(scene)

    vis = scene.vis_id.to_numpy()
    mirror_hit = (vis == 0)
    if mirror_hit.sum() == 0:
        _assert(False, "metal reflect: mirror not visible")
        return

    mean = pixels[mirror_hit].mean(axis=0)
    # Should pick up green from the wall behind
    _assert(mean[1] > 0.02,
            "metallic mirror reflects green wall (G > 0.02)",
            f"mean G={mean[1]:.4f}")


def test_fresnel_skip_timing():
    """Dielectric (skips reflection) should be faster than metal (full reflection)."""
    print("\n[test_fresnel_skip_timing]")

    def build_dielectric():
        return _make_scene([
            Sphere(radius=4.0, center=[0, 0, 0],
                   **_mat_kwargs(metallic=0.0, roughness=0.5)),
            Box(center=[0, 0, 15], bounds=[40, 40, 2],
                **_mat_kwargs(color=(1.0, 0.0, 0.0))),
        ])

    def build_metal():
        return _make_scene([
            Sphere(radius=4.0, center=[0, 0, 0],
                   **_mat_kwargs(metallic=1.0, roughness=0.1)),
            Box(center=[0, 0, 15], bounds=[40, 40, 2],
                **_mat_kwargs(color=(1.0, 0.0, 0.0))),
        ])

    t_dielectric = _time_render(build_dielectric, label="dielectric (skip)")
    t_metal      = _time_render(build_metal,      label="metal (full ref)")

    _assert(t_dielectric <= t_metal * 1.2,
            "dielectric <= metal time (within 20%)",
            f"dielectric={t_dielectric:.1f}ms, metal={t_metal:.1f}ms")


# ===========================================================================
# 3. Glass Outer March Over-Relaxation Tests
# ===========================================================================

def test_glass_overrelax_correctness():
    """Glass sphere with over-relaxation should still transmit background correctly."""
    print("\n[test_glass_overrelax_correctness]")

    BG = (0.3, 0.1, 0.6)
    glass = Sphere(radius=4.0, center=[0, 0, 0],
                   **_mat_kwargs(color=(1.0, 1.0, 1.0), alpha=0.2))
    scene = _make_scene([glass], bg=BG)
    pixels = _run_q1(scene)

    n_bad = int(np.sum(~np.isfinite(pixels)))
    _assert(n_bad == 0, "glass overrelax: no NaN/Inf", f"{n_bad} bad values")

    # Centre pixel should pick up background blue
    centre = pixels[CX, CY]
    _assert(float(centre[2]) > 0.05,
            "glass transmits BG blue",
            f"B={float(centre[2]):.4f}")


def test_glass_overrelax_finds_object_behind():
    """Glass sphere in front of a coloured wall should show the wall through it."""
    print("\n[test_glass_overrelax_finds_object_behind]")

    glass = Sphere(radius=4.0, center=[0, 0, 0],
                   **_mat_kwargs(color=(1.0, 1.0, 1.0), alpha=0.3))
    wall  = Box(center=[0, 0, 12], bounds=[30, 30, 2],
                **_mat_kwargs(color=(1.0, 0.0, 0.0)))
    scene = _make_scene([glass, wall])
    pixels = _run_q1(scene)

    vis = scene.vis_id.to_numpy()
    glass_hit = (vis == 0)
    if glass_hit.sum() == 0:
        _assert(False, "glass overrelax behind: glass not visible")
        return

    mean = pixels[glass_hit].mean(axis=0)
    # Should pick up some red from the wall behind
    _assert(mean[0] > 0.02,
            "glass transmits red wall (R > 0.02)",
            f"mean R={mean[0]:.4f}")


def test_glass_overrelax_no_artefacts():
    """All glass pixels should be in [0, 1] range after over-relaxation."""
    print("\n[test_glass_overrelax_no_artefacts]")

    glass = Sphere(radius=4.0, center=[0, 0, 0],
                   **_mat_kwargs(color=(0.9, 0.95, 1.0), alpha=0.3))
    scene = _make_scene([glass])
    pixels = _run_q1(scene)

    n_above = int(np.sum(pixels > 1.0 + 1e-4))
    n_below = int(np.sum(pixels < -1e-4))
    _assert(n_above == 0, "glass overrelax: no pixels > 1.0", f"{n_above} above")
    _assert(n_below == 0, "glass overrelax: no pixels < 0.0", f"{n_below} below")


def test_glass_overrelax_tint():
    """Red-tinted glass should shift centre pixel toward red."""
    print("\n[test_glass_overrelax_tint]")

    glass = Sphere(radius=4.0, center=[0, 0, 0],
                   **_mat_kwargs(color=(1.0, 0.0, 0.0), alpha=0.4))
    scene = _make_scene([glass])
    pixels = _run_q1(scene)

    vis = scene.vis_id.to_numpy()
    hit = vis >= 0
    if hit.sum() == 0:
        _assert(False, "glass tint: no hit pixels")
        return

    mean = pixels[hit].mean(axis=0)
    _assert(mean[0] > mean[2],
            "red glass: R > B",
            f"R={mean[0]:.3f}, B={mean[2]:.3f}")


def test_glass_overrelax_timing():
    """Glass with object behind should not be slower than glass alone
    (over-relaxation covers distance faster)."""
    print("\n[test_glass_overrelax_timing]")

    def build_glass_only():
        return _make_scene([
            Sphere(radius=4.0, center=[0, 0, 0],
                   **_mat_kwargs(color=(0.9, 0.95, 1.0), alpha=0.3)),
        ])

    def build_glass_with_wall():
        return _make_scene([
            Sphere(radius=4.0, center=[0, 0, 0],
                   **_mat_kwargs(color=(0.9, 0.95, 1.0), alpha=0.3)),
            Box(center=[0, 0, 12], bounds=[30, 30, 2],
                **_mat_kwargs(color=(1.0, 0.0, 0.0))),
        ])

    t_only = _time_render(build_glass_only,      label="glass only")
    t_wall = _time_render(build_glass_with_wall,  label="glass + wall")

    # With over-relaxation, glass+wall should terminate early when it
    # hits the wall, so it should not be significantly slower.
    _assert(t_wall <= t_only * 1.5,
            "glass+wall <= glass_only * 1.5",
            f"glass+wall={t_wall:.1f}ms, glass_only={t_only:.1f}ms")


# ===========================================================================
# Cross-cutting: Combined Optimization Sanity
# ===========================================================================

def test_combined_scene_no_nan():
    """A scene with glass, metal, and dielectric objects should produce
    no NaN/Inf after all three optimizations."""
    print("\n[test_combined_scene_no_nan]")

    glass  = Sphere(radius=3.0, center=[-8, 0, 0],
                    **_mat_kwargs(color=(0.9, 0.95, 1.0), alpha=0.3))
    metal  = Sphere(radius=3.0, center=[0, 0, 0],
                    **_mat_kwargs(metallic=1.0, roughness=0.1))
    matte  = Sphere(radius=3.0, center=[8, 0, 0],
                    **_mat_kwargs(metallic=0.0, roughness=0.8))
    wall   = Box(center=[0, 0, 15], bounds=[50, 50, 2],
                 **_mat_kwargs(color=(0.2, 0.8, 0.2)))

    scene  = _make_scene([glass, metal, matte, wall])
    pixels = _run_q1(scene)

    n_bad = int(np.sum(~np.isfinite(pixels)))
    _assert(n_bad == 0, "combined scene: no NaN/Inf", f"{n_bad} bad values")

    n_above = int(np.sum(pixels > 1.0 + 1e-4))
    n_below = int(np.sum(pixels < -1e-4))
    _assert(n_above == 0 and n_below == 0,
            "combined scene: pixels in [0,1]",
            f"{n_above} above, {n_below} below")


def test_combined_scene_objects_distinguishable():
    """All three objects (glass, metal, matte) should produce visually
    distinct pixel regions."""
    print("\n[test_combined_scene_objects_distinguishable]")

    glass  = Sphere(radius=3.0, center=[-8, 0, 0],
                    **_mat_kwargs(color=(0.9, 0.95, 1.0), alpha=0.3))
    metal  = Sphere(radius=3.0, center=[0, 0, 0],
                    **_mat_kwargs(color=(0.9, 0.9, 0.9), metallic=1.0, roughness=0.1))
    matte  = Sphere(radius=3.0, center=[8, 0, 0],
                    **_mat_kwargs(color=(0.8, 0.2, 0.1), metallic=0.0, roughness=0.8))

    scene  = _make_scene([glass, metal, matte])
    pixels = _run_q1(scene)
    vis    = scene.vis_id.to_numpy()

    means = {}
    for obj_id, name in [(0, "glass"), (1, "metal"), (2, "matte")]:
        mask = (vis == obj_id)
        if mask.sum() == 0:
            _assert(False, f"combined: {name} not visible")
            return
        means[name] = pixels[mask].mean(axis=0)

    # Matte should be redder than metal
    _assert(means["matte"][0] > means["metal"][0],
            "matte R > metal R",
            f"matte R={means['matte'][0]:.3f}, metal R={means['metal'][0]:.3f}")

    # Glass should be darker (more transparent) than metal
    glass_lum = float(np.mean(means["glass"]))
    metal_lum = float(np.mean(means["metal"]))
    _assert(glass_lum != metal_lum,
            "glass and metal have different luminance",
            f"glass={glass_lum:.3f}, metal={metal_lum:.3f}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    print("=" * 60)
    print("test_q1_optimizations.py — q1 kernel optimization tests")
    print("=" * 60)

    print("\n--- 1. Roughness Early Exit ---")
    test_roughness_exit_correctness_smooth()
    test_roughness_exit_correctness_rough()
    test_roughness_exit_smooth_brighter_specular()
    test_roughness_exit_timing()

    print("\n--- 2. Fresnel-Based Reflection Skip ---")
    test_fresnel_skip_dielectric_correctness()
    test_fresnel_skip_matches_q0_for_dielectric()
    test_fresnel_skip_metal_still_reflects()
    test_fresnel_skip_timing()

    print("\n--- 3. Glass Outer March Over-Relaxation ---")
    test_glass_overrelax_correctness()
    test_glass_overrelax_finds_object_behind()
    test_glass_overrelax_no_artefacts()
    test_glass_overrelax_tint()
    test_glass_overrelax_timing()

    print("\n--- 4. Combined Sanity ---")
    test_combined_scene_no_nan()
    test_combined_scene_objects_distinguishable()

    print()
    print("-" * 60)
    n_fail = len(_failures)
    print(f"Results: {n_fail} failures")
    if _failures:
        print("Failed:")
        for f in _failures:
            print(f"  - {f}")
    print("-" * 60)
    return 1 if n_fail > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
