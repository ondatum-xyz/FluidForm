#!/usr/bin/env python3
"""
test_issue26_slice_contour_gradient.py — Issue #26 regression: SDF contour
artifacts on thin geometry at the slice plane.

Background
----------
The slice-plane "Show SDF" overlay (`render_overlays`, SceneRenderer.py)
draws contour rings by scaling the raw scene SDF value by a fixed
`slice_sdf_density` and thresholding against integer multiples of
`1/density` — implicitly treating the raw SDF as an exact Euclidean
distance (|grad| == 1 everywhere). Two things break that assumption near
thin/high-curvature geometry:

  1. TPMS infills (Gyroid, SchwarzP, ...) approximate distance from a raw
     trig field rather than computing an exact distance, so |grad| can be
     far from 1 away from the surface.
  2. min()-based unions of multiple objects have a continuous *value* but a
     discontinuous *gradient* wherever the nearest object switches — which
     happens rapidly near thin features sitting close to other geometry.

Both inflate the local SDF gradient magnitude, which crams many contour
rings into a tiny world-space span — the jagged, irregularly spaced
contours reported in #26.

Two fixes landed:
  (a) `slice_sdf_density` (the actual runtime density) now defaults to
      `slice_sdf_density_nom` (the scene-size-aware value) instead of a
      hardcoded 10.0 that ignored scene scale entirely.
  (b) `render_overlays` now estimates the local SDF gradient magnitude via
      forward differences and divides `sdf_val` by it before ring
      thresholding, re-normalizing to an approximate true distance so ring
      spacing tracks world-space distance rather than raw SDF units.

This test covers (a) directly against a real headless Scene, and covers
the math of (b) with a numpy replica of the renormalization formula (no
Taichi kernel needed to exercise the arithmetic), plus a source-level check
that the deployed kernel actually contains that formula.

Usage
-----
    python Tests/test_issue26_slice_contour_gradient.py
    python -m pytest Tests/test_issue26_slice_contour_gradient.py -v
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import taichi as ti
ti.init(arch=ti.cpu, offline_cache=False)

from fluidform.primitives import Box, Sphere
from fluidform.scene_renderer import Scene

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


# ── (a) slice_sdf_density now tracks scene-size-aware nominal ────────────────

def test_density_defaults_to_nominal_small_scene():
    print("\n[test_density_defaults_to_nominal_small_scene]")
    sphere = Sphere(radius=1.0, center=[0, 0, 0])
    r = Scene(name="test_issue26_small", res=(32, 32), objects=[sphere], headless=True)
    _assert(r.slice_sdf_density == r.slice_sdf_density_nom,
            "slice_sdf_density equals slice_sdf_density_nom on init",
            f"density={r.slice_sdf_density}, nom={r.slice_sdf_density_nom}")


def test_density_tracks_scene_scale():
    print("\n[test_density_tracks_scene_scale]")
    small = Sphere(radius=1.0, center=[0, 0, 0])
    big   = Sphere(radius=50.0, center=[0, 0, 0])
    r_small = Scene(name="test_issue26_s", res=(32, 32), objects=[small], headless=True)
    r_big   = Scene(name="test_issue26_b", res=(32, 32), objects=[big],   headless=True)

    _assert(r_small.slice_sdf_density != r_big.slice_sdf_density,
            "a much larger scene gets a different (scene-appropriate) default density",
            f"small={r_small.slice_sdf_density}, big={r_big.slice_sdf_density}")
    _assert(r_big.slice_sdf_density < r_small.slice_sdf_density,
            "larger scene gets a lower density (wider ring spacing in world units)",
            f"small={r_small.slice_sdf_density}, big={r_big.slice_sdf_density}")


# ── (b) gradient-renormalization formula ─────────────────────────────────────

def _renormalize(sdf_val: float, grad_mag: float, floor: float = 0.25) -> float:
    """Python mirror of the true_dist renormalization added to render_overlays."""
    return sdf_val / max(grad_mag, floor)


def test_unit_gradient_is_a_no_op():
    """A true (unit-gradient) SDF must render identically to before the fix."""
    print("\n[test_unit_gradient_is_a_no_op]")
    sdf_val = 0.37
    true_dist = _renormalize(sdf_val, grad_mag=1.0)
    _assert(true_dist == sdf_val,
            "grad_mag=1.0 leaves sdf_val unchanged (no regression for exact SDFs)",
            f"true_dist={true_dist}, sdf_val={sdf_val}")


def test_steep_gradient_compresses_apparent_distance():
    """Thin/high-curvature features (inflated |grad|) must map to a *smaller*
    apparent distance, so fewer contour rings fall inside the same raw SDF
    range there -- this is what prevents ring cramming near thin geometry."""
    print("\n[test_steep_gradient_compresses_apparent_distance]")
    sdf_val = 0.37
    normal_dist = _renormalize(sdf_val, grad_mag=1.0)
    steep_dist  = _renormalize(sdf_val, grad_mag=5.0)
    _assert(steep_dist < normal_dist,
            "steep local gradient compresses the apparent (ring-thresholded) distance",
            f"normal={normal_dist:.4f}, steep(grad=5)={steep_dist:.4f}")
    _assert(abs(steep_dist - normal_dist / 5.0) < 1e-9,
            "compression is proportional to gradient magnitude",
            f"steep={steep_dist:.6f}, expected={normal_dist / 5.0:.6f}")


def test_near_zero_gradient_is_clamped():
    """A near-flat SDF region (grad_mag -> 0) must not blow true_dist up to
    +-infinity; the 0.25 floor bounds the correction."""
    print("\n[test_near_zero_gradient_is_clamped]")
    sdf_val = 0.1
    clamped_dist = _renormalize(sdf_val, grad_mag=1e-6)
    _assert(abs(clamped_dist - sdf_val / 0.25) < 1e-9,
            "near-zero gradient is floored rather than causing a division blow-up",
            f"clamped_dist={clamped_dist}, expected={sdf_val / 0.25}")


# ── Source-level check: deployed kernel matches the tested formula ──────────

_SR_PATH = Path(__file__).resolve().parent.parent / "fluidform" / "scene_renderer.py"
_SR_SRC = _SR_PATH.read_text(encoding="utf-8")


def _src_of(func_name: str) -> str:
    tree = ast.parse(_SR_SRC)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == func_name:
            lines = _SR_SRC.splitlines()
            return "\n".join(lines[node.lineno - 1: node.end_lineno])
    return ""


def test_render_overlays_contains_gradient_renormalization():
    print("\n[test_render_overlays_contains_gradient_renormalization]")
    src = _src_of("render_overlays")
    _assert(src != "", "render_overlays() found in SceneRenderer.py")
    _assert("grad_mag" in src, "render_overlays computes a local gradient magnitude")
    _assert("true_dist = sdf_val / ti.max(grad_mag" in src,
            "render_overlays divides sdf_val by the clamped gradient magnitude")
    _assert("dist = true_dist * slice_sdf_density" in src,
            "ring-thresholded dist is derived from the renormalized true_dist")


# ── End-to-end smoke test: the slice SDF overlay draws on the WGSL renderer ──

def test_slice_sdf_overlay_renders_without_error():
    """The Show SDF overlay through ``render_image`` (WGSL): finite, in [0, 1], and it
    changes the picture. The overlay's contour maths is checked against NumPy in
    ``test_wgsl_editor`` E3."""
    print("\n[test_slice_sdf_overlay_renders_without_error]")
    import numpy as np
    try:
        from fluidform.ir import wgsl_run
        if not wgsl_run.available():
            raise ImportError
    except Exception:
        print("  [SKIP] wgpu unavailable")
        return
    box = Box(bounds=[8, 8, 8], center=[0, 0, 0])
    r = Scene(name="test_issue26_smoke", res=(48, 48), objects=[box], headless=True)
    r.slices[0].data = [0.0, 1.0, 0.0, 0.0]  # horizontal plane through y=0
    r.slices[0].state = 3    # Cut
    r.slices[0].visuals = 0
    cam = ((0.0, 8.0, -25.0), (0.0, 0.0, 0.0))
    plain = r.render_image(samples=4, seed=0, backend="wgsl", camera=cam)
    r.slices[0].visuals = 2  # Show SDF
    px = r.render_image(samples=4, seed=0, backend="wgsl", camera=cam)

    _assert(np.all(np.isfinite(px)), "slice SDF overlay produces only finite pixel values")
    _assert(bool(px.min() >= 0.0 and px.max() <= 1.0),
            "slice SDF overlay pixels stay in [0, 1]",
            f"min={px.min()}, max={px.max()}")
    changed = float((np.abs(px - plain).max(axis=2) > 0.02).mean())
    _assert(changed > 0.02, "Show SDF changes the picture", f"{100 * changed:.1f}% of pixels")


def main() -> int:
    test_density_defaults_to_nominal_small_scene()
    test_density_tracks_scene_scale()
    test_unit_gradient_is_a_no_op()
    test_steep_gradient_compresses_apparent_distance()
    test_near_zero_gradient_is_clamped()
    test_render_overlays_contains_gradient_renormalization()
    test_slice_sdf_overlay_renders_without_error()

    print()
    if _failures:
        print(f"FAILED: {len(_failures)} test(s) failed:")
        for f in _failures:
            print(f"  - {f}")
        return 1
    else:
        print("All tests passed.")
        return 0


if __name__ == "__main__":
    sys.exit(main())
