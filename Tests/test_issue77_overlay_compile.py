#!/usr/bin/env python3
"""
test_issue77_overlay_compile.py — Issue #77 regression: the quality-0
("Reflections") kernel's cold-compile cost.

Background
----------
`precompile()` warms two kernels: `render_visibility` and
`render_raytrace_motion`. The second was measured at 9–12x the first on
every scene tried, including a 1-primitive scene with no CSG — so the tier
advertised as the instant-first-paint one dominated startup.

Attribution on a 1-sphere scene (arch=ti.metal, offline_cache=False, so
every number is a genuine cold compile) put the cost here:

    render_raytrace_motion (total)                    44.1 s
      slice "Show SDF" contour block in render_overlays 33.0 s
      rest of render_overlays                            2.5 s
      get_normal_forward_diff                            2.4 s
      _trace_primary_hit (incl. its fallback re-query)   5.2 s
      all glass/metal/HDRI/ambient-env/skylight shading  0.7 s
    render_visibility (reference)                      5.0 s

The contour block is 75% of it, and none of it is the shading features the
issue originally suspected (those are 0.7 s combined). The cause is that
Taichi inlines a `@ti.func` at every *textual* call site: the block called
`scene_sdf_with_id_bvh` four times (centre sample + three forward
differences for the #26 gradient renormalization), and each call expands a
full BVH walk wrapping three `evaluate_primitive` dispatches. Four copies
of that landed in every kernel reaching `render_overlays`.

The fix gathers the same four samples from one call site inside a 4-trip
runtime loop. The arithmetic is untouched — this is purely about how many
copies of the SDF dispatch end up in the compiled IR.

    1 sphere, no CSG : 44.1 s -> 17.6 s   (8.8x -> 3.5x render_visibility)
    5 objects + CSG  : 193.0 s -> 62.9 s  (11.5x -> 3.8x)

What this file guards
---------------------
1. Source-level: `render_overlays` keeps exactly one textual
   `scene_sdf_with_id_bvh` call site. Re-splitting the gradient into
   separate calls would silently restore the 33 s with no visible symptom
   other than a slow cold start, which nothing else would catch.
2. Behavioural: the contour rings the block draws still land where the
   #26 renormalization says they should. A miswired loop (e.g. one that
   left the gradient components at zero, so `grad_mag` clamped to 0.25 and
   spaced rings 4x wrong) still renders a plausible-looking image, so this
   checks ring placement against an independent numpy prediction rather
   than just checking that something rendered.

Usage
-----
    python Tests/test_issue77_overlay_compile.py
    python -m pytest Tests/test_issue77_overlay_compile.py -v
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import taichi as ti

ti.init(arch=ti.cpu, offline_cache=False)

from fluidform.Primitives import Sphere            # noqa: E402
from fluidform.SceneRenderer import BuildVolume, Scene   # noqa: E402

PASS = "\033[32mPASS\033[0m"
FAIL = "\033[31mFAIL\033[0m"

_FAILURES: list[str] = []


def _assert(cond: bool, label: str, detail: str = "") -> None:
    if cond:
        print(f"  {PASS}  {label}")
    else:
        print(f"  {FAIL}  {label}" + (f" — {detail}" if detail else ""))
        _FAILURES.append(label)
    assert cond, f"{label} — {detail}"


# ── 1. Source-level guard ──────────────────────────────────────────────────

_SR_PATH = Path(__file__).resolve().parent.parent / "fluidform" / "SceneRenderer.py"
_SR_SRC = _SR_PATH.read_text(encoding="utf-8")


def _src_of(func_name: str) -> str:
    tree = ast.parse(_SR_SRC)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == func_name:
            lines = _SR_SRC.splitlines()
            return "\n".join(lines[node.lineno - 1: node.end_lineno])
    return ""


def test_render_overlays_has_one_scene_sdf_call_site():
    """One textual call site == one inlined copy of the BVH walk.

    Counting call sites rather than timing the compile keeps this a fast,
    deterministic test — cold-compile wall clock is minutes long and
    machine-dependent, which this project has repeatedly found too noisy to
    gate on (see the #65 Phase A/B history).
    """
    print("\n[test_render_overlays_has_one_scene_sdf_call_site]")
    src = _src_of("render_overlays")
    _assert(src != "", "render_overlays() found in SceneRenderer.py")

    n_calls = src.count("self.scene_sdf_with_id_bvh(")
    _assert(n_calls == 1,
            "render_overlays inlines scene_sdf_with_id_bvh exactly once",
            f"found {n_calls} call sites — each one is a full BVH walk wrapping "
            f"three evaluate_primitive dispatches in every kernel that reaches "
            f"render_overlays (issue #77)")

    # The samples must still be gathered — one call site inside a loop, not
    # one call site because three samples were dropped.
    _assert("for g_k in range(4)" in src,
            "the four gradient samples are gathered by a 4-trip loop")
    _assert("grad_mag" in src and "true_dist = sdf_val / ti.max(grad_mag" in src,
            "issue #26's gradient renormalization is still applied")


# ── 2. Behavioural check: contour rings land where #26's math predicts ─────

_R = 4.0          # sphere radius
_DENSITY = 0.6    # contour rings per world unit
_RES = 192
_CAM_POS = np.array([0.0, 22.0, 13.0])
_CAM_TARGET = np.array([0.0, 0.0, 0.0])


def _render_contours():
    """Raster-tier render of a sphere with a horizontal Show-SDF slice."""
    sphere = Sphere(radius=_R, center=[0, 0, 0], color=(0.75, 0.75, 0.78))
    bv = BuildVolume(center=[0.0, 0.0, 0.0], size=[26.0, 26.0, 26.0], shape="box")
    r = Scene(name="test_issue77", res=(_RES, _RES), objects=[sphere],
              build_volume=bv, headless=True)

    # Horizontal plane through the sphere's equator, drawing SDF contours.
    r.slices[0].data = [0.0, 1.0, 0.0, 0.0]
    r.slices[0].state = 1     # Normal
    r.slices[0].visuals = 2   # Show SDF (bit 1); bit 0 (plain plane) off
    r.slice_sdf_density = _DENSITY

    r.render_raster(ti.Vector(list(_CAM_POS)), ti.Vector(list(_CAM_TARGET)), 1)
    ti.sync()
    return r, r.pixels_accum.to_numpy()


def _plane_hits():
    """Per-pixel world position where the primary ray meets the y=0 plane.

    Mirrors `_primary_ray_dir` (including its 1.5x FOV constant) so the
    numpy prediction is sampled at exactly the points the kernel shaded.
    Returns (positions, valid_mask), both indexed [i, j] like the Taichi
    fields.
    """
    i = np.arange(_RES)[:, None]
    j = np.arange(_RES)[None, :]
    uv_x = (i - 0.5 * _RES) / _RES
    uv_y = (j - 0.5 * _RES) / _RES

    fwd = _CAM_TARGET - _CAM_POS
    fwd = fwd / np.linalg.norm(fwd)
    right = np.cross(fwd, [0.0, 1.0, 0.0])
    right = right / np.linalg.norm(right)
    up = np.cross(right, fwd)

    rd = (uv_x[..., None] * right + uv_y[..., None] * up + 1.5 * fwd)
    rd = rd / np.linalg.norm(rd, axis=-1, keepdims=True)

    # Intersect y = 0.
    with np.errstate(divide="ignore", invalid="ignore"):
        t = -_CAM_POS[1] / rd[..., 1]
    p = _CAM_POS + rd * t[..., None]
    valid = np.isfinite(t) & (t > 0.0)
    return p, valid, rd


def _predicted_is_line(p):
    """#26's ring function for a sphere, whose SDF is exact (|grad| == 1)."""
    sdf = np.linalg.norm(p, axis=-1) - _R
    dist = sdf * _DENSITY          # true_dist == sdf_val when grad_mag == 1
    line_dist = np.abs(dist - np.floor(dist + 0.5))
    x = np.clip(line_dist / 0.1, 0.0, 1.0)
    smooth = x * x * (3.0 - 2.0 * x)
    return 1.0 - smooth, sdf


def test_contour_rings_land_where_the_gradient_math_says():
    print("\n[test_contour_rings_land_where_the_gradient_math_says]")
    r, px = _render_contours()
    _assert(np.all(np.isfinite(px)), "raster tier renders only finite pixels")

    p, valid, _ = _plane_hits()
    is_line, sdf = _predicted_is_line(p)

    # Restrict to plane pixels the kernel actually shades as contour:
    # outside the sphere (inside is solid geometry in front of the plane),
    # and comfortably inside the build volume so the bbox frame and floor
    # lines — drawn by the same overlay pass — can't pollute the sample.
    inside_bv = (np.abs(p[..., 0]) < 11.0) & (np.abs(p[..., 2]) < 11.0)
    mask = valid & inside_bv & (sdf > 0.35)
    _assert(int(mask.sum()) > 4000,
            "enough plane pixels to correlate against",
            f"got {int(mask.sum())}")

    # Ring pixels are mixed toward white, so the *minimum* channel rises —
    # a measure that ignores whatever base colour the active theme picked.
    whiteness = px.min(axis=2)
    a = whiteness[mask].astype(np.float64)
    b = is_line[mask].astype(np.float64)
    corr = float(np.corrcoef(a, b)[0, 1])
    print(f"    ring correlation = {corr:+.3f} over {int(mask.sum())} pixels")

    # A miswired gradient loop (components left at 0 -> grad_mag clamped to
    # 0.25 -> rings 4x too dense) drops this to roughly zero; the observed
    # value with the loop correct is ~0.8.
    _assert(corr > 0.5,
            "rendered contour rings correlate with the predicted ring function",
            f"corr={corr:+.3f} — rings are not where sdf_val/grad_mag puts them")


def main() -> int:
    test_render_overlays_has_one_scene_sdf_call_site()
    test_contour_rings_land_where_the_gradient_math_says()
    print()
    if _FAILURES:
        print(f"{FAIL}  {len(_FAILURES)} check(s) failed")
        return 1
    print(f"{PASS}  all checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
