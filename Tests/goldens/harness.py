"""
Tests/goldens/harness.py
========================
Shared rendering + comparison harness for the golden-image regression suite.

The suite is the safety net for refactors: every change to the geometry or the
renderer must leave these goldens passing (within tolerance) before it commits.

Design notes
------------
* Render path: the scene is built (and its grid edits applied) on a headless
  Scene, then path-traced by the WGSL renderer: GOLDEN_WGSL_SAMPLES samples of
  up to 3 bounces, seed 0, tone mapped. The goldens were Taichi's until 0.2.0.
* Resolution: 256x256 — small enough to keep PNGs tiny (~2–4 KB each on
  disk), large enough to expose per-primitive shading drift.
* Determinism: the render is seeded per scene, so it doesn't depend on what
  rendered before it: one golden can be compared or regenerated alone.
* No HDRI, no TAA accumulation, single frame, fixed camera + default
  directional light. Tolerance: per-pixel RGB MAE and max-abs-diff.
* Goldens live as PNG under Tests/goldens/images/<scene>.png, committed.
  Regenerate with `pytest --regen-goldens`.

Each scene in scenes.SCENES is a SceneSpec: a name, a zero-arg callable that
returns (list_of_objects, background_color), and optional camera / tolerance
overrides, and for grid scenes `sdf_cache` and an `edit` applied to the Scene.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Tuple

import numpy as np

# Ensure fluidform is importable when tests are run from repo root or Tests/.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

Vec3 = Tuple[float, float, float]

GOLDEN_RES: Tuple[int, int] = (256, 256)
GOLDEN_IMAGES_DIR: Path = Path(__file__).resolve().parent / "images"

# Default tolerances — tight for analytic primitives; scenes override as needed.
DEFAULT_TOL_MAE: float = 0.005   # ≈1.3 / 255 per channel, averaged
DEFAULT_TOL_MAX: float = 0.05    # ≈13  / 255, single worst pixel
# The largest error a slack pixel may have (FLUIDFORM_GOLDEN_PIXEL_SLACK_MAX).
SLACK_MAX_DEFAULT: float = 0.25  # ≈64 / 255


@dataclass
class SceneSpec:
    name: str
    build: Callable[[], Tuple[list, Vec3]]
    cam_pos: Vec3 = (0.0, 0.0, -25.0)
    cam_target: Vec3 = (0.0, 0.0, 0.0)
    tol_mae: float = DEFAULT_TOL_MAE
    tol_max: float = DEFAULT_TOL_MAX
    # Reason string → test is marked skipped. Use for scenes that can't run
    # in the current environment (e.g. missing mesh files).
    skip: Optional[str] = None
    # Reason string (cite the issue) → the current render is known to be
    # wrong and the committed golden is the correct image. The scene still
    # renders (keeping later scenes' RNG stream position), a mismatch is an
    # expected failure, a match fails the test so the marker gets removed,
    # and --regen-goldens leaves the golden alone.
    known_regression: Optional[str] = None
    # The scene's baked grid (Docs/plans/baked_grid_wgsl.md): `sdf_cache`
    # renders through the grid; `edit` is called with the Scene after it is
    # built (a grid edit: offset, shell, fillet, a boolean), which turns the
    # cache on itself.
    sdf_cache: bool = False
    edit: Optional[Callable] = None


# ── Rendering ──────────────────────────────────────────────────────────────────

GOLDEN_WGSL_SAMPLES = 128  # a golden's samples per pixel (seed 0)


def _build_scene(spec: "SceneSpec", res: Tuple[int, int]):
    from fluidform.scene_renderer import Scene
    objects, bg = spec.build()
    scene = Scene(
        name=f"golden_{spec.name}",
        res=res,
        objects=objects,
        background_color=list(bg),
        headless=True,
        sdf_cache=spec.sdf_cache,
    )
    if spec.edit is not None:
        scene.sync_objects_to_gpu()
        spec.edit(scene)
    return scene


def render_scene(spec: "SceneSpec", res: Tuple[int, int] = GOLDEN_RES) -> np.ndarray:
    """The scene built and edited on a headless Scene (the grid edits still run
    there), path-traced by the WGSL renderer: GOLDEN_WGSL_SAMPLES samples of up
    to 3 bounces, seed 0. Float32 (W, H, 3) in [0, 1]."""
    from fluidform.ir.from_scene import wgsl_inputs
    scene = _build_scene(spec, res)
    ws, mats, lights, env = wgsl_inputs(scene)
    img = ws.path_trace(spec.cam_pos, spec.cam_target, mats, lights, env, res,
                        samples=GOLDEN_WGSL_SAMPLES, max_bounces=3, seed=0)
    return np.asarray(img, np.float32)


# ── Golden I/O ─────────────────────────────────────────────────────────────────

def _golden_path(name: str) -> Path:
    return GOLDEN_IMAGES_DIR / f"{name}.png"


def _to_uint8_hw(pixels: np.ndarray) -> np.ndarray:
    """Float (W,H,3) in [0,1] → uint8 (H,W,3) for Pillow."""
    arr = np.clip(pixels, 0.0, 1.0)
    return (arr.transpose(1, 0, 2) * 255.0 + 0.5).astype(np.uint8)


def save_golden(name: str, pixels: np.ndarray) -> Path:
    from PIL import Image
    path = _golden_path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(_to_uint8_hw(pixels), mode="RGB").save(path, optimize=True)
    return path


def load_golden(name: str) -> np.ndarray:
    """Load golden PNG back as float32 (H,W,3) in [0,1]. (H,W) row-major."""
    from PIL import Image
    path = _golden_path(name)
    if not path.exists():
        raise FileNotFoundError(f"golden not found: {path} — run with --regen-goldens")
    arr = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
    return arr.astype(np.float32) / 255.0


# ── Comparison ─────────────────────────────────────────────────────────────────

@dataclass
class CompareResult:
    ok: bool
    mae: float
    max_abs: float
    shape_match: bool
    detail: str = ""


def compare(pixels_wh: np.ndarray, golden_hw: np.ndarray,
            tol_mae: float, tol_max: float) -> CompareResult:
    """
    Compare fresh render (W,H,3 float) against loaded golden (H,W,3 float).
    Both are quantised to 8-bit first so sub-1/255 differences don't fail.
    """
    # Quantise candidate to 8-bit (H,W,3), matching what save_golden wrote.
    cand_hw = _to_uint8_hw(pixels_wh).astype(np.float32) / 255.0

    if cand_hw.shape != golden_hw.shape:
        return CompareResult(
            ok=False, mae=float("inf"), max_abs=float("inf"),
            shape_match=False,
            detail=f"shape mismatch: candidate={cand_hw.shape} golden={golden_hw.shape}",
        )

    diff    = np.abs(cand_hw - golden_hw)
    mae     = float(diff.mean())
    max_abs = float(diff.max())

    # FLUIDFORM_GOLDEN_PIXEL_SLACK: the fraction of pixels allowed past tol_max
    # (default 0). The goldens are Metal's; another GPU's sin, atan2 and the like
    # may differ in the last bits, which moves a few silhouette pixels. Those
    # pixels are still capped, at FLUIDFORM_GOLDEN_PIXEL_SLACK_MAX (default
    # SLACK_MAX_DEFAULT): a last-bit difference shifts a few of a pixel's 128
    # samples, so a pixel far past that is a wrong colour, not a moved edge.
    slack = float(os.environ.get("FLUIDFORM_GOLDEN_PIXEL_SLACK", "0") or 0)
    slack_max = float(os.environ.get("FLUIDFORM_GOLDEN_PIXEL_SLACK_MAX", "") or SLACK_MAX_DEFAULT)
    over = float((diff.max(axis=-1) > tol_max).mean())
    ok = (mae <= tol_mae) and (max_abs <= tol_max or (over <= slack and max_abs <= max(slack_max, tol_max)))
    detail = (f"MAE={mae:.5f} (tol {tol_mae:.5f}), "
              f"max={max_abs:.5f} (tol {tol_max:.5f})")
    if over > 0:
        detail += (f", {100 * over:.3f}% of pixels past it (slack {100 * slack:.3f}%, "
                   f"each at most {slack_max:.5f})")
    return CompareResult(ok=ok, mae=mae, max_abs=max_abs,
                         shape_match=True, detail=detail)
