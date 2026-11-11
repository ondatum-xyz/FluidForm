"""
Tests/goldens/harness.py
========================
Shared rendering + comparison harness for the golden-image regression suite.

The suite is the safety net for the RISC IR refactor: every phase must leave
these goldens passing (within tolerance) before it commits.

Design notes
------------
* Render path: visibility → render_raytrace_sample (RT path tracer),
  accumulated over a few samples and tonemapped via _rt_tonemap(). The old
  raster render_shading_q1 kernel this used to call was removed along with
  the rest of the render_shading_q0/q1 pipeline (see test_shading_pass.py's
  `_render()`, which this mirrors).
* Resolution: 256x256 — small enough to keep PNGs tiny (~2–4 KB each on
  disk), large enough to expose per-primitive shading drift.
* Determinism: ti.init(arch=ti.gpu, offline_cache=True, random_seed=0) ONCE
  per pytest session (see test_goldens.py's _taichi_init fixture). The
  renderer has a large JIT surface so cold first run is slow (~5–10 min);
  offline cache makes reruns fast. random_seed=0 fixes the RNG *seed*, not
  its runtime *stream position* — see SceneSpec.order_sensitive below.
* All scenes render in one Taichi runtime, in SCENES' declared order. Field
  allocations accumulate across Scene() instances (Taichi cannot free
  fields), but each scene only adds a bounded number; ~33 scenes fit
  comfortably — the existing test_shading_pass.py already creates 9 Scenes
  in one runtime. The shared runtime also means every scene's RT sampling
  draws from one continuous ti.random() stream — harmless for scenes whose
  tolerance absorbs it, but SceneSpec.order_sensitive scenes must be
  compared (and regenerated) as part of the full, unfiltered suite so they
  always reach the same stream position; see the comment on that field.
* No HDRI, no TAA accumulation, single frame, fixed camera + default
  directional light. Tolerance: per-pixel RGB MAE and max-abs-diff.
* Goldens live as PNG under Tests/goldens/images/<scene>.png, committed.
  Regenerate with `pytest --regen-goldens`.

Each scene in scenes.SCENES is a SceneSpec: a name, a zero-arg callable that
returns (list_of_objects, background_color), and optional camera / tolerance
overrides, and for grid scenes `sdf_cache` and an `edit` applied to the Scene.
"""

from __future__ import annotations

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
    # True for scenes whose RT-sampled pixels are sensitive to Taichi's
    # ti.random() stream position — which depends on how many random draws
    # every earlier scene in SCENES made this session, since offline_cache
    # and ti.init(random_seed=0) fix compile output and the *seed*, not the
    # runtime stream position. Their golden is only valid when captured (and
    # compared) as part of the full, unfiltered suite — see the "isolation
    # trap" note in test_golden()'s --regen-goldens branch below.
    order_sensitive: bool = False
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
    # "wgsl": the golden is the WGSL path tracer's render (render_scene_wgsl),
    # not Taichi's. For the grid scenes: Taichi's grid render differs from its
    # own analytic render of the same geometry (a cached, unedited composite
    # is MAE 0.030 off composite_three; grain, pale metal), while the WGSL one
    # matches it (Docs/plans/baked_grid_wgsl.md). Deterministic (seeded), so
    # such a golden can be regenerated alone. Needs wgpu. Every golden is
    # WGSL's since 0.2.0 (the move off Taichi); "taichi" renders a spec with
    # Taichi's path tracer (render_scene) for comparisons.
    renderer: str = "wgsl"


# ── Rendering ──────────────────────────────────────────────────────────────────

GOLDEN_WGSL_SAMPLES = 128  # a WGSL golden's samples per pixel (seed 0)
GOLDEN_RT_SAMPLES = 8  # accumulated path-tracer samples — matches
                       # test_shading_pass.py's SAMPLES, enough to average
                       # out per-sample noise without costing much wall time.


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


def render_scene_wgsl(spec: "SceneSpec", res: Tuple[int, int] = GOLDEN_RES) -> np.ndarray:
    """The scene built and edited on Taichi (the grid edits still run there),
    path-traced by the WGSL renderer: GOLDEN_WGSL_SAMPLES samples of up to 3
    bounces, seed 0. Float32 (W, H, 3) in [0, 1], as render_scene."""
    from fluidform.ir.from_scene import wgsl_inputs
    scene = _build_scene(spec, res)
    ws, mats, lights, env = wgsl_inputs(scene)
    img = ws.path_trace(spec.cam_pos, spec.cam_target, mats, lights, env, res,
                        samples=GOLDEN_WGSL_SAMPLES, max_bounces=3, seed=0)
    return np.asarray(img, np.float32)


def render_scene(spec: "SceneSpec", res: Tuple[int, int] = GOLDEN_RES) -> np.ndarray:
    """
    Build the scene, run visibility + the RT path tracer, return the
    tonemapped pixel buffer as float32 (W, H, 3) in [0, 1].

    Caller must have already called ti.init(arch=ti.cpu). Intended to be
    invoked many times inside a single Taichi session — each call creates a
    new Scene (accumulating some Taichi field allocations, bounded).
    """
    import taichi as ti

    scene = _build_scene(spec, res)
    scene._ensure_grid_clean()
    scene.sync_uniforms()
    u = scene.uniforms[None]

    cam_v = ti.Vector(list(spec.cam_pos))
    cam_t = ti.Vector(list(spec.cam_target))

    scene.render_visibility(
        cam_v,
        cam_t,
        1,                # oob_mode
        int(u.has_bv),
        u.bv_center,
        u.bv_bounds,
        1,                # pixel_stride
        1,                # quality (high)
        1,                # show_refs
    )

    scene._rt_clear()
    for frame_idx in range(GOLDEN_RT_SAMPLES):
        scene.render_raytrace_sample(cam_v, cam_t, frame_idx, 1, 3)
    scene._rt_tonemap()

    return scene.pixels_accum.to_numpy().astype(np.float32)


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

    ok = (mae <= tol_mae) and (max_abs <= tol_max)
    detail = (f"MAE={mae:.5f} (tol {tol_mae:.5f}), "
              f"max={max_abs:.5f} (tol {tol_max:.5f})")
    return CompareResult(ok=ok, mae=mae, max_abs=max_abs,
                         shape_match=True, detail=detail)
