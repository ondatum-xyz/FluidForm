"""
Tests/test_shading_compile_perf.py
===================================
Compile-time and correctness benchmark for the FluidForm shading pipeline.

Goals
-----
- Measure cold-start (no Taichi offline cache) kernel compile times.
- Measure warm-start (cache present) kernel compile times.
- Compare fresh-process Direct cold compiles with opaque and glass materials;
  require one kernel instance across alpha changes.
- Validate that pixel output does not regress vs a stored baseline.
- Fail loudly if any kernel exceeds its time budget.

Usage
-----
    # Full benchmark (clears cache first → cold timings, then warm):
    python Tests/test_shading_compile_perf.py

    # Skip cache-clear (warm timings only):
    python Tests/test_shading_compile_perf.py --warm-only

    # Write a new pixel baseline:
    python Tests/test_shading_compile_perf.py --write-baseline

    # Only run correctness check (no time limits):
    python Tests/test_shading_compile_perf.py --correctness-only

Time budgets (configurable via env-vars or CLI)
-----------------------------------------------
    FLUIDFORM_BUDGET_COLD_S    — cold compile budget per kernel (default 15 s)
    FLUIDFORM_BUDGET_WARM_S    — warm compile budget per kernel (default  1 s)
    FLUIDFORM_BUDGET_TOTAL_RATIO — first-frame time / reference compile (default 8.5)
    FLUIDFORM_BUDGET_TIER0_RATIO — 19-type tier-0 compile / reference   (default 12.5)
"""

from __future__ import annotations

import argparse
import math
import os
import shutil
import sys
import time
from pathlib import Path
from typing import NamedTuple

import numpy as np

# ── Path setup ─────────────────────────────────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

# ── Budgets ────────────────────────────────────────────────────────────────────
# Issue #82: was 60 s, which stopped being a meaningful guard once B1/B2
# dropped the visibility kernel's cold compile to ~4 s — a 15x-loose budget
# can't catch a regression. 15 s keeps ~4x headroom for slower/loaded machines
# while still failing on a real blow-up. Override via the env-var if CI needs
# more slack.
BUDGET_COLD_S  = float(os.environ.get("FLUIDFORM_BUDGET_COLD_S",  "15"))
BUDGET_WARM_S  = float(os.environ.get("FLUIDFORM_BUDGET_WARM_S",   "1"))
# Time to an interactive tier-0 view. Aug 2026 took this from 14.4 s to 4.8 s
# on the 19-distinct-type scene by (a) not warming render_visibility when
# nothing consumes its G-buffer and (b) ti.static-gating the SDF-grid path out
# of _trace_primary_hit when sdf_cache is off. Those checks were a 10 s / 9 s
# wall-clock budget until Sep 2026; they are now ratios, below.

# The two type-diversity checks below are budgeted as a *ratio* to a fixed
# reference compile (Tests/_compile_reference.py), not in seconds: absolute
# budgets failed on unmodified code whenever the machine was under background
# load. Calibrated Sep 2026 (Metal, heavy background load): 7.0-10.0x
# normally, 14.4-20.3x with render_visibility forced back on (the issue #81
# regression). 12.5x sits between the two.
BUDGET_TIER0_RATIO = float(os.environ.get("FLUIDFORM_BUDGET_TIER0_RATIO", "12.5"))
# Same idea for total_first_frame on the minimal scene (ti.init to first
# precompiled frame): 5.2-6.2x normally, 11.2-12.0x with the visibility pass
# forced back on, identically on origin/main and after the Sep 2026 perf work.
BUDGET_TOTAL_RATIO = float(os.environ.get("FLUIDFORM_BUDGET_TOTAL_RATIO", "8.5"))

BASELINE_PATH = Path(__file__).parent / "baseline_pixels.npy"
PIXEL_MAE_THRESHOLD = 1.0 / 255.0   # 1 LSB mean absolute error

# ── Taichi cache path (platform-aware) ────────────────────────────────────────

def _taichi_cache_dir() -> Path:
    """Return the Taichi offline-cache directory for this platform.

    BUG HISTORY: this used to do
        base = Path(os.environ.get("TAICHI_OFFLINE_CACHE_FILE_PATH", ""))
        if base.exists(): return base
    When the env var is unset, `Path("")` == `Path(".")`, which always
    `.exists()` — so this silently returned the *current working directory*.
    `clear_taichi_cache()` then ran `shutil.rmtree()` on it, deleting an
    entire project checkout when the suite was run from the repo root
    without that env var set. Only trust the env var when it is non-empty.
    """
    env_value = os.environ.get("TAICHI_OFFLINE_CACHE_FILE_PATH", "")
    if env_value:
        return Path(env_value)

    # Ask Taichi where it actually caches rather than guessing per-platform.
    # The hardcoded darwin guess (~/Library/Caches/taichi) was wrong for
    # Taichi 1.7.4, which uses ~/.cache/taichi/ticache on macOS — so every
    # "cold" run silently measured a warm cache and passed its budget.
    try:
        from taichi.lang import impl
        configured = impl.default_cfg().offline_cache_file_path
        if configured:
            return Path(configured)
    except Exception:
        pass

    if sys.platform == "win32":
        local = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
        return local / "taichi" / "Cache"
    return Path.home() / ".cache" / "taichi"


def clear_taichi_cache() -> None:
    """Delete the Taichi offline cache so the next run is a true cold start."""
    cache_dir = _taichi_cache_dir().resolve()

    # Safety net: refuse to delete anything that contains, is contained by,
    # or equals this repo. A future bug in _taichi_cache_dir() resolving to
    # cwd (or a repo ancestor) must not be able to repeat the incident above.
    repo_root = Path(__file__).resolve().parent.parent
    if cache_dir == repo_root or repo_root in cache_dir.parents or cache_dir in repo_root.parents:
        print(f"  [cache] Refusing to delete suspicious cache path: {cache_dir}")
        return

    if cache_dir.exists():
        shutil.rmtree(cache_dir, ignore_errors=True)
        print(f"  [cache] Cleared: {cache_dir}")
    else:
        print(f"  [cache] Nothing to clear ({cache_dir} not found)")


# ── Minimal scene factory ──────────────────────────────────────────────────────

def _build_minimal_scene(res=(320, 180)):
    """
    Construct a representative but lightweight scene for compilation timing.
    Uses a small resolution so rendering finishes quickly after compile.
    Includes one of each primitive family to exercise all dispatch branches.
    """
    import taichi as ti
    from fluidform.primitives import (
        Box, Sphere, Cylinder, Torus, Helix, Capsule, Cone
    )
    from fluidform.scene_renderer import Scene, BuildVolume

    sphere   = Sphere(center=ti.Vector([0.0,  5.0,  0.0]), radius=4.0)
    box      = Box(center=ti.Vector([10.0,  5.0,  0.0]), bounds=ti.Vector([3.0, 3.0, 3.0]))
    cylinder = Cylinder(radius=3.0, height=8.0, center=ti.Vector([-10.0, 5.0, 0.0]))
    torus    = Torus(center=ti.Vector([0.0,  5.0, 10.0]), tx=3.0, ty=1.0)
    helix    = Helix(radius=2.0, height=6.0, pitch=1.5, thickness=0.4,
                     center=ti.Vector([10.0, 5.0, 10.0]))
    capsule  = Capsule(height=6.0, radius=2.0, center=ti.Vector([-10.0, 5.0, 10.0]))
    cone     = Cone(radius_1=0.0, radius_2=3.0, height=7.0,
                    center=ti.Vector([0.0, 5.0, -10.0]))

    bv = BuildVolume(center=[0.0, 15.0, 0.0], size=[40.0, 30.0, 40.0])

    scene = Scene(
        name="CompileTest",
        res=res,
        build_volume=bv,
        objects=[sphere, box, cylinder, torus, helix, capsule, cone],
        headless=True,   # precompile()/show_loading() no-op cleanly headless;
                         # a real window isn't needed to time kernel compiles
                         # and creating one here crashed WindowServer once already
    )
    return scene


def _build_heavy_scene(n_objects: int = 30, res=(320, 180)):
    """
    Stress scene with `n_objects` primitives to exercise the static unroll path.
    Tests that compile time scales sub-linearly as object count grows.
    """
    import taichi as ti
    from fluidform.primitives import Sphere
    from fluidform.scene_renderer import Scene

    objects = []
    for i in range(n_objects):
        angle = 2 * math.pi * i / n_objects
        x = 20.0 * math.cos(angle)
        z = 20.0 * math.sin(angle)
        objects.append(Sphere(center=ti.Vector([x, 5.0, z]), radius=2.0))

    return Scene(name=f"HeavyTest_{n_objects}", res=res, objects=objects, headless=True)


def _build_many_type_scene(res=(320, 180)):
    """One object of every analytic primitive type — the case that actually
    costs compile time.

    Compile time is driven by distinct *types*, not object count: each type in
    `used_type_ids` adds a branch to `evaluate_primitive`, which Taichi inlines
    at every one of `Scene._SDF_INLINE_SITES` call sites. Measured on this
    repo: 250 identical spheres compile in 5.9 s (flat vs 30 spheres at 6.0 s),
    while these 19 distinct types take 14.2 s. `_build_heavy_scene` above
    exercises object-count scaling; this exercises the axis that matters.
    """
    import taichi as ti
    from fluidform.primitives import (
        Box, Sphere, Cylinder, Torus, Helix, Capsule, Cone, Pipe, Pyramid,
        RoundedBox, Ellipsoid, HexPrism, Octahedron, RoundedCylinder, Link,
        TriangularPrism, CutSphere, CutHollowSphere, SolidAngle,
    )
    from fluidform.scene_renderer import Scene

    def c(i):
        return ti.Vector([i * 3.0 - 27.0, 5.0, 0.0])

    objects = [
        Box(center=c(0), bounds=ti.Vector([2.0, 2.0, 2.0])),
        Sphere(center=c(1), radius=2.0),
        Cylinder(center=c(2), radius=2.0, height=4.0),
        Torus(center=c(3), tx=2.0, ty=0.5),
        Helix(center=c(4), radius=2.0, height=4.0, pitch=1.0, thickness=0.3),
        Capsule(center=c(5), height=4.0, radius=1.0),
        Cone(center=c(6), radius_1=0.0, radius_2=2.0, height=4.0),
        Pipe(center=c(7), height=4.0, radius=2.0, thickness=0.3),
        Pyramid(center=c(8), height=4.0, base_size=2.0),
        RoundedBox(center=c(9), bounds=ti.Vector([2.0, 2.0, 2.0]), radius=0.3),
        Ellipsoid(center=c(10), radii=ti.Vector([2.0, 1.5, 1.0])),
        HexPrism(center=c(11), radius=2.0, height=4.0),
        Octahedron(center=c(12), size=2.0),
        RoundedCylinder(center=c(13), radius=2.0, rounding=0.3, height=4.0),
        Link(center=c(14), length=2.0, ring_radius=1.0, tube_radius=0.3),
        TriangularPrism(center=c(15), base_radius=2.0, height=4.0),
        CutSphere(center=c(16), radius=2.0, cut_height=0.5),
        CutHollowSphere(center=c(17), radius=2.0, cut_height=0.5, thickness=0.2),
        SolidAngle(center=c(18), radius=2.0, half_angle=0.5),
    ]
    return Scene(name="ManyTypeTest", res=res, objects=objects, headless=True)


# ── Timing helpers ─────────────────────────────────────────────────────────────

class KernelTimes(NamedTuple):
    visibility_s: float
    shading_s: float
    total_s: float   # wall time from Scene.__init__ start to first frame



def _time_precompile(scene) -> KernelTimes:
    """
    Call scene.precompile() and parse the timing it already measures internally.
    Falls back to wall-clock measurement if internal timing is unavailable.
    """
    t0 = time.perf_counter()

    # precompile() already prints "[FluidForm] Compiling ..." messages with
    # elapsed times stored in the return value (if present).
    result = scene.precompile()

    total = time.perf_counter() - t0

    # Try to extract per-kernel times from the return dict (if the refactored
    # precompile() returns them); fall back to 0 as a sentinel.
    if isinstance(result, dict):
        vis  = result.get("visibility_s", 0.0)
        shad = result.get("shading_s",    0.0)
    else:
        vis  = 0.0
        shad = 0.0

    return KernelTimes(visibility_s=vis, shading_s=shad, total_s=total)


def _render_to_numpy(scene) -> np.ndarray:
    """Render one frame and return pixels as uint8 (H, W, 3)."""
    scene.render()
    buf = scene.pixels_accum.to_numpy() if scene._accum_count > 1 else scene.pixels.to_numpy()
    img = (buf.clip(0.0, 1.0) * 255.0).astype(np.uint8)
    return img.transpose(1, 0, 2)[::-1]   # (W,H,3) → (H,W,3) with Y-flip


# ── Test cases ─────────────────────────────────────────────────────────────────

class Result(NamedTuple):
    name: str
    passed: bool
    detail: str


def _col(code: str, text: str) -> str:
    return f"\033[{code}m{text}\033[0m" if sys.stdout.isatty() else text


# NOTE: the five `check_*` functions below take a `scene`/`times` arg that is
# never a pytest fixture — they're plain helpers invoked directly by run_all()
# for the standalone-script usage documented at the top of this file. They
# used to be named `test_*`, which made pytest try to collect them as tests
# and inject `scene`/`times` as fixtures that don't exist, erroring every
# collection with "fixture 'scene' not found". Renaming them off the `test_`
# prefix stops pytest from collecting them at all; the fixture-free checks
# below (test_static_unroll_count, test_kernel_param_count,
# test_phase6_grid_flag_is_hoisted, test_heavy_scene_scales) keep the `test_`
# prefix and remain real pytest tests.

def check_cold_visibility_budget(scene, times: KernelTimes) -> Result:
    """Visibility kernel cold compile must be under BUDGET_COLD_S."""
    name = "cold_visibility_budget"
    if times.visibility_s == 0.0:
        return Result(name, True, "no per-kernel timing (skipped)")
    ok = times.visibility_s < BUDGET_COLD_S
    return Result(name, ok,
                  f"{times.visibility_s:.1f}s (budget {BUDGET_COLD_S:.0f}s)")


def check_cold_shading_budget(scene, times: KernelTimes) -> Result:
    """Shading kernel cold compile must be under BUDGET_COLD_S."""
    name = "cold_shading_budget"
    if times.shading_s == 0.0:
        return Result(name, True, "no per-kernel timing (skipped)")
    ok = times.shading_s < BUDGET_COLD_S
    return Result(name, ok,
                  f"{times.shading_s:.1f}s (budget {BUDGET_COLD_S:.0f}s)")


def check_total_first_frame(scene, times: KernelTimes) -> Result:
    """Time to first rendered frame, relative to a reference compile, must be
    under BUDGET_TOTAL_RATIO (see _compile_reference.py for why a ratio)."""
    from Tests._compile_reference import reference_compile_s
    name = "total_first_frame"
    ref_s = 0.5 * (reference_compile_s() + reference_compile_s())
    ratio = times.total_s / ref_s
    ok = ratio < BUDGET_TOTAL_RATIO
    return Result(name, ok,
                  f"{ratio:.1f}x reference ({times.total_s:.1f}s vs {ref_s:.2f}s; "
                  f"budget {BUDGET_TOTAL_RATIO:.1f}x)")





def check_warm_recompile(scene) -> Result:
    """
    A second precompile() on the same process (cache already hot) should return
    in under BUDGET_WARM_S (kernels already JIT'd, no LLVM work needed).
    """
    name = "warm_recompile"
    t0 = time.perf_counter()
    scene.precompile()
    elapsed = time.perf_counter() - t0
    ok = elapsed < BUDGET_WARM_S
    return Result(name, ok, f"{elapsed:.3f}s (budget {BUDGET_WARM_S:.1f}s)")


def check_pixel_regression(scene, write_baseline: bool = False) -> Result:
    """
    Render one frame and compare against the stored baseline.
    Passes if mean absolute error per channel < PIXEL_MAE_THRESHOLD (1 LSB).
    """
    name = "pixel_regression"
    pixels = _render_to_numpy(scene)

    if write_baseline:
        np.save(BASELINE_PATH, pixels)
        return Result(name, True, f"Baseline written → {BASELINE_PATH}")

    if not BASELINE_PATH.exists():
        return Result(name, True,
                      "No baseline found — run with --write-baseline to create one (skipped)")

    baseline = np.load(BASELINE_PATH)
    if baseline.shape != pixels.shape:
        return Result(name, False,
                      f"Shape mismatch: got {pixels.shape}, baseline {baseline.shape}")

    mae = np.mean(np.abs(pixels.astype(float) - baseline.astype(float))) / 255.0
    ok  = mae < PIXEL_MAE_THRESHOLD
    return Result(name, ok, f"MAE={mae:.6f} (threshold {PIXEL_MAE_THRESHOLD:.6f})")


def _direct_compile_probe(glass: bool) -> dict:
    """Fresh-process cold Direct compile, then change alpha without recompiling."""
    import taichi as ti
    from Tests._compile_reference import timed_against_reference

    ti.init(arch=ti.gpu, offline_cache=False)
    scene = _build_minimal_scene()
    for obj in scene.objects:
        obj.material.alpha = 0.2 if glass else 1.0
    scene.sync_materials()
    scene._build_bvh()
    scene.sync_uniforms()
    cam = scene.camera

    def render():
        scene.render_raytrace_motion(cam.pos, cam.target, 1, scene.sdf_cache)
        ti.sync()

    cold_s, reference_s = timed_against_reference(render)
    primal = scene.render_raytrace_motion._primal
    kernels = set(primal.compiled_kernels)
    for obj in scene.objects:
        obj.material.alpha = 1.0 if glass else 0.2
    scene.sync_materials()
    t0 = time.perf_counter()
    render()
    transition_s = time.perf_counter() - t0
    return dict(cold_s=cold_s, reference_s=reference_s,
                normalized=cold_s / reference_s, transition_s=transition_s,
                single_instance=len(kernels) == 1 and set(primal.compiled_kernels) == kernels)


def check_direct_glass_compile() -> Result:
    """Glass must not add a Direct kernel instance or a cold compile penalty.

    Isolated processes disable the offline cache, so neither case inherits
    compiled kernels from the main suite. Normalize to the existing synthetic
    reference to reduce sensitivity to background CPU load.
    """
    import json
    import subprocess

    name = "direct_glass_compile"
    try:
        measurements = {}
        for material in ("opaque", "glass"):
            process = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()),
                 "--direct-compile-probe", material],
                cwd=REPO_ROOT, capture_output=True, text=True, timeout=120)
            if process.returncode:
                return Result(name, False, process.stderr[-2000:] or process.stdout[-2000:])
            record = next(line[len("DIRECT_COMPILE "):] for line in process.stdout.splitlines()
                          if line.startswith("DIRECT_COMPILE "))
            measurements[material] = json.loads(record)
        opaque, glass = measurements["opaque"], measurements["glass"]
        ratio = glass["normalized"] / opaque["normalized"]
        # No feature specialization is allowed. Timing is a secondary guard;
        # modest headroom absorbs noise even after reference normalization.
        ok = (opaque["single_instance"] and glass["single_instance"]
              and max(opaque["cold_s"], glass["cold_s"]) < BUDGET_COLD_S
              and max(opaque["transition_s"], glass["transition_s"]) < BUDGET_WARM_S
              and ratio < 1.5)
        detail = (f'cold opaque {opaque["cold_s"]:.2f}s, glass {glass["cold_s"]:.2f}s; '
                  f'{ratio:.2f}x normalized (budget <1.5x); '
                  f'one instance: {opaque["single_instance"] and glass["single_instance"]}; '
                  f'alpha transition {opaque["transition_s"]:.3f}/{glass["transition_s"]:.3f}s')
        return Result(name, ok, detail)
    except Exception as exc:
        return Result(name, False, f"Exception: {exc}")


def test_static_unroll_count() -> Result:
    """
    Static analysis: verify that get_object_sdf does NOT use ti.static(range(...))
    over more than 16 iterations (i.e. the runtime dispatch refactor is in place).

    This is a source-level check — no GPU needed.
    """
    name = "static_unroll_count"
    src = (REPO_ROOT / "fluidform" / "scene_renderer.py").read_text()

    # Find get_object_sdf body and check for large static range
    import re
    # Match 'ti.static(range(N))' where N > 16
    matches = re.findall(r'ti\.static\(range\((\d+|len\(self\.objects\))[^)]*\)\)', src)
    large = [m for m in matches if m == "len(self.objects)" or
             (m.isdigit() and int(m) > 16)]
    ok = len(large) == 0
    detail = (f"Found {len(large)} large static unroll(s): {large}"
              if not ok else "No large static unrolls detected")
    return Result(name, ok, detail)


def test_phase6_grid_flag_is_hoisted() -> Result:
    """
    Regression gate for the grid/analytic dual path's hot-loop cost.

    Phase 6 originally made the grid the unconditional primary path with no
    branch at all. That was superseded (commit 9168564, documented in
    SceneRenderer.py's per-kernel "Hoist per-frame flags..." comments, e.g.
    ~line 3402): render kernels branch per-step on `use_grid`, a plain local
    variable read from `self.use_sdf_cache[None]` exactly once per kernel
    invocation, specifically to skip the grid's 8 texture reads/step on
    analytic-only scenes. That's a deliberate, reasonable trade-off, not a
    regression — the actual invariant worth gating is that
    `self.use_sdf_cache[None]` (a Taichi field global-memory read) is never
    read more than once inside any single kernel/func body. Reading it again
    inside the per-step sphere-march loop, instead of reusing the hoisted
    local, would reintroduce the per-iteration memory-load cost the hoist was
    added to avoid.

    Regression gate: fail if any @ti.kernel / @ti.func body in
    SceneRenderer.py contains more than one occurrence of
    `self.use_sdf_cache[None]`. Plain Python setup/control methods
    (_ensure_grid_clean, _require_grid, sync_objects_to_gpu, __init__) are
    exempt — they aren't hot loops, so re-reading the field there costs
    nothing measurable.
    """
    name = "phase6_grid_flag_is_hoisted"
    src = (REPO_ROOT / "fluidform" / "scene_renderer.py").read_text()

    import re
    # Split into per-method chunks on 4-space-indented `def` lines (all
    # kernels/funcs in Scene live at this indent level), tracking whether
    # each is preceded by @ti.kernel / @ti.func.
    def_matches = list(re.finditer(r"^    def (\w+)\(", src, re.MULTILINE))
    chunk_bounds = [m.start() for m in def_matches] + [len(src)]

    offenders = []
    for m, start, end in zip(def_matches, chunk_bounds, chunk_bounds[1:]):
        method_name = m.group(1)
        preceding = src[:start]
        prev_lines = [l for l in preceding.splitlines()[-3:]]
        is_kernel_or_func = any(
            l.strip() in ("@ti.kernel", "@ti.func") for l in prev_lines
        )
        if not is_kernel_or_func:
            continue
        chunk = src[start:end]
        count = chunk.count("self.use_sdf_cache[None]")
        if count > 1:
            offenders.append((method_name, count))

    ok = len(offenders) == 0
    detail = (
        f"self.use_sdf_cache[None] read more than once in: "
        f"{', '.join(f'{n} ({c}x)' for n, c in offenders)} — hoist to a "
        "local var once per kernel instead"
        if not ok
        else "use_sdf_cache[None] is read at most once per kernel/func body "
             "(hoisted-flag invariant holds)"
    )
    return Result(name, ok, detail)


def test_kernel_param_count() -> Result:
    """
    Static analysis: the hot render kernels must have ≤ 10 kernel parameters
    each (the uniforms-struct refactor's target).  Counts typed annotations
    in each def signature.

    The old monolithic render_shading kernel this check originally targeted
    was removed when the raster shading pipeline (render_shading_q0/q1) was
    replaced by the RT-based renderer. The kernels precompile() now warms —
    render_visibility and render_raytrace_motion — plus render_raytrace_sample
    (the full-quality RT kernel) are the current equivalent hot paths, so
    unlike the old version of this check, a missing kernel is a *failure*
    (likely renamed again) rather than a silent pass.
    """
    name = "kernel_param_count"
    src = (REPO_ROOT / "fluidform" / "scene_renderer.py").read_text()

    import re
    kernels = ["render_visibility", "render_raytrace_motion", "render_raytrace_sample"]
    missing = []
    offenders = []
    counts = []
    for kernel in kernels:
        m = re.search(rf'def {kernel}\(self,(.*?)\):', src, re.DOTALL)
        if not m:
            missing.append(kernel)
            continue
        param_block = m.group(1)
        # Count occurrences of ': ti.' or ': int' as typed parameter boundaries
        n_params = len(re.findall(r':\s*ti\.|:\s*int', param_block))
        counts.append(f"{kernel}={n_params}")
        if n_params > 10:
            offenders.append((kernel, n_params))

    ok = not missing and not offenders
    if missing:
        detail = f"kernel(s) not found (renamed again?): {', '.join(missing)}"
    elif offenders:
        detail = (f"exceeds ≤10 param budget: "
                  f"{', '.join(f'{k} ({n})' for k, n in offenders)}")
    else:
        detail = f"all ≤ 10 typed params ({', '.join(counts)})"
    return Result(name, ok, detail)


def test_heavy_scene_scales(n_objects: int = 30) -> Result:
    """
    A scene with n_objects spheres must compile in < BUDGET_COLD_S.
    Primarily checks that compile time does not scale as O(N) with object count.
    """
    name = f"heavy_scene_{n_objects}_objects"
    try:
        scene = _build_heavy_scene(n_objects)
        times = _time_precompile(scene)
        ok = times.total_s < BUDGET_COLD_S
        return Result(name, ok, f"{times.total_s:.1f}s for {n_objects} objects")
    except Exception as exc:
        return Result(name, False, f"Exception: {exc}")


def test_tier0_compile_scales_with_type_diversity() -> Result:
    """Tier 0 must stay quick to compile as distinct primitive types grow.

    Distinct types — not object count — are what drive compile time: each type
    adds a branch to `evaluate_primitive`, which Taichi inlines at every call
    site. Measured on this 19-type scene: 14.4 s before the Aug 2026 gates,
    4.8 s after, from two changes that this test is the regression guard for:

      * `render_visibility` is not warmed when nothing consumes its G-buffer
        (see Scene._needs_visibility) — it contributes nothing to the raster
        image, so on a default scene it was ~7 s for a buffer no one read.
      * the SDF-grid path is `ti.static`-gated out of `_trace_primary_hit`
        when `sdf_cache` is off — `sample_sdf_grid` is a 256³ trilinear fetch
        that was compiled into every scene regardless (~2.3 s).

    Gate at 9 s: comfortably above the ~4.8 s measured, far below the 14.4 s
    that either gate regressing would restore.
    """
    name = "tier0_compile_type_diversity"
    try:
        from Tests._compile_reference import timed_against_reference
        scene = _build_many_type_scene()
        n_types = len(scene.used_type_ids)
        total_s, ref_s = timed_against_reference(scene.precompile)
        ratio = total_s / ref_s
        ok = ratio < BUDGET_TIER0_RATIO
        return Result(name, ok,
                      f"{ratio:.1f}x reference ({total_s:.1f}s vs {ref_s:.2f}s) "
                      f"for {n_types} distinct types (budget {BUDGET_TIER0_RATIO:.1f}x; "
                      f"4.8s idle when set, 14.4s pre-gates)")
    except Exception as exc:
        return Result(name, False, f"Exception: {exc}")


def test_picking_scene_cold_compile() -> Result:
    """Issue #81: the worst realistic cold case — a picking-enabled scene.

    Every other cold number in this suite skips render_visibility because its
    scenes never enable a G-buffer consumer. A scene with `material_selection`
    on used to come in at 15.0 s cold, over the 10 s budget, entirely from
    `render_visibility`'s ~9 s compile.

    Fixed by no longer forcing the visibility pass on for `material_selection`
    alone (it only needs to run once something is actually *picked* —
    `pick_object_at` fills the G-buffer on demand, see
    test_pick_object_at_fills_never_rendered_buffer in test_visibility_pass.py)
    — 15.0 s -> ~6.3 s. (Until October 2026 this test was named for SSAO too;
    SSAO has since been removed.)
    """
    name = "picking_scene_cold_compile"
    try:
        from Tests._compile_reference import timed_against_reference
        scene = _build_many_type_scene()
        scene.material_selection = True
        total_s, ref_s = timed_against_reference(scene.precompile)
        ratio = total_s / ref_s
        ok = ratio < BUDGET_TIER0_RATIO
        return Result(name, ok,
                      f"{ratio:.1f}x reference ({total_s:.1f}s vs {ref_s:.2f}s) "
                      f"with picking enabled, nothing selected (budget "
                      f"{BUDGET_TIER0_RATIO:.1f}x; forcing the visibility pass "
                      "back on measures 14-20x)")
    except Exception as exc:
        return Result(name, False, f"Exception: {exc}")


def test_visibility_gate_matches_consumers() -> Result:
    """`_needs_visibility()` must track exactly the G-buffer's consumers.

    The gate is only safe because picking and the overhang overlay are
    the sole readers of vis_id/vis_depth. If a new consumer is added without
    updating the predicate, it silently reads a G-buffer that render_raster
    never filled — a correctness bug that no timing test would catch.
    """
    name = "visibility_gate_matches_consumers"
    src = (REPO_ROOT / "fluidform" / "scene_renderer.py").read_text()

    import re
    # Readers of the G-buffer, excluding the writes in render_visibility itself
    # and the field declarations.
    readers = set()
    for m in re.finditer(r"self\.(vis_id|vis_depth)\[([^\]]+)\]", src):
        line_start = src.rfind("\n", 0, m.start()) + 1
        line = src[line_start:src.find("\n", m.start())]
        if "=" in line and line.split("=")[0].strip().endswith("]"):
            continue  # a write
        # find enclosing def
        preceding = src[:m.start()]
        d = list(re.finditer(r"^    def (\w+)\(", preceding, re.MULTILINE))
        if d:
            readers.add(d[-1].group(1))

    known = {"render_visibility", "apply_overhang_overlay", "apply_feature_overlay",
             "pick_object_at", "_apply_highlight_overlay"}
    unexpected = readers - known
    ok = not unexpected
    detail = (f"unexpected G-buffer reader(s): {sorted(unexpected)} — update "
              "_needs_visibility() or they will read an unfilled buffer"
              if unexpected else
              f"readers all accounted for ({len(readers)} found)")
    return Result(name, ok, detail)


# ── Runner ─────────────────────────────────────────────────────────────────────

def _print_header(text: str) -> None:
    width = 70
    print()
    print("─" * width)
    print(f"  {text}")
    print("─" * width)


def _print_result(r: Result) -> None:
    icon = _col("32", "PASS") if r.passed else _col("31", "FAIL")
    print(f"  [{icon}] {r.name:<45} {r.detail}")


def run_all(args: argparse.Namespace) -> bool:
    all_passed = True
    results: list[Result] = []

    # ── Static analysis (no GPU needed) ───────────────────────────────────────
    _print_header("Static analysis (source-level, no GPU)")
    for r in [
        test_static_unroll_count(),
        test_kernel_param_count(),
        test_phase6_grid_flag_is_hoisted(),
        test_visibility_gate_matches_consumers(),
    ]:
        _print_result(r)
        results.append(r)
        if not r.passed:
            all_passed = False

    if args.correctness_only:
        _print_header("Skipping runtime tests (--correctness-only)")
        return all_passed

    # Retain the requested directory before clear_taichi_cache removes it.
    # Pass it explicitly: TAICHI_OFFLINE_CACHE_FILE_PATH is our CLI override,
    # not a Taichi configuration variable.
    cache_dir = _taichi_cache_dir()

    # ── Cold-start timing ─────────────────────────────────────────────────────
    if not args.warm_only:
        _print_header("Cold compile (cache cleared)")
        clear_taichi_cache()

    _print_header("Building minimal scene & precompiling")
    t_start = time.perf_counter()

    import taichi as ti
    ti.init(arch=ti.gpu, offline_cache=True, offline_cache_file_path=str(cache_dir))

    scene   = _build_minimal_scene()
    times   = _time_precompile(scene)
    t_total = time.perf_counter() - t_start
    # Replace total_s with wall time measured from before ti.init/Scene
    # construction, keeping the per-kernel times _time_precompile parsed.
    times   = KernelTimes(times.visibility_s, times.shading_s, t_total)

    print(f"  Visibility : {times.visibility_s:.2f}s")
    print(f"  Shading    : {times.shading_s:.2f}s")
    print(f"  Total      : {times.total_s:.2f}s")

    cold_tests = [
        check_cold_visibility_budget(scene, times),
        check_cold_shading_budget(scene, times),
        check_total_first_frame(scene, times),
    ]

    _print_header("Cold compile results")
    for r in cold_tests:
        _print_result(r)
        results.append(r)
        if not r.passed:
            all_passed = False

    if not args.warm_only:
        _print_header("Direct cold compile: opaque vs glass (isolated processes)")
        r = check_direct_glass_compile()
        _print_result(r)
        results.append(r)
        if not r.passed:
            all_passed = False

    # ── Warm recompile ────────────────────────────────────────────────────────
    _print_header("Warm recompile (same process)")
    r = check_warm_recompile(scene)
    _print_result(r)
    results.append(r)
    if not r.passed:
        all_passed = False

    # ── Pixel regression ──────────────────────────────────────────────────────
    _print_header("Pixel regression")
    r = check_pixel_regression(scene, write_baseline=args.write_baseline)
    _print_result(r)
    results.append(r)
    if not r.passed:
        all_passed = False

    # ── Heavy scene scaling ───────────────────────────────────────────────────
    if not args.skip_heavy:
        _print_header("Heavy scene compile scaling")
        for r in [
            test_heavy_scene_scales(n_objects=30),
            test_tier0_compile_scales_with_type_diversity(),
            test_picking_scene_cold_compile(),
        ]:
            _print_result(r)
            results.append(r)
            if not r.passed:
                all_passed = False

    # ── Summary ───────────────────────────────────────────────────────────────
    n_pass = sum(1 for r in results if r.passed)
    n_fail = sum(1 for r in results if not r.passed)
    _print_header(f"Summary: {n_pass} passed, {n_fail} failed")

    if not all_passed:
        print(_col("31", "\n  One or more tests failed — see above for details.\n"))
    else:
        print(_col("32", "\n  All tests passed.\n"))

    return all_passed


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--warm-only", action="store_true",
                        help="Skip cache clear; measure warm timings only")
    parser.add_argument("--write-baseline", action="store_true",
                        help="Render and save a new pixel baseline (overwrites existing)")
    parser.add_argument("--correctness-only", action="store_true",
                        help="Run static analysis and pixel regression only; skip timing gates")
    parser.add_argument("--skip-heavy", action="store_true",
                        help="Skip the heavy-scene compile-scaling test")
    parser.add_argument("--direct-compile-probe", choices=("opaque", "glass"),
                        help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.direct_compile_probe:
        import json
        print("DIRECT_COMPILE " + json.dumps(
            _direct_compile_probe(args.direct_compile_probe == "glass")))
        return

    passed = run_all(args)
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
