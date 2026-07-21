#!/usr/bin/env python3
"""
bench_profile_renderer.py — per-kernel timing harness for SceneRenderer.

Every "expensive" / "optimization" comment in SceneRenderer.py is currently
reasoning-based, not measured (see Docs/PERFORMANCE_SESSION_BRIEF.md §5).
This script gives future perf work a real baseline to compare against.

Primary signal: wall-clock `time.perf_counter()` around each render call,
bracketed by `ti.sync()`. This works on every backend and is what's reported
below.

`ti.profiler.kernel_profiler` (Taichi's built-in per-kernel GPU timer) is
also wired up and printed as a bonus, but note its output was empirically
verified empty on this machine's Metal backend (Taichi 1.7.4) — the
`KernelProfiler` docstring only promises detailed metrics for
"the CUDA backend with CUPTI toolkit"; on `arch=ti.cpu` in a throwaway check
it correctly reported per-kernel min/avg/max, so the class itself works, it's
specifically Metal that reports zero results. Since Metal is what this app
ships on, don't rely on its output being non-empty — the wall-clock numbers
above are the real baseline until Taichi's Metal backend implements this (or
until this is run under CUDA).

Not a pytest test: it prints a report and exits 0, no assertions. The rest of
the suite inits Taichi on CPU for determinism (see Tests/goldens/harness.py);
this script uses `arch=ti.gpu` (Metal on this machine) on purpose, since that
is what the shipped app actually runs on.

Usage:
    python Tests/bench_profile_renderer.py [--frames N] [--res W H]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import taichi as ti
ti.init(arch=ti.gpu, offline_cache=True, kernel_profiler=True)

from fluidform.Primitives import Box, Sphere
from fluidform.Infills import Gyroid
from fluidform.SceneRenderer import Scene

CAM_POS = ti.Vector([0.0, 0.0, -40.0])
CAM_TARGET = ti.Vector([0.0, 0.0, 0.0])


def build_simple_scene(res) -> Scene:
    """Single analytic primitive — cheap baseline for comparison."""
    objects = [Box(center=[0, 0, 0], bounds=[8, 8, 8])]
    return Scene(name="profile_simple", res=res, objects=objects,
                 background_color=[0.02, 0.02, 0.04], headless=True)


def build_heavy_scene(res) -> Scene:
    """Dense TPMS lattice + glass sphere + the default 3-light rig —
    representative of the kind of scene that stresses both the bake path
    (dense lattice) and the RT path (glass BSDF, multiple lights)."""
    container = Box(center=[0, 0, 0], bounds=[15, 15, 15],
                     color=(0.7, 0.5, 0.3), alpha=1.0, metallic=0.3,
                     roughness=0.4, ior=1.5, diffusivity=1.0,
                     emissivity=0.0, radiance=(1.0, 1.0, 1.0))
    lattice = Gyroid(period=5.0, thickness=0.6, center=[0, 0, 0],
                      lattice_type='sheet')
    # intersection() mutates and returns `container` in place (CSG op),
    # keeping container's own material — see GeometryObject.intersection.
    lattice_obj = container.intersection(lattice)
    glass = Sphere(center=[20, 0, 0], radius=6.0,
                    color=(0.9, 0.9, 1.0), alpha=0.05, ior=1.5,
                    metallic=0.0, roughness=0.05, diffusivity=1.0,
                    emissivity=0.0, radiance=(1.0, 1.0, 1.0))
    objects = [lattice_obj, glass]
    return Scene(name="profile_heavy", res=res, objects=objects,
                 background_color=[0.05, 0.05, 0.08], headless=True)


def _timed(fn, frames: int) -> float:
    """Run fn() `frames` times, return average ms/call (wall-clock, synced)."""
    ti.sync()
    t0 = time.perf_counter()
    for _ in range(frames):
        fn()
    ti.sync()
    return (time.perf_counter() - t0) * 1000.0 / frames


def time_standard(scene: Scene, frames: int) -> dict[str, float]:
    # set_render_mode flips use_sdf_cache to the mode-appropriate default
    # (_default_cache_for_mode) — needed because a prior time_raytrace() call
    # on this same Scene instance may have switched it to mode 1.
    scene.set_render_mode(0)  # Standard
    scene.sync_uniforms()
    u = scene.uniforms[None]

    vis_ms = _timed(
        lambda: scene.render_visibility(
            CAM_POS, CAM_TARGET, 1, int(u.has_bv), u.bv_center, u.bv_bounds,
            1, 1, 1),
        frames)
    shade_ms = _timed(
        lambda: scene.render_shading_q1(CAM_POS, CAM_TARGET, 1, 1, 1),
        frames)
    return {"render_visibility": vis_ms, "render_shading_q1": shade_ms}


def time_raytrace(scene: Scene, frames: int) -> dict[str, float]:
    scene.set_render_mode(1)  # Ray Trace
    scene.sync_uniforms()
    scene._rt_clear()
    scene._rt_frame_count = 0

    def _sample():
        scene.render_raytrace_sample(CAM_POS, CAM_TARGET,
                                      scene._rt_frame_count, 1,
                                      scene.rt_max_bounces)
        scene._rt_frame_count += 1

    sample_ms = _timed(_sample, frames)
    return {"render_raytrace_sample": sample_ms}


def time_bake(scene: Scene) -> float:
    scene._grid_dirty = True
    t0 = time.perf_counter()
    scene.bake_sdf_grid()
    ti.sync()
    return (time.perf_counter() - t0) * 1000.0


def _print_table(title: str, rows: dict[str, float]) -> None:
    print(f"\n[{title}]")
    for name, ms in rows.items():
        print(f"  {name:<28} {ms:8.3f} ms/frame")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=30,
                     help="frames to run per scene/mode (default 30)")
    ap.add_argument("--res", type=int, nargs=2, default=(256, 256),
                     metavar=("W", "H"))
    args = ap.parse_args()
    res = tuple(args.res)

    print("=" * 70)
    print(f"SceneRenderer wall-clock kernel baseline — res={res}, "
          f"frames={args.frames}, arch=gpu (Metal)")
    print("=" * 70)

    simple = build_simple_scene(res)
    heavy = build_heavy_scene(res)

    # Warm up (JIT compile) before the timed runs so compile time doesn't
    # pollute the per-frame numbers.
    time_standard(simple, 2)
    time_raytrace(simple, 2)
    time_standard(heavy, 2)
    time_raytrace(heavy, 2)
    time_bake(heavy)

    bake_ms = time_bake(heavy)
    print(f"\n[bake_sdf_grid] heavy scene: {bake_ms:.1f} ms")

    _print_table("simple scene / Standard", time_standard(simple, args.frames))
    _print_table("simple scene / Ray Trace", time_raytrace(simple, args.frames))
    _print_table("heavy scene / Standard", time_standard(heavy, args.frames))
    _print_table("heavy scene / Ray Trace", time_raytrace(heavy, args.frames))

    print("\n" + "-" * 70)
    print("ti.profiler bonus output (empirically empty on Metal — see")
    print("module docstring; kept in case this runs under CUDA/CPU)")
    print("-" * 70)
    ti.profiler.print_kernel_profiler_info()


if __name__ == "__main__":
    main()
