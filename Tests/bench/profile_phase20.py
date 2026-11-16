#!/usr/bin/env python3
"""
Phase 20 benchmark — incremental BVH refit vs. full rebuild for per-frame
fluid scenes.

For scenes with N static objects + one live FluidSystem, this measures
_build_bvh() cost per simulated frame two ways:
  - "rebuild every frame": _bvh_topology_dirty forced True each frame,
    exercising the pre-Phase-20 full sort-and-split rebuild path.
  - "refit every frame": only _bvh_dirty is set (as render()'s fluid
    physics-step path does), exercising the new bottom-up refit path.

Also checks numerical agreement: for the same object/particle state, a
refit-computed root AABB must match a from-scratch rebuild's root AABB.
"""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import taichi as ti
ti.init(arch=ti.cpu, offline_cache=True)

from fluidform.primitives import Box
from fluidform.fluid_system import FluidSystem
from fluidform.scene_renderer import Scene

N_REPEATS = 8
DT = 1.0 / 30.0


def make_scene(n_static):
    objects = [Box(center=ti.Vector([float(i) * 3, 0, 0]), bounds=ti.Vector([1.0, 1.0, 1.0]))
               for i in range(n_static)]
    fluid = FluidSystem(max_particles=500, domain_size=(32, 32, 32), radius=0.5)
    fluid.spawn_cube(200, ti.Vector([0.0, 5.0, 0.0]), 2.0)
    objects.append(fluid)
    scene = Scene(objects=objects, headless=True, res=(64, 64))
    scene._build_bvh()  # initial full build — populates the parent/leaf map
    return scene, fluid


def bench(scene, fluid, force_full_rebuild):
    # Warm-up: the first call into a given code path (refit vs. rebuild)
    # pays a one-time Taichi JIT-compile cost for that path's field-assign
    # micro-kernels; exclude it from the measured average (same convention
    # as timed() in profile_phase17.py).
    fluid.update(DT)
    scene._bvh_dirty = True
    if force_full_rebuild:
        scene._bvh_topology_dirty = True
    scene._build_bvh()

    times = []
    for _ in range(N_REPEATS):
        fluid.update(DT)
        scene._bvh_dirty = True
        if force_full_rebuild:
            scene._bvh_topology_dirty = True
        t0 = time.perf_counter()
        scene._build_bvh()
        times.append((time.perf_counter() - t0) * 1000)
    return min(times), sum(times) / len(times)


print("=" * 70)
print("Phase 20 — incremental BVH refit vs. full rebuild (fluid-present scenes)")
print("=" * 70)

print(f"\n{'objects':>8s}  {'rebuild avg':>12s}  {'refit avg':>12s}  {'refit/rebuild':>14s}")
# Threshold tiers by N: at small N the full rebuild is already sub-2ms, so a
# fixed ~1ms of Python/Taichi per-call dispatch overhead in the refit path
# (present in both paths, but a bigger fraction of a tiny rebuild time) caps
# the achievable ratio — measured ~25-50% at N=10 vs. ~3-9% at N>=50. Both
# are a real, meaningful speedup (refit stays ~O(log N) regardless of N
# while rebuild stays ~O(N log N)); the ratio just keeps improving with N.
RATIO_CEILING = {10: 0.50, 50: 0.20, 200: 0.20}
for n_static in (2, 10, 50, 200):
    scene, fluid = make_scene(n_static)
    best_rb, avg_rb = bench(scene, fluid, force_full_rebuild=True)
    best_rf, avg_rf = bench(scene, fluid, force_full_rebuild=False)
    ratio = avg_rf / avg_rb if avg_rb > 0 else float("nan")
    print(f"{n_static:8d}  {avg_rb:9.3f} ms  {avg_rf:9.3f} ms  {ratio:13.1%}")

    ceiling = RATIO_CEILING.get(n_static)
    if ceiling is not None:
        assert ratio < ceiling, (
            f"refit not meaningfully faster at N={n_static}: "
            f"{ratio:.1%} of full-rebuild time (want < {ceiling:.0%})"
        )

print("\n[Numerical agreement] refit vs. from-scratch rebuild, same particle state")
scene, fluid = make_scene(50)
fluid.update(DT)

# Refit path: only _bvh_dirty set.
scene._bvh_dirty = True
scene._build_bvh()
root = scene.root_idx[None]
refit_min = tuple(float(c) for c in scene.bvh_nodes[root].min)
refit_max = tuple(float(c) for c in scene.bvh_nodes[root].max)

# Full rebuild from the *same* particle state (no further fluid.update()).
scene._bvh_dirty = True
scene._bvh_topology_dirty = True
scene._build_bvh()
root = scene.root_idx[None]
rebuild_min = tuple(float(c) for c in scene.bvh_nodes[root].min)
rebuild_max = tuple(float(c) for c in scene.bvh_nodes[root].max)

TOL = 1e-3
agree = all(abs(a - b) < TOL for a, b in zip(refit_min, rebuild_min)) and \
        all(abs(a - b) < TOL for a, b in zip(refit_max, rebuild_max))
print(f"  refit   root AABB: min={refit_min}  max={refit_max}")
print(f"  rebuild root AABB: min={rebuild_min}  max={rebuild_max}")
assert agree, "refit root AABB disagrees with from-scratch rebuild for the same particle state"
print("  PASS — root AABBs agree within tolerance")

print("\nDone.")
