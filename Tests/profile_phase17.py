#!/usr/bin/env python3
"""
Phase 17 baseline profiling — standalone script (bypasses the broken
Tests/bench_risc_voxel_path.py and Tests/test_sphere_tracer_lod.py harnesses,
both of which reference sdf_coarse/_narrow_band_world/_BLOCK_SIZE attributes
removed when the sparse grid was reverted in a1a52f8, and a d_total kwarg
drift in evaluate_single_sdf).

Measures the three things Phase 17 calls out:
  1. Bake time (_bake_dense_pass via bake_sdf_grid)
  2. SSAO cost with vs without the redundant analytic BVH fallback
     (has_analytic_layer=0 vs =1) — the thing Phase 19 proposes to cut
  3. Per-frame BVH rebuild cost (_build_bvh) and how it scales with object
     count, for the fluid-present-every-frame case Phase 20 targets
"""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import taichi as ti
ti.init(arch=ti.cpu, offline_cache=True)

from fluidform.Primitives import Box, Sphere, Cylinder
from fluidform.References import RefPlane
from fluidform.SceneRenderer import Scene

N_REPEATS = 8

def timed(fn, *a, **kw):
    """Excludes the first (JIT-compile-inclusive) call from the average."""
    fn(*a, **kw)   # warm-up: triggers JIT compile, discarded
    ti.sync()
    times = []
    for _ in range(N_REPEATS):
        t0 = time.perf_counter()
        fn(*a, **kw)
        ti.sync()
        times.append((time.perf_counter() - t0) * 1000)
    return min(times), sum(times) / len(times)


print("=" * 70)
print("Phase 17 baseline profiling (CPU backend — no GPU in this environment)")
print("=" * 70)

# ---------------------------------------------------------------------------
print("\n[1] Bake time — _bake_dense_pass via bake_sdf_grid()")
for n_prims, label in [(3, "3 primitives"), (20, "20 primitives")]:
    objects = [Box(center=ti.Vector([float(i) * 3, 0, 0]), bounds=ti.Vector([1.0, 1.0, 1.0]))
               for i in range(n_prims)]
    scene = Scene(objects=objects, headless=True, res=(64, 64))
    scene._build_bvh()
    best, avg = timed(scene.bake_sdf_grid)
    print(f"  {label:16s}: best={best:8.1f} ms  avg={avg:8.1f} ms  (grid_res={scene.grid_res})")

# ---------------------------------------------------------------------------
print("\n[2] SSAO cost — analytic-fallback overhead (Phase 19 target)")
print("    (has_analytic_layer=0 vs =1: same grid, +1 non-bakeable RefPlane)")

def make_ssao_scene(with_ref):
    objs = [Box(center=ti.Vector([0, 0, 0]), bounds=ti.Vector([10, 10, 10])),
            Sphere(center=ti.Vector([15, 0, 0]), radius=5.0)]
    if with_ref:
        objs.append(RefPlane())
    scene = Scene(objects=objs, headless=True, res=(512, 512))
    scene.ssao_enabled = True
    scene._ensure_grid_clean()
    return scene

for with_ref, label in [(False, "all-bakeable  (has_analytic_layer=0)"),
                        (True,  "+ RefPlane    (has_analytic_layer=1)")]:
    scene = make_ssao_scene(with_ref)
    cam_pos = ti.Vector([30.0, 30.0, 30.0])
    cam_tgt = ti.Vector([0.0, 0.0, 0.0])
    # Populate G-buffer (vis_id/vis_depth) that SSAO reads from.
    scene.sync_uniforms()
    u = scene.uniforms[None]
    scene.render_visibility(cam_pos, cam_tgt, scene.oob_mode, u.has_bv,
                             u.bv_center, u.bv_bounds, 1, 0, scene.show_references[None])
    ti.sync()
    vis_np = scene.vis_id.to_numpy()
    n_hits = int((vis_np >= 0).sum())
    best, avg = timed(scene.render_ssao, cam_pos, cam_tgt)
    print(f"  {label:38s}: best={best:7.2f} ms  avg={avg:7.2f} ms  "
          f"(has_analytic_layer={int(scene.has_analytic_layer[None])}, "
          f"hit_pixels={n_hits}/{vis_np.size})")

# ---------------------------------------------------------------------------
print("\n[3] Per-frame BVH rebuild cost — _build_bvh (Phase 20 target)")
print("    (scaling with static object count; fluid-present scenes set")
print("     _bvh_dirty=True every frame regardless of how many objects moved)")

for n_static, label in [(2, "2 static objects"), (10, "10 static objects"),
                         (50, "50 static objects"), (200, "200 static objects")]:
    objects = [Box(center=ti.Vector([float(i) * 3, 0, 0]), bounds=ti.Vector([1.0, 1.0, 1.0]))
               for i in range(n_static)]
    scene = Scene(objects=objects, headless=True, res=(64, 64))
    scene._bvh_dirty = True
    best, avg = timed(scene._build_bvh)
    # timed() calls scene._build_bvh N_REPEATS times, but _build_bvh no-ops
    # if _bvh_dirty is False (it clears the flag on the first call) —
    # re-dirty before every call to measure the true rebuild cost each time.
    times = []
    for _ in range(N_REPEATS):
        scene._bvh_dirty = True
        t0 = time.perf_counter()
        scene._build_bvh()
        times.append((time.perf_counter() - t0) * 1000)
    best, avg = min(times), sum(times) / len(times)
    print(f"  {label:20s}: best={best:7.3f} ms  avg={avg:7.3f} ms")

print("\nDone.")
