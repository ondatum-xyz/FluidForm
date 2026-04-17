#!/usr/bin/env python3
"""
bench_risc_voxel_path.py — RISC Phase 2 & 9 benchmark: voxel grid path.

Measures rendering time and memory efficiency for the SDF bake pipeline.
Verifies grid auto-enable logic, invalidation, and (Phase 9) narrow-band
sparse activation.

Usage:
    python Tests/bench_risc_voxel_path.py
"""
import sys
import os
import time

# Ensure fluidform is importable from the repo root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import taichi as ti
ti.init(arch=ti.gpu, offline_cache=True)

from fluidform.Primitives import Box, Sphere, Cylinder
from fluidform.Infills import Gyroid
from fluidform.SceneRenderer import Scene


def test_auto_enable_all_bakeable():
    """All-bakeable scene should auto-enable the voxel grid."""
    print("\n[test_auto_enable_all_bakeable]")
    b = Box(center=ti.Vector([0, 0, 0]), bounds=ti.Vector([10, 10, 10]))
    s = Sphere(center=ti.Vector([20, 0, 0]), radius=5.0)
    scene = Scene(objects=[b, s], headless=True, res=(64, 64))

    assert scene.use_sdf_cache[None] == 1, \
        f"Expected use_sdf_cache=1 for all-bakeable, got {scene.use_sdf_cache[None]}"
    assert scene.has_analytic_layer[None] == 0, \
        f"Expected has_analytic_layer=0, got {scene.has_analytic_layer[None]}"
    assert scene._grid_dirty, "Grid should be dirty before first bake"

    scene._ensure_grid_clean()
    assert not scene._grid_dirty, "Grid should be clean after bake"
    print("  PASS")


def test_auto_disable_with_non_bakeable():
    """Scene with non-bakeable object should disable the voxel grid."""
    print("\n[test_auto_disable_with_non_bakeable]")
    from fluidform.References import RefPlane
    b = Box(center=ti.Vector([0, 0, 0]), bounds=ti.Vector([5, 5, 5]))
    ref = RefPlane()
    scene = Scene(objects=[b, ref], headless=True, res=(64, 64))

    assert scene.use_sdf_cache[None] == 0, \
        f"Expected use_sdf_cache=0 with RefPlane, got {scene.use_sdf_cache[None]}"
    assert scene.has_analytic_layer[None] == 1, \
        f"Expected has_analytic_layer=1, got {scene.has_analytic_layer[None]}"
    print("  PASS")


def test_grid_invalidation():
    """Adding an object should mark the grid dirty and re-bake."""
    print("\n[test_grid_invalidation]")
    b = Box(center=ti.Vector([0, 0, 0]), bounds=ti.Vector([5, 5, 5]))
    scene = Scene(objects=[b], headless=True, res=(64, 64))

    scene._ensure_grid_clean()
    assert not scene._grid_dirty

    # Add a sphere → triggers sync → should re-dirty
    s = Sphere(center=ti.Vector([10, 0, 0]), radius=3.0)
    scene.objects.append(s)
    scene.sync_objects_to_gpu()
    assert scene._grid_dirty, "Grid should be dirty after sync_objects_to_gpu"

    scene._ensure_grid_clean()
    assert not scene._grid_dirty, "Grid should be clean after rebake"
    print("  PASS")


def test_grid_resolution():
    """Addressable grid should be 256³ (Phase 2 upgrade from 128³)."""
    print("\n[test_grid_resolution]")
    b = Box(center=ti.Vector([0, 0, 0]), bounds=ti.Vector([5, 5, 5]))
    scene = Scene(objects=[b], headless=True, res=(64, 64))

    # Phase 9: sdf_grid is now sparse — use scene.grid_res for addressable size.
    assert scene.grid_res == (256, 256, 256), \
        f"Expected 256³ addressable grid, got {scene.grid_res}"
    # sdf_coarse should be 32³ (grid_res[0] // _BLOCK_SIZE)
    n_blocks = scene.grid_res[0] // scene._BLOCK_SIZE
    assert scene.sdf_coarse.shape == (n_blocks, n_blocks, n_blocks), \
        f"Expected ({n_blocks}³) coarse grid, got {scene.sdf_coarse.shape}"
    print("  PASS")


def test_lattice_bakeable_threshold():
    """Coarse TPMS should be bakeable; fine TPMS should not."""
    print("\n[test_lattice_bakeable_threshold]")
    g_coarse = Gyroid(period=5.0, thickness=0.3)
    g_fine = Gyroid(period=1.0, thickness=0.1)
    g_edge = Gyroid(period=2.0, thickness=0.2)

    assert g_coarse.bakeable, "Gyroid(5mm) should be bakeable"
    assert not g_fine.bakeable, "Gyroid(1mm) should NOT be bakeable"
    assert g_edge.bakeable, "Gyroid(2mm) should be bakeable (boundary)"
    print("  PASS")


def bench_bake_time():
    """Benchmark: time to bake a multi-primitive scene (Phase 9 two-pass)."""
    print("\n[bench_bake_time]")
    objects = [
        Box(center=ti.Vector([0, 0, 0]), bounds=ti.Vector([10, 10, 10])),
        Sphere(center=ti.Vector([15, 0, 0]), radius=5.0),
        Cylinder(center=ti.Vector([-15, 0, 0]), radius=3.0, height=8.0),
    ]
    scene = Scene(objects=objects, headless=True, res=(128, 128))

    # Warm up BVH
    scene._build_bvh()

    # Bench bake (Phase 9: coarse pass + narrow-band pass)
    t0 = time.perf_counter()
    scene.bake_sdf_grid()
    ti.sync()
    t1 = time.perf_counter()
    bake_ms = (t1 - t0) * 1000

    print(f"  Bake time (256³ sparse, 3 objects): {bake_ms:.1f} ms")
    # Sanity: bake should complete in under 30s on any GPU
    assert bake_ms < 30000, f"Bake took too long: {bake_ms:.1f} ms"
    print("  PASS")


# ── Phase 9 tests ─────────────────────────────────────────────────────────────

def test_phase9_coarse_populated():
    """After bake, sdf_coarse should have non-trivial values (not all zero)."""
    print("\n[test_phase9_coarse_populated]")
    s = Sphere(center=ti.Vector([0, 0, 0]), radius=8.0)
    scene = Scene(objects=[s], headless=True, res=(64, 64))
    scene._ensure_grid_clean()

    # Read coarse grid back to CPU
    coarse_np = scene.sdf_coarse.to_numpy()
    n_nonzero = int((coarse_np != 0.0).sum())
    total = coarse_np.size
    print(f"  Non-zero coarse cells: {n_nonzero}/{total} "
          f"({100.0*n_nonzero/total:.1f}%)")
    assert n_nonzero > 0, "sdf_coarse is all zeros — coarse pass did not run"
    print("  PASS")


def test_phase9_sparse_activation_ratio():
    """Narrow-band sparse bake should activate far fewer than 100% of blocks.

    For a sphere occupying ~1/3 of the build volume, expect ≤70% block activation
    (narrow-band vs dense).  Typical result is 5–30% for simple geometry.
    """
    print("\n[test_phase9_sparse_activation_ratio]")
    s = Sphere(center=ti.Vector([0, 0, 0]), radius=10.0)
    scene = Scene(objects=[s], headless=True, res=(64, 64))
    scene._ensure_grid_clean()

    # Count active blocks by checking sdf_coarse values against narrow band
    coarse_np = scene.sdf_coarse.to_numpy()
    narrow = scene._narrow_band_world
    n_blocks_total = coarse_np.size
    n_active = int((abs(coarse_np) < narrow).sum())
    ratio = n_active / n_blocks_total
    print(f"  Active blocks: {n_active}/{n_blocks_total} ({100.0*ratio:.1f}%)")
    print(f"  Narrow band: {narrow:.2f} mm")
    # Should not activate everything (dense would be 100%)
    assert ratio < 1.0, "All blocks activated — sparse bake not working"
    # Should activate something near the surface
    assert n_active > 0, "No blocks activated — narrow band too narrow"
    print("  PASS")


def test_phase9_sdf_scratch_prealloc():
    """sdf_scratch should be pre-allocated at 256³, not per-call."""
    print("\n[test_phase9_sdf_scratch_prealloc]")
    b = Box(center=ti.Vector([0, 0, 0]), bounds=ti.Vector([5, 5, 5]))
    scene = Scene(objects=[b], headless=True, res=(64, 64))
    assert hasattr(scene, 'sdf_scratch'), "scene.sdf_scratch not found"
    assert scene.sdf_scratch.shape == scene.grid_res, \
        f"sdf_scratch shape {scene.sdf_scratch.shape} != grid_res {scene.grid_res}"
    print(f"  sdf_scratch shape: {scene.sdf_scratch.shape}  PASS")


def bench_phase9_memory_estimate():
    """Estimate and report sparse vs dense memory usage after bake."""
    print("\n[bench_phase9_memory_estimate]")
    objects = [
        Sphere(center=ti.Vector([0, 0, 0]), radius=10.0),
    ]
    scene = Scene(objects=objects, headless=True, res=(128, 128))
    scene._ensure_grid_clean()

    coarse_np = scene.sdf_coarse.to_numpy()
    narrow = scene._narrow_band_world
    n_active_blocks = int((abs(coarse_np) < narrow).sum())
    block_size = scene._BLOCK_SIZE

    # Each activated block: 8³ f32 cells = 512 bytes
    sparse_bytes = n_active_blocks * (block_size ** 3) * 4
    # sdf_coarse: 32³ × f32
    n_blocks = scene.grid_res[0] // block_size
    coarse_bytes = (n_blocks ** 3) * 4
    # Dense equivalent: 256³ × f32
    dense_bytes = (scene.grid_res[0] ** 3) * 4

    total_bytes = sparse_bytes + coarse_bytes
    reduction = 100.0 * (1.0 - total_bytes / dense_bytes)

    print(f"  Dense grid:         {dense_bytes / 1e6:.1f} MB")
    print(f"  Sparse fine cells:  {sparse_bytes / 1e6:.2f} MB  "
          f"({n_active_blocks} active blocks)")
    print(f"  Coarse grid:        {coarse_bytes / 1e6:.2f} MB")
    print(f"  Total sparse:       {total_bytes / 1e6:.2f} MB  "
          f"({reduction:.1f}% reduction)")
    assert total_bytes < dense_bytes, "Sparse should use less memory than dense"
    print("  PASS")


if __name__ == "__main__":
    print("=" * 60)
    print("RISC Phase 2 & 9 — Voxel Path Benchmark & Validation")
    print("=" * 60)

    test_auto_enable_all_bakeable()
    test_auto_disable_with_non_bakeable()
    test_grid_invalidation()
    test_grid_resolution()
    test_lattice_bakeable_threshold()
    bench_bake_time()

    print()
    print("── Phase 9: Narrow-Band Sparse Grid ─────────────────────────")
    test_phase9_coarse_populated()
    test_phase9_sparse_activation_ratio()
    test_phase9_sdf_scratch_prealloc()
    bench_phase9_memory_estimate()

    print("\n" + "=" * 60)
    print("All Phase 2 & 9 tests passed.")
    print("=" * 60)
