#!/usr/bin/env python3
"""
bench_risc_voxel_path.py — RISC Phase 2 benchmark: voxel grid path.

Measures rendering time and memory footprint for the SDF bake pipeline, and
verifies grid auto-enable / invalidation logic.

Note on Phase 9: a narrow-band sparse `sdf_grid` (`ti.root.pointer` block
layout, `sdf_coarse`/`_narrow_band_world`/`_BLOCK_SIZE`) was implemented in
`29fc373` and reverted in `a1a52f8` because `ti.root.pointer` SNodes aren't
supported on Metal or CPU Taichi backends, which are real deployment targets
here. `sdf_grid` is a plain dense `ti.field(f32, shape=(256,256,256))` today.
The Phase-9-specific tests that referenced the removed sparse attributes have
been dropped from this file; see `Docs/ROADMAP.md` Phase 18 for the status
correction and Phase 17 for baseline timing recorded against the dense grid.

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


def test_dual_path_with_non_bakeable():
    """Scene mixing a bakeable object with a non-bakeable one should run both
    the grid AND the analytic BVH fallback, not disable the grid.

    `sync_objects_to_gpu` (SceneRenderer.py:1611-1619) auto-enables
    `use_sdf_cache` whenever the scene has *at least one* bakeable object
    (here, the Box) — it does not require *all* objects to be bakeable.
    `has_analytic_layer` separately tells render kernels to also consult the
    BVH for the non-bakeable RefPlane. This dual-path design is what Phase 19
    in Docs/ROADMAP.md targets: kernels currently pay for both the grid
    sample and a full exact BVH query wherever has_analytic_layer is set.
    """
    print("\n[test_dual_path_with_non_bakeable]")
    from fluidform.References import RefPlane
    b = Box(center=ti.Vector([0, 0, 0]), bounds=ti.Vector([5, 5, 5]))
    ref = RefPlane()
    scene = Scene(objects=[b, ref], headless=True, res=(64, 64))

    assert scene.use_sdf_cache[None] == 1, \
        f"Expected use_sdf_cache=1 (Box is bakeable), got {scene.use_sdf_cache[None]}"
    assert scene.has_analytic_layer[None] == 1, \
        f"Expected has_analytic_layer=1 (RefPlane is not bakeable), got {scene.has_analytic_layer[None]}"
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
    """Grid should be a dense 256³ field (Phase 2 upgrade from 128³)."""
    print("\n[test_grid_resolution]")
    b = Box(center=ti.Vector([0, 0, 0]), bounds=ti.Vector([5, 5, 5]))
    scene = Scene(objects=[b], headless=True, res=(64, 64))

    assert scene.grid_res == (256, 256, 256), \
        f"Expected 256³ addressable grid, got {scene.grid_res}"
    assert scene.sdf_grid.shape == scene.grid_res, \
        f"Expected sdf_grid.shape == grid_res, got {scene.sdf_grid.shape}"
    print("  PASS")


def test_lattice_bakeable_threshold():
    """Coarse TPMS should be bakeable; fine TPMS should not."""
    print("\n[test_lattice_bakeable_threshold]")
    # BAKEABLE_MIN_PERIOD raised 2mm -> 4mm in Infills.py (Phase 10: a 4mm
    # lattice still contributes >= 2mm of detail at LOD's default 0.5 factor,
    # above the 256^3 grid's voxel size). Boundary case below must match the
    # current threshold, not the pre-Phase-10 value.
    g_coarse = Gyroid(period=5.0, thickness=0.3)
    g_fine = Gyroid(period=1.0, thickness=0.1)
    g_edge = Gyroid(period=4.0, thickness=0.2)

    assert g_coarse.bakeable, "Gyroid(5mm) should be bakeable"
    assert not g_fine.bakeable, "Gyroid(1mm) should NOT be bakeable"
    assert g_edge.bakeable, "Gyroid(4mm) should be bakeable (boundary)"
    print("  PASS")


def bench_bake_time():
    """Benchmark: time to bake a multi-primitive scene (dense 256³ pass)."""
    print("\n[bench_bake_time]")
    objects = [
        Box(center=ti.Vector([0, 0, 0]), bounds=ti.Vector([10, 10, 10])),
        Sphere(center=ti.Vector([15, 0, 0]), radius=5.0),
        Cylinder(center=ti.Vector([-15, 0, 0]), radius=3.0, height=8.0),
    ]
    scene = Scene(objects=objects, headless=True, res=(128, 128))

    # Warm up BVH
    scene._build_bvh()

    t0 = time.perf_counter()
    scene.bake_sdf_grid()
    ti.sync()
    t1 = time.perf_counter()
    bake_ms = (t1 - t0) * 1000

    print(f"  Bake time (256³ dense, 3 objects): {bake_ms:.1f} ms")
    # Sanity: bake should complete in under 30s on any GPU
    assert bake_ms < 30000, f"Bake took too long: {bake_ms:.1f} ms"
    print("  PASS")


def test_sdf_scratch_prealloc():
    """sdf_scratch should be pre-allocated at grid_res, not per-call.

    Guards against the memory leak this fixed: gaussian()/mean()/median()
    used to allocate a fresh `ti.field(shape=grid_res)` on every call.
    """
    print("\n[test_sdf_scratch_prealloc]")
    b = Box(center=ti.Vector([0, 0, 0]), bounds=ti.Vector([5, 5, 5]))
    scene = Scene(objects=[b], headless=True, res=(64, 64))
    assert hasattr(scene, 'sdf_scratch'), "scene.sdf_scratch not found"
    assert scene.sdf_scratch.shape == scene.grid_res, \
        f"sdf_scratch shape {scene.sdf_scratch.shape} != grid_res {scene.grid_res}"
    print(f"  sdf_scratch shape: {scene.sdf_scratch.shape}  PASS")


def bench_grid_memory_footprint():
    """Report the dense grid's actual memory footprint.

    Informational — also catches an accidental resolution change, since
    dense_bytes is a hard invariant of grid_res today (no sparse layout to
    reduce it; see the module docstring for why).
    """
    print("\n[bench_grid_memory_footprint]")
    objects = [Sphere(center=ti.Vector([0, 0, 0]), radius=10.0)]
    scene = Scene(objects=objects, headless=True, res=(128, 128))
    scene._ensure_grid_clean()

    n = scene.grid_res[0]
    dense_bytes = (n ** 3) * 4          # sdf_grid: f32
    scratch_bytes = (n ** 3) * 4        # sdf_scratch: f32, same shape
    total_bytes = dense_bytes + scratch_bytes

    print(f"  sdf_grid:     {dense_bytes / 1e6:.1f} MB  ({n}³ f32)")
    print(f"  sdf_scratch:  {scratch_bytes / 1e6:.1f} MB  ({n}³ f32)")
    print(f"  Total:        {total_bytes / 1e6:.1f} MB")
    assert dense_bytes == 256**3 * 4, \
        f"Expected 256³ f32 grid (64MB), got {n}³ ({dense_bytes/1e6:.1f}MB) — grid_res changed?"
    print("  PASS")


if __name__ == "__main__":
    print("=" * 60)
    print("RISC Phase 2 — Voxel Path Benchmark & Validation")
    print("=" * 60)

    test_auto_enable_all_bakeable()
    test_dual_path_with_non_bakeable()
    test_grid_invalidation()
    test_grid_resolution()
    test_lattice_bakeable_threshold()
    bench_bake_time()

    print()
    print("── Grid storage invariants ──────────────────────────────────")
    test_sdf_scratch_prealloc()
    bench_grid_memory_footprint()

    print("\n" + "=" * 60)
    print("All Phase 2 tests passed.")
    print("=" * 60)
