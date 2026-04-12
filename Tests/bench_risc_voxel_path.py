#!/usr/bin/env python3
"""
bench_risc_voxel_path.py — RISC Phase 2 benchmark: voxel grid vs analytic SDF.

Measures rendering time for both paths on a multi-primitive scene.
Reports ms/frame for visibility pass, and verifies the grid auto-enable
logic and invalidation pipeline.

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
    """Grid should be 256³ (Phase 2 upgrade from 128³)."""
    print("\n[test_grid_resolution]")
    b = Box(center=ti.Vector([0, 0, 0]), bounds=ti.Vector([5, 5, 5]))
    scene = Scene(objects=[b], headless=True, res=(64, 64))

    assert scene.sdf_grid.shape == (256, 256, 256), \
        f"Expected 256³ grid, got {scene.sdf_grid.shape}"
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
    """Benchmark: time to bake a multi-primitive scene to the 256³ grid."""
    print("\n[bench_bake_time]")
    objects = [
        Box(center=ti.Vector([0, 0, 0]), bounds=ti.Vector([10, 10, 10])),
        Sphere(center=ti.Vector([15, 0, 0]), radius=5.0),
        Cylinder(center=ti.Vector([-15, 0, 0]), radius=3.0, height=8.0),
    ]
    scene = Scene(objects=objects, headless=True, res=(128, 128))

    # Warm up BVH
    scene._build_bvh()

    # Bench bake
    t0 = time.perf_counter()
    scene.bake_sdf_grid()
    ti.sync()
    t1 = time.perf_counter()
    bake_ms = (t1 - t0) * 1000

    print(f"  Bake time (256³, 3 objects): {bake_ms:.1f} ms")
    # Sanity: bake should complete in under 30s on any GPU
    assert bake_ms < 30000, f"Bake took too long: {bake_ms:.1f} ms"
    print("  PASS")


if __name__ == "__main__":
    print("=" * 60)
    print("RISC Phase 2 — Voxel Path Benchmark & Validation")
    print("=" * 60)

    test_auto_enable_all_bakeable()
    test_auto_disable_with_non_bakeable()
    test_grid_invalidation()
    test_grid_resolution()
    test_lattice_bakeable_threshold()
    bench_bake_time()

    print("\n" + "=" * 60)
    print("All Phase 2 tests passed.")
    print("=" * 60)
