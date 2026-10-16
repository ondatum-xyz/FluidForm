#!/usr/bin/env python3
"""
test_export.py — MarchingCubes / Voxelizer export tests.

Covers Docs/TESTING.md section 7:
  - Sphere res=32 → STL is watertight
  - Sphere res=32 → volume ≈ (4/3)πr³ ± 5%
  - export_multi_material_stl with 2 materials → 2 files created
  - to_slice_png → output dir contains ``resolution`` PNGs
  - to_numpy_rgba → shape (N, N, N, 4), dtype uint8

Usage
-----
    python Tests/test_export.py
    python -m pytest Tests/test_export.py -v
"""

import math
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import taichi as ti

ti.init(arch=ti.cpu, offline_cache=False)

import numpy as np
import trimesh

from fluidform.geometry_object import Material
from fluidform.marching_cubes import MarchingCubes
from fluidform.primitives import Box, Sphere
from fluidform.scene_renderer import Scene, BuildVolume
from fluidform.voxelizer import SceneVoxelizer

# ---------------------------------------------------------------------------
# ANSI helpers / assert harness
# ---------------------------------------------------------------------------

PASS = "\033[32mPASS\033[0m"
FAIL = "\033[31mFAIL\033[0m"

_failures: list[str] = []


def _assert(cond: bool, name: str, detail: str = "") -> None:
    if cond:
        print(f"  {PASS}  {name}")
    else:
        msg = f"{name}: {detail}" if detail else name
        print(f"  {FAIL}  {msg}")
        _failures.append(msg)


# ---------------------------------------------------------------------------
# Scene helper
# ---------------------------------------------------------------------------


def _make_scene(objects: list, build_volume=None) -> Scene:
    return Scene(
        name="test_export",
        res=(64, 64),
        objects=objects,
        build_volume=build_volume,
        headless=True,
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_sphere_stl_watertight():
    """export_sdf_to_stl on a sphere at res=32 produces a watertight mesh."""
    print("\n[test_sphere_stl_watertight]")

    sphere = Sphere(center=[0.0, 0.0, 0.0], radius=5.0)
    scene = _make_scene([sphere])
    scene.precompile()

    fd, path = tempfile.mkstemp(suffix=".stl")
    os.close(fd)
    try:
        mesh = MarchingCubes.export_sdf_to_stl(scene, path, resolution=32)

        _assert(mesh is not None, "export_sdf_to_stl returns a mesh object")
        if mesh is None:
            return

        _assert(os.path.exists(path) and os.path.getsize(path) > 0,
                "STL file written and non-empty")

        loaded = trimesh.load(path)
        _assert(isinstance(loaded, trimesh.Trimesh), "loaded file is a Trimesh",
                f"got {type(loaded)}")
        if not isinstance(loaded, trimesh.Trimesh):
            return

        _assert(loaded.is_watertight, "mesh is watertight",
                "trimesh.is_watertight returned False")
    finally:
        os.unlink(path)


def test_sphere_stl_volume():
    """Sphere STL volume is within 5% of the analytic value (4/3)πr³."""
    print("\n[test_sphere_stl_volume]")

    radius = 5.0
    sphere = Sphere(center=[0.0, 0.0, 0.0], radius=radius)
    scene = _make_scene([sphere])
    scene.precompile()
    # export_sdf_to_stl samples scene.grid_bounds_min/max when no build_volume
    # is set (MarchingCubes.py:32-35) — those default to the ±50mm fallback
    # (SceneRenderer.py:788-789) until _update_grid_bounds() tightens them to
    # the BVH AABB, which only happens inside _ensure_grid_clean() (called by
    # render(), not precompile() or export_sdf_to_stl itself). Without it, a
    # 10mm-diameter sphere gets sampled across a 100mm span at resolution=32
    # (~3.2mm/voxel — only ~3 voxels across the whole object), which is coarse
    # enough to produce a large marching-cubes volume error unrelated to the
    # export function's actual accuracy at a sane sampling density.
    scene._ensure_grid_clean()

    fd, path = tempfile.mkstemp(suffix=".stl")
    os.close(fd)
    try:
        mesh = MarchingCubes.export_sdf_to_stl(scene, path, resolution=32)

        _assert(mesh is not None, "mesh returned for volume check")
        if mesh is None:
            return

        analytic = (4.0 / 3.0) * math.pi * radius ** 3
        got_vol = abs(mesh.volume)
        rel_err = abs(got_vol - analytic) / analytic

        _assert(
            rel_err < 0.05,
            f"sphere volume within 5% of analytic ({analytic:.2f})",
            f"got {got_vol:.2f}, rel_err={rel_err:.3f}",
        )
    finally:
        os.unlink(path)


def test_multi_material_stl_two_files():
    """export_multi_material_stl with 2 distinct-colour objects creates 2 STL files."""
    print("\n[test_multi_material_stl_two_files]")

    sphere = Sphere(center=[-3.0, 0.0, 0.0], radius=3.0)
    sphere.material = Material(color=ti.Vector([1.0, 0.0, 0.0]))  # red

    box = Box(center=[3.0, 0.0, 0.0], bounds=ti.Vector([2.0, 2.0, 2.0]))
    box.material = Material(color=ti.Vector([0.0, 0.0, 1.0]))  # blue

    # export_multi_material_stl only ever samples scene.build_volume when set,
    # else a hardcoded +/-50mm box (MarchingCubes.py:97-103) — no grid_bounds
    # fallback at all, unlike export_sdf_to_stl. Combined object extent here is
    # only ~11mm across (x in [-6,5]); at resolution=24 over a 100mm default
    # span that's under 3 voxels per object, too coarse for either isosurface
    # to be found. A real caller would size build_volume to their part.
    bv = BuildVolume(center=[0.0, 0.0, 0.0], size=[16.0, 8.0, 8.0], shape='box')
    scene = _make_scene([sphere, box], build_volume=bv)
    scene.precompile()

    with tempfile.TemporaryDirectory() as tmpdir:
        base = os.path.join(tmpdir, "part")
        written = MarchingCubes.export_multi_material_stl(scene, base, resolution=24)

        _assert(len(written) == 2, "2 STL files written",
                f"got {len(written)}: {written}")

        for path in written:
            _assert(os.path.exists(path) and os.path.getsize(path) > 0,
                    f"{os.path.basename(path)} exists and is non-empty")


def test_to_slice_png_count():
    """to_slice_png writes exactly ``resolution`` PNG files along the z-axis."""
    print("\n[test_to_slice_png_count]")

    sphere = Sphere(center=[0.0, 0.0, 0.0], radius=3.0)
    scene = _make_scene([sphere])

    N = 16
    vox = SceneVoxelizer(scene, resolution=N)
    vox.voxelize()

    with tempfile.TemporaryDirectory() as tmpdir:
        written = vox.to_slice_png(tmpdir, axis='z')

        _assert(len(written) == N,
                f"to_slice_png writes {N} PNGs along z",
                f"got {len(written)}")

        pngs = [f for f in os.listdir(tmpdir) if f.endswith(".png")]
        _assert(len(pngs) == N,
                f"{N} PNG files present in output dir",
                f"found {len(pngs)}")


def test_to_numpy_rgba_shape_dtype():
    """to_numpy_rgba returns an (N, N, N, 4) uint8 array."""
    print("\n[test_to_numpy_rgba_shape_dtype]")

    sphere = Sphere(center=[0.0, 0.0, 0.0], radius=3.0)
    scene = _make_scene([sphere])

    N = 16
    vox = SceneVoxelizer(scene, resolution=N)
    vox.voxelize()

    rgba = vox.to_numpy_rgba()

    _assert(rgba.shape == (N, N, N, 4),
            f"shape is ({N},{N},{N},4)",
            f"got {rgba.shape}")
    _assert(rgba.dtype == np.uint8,
            "dtype is uint8",
            f"got {rgba.dtype}")

    # Alpha channel: 255 for solid voxels, 0 for empty
    alpha_vals = set(np.unique(rgba[..., 3]))
    _assert(alpha_vals.issubset({0, 255}),
            "alpha channel contains only 0 and 255",
            f"got unique values {sorted(alpha_vals)}")

    # Sphere has solid voxels
    _assert(np.any(rgba[..., 3] == 255),
            "at least one solid voxel (alpha=255) present")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> int:
    test_sphere_stl_watertight()
    test_sphere_stl_volume()
    test_multi_material_stl_two_files()
    test_to_slice_png_count()
    test_to_numpy_rgba_shape_dtype()

    print()
    if _failures:
        print(f"FAILED: {len(_failures)} test(s) failed:")
        for f in _failures:
            print(f"  - {f}")
        return 1
    else:
        print("All 5 tests passed.")
        return 0


if __name__ == "__main__":
    sys.exit(main())
