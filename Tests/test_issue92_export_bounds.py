#!/usr/bin/env python3
"""
test_issue92_export_bounds.py — Issue #92 regression: MarchingCubes export
no longer samples the ±50 fallback span for small objects.

Background
----------
export_sdf_to_stl fell back to scene.grid_bounds_min/max whenever no
build_volume was set. Those only ever get tightened from their ±50 default
as a side effect of the SDF-cache bake (Scene._ensure_grid_clean), which is
opt-in and off by default (issue #59) -- so a typical scene with no build
volume and the cache untouched sampled the full 100-unit span regardless of
actual object size. A 10mm sphere at resolution=32 landed ~3 voxels across,
producing a 26% volume error (measured: 386.33 vs analytic 523.60).

export_multi_material_stl had the same defect in a more severe form: it
never attempted a grid_bounds fallback at all, always using ±50 when no
build_volume was set.

The fix computes bounds directly from the BVH root (matching
Voxelizer._compute_bounds's already-correct approach) plus 5% padding,
rather than depending on the SDF-cache's incidental side effect or
mutating scene.grid_bounds_* (persistent renderer state the SDF cache /
slice UI also read) as a side effect of an export call.

This test covers:
  R1  a small sphere far from a build volume exports within a TIGHT
      tolerance (2%, not the pre-fix suite's already-lenient 5%) --
      the old ±50 fallback gave ~26% error, so this would fail loudly on
      a regression back toward it
  R2  export_sdf_to_stl does not mutate scene.grid_bounds_min/max (guards
      against reintroducing a fix that touches persistent renderer state)
  R3  export_multi_material_stl (no build_volume) produces meshes whose
      combined bounding box is proportional to the actual geometry, not
      the old ±50 default

Usage
-----
    python Tests/test_issue92_export_bounds.py
    python -m pytest Tests/test_issue92_export_bounds.py -v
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
from fluidform.scene_renderer import Scene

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


def test_sphere_volume_tight_tolerance_no_build_volume():
    print("\n[R1] small sphere, no build volume, no SDF cache -- tight volume tolerance")
    radius = 5.0
    sphere = Sphere(center=[0.0, 0.0, 0.0], radius=radius)
    scene = Scene(name="test_issue92_r1", res=(64, 64), objects=[sphere], headless=True)
    # Deliberately do NOT call _ensure_grid_clean() or touch the SDF cache --
    # the whole point is that export must be correct without either.

    before_min = tuple(float(v) for v in scene.grid_bounds_min[None])
    before_max = tuple(float(v) for v in scene.grid_bounds_max[None])

    fd, path = tempfile.mkstemp(suffix=".stl")
    os.close(fd)
    try:
        mesh = MarchingCubes.export_sdf_to_stl(scene, path, resolution=32)
        _assert(mesh is not None, "mesh returned")
        if mesh is None:
            return

        analytic = (4.0 / 3.0) * math.pi * radius ** 3
        got_vol = abs(mesh.volume)
        rel_err = abs(got_vol - analytic) / analytic
        # The pre-fix bug gave ~26% error; 2% is well clear of that but still
        # loose enough for marching-cubes discretisation at resolution=32.
        _assert(rel_err < 0.02,
                f"sphere volume within 2% of analytic ({analytic:.2f})",
                f"got {got_vol:.2f}, rel_err={rel_err:.4f}")

        # R2: export must not mutate persistent renderer state.
        after_min = tuple(float(v) for v in scene.grid_bounds_min[None])
        after_max = tuple(float(v) for v in scene.grid_bounds_max[None])
        _assert(before_min == after_min and before_max == after_max,
                "export_sdf_to_stl does not mutate scene.grid_bounds_min/max",
                f"before=({before_min},{before_max}) after=({after_min},{after_max})")
    finally:
        os.unlink(path)


def test_multi_material_bounds_proportional_to_geometry():
    print("\n[R3] export_multi_material_stl (no build volume) bounds fit the geometry")
    # Two small, well-separated boxes at a coarse resolution (24): under the
    # old ±50-fallback bug, a 2-unit box sampled across a 100-unit span at
    # this resolution (~4.2 units/voxel) is smaller than a single voxel --
    # marching_cubes finds no isosurface at all, so `written` comes back
    # empty or with degenerate meshes. A regression back toward that bug
    # would fail the file-count/non-degenerate checks below directly; the
    # bounding-box check afterward is a secondary tightness guard.
    box_a = Box(center=[-3.0, 0.0, 0.0], bounds=[1.0, 1.0, 1.0])
    box_a.material = Material(color=ti.Vector([1.0, 0.0, 0.0]))
    box_b = Box(center=[3.0, 0.0, 0.0], bounds=[1.0, 1.0, 1.0])
    box_b.material = Material(color=ti.Vector([0.0, 0.0, 1.0]))
    scene = Scene(name="test_issue92_r3", res=(64, 64), objects=[box_a, box_b], headless=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        base = os.path.join(tmpdir, "part")
        written = MarchingCubes.export_multi_material_stl(scene, base, resolution=24)

        _assert(len(written) == 2, "2 material files written", f"got {written}")
        for p in written:
            _assert(os.path.exists(p) and os.path.getsize(p) > 0,
                    f"{os.path.basename(p)} exists and is non-empty")
        if len(written) == 2:
            combined_min = np.array([np.inf, np.inf, np.inf])
            combined_max = np.array([-np.inf, -np.inf, -np.inf])
            for p in written:
                m = trimesh.load(p)
                combined_min = np.minimum(combined_min, m.bounds[0])
                combined_max = np.maximum(combined_max, m.bounds[1])
            span = combined_max - combined_min
            # True geometry spans ~8 units (centers at ±3, half-extent 1);
            # the old ±50 fallback bug meant a bug reintroduction wouldn't
            # necessarily change this span (marching cubes still only meshes
            # real surface) -- so also check each individual file resolved
            # real geometry (non-trivial triangle count) rather than the
            # near-empty/degenerate mesh a too-coarse-relative-to-span
            # sampling produces.
            _assert(span[0] < 20.0,
                    "combined mesh bounding box is proportional to the geometry, not a 100-unit span",
                    f"span={span.tolist()}")
            for p in written:
                m = trimesh.load(p)
                _assert(len(m.faces) > 10, f"{os.path.basename(p)} has real geometry (not degenerate)",
                        f"got {len(m.faces)} faces")


def main() -> int:
    test_sphere_volume_tight_tolerance_no_build_volume()
    test_multi_material_bounds_proportional_to_geometry()

    print()
    if _failures:
        print(f"FAILED: {len(_failures)} test(s) failed:")
        for f in _failures:
            print(f"  - {f}")
        return 1
    else:
        print("All tests passed.")
        return 0


if __name__ == "__main__":
    sys.exit(main())
