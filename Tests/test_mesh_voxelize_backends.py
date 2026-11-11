"""
Tests/test_mesh_voxelize_backends.py
====================================
MeshObject's band voxelisation without Taichi: the WGSL passes and the NumPy
fallback agree with each other, and with trimesh's own signed distance
(the independent oracle), and the GPU distance transform matches scipy's.

  V1  WGSL band passes == NumPy band passes (no sign differences, values
      within 1e-4) on a sphere, a box and a torus
  V2  the grid agrees with trimesh.proximity.signed_distance near the surface
  V3  GPU exact distance transform == scipy's (anisotropic voxels)

Run standalone:
    python Tests/test_mesh_voxelize_backends.py
"""
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import taichi as ti

ti.init(arch=ti.cpu, offline_cache=False, log_level=ti.ERROR)

import scipy.ndimage as ndi

from fluidform import mesh_object as mo
from fluidform.ir import wgsl_run

_results = []


def check(name, ok, detail=""):
    _results.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def grid(path, res, wgsl):
    """The mesh's SDF grid, from the WGSL passes or from NumPy."""
    real = mo.MeshObject._voxelize_band
    mo.MeshObject._voxelize_band = lambda self, use_wgsl=True: real(self, use_wgsl=wgsl)
    try:
        obj = mo.MeshObject(path, grid_res=res)
    finally:
        mo.MeshObject._voxelize_band = real
    return obj, obj.mesh_sdf_grid.to_numpy()


def test_backends():
    print("V1/V2 WGSL vs NumPy band voxelisation")
    meshes = {"sphere": trimesh.creation.icosphere(subdivisions=3),
              "box": trimesh.creation.box((2.0, 1.0, 1.5)),
              "torus": trimesh.creation.torus(2.0, 0.6)}
    tmp = tempfile.mkdtemp()
    for name, m in meshes.items():
        path = os.path.join(tmp, name + ".stl")
        m.export(path)
        obj, g_np = grid(path, 40, wgsl=False)
        if not wgsl_run.available():
            print("  [SKIP] wgsl: wgpu not available")
            continue
        _, g_gpu = grid(path, 40, wgsl=True)
        d = np.abs(g_gpu - g_np)
        check(f"{name}: no sign differences", int((np.sign(g_gpu) != np.sign(g_np)).sum()) == 0)
        check(f"{name}: values within 1e-4", float(d.max()) < 1e-4, f"max {d.max():.1e}")
        # against trimesh inside the exact band (its sign is the opposite, positive inside);
        # beyond the band the grid deliberately underestimates the distance
        rng = np.random.default_rng(5)
        pick = np.stack([rng.integers(0, 40, 3000) for _ in range(3)], axis=1)
        pts = obj.bounds_min.to_numpy() + pick * obj.spacing
        ref = -trimesh.proximity.signed_distance(m, pts)
        keep = np.abs(ref) < 3 * obj.spacing.max()        # inside the exact band
        pick, ref = pick[keep], ref[keep]
        got = g_gpu[tuple(pick.T)]
        err = float(np.abs(got - ref).max())
        check(f"{name}: agrees with trimesh near the surface", err < 1e-3 and len(ref) > 50,
              f"max err {err:.1e} over {len(ref)} voxels")


def test_edt():
    print("V3 GPU distance transform vs scipy")

    class Stub:
        pass

    if not wgsl_run.available():
        print("  [SKIP] wgsl: wgpu not available")
        return
    res, sp = 72, (0.03, 0.02, 0.05)
    z, y, x = np.mgrid[:res, :res, :res].astype(np.float32)
    band = np.abs(np.sqrt((x - res / 2) ** 2 + (y - res / 2) ** 2 + (z - res / 2) ** 2) - res * 0.3) < 3
    band[5:9, 3:6, 10:13] = True
    stub = Stub()
    stub.res = res
    got = mo.MeshObject._distance_to_band(stub, ~band, sp, ndi)
    ref = ndi.distance_transform_edt(~band, sampling=sp)
    err = float(np.abs(got - ref).max())
    check("anisotropic voxels, a stray feature", err < 1e-5, f"max abs err {err:.1e}")


if __name__ == "__main__":
    test_backends()
    test_edt()
    failed = _results.count(False)
    print(f"\n{len(_results) - failed}/{len(_results)} checks passed")
    sys.exit(1 if failed else 0)
