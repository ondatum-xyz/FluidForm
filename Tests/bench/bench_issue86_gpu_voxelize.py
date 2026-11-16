"""
Tests/bench/bench_issue86_gpu_voxelize.py
===================================
A/B for the mesh -> SDF voxelisation backend.

**Baseline** (what this replaced): build a narrow band around the surface,
then query every band voxel through `trimesh.proximity.signed_distance`,
which walks an rtree on the CPU. Profiling put 95-98% of total voxelisation
time in that one call, at roughly 8-17k points/sec.

**Current**: two Taichi kernels parallel over *triangles*. Each triangle
min-reduces its exact point-to-triangle distance into the voxels of its own
AABB dilated by the band radius, so the work scales with surface area
instead of grid volume and runs on the GPU. A second pass signs those
distances via the angle-weighted pseudonormal of the closest feature;
connectivity supplies the sign only beyond the band, where it is
unambiguous.

Two things are measured, because a faster wrong answer is not an
improvement:

1. **Speed** -- GPU backend vs. the CPU baseline, reconstructed inline here
   so the comparison stays honest after the old code path was deleted.
2. **Accuracy** -- both backends against `trimesh.proximity.signed_distance`
   evaluated at points sampled near the surface. That is the same routine
   the baseline used to *build* its grid, so it is ground truth the new
   backend has never seen. Sampling near the surface is deliberate: it is
   where the band is exact and where rendering error actually shows.

Run:
    python Tests/bench/bench_issue86_gpu_voxelize.py
    python Tests/bench/bench_issue86_gpu_voxelize.py --quick
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import taichi as ti  # noqa: E402

ti.init(arch=ti.gpu, offline_cache=True)

import trimesh  # noqa: E402
import scipy.ndimage  # noqa: E402

from fluidform.mesh_object import MeshObject, _BAND_VOXELS  # noqa: E402

_MODELS = _REPO_ROOT / "Examples" / "Models"
MESHES = {
    "bunny.stl": _MODELS / "Stanford_Bunny_sample.stl",
    "torus.3mf": _MODELS / "torus_proc.3mf",
}


def _load(path):
    m = trimesh.load(str(path))
    if isinstance(m, trimesh.Scene):
        m = trimesh.util.concatenate(m.dump())
    return m


def cpu_baseline_seconds(mesh, res):
    """Time the pre-GPU CPU path: build the band, then trimesh per voxel."""
    lo, hi = mesh.bounds
    pad = (hi - lo) * 0.1
    lo, hi = lo - pad, hi + pad
    spacing = (hi - lo) / (res - 1)

    t0 = time.perf_counter()
    verts, _ = trimesh.remesh.subdivide_to_size(
        mesh.vertices, mesh.faces, max_edge=float(spacing.min()) * 0.5)
    idx = np.clip(np.rint((verts - lo) / spacing).astype(int), 0, res - 1)
    mask = np.zeros((res,) * 3, bool)
    mask[idx[:, 0], idx[:, 1], idx[:, 2]] = True
    mask = scipy.ndimage.binary_dilation(mask, iterations=int(_BAND_VOXELS))

    pts = np.argwhere(mask) * spacing + lo
    for i in range(0, len(pts), 2000):
        trimesh.proximity.signed_distance(mesh, pts[i:i + 2000])
    return time.perf_counter() - t0, len(pts)


def probe(obj, pts):
    field = ti.Vector.field(3, ti.f32, shape=len(pts))
    field.from_numpy(np.ascontiguousarray(pts, dtype=np.float32))
    out = ti.field(ti.f32, shape=len(pts))

    @ti.kernel
    def run():
        for i in range(field.shape[0]):
            out[i] = obj.SDF(field[i])

    run()
    return out.to_numpy()


def near_surface_points(mesh, n, spread):
    """Points scattered within +/-`spread` of the surface, both sides."""
    rng = np.random.default_rng(0)
    pts, face_idx = trimesh.sample.sample_surface(mesh, n)
    normals = mesh.face_normals[face_idx]
    offs = rng.uniform(-spread, spread, size=(n, 1))
    return np.asarray(pts + normals * offs, dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true",
                    help="skip the slowest resolutions")
    args = ap.parse_args()

    resolutions = [48, 64] if args.quick else [48, 64, 128, 256, 384]
    cpu_max_res = 64          # CPU baseline past this is minutes per run

    print(f"{'mesh':<12} {'res':>5} {'GPU (s)':>9} {'CPU (s)':>9} "
          f"{'speedup':>8} {'band':>10}  accuracy vs trimesh (near surface)")
    print("-" * 104)

    prev_band = prev_res = 1
    cpu_rate = 1.0

    for label, path in MESHES.items():
        if not path.exists():
            print(f"{label:<12} SKIPPED (missing {path})")
            continue
        mesh = _load(path)
        spread = float(np.linalg.norm(mesh.extents)) * 0.02
        gt_pts = near_surface_points(mesh, 4000, spread)
        gt = -trimesh.proximity.signed_distance(mesh, gt_pts)  # engine sign

        for res in resolutions:
            t0 = time.perf_counter()
            obj = MeshObject(str(path), grid_res=res)
            t_gpu = time.perf_counter() - t0

            got = probe(obj, gt_pts)
            voxel = float(obj.spacing.max())
            err = np.abs(got - gt)
            # Only points the band actually covers are expected to be exact.
            inband = np.abs(gt) < voxel * _BAND_VOXELS * 0.8
            mean_e = err[inband].mean() / voxel
            max_e = err[inband].max() / voxel

            if res <= cpu_max_res:
                t_cpu, n_band = cpu_baseline_seconds(mesh, res)
                speed = f"{t_cpu / t_gpu:7.1f}x"
                cpu_s = f"{t_cpu:9.2f}"
                band_s = f"{n_band:>10,}"
            else:
                # Band size scales with surface area, i.e. ~res^2; the CPU
                # baseline is linear in it at a measured ~10-17k voxels/sec,
                # so past cpu_max_res it is minutes per run and is estimated
                # rather than measured. Estimates are marked with "~".
                n_band = int(prev_band * (res / prev_res) ** 2)
                est = n_band / cpu_rate
                speed = f"~{est / t_gpu:6.1f}x"
                cpu_s = f"{'~' + format(est, '.0f'):>9}"
                band_s = f"{'~' + format(n_band, ','):>10}"

            if res <= cpu_max_res:
                prev_band, prev_res = n_band, res
                cpu_rate = n_band / t_cpu

            print(f"{label:<12} {res:>5} {t_gpu:9.2f} {cpu_s} {speed} "
                  f"{band_s}  mean {mean_e:5.3f} vox, max {max_e:5.3f} vox")

    print("\nAccuracy is reported in units of one voxel; both backends are "
          "discrete,\nso sub-voxel agreement with trimesh is the correct "
          "target, not zero.")


if __name__ == "__main__":
    main()
