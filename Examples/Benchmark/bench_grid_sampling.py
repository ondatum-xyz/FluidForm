"""Times grid sampling, STL meshing and voxelising on a multi-object scene.

    python Examples/Benchmark/bench_grid_sampling.py [--res 128 256 512] [--backend auto|numpy|wgsl]

The scene: a gyroid-infilled box, a sphere, a cylinder and a torus (four
objects, so the per-object union matters). Times are the best of three runs,
after one warm-up (pipeline compiles excluded).
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fluidform import marching_cubes as mc, scene_sampling            # noqa: E402
from fluidform.infills import Gyroid                                   # noqa: E402
from fluidform.primitives import Box, Cylinder, Sphere, Torus          # noqa: E402
from fluidform.scene_renderer import Scene                             # noqa: E402
from fluidform.vec import Vec                                          # noqa: E402
from fluidform.voxelizer import SceneVoxelizer                         # noqa: E402

V = lambda *a: Vec([float(x) for x in a])                              # noqa: E731


def make_scene():
    lattice = Box(center=V(0, 0, 0), bounds=V(20, 20, 20)).intersection(Gyroid(period=6.0, thickness=0.8))
    objs = [lattice,
            Sphere(center=V(30, 0, 0), radius=10.0),
            Cylinder(center=V(-30, 0, 0), radius=6.0, height=30.0),
            Torus(center=V(0, 30, 0), tx=10.0, ty=3.0)]
    return Scene(objects=objs, res=(64, 48), headless=True, build_volume=None, sdf_cache=False)


def best(f, n=3):
    f()
    times = []
    for _ in range(n):
        t = time.perf_counter()
        f()
        times.append(time.perf_counter() - t)
    return min(times)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", type=int, nargs="+", default=[128, 256])
    ap.add_argument("--backend", default="auto")
    args = ap.parse_args()
    scene = make_scene()
    for res in args.res:
        origin, step, shape = mc._sampling_grid(scene, res)
        n = int(np.prod(shape))
        t_sample = best(lambda: scene_sampling.sample_grid(scene, origin, step, shape, backend=args.backend))
        t_ids = best(lambda: scene_sampling.sample_grid(scene, origin, step, shape, backend=args.backend,
                                                         with_ids=True))
        field = scene_sampling.sample_grid(scene, origin, step, shape, backend=args.backend)
        t_mc = best(lambda: mc._to_mesh(field, origin, step))
        t_mesh = best(lambda: mc.MarchingCubes.mesh_scene(scene, resolution=res), n=1)
        t_vox = best(lambda: SceneVoxelizer(scene, resolution=res).voxelize(), n=1) if res <= 256 else float("nan")
        print(f"res {res:4d} {shape} {n / 1e6:6.1f}M samples | sample {t_sample:6.3f}s  +ids {t_ids:6.3f}s | "
              f"marching cubes {t_mc:6.3f}s | mesh_scene {t_mesh:6.3f}s | voxelize {t_vox:6.3f}s")


if __name__ == "__main__":
    main()
