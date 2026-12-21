"""
Tests/bench/bench_narrow_band_export.py
=======================================
Narrow-band export sampling (``marching_cubes.NARROW_BAND``) against sampling
every node, on the advanced examples' models.

    python Tests/bench/bench_narrow_band_export.py [--res 256 512] [--backend numpy wgsl]
                                                   [--models conformal_cooling generative_bracket]

For each model, resolution and backend it meshes the scene with
``MarchingCubes.mesh_scene`` twice, narrow band off and on, and reports the
share of the grid's nodes the narrow band sampled, the wall time of each run
(sampling plus marching cubes; best of ``--repeat``, after a warm-up that
compiles the GPU kernels), and whether the two meshes are the same, vertex for
vertex and face for face (they must be). ``--backend numpy`` runs with no GPU
(``FLUIDFORM_NO_GPU``), in a subprocess. With a GPU (``wgsl``) the narrow band
samples the whole grid, so the two runs should take the same time.
"""
import argparse
import importlib.util
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

MODELS = {
    "conformal_cooling": "Examples/Advanced/example_conformal_cooling.py",
    "generative_bracket": "Examples/Advanced/example_generative_bracket.py",
    "micromixer": "Examples/Advanced/example_micromixer.py",
}


def _scene(model):
    spec = importlib.util.spec_from_file_location(f"bench_{model}", ROOT / MODELS[model])
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    kw = {"show_controls": False} if "show_controls" in mod.build_scene.__code__.co_varnames else {}
    return mod.build_scene(headless=True, **kw)


def _run(model, res, repeat):
    import numpy as np
    from fluidform import marching_cubes as mc, scene_sampling
    scene = _scene(model)
    counts = [0, 0]
    real = scene_sampling.sample_grid_narrow

    def counted(*a, **k):
        stats = k.pop("stats", None)
        out = real(*a, stats=(own := {}), **k)
        counts[0] += own["sampled"]
        counts[1] += own["total"]
        if stats is not None:
            stats.update(own)
        return out

    def mesh(narrow):
        mc.NARROW_BAND = narrow
        t = time.perf_counter()
        m = mc.MarchingCubes.mesh_scene(scene, resolution=res)
        return m, time.perf_counter() - t

    mesh(False)                                     # warm-up: kernels compile
    mesh(True)
    times = {False: [], True: []}
    for _ in range(repeat):
        for narrow in (False, True):
            m, t = mesh(narrow)
            times[narrow].append(t)
            if narrow:
                m_narrow = m
            else:
                m_uniform = m
    scene_sampling.sample_grid_narrow = counted
    try:
        mesh(True)
    finally:
        scene_sampling.sample_grid_narrow = real
    _, _, shape = mc._sampling_grid(scene, res)
    same = np.array_equal(m_uniform.vertices, m_narrow.vertices) and np.array_equal(m_uniform.faces, m_narrow.faces)
    tu, tn = min(times[False]), min(times[True])
    return (f"{model:<19} res {res:4d} {str(shape):<17} sampled {100 * counts[0] / max(counts[1], 1):5.1f}% | "
            f"all nodes {tu:7.2f} s  narrow band {tn:7.2f} s  ({tu / tn:4.1f}x) | "
            f"{len(m_uniform.faces):>9,} faces, same mesh: {same}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", type=int, nargs="+", default=[256, 512])
    ap.add_argument("--backend", nargs="+", default=["numpy", "wgsl"], choices=["numpy", "wgsl"])
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--one", nargs=3, help=argparse.SUPPRESS)       # model res repeat, in this process
    args = ap.parse_args()
    if args.one:
        print(_run(args.one[0], int(args.one[1]), int(args.one[2])), flush=True)
        return
    for backend in args.backend:
        print(f"backend: {backend}", flush=True)
        env = dict(os.environ, FLUIDFORM_NO_GPU="1" if backend == "numpy" else "")
        for model in args.models:
            for res in args.res:
                subprocess.run([sys.executable, __file__, "--one", model, str(res), str(args.repeat)], env=env,
                               check=True)


if __name__ == "__main__":
    main()
