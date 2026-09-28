#!/usr/bin/env python3
"""
bench_ray_bvh.py — wall-clock benchmark for the multi-object / complex-object
render paths (issue: "SDF rendering too slow for complex and multiple objects").

Times the two kernels that actually put pixels on screen:

  render_raytrace_motion  — the raster/"Direct" display path and the RT
                            camera-motion preview (one primary ray per pixel)
  render_raytrace_sample  — one full path-traced sample per pixel (primary +
                            bounces + shadow rays)

over three scenes chosen to stress different costs:

  scatter64  — 64 mixed primitives on a 4x4x4 lattice (many objects; empty
               space between them; grazing rays)
  cluster    — 40 overlapping primitives in a tight clump plus a Box∩Gyroid
               infill (overlapping AABBs, CSG, TPMS)
  lattice    — a single Box∩Gyroid lattice + glass sphere (one complex object)

Not a pytest test: prints a table and exits 0. Runs on arch=ti.gpu (Metal on
this machine) because that is what the shipped app runs on.

Usage:
    python3 Tests/bench_ray_bvh.py [--frames N] [--res W H] [--scenes a,b]
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import taichi as ti
ti.init(arch=ti.gpu, offline_cache=True)

from fluidform.Primitives import Box, Sphere, Torus, Cylinder, Capsule
from fluidform.Infills import Gyroid
from fluidform.SceneRenderer import Scene


def _mixed(i, center, s):
    kind = i % 5
    if kind == 0:
        return Sphere(center=center, radius=s)
    if kind == 1:
        return Box(center=center, bounds=[s * 0.8, s * 0.8, s * 0.8])
    if kind == 2:
        return Torus(center=center, tx=s * 0.8, ty=s * 0.3)
    if kind == 3:
        return Cylinder(radius=s * 0.6, height=s * 1.6, center=center)
    return Capsule(center=center, radius=s * 0.5, height=s * 1.5)


def build_scatter64(res):
    objs = []
    i = 0
    for x in range(4):
        for y in range(4):
            for z in range(4):
                c = [(x - 1.5) * 10.0, (y - 1.5) * 10.0, (z - 1.5) * 10.0]
                objs.append(_mixed(i, c, 2.5))
                i += 1
    cam = ([30.0, 25.0, -60.0], [0.0, 0.0, 0.0])
    return objs, cam


def build_cluster(res):
    objs = []
    rng = [((i * 37) % 17) / 17.0 for i in range(200)]
    for i in range(40):
        a = rng[i * 3] * 2 * math.pi
        b = rng[i * 3 + 1] * math.pi
        r = 6.0 + 6.0 * rng[i * 3 + 2]
        c = [r * math.cos(a) * math.sin(b), r * math.cos(b), r * math.sin(a) * math.sin(b)]
        objs.append(_mixed(i, c, 2.0 + rng[i]))
    container = Box(center=[0, 0, 0], bounds=[5, 5, 5])
    objs.append(container.intersection(Gyroid(period=3.0, thickness=0.4,
                                              center=[0, 0, 0], lattice_type='sheet')))
    cam = ([22.0, 14.0, -34.0], [0.0, 0.0, 0.0])
    return objs, cam


def build_lattice(res):
    container = Box(center=[0, 0, 0], bounds=[15, 15, 15])
    lattice = Gyroid(period=5.0, thickness=0.6, center=[0, 0, 0], lattice_type='sheet')
    glass = Sphere(center=[20, 0, 0], radius=6.0, color=(0.9, 0.9, 1.0),
                   alpha=0.05, ior=1.5, roughness=0.05)
    cam = ([10.0, 12.0, -55.0], [5.0, 0.0, 0.0])
    return [container.intersection(lattice), glass], cam


SCENES = {"scatter64": build_scatter64, "cluster": build_cluster, "lattice": build_lattice}


def _timed(fn, frames):
    ti.sync()
    t0 = time.perf_counter()
    for _ in range(frames):
        fn()
    ti.sync()
    return (time.perf_counter() - t0) * 1000.0 / frames


def bench(name, res, frames):
    objs, (cp, ct) = SCENES[name](res)
    scene = Scene(name=f"bench_{name}", res=res, objects=objs,
                  background_color=[0.05, 0.05, 0.08], headless=True)
    cam_pos = ti.Vector(cp)
    cam_tgt = ti.Vector(ct)
    scene._build_bvh()
    scene.sync_uniforms()

    def motion():
        scene.render_raytrace_motion(cam_pos, cam_tgt, 1,
                                     scene.q0_light_scale, scene.q0_ambient_scale)

    scene.set_render_mode(1)
    scene.sync_uniforms()
    scene._rt_clear()
    state = {"f": 0}

    def sample():
        scene.render_raytrace_sample(cam_pos, cam_tgt, state["f"], 1, scene.rt_max_bounces)
        state["f"] += 1

    # Warm up / JIT.
    motion(); sample()
    ti.sync()
    m = min(_timed(motion, frames) for _ in range(3))
    s = min(_timed(sample, frames) for _ in range(3))
    return m, s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=10)
    ap.add_argument("--res", type=int, nargs=2, default=(640, 480))
    ap.add_argument("--scenes", default=",".join(SCENES))
    args = ap.parse_args()
    res = tuple(args.res)
    print(f"res={res} frames={args.frames} (best of 3, ms/frame)")
    print(f"{'scene':<12}{'motion':>10}{'rt_sample':>12}")
    for name in args.scenes.split(","):
        m, s = bench(name, res, args.frames)
        print(f"{name:<12}{m:>10.2f}{s:>12.2f}", flush=True)


if __name__ == "__main__":
    main()
