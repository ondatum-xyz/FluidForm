"""The shapes, grids and meshes the Part 1 tests and timings share.

Set FLUIDFORM_PATH to pick the Python library: the fixed reference
(.ref/fluidform, commit 42a0542) by default, or the branch worktree."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, os.environ.get("FLUIDFORM_PATH", str(ROOT / ".ref" / "fluidform")))

import numpy as np  # noqa: E402
from fluidform import Box, Cylinder, Gyroid, MarchingCubes, Scene, Sphere  # noqa: E402,F401
from fluidform import marching_cubes as mc  # noqa: E402


def simple():
    """A rotated plate with a boss and a bore: flat, curved and sharp."""
    plate = Box(center=(0, 5, 0), bounds=(20, 5, 12))
    plate.orientation = (0.15, 0.0, 0.2, 0.968)
    return [plate.union(Cylinder(radius=6, height=24, center=(0, 5, 0)), k=0)
            .subtraction(Cylinder(radius=3, height=40, center=(0, 5, 0)), k=0)]


def lattice():
    """A gyroid (4 mm period, 0.6 mm wall) clipped by a 20 mm box."""
    return [Box(center=(0, 10, 0), bounds=(10, 10, 10)).intersection(Gyroid(period=4, thickness=0.6), k=0)]


SCENES = {"simple": simple, "lattice": lattice}


def scene(name):
    return Scene(headless=True, objects=SCENES[name]())


def gridded(name, resolution):
    """(mesh, grid, origin, step) exactly as an export makes them before simplifying."""
    sc = scene(name)
    origin, step, shape = mc._sampling_grid(sc, resolution)
    origin = np.asarray(origin, np.float64)
    st = float(np.asarray(step, np.float64).ravel()[0])
    grid = mc.scene_sampling.sample_grid(sc, origin, np.full(3, st, np.float32), shape, rendered=True)
    mesh = mc._to_mesh(grid, origin.astype(np.float32), np.full(3, st, np.float32))
    return mesh, np.asarray(grid, np.float32), origin, st
