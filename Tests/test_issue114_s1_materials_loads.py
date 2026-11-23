#!/usr/bin/env python3
"""
test_issue114_s1_materials_loads.py — Issue #114 S1: materials and load cases
==========================================================================
Structural optimisation starts with what the solver will consume: a
mechanical material per part, and supports and loads defined with SDF
regions, rasterised onto the nodes of a voxel grid. Checked against
quantities known in closed form.

1  Materials: the library is sane, lookups are forgiving, derived
   constants are right, bad values are refused
2  A 20 mm cube: a support on one face fixes exactly that face's nodes;
   a force on the opposite face sums to the given vector, there only
3  Pressure on a cylinder's end face totals p * pi r² within voxel error,
   pointing into the part; on a closed surface it cancels
4  Gravity on a PLA cube is rho V g, downwards
5  End to end: a Scene with two parts, SceneVoxelizer, densities from each
   object's `mechanical`, a region given as a FluidForm object, and the
   arrays handed over as contiguous float32/int32 (solver_arrays)

Run:
    python Tests/run_tests.py issue114_s1_materials_loads
    python Tests/test_issue114_s1_materials_loads.py
"""

import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from fluidform.vec import as_vec

import numpy as np

from fluidform.physics import (
    PLA, SS316L, LIBRARY, MechanicalMaterial, get_material, list_materials,
    VoxelGrid, LoadCase, FixedSupport, Force, Pressure, Gravity,
)
from fluidform.primitives import Box, Sphere

PASS = "\033[32mPASS\033[0m"
FAIL = "\033[31mFAIL\033[0m"
_failures = 0


def _assert(cond, label, detail=""):
    global _failures
    if cond:
        print(f"  {PASS} {label}")
    else:
        _failures += 1
        print(f"  {FAIL} {label}  {detail}")


def test_materials():
    print("\n1  Materials")
    ok = all(0 < m.youngs_modulus < 3e5 and 0 <= m.poisson_ratio < 0.5 and 0 < m.yield_strength < 2000
             and 0.5 < m.density < 10 for m in LIBRARY.values())
    _assert(ok and len(LIBRARY) == 6, "six library materials, values in range", f"{list_materials()}")
    _assert(get_material("ti 6al 4v") is get_material("Ti-6Al-4V") and get_material("pla") is PLA,
            "lookup ignores case and punctuation")
    lam, mu = SS316L.lame
    E, nu = SS316L.youngs_modulus, SS316L.poisson_ratio
    _assert(abs(mu * (3 * lam + 2 * mu) / (lam + mu) - E) < 1e-6 * E, "Lamé parameters give back E")
    _assert(abs(PLA.weight_n(1000.0) - 1.24e-9 * 1000 * 9810) < 1e-12, "weight of 1 cm³ of PLA",
            f"{PLA.weight_n(1000.0):.3e} N")
    try:
        MechanicalMaterial("bad", 1000.0, 0.5, 10.0, 1.0)
        refused = False
    except ValueError:
        refused = True
    _assert(refused, "Poisson's ratio 0.5 refused")
    try:
        get_material("unobtainium")
        found = True
    except KeyError:
        found = False
    _assert(not found, "unknown material raises KeyError")
    b = Box(center=as_vec([0.0, 0.0, 0.0]), bounds=as_vec([1.0, 1.0, 1.0]))
    _assert(b.mechanical is None, "objects start with no mechanical material")
    b.mechanical = PLA
    _assert(b.mechanical is PLA, "and take one by assignment")


def cube_grid(n=20, size=20.0):
    """A solid cube [-10, 10]³ filling a grid with a 1-voxel empty margin."""
    cell = size / n
    solid = np.zeros((n + 2,) * 3, dtype=bool)
    solid[1:-1, 1:-1, 1:-1] = True
    return VoxelGrid(solid, origin=(-size / 2 - cell,) * 3, cell=cell)


def test_cube_support_and_force():
    print("\n2  Cube: support and force")
    g = cube_grid()
    left = lambda p: p[:, 0] + 10.0           # x <= -10: the left face
    right = lambda p: 10.0 - p[:, 0]          # x >= 10: the right face
    F = np.array([0.0, -150.0, 40.0])
    loads = LoadCase("cube").add(FixedSupport(left), Force(right, F)).rasterise(g)
    nodes = g.nodes()
    fixed = loads.fixed[..., 0]
    _assert(fixed.sum() == 21 * 21, "support fixes the 21 x 21 nodes of the face", f"{fixed.sum()}")
    _assert(np.allclose(nodes[fixed][:, 0], -10.0), "all on the x = -10 face")
    _assert(np.array_equal(loads.fixed[..., 0], loads.fixed[..., 2]), "all three dofs fixed")
    _assert(np.allclose(loads.total_force, F, atol=1e-9), "nodal forces sum to the applied force",
            f"{loads.total_force}")
    loaded = np.abs(loads.force).sum(axis=-1) > 0
    _assert(np.allclose(nodes[loaded][:, 0], 10.0), "applied on the x = +10 face only")
    corner = loads.force[-2, 1, 1]
    centre = loads.force[-2, 11, 11]
    _assert(np.allclose(centre, 4 * corner), "uniform traction: an interior node takes 4x a corner's share")
    ydof = LoadCase().add(FixedSupport(left, dofs="y")).rasterise(g).fixed
    _assert(ydof[..., 1].sum() == 441 and not ydof[..., 0].any(), "dofs='y' fixes y only")


def cylinder_grid(r=8.0, h=10.0, cell=0.5):
    n = int(2 * (r + 2) / cell)
    m = int((h + 4) / cell)
    origin = np.array([-(r + 2), -2.0, -(r + 2)])
    idx = np.stack(np.meshgrid(np.arange(n), np.arange(m), np.arange(n), indexing="ij"), axis=-1)
    c = origin + (idx + 0.5) * cell
    solid = (c[..., 0] ** 2 + c[..., 2] ** 2 <= r * r) & (c[..., 1] >= 0) & (c[..., 1] <= h)
    return VoxelGrid(solid, origin, cell)


def test_pressure():
    print("\n3  Pressure on a cylinder")
    r, h, p = 8.0, 10.0, 2.0
    g = cylinder_grid(r, h)
    top = lambda q: h - q[:, 1]               # y >= h: the top face
    loads = LoadCase().add(Pressure(top, p)).rasterise(g)
    tot = loads.total_force
    exact = p * math.pi * r * r
    _assert(abs(-tot[1] - exact) / exact < 0.05, "total = p pi r² within 5 %, pushing down",
            f"{-tot[1]:.1f} N vs {exact:.1f} N")
    _assert(abs(-tot[1] - p * loads.report[0]["area_mm2"]) < 1e-6 * exact,
            "and equals p times the voxel face area")
    _assert(abs(tot[0]) < 1e-9 * exact and abs(tot[2]) < 1e-9 * exact, "no sideways component")
    everywhere = LoadCase().add(Pressure(lambda q: -np.ones(len(q)), p)).rasterise(g)
    _assert(np.abs(everywhere.total_force).max() < 1e-9 * exact, "on the whole closed surface it cancels",
            f"{everywhere.total_force}")


def test_gravity():
    print("\n4  Gravity")
    g = cube_grid().assign_density(PLA)
    loads = LoadCase().add(Gravity()).rasterise(g)
    expect = PLA.weight_n(20.0 ** 3)
    _assert(abs(loads.total_force[1] + expect) < 1e-9 and abs(loads.total_force[0]) < 1e-15,
            "rho V g downwards", f"{loads.total_force[1]:.4e} vs {-expect:.4e}")
    try:
        LoadCase().add(Gravity()).rasterise(cube_grid())
        raised = False
    except ValueError:
        raised = True
    _assert(raised, "gravity without densities is an error")
    try:
        LoadCase().add(Force(lambda q: np.ones(len(q)), (1.0, 0.0, 0.0))).rasterise(cube_grid())
        raised = False
    except ValueError:
        raised = True
    _assert(raised, "a region missing the part is an error")


def test_end_to_end():
    print("\n5  Scene -> SceneVoxelizer -> load case")
    from fluidform.scene_renderer import Scene
    from fluidform.voxelizer import SceneVoxelizer
    beam = Box(center=as_vec([0.0, 0.0, 0.0]), bounds=as_vec([20.0, 3.0, 3.0]))
    beam.mechanical = PLA
    ball = Sphere(center=as_vec([22.0, 0.0, 0.0]), radius=4.0)
    ball.mechanical = SS316L
    sc = Scene(name="test_issue114", res=(32, 32), headless=True, objects=[beam, ball])
    vox = SceneVoxelizer(sc, resolution=64)
    vox.voxelize()
    grid = VoxelGrid.from_voxelizer(vox, sc.objects)
    dens = set(np.unique(grid.density[grid.solid]).round(3))
    _assert(dens == {PLA.density, SS316L.density}, "each part's voxels take its density", f"{dens}")
    root = Box(center=as_vec([-20.0, 0.0, 0.0]), bounds=as_vec([1.0, 5.0, 5.0]))
    loads = LoadCase().add(FixedSupport(root), Force(lambda q: q[:, 0] - 24.0, (0.0, -10.0, 0.0)),
                           Gravity()).rasterise(grid)
    xs = grid.nodes()[loads.fixed[..., 0]][:, 0]
    _assert(len(xs) > 0 and xs.max() < -18.5, "an SDF object as a region: support at the beam's root",
            f"{len(xs)} nodes, x <= {xs.max() if len(xs) else None}")
    w = PLA.weight_n(grid.solid.sum() * grid.voxel_volume)
    _assert(loads.total_force[1] < -10.0 and loads.total_force[1] > -10.0 - 10 * w,
            "force plus self-weight", f"{loads.total_force[1]:.3f} N")
    f, x = loads.solver_arrays()
    _assert(f.shape[:3] == grid.node_shape and x.shape[:3] == grid.node_shape
            and f.dtype == np.float32 and x.dtype == np.int32
            and f.flags.c_contiguous and x.flags.c_contiguous,
            "handed over as contiguous float32 / int32", f"{f.shape} {f.dtype} {x.shape} {x.dtype}")
    _assert(np.allclose(f, loads.force, atol=1e-5) and np.array_equal(x, loads.fixed.astype(np.int32)),
            "values survive the hand-over")


if __name__ == "__main__":
    test_materials()
    test_cube_support_and_force()
    test_pressure()
    test_gravity()
    test_end_to_end()
    print(f"\n{'All passed' if _failures == 0 else f'{_failures} failure(s)'}")
    sys.exit(1 if _failures else 0)
