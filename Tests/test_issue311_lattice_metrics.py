#!/usr/bin/env python3
"""
test_issue311_lattice_metrics.py — lattice metrology (issue #311)
==================================================================
analyse_lattice reports solid fraction, surface area, pore and strut sizes
and interconnectivity. Each check compares with a shape whose answer is known:

L1  A 2 mm slab: strut thickness 2 mm (within a voxel), surface density
    2 faces / region width (within 0.5%), no closed pores; a region under a
    voxel thick still measures (marching cubes needs two samples per axis)
L2  A sealed 4 mm spherical pore: one closed pore, interconnectivity 0,
    pore size 4 mm within three voxels (ball centres sit on voxel centres,
    and here the pore's centre is on a voxel corner: the worst case), closed
    volume = the sphere's
L3  The gyroid minimal surface (sheet, thickness 0): area per volume
    3.0915 / period (Schoen's constant) within 0.5% (the mesh is clipped at
    the region's faces, not half a voxel inside them), solid fraction 0.5
L4  Gyroid solid fractions match the manual's table (skeletal 0.2 -> 0.13,
    sheet 0.5 -> 0.66); every gyroid labyrinth is open (interconnectivity 1)
L5  Sizes scale with the period: doubling it doubles pore and strut sizes
    and halves the surface density
L6  Grid lattice: round struts of radius 0.5 measure 1 mm thick, and the
    pore at the cell centre (3.04 mm from the struts' surfaces) 6.07 mm,
    each within two voxels
L7  A Scene works as the target (region defaults to the scene's bounds) and
    gives the object's answer for the same region
L8  The report: to_dict, print_summary, keep_fields, resolution_ok, errors
L9  Local thickness computed in blocks on threads is the whole-grid result

Run:
    python Tests/run_tests.py issue311
    python Tests/test_issue311_lattice_metrics.py
"""

import contextlib
import io
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

from fluidform import Box, Gyroid, GridLattice, LatticeReport, Sphere, analyse_lattice  # noqa: E402

PASS, FAIL = "PASS", "FAIL"
_failures = []


def _assert(cond, label, detail=""):
    if cond:
        print(f"  {PASS}  {label}" + (f"  ({detail})" if detail else ""))
    else:
        _failures.append(label)
        print(f"  {FAIL}  {label}" + (f": {detail}" if detail else ""))


def test_slab():
    print("\nL1  A 2 mm slab")
    slab = Box(center=(0, 0, 0), bounds=(1.0, 20.0, 20.0))
    r = analyse_lattice(slab, ((-5, -4, -4), (5, 4, 4)), resolution=100)
    _assert(abs(r.strut_thickness.median - 2.0) <= r.cell, "strut thickness 2 mm",
            f"{r.strut_thickness.median:.3f}, cell {r.cell:.3f}")
    _assert(abs(r.solid_fraction - 0.2) < 0.01, "solid fraction 0.2", f"{r.solid_fraction:.3f}")
    _assert(abs(r.surface_density - 2 / 10.0) < 0.001, "surface density = two faces / 10 mm",
            f"{r.surface_density:.4f}")
    _assert(abs(r.specific_surface - 1.0) < 0.01, "specific surface = 2 faces / 2 mm",
            f"{r.specific_surface:.4f}")
    _assert(r.n_closed_pores == 0 and r.interconnectivity == 1.0, "no closed pores")
    thin = analyse_lattice(slab, ((-5, -4, -4), (5, 4, -3.95)), resolution=100)
    _assert(abs(thin.surface_density - 2 / 10.0) < 0.002 and abs(thin.solid_fraction - 0.2) < 0.01,
            "a region thinner than a voxel still measures", f"{thin.surface_density:.4f}")


def test_closed_pore():
    print("\nL2  A sealed spherical pore")
    part = Box(center=(0, 0, 0), bounds=(10, 10, 10)).subtraction(Sphere(center=(0, 0, 0), radius=2.0), k=0)
    r = analyse_lattice(part, ((-4, -4, -4), (4, 4, 4)), resolution=80)
    _assert(r.n_closed_pores == 1, "one closed pore", str(r.n_closed_pores))
    _assert(r.interconnectivity == 0.0, "interconnectivity 0", f"{r.interconnectivity}")
    _assert(abs(r.pore_size.max - 4.0) <= 3 * r.cell, "pore size 4 mm within three voxels",
            f"{r.pore_size.max:.3f}, cell {r.cell:.3f}")
    sphere = 4 / 3 * math.pi * 8 / 8 ** 3
    _assert(abs(r.closed_pore_fraction - sphere) / sphere < 0.03, "closed volume = the sphere",
            f"{r.closed_pore_fraction:.5f} vs {sphere:.5f}")


def test_minimal_surface():
    print("\nL3  Gyroid minimal-surface area")
    a = 4.0
    r = analyse_lattice(Gyroid(period=a, thickness=0.0, lattice_type="sheet"),
                        ((0, 0, 0), (2 * a, 2 * a, 2 * a)), resolution=96)
    expect = 3.0915 / a
    _assert(abs(r.surface_density - expect) / expect < 0.005, "area per volume = 3.0915 / period",
            f"{r.surface_density:.4f} vs {expect:.4f}")
    _assert(abs(r.solid_fraction - 0.5) < 0.01, "solid fraction 0.5", f"{r.solid_fraction:.3f}")


def test_gyroid_fractions():
    print("\nL4  Gyroid solid fractions and connectivity")
    reg = ((0, 0, 0), (20, 20, 20))
    for kind, t, expect in (("skeletal", 0.2, 0.13), ("sheet", 0.5, 0.66)):
        r = analyse_lattice(Gyroid(period=10.0, thickness=t, lattice_type=kind), reg, resolution=64)
        _assert(abs(r.solid_fraction - expect) < 0.02, f"{kind} {t}: solid fraction {expect}",
                f"{r.solid_fraction:.3f}")
        _assert(r.interconnectivity == 1.0 and r.n_closed_pores == 0, f"{kind} {t}: every pore open",
                f"{r.interconnectivity:.3f}, {r.n_closed_pores} closed")


def test_scaling():
    print("\nL5  Sizes scale with the period")
    small = analyse_lattice(Gyroid(period=4.0, thickness=0.6), ((0, 0, 0), (8, 8, 8)), resolution=80)
    big = analyse_lattice(Gyroid(period=8.0, thickness=0.6), ((0, 0, 0), (16, 16, 16)), resolution=80)
    for label, s, b in (("pore size", small.pore_size.median, big.pore_size.median),
                        ("strut thickness", small.strut_thickness.median, big.strut_thickness.median)):
        _assert(abs(b / s - 2.0) < 0.1, f"{label} doubles", f"{s:.3f} -> {b:.3f}")
    _assert(abs(small.surface_density / big.surface_density - 2.0) < 0.05, "surface density halves",
            f"{small.surface_density:.4f} -> {big.surface_density:.4f}")


def test_grid_lattice():
    print("\nL6  Grid lattice struts and pores")
    lat = GridLattice(period=5.0, thickness=0.5)
    # Off the struts: a strut on the region's face would be cut in half lengthwise.
    r = analyse_lattice(lat, ((1, 1, 1), (11, 11, 11)), resolution=100)
    _assert(abs(r.strut_thickness.median - 1.0) <= 2 * r.cell, "strut 1 mm thick",
            f"{r.strut_thickness.median:.3f}, cell {r.cell:.3f}")
    pore = 2 * float(lat.evaluate(np.array([[2.5, 2.5, 2.5]]))[0])
    _assert(abs(r.pore_size.max - pore) <= 2 * r.cell, f"cell-centre pore {pore:.2f} mm",
            f"{r.pore_size.max:.3f}")
    _assert(r.interconnectivity == 1.0, "every pore open")


def test_scene_target():
    print("\nL7  A Scene as the target")
    from fluidform import Scene
    part = Box(center=(0, 0, 0), bounds=(4, 4, 4)).intersection(Gyroid(period=4.0, thickness=0.6), k=0)
    reg = ((-3, -3, -3), (3, 3, 3))
    scene = Scene(headless=True, objects=[part])
    a = analyse_lattice(scene, reg, resolution=60)
    b = analyse_lattice(part, reg, resolution=60)
    _assert(abs(a.solid_fraction - b.solid_fraction) < 0.005, "scene and object agree",
            f"{a.solid_fraction:.4f} vs {b.solid_fraction:.4f}")
    c = analyse_lattice(scene, resolution=48)
    _assert(0.0 < c.solid_fraction < 1.0 and c.region_max[0] > c.region_min[0],
            "region defaults to the scene's bounds", f"{c.region_min} .. {c.region_max}")


def test_report():
    print("\nL8  The report")
    r = analyse_lattice(Gyroid(period=4.0, thickness=0.6), ((0, 0, 0), (4, 4, 4)), resolution=48,
                        keep_fields=True)
    _assert(isinstance(r, LatticeReport), "returns a LatticeReport")
    d = r.to_dict()
    _assert("pore_thickness" not in d and d["pore_size"]["median"] == r.pore_size.median,
            "to_dict holds the scalars only")
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        r.print_summary()
    _assert("Interconnectivity" in out.getvalue(), "print_summary prints")
    _assert(r.pore_thickness is not None and r.pore_thickness.shape == r.strut_thickness_field.shape
            and np.all((r.pore_thickness > 0) != (r.strut_thickness_field > 0)),
            "keep_fields: one field per phase, each voxel in exactly one")
    coarse = analyse_lattice(Gyroid(period=4.0, thickness=0.2), ((0, 0, 0), (8, 8, 8)), resolution=24)
    _assert(not coarse.resolution_ok, "resolution_ok is False for a coarse grid")
    for bad, label in ((lambda: analyse_lattice(Gyroid(period=4.0, thickness=0.5)), "no region for an object"),
                       (lambda: analyse_lattice(Gyroid(period=4.0, thickness=0.5), ((0, 0, 0), (0, 1, 1))),
                        "empty region"),
                       (lambda: analyse_lattice(Gyroid(period=4.0, thickness=0.5), ((0, 0, 0), (1, 1, 1)), 4),
                        "resolution under 8")):
        try:
            bad()
            _assert(False, f"{label} raises ValueError")
        except ValueError:
            _assert(True, f"{label} raises ValueError")


def test_blocks():
    print("\nL9  Local thickness in blocks is the whole-grid result")
    from fluidform import lattice_metrics as lm
    n = 72
    x, y, z = np.meshgrid(*(np.arange(n) * (2 * np.pi / 18.0),) * 3, indexing="ij")
    gyroid = np.abs(np.sin(x) * np.cos(y) + np.sin(y) * np.cos(z) + np.sin(z) * np.cos(x)) < 0.5
    i = np.indices((n, n, n)) - 30
    mask = gyroid | ((i ** 2).sum(0) < 14 ** 2)          # thin walls and one ball 14 voxels in radius
    old = lm._BLOCK
    try:
        lm._BLOCK = 10 ** 6
        whole = lm._local_thickness(mask)
        _assert(len(lm._band_blocks(mask.shape, 3)) == 1, "one block when the block is larger than the grid")
        lm._BLOCK = 16
        _assert(len(lm._band_blocks(mask.shape, 3)) == 4 ** 3 and len(lm._band_blocks(mask.shape, 15)) == 1,
                "64 blocks for a band of small balls, one for a band of large ones")
        for workers in (1, 4):
            blocks = lm._local_thickness(mask, workers=workers)
            diff = np.abs(blocks - whole)
            # Only a voxel exactly as far from two centres may take the other's radius (same band).
            _assert(float(diff.max()) < 0.5 and np.count_nonzero(diff) <= 1e-4 * mask.sum(),
                    f"{workers} thread(s): the same thickness at every voxel but ties",
                    f"{np.count_nonzero(diff)} of {int(mask.sum())} differ, by at most {float(diff.max()):.3f} voxel")
        _assert(abs(float(whole.max()) - 14.0) < 1.0 and not whole[~mask].any(),
                "the ball reads 14 voxels in radius; nothing outside the mask", f"{float(whole.max()):.2f}")
    finally:
        lm._BLOCK = old


if __name__ == "__main__":
    for t in (test_slab, test_closed_pore, test_minimal_surface, test_gyroid_fractions,
              test_scaling, test_grid_lattice, test_scene_target, test_report, test_blocks):
        t()
    print()
    if _failures:
        print(f"{len(_failures)} failure(s)")
        sys.exit(1)
    print("all passed")
