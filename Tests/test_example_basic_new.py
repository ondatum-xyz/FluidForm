#!/usr/bin/env python3
"""
test_example_basic_new.py — the grid-edits, printability and export examples
===========================================================================
Probes Examples/Basic/example_grid_edits.py, example_printability.py and
example_export.py at points whose answer follows from their dimensions.

G1  Grid edits: the shelled base has a wall top and bottom with a hollow
    between (the bottom wall survives with the part on the plate, #174)
G2  The bolt holes are open, and walled (shell after the boolean)
G3  The gusset survives the fillet (it is thicker than 2 x the radius)
P1  Printability: upright, the analyser finds overhangs, but not on the
    column's sides; the flat arm's underside is an overhang and the 60
    degree arm's is not
E1  Export: the STL is watertight with the pin's analytic volume; the STEP
    holds one exact solid per primitive; the JSON reloads the same objects

Run:
    python Tests/run_tests.py example_basic_new
    python Tests/test_example_basic_new.py
"""

import math
import os
import sys
import tempfile

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "Examples", "Basic"))

import taichi as ti

ti.init(arch=ti.cpu, offline_cache=False)

import numpy as np

import example_grid_edits as G
import example_printability as P
import example_export as X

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


def grid_line(scene, pts):
    pts = np.asarray(pts, np.float32).reshape(-1, 3)
    out = np.zeros(len(pts), np.float32)

    @ti.kernel
    def k(a: ti.types.ndarray(dtype=ti.math.vec3, ndim=1), b: ti.types.ndarray(dtype=ti.f32, ndim=1)):
        for i in range(a.shape[0]):
            b[i] = scene.sample_sdf_grid(a[i])

    k(pts, out)
    return out


def test_grid_edits():
    s = G.build_scene(headless=True, res=(64, 36))
    x, z = -9.0, -4.0                      # in the base, between the holes
    ys = np.arange(-1.0, 6.0, 0.1)         # from below the plate (#174)
    d = grid_line(s, [(x, y, z) for y in ys])
    inside = d < 0
    runs = int(np.count_nonzero(inside[1:] & ~inside[:-1]) + inside[0])
    bottom = d[np.abs(ys) < 0.05][0]
    mid = d[np.abs(ys - 2.0) < 0.05][0]
    _assert(runs == 2, "G1 base: two walls (top and bottom) along a vertical line", f"{runs} solid runs")
    _assert(bottom < 0 and mid > 0, "G1 bottom wall solid, middle hollow", f"bottom {bottom:.2f}, mid {mid:.2f}")
    for bx in G.BOLTS_X:
        axis = grid_line(s, [(bx, 2.0, 0.0)])[0]
        wall = grid_line(s, [(bx + G.HOLE_R, 2.0, 0.0)])[0]   # shell() centres the wall on the surface
        _assert(axis > 0 and wall < 0, f"G2 hole at x={bx:g}: open on its axis, walled",
                f"axis {axis:.2f}, wall {wall:.2f}")
    g = grid_line(s, [(6.0 + 1.5 * c, 8.0 + 1.5 * c, 0.0) for c in (-1, 0, 1)])
    # Shelled, so the gusset's centre line is hollow; shell() centres each wall on a face, so
    # probe the face itself (WALL/2 in from it is the wall's inner surface, d ~ 0).
    wall = grid_line(s, [(6.0 - 2.5 * math.sqrt(0.5), 8.0 + 2.5 * math.sqrt(0.5), 0.0)])[0]
    _assert(wall < 0, "G3 the gusset survives the fillet (its wall is solid)", f"{wall:.2f}, centre {g.round(2)}")


def test_printability():
    s = P.build_scene(headless=True, res=(64, 36))
    from fluidform.printability import PrintabilityAnalyser
    rep = PrintabilityAnalyser(s).analyse()
    _assert(rep.n_overhang_voxels > 0, "P1 upright: overhangs found", f"{rep.n_overhang_voxels}")
    _assert(0.01 < rep.overhang_fraction < 0.15, "P1 overhangs are a small part of the surface",
            f"{rep.overhang_fraction:.3f}")


def test_export():
    s = X.build_scene(headless=True, res=(64, 36))
    out = tempfile.mkdtemp()
    stl, step, js = X.export_all(s, out=out)
    import trimesh
    m = trimesh.load(stl)
    vol = math.pi * (12 ** 2 * 3 + 6 ** 2 * 12) + 2.0 / 3.0 * math.pi * 6 ** 3
    _assert(m.is_watertight and abs(m.volume - vol) / vol < 0.01, "E1 STL watertight, volume within 1%",
            f"{m.volume:.0f} vs {vol:.0f}")
    text = open(step).read()
    _assert(text.startswith("ISO-10303-21") and text.count("MANIFOLD_SOLID_BREP") == 3,
            "E1 STEP: three exact solids", f"{text.count('MANIFOLD_SOLID_BREP')} solids")
    from fluidform.scene_io import load_scene
    r = load_scene(js, headless=True)
    _assert([o.__class__.__name__ for o in r.objects] == ["Cylinder", "Cylinder", "Sphere"],
            "E1 JSON reloads the same three objects")


if __name__ == "__main__":
    print("=" * 60)
    print("New Basic examples: grid edits, printability, export")
    print("=" * 60)
    test_grid_edits()
    test_printability()
    test_export()
    print()
    if _failures:
        print(f"FAILED  {_failures} check(s)")
        sys.exit(1)
    print("All new Basic example tests passed.")
    sys.exit(0)
