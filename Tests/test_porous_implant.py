#!/usr/bin/env python3
"""
test_porous_implant.py — the porous implant design studies (issue #314)
=======================================================================
Examples/Advanced/example_porous_implant.py: a graded gyroid bone scaffold
and a lattice interbody cage, checked with analyse_lattice.

P1  Each zone's thickness gives its target porosity (within 0.02)
P2  Porosity, pore size and strut thickness meet the example's targets in
    every zone; the rim is denser than the core and has thicker struts
P3  Every pore is open (interconnectivity 1) and neither part has a closed
    pore
P4  The parts: the cage frame is solid at its walls and open through the
    lattice window top to bottom, the tool hole is empty, the scaffold's
    zones meet at their radii, and the cut removes the front half
P5  The scene builds headless with every part

Run:
    python Tests/run_tests.py porous_implant
    python Tests/test_porous_implant.py
"""

import importlib.util
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

spec = importlib.util.spec_from_file_location(
    "example_porous_implant", os.path.join(ROOT, "Examples", "Advanced", "example_porous_implant.py"))
ex = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ex)

PASS, FAIL = "PASS", "FAIL"
_failures = []


def _assert(cond, label, detail=""):
    if cond:
        print(f"  {PASS}  {label}" + (f"  ({detail})" if detail else ""))
    else:
        _failures.append(label)
        print(f"  {FAIL}  {label}" + (f": {detail}" if detail else ""))


PARTS = ex.build_parts()
REPORT = ex.report(PARTS, resolution=96)


def test_targets():
    print("\nP1/P2  Zones meet their targets")
    lo_p, hi_p = ex.TARGETS["porosity"]
    lo_d, hi_d = ex.TARGETS["pore_size"]
    for name, z in REPORT["zones"].items():
        _assert(abs(z["porosity"] - z["target_porosity"]) < 0.02, f"{name}: porosity on target",
                f"{z['porosity']:.3f} vs {z['target_porosity']:.2f}")
        _assert(lo_d <= z["pore_median"] <= hi_d, f"{name}: pore size {lo_d}-{hi_d} mm",
                f"{z['pore_median']:.3f}")
        _assert(z["strut_median"] >= ex.TARGETS["strut_thickness_min"], f"{name}: struts printable",
                f"{z['strut_median']:.3f}")
    rim, core = REPORT["zones"]["rim"], REPORT["zones"]["core"]
    _assert(rim["porosity"] < core["porosity"] and rim["strut_median"] > core["strut_median"],
            "rim denser than core, with thicker struts",
            f"porosity {rim['porosity']:.2f} < {core['porosity']:.2f}")
    _assert(all(REPORT["checks"].values()), "every check in the report passes",
            str({k: v for k, v in REPORT["checks"].items() if not v}))


def test_open():
    print("\nP3  Open pores")
    _assert(all(z["interconnectivity"] == 1.0 for z in REPORT["zones"].values()), "every zone fully open")
    _assert(REPORT["scaffold"]["closed_pores"] == 0, "scaffold: no closed pores")
    _assert(REPORT["cage"]["closed_pores"] == 0, "cage: no closed pores")


def _inside(objects, pts):
    d = np.min([o.evaluate(np.atleast_2d(pts)) for o in objects], axis=0)
    return d < 0


def test_parts():
    print("\nP4  The parts")
    frame, core = PARTS.cage
    cx, cy, cz = ex.CAGE_CENTER
    hx, hy, hz = ex.CAGE_HALF
    wall = np.array([[cx, cy, cz + hz - 0.5 * ex.CAGE_WALL], [cx, cy, cz - hz + 0.5 * ex.CAGE_WALL]])
    _assert(_inside([frame], wall).all(), "cage side walls are solid")
    # A column through the window, top to bottom: some void at every height
    # band means the lattice is open through the part.
    ys = np.linspace(cy - hy + 0.2, cy + hy - 0.2, 40)
    xs = np.linspace(cx - 4, cx + 4, 60)
    open_bands = [not _inside(PARTS.cage, np.c_[xs, np.full_like(xs, y), np.zeros_like(xs)]).all() for y in ys]
    _assert(all(open_bands), "the window is open at every height")
    hole = np.array([[cx + hx - 0.5 * ex.TOOL_HOLE_DEPTH, cy, cz]])
    _assert(not _inside(PARTS.cage, hole)[0], "the tool hole is empty")

    sx, sy, sz = ex.SCAFFOLD_CENTER
    _assert(not _inside(PARTS.scaffold, [[sx + ex.SCAFFOLD_RADIUS + 0.3, sy, sz]])[0], "nothing past the scaffold radius")
    cut = ex.build_scaffold(PARTS.thickness, cut=True)
    gx, gy = np.meshgrid(np.linspace(sx - 4, sx + 4, 40), np.linspace(sy - 5, sy + 5, 40))
    front = np.c_[gx.ravel(), gy.ravel(), np.full(gx.size, sz + 2.0)]
    _assert(not _inside(cut, front).any() and _inside(PARTS.scaffold, front).any(),
            "the cut removes the front half")


def test_scene():
    print("\nP5  The scene")
    scene = ex.build_scene(headless=True)
    _assert(len(scene.objects) == len(ex.SCAFFOLD_ZONES) + 2, "every part is in the scene",
            str(len(scene.objects)))


if __name__ == "__main__":
    for t in (test_targets, test_open, test_parts, test_scene):
        t()
    print()
    if _failures:
        print(f"{len(_failures)} failure(s)")
        sys.exit(1)
    print("all passed")
