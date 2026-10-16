#!/usr/bin/env python3
"""
test_issue175_step_tessellated.py — Issue #175 regression: export_step
writes a real STEP file for geometry the analytic writer can't describe.

Background
----------
Scene.export_step documented a tessellated path for CSG parts, lattices
and grid edits. In practice trimesh can't write STEP, so it printed "Mesh
written as PLY instead", wrote no .step, left <name>.step.tmp.stl behind
and returned False. It now writes faceted B-rep solids (one planar face per
marching-cubes triangle, cavities as voids) with StepWriter, from
MarchingCubes.mesh_scene, without any temp file.

Fixing it turned up a second bug: StepWriter declared its length unit as
SI_UNIT($,.MILLI.), which isn't millimetres. CAD readers fell back to
metres, so every FluidForm STEP file, analytic ones included, opened 1000x
too large.

Checks
------
1  A shelled box (grid edit) exports to one .step and nothing else, and
   returns True
2  A CSG part (box minus sphere) takes the tessellated path by default
3  The length unit is millimetres
With OpenCascade (OCP) installed, the files are also read back. Each must
be a valid solid, the shell with its void, and its volume must match the
mesh, or 1000 mm^3 for a 10 mm analytic cube.

Usage
-----
    python Tests/test_issue175_step_tessellated.py
"""

import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import taichi as ti

ti.init(arch=ti.gpu, offline_cache=True, log_level=ti.ERROR)

from fluidform.marching_cubes import MarchingCubes
from fluidform.primitives import Box, Sphere
from fluidform.scene_renderer import Scene
from fluidform.step_writer import write_scene_step

PASS = "\033[32mPASS\033[0m"
FAIL = "\033[31mFAIL\033[0m"
SKIP = "\033[33mSKIP\033[0m"

_failures: list[str] = []
# Low on purpose: OpenCascade's STEP import costs ~3 ms per face, so the
# 63k-triangle mesh of a shelled cube at resolution 64 takes minutes to read
# back. ~5k faces keeps the round trip to seconds.
RES = 20

try:
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPControl import STEPControl_Reader
    from OCP.TopAbs import TopAbs_SHELL, TopAbs_SOLID
    from OCP.TopExp import TopExp_Explorer
    HAVE_OCP = True
except ImportError:
    HAVE_OCP = False


def _assert(cond: bool, name: str, detail: str = "") -> None:
    if cond:
        print(f"  {PASS}  {name}")
    else:
        msg = f"{name}: {detail}" if detail else name
        print(f"  {FAIL}  {msg}")
        _failures.append(msg)


def _occ(path):
    """(solids, shells, valid, volume) as OpenCascade reads the file."""
    r = STEPControl_Reader()
    if r.ReadFile(path) != IFSelect_RetDone:
        return 0, 0, False, 0.0
    r.TransferRoots()
    shape = r.OneShape()

    def count(kind):
        ex, n = TopExp_Explorer(shape, kind), 0
        while ex.More():
            n += 1
            ex.Next()
        return n

    g = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, g)
    return count(TopAbs_SOLID), count(TopAbs_SHELL), BRepCheck_Analyzer(shape).IsValid(), g.Mass()


def _scene(obj):
    s = Scene(headless=True, res=(32, 32), objects=[obj])
    s.sync_objects_to_gpu()
    return s


def _cube():
    return Box(center=ti.Vector([0.0, 0.0, 0.0]), bounds=ti.Vector([5.0, 5.0, 5.0]))


def test_shelled_box():
    print("\n[1 shelled box (grid edit)]")
    s = _scene(_cube())
    s.shell(1.0)
    d = tempfile.mkdtemp()
    path = os.path.join(d, "shell.step")
    ok = s.export_step(path, resolution=RES)
    _assert(ok is True, "export_step returns True")
    _assert(os.listdir(d) == ["shell.step"], "writes the .step and nothing else (no .ply, no temp STL)",
            f"{os.listdir(d)}")
    text = open(path).read()
    _assert(text.startswith("ISO-10303-21") and "BREP_WITH_VOIDS" in text and "ADVANCED_FACE" in text,
            "a STEP file of tessellated solids, with a void")
    if not HAVE_OCP:
        print(f"  {SKIP}  OpenCascade read-back (OCP not installed)")
        return
    mesh = MarchingCubes.mesh_scene(s, RES)
    solids, shells, valid, vol = _occ(path)
    _assert(solids == 1 and shells == 2 and valid, "OpenCascade: one valid solid, outer + void shells",
            f"solids {solids}, shells {shells}, valid {valid}")
    _assert(abs(vol - mesh.volume) / mesh.volume < 1e-6, "volume matches the mesh (wall only)",
            f"{vol:.3f} vs mesh {mesh.volume:.3f}")


def test_csg_default_path():
    print("\n[2 CSG part, default path]")
    s = _scene(_cube().subtraction(Sphere(center=ti.Vector([5.0, 5.0, 5.0]), radius=3.0)))
    path = os.path.join(tempfile.mkdtemp(), "csg.step")
    _assert(s.export_step(path, resolution=RES) is True, "export_step returns True")
    if not HAVE_OCP:
        print(f"  {SKIP}  OpenCascade read-back (OCP not installed)")
        return
    mesh = MarchingCubes.mesh_scene(s, RES)
    solids, _, valid, vol = _occ(path)
    _assert(solids == 1 and valid, "OpenCascade: one valid solid", f"solids {solids}, valid {valid}")
    _assert(abs(vol - mesh.volume) / mesh.volume < 1e-6, "volume matches the mesh",
            f"{vol:.3f} vs mesh {mesh.volume:.3f}")


def test_units_millimetres():
    print("\n[3 length unit is millimetres]")
    path = os.path.join(tempfile.mkdtemp(), "cube.step")
    write_scene_step([_cube()], path)
    text = open(path).read()
    _assert("(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT(.MILLI.,.METRE.))" in text,
            "length unit declared as SI millimetre")
    if not HAVE_OCP:
        print(f"  {SKIP}  OpenCascade read-back (OCP not installed)")
        return
    _, _, valid, vol = _occ(path)
    _assert(valid and abs(vol - 1000.0) < 1e-6, "a 10 mm cube reads back as 1000 mm^3 (was 1e12)",
            f"{vol}")


def main() -> int:
    test_shelled_box()
    test_csg_default_path()
    test_units_millimetres()
    print()
    if _failures:
        print(f"FAILED: {len(_failures)} test(s) failed:")
        for f in _failures:
            print(f"  - {f}")
        return 1
    print("All tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
