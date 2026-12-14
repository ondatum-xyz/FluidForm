#!/usr/bin/env python3
"""
test_issue309_lattice_export.py — lattice export (issue #309)
=============================================================
X1  simplify on a sphere: >10x fewer triangles, watertight, every surface
    point within the tolerance of the exact sphere
X2  simplify on a box (flat faces collapse) and a gyroid (genus and volume kept)
X3  Block meshing: a grid over 256 cells meshes in blocks to the same mesh
    size as one piece, watertight; simplified blocks stay watertight
X4  voxel= sets the sample spacing; small grids mesh exactly as before
X5  3MF: millimetres, a named and coloured object per material, Z-up,
    watertight, the same bytes every time, a build record that rebuilds
X6  Analytic STEP: cone, torus, pipe and capsule written exactly; every
    edge of every closed shell used once each way round (the cylinder
    used its bottom edge the same way twice), the sphere's faces outward;
    the parameters with no exact solid are named
X7  Mixed STEP: a tube envelope as exact faces and the lattice as a
    tessellated body in one file; rebuilds from its record; grid edits fall
    back to tessellated
X8  Build records keep tolerance and voxel only when they are set
X9  Simplification stops after a round that removes under 1% (min_fraction):
    fewer collapses than 0.002 or 0, vertices still within the tolerance;
    stopping() sets it for the export paths, records keep it, and a record
    from before it rebuilds with 0.002
X10 One round's collapses stand apart (no two removed vertices are neighbours);
    area and volume against a mesh at half the spacing, at a quarter and half
    a cell of tolerance
X11 A wall under 1.5 samples across is reported, with a finer spacing to use;
    thicker walls, a sphere and the gyroid part are not
Run:
    python Tests/run_tests.py issue309
    python Tests/test_issue309_lattice_export.py
"""

import json
import math
import os
import re
import sys
import tempfile
import warnings
from collections import defaultdict
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
import trimesh  # noqa: E402

from fluidform import (Box, Capsule, Cone, Cylinder, Gyroid, MarchingCubes, Pipe, Scene,  # noqa: E402
                       Sphere, Torus)
from fluidform import build_record as br  # noqa: E402
from fluidform import marching_cubes as mc  # noqa: E402
from fluidform import mesh_simplify  # noqa: E402
from fluidform.mesh_simplify import simplify  # noqa: E402
from fluidform.primitives import RoundCone  # noqa: E402
from fluidform.step_writer import step_unsupported_reason, write_scene_step  # noqa: E402
from fluidform.threemf import read_3mf  # noqa: E402

PASS, FAIL = "PASS", "FAIL"
_failures = []
TMP = Path(tempfile.mkdtemp(prefix="lattice_export_"))
warnings.simplefilter("ignore", RuntimeWarning)


def _assert(cond, label, detail=""):
    if cond:
        print(f"  {PASS}  {label}" + (f"  ({detail})" if detail else ""))
    else:
        _failures.append(label)
        print(f"  {FAIL}  {label}" + (f": {detail}" if detail else ""))


def _lattice_part():
    return Box(center=(0, 5, 0), bounds=(5, 5, 5)).intersection(Gyroid(period=4, thickness=0.6), k=0)


def test_sphere():
    print("\nX1  simplify: a sphere")
    sc = Scene(headless=True, objects=[Sphere(center=(0, 0, 0), radius=5)])
    m = MarchingCubes.mesh_scene(sc, 128)
    exact = lambda p: np.linalg.norm(p, axis=1) - 5.0          # noqa: E731
    v, f, kept = simplify(m.vertices, m.faces, 0.01, distance=exact)
    s = trimesh.Trimesh(v, f, process=False)
    pts, _ = trimesh.sample.sample_surface(s, 40000, seed=1)
    dev = float(np.abs(exact(np.r_[pts, v])).max())
    _assert(len(m.faces) > 10 * len(f), "more than 10x fewer triangles", f"{len(m.faces)} -> {len(f)}")
    _assert(s.is_watertight and s.euler_number == 2, "watertight, still a sphere")
    _assert(dev <= 0.012, "every surface point within the tolerance (0.01 mm, sampled)", f"{dev:.4f} mm")
    _assert(len(kept) == len(v) and kept.max() < len(m.vertices), "kept maps to input vertices")


def test_box_gyroid():
    print("\nX2  simplify: a box and a gyroid")
    sc = Scene(headless=True, objects=[Box(center=(0, 0, 0), bounds=(4, 3, 2))])
    origin, step, shape = mc._sampling_grid(sc, 128)
    grid = mc.scene_sampling.sample_grid(sc, origin, step, shape, rendered=True)
    m = mc._to_mesh(grid, origin, step)
    s = mc._simplified(m, 0.01, grid, origin, float(step[0]))
    _assert(len(m.faces) > 10 * len(s.faces) and s.is_watertight, "flat faces collapse; watertight",
            f"{len(m.faces)} -> {len(s.faces)}")
    # The surface moves at most the tolerance, so the volume by at most tolerance x area.
    _assert(abs(s.volume - m.volume) <= 0.01 * m.area, "volume change within tolerance x area",
            f"{m.volume:.2f} -> {s.volume:.2f}, bound {0.01 * m.area:.2f}")
    sc = Scene(headless=True, objects=[_lattice_part()])
    m = MarchingCubes.mesh_scene(sc, 96)
    s = MarchingCubes.mesh_scene(sc, 96, tolerance=0.01)
    _assert(s.is_watertight and s.euler_number == m.euler_number, "gyroid: watertight, genus kept",
            f"euler {m.euler_number} -> {s.euler_number}")
    _assert(abs(s.volume - m.volume) < 0.005 * m.volume and len(s.faces) * 3 < len(m.faces),
            "gyroid: volume within 0.5%, under a third of the triangles",
            f"{len(m.faces)} -> {len(s.faces)}, {m.volume:.1f} -> {s.volume:.1f}")


def test_blocks():
    print("\nX3  Block meshing")
    sc = Scene(headless=True, objects=[_lattice_part(), Sphere(center=(14, 5, 0), radius=3)])
    old = mc.SINGLE_MAX
    try:
        mc.SINGLE_MAX = 10_000
        whole = MarchingCubes.mesh_scene(sc, 300)
    finally:
        mc.SINGLE_MAX = old
    blocks = MarchingCubes.mesh_scene(sc, 300)
    _assert(len(blocks.faces) == len(whole.faces) and len(blocks.vertices) == len(whole.vertices),
            "same mesh size as one piece", f"{len(blocks.faces)} faces, {len(blocks.vertices)} vertices")
    _assert(blocks.is_watertight and abs(blocks.volume - whole.volume) < 1e-3 * whole.volume,
            "blocks weld watertight, same volume")
    simple = MarchingCubes.mesh_scene(sc, 300, tolerance=0.01)
    _assert(simple.is_watertight and len(simple.faces) * 5 < len(blocks.faces),
            "simplified blocks: watertight, 5x+ fewer triangles", f"{len(simple.faces)}")


def test_voxel():
    print("\nX4  voxel and small grids")
    sc = Scene(headless=True, objects=[Sphere(center=(0, 0, 0), radius=5)])
    _, step, _ = mc._sampling_grid(sc, 128, voxel=0.25)
    _assert(abs(float(step[0]) - 0.25) < 1e-7, "voxel sets the spacing")
    origin, step, shape = mc._sampling_grid(sc, 64)
    direct = mc._to_mesh(mc.scene_sampling.sample_grid(sc, origin, step, shape, rendered=True), origin, step)
    m = MarchingCubes.mesh_scene(sc, 64)
    _assert(np.array_equal(m.faces, direct.faces) and np.allclose(m.vertices, direct.vertices, atol=0),
            "a small grid meshes exactly as before #309")


def test_3mf():
    print("\nX5  3MF")
    part = _lattice_part()
    part.name = "Lattice cube"
    sc = Scene(headless=True, objects=[part, Sphere(center=(14, 5, 0), radius=3, color=(1, 0, 0), name="Ball")])
    path = TMP / "two.3mf"
    MarchingCubes.export_3mf(sc, str(path), resolution=64, tolerance=0.02, record=True)
    objects, unit = read_3mf(path)
    _assert(unit == "millimeter", "unit millimetres")
    _assert([o[0] for o in objects] == ["Lattice cube", "Ball"] and objects[1][3] == "#FF0000",
            "an object per material, named and coloured", str([(o[0], o[3]) for o in objects]))
    v = objects[0][1]
    _assert(abs(v[:, 2].min()) < 0.05 and abs(v[:, 2].max() - 10) < 0.05, "Z-up: the cube spans z 0..10",
            f"{v[:, 2].min():.2f}..{v[:, 2].max():.2f}")
    _assert(all(trimesh.Trimesh(o[1], o[2], process=False).is_watertight for o in objects), "watertight")
    again = TMP / "again.3mf"
    MarchingCubes.export_3mf(sc, str(again), resolution=64, tolerance=0.02)
    _assert(path.read_bytes() == again.read_bytes(), "the same bytes every time")
    _assert(br.rebuild(str(path) + ".build.json").ok, "the build record rebuilds it")


def _edge_uses(text):
    """EDGE_CURVE id -> list of senses it's used with by ORIENTED_EDGEs."""
    uses = defaultdict(list)
    for e, sense in re.findall(r"ORIENTED_EDGE\('',\*,\*,#(\d+),\.([TF])\.\)", text):
        uses[e].append(sense)
    return uses


def test_analytic():
    print("\nX6  Analytic STEP")
    objs = [Box(center=(0, 0, 0), bounds=(1, 2, 3)), Sphere(center=(10, 0, 0), radius=2),
            Cylinder(radius=1.5, height=4, center=(20, 0, 0)), Torus(center=(30, 0, 0), tx=3, ty=1),
            Cone(1.0, 2.0, 4.0, center=(40, 0, 0)), Cone(2.0, 0.5, 3.0, center=(50, 0, 0)),
            Capsule(height=4, radius=1, center=(60, 0, 0)), Pipe(height=5, radius=2, thickness=1, center=(70, 0, 0))]
    path = TMP / "prims.step"
    _assert(write_scene_step(objs, str(path), strict=True), "every primitive written exactly (strict)")
    text = path.read_text()
    _assert(text.count("MANIFOLD_SOLID_BREP") == len(objs), "one solid each")
    for kind in ("TOROIDAL_SURFACE", "CONICAL_SURFACE", "SPHERICAL_SURFACE", "CYLINDRICAL_SURFACE"):
        _assert(kind in text, f"{kind} present")
    uses = _edge_uses(text)
    bad = {e: s for e, s in uses.items() if sorted(s) != ["F", "T"]}
    _assert(not bad, "every edge used once each way round", f"{len(bad)} edges wrong")
    sphere_faces = re.findall(r"ADVANCED_FACE\('',\([^)]*\),#(\d+),\.([TF])\.\)", text)
    surfaces = dict(re.findall(r"#(\d+)=(\w+)\(", text))
    senses = {s for srf, s in sphere_faces if surfaces.get(srf) == "SPHERICAL_SURFACE"}
    _assert(senses == {"T"}, "spherical faces face outward", str(senses))
    reasons = {
        "a cone to a point": Cone(0.0, 2.0, 3.0),
        "unequal ends": RoundCone(center=(0, 0, 0), r1=1.0, r2=2.0, height=3.0),
        "tube reaches its axis": Torus(center=(0, 0, 0), tx=1.0, ty=1.5),
        "no bore": Pipe(height=2, radius=1, thickness=2),
    }
    for words, obj in reasons.items():
        why = step_unsupported_reason(obj) or ""
        _assert(words in why, f"named: {words}", why)


def test_mixed():
    print("\nX7  Mixed STEP")
    tube = Pipe(height=20, radius=9, thickness=2, center=(0, 10, 0), name="Tube")
    core = Cylinder(radius=8.5, height=20, center=(0, 10, 0)).intersection(Gyroid(period=5, thickness=0.6), k=0)
    sc = Scene(headless=True, objects=[tube, core], name="Tube with lattice")
    path = TMP / "mixed.step"
    _assert(sc.export_step(str(path), resolution=48, analytic="mixed", tolerance=0.05, record=True), "written")
    text = path.read_text()
    _assert(text.count("CYLINDRICAL_SURFACE") == 2, "the tube as exact faces (two cylinders)")
    solids = text.count("MANIFOLD_SOLID_BREP") + text.count("BREP_WITH_VOIDS")
    _assert(solids >= 2 and text.count("PLANE(") > 100, "the lattice as tessellated bodies beside it",
            f"{solids} solids")
    _assert(br.rebuild(str(path) + ".build.json").ok, "rebuilds from its record")
    try:
        sc.export_step(str(TMP / "x.step"), analytic="maybe")
        _assert(False, "a bad analytic value raises")
    except ValueError:
        _assert(True, "a bad analytic value raises")
    edited = Scene(headless=True, objects=[Box(center=(0, 0, 0), bounds=(3, 3, 3))])
    edited.offset(0.5)
    path = TMP / "edited.step"
    _assert(edited.export_step(str(path), resolution=32, analytic="mixed")
            and "CYLINDRICAL_SURFACE" not in path.read_text(), "grid edits: written tessellated")


def test_records():
    print("\nX8  Build records")
    sc = Scene(headless=True, objects=[Sphere(center=(0, 0, 0), radius=3)])
    MarchingCubes.export_sdf_to_stl(sc, str(TMP / "a.stl"), resolution=32, record=True)
    MarchingCubes.export_sdf_to_stl(sc, str(TMP / "b.stl"), resolution=32, record=True, tolerance=0.02, voxel=0.2)
    a = json.loads((TMP / "a.stl.build.json").read_text())["export"]
    b = json.loads((TMP / "b.stl.build.json").read_text())["export"]
    _assert("tolerance" not in a and "voxel" not in a, "left out when not set", str(a))
    _assert(b["tolerance"] == 0.02 and b["voxel"] == 0.2, "kept when set", str(b))
    _assert(br.rebuild(TMP / "b.stl.build.json").ok, "and the record rebuilds with them")


def test_stopping():
    print("\nX9  Where simplification stops")
    sc = Scene(headless=True, objects=[_lattice_part()])
    origin, step, shape = mc._sampling_grid(sc, 64)
    grid = mc.scene_sampling.sample_grid(sc, origin, step, shape, rendered=True)
    m = mc._to_mesh(grid, origin, step)
    dist = mc._trilinear(grid, origin, float(step[0]))
    runs = {mf: simplify(m.vertices, m.faces, 0.005, distance=dist, min_fraction=mf) for mf in (None, 0.002, 0.0)}
    n = {mf: len(r[1]) for mf, r in runs.items()}
    _assert(n[None] > n[0.002] >= n[0.0] and n[None] < 0.9 * len(m.faces),
            "the 1% default stops sooner than 0.002 and 0, having removed most of what they do",
            f"{len(m.faces)} -> {n[None]}, {n[0.002]}, {n[0.0]}")
    dev = float(np.abs(dist(runs[None][0])).max())
    _assert(dev <= 0.005, "every vertex within the tolerance of the sampled surface", f"{dev:.5f}")
    with mesh_simplify.stopping(0.002):
        inner = simplify(m.vertices, m.faces, 0.005, distance=dist)
        _assert(mesh_simplify.current_min_fraction() == 0.002, "stopping() sets the default")
    _assert(np.array_equal(inner[1], runs[0.002][1]) and mesh_simplify.current_min_fraction() == 0.01,
            "the same mesh as min_fraction=0.002, and the default back after the block")
    # Records: the value is kept, and a record without it (made before) rebuilds with 0.002.
    with mesh_simplify.stopping(0.002):
        MarchingCubes.export_sdf_to_stl(sc, str(TMP / "old.stl"), resolution=64, record=True, tolerance=0.005)
    MarchingCubes.export_sdf_to_stl(sc, str(TMP / "new.stl"), resolution=64, record=True, tolerance=0.005)
    rec = json.loads((TMP / "old.stl.build.json").read_text())
    _assert(rec["export"]["simplify_min_fraction"] == 0.002, "the record keeps where it stopped")
    del rec["export"]["simplify_min_fraction"]
    _assert(br.rebuild(rec).ok and br.rebuild(TMP / "new.stl.build.json").ok,
            "an older record without it rebuilds with 0.002; a new one with its own",
            f"{(TMP / 'old.stl').stat().st_size} vs {(TMP / 'new.stl').stat().st_size} bytes")


def test_rounds():
    print("\nX10  simplify: collapses of one round stand apart; area against a finer mesh")
    sc = Scene(headless=True, objects=[_lattice_part()])
    origin, step, shape = mc._sampling_grid(sc, 96)
    grid = mc.scene_sampling.sample_grid(sc, origin, step, shape, rendered=True)
    m = mc._to_mesh(grid, origin, step)
    h = float(step[0])
    dist = mc._trilinear(grid, origin, h)
    v, f, kept = simplify(m.vertices, m.faces, 0.25 * h, distance=dist, max_rounds=1)
    gone = np.ones(len(m.vertices), bool)
    gone[kept] = False
    e = np.concatenate([m.faces[:, [0, 1]], m.faces[:, [1, 2]], m.faces[:, [2, 0]]])
    one = trimesh.Trimesh(v, f, process=False)
    _assert(gone.sum() > 0.05 * len(gone) and not (gone[e[:, 0]] & gone[e[:, 1]]).any(),
            "one round removes over 5% of the vertices, no two of them neighbours",
            f"{int(gone.sum())} of {len(gone)}")
    _assert(one.is_watertight and one.euler_number == m.euler_number, "watertight, genus kept after one round")
    # The tolerance bounds distance, not area. Against a mesh at half the spacing
    # (which measures the wall better than the mesh being simplified does):
    fine = MarchingCubes.mesh_scene(sc, 192)
    for frac, limit in ((0.25, 0.02), (0.5, 0.06)):
        s = mc._simplified(m, frac * h, grid, origin, h)
        dev = float(np.abs(dist(np.asarray(s.vertices))).max())
        _assert(abs(s.area - fine.area) <= limit * fine.area and abs(s.volume - fine.volume) <= 0.02 * fine.volume
                and dev <= frac * h * (1 + 1e-9),
                f"tolerance {frac} of a cell: area within {limit:.0%} of the finer mesh's, volume within 2%, "
                f"vertices within the tolerance of the grid's surface",
                f"area {s.area / fine.area - 1:+.2%} (unsimplified {m.area / fine.area - 1:+.2%}), "
                f"volume {s.volume / fine.volume - 1:+.2%}, {len(m.faces)} -> {len(s.faces)}")


def _mesh_warnings(obj, voxel):
    import logging
    seen = []

    class Keep(logging.Handler):
        def emit(self, record):
            seen.append(record.getMessage())

    handler = Keep(level=logging.WARNING)
    logger = logging.getLogger("fluidform")
    logger.addHandler(handler)
    try:
        MarchingCubes.mesh_scene(Scene(headless=True, objects=[obj]), voxel=voxel)
    finally:
        logger.removeHandler(handler)
    return [w for w in seen if "samples across" in w]


def test_thin_walls():
    print("\nX11  A wall under 1.5 samples across is reported")
    h = 0.5
    plate = lambda t: Box(center=(0.1, 0.07, 0.13), bounds=(8, 0.5 * t, 8))        # noqa: E731
    w = _mesh_warnings(plate(1.2 * h), h)
    _assert(len(w) == 1 and "voxel=0.25" in w[0], "a plate 1.2 samples thick: one warning, naming a finer spacing",
            w[0][:110] if w else "no warning")
    _assert(not _mesh_warnings(plate(2.5 * h), h), "a plate 2.5 samples thick: none")
    _assert(not _mesh_warnings(Sphere(center=(0, 0, 0), radius=5), h), "a sphere: none")
    _assert(not _mesh_warnings(_lattice_part(), 0.1), "the gyroid part at 0.1 mm: none")
    tilted = plate(1.2 * h)
    tilted.orientation = (0.15, 0.0, 0.2, 0.968)
    _assert(len(_mesh_warnings(tilted, h)) == 1, "the thin plate turned off the axes: still reported")
    g = np.full((6, 6, 6), 1.0, np.float32)
    g[:, 2, :] = -0.2                                # one sample thick: 2 * 0.2 / 1.2 of a sample across
    g2 = np.full((6, 6, 6), 1.0, np.float32)
    g2[:, 1:5, :] = -1.0
    _assert(mc._thin_crossings(g) == (72, 72) and mc._thin_crossings(g2) == (0, 72),
            "counts: every crossing of a thin sheet, none of a thick one",
            f"{mc._thin_crossings(g)}, {mc._thin_crossings(g2)}")


if __name__ == "__main__":
    for t in (test_sphere, test_box_gyroid, test_blocks, test_voxel, test_3mf, test_analytic, test_mixed,
              test_records, test_stopping, test_rounds, test_thin_walls):
        t()
    print()
    if _failures:
        print(f"{len(_failures)} failure(s)")
        sys.exit(1)
    print("all passed")
