#!/usr/bin/env python3
"""
test_issue202_step_merge.py — Issue #202 regression: tessellated STEP
merges coplanar marching-cubes triangles into polygon faces.

Background
----------
Since #175, export_step writes CSG parts, lattices and grid edits as B-rep
solids with one planar face per marching-cubes triangle: a shelled 10 mm
cube at resolution 128 was 262k faces and ~200 MB, and OpenCascade reads
about 3 ms per face. Marching cubes leaves flat regions exactly coplanar (to
float32 rounding), so write_mesh_step now writes each flat region as one
polygon face: one outer loop and its holes, every vertex within 1e-6 of the
part's size of one plane. Anything else stays triangles.

Checks
------
1  A box mesh (12 triangles) becomes 6 quad faces
2  A flat grid with one vertex lifted off the plane: the triangles round it
   stay triangles, the rest is one face whose hole is where they were
3  A boundary that passes a vertex twice (a pinch) falls back to triangles
4  Coplanar but not edge-connected regions are separate faces
5  Shelled cube and a box with a through-hole: far fewer faces, a smaller
   file; with OpenCascade (OCP) the files read back as valid closed solids
   (the shell with its void) whose volume matches the mesh

Usage
-----
    python Tests/test_issue202_step_merge.py
"""

import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np

from fluidform.step_writer import _coplanar_faces, write_mesh_step

PASS = "\033[32mPASS\033[0m"
FAIL = "\033[31mFAIL\033[0m"
SKIP = "\033[33mSKIP\033[0m"

_failures: list[str] = []
RES = 20

try:
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPControl import STEPControl_Reader
    from OCP.TopAbs import TopAbs_FACE, TopAbs_SHELL, TopAbs_SOLID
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


def _grid(n, lift=None):
    """A flat n x n square grid in z = 0, two triangles a square (CCW about +z)."""
    xs, ys = np.meshgrid(np.arange(n + 1, dtype=float), np.arange(n + 1, dtype=float), indexing="ij")
    verts = np.stack([xs.ravel(), ys.ravel(), np.zeros(xs.size)], 1)
    idx = lambda i, j: i * (n + 1) + j
    tris = []
    for i in range(n):
        for j in range(n):
            a, b, c, d = idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1)
            tris += [(a, b, c), (a, c, d)]
    if lift is not None:
        verts[idx(*lift[0]), 2] = lift[1]
    return verts, np.asarray(tris, np.int64), idx


def test_box():
    print("1  box mesh")
    import trimesh
    box = trimesh.creation.box((2.0, 3.0, 4.0))
    faces, singles = _coplanar_faces(np.asarray(box.vertices, float), np.asarray(box.faces, np.int64))
    _assert(len(faces) == 6 and len(singles) == 0, f"12 triangles -> {len(faces)} faces, {len(singles)} triangles")
    _assert(all(len(lp) == 1 and len(lp[0]) == 4 for _, _, lp in faces), "each face one 4-vertex loop")
    ok = all(abs(abs(n).max() - 1.0) < 1e-12 for n, _, _ in faces)
    _assert(ok, "each face's normal is an axis")


def test_hole():
    print("2  a lifted vertex leaves a hole")
    verts, tris, idx = _grid(6, lift=((3, 3), 1e-4))   # scale 6: tolerance 6e-6, lifted 1e-4
    faces, singles = _coplanar_faces(verts, tris)
    touching = np.nonzero((tris == idx(3, 3)).any(axis=1))[0]
    _assert(len(faces) == 1, f"one face ({len(faces)})")
    _assert(sorted(singles.tolist()) == sorted(touching.tolist()),
            f"the {len(touching)} triangles at the lifted vertex stay triangles ({len(singles)})")
    if faces:
        n, c, loops = faces[0]
        _assert(len(loops) == 2 and len(loops[0]) == 24 and len(loops[1]) == 6,
                "outer loop of 24 boundary vertices, a 6-vertex hole",
                f"{[len(lp) for lp in loops]}")
        _assert(n[2] > 0.999999, "normal +z (the triangles' side)")
        # outer anticlockwise about n, the hole clockwise
        def area(lp):
            q = verts[lp][:, :2]
            return 0.5 * float(np.dot(q[:, 0], np.roll(q[:, 1], -1)) - np.dot(np.roll(q[:, 0], -1), q[:, 1]))
        _assert(area(loops[0]) > 0 > area(loops[1]), "outer loop anticlockwise, hole clockwise")
    flat, ftris, _ = _grid(6)
    f2, s2 = _coplanar_faces(flat, ftris)
    _assert(len(f2) == 1 and len(s2) == 0 and len(f2[0][2]) == 1, "the flat grid is one face, one loop")


def test_pinch():
    print("3  pinch vertex")
    # 3 x 3 squares less the centre and the top-right corner: the hole meets
    # the outside at one vertex, which the boundary passes twice
    verts, tris, _ = _grid(3)
    keep = [k for k in range(len(tris)) if k // 2 not in (1 * 3 + 1, 2 * 3 + 2)]
    faces, singles = _coplanar_faces(verts, tris[keep])
    _assert(len(faces) == 0 and len(singles) == len(keep), f"falls back to triangles ({len(faces)} faces)")


def test_disjoint():
    print("4  coplanar, not connected")
    verts, tris, _ = _grid(4)
    keep = [k for k in range(len(tris)) if (k // 2) // 4 != 2]   # drop row i = 2: two strips
    faces, singles = _coplanar_faces(verts, tris[keep])
    _assert(len(faces) == 2 and len(singles) == 0, f"two faces ({len(faces)}, {len(singles)} triangles)")


def _occ(path):
    r = STEPControl_Reader()
    if r.ReadFile(path) != IFSelect_RetDone:
        return 0, 0, 0, False, 0.0
    r.TransferRoots()
    shape = r.OneShape()

    def count(kind):
        ex, k = TopExp_Explorer(shape, kind), 0
        while ex.More():
            k += 1
            ex.Next()
        return k

    g = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, g)
    return count(TopAbs_SOLID), count(TopAbs_SHELL), count(TopAbs_FACE), BRepCheck_Analyzer(shape).IsValid(), g.Mass()


def _meshes():
    from fluidform.marching_cubes import MarchingCubes
    from fluidform.primitives import Box
    from fluidform.scene_renderer import Scene
    from fluidform.vec import as_vec
    cube = lambda: Box(center=as_vec([0.0, 0.0, 0.0]), bounds=as_vec([5.0, 5.0, 5.0]))
    s = Scene(headless=True, res=(32, 32), objects=[cube()])
    s.sync_objects_to_gpu()
    s.shell(1.0)
    shell = MarchingCubes.mesh_scene(s, RES)
    holed = cube().subtraction(Box(center=as_vec([0.0, 0.0, 0.0]), bounds=as_vec([2.0, 2.0, 8.0])), k=0.0)
    s = Scene(headless=True, res=(32, 32), objects=[holed])
    s.sync_objects_to_gpu()
    return {"shelled cube": (shell, 2), "box with a through-hole": (MarchingCubes.mesh_scene(s, RES), 1)}


def test_parts():
    print("5  parts, written and read back")
    d = tempfile.mkdtemp()
    for name, (mesh, shells) in _meshes().items():
        out = {}
        for merge in (False, True):
            path = os.path.join(d, f"{name.replace(' ', '_')}_{int(merge)}.step")
            _assert(write_mesh_step(mesh, path, merge_coplanar=merge), f"{name}: written (merge={merge})")
            out[merge] = (path, open(path).read().count("ADVANCED_FACE"), os.path.getsize(path))
        (_, f0, b0), (p1, f1, b1) = out[False], out[True]
        _assert(f1 * 5 < f0 and b1 < b0, f"{name}: {f0} -> {f1} faces, {b0 / 1e6:.2f} -> {b1 / 1e6:.2f} MB")
        if name == "box with a through-hole":
            _assert("FACE_BOUND" in open(p1).read().replace("FACE_OUTER_BOUND", ""),
                    f"{name}: a face with a hole (FACE_BOUND)")
        if not HAVE_OCP:
            print(f"  {SKIP}  OpenCascade read-back (OCP not installed)")
            continue
        solids, nsh, nf, valid, vol = _occ(p1)
        _assert(solids == 1 and nsh == shells and valid and nf == f1,
                f"{name}: OpenCascade reads one valid solid, {shells} shell(s), {f1} faces",
                f"solids {solids}, shells {nsh}, faces {nf}, valid {valid}")
        _assert(abs(vol - mesh.volume) / mesh.volume < 1e-6, f"{name}: volume matches the mesh",
                f"{vol:.4f} vs {mesh.volume:.4f}")


def main() -> int:
    test_box()
    test_hole()
    test_pinch()
    test_disjoint()
    test_parts()
    if _failures:
        print(f"\n{len(_failures)} failure(s)")
        return 1
    print("\nall passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
