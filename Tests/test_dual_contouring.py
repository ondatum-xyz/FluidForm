#!/usr/bin/env python3
"""
test_dual_contouring.py — method="dual_contouring" meshing
==========================================================
D1  A rotated box: its true edges lie on the mesh (marching cubes cuts them
    off by about a third of a cell), exact volume
D2  A drilled plate and a gyroid block: watertight, same genus as marching
    cubes, nearer the surface
D3  Random fields: every mesh edge has exactly two triangles (four without
    splitting shared edges), wound consistently, volume positive
D4  Blocks weld to the one-piece mesh, watertight
D5  tolerance= keeps the sharp edges while thinning the flats
D6  Multi-material and grid-edited scenes, build record rebuild, bad method
D7  Marching cubes stays the default, and records without a method are unchanged
D8  STEP: tessellated and mixed, build record rebuild
D9  A shared SampledDomain gives the same mesh without sampling the grid again

Run:
    python Tests/run_tests.py dual_contouring
    python Tests/test_dual_contouring.py
"""

import os
import sys
import tempfile
import warnings
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
import trimesh  # noqa: E402

from fluidform import Box, Cylinder, Gyroid, MarchingCubes, SampledDomain, Scene, Sphere  # noqa: E402
from fluidform import build_record as br  # noqa: E402
from fluidform import dual_contouring as dc  # noqa: E402
from fluidform import marching_cubes as mc  # noqa: E402
from fluidform.threemf import read_3mf  # noqa: E402

DC = "dual_contouring"
_failures = []
TMP = Path(tempfile.mkdtemp(prefix="dual_contouring_"))
warnings.simplefilter("ignore", RuntimeWarning)


def _assert(cond, label, detail=""):
    if not cond:
        _failures.append(label)
    print(f"  {'PASS' if cond else 'FAIL'}  {label}" + (f"  ({detail})" if detail else ""))


def _scene(*objects):
    return Scene(headless=True, objects=list(objects))


Q = np.array([0.2, 0.35, 0.1, 0.9]) / np.linalg.norm([0.2, 0.35, 0.1, 0.9])
HALF = np.array([8.0, 6.0, 5.0])


def _rotated_box():
    return Box(center=(0, 0, 0), bounds=tuple(HALF), orientation=tuple(Q))


def _edge_points(box):
    """Points on the rotated box's 12 edges, checked against its own SDF."""
    x, y, z, w = Q
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    out = []
    for a in range(3):
        for i in (-1, 1):
            for j in (-1, 1):
                p = np.empty((21, 3))
                p[:, a] = np.linspace(-1, 1, 21) * HALF[a]
                p[:, (a + 1) % 3], p[:, (a + 2) % 3] = i * HALF[(a + 1) % 3], j * HALF[(a + 2) % 3]
                out.append(p)
    p = np.einsum("ij,nj->ni", R, np.concatenate(out))
    if np.abs(box.evaluate(p)).max() > 1e-5:
        p = np.einsum("ji,nj->ni", R, np.concatenate(out))
    assert np.abs(box.evaluate(p)).max() < 1e-5
    return p


def _gap(mesh, pts):
    return np.concatenate([trimesh.proximity.closest_point_naive(mesh, pts[i:i + 21])[1]
                           for i in range(0, len(pts), 21)])


def _off(mesh, scene, n=40000):
    pts, _ = trimesh.sample.sample_surface(mesh, n, seed=1)
    return np.abs(mc._scene_fields(scene)[0](pts))


def test_box():
    print("\nD1  a rotated box")
    box = _rotated_box()
    sc, edge = _scene(box), _edge_points(box)
    cell = float(mc._sampling_grid(sc, 48)[1][0])
    old = _gap(MarchingCubes.mesh_scene(sc, 48), edge) / cell
    m = MarchingCubes.mesh_scene(sc, 48, method=DC)
    new = _gap(m, edge) / cell
    exact = 8 * HALF.prod()
    _assert(old.mean() > 0.2, "marching cubes cuts the edges off", f"mean {old.mean():.3f}, max {old.max():.3f} cell")
    _assert(new.mean() < 0.01 and new.max() < 0.1, "dual contouring keeps them",
            f"mean {new.mean():.4f}, max {new.max():.4f} cell")
    _assert(m.is_watertight and m.euler_number == 2, "watertight box")
    n = dc._normals(mc._scene_fields(sc)[0], m.triangles_center, 0.01 * cell)
    folded = m.area_faces[np.einsum("ij,ij->i", m.face_normals, n) < -0.1].sum() / m.area
    _assert(folded < 1e-4, "next to nothing folded over", f"{100 * folded:.5f}% of the area")
    _assert(abs(m.volume / exact - 1) < 1e-4, "exact volume", f"{m.volume:.3f} of {exact:.0f}")


def test_parts():
    print("\nD2  a drilled plate and a gyroid block")
    plate = lambda: Box(center=(0, 0, 0), bounds=(20, 5, 15)).subtraction(  # noqa: E731
        Cylinder(center=(3, 0, 2), radius=6, height=30), k=0)
    block = lambda: Box(center=(0, 0, 0), bounds=(5, 5, 5)).intersection(  # noqa: E731
        Gyroid(period=5, thickness=0.6), k=0)
    for name, part in (("plate", plate()), ("gyroid", block())):
        sc = _scene(part)
        a, b = MarchingCubes.mesh_scene(sc, 64), MarchingCubes.mesh_scene(sc, 64, method=DC)
        _assert(b.is_watertight and b.is_winding_consistent and b.euler_number == a.euler_number,
                f"{name}: watertight, same genus", f"euler {b.euler_number}")
        da, db = _off(a, sc), _off(b, sc)
        _assert(db.mean() < 0.7 * da.mean() and db.max() < da.max(), f"{name}: nearer the surface",
                f"mean {da.mean():.5f} -> {db.mean():.5f}, max {da.max():.4f} -> {db.max():.4f} mm")


def _noise(seed, n=24):
    g = np.random.default_rng(seed).normal(size=(n, n, n)).astype(np.float32)
    g[[0, -1]] = g[:, [0, -1]] = g[:, :, [0, -1]] = 1.0      # closed inside the grid
    return g


def test_manifold():
    print("\nD3  random fields")

    def edge_uses(seed):
        g = _noise(seed)
        v, f, _ = dc.contour(g, np.zeros(3), 1.0, mc._trilinear(g, np.zeros(3), 1.0))
        e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
        _, uses = np.unique(np.sort(e, 1), axis=0, return_counts=True)
        _, directed = np.unique(e, axis=0, return_counts=True)
        return uses, directed, trimesh.Trimesh(v, f, process=False).volume

    runs = [edge_uses(s) for s in range(12)]
    _assert(all((u == 2).all() for u, _, _ in runs), "two triangles at every edge",
            f"{sum(len(u) for u, _, _ in runs)} edges")
    _assert(all((d == 1).all() for _, d, _ in runs), "wound consistently")
    _assert(all(vol > 0 for _, _, vol in runs), "wound outwards")
    keep = dc._shared_edges
    try:
        dc._shared_edges = lambda config, patch, cells, lookup: np.zeros((len(config), 3), bool)
        bad = sum(int((edge_uses(s)[0] != 2).sum()) for s in range(12))
    finally:
        dc._shared_edges = keep
    _assert(bad > 0, "splitting shared edges is what makes it so", f"{bad} bad edges without it")


def test_thin():
    print("\nD3b thin diagonal struts")
    # A strut 0.9 cells wide along a cell-face diagonal: crossed faces are ambiguous.
    q = np.array([0.0, 0.0, np.sin(np.pi / 8), np.cos(np.pi / 8)])
    sc = _scene(Box(center=(0, 0, 0), bounds=(10, 0.45, 0.9), orientation=tuple(q)))
    m = MarchingCubes.mesh_scene(sc, voxel=1.0, method=DC)
    whole = len(trimesh.graph.connected_components(m.face_adjacency, nodes=np.arange(len(m.faces))))
    _assert(whole == 1 and m.is_watertight, "a thin strut stays in one piece", f"{whole} pieces")


def test_blocks():
    print("\nD4  blocks")
    part = Box(center=(0, 5, 0), bounds=(5, 5, 5)).intersection(Gyroid(period=4, thickness=0.6), k=0)
    sc = _scene(part, Sphere(center=(14, 5, 0), radius=3))
    old = mc.SINGLE_MAX, mc.BLOCK
    try:
        whole = MarchingCubes.mesh_scene(sc, 150, method=DC)
        mc.SINGLE_MAX, mc.BLOCK = 64, 40
        blocks = MarchingCubes.mesh_scene(sc, 150, method=DC)
        simple = MarchingCubes.mesh_scene(sc, 150, method=DC, tolerance=0.01)
    finally:
        mc.SINGLE_MAX, mc.BLOCK = old
    _assert(len(blocks.faces) == len(whole.faces) and len(blocks.vertices) == len(whole.vertices),
            "same mesh size as one piece", f"{len(blocks.faces)} faces")
    _assert(blocks.is_watertight and abs(blocks.volume / whole.volume - 1) < 1e-5, "watertight, same volume")
    _assert(simple.is_watertight and len(simple.faces) * 2 < len(blocks.faces), "simplified blocks: watertight",
            f"{len(simple.faces)} faces")
    # Noise makes ambiguous faces at the seams too.
    g = np.pad(_noise(5, 40), 1, constant_values=1.0)
    st, zero, total = 1.0, np.zeros(3), np.array(g.shape) - 1
    v, f, _ = dc.contour(g, zero, st, mc._trilinear(g, zero, st))
    parts = []
    for i in range(0, 42, 14):
        for j in range(0, 42, 14):
            for k in range(0, 42, 14):
                own = np.array([i, j, k])
                lo, hi = np.maximum(own - 2, 0), np.minimum(own + 16, 42)
                sub = g[tuple(slice(a, b) for a, b in zip(lo, hi))]
                p = dc.contour(sub, zero, st, mc._trilinear(sub, lo * st, st), lo, (own, own + 14), total)
                if p is not None:
                    parts.append(p)
    w = trimesh.Trimesh(*dc.weld(parts), process=False)
    _assert(len(w.faces) == len(f) and len(w.vertices) == len(v) and w.is_watertight, "noise welds across seams")


def test_tolerance():
    print("\nD5  tolerance")
    box = _rotated_box()
    sc = _scene(box)
    m = MarchingCubes.mesh_scene(sc, 48, method=DC)
    s = MarchingCubes.mesh_scene(sc, 48, method=DC, tolerance=0.01)
    gap = _gap(s, _edge_points(box))
    _assert(s.is_watertight and len(s.faces) * 10 < len(m.faces), "10x+ fewer triangles, watertight",
            f"{len(m.faces)} -> {len(s.faces)}")
    _assert(gap.max() < 0.03, "edges still sharp", f"max {gap.max():.4f} mm")


def test_exports():
    print("\nD6  exports")
    sc = _scene(_rotated_box(), Sphere(center=(16, 0, 0), radius=3, color=(1, 0, 0), name="Ball"))
    path = TMP / "two.3mf"
    MarchingCubes.export_3mf(sc, str(path), resolution=48, method=DC, record=True)
    objects, _ = read_3mf(path)
    _assert(len(objects) == 2 and all(trimesh.Trimesh(o[1], o[2], process=False).is_watertight for o in objects),
            "3MF: an object per material, watertight")
    _assert(br.rebuild(str(path) + ".build.json").ok, "the build record rebuilds it")
    _assert(len(MarchingCubes.export_multi_material_stl(sc, str(TMP / "p"), resolution=48, method=DC)) == 2,
            "multi-material STL")
    sc = _scene(Box(center=(0, 0, 0), bounds=(5, 5, 5)))
    sc.offset(0.5)
    m = MarchingCubes.mesh_scene(sc, 48, method=DC)
    _assert(m is not None and m.is_watertight and m.extents.max() > 10.8, "grid edits are meshed",
            f"extent {m.extents.max():.2f}")
    try:
        MarchingCubes.mesh_scene(sc, 16, method="cubes")
        _assert(False, "an unknown method raises")
    except ValueError:
        _assert(True, "an unknown method raises")


def _step_faces(path):
    return Path(path).read_text().count("ADVANCED_FACE(")


def test_step():
    print("\nD8  STEP")
    # Off the axes, so marching cubes leaves slivers along every edge.
    part = _rotated_box().subtraction(Box(center=(0, 0, 0), bounds=(3, 3, 20), orientation=tuple(Q)), k=0)
    sc = _scene(part, Sphere(center=(16, 0, 0), radius=3))
    old, new, mixed = (str(TMP / n) for n in ("old.step", "new.step", "mixed.step"))
    ok = sc.export_step(old, 32, analytic=False) and sc.export_step(new, 32, analytic=False, method=DC, record=True)
    _assert(ok and _step_faces(new) > 0 and Path(old).read_bytes() != Path(new).read_bytes(),
            "tessellated STEP by dual contouring", f"{_step_faces(old)} -> {_step_faces(new)} faces")
    _assert(br.rebuild(new + ".build.json").ok, "its build record rebuilds it")
    ok = sc.export_step(mixed, 32, analytic="mixed", method=DC, tolerance=0.01)
    _assert(ok and "SPHERICAL_SURFACE" in Path(mixed).read_text(), "mixed: exact sphere beside the mesh",
            f"{_step_faces(mixed)} faces")
    try:
        sc.export_step(str(TMP / "x.step"), method="cubes")
        _assert(False, "an unknown method raises")
    except ValueError:
        _assert(not (TMP / "x.step").exists(), "an unknown method raises, nothing written")


def test_domain():
    print("\nD9  a shared SampledDomain")
    sc = _scene(_rotated_box())
    domain = SampledDomain(sc, resolution=48)
    MarchingCubes.mesh_scene(sc, domain=domain)
    taken = domain.samples_taken
    m = MarchingCubes.mesh_scene(sc, domain=domain, method=DC)
    ref = MarchingCubes.mesh_scene(sc, 48, method=DC)
    _assert(np.array_equal(m.vertices, ref.vertices) and np.array_equal(m.faces, ref.faces), "the mesh made without one")
    _assert(domain.samples_taken == taken, "the grid isn't sampled again")


def test_default():
    print("\nD7  the default")
    sc = _scene(_rotated_box())
    origin, step, shape = mc._sampling_grid(sc, 48)
    ref = mc._to_mesh(mc.scene_sampling.sample_grid(sc, origin, step, shape, rendered=True), origin, step)
    m = MarchingCubes.mesh_scene(sc, 48)
    _assert(np.array_equal(m.vertices, ref.vertices) and np.array_equal(m.faces, ref.faces), "marching cubes, unchanged")
    _assert(mc._mesh_settings(None, None) == {} and mc._mesh_settings(None, None, DC) == {"method": DC},
            "records name the method only when set")


if __name__ == "__main__":
    for t in (test_box, test_parts, test_manifold, test_thin, test_blocks, test_tolerance, test_exports, test_step, test_domain,
              test_default):
        t()
    print(f"\n{'FAILED: ' + ', '.join(_failures) if _failures else 'All passed'}")
    sys.exit(bool(_failures))
