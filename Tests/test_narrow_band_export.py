#!/usr/bin/env python3
"""
test_narrow_band_export.py: narrow-band export sampling gives the uniform grid's mesh.

``scene_sampling.sample_grid_narrow`` reads the field once per brick of
``BRICK`` cells and samples only the bricks the surface can reach; the
exporters use it by default (``marching_cubes.NARROW_BAND``). Every cell
marching cubes can cut must hold exactly the uniform grid's values, so the
mesh, vertices and faces, must be the same.

  N1  NumPy: every cut cell's eight corners equal the uniform grid's, the
      mesh is the same, and most of the grid was skipped (scattered spheres
      and boxes, smooth-unioned, with a smooth subtraction, on a 91 x 85 x 78
      grid: not a multiple of the brick, so the clipped edge bricks count)
  N2  On the GPU the whole grid is sampled, exactly as sample_grid samples it
      (sampling there is cheap; the narrow band is for the NumPy path)
  N3  Exports on NumPy: STL (one piece, in blocks, simplified to a tolerance)
      and 3MF write the same bytes with the narrow band on and off, and the
      narrow band skipped most of the grid
  N4  No proven Lipschitz bound (an ellipsoid), a small grid, grid edits:
      every node is sampled, exactly as sample_grid samples it

Usage
-----
    python Tests/test_narrow_band_export.py
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np

from fluidform import marching_cubes as mc
from fluidform import scene_sampling
from fluidform.geometry_object import Material
from fluidform.marching_cubes import MarchingCubes
from fluidform.primitives import Box, Ellipsoid, Sphere, Torus
from fluidform.scene_renderer import Scene
from Tests._checks import check, finish

SHAPE = (91, 85, 78)


def _blobs():
    """Scattered spheres and boxes, smooth-unioned, with a smooth-subtracted sphere."""
    rng = np.random.default_rng(1)
    c = rng.uniform(-25, 25, (30, 3))
    r = rng.uniform(0.6, 3.0, 30)
    shape = Sphere(center=list(c[0]), radius=float(r[0]))
    for i in range(1, 30):
        part = (Sphere(center=list(c[i]), radius=float(r[i])) if i % 2
                else Box(center=list(c[i]), bounds=[r[i], 0.6 * r[i], 1.4 * r[i]]))
        shape = shape.union(part, 1.0)
    return shape.subtraction(Sphere(center=list(c[3]), radius=1.2 * float(r[3])), 1.5)


def _scene(objects=None):
    if objects is None:
        torus = Torus(center=[0.0, 38.0, 0.0], tx=8.0, ty=2.0)
        torus.material = Material(color=[0.2, 0.4, 0.9])
        objects = [_blobs(), torus]
    return Scene(name="narrow_band", objects=objects, res=(32, 32), headless=True, build_volume=None, sdf_cache=False)


def _grid(scene):
    origin, step, _ = mc._sampling_grid(scene, max(SHAPE))
    return origin, step, SHAPE


def _cut_corners_equal(uniform, narrow):
    """Whether every cell with a sign change in ``uniform`` has its eight corners equal in ``narrow``."""
    inside = uniform < 0
    lo = np.ones(tuple(n - 1 for n in uniform.shape), bool)
    hi = np.zeros_like(lo)
    corners = [(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)]
    nx, ny, nz = lo.shape
    for i, j, k in corners:
        c = inside[i:i + nx, j:j + ny, k:k + nz]
        lo &= c
        hi |= c
    cut = hi & ~lo
    same = uniform == narrow
    ok = np.ones_like(cut)
    for i, j, k in corners:
        ok &= same[i:i + nx, j:j + ny, k:k + nz]
    return bool(np.all(ok[cut])), int(cut.sum())


def _same_mesh(a, b):
    return (a is None and b is None) or (a is not None and b is not None and np.array_equal(a.vertices, b.vertices)
                                         and np.array_equal(a.faces, b.faces))


def _compare(backend):
    scene = _scene()
    origin, step, shape = _grid(scene)
    uniform = scene_sampling.sample_grid(scene, origin, step, shape, backend, rendered=True)
    stats = {}
    narrow = scene_sampling.sample_grid_narrow(scene, origin, step, shape, backend, rendered=True, stats=stats)
    ok, n_cut = _cut_corners_equal(uniform, narrow)
    check(f"{backend}: every cut cell's corners are the uniform grid's", ok and n_cut > 1000, f"{n_cut} cut cells")
    check(f"{backend}: same signs everywhere", np.array_equal(uniform < 0, narrow < 0))
    fraction = stats["sampled"] / stats["total"]
    check(f"{backend}: most of the grid was skipped", fraction < 0.4, f"sampled {100 * fraction:.1f}%")
    mu, mn = mc._to_mesh(uniform, origin, step), mc._to_mesh(narrow, origin, step)
    check(f"{backend}: same mesh (vertices and faces)", _same_mesh(mu, mn), f"{len(mu.faces)} faces")


def test_numpy():
    _compare("numpy")


def test_gpu():
    from fluidform.ir import wgsl_run
    try:
        have_wgsl = wgsl_run.available()
    except Exception:
        have_wgsl = False
    if not have_wgsl:
        print("  [SKIP] no wgpu adapter")
        return
    scene = _scene()
    origin, step, shape = _grid(scene)
    stats = {}
    narrow = scene_sampling.sample_grid_narrow(scene, origin, step, shape, "wgsl", rendered=True, stats=stats)
    uniform = scene_sampling.sample_grid(scene, origin, step, shape, "wgsl", rendered=True)
    check("GPU: every node sampled, as sample_grid", stats["sampled"] == stats["total"]
          and np.array_equal(narrow, uniform))


_counts = [0, 0]


def _export_bytes(scene, narrow, write):
    """The file ``write(scene, folder)`` writes, sampled on NumPy, with the narrow band on or off."""
    keep = mc.NARROW_BAND, scene_sampling._WGSL_MIN_SAMPLES, scene_sampling.sample_grid_narrow
    real = scene_sampling.sample_grid_narrow

    def counted(*a, stats=None, **k):
        out = real(*a, stats=stats, **k)
        _counts[0] += stats["sampled"]
        _counts[1] += stats["total"]
        return out

    mc.NARROW_BAND = narrow
    scene_sampling._WGSL_MIN_SAMPLES = 1 << 62       # NumPy, wherever there's an adapter
    scene_sampling.sample_grid_narrow = counted
    try:
        with tempfile.TemporaryDirectory() as tmp:
            path = write(scene, tmp)
            with open(path, "rb") as fp:
                return fp.read()
    finally:
        mc.NARROW_BAND, scene_sampling._WGSL_MIN_SAMPLES, scene_sampling.sample_grid_narrow = keep


def test_exports():
    scene = _scene()
    res = max(SHAPE)
    cases = {
        "STL": lambda s, d: MarchingCubes.export_sdf_to_stl(s, os.path.join(d, "a.stl"), resolution=res) and
        os.path.join(d, "a.stl"),
        "STL simplified (tolerance 0.3)": lambda s, d: MarchingCubes.export_sdf_to_stl(
            s, os.path.join(d, "a.stl"), resolution=res, tolerance=0.3) and os.path.join(d, "a.stl"),
        "3MF (two materials)": lambda s, d: MarchingCubes.export_3mf(s, os.path.join(d, "a.3mf"), resolution=res),
    }
    for name, write in cases.items():
        _counts[:] = [0, 0]
        a, b = _export_bytes(scene, True, write), _export_bytes(scene, False, write)
        check(f"{name}: same bytes with the narrow band", a == b and len(a) > 1000, f"{len(a)} bytes")
        check(f"{name}: the narrow band skipped most of the grid", 0 < _counts[0] < 0.4 * _counts[1],
              f"sampled {_counts[0]:,} of {_counts[1]:,}")
    # In blocks: a grid over SINGLE_MAX cells is meshed in blocks of BLOCK (here 40, so
    # clipped blocks too), each sampled narrow (small grids too, here).
    keep = mc.SINGLE_MAX, mc.BLOCK, scene_sampling._NARROW_MIN_SAMPLES
    mc.SINGLE_MAX, mc.BLOCK, scene_sampling._NARROW_MIN_SAMPLES = 64, 40, 1000
    try:
        for name in ("STL", "STL simplified (tolerance 0.3)"):
            write = cases[name]
            _counts[:] = [0, 0]
            a, b = _export_bytes(scene, True, write), _export_bytes(scene, False, write)
            check(f"{name} in blocks: same bytes with the narrow band", a == b and len(a) > 1000, f"{len(a)} bytes")
            check(f"{name} in blocks: the narrow band skipped most of the blocks' nodes",
                  0 < _counts[0] < 0.5 * _counts[1], f"sampled {_counts[0]:,} of {_counts[1]:,}")
    finally:
        mc.SINGLE_MAX, mc.BLOCK, scene_sampling._NARROW_MIN_SAMPLES = keep


def test_fallbacks():
    # No proven Lipschitz bound: an ellipsoid.
    scene = _scene([Ellipsoid(center=[0.0, 0.0, 0.0], radii=[20.0, 10.0, 6.0])])
    origin, step, shape = _grid(scene)
    stats = {}
    narrow = scene_sampling.sample_grid_narrow(scene, origin, step, shape, "numpy", rendered=True, stats=stats)
    uniform = scene_sampling.sample_grid(scene, origin, step, shape, "numpy", rendered=True)
    check("no Lipschitz bound: every node sampled, as sample_grid", stats["sampled"] == stats["total"]
          and np.array_equal(narrow, uniform))
    # A small grid.
    scene = _scene()
    origin, step, _ = mc._sampling_grid(scene, 40)
    stats = {}
    narrow = scene_sampling.sample_grid_narrow(scene, origin, step, (40, 37, 33), "numpy", rendered=True, stats=stats)
    check("small grid: every node sampled, as sample_grid", stats["sampled"] == stats["total"] and np.array_equal(
        narrow, scene_sampling.sample_grid(scene, origin, step, (40, 37, 33), "numpy", rendered=True)))
    # Grid edits: the exporters sample every node.
    scene = _scene()
    scene.offset(0.5)
    calls = []
    real = scene_sampling.sample_grid_narrow
    scene_sampling.sample_grid_narrow = lambda *a, **k: calls.append(1) or real(*a, **k)
    try:
        MarchingCubes.mesh_scene(scene, resolution=64)
    finally:
        scene_sampling.sample_grid_narrow = real
    check("grid edits: the exporters sample every node", scene.has_grid_edits and not calls)


if __name__ == "__main__":
    test_numpy()
    test_gpu()
    test_exports()
    test_fallbacks()
    sys.exit(finish())
