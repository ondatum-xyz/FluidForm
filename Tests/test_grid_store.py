"""
Tests/test_grid_store.py
========================
`grid_store.GridStore`: the scene's baked grid on the CPU, and the WGSL
renderer's grid sampler (Docs/plans/baked_grid_wgsl.md, step 1).

  S1  the array is zeros before the first bake; a bake (set) replaces it
  S2  every set counts a version; a wrong shape is refused
  S3  Scene edits (offset, shell, a boolean) go through the store (sdf_grid is
      its array) and each counts a version
  S4  the WGSL sampler matches Scene.sample_sdf_grid's NumPy twin
      (scene_sampling.grid_values) inside, exactly on the faces (the box is
      closed; at the far faces the neighbour past the last index, 100, has
      weight 0), in the last cell and outside the box; and the scene's NumPy
      lookup (scene_sampling._grid_values) on a shelled scene's 256^3 grid
  S5  the wgpu buffer is uploaded again only after a change

Run standalone:
    python Tests/test_grid_store.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fluidform.grid_store import GridStore
from fluidform.ir import wgsl_run
from fluidform.scene_sampling import grid_values

_results = []


def check(name, ok, detail=""):
    _results.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


N = 32
LO, HI = np.array([-1.0, -0.5, -2.0]), np.array([1.5, 1.0, 0.5])


def sphere_grid():
    axes = [np.linspace(LO[a], HI[a], N) for a in range(3)]
    x, y, z = np.meshgrid(*axes, indexing="ij")
    return (np.sqrt((x - 0.2) ** 2 + (y - 0.1) ** 2 + (z + 0.6) ** 2) - 0.6).astype(np.float32)


def test_store():
    print("S1-S2 the store")
    store = GridStore((N, N, N))
    check("zeros before the first bake", store.version == 0 and store.array.shape == (N, N, N)
          and not store.array.any() and store.array.dtype == np.float32)
    g = sphere_grid()
    store.set(g)                             # a bake
    check("a bake counts a version", store.version == 1)
    check("the array is the baked grid", np.array_equal(store.array, g))
    store.set(g + 0.25)
    check("an edit counts a version", store.version == 2)
    check("an edit replaces the array", np.array_equal(store.array, g + 0.25))
    try:
        store.set(np.zeros((N, N, N - 1)))
        check("a wrong shape is refused", False)
    except ValueError:
        check("a wrong shape is refused", True)


def test_scene():
    print("S3 Scene edits go through the store")
    from fluidform.primitives import Box, Sphere
    from fluidform.scene_renderer import Scene
    V = lambda *a: [float(x) for x in a]
    sc = Scene(headless=True, objects=[Box(center=V(0, 0, 0), bounds=V(1.0, 0.6, 0.8))])
    sc.sync_objects_to_gpu()
    other = Scene(headless=True, objects=[Sphere(center=V(0.8, 0.3, 0.0), radius=0.5)])
    other.sync_objects_to_gpu()
    v0 = sc.grid_store.version
    sc.offset(0.1)
    check("sdf_grid is the store's array", sc.sdf_grid is sc.grid_store.array)
    check("offset counted a bake and an edit", sc.grid_store.version >= v0 + 2, f"{v0} -> {sc.grid_store.version}")
    v1, g1 = sc.grid_store.version, sc.sdf_grid.copy()
    sc.shell(0.2)
    check("shell counted an edit and changed the grid", sc.grid_store.version > v1 and not np.array_equal(sc.sdf_grid, g1))
    v2, g2 = sc.grid_store.version, sc.sdf_grid.copy()
    sc.bool_subtract(other)
    check("bool_subtract counted an edit and changed the grid",
          sc.grid_store.version > v2 and not np.array_equal(sc.sdf_grid, g2))
    check("bool_subtract read the other scene's baked store", other.grid_store.version >= 1 and other.sdf_grid.any())


def _sample_points(rng):
    size = HI - LO
    inside = LO + rng.random((4000, 3)) * size
    faces = LO + rng.random((600, 3)) * size
    for a in range(3):                       # exactly on each face (representable values)
        faces[a * 100:(a * 100 + 50), a] = LO[a]
        faces[a * 100 + 50:(a + 1) * 100, a] = HI[a]
    last = HI - rng.random((300, 3)) * (size / (N - 1)) * 0.5   # the last cell: neighbours past it
    outside = LO - 0.5 * size + rng.random((1500, 3)) * 2.0 * size
    return np.concatenate([inside, faces, last, outside]).astype(np.float32)


def test_wgsl_sampler():
    print("S4-S5 the WGSL grid sampler")
    if not wgsl_run.available():
        print("  [SKIP] wgpu not available")
        return
    store = GridStore((N, N, N))
    store.set(sphere_grid())
    pts = _sample_points(np.random.default_rng(3))
    lo32, hi32 = LO.astype(np.float32), HI.astype(np.float32)
    want = grid_values(store.array, lo32, hi32, pts)
    got = store.sample_wgsl(pts, lo32, hi32)
    err = np.abs(got - want)
    inside = np.all((pts >= lo32) & (pts <= hi32), axis=1)
    check("inside the box, to 1e-5", float(err[inside].max()) < 1e-5, f"max {err[inside].max():.2e}")
    check("outside the box, to 1e-5", float(err[~inside].max()) < 1e-5, f"max {err[~inside].max():.2e}")
    on_face = slice(4000, 4300)
    check("exactly on the faces: inside the closed box, to 1e-5",
          bool(inside[on_face].all()) and float(err[on_face].max()) < 1e-5 and float(np.abs(got[on_face]).max()) < 10.0)
    from fluidform.primitives import Box
    from fluidform.scene_renderer import Scene
    V = lambda *a: [float(x) for x in a]
    sc = Scene(headless=True, objects=[Box(center=V(0, 0, 0), bounds=V(1.0, 0.6, 0.8))])
    sc.sync_objects_to_gpu()
    sc.shell(0.2)
    g_lo, g_hi = np.asarray(sc.grid_bounds_min, np.float32), np.asarray(sc.grid_bounds_max, np.float32)
    rng = np.random.default_rng(5)
    q = (g_lo - 0.3 + rng.random((20000, 3)) * (g_hi - g_lo + 0.6)).astype(np.float32)
    from fluidform.scene_sampling import _grid_values
    ref = _grid_values(sc, q)
    wg = sc.grid_store.sample_wgsl(q, g_lo, g_hi, np.asarray(sc.grid_size, np.float32))
    e = float(np.abs(wg - ref).max())
    check("the NumPy grid lookup on a shelled 256^3 grid, to 1e-5", e < 1e-5, f"max {e:.2e}")
    buf = store.buffer()
    check("the buffer is reused while the grid is unchanged", store.buffer() is buf)
    store.set(store.array - 0.5)
    check("an edit reaches the GPU",
          float(np.abs(store.sample_wgsl(pts[:64], lo32, hi32) - (got[:64] - 0.5)).max()) < 1e-5)


if __name__ == "__main__":
    test_store()
    test_scene()
    test_wgsl_sampler()
    failed = _results.count(False)
    print(f"\n{len(_results) - failed}/{len(_results)} checks passed")
    sys.exit(1 if failed else 0)
