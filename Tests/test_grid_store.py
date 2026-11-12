"""
Tests/test_grid_store.py
========================
`grid_store.GridStore`: the scene's baked grid on the CPU, and the WGSL
renderer's grid sampler (Docs/plans/baked_grid_wgsl.md, step 1).

  S1  a bake drops the CPU copy; it is read back from the field on demand
  S2  an edit writes through to the Taichi field, and counts a version
  S3  Scene edits (offset, shell, a boolean) leave the store and sdf_grid equal
  S4  the WGSL sampler matches Scene.sample_sdf_grid's NumPy twin
      (scene_sampling.grid_values) inside, exactly on the faces (the box is
      closed; at the far faces the neighbour past the last index, 100, has
      weight 0), in the last cell and outside the box; and Taichi's own
      sample_sdf_grid on a shelled scene's 256^3 grid
  S5  the wgpu buffer is uploaded again only after a change

Run standalone:
    python Tests/test_grid_store.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import taichi as ti

ti.init(arch=ti.cpu, offline_cache=False, log_level=ti.ERROR)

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
    field = ti.field(ti.f32, shape=(N, N, N))
    store = GridStore(field)
    g = sphere_grid()
    field.from_numpy(g)                      # a bake writes the field
    store.baked()
    check("a bake counts a version", store.version == 1)
    check("the array is read back from the field", np.array_equal(store.array, g))
    store.set(g + 0.25)
    check("an edit counts a version", store.version == 2)
    check("an edit writes through to the field", np.array_equal(field.to_numpy(), g + 0.25))
    try:
        store.set(np.zeros((N, N, N - 1)))
        check("a wrong shape is refused", False)
    except ValueError:
        check("a wrong shape is refused", True)


def test_scene():
    print("S3 Scene edits keep the store and sdf_grid equal")
    from fluidform.primitives import Box, Sphere
    from fluidform.scene_renderer import Scene
    V = lambda *a: ti.Vector([float(x) for x in a])
    sc = Scene(headless=True, objects=[Box(center=V(0, 0, 0), bounds=V(1.0, 0.6, 0.8))])
    sc.sync_objects_to_gpu()
    other = Scene(headless=True, objects=[Sphere(center=V(0.8, 0.3, 0.0), radius=0.5)])
    other.sync_objects_to_gpu()
    v0 = sc.grid_store.version
    sc.offset(0.1)
    check("offset: store == sdf_grid", np.array_equal(sc.grid_store.array, sc.sdf_grid.to_numpy()))
    check("offset counted a bake and an edit", sc.grid_store.version >= v0 + 2, f"{v0} -> {sc.grid_store.version}")
    sc.shell(0.2)
    check("shell: store == sdf_grid", np.array_equal(sc.grid_store.array, sc.sdf_grid.to_numpy()))
    sc.bool_subtract(other)
    check("bool_subtract: store == sdf_grid", np.array_equal(sc.grid_store.array, sc.sdf_grid.to_numpy()))
    check("bool_subtract read the other scene's store",
          np.array_equal(other.grid_store.array, other.sdf_grid.to_numpy()))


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
    field = ti.field(ti.f32, shape=(N, N, N))
    store = GridStore(field)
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
    V = lambda *a: ti.Vector([float(x) for x in a])
    sc = Scene(headless=True, objects=[Box(center=V(0, 0, 0), bounds=V(1.0, 0.6, 0.8))])
    sc.sync_objects_to_gpu()
    sc.shell(0.2)
    g_lo, g_hi = sc.grid_bounds_min[None].to_numpy(), sc.grid_bounds_max[None].to_numpy()
    rng = np.random.default_rng(5)
    q = (g_lo - 0.3 + rng.random((20000, 3)) * (g_hi - g_lo + 0.6)).astype(np.float32)
    taichi = np.zeros(len(q), np.float32)

    @ti.kernel
    def probe(a: ti.types.ndarray(dtype=ti.math.vec3, ndim=1), b: ti.types.ndarray(dtype=ti.f32, ndim=1)):
        for i in range(a.shape[0]):
            b[i] = sc.sample_sdf_grid(a[i])

    probe(q, taichi)
    wg = sc.grid_store.sample_wgsl(q, g_lo, g_hi, sc.grid_size[None].to_numpy())
    e = float(np.abs(wg - taichi).max())
    check("Taichi's sample_sdf_grid on a shelled 256^3 grid, to 1e-5", e < 1e-5, f"max {e:.2e}")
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
