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
  S6  a detail layer (grid_store.bake_detail): bricks only in cells near the
      surface, each brick's corners the field's own values; the lookup with it
      is several times nearer the field at the surface than the grid alone; a
      set (a rebake or an edit) drops it
  S7  the WGSL sampler with a detail layer matches the NumPy twin, and the
      buffer is made again when the layer changes its size
  S8  Scene.grid_detail: the bake adds the layer, the renderer's grid carries
      its factor and a finer normal tap, the lookup is nearer the objects, a
      render with the layer turned on after a first one is nearer the exact
      render, a grid edit drops the layer and the render after it is the plain
      grid's, and a layer past the memory limit is left out with a warning
  S9  the lookup is plain trilinear (scipy's order-1 lookup), on the top faces too;
      a plane needs no detail at factor 2, a small sphere keeps bricks
  S10 a detail layer that can't fit the limit is given up from a sample of the cells
  S11 sample_wgsl takes more points than one dispatch holds

Run standalone:
    python Tests/test_grid_store.py
"""
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fluidform.grid_store import GridStore, bake_detail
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


CENTRE, RADIUS, FACTOR = np.array([0.2, 0.1, -0.6]), 0.6, 4


def sphere(p):
    return (np.linalg.norm(np.asarray(p, np.float64) - CENTRE, axis=1) - RADIUS).astype(np.float32)


def _near_surface(rng, n=20000):
    d = rng.normal(size=(n, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    p = CENTRE + d * (RADIUS + rng.uniform(-0.01, 0.01, (n, 1)))
    return p[np.all((p > LO + 0.05) & (p < HI - 0.05), axis=1)].astype(np.float32)   # the sphere touches a face


def test_detail():
    print("S6 the detail layer")
    store = GridStore((N, N, N))
    store.set(sphere_grid())
    lo32, hi32 = LO.astype(np.float32), HI.astype(np.float32)
    det = bake_detail(store.array, LO, HI, FACTOR, sphere)
    k = len(det.bricks)
    cells = (N - 1) ** 3
    check("bricks only near the surface", 0 < k < 0.2 * cells, f"{k} of {cells} cells")
    check("the index names each brick once", det.index.shape == (N - 1,) * 3
          and np.array_equal(np.sort(det.index[det.index >= 0]), np.arange(k)))
    c = np.argwhere(det.index >= 0)
    rows = det.index[det.index >= 0].astype(int)
    e = float(np.abs(det.bricks[rows, 0, 0, 0] - store.array[c[:, 0], c[:, 1], c[:, 2]]).max())
    e = max(e, float(np.abs(det.bricks[rows, -1, -1, -1] - store.array[c[:, 0] + 1, c[:, 1] + 1, c[:, 2] + 1]).max()))
    check("a brick's corners are the grid's samples, to 1e-5", e < 1e-5, f"max {e:.2e}")
    pts = _near_surface(np.random.default_rng(7))
    exact = sphere(pts)
    plain = np.abs(grid_values(store.array, lo32, hi32, pts) - exact)
    fine = np.abs(grid_values(store.array, lo32, hi32, pts, det) - exact)
    check("the lookup at the surface is over 5x nearer the field", float(fine.max()) * 5.0 < float(plain.max()),
          f"max error {plain.max():.2e} -> {fine.max():.2e}")
    v = store.version
    store.set_detail(det)
    check("set_detail counts a version", store.version == v + 1 and store.factor == FACTOR)
    try:
        GridStore((N, N, N + 1)).set_detail(det)
        check("a detail layer of another grid is refused", False)
    except ValueError:
        check("a detail layer of another grid is refused", True)
    store.set(store.array + 0.1)
    check("an edit drops the detail layer", store.detail is None and store.factor == 1)


def test_wgsl_detail():
    print("S7 the WGSL sampler with a detail layer")
    if not wgsl_run.available():
        print("  [SKIP] wgpu not available")
        return
    store = GridStore((N, N, N))
    store.set(sphere_grid())
    lo32, hi32 = LO.astype(np.float32), HI.astype(np.float32)
    plain_buf = store.buffer()
    store.set_detail(bake_detail(store.array, LO, HI, FACTOR, sphere))
    check("the buffer is made again for the layer", store.buffer() is not plain_buf
          and store.buffer().size == store.packed().nbytes)
    rng = np.random.default_rng(11)
    pts = np.concatenate([_sample_points(rng), _near_surface(rng)])
    want = grid_values(store.array, lo32, hi32, pts, store.detail)
    got = store.sample_wgsl(pts, lo32, hi32)
    e = float(np.abs(got - want).max())
    check("matches the NumPy twin, to 1e-5", e < 1e-5, f"max {e:.2e}")
    in_brick = np.abs(want - grid_values(store.array, lo32, hi32, pts)) > 1e-6
    check("the points cover cells with and without a brick", 0.05 < in_brick.mean() < 0.95, f"{in_brick.mean():.2f}")


def test_scene_detail():
    print("S8 Scene.grid_detail")
    if not wgsl_run.available():
        print("  [SKIP] wgpu not available")
        return
    from fluidform.grid_store import scene_grid
    from fluidform.primitives import Box, Sphere
    from fluidform.scene_renderer import Scene
    from fluidform.scene_sampling import _grid_values, sample_points
    V = lambda *a: [float(x) for x in a]

    def scene(detail):
        sc = Scene(headless=True, sdf_cache=True, grid_detail=detail,
                   objects=[Box(center=V(0, 0, 0), bounds=V(1.0, 0.6, 0.8)), Sphere(center=V(0.8, 0.3, 0.0), radius=0.5)])
        sc.sync_objects_to_gpu()
        sc._ensure_grid_clean()
        return sc

    plain, sc = scene(1), scene(4)
    check("the bake adds the layer", plain.grid_store.detail is None and sc.grid_store.detail is not None
          and len(sc.grid_store.detail.bricks) > 0)
    g0, g1 = scene_grid(plain), scene_grid(sc)
    check("the renderer's grid carries the factor and a finer tap", g1.detail == 4 and g0.detail == 1
          and g1.tap == g0.tap and abs(g1.normal_tap * 4.0 - g0.tap) < 1e-6 * g0.tap,
          f"tap {g0.normal_tap:.4f} -> {g1.normal_tap:.4f}")
    lo, hi = np.asarray(sc.grid_bounds_min, np.float64), np.asarray(sc.grid_bounds_max, np.float64)
    q = lo + np.random.default_rng(13).random((200000, 3)) * (hi - lo)
    exact = sample_points(sc, q)
    q, exact = q[np.abs(exact) < 0.002], exact[np.abs(exact) < 0.002]     # at the surface: inside the bricks
    e0 = float(np.abs(_grid_values(plain, q.astype(np.float32)) - exact).max())
    e1 = float(np.abs(_grid_values(sc, q.astype(np.float32)) - exact).max())
    check("the lookup at the surface is over 3x nearer the objects", e1 * 3.0 < e0, f"max error {e0:.2e} -> {e1:.2e}")
    objs = lambda: [Box(center=V(0, 0, 0), bounds=V(1.0, 0.6, 0.8)), Sphere(center=V(0.8, 0.3, 0.0), radius=0.5)]
    shot = lambda s: s.render_image(samples=8, res=(128, 128), camera=((2.2, 1.6, 2.6), (0.3, 0.1, 0.0)), bounces=1)
    exact = shot(Scene(headless=True, objects=objs()))
    live = Scene(headless=True, sdf_cache=True, objects=objs())
    r0 = float(np.abs(shot(live) - exact).mean())
    live.grid_detail = 4                     # after a first render: the grid buffer grows and is bound again
    r1 = float(np.abs(shot(live) - exact).mean())
    check("a render with the layer is nearer the exact one", live.grid_store.detail is not None and r1 < r0,
          f"mean error {r0:.4f} -> {r1:.4f}")
    sc.grid_detail = 2
    sc._ensure_grid_clean()
    check("a new factor rebakes the layer", sc.grid_store.factor == 2)
    sc.offset(0.05)
    check("a grid edit drops the layer", sc.grid_store.detail is None and scene_grid(sc).detail == 1)
    # the live renderer follows: its grid slots and box are those of the edited grid, with no layer
    def frames(detail):
        v = Scene(headless=True, sdf_cache=True, grid_detail=detail, res=(96, 96), objects=objs())
        v.render()
        v.offset(0.05)
        for _ in range(40):                  # to the same sample count: the frames are then comparable
            if v._rt_frame_count >= 8:
                break
            v.render()
        return v, v.frame_image()
    (lv, with_layer), (_, without) = frames(4), frames(1)
    slot = lv._viewer.sync.ws.layout.grid
    check("after a grid edit the renderer has the grid's refitted box", slot == scene_grid(lv))
    d = float(np.abs(with_layer - without).mean())
    check("after a grid edit the renderer's grid has no layer", lv.grid_store.detail is None and slot.detail == 1,
          f"detail {slot.detail}")
    check("... and its frame is the plain grid's", d < 1e-3, f"mean difference {d:.5f}")
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        small = Scene(headless=True, sdf_cache=True, grid_detail=4, objects=objs())
        small.grid_detail_max_bytes = 1 << 20
        small.sync_objects_to_gpu()
        small._ensure_grid_clean()
    check("a layer past the memory limit is left out with a warning",
          small.grid_store.detail is None and any("detail layer" in str(x.message) for x in w))
    try:
        sc.grid_detail = 0
        check("a factor under 1 is refused", False)
    except ValueError:
        check("a factor under 1 is refused", True)


def test_interpolant():
    print("S9-S11 the lookup is plain trilinear; a large sample; a layer that can't fit")
    import time
    from scipy import ndimage
    g = sphere_grid()
    rng = np.random.default_rng(5)
    pts = LO + rng.random((20000, 3)) * (HI - LO)
    idx = ((pts - LO) / (HI - LO) * (N - 1)).T
    want = ndimage.map_coordinates(g.astype(np.float64), idx, order=1)
    got = grid_values(g, LO, HI, pts)
    e = float(np.abs(got - want).max())
    check("grid_values is plain trilinear (scipy's order-1 lookup), as GridSDF and the exporter read a grid",
          e < 1e-5, f"max {e:.1e}")
    top = pts.copy()
    top[:, 0] = HI[0]                                  # on the top face: the last cell, no sample past the grid
    e = float(np.abs(grid_values(g, LO, HI, top)
                     - ndimage.map_coordinates(g.astype(np.float64), ((top - LO) / (HI - LO) * (N - 1)).T, order=1)).max())
    check("a point on the top face reads the face's samples", e < 1e-5, f"max {e:.1e}")
    # A plane is trilinear's own: the grid alone is exact, so a detail layer has nothing to add at any factor.
    axes = [np.linspace(LO[a], HI[a], N) for a in range(3)]
    x, y, z = np.meshgrid(*axes, indexing="ij")
    nrm = np.array([0.36, 0.48, 0.8])
    plane = lambda p: (np.asarray(p, np.float64) @ nrm + 0.3).astype(np.float32)
    pg = (x * nrm[0] + y * nrm[1] + z * nrm[2] + 0.3).astype(np.float32)
    e = float(np.abs(grid_values(pg, LO, HI, pts) - plane(pts)).max())
    flat = bake_detail(pg, LO, HI, 2, plane)
    check("a plane: the grid's lookup is exact and factor 2 keeps no bricks", e < 1e-5 and len(flat.bricks) == 0,
          f"max {e:.1e}, {len(flat.bricks)} bricks")
    # A sphere two cells across: the grid misses it between samples, and factor 2 now says so. (The
    # lookup used to be smoothstep-weighted, which agrees with trilinear at the midpoints factor 2
    # samples, so the test found no error there although the lookup was up to 0.17 of a voxel off.)
    small = lambda p: (np.linalg.norm(np.asarray(p, np.float64) - CENTRE, axis=1) - 0.17).astype(np.float32)
    sg = small(np.stack([x, y, z], -1).reshape(-1, 3)).reshape(N, N, N)
    d2 = bake_detail(sg, LO, HI, 2, small)
    near = CENTRE + rng.normal(size=(4000, 3)) * 0.1
    near = near[np.abs(small(near)) < 0.01]
    e0 = float(np.abs(grid_values(sg, LO, HI, near) - small(near)).max())
    e1 = float(np.abs(grid_values(sg, LO, HI, near, d2) - small(near)).max())
    check("a small sphere: factor 2 keeps bricks and the lookup at the surface is nearer the field",
          len(d2.bricks) > 0 and e1 < 0.6 * e0, f"{len(d2.bricks)} bricks, max error {e0:.2e} -> {e1:.2e}")

    # A lattice through every cell can't fit a small limit: given up from a sample of the cells.
    calls = []

    def gyroid(p):
        p = np.asarray(p, np.float64) * 40.0
        calls.append(len(p))
        return ((np.sin(p[:, 0]) * np.cos(p[:, 1]) + np.sin(p[:, 1]) * np.cos(p[:, 2])
                 + np.sin(p[:, 2]) * np.cos(p[:, 0])) * 0.02).astype(np.float32)
    gg = gyroid(np.stack([x, y, z], -1).reshape(-1, 3)).reshape(N, N, N)
    calls.clear()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        t = time.perf_counter()
        out = bake_detail(gg, LO, HI, 4, gyroid, max_bytes=200_000)
        t_small = time.perf_counter() - t
    early = sum(calls)
    calls.clear()
    full = bake_detail(gg, LO, HI, 4, gyroid, max_bytes=1 << 30)
    check("past the limit: left out with a warning that gives the estimate",
          out is None and len(w) == 1 and "about" in str(w[0].message), f"{[str(m.message)[:90] for m in w]}")
    check("found from a sample: under a third of the full bake's evaluations",
          full is not None and early * 3 < sum(calls), f"{early:,} against {sum(calls):,} points, {t_small:.2f} s")

    if not wgsl_run.available():
        print("  [SKIP] wgpu not available: sample_wgsl over one dispatch")
        return
    store = GridStore((N, N, N))
    store.set(g)
    lo32, hi32 = LO.astype(np.float32), HI.astype(np.float32)
    many = (LO + np.random.default_rng(9).random((4_300_000, 3)) * (HI - LO)).astype(np.float32)
    got = store.sample_wgsl(many, lo32, hi32)          # over 65,535 groups of 64: it used to fail
    pick = np.r_[0:2000, 3_999_000:4_001_000, len(many) - 2000:len(many)]
    e = float(np.abs(got[pick] - grid_values(g, lo32, hi32, many[pick])).max())
    check("sample_wgsl takes 4.3M points in one call (over one dispatch), in order", len(got) == len(many) and e < 1e-4,
          f"max {e:.1e}")
    check("and none", len(store.sample_wgsl(np.zeros((0, 3), np.float32), lo32, hi32)) == 0)


if __name__ == "__main__":
    test_store()
    test_scene()
    test_wgsl_sampler()
    test_detail()
    test_wgsl_detail()
    test_scene_detail()
    test_interpolant()
    failed = _results.count(False)
    print(f"\n{len(_results) - failed}/{len(_results)} checks passed")
    sys.exit(1 if failed else 0)
