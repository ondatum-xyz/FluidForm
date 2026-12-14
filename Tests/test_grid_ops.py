"""
Tests/test_grid_ops.py
======================
`grid_ops`: the Scene's voxel-grid edits without Taichi kernels.

  G1  re-distancing a sphere's grid recovers the analytic distance near the
      surface, on the GPU (jump flooding) and on the NumPy fallback
  G2  the two backends agree on signs and to under a voxel
  G3  a grid with no sign change is left as it is
  G4  offset / shell / filters on a known field
  G5  booleans combine two grids by world position (min, max(g, -d), max)
  G6  Scene edits (offset, shell, smoothen) run end to end and keep the surface
  G7  the NumPy re-distancing equals a dense reference and stays under 40 bytes a voxel
  G8  the GPU path's size limit is the device's; a grid past it, or a failure on the
      device, falls back to NumPy with a warning (it used to fall back silently)

Run standalone:
    python Tests/test_grid_ops.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fluidform import grid_ops
from fluidform.ir import wgsl_run

_results = []


def check(name, ok, detail=""):
    _results.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


N = 48
LO, HI = np.full(3, -2.0), np.full(3, 2.0)
H = (HI[0] - LO[0]) / (N - 1)


def sphere_grid(center, radius, scale=1.0):
    ax = np.linspace(LO[0], HI[0], N)
    x, y, z = np.meshgrid(ax, ax, ax, indexing="ij")
    d = np.sqrt((x - center[0]) ** 2 + (y - center[1]) ** 2 + (z - center[2]) ** 2) - radius
    return (d * scale).astype(np.float32), d


def test_redistance():
    print("G1-G3 re-distancing")
    g, exact = sphere_grid((0.1, -0.2, 0.0), 1.0, scale=1.7)     # not a distance field
    near = np.abs(exact) < 4 * H
    out_np = grid_ops.redistance(g, LO, HI, backend="numpy")
    err = float(np.abs(out_np - exact)[near].max())
    check("numpy fallback: near the surface", err < 0.6 * H, f"max err {err / H:.2f} voxels")
    if wgsl_run.available():
        out_gpu = grid_ops.redistance(g, LO, HI, backend="wgsl")
        err = float(np.abs(out_gpu - exact)[near].max())
        check("GPU jump flooding: near the surface", err < 0.6 * H, f"max err {err / H:.2f} voxels")
        check("backends agree in sign", int((np.sign(out_gpu) != np.sign(out_np)).sum()) == 0)
        d = float(np.abs(out_gpu - out_np)[near].max())
        check("backends agree to under a voxel", d < H, f"max {d / H:.2f} voxels")
    else:
        print("  [SKIP] wgsl: wgpu not available")
    pos = np.abs(g) + 1.0
    check("no sign change: unchanged", np.array_equal(grid_ops.redistance(pos, LO, HI), pos))


def test_simple_ops():
    print("G4 offset, shell, filters")
    g, _ = sphere_grid((0, 0, 0), 1.0)
    check("offset", np.allclose(grid_ops.offset(g, 0.2), g - 0.2))
    check("shell", np.allclose(grid_ops.shell(g, 0.3), np.abs(g) - 0.15))
    ones = np.ones((8, 8, 8), np.float32)
    m = grid_ops.mean(ones, 1)
    check("mean: interior stays, the edge sees the outside value 100", abs(float(m[4, 4, 4]) - 1.0) < 1e-5 and m[0, 4, 4] > 30)
    check("gaussian of a constant keeps it inside", abs(float(grid_ops.gaussian(ones, 1.0)[4, 4, 4]) - 1.0) < 1e-4)
    spike = np.zeros((9, 9, 9), np.float32)
    spike[4, 4, 4] = 50.0
    check("median removes a single-voxel spike", float(grid_ops.median(spike, 1)[4, 4, 4]) == 0.0)
    check("edge count", grid_ops.edge_inside_count(-np.ones((4, 4, 4), np.float32)) == 6 * 16)


def test_booleans():
    print("G5 booleans by world position")
    a, _ = sphere_grid((-0.3, 0, 0), 1.0)
    b, _ = sphere_grid((0.3, 0, 0), 1.0)
    for name, op, want in (("union", grid_ops.UNION, np.minimum(a, b)),
                           ("subtract", grid_ops.SUBTRACT, np.maximum(a, -b)),
                           ("intersect", grid_ops.INTERSECT, np.maximum(a, b))):
        got = grid_ops.boolean(a, LO, HI, b, LO, HI, op)
        check(name, float(np.abs(got - want).max()) < 1e-5, f"max {np.abs(got - want).max():.1e}")
    shifted = grid_ops.boolean(a, LO, HI, b, LO + 0.5, HI + 0.5, grid_ops.UNION)   # other's box moved
    check("a moved box is sampled by world position (not index)", float(np.abs(shifted - np.minimum(a, b)).max()) > 0.05)


def test_scene():
    print("G6 Scene edits end to end")
    from fluidform.primitives import Box
    from fluidform.scene_renderer import Scene
    V = lambda *a: [float(x) for x in a]
    sc = Scene(headless=True, objects=[Box(center=V(0, 0, 0), bounds=V(1.0, 0.6, 0.8))])
    sc.sync_objects_to_gpu()
    sc.offset(0.1)
    inside = float((sc.sdf_grid < 0).sum())
    sc2 = Scene(headless=True, objects=[Box(center=V(0, 0, 0), bounds=V(1.0, 0.6, 0.8))])
    sc2.sync_objects_to_gpu()
    sc2.offset(-0.1)
    check("offset grows and shrinks the solid", inside > float((sc2.sdf_grid < 0).sum()))
    before = float((sc.sdf_grid < 0).sum())
    sc.smoothen(0.1)
    after = float((sc.sdf_grid < 0).sum())
    g = sc.sdf_grid.copy()
    # The box nearly fills its fitted grid, so the grid edge clips a closing a little
    # (the same as the Taichi kernels did); what must hold is that a surface survives.
    check("smoothen keeps a surface and the volume to ~10%", (g < 0).any() and (g > 0).any()
          and abs(after - before) / before < 0.10, f"{before:.0f} -> {after:.0f} voxels")


def _dense_reference(g, gmin, gmax):
    """Re-distancing as it was written before the seeds' offsets were worked out at the seeds only:
    gradients for every voxel (114 bytes a voxel at its peak, against 28)."""
    import scipy.ndimage as ndi
    n = np.array(g.shape)
    gmin, gmax = np.asarray(gmin, np.float64), np.asarray(gmax, np.float64)
    h = (gmax - gmin) / (n - 1.0)
    seed = np.zeros(g.shape, bool)
    for a in range(3):
        hi = tuple(slice(1, None) if i == a else slice(None) for i in range(3))
        lo = tuple(slice(None, -1) if i == a else slice(None) for i in range(3))
        diff = (g[hi] < 0.0) != (g[lo] < 0.0)
        seed[hi] |= diff
        seed[lo] |= diff
    pad = np.pad(g, 1, mode="edge")
    grad = np.stack([(pad[2:, 1:-1, 1:-1] - pad[:-2, 1:-1, 1:-1]) / (2.0 * h[0]),
                     (pad[1:-1, 2:, 1:-1] - pad[1:-1, :-2, 1:-1]) / (2.0 * h[1]),
                     (pad[1:-1, 1:-1, 2:] - pad[1:-1, 1:-1, :-2]) / (2.0 * h[2])], -1)
    g2 = (grad * grad).sum(-1)
    step = np.where((g2 > 1e-12)[..., None], g[..., None] * grad / np.maximum(g2, 1e-12)[..., None], 0.0)
    lim = float(np.linalg.norm(h))
    m = np.linalg.norm(step, axis=-1)
    step = (step * np.where(m > lim, lim / np.maximum(m, 1e-30), 1.0)[..., None]).astype(np.float32)
    ix, iy, iz = ndi.distance_transform_edt(~seed, sampling=tuple(h), return_distances=False, return_indices=True)
    point = gmin + np.stack([ix, iy, iz], -1) / (n - 1.0) * (gmax - gmin) - step[ix, iy, iz]
    ax = [np.linspace(gmin[a], gmax[a], g.shape[a]) for a in range(3)]
    p = np.stack(np.meshgrid(*ax, indexing="ij"), -1)
    out = np.linalg.norm(point - p, axis=-1)
    return np.where(g < 0.0, -out, out).astype(np.float32)


def test_redistance_fallback():
    print("G7-G8 the NumPy fallback's memory, and saying when the GPU path is not used")
    import logging
    import tracemalloc
    rng = np.random.default_rng(3)
    g, _ = sphere_grid((0.1, -0.2, 0.0), 1.0, scale=1.7)
    g = (np.minimum(g, sphere_grid((1.9, 1.9, 0.0), 0.5)[0]) + 0.01 * rng.standard_normal(g.shape)).astype(np.float32)
    got = grid_ops.redistance(g, LO, HI, backend="numpy")
    want = _dense_reference(g, LO, HI)
    close = float(np.abs(got - want).max())
    check("equal to the dense reference (a surface cut by the grid's edge, noise)", close < 1e-5, f"max {close:.1e}")
    big, _ = sphere_grid((0, 0, 0), 1.0)
    big = np.kron(big, np.ones((3, 3, 3), np.float32))          # 144^3
    tracemalloc.start()
    grid_ops.redistance(big, LO, HI, backend="numpy")
    per = tracemalloc.get_traced_memory()[1] / big.size
    tracemalloc.stop()
    check("peak memory under 40 bytes a voxel (was 114)", per < 40.0, f"{per:.0f}")

    class Capture(logging.Handler):
        def __init__(self):
            super().__init__()
            self.lines = []

        def emit(self, record):
            self.lines.append(record.getMessage())

    cap = Capture()
    log = logging.getLogger("fluidform")
    log.addHandler(cap)
    try:
        if not wgsl_run.available():
            print("  [SKIP] the warnings need a wgpu adapter (without one the NumPy path is the normal one)")
            out = grid_ops.redistance(g, LO, HI)
            check("no adapter: NumPy, without a warning", np.array_equal(out, got) and not cap.lines, f"{cap.lines}")
            return
        keep = grid_ops._jfa_max_voxels
        most = keep(wgsl_run._get_device())
        check("the size limit is the device's (at least the 128 MiB default's 33.5M voxels)", most >= (128 << 20) // 4,
              f"{most:,} voxels")
        grid_ops._jfa_max_voxels = lambda dev: g.size - 1
        try:
            out = grid_ops.redistance(g, LO, HI)
        finally:
            grid_ops._jfa_max_voxels = keep
        check("a grid past the limit: the NumPy result, with a warning that says so",
              np.array_equal(out, got) and len(cap.lines) == 1 and "past what the GPU" in cap.lines[0], f"{cap.lines}")
        cap.lines.clear()
        try:
            grid_ops.redistance(g, LO, HI, backend="wgsl")
            raised = False
        except RuntimeError:
            raised = True
        check('backend="wgsl" on the device: no warning, no error', not raised and not cap.lines, f"{cap.lines}")

        def boom(dev):
            raise ValueError("device lost")
        grid_ops._jfa_max_voxels = boom
        try:
            out = grid_ops.redistance(g, LO, HI)
        finally:
            grid_ops._jfa_max_voxels = keep
        check("a failure on the device: the NumPy result, with a warning naming it",
              np.array_equal(out, got) and len(cap.lines) == 1 and "device lost" in cap.lines[0], f"{cap.lines}")
    finally:
        log.removeHandler(cap)


if __name__ == "__main__":
    test_redistance()
    test_redistance_fallback()
    test_simple_ops()
    test_booleans()
    test_scene()
    failed = _results.count(False)
    print(f"\n{len(_results) - failed}/{len(_results)} checks passed")
    sys.exit(1 if failed else 0)
