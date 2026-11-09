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

Run standalone:
    python Tests/test_grid_ops.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import taichi as ti

ti.init(arch=ti.cpu, offline_cache=False, log_level=ti.ERROR)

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
    V = lambda *a: ti.Vector([float(x) for x in a])
    sc = Scene(headless=True, objects=[Box(center=V(0, 0, 0), bounds=V(1.0, 0.6, 0.8))])
    sc.sync_objects_to_gpu()
    sc.offset(0.1)
    inside = float((sc.sdf_grid.to_numpy() < 0).sum())
    sc2 = Scene(headless=True, objects=[Box(center=V(0, 0, 0), bounds=V(1.0, 0.6, 0.8))])
    sc2.sync_objects_to_gpu()
    sc2.offset(-0.1)
    check("offset grows and shrinks the solid", inside > float((sc2.sdf_grid.to_numpy() < 0).sum()))
    before = float((sc.sdf_grid.to_numpy() < 0).sum())
    sc.smoothen(0.1)
    after = float((sc.sdf_grid.to_numpy() < 0).sum())
    g = sc.sdf_grid.to_numpy()
    # The box nearly fills its fitted grid, so the grid edge clips a closing a little
    # (the same as the Taichi kernels did); what must hold is that a surface survives.
    check("smoothen keeps a surface and the volume to ~10%", (g < 0).any() and (g > 0).any()
          and abs(after - before) / before < 0.10, f"{before:.0f} -> {after:.0f} voxels")


if __name__ == "__main__":
    test_redistance()
    test_simple_ops()
    test_booleans()
    test_scene()
    failed = _results.count(False)
    print(f"\n{len(_results) - failed}/{len(_results)} checks passed")
    sys.exit(1 if failed else 0)
