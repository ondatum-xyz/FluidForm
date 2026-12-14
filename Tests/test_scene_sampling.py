"""
Tests/test_scene_sampling.py
============================
`scene_sampling.sample_grid`: a Scene's SDF on a grid, against NumPy
references built from the objects themselves (`obj.evaluate`). The Taichi
kernels it was first checked against went in plan step 5.

  S1  the objects' union: equals the min of the enabled, non-reference
      objects' own fields, for unions, subtraction, a disabled object and references
  S2  WGSL and NumPy backends agree on the sign
  S3  the grid beside a non-bakeable object: the grid holds the bakeable
      objects only; a grid edit says which objects it leaves alone, and
      rendered sampling is min(edited grid, those objects), so the baked
      objects as they were no longer fill an edit back in; a composition
      is non-bakeable if any operand is, on either side
  S4  mesh_scene meshes the sampled field (same vertex count as meshing the reference)
  S5  PrintabilityAnalyser classifies the surface and finds the torus's overhang
  S6  SceneVoxelizer: solid, owner ids and colours equal the per-object reference
  S7  grid edits (shell, offset): rendered sampling is the baked grid's field,
      for the mesh, and differs from the plain union
  S8  the GPU grid path (wgsl_run.sample_grid_union: points made on the GPU, the
      union kept there): distances and owner ids equal the NumPy path, across
      dispatch chunks, for no objects and for tied objects

Run standalone:
    python Tests/test_scene_sampling.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fluidform.vec import Vec
from fluidform import marching_cubes as mc, scene_sampling
from fluidform.primitives import Box, Cylinder, Sphere
from fluidform.references import References, RefLine, RefPlane
from fluidform.scene_renderer import Scene

_results = []


def check(name, ok, detail=""):
    _results.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


V = lambda *a: Vec([float(x) for x in a])


def make_scene(kind):
    box = Box(center=V(0, 0, 0), bounds=V(1.0, 0.6, 0.8))
    ball = Sphere(center=V(0.5, 0.2, 0), radius=0.7)
    cyl = Cylinder(center=V(-1.2, 0, 0), radius=0.4, height=1.0)
    if kind == "union":
        objs = [box.union(ball), cyl]
    elif kind == "subtraction":
        objs = [box.subtraction(ball), cyl]
    elif kind == "disabled":
        cyl.enabled = False
        objs = [box, ball, cyl]
    elif kind == "refs":
        objs = [box, cyl, RefPlane()]
    else:
        raise ValueError(kind)
    return Scene(objects=objs, res=(64, 48), headless=True, build_volume=None, sdf_cache=False)


def grid_points(origin, step, shape):
    ijk = np.stack(np.meshgrid(*[np.arange(s) for s in shape], indexing="ij"), -1).reshape(-1, 3)
    return np.asarray(origin, np.float64) + ijk * np.asarray(step, np.float64)


def reference(scene, origin, step, shape, with_ids=False):
    """min over the enabled non-reference objects of obj.evaluate, and the argmin's index."""
    pts = grid_points(origin, step, shape)
    d = np.full(len(pts), 1e10)
    ids = np.full(len(pts), -1)
    for i, o in enumerate(scene.objects):
        if isinstance(o, References) or not getattr(o, "enabled", True):
            continue
        di = o.evaluate(pts)
        ids = np.where(di < d, i, ids)
        d = np.minimum(d, di)
    d = d.reshape(shape)
    return (d, ids.reshape(shape)) if with_ids else d


ORIGIN = np.array([-2.5, -1.5, -1.5], np.float32)
STEP = np.full(3, 0.1, np.float32)
SHAPE = (50, 30, 30)


def test_agreement():
    print("S1/S2 the objects' union vs the per-object reference")
    try:
        from fluidform.ir import wgsl_run
        have_wgsl = wgsl_run.available()
    except Exception:
        have_wgsl = False
    for kind in ("union", "subtraction", "disabled", "refs"):
        sc = make_scene(kind)
        ref = reference(sc, ORIGIN, STEP, SHAPE)
        got = scene_sampling.sample_grid(sc, ORIGIN, STEP, SHAPE, backend="numpy")
        err = float(np.abs(got - ref).max())
        check(f"{kind}: numpy equals the reference", err < 1e-5, f"max err {err:.1e}")
        if have_wgsl:
            got = scene_sampling.sample_grid(sc, ORIGIN, STEP, SHAPE, backend="wgsl")
            far = np.abs(ref) > 0.05
            bad = int(((np.sign(got) != np.sign(ref)) & far).sum())
            check(f"{kind}: wgsl sign matches", bad == 0, f"{bad} of {int(far.sum())} off-surface samples differ")


def test_grid_beside_analytic():
    print("S3 the grid beside a non-bakeable object")
    box = Box(center=V(0, 0, 0), bounds=V(1.0, 0.6, 0.8))
    ball = Sphere(center=V(1.6, 0, 0), radius=0.5)
    ball.bakeable = False
    plane = RefLine(start=V(-1, 0, 0), end=V(1, 0, 0))   # (an unclipped RefPlane would widen the grid to its fallback box)
    sc = Scene(headless=True, objects=[box, ball, plane], res=(64, 48), sdf_cache=True)
    sc.sync_objects_to_gpu()
    sc._ensure_grid_clean()
    check("cache on: the grid holds the bakeable box only, the ball and the reference are beside it",
          sc.grid_objects() == (0,) and sc.analytic_objects() == (1, 2) and sc.has_analytic_layer == 1,
          f"{sc.grid_objects()} / {sc.analytic_objects()}")
    at_ball = np.array([[1.6, 0.0, 0.0]])
    check("the baked grid has no copy of the ball", float(scene_sampling._grid_values(sc, at_ball)[0]) > 0.0)
    import logging

    class Capture(logging.Handler):
        lines = []

        def emit(self, record):
            self.lines.append(record.getMessage())

    cap = Capture()
    logging.getLogger("fluidform").addHandler(cap)
    try:
        sc.shell(0.2)
        sc.offset(0.01)
    finally:
        logging.getLogger("fluidform").removeHandler(cap)
    said = [m for m in cap.lines if "act on the baked objects only" in m]
    check("the first grid edit says which objects it leaves alone (once, not the reference)",
          len(said) == 1 and "Sphere" in said[0] and "RefLine" not in said[0] and "1 object(s)" in said[0], cap.lines)
    check("the scene holds grid edits; the ball is still beside the grid",
          sc.has_grid_edits and sc.grid_objects() == (0,) and sc.analytic_objects() == (1, 2))
    origin, step, shape = mc._sampling_grid(sc, 32)
    got = scene_sampling.sample_grid(sc, origin, step, shape, rendered=True)
    pts = grid_points(origin, step, shape)
    grid = scene_sampling._grid_values(sc, pts).reshape(shape)
    ball_d = (np.linalg.norm(pts - np.array([1.6, 0.0, 0.0]), axis=1) - 0.5).reshape(shape)
    err = float(np.abs(got - np.minimum(grid, ball_d)).max())
    check("rendered sampling is min(edited grid, the ball): the box as it was doesn't fill its shell back in",
          err < 1e-5, f"max err {err:.1e}")
    centre = float(scene_sampling.sample_grid(sc, (0.0, 0.0, 0.0), (1, 1, 1), (1, 1, 1), rendered=True)[0, 0, 0])
    inside = float(scene_sampling.sample_grid(sc, at_ball[0], (1, 1, 1), (1, 1, 1), rendered=True)[0, 0, 0])
    check("the box is hollow (it was solid again before), the ball is not: edits don't act on it",
          centre > 0.0 and inside < 0.0, f"{centre:.3f}, {inside:.3f}")
    d, ids = scene_sampling.sample_grid(sc, origin, step, shape, rendered=True, with_ids=True)
    check("with_ids: the same distances, owners from the objects",
          float(np.abs(d - got).max()) < 1e-5 and set(np.unique(ids)) <= {-1, 0, 1})
    mesh = mc.MarchingCubes.mesh_scene(sc, resolution=32)
    check("and mesh_scene meshes it", mesh is not None and len(mesh.vertices) > 0)

    # A composition is as bakeable as its operands, whichever way round it was written.
    from fluidform.infills import Gyroid
    fine = lambda: Gyroid(period=2.0, thickness=0.2)
    a = Box(center=V(0, 0, 0), bounds=V(5, 5, 5)).intersection(fine())
    b = fine().intersection(Box(center=V(0, 0, 0), bounds=V(5, 5, 5)))
    coarse = Box(center=V(0, 0, 0), bounds=V(5, 5, 5)).intersection(Gyroid(period=8.0, thickness=0.5))
    check("Box.intersection(fine gyroid) and the reverse are both non-bakeable; a coarse gyroid bakes",
          not a.bakeable and not b.bakeable and coarse.bakeable, f"{a.bakeable}, {b.bakeable}, {coarse.bakeable}")
    nested = Sphere(center=V(0, 0, 0), radius=3.0).union(a)
    check("an operand's operand counts too", not nested.bakeable)


def test_mesh():
    print("S4 mesh_scene")
    sc = make_scene("union")
    mesh = mc.MarchingCubes.mesh_scene(sc, resolution=48)
    origin, step, shape = mc._sampling_grid(sc, 48)
    ref = mc._to_mesh(reference(sc, origin, step, shape).astype(np.float32), origin, step)
    check("same mesh size as meshing the reference",
          mesh is not None and ref is not None and abs(len(mesh.vertices) - len(ref.vertices)) <= 0.01 * len(ref.vertices),
          f"{len(mesh.vertices)} vs {len(ref.vertices)} vertices")


def test_printability():
    print("S5 printability on the IR sampling")
    from fluidform.printability import PrintabilityAnalyser
    from fluidform.primitives import Torus
    from fluidform.scene_renderer import BuildVolume
    bv = BuildVolume(center=[0, 25, 0], size=[60, 50, 60], self_supporting_angle_deg=45.0, layer_height=0.2)
    sc = Scene(objects=[Box(center=V(0, 10, 0), bounds=V(12, 6, 9)), Torus(center=V(0, 24, 0), tx=12, ty=4)],
               res=(64, 48), headless=True, build_volume=bv, sdf_cache=False)
    sc.sync_objects_to_gpu()
    a = PrintabilityAnalyser(sc)
    a.analyse()
    check("the surface was classified", int((a._state > 0).sum()) > 1000)
    check("the torus's underside is an overhang", int((a._state == 2).sum()) > 0,
          f"{int((a._state == 2).sum())} overhang voxels")


def test_voxelizer():
    print("S6 voxelizer vs the per-object reference")
    from fluidform.voxelizer import SceneVoxelizer
    a = Box(center=V(-1.0, 0, 0), bounds=V(0.8, 0.5, 0.6))
    b = Sphere(center=V(1.2, 0, 0), radius=0.7)
    b.material.color = V(0.9, 0.2, 0.1)
    c = Cylinder(center=V(0, 1.6, 0), radius=0.4, height=0.8)
    sc = Scene(objects=[a, b, c], res=(64, 48), headless=True, build_volume=None, sdf_cache=False)
    vox = SceneVoxelizer(sc, resolution=40)
    got = vox.voxelize()
    check("three owners present", set(np.unique(got["obj_ids"][got["solid"]]).tolist()) == {0, 1, 2})
    cols = np.array([[float(x) for x in o.material.color] for o in sc.objects])
    ids = got["obj_ids"][got["solid"]]
    err = float(np.abs(got["colors"][got["solid"]][..., :3] - cols[ids]).max())
    check("each solid voxel has its owner's colour", err < 1e-5, f"max err {err:.1e}")
    n = int(got["solid"].sum())
    check("a plausible solid count", n > 1000, f"{n} voxels")


def test_grid_edits():
    print("S7 grid edits: rendered sampling is the grid")
    sc = Scene(headless=True, objects=[Box(center=V(0, 0, 0), bounds=V(1.0, 0.6, 0.8)),
                                       Sphere(center=V(1.4, 0, 0), radius=0.5)])
    sc.sync_objects_to_gpu()
    sc.shell(0.3)
    sc.offset(0.1)
    check("the scene holds grid edits", sc.has_grid_edits)
    origin, step, shape = mc._sampling_grid(sc, 40)
    ref = scene_sampling._grid_values(sc, grid_points(origin, step, shape)).reshape(shape)
    got = scene_sampling.sample_grid(sc, origin, step, shape, rendered=True)
    err = float(np.abs(got - ref).max())
    check("values equal the grid lookup", err < 1e-5, f"max err {err:.1e}")
    plain = scene_sampling.sample_grid(sc, origin, step, shape)
    check("without rendered= the edits are ignored (the objects' union)",
          float(np.abs(plain - ref).max()) > 0.05)
    mesh = mc.MarchingCubes.mesh_scene(sc, resolution=40)
    check("mesh_scene through the grid", mesh is not None and len(mesh.vertices) == len(mc._to_mesh(ref, origin, step).vertices))


def test_gpu_grid_union():
    print("S8 the GPU grid path vs NumPy")
    try:
        from fluidform.ir import wgsl_run
        have_wgsl = wgsl_run.available()
    except Exception:
        have_wgsl = False
    if not have_wgsl:
        print("  (skipped: no wgpu adapter)")
        return
    for kind in ("union", "subtraction", "disabled", "refs"):
        sc = make_scene(kind)
        dn, inn = scene_sampling.sample_grid(sc, ORIGIN, STEP, SHAPE, backend="numpy", with_ids=True)
        dg, ig = scene_sampling.sample_grid(sc, ORIGIN, STEP, SHAPE, backend="wgsl", with_ids=True)
        err = float(np.abs(dg - dn).max())
        check(f"{kind}: distances equal NumPy's", err < 1e-4, f"max err {err:.1e}")
        # Where they pick different owners, both owners must be (to float32) the lowest:
        # a cell equidistant from two objects can round either way.
        pts = grid_points(ORIGIN, STEP, SHAPE)
        diff = np.flatnonzero(ig.ravel() != inn.ravel())
        gap = max((abs(float(sc.objects[a].evaluate(pts[k:k + 1])[0]) - float(sc.objects[b].evaluate(pts[k:k + 1])[0]))
                   for k, a, b in zip(diff, inn.ravel()[diff], ig.ravel()[diff])), default=0.0)
        check(f"{kind}: owner ids equal NumPy's but for exact ties", gap < 1e-5,
              f"{len(diff)} tied cells differ, largest gap {gap:.1e}")
    # Chunks: a chunk far smaller than the grid, not a divisor of it.
    sc = make_scene("union")
    whole = scene_sampling.sample_grid(sc, ORIGIN, STEP, SHAPE, backend="wgsl", with_ids=True)
    keep = wgsl_run._GRID_CHUNK
    wgsl_run._GRID_CHUNK = 997
    try:
        parts = scene_sampling.sample_grid(sc, ORIGIN, STEP, SHAPE, backend="wgsl", with_ids=True)
    finally:
        wgsl_run._GRID_CHUNK = keep
    check("chunked dispatches give the same grid",
          np.array_equal(whole[0], parts[0]) and np.array_equal(whole[1], parts[1]))
    # No trees: the empty union.
    d, ids = wgsl_run.sample_grid_union([], [], ORIGIN, STEP, SHAPE, with_ids=True)
    check("no objects: 1e10 and -1 everywhere", np.all(d == 1e10) and np.all(ids == -1))
    # Ties go to the earlier object, as in the NumPy union.
    twin = Sphere(center=V(0, 0, 0), radius=0.7)
    d, ids = wgsl_run.sample_grid_union([twin.to_ir(), twin.to_ir()], [3, 5], ORIGIN, STEP, SHAPE, with_ids=True)
    check("tied objects: the first one owns every cell", np.all(ids == 3))
    # Points come from origin + index * step, in C order.
    d, _ = wgsl_run.sample_grid_union([twin.to_ir()], [0], ORIGIN, STEP, SHAPE)
    want = np.linalg.norm(grid_points(ORIGIN, STEP, SHAPE), axis=1) - 0.7
    check("cell (i, j, k) is at origin + (i, j, k) * step", float(np.abs(d - want).max()) < 1e-5)


if __name__ == "__main__":
    test_agreement()
    test_grid_beside_analytic()
    test_mesh()
    test_printability()
    test_voxelizer()
    test_grid_edits()
    test_gpu_grid_union()
    failed = _results.count(False)
    print(f"\n{len(_results) - failed}/{len(_results)} checks passed")
    sys.exit(1 if failed else 0)
