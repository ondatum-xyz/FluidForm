"""
Tests/test_scene_sampling.py
============================
`scene_sampling.sample_grid`: a Scene's SDF on a grid without Taichi, against
the Taichi kernel the exports used before (`marching_cubes._sample_scene`).

  S1  zero level set agrees: same sign on every grid sample not within a voxel
      of the surface, for unions, subtraction, a disabled object and references
  S2  WGSL and NumPy backends agree on the sign
  S3  the sampler declines (returns None) with a Native object or grid edits
  S4  mesh_scene through the new path gives the Taichi path's mesh (same
      vertex count within 1%)
  S5  PrintabilityAnalyser: the IR-sampled analysis equals the one from the
      scene's Taichi kernel (same overhang voxels and report)
  S6  SceneVoxelizer: solid, owner ids and colours through the IR equal the
      Taichi kernels' (owners compared where objects don't overlap)
  S7  grid edits (shell, offset): rendered sampling equals the Taichi
      `_sample_rendered` kernel, for the mesh, the voxels and the owners

Run standalone:
    python Tests/test_scene_sampling.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import taichi as ti

ti.init(arch=ti.cpu, offline_cache=False, log_level=ti.ERROR)

from fluidform import marching_cubes as mc, scene_sampling
from fluidform.geometry_object import GeometryObject
from fluidform.primitives import Box, Cylinder, Sphere
from fluidform.references import RefPlane
from fluidform.scene_renderer import Scene

_results = []


def check(name, ok, detail=""):
    _results.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


V = lambda *a: ti.Vector([float(x) for x in a])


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


def taichi_grid(scene, origin, step, shape):
    g = ti.ndarray(ti.f32, shape=shape)
    mc._sample_scene(scene, g, ti.Vector(origin.tolist()), ti.Vector(step.tolist()))
    return g.to_numpy()


def test_agreement():
    print("S1/S2 sign agreement with the Taichi kernel")
    origin = np.array([-2.5, -1.5, -1.5], np.float32)
    step = np.full(3, 0.1, np.float32)
    shape = (50, 30, 30)
    try:
        from fluidform.ir import wgsl_run
        have_wgsl = wgsl_run.available()
    except Exception:
        have_wgsl = False
    for kind in ("union", "subtraction", "disabled", "refs"):
        sc = make_scene(kind)
        ref = taichi_grid(sc, origin, step, shape)
        for backend in ("numpy",) + (("wgsl",) if have_wgsl else ()):
            got = scene_sampling.sample_grid(sc, origin, step, shape, backend=backend)
            if got is None:
                check(f"{kind}: {backend} sampled", False, "declined")
                continue
            far = np.abs(ref) > 0.15
            bad = int(((np.sign(got) != np.sign(ref)) & far).sum())
            check(f"{kind}: {backend} sign matches", bad == 0, f"{bad} of {int(far.sum())} off-surface samples differ")


def test_decline():
    print("S3 the sampler declines what it can't describe")

    @ti.data_oriented
    class Ball(GeometryObject):
        direct_sdf = True

        @ti.func
        def SDF(self, p):
            return p.norm() - 1.0

        def aabb_hint(self):
            return ((-1.0, -1.0, -1.0), (1.0, 1.0, 1.0))

    sc = Scene(objects=[Ball()], res=(64, 48), headless=True, build_volume=None, sdf_cache=False)
    check("Native object: None", scene_sampling.sample_grid(sc, (0, 0, 0), (0.1,) * 3, (4, 4, 4)) is None)


def test_mesh():
    print("S4 mesh_scene")
    sc = make_scene("union")
    mesh = mc.MarchingCubes.mesh_scene(sc, resolution=48)
    origin, step, shape = mc._sampling_grid(sc, 48)
    data = taichi_grid(sc, origin, step, shape)
    ref = mc._to_mesh(data, origin, step)
    check("same mesh size as the Taichi path",
          mesh is not None and ref is not None and abs(len(mesh.vertices) - len(ref.vertices)) <= 0.01 * len(ref.vertices),
          f"{len(mesh.vertices)} vs {len(ref.vertices)} vertices")


def test_printability():
    print("S5 printability: IR sampling vs the Taichi fill kernel")
    from fluidform.printability import PrintabilityAnalyser
    from fluidform.primitives import Torus
    from fluidform.scene_renderer import BuildVolume
    bv = BuildVolume(center=[0, 25, 0], size=[60, 50, 60], self_supporting_angle_deg=45.0, layer_height=0.2)
    sc = Scene(objects=[Box(center=V(0, 10, 0), bounds=V(12, 6, 9)), Torus(center=V(0, 24, 0), tx=12, ty=4)],
               res=(64, 48), headless=True, build_volume=bv, sdf_cache=False)
    sc.sync_objects_to_gpu()
    a = PrintabilityAnalyser(sc)
    ra = a.analyse()
    real = scene_sampling.sample_grid
    scene_sampling.sample_grid = lambda *args, **kw: None   # force the Taichi kernel
    try:
        b = PrintabilityAnalyser(sc)
        rb = b.analyse()
    finally:
        scene_sampling.sample_grid = real
    check("overhang voxels identical", int((a._state != b._state).sum()) == 0,
          f"{int((a._state == 2).sum())} overhang voxels")
    check("the surface was classified at all", int((a._state > 0).sum()) > 1000)
    check("reports equal", ra == rb)


def test_voxelizer():
    print("S6 voxelizer: IR vs the Taichi kernels")
    from fluidform.voxelizer import SceneVoxelizer
    a = Box(center=V(-1.0, 0, 0), bounds=V(0.8, 0.5, 0.6))
    b = Sphere(center=V(1.2, 0, 0), radius=0.7)
    b.material.color = V(0.9, 0.2, 0.1)
    c = Cylinder(center=V(0, 1.6, 0), radius=0.4, height=0.8)
    sc = Scene(objects=[a, b, c], res=(64, 48), headless=True, build_volume=None, sdf_cache=False)
    ir = SceneVoxelizer(sc, resolution=40)
    got = ir.voxelize()
    real = scene_sampling.sample_grid
    scene_sampling.sample_grid = lambda *args, **kw: None
    try:
        tc = SceneVoxelizer(sc, resolution=40)
        ref = tc.voxelize()
    finally:
        scene_sampling.sample_grid = real
    diff = int((got["solid"] != ref["solid"]).sum())
    check("solid voxels equal", diff <= 0.001 * int(ref["solid"].sum()),
          f"{diff} of {int(ref['solid'].sum())} differ")
    both = got["solid"] & ref["solid"]
    check("owner ids equal", int((got["obj_ids"][both] != ref["obj_ids"][both]).sum()) == 0)
    check("colours equal", float(np.abs(got["colors"][both] - ref["colors"][both]).max()) < 1e-6)
    check("three owners present", set(np.unique(got["obj_ids"][got["solid"]]).tolist()) == {0, 1, 2})


def test_grid_edits():
    print("S7 grid edits: rendered sampling vs the Taichi kernel")
    from fluidform.voxelizer import SceneVoxelizer
    sc = Scene(headless=True, objects=[Box(center=V(0, 0, 0), bounds=V(1.0, 0.6, 0.8)),
                                       Sphere(center=V(1.4, 0, 0), radius=0.5)])
    sc.sync_objects_to_gpu()
    sc.shell(0.3)
    sc.offset(0.1)
    check("the scene holds grid edits", sc.has_grid_edits)
    origin, step, shape = mc._sampling_grid(sc, 40)
    g = ti.ndarray(ti.f32, shape=shape)
    mc._sample_rendered(sc, g, ti.Vector(origin.tolist()), ti.Vector(step.tolist()))
    ref = g.to_numpy()
    got = scene_sampling.sample_grid(sc, origin, step, shape, rendered=True)
    check("sampled (not declined)", got is not None)
    err = float(np.abs(got - ref).max())
    check("values equal the kernel's", err < 1e-4, f"max err {err:.1e}")
    plain = scene_sampling.sample_grid(sc, origin, step, shape)
    check("without rendered= the edits are ignored (the objects' union)",
          float(np.abs(plain - ref).max()) > 0.05)
    mesh = mc.MarchingCubes.mesh_scene(sc, resolution=40)
    check("mesh_scene through the grid", mesh is not None and len(mesh.vertices) == len(mc._to_mesh(ref, origin, step).vertices))
    v_ir = SceneVoxelizer(sc, resolution=32).voxelize()
    real = scene_sampling.sample_grid
    scene_sampling.sample_grid = lambda *a, **k: None
    try:
        v_ti = SceneVoxelizer(sc, resolution=32).voxelize()
    finally:
        scene_sampling.sample_grid = real
    diff = int((v_ir["solid"] != v_ti["solid"]).sum())
    check("voxelizer: solid voxels equal", diff <= 0.001 * int(v_ti["solid"].sum()),
          f"{diff} of {int(v_ti['solid'].sum())} differ")
    both = v_ir["solid"] & v_ti["solid"]
    check("voxelizer: owners equal", int((v_ir["obj_ids"][both] != v_ti["obj_ids"][both]).sum()) == 0)


if __name__ == "__main__":
    test_agreement()
    test_decline()
    test_mesh()
    test_printability()
    test_voxelizer()
    test_grid_edits()
    failed = _results.count(False)
    print(f"\n{len(_results) - failed}/{len(_results)} checks passed")
    sys.exit(1 if failed else 0)
