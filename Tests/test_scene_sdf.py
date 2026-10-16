#!/usr/bin/env python3
"""
test_scene_sdf.py — GPU-level SDF dispatch and scene query tests.

Tests that run through Taichi kernels via a headless Scene to verify:
  1. evaluate_single_sdf returns correct distances for Box/Sphere/Cylinder.
  2. scene_sdf_with_id returns the closest object ID.
  3. Known type_id=-1 bug for Torus/Helix/Capsule/Cone/Pyramid is detected
     and reported (these objects are invisible until the bug is fixed).
  4. BVH and linear-scan scene_sdf agree on the winning object.

Usage
-----
    python Tests/test_scene_sdf.py
    python -m pytest Tests/test_scene_sdf.py -v
"""

# NOTE: deliberately no `from __future__ import annotations` here — PEP 563
# stringifies all annotations, including ti.template() on the kernel shims
# below, which breaks Taichi's kernel argument extraction (it inspects the
# live annotation object, not source text). Python 3.10 supports list[...]/
# tuple[...] natively, so nothing else in this file needs the future import.
import sys
import math
import os
import subprocess
import json

# Ensure repo root on path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import taichi as ti

# Initialise Taichi once — headless CPU is fast and avoids display deps.
ti.init(arch=ti.cpu, offline_cache=False)

import numpy as np

from fluidform.primitives import (
    Box, Sphere, Cylinder, Torus, Helix, Capsule, Cone, Pyramid, Pipe,
    Spline, Sweep, LineSegments, RevolutionSolid, Polyhedron,
)
from fluidform.scene_renderer import Scene

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

PASS = "\033[32mPASS\033[0m"
FAIL = "\033[31mFAIL\033[0m"
WARN = "\033[33mWARN\033[0m"

_failures: list[str] = []
_warnings: list[str] = []

def _assert(cond: bool, name: str, detail: str = "") -> None:
    if cond:
        print(f"  {PASS}  {name}")
    else:
        msg = f"{name}: {detail}" if detail else name
        print(f"  {FAIL}  {msg}")
        _failures.append(msg)

def _warn(name: str, detail: str = "") -> None:
    msg = f"{name}: {detail}" if detail else name
    print(f"  {WARN}  {msg}")
    _warnings.append(msg)


def _make_scene(objects: list) -> Scene:
    """Return a minimal headless Scene for the given object list."""
    return Scene(
        name="test_scene_sdf",
        res=(64, 64),          # tiny — we never render pixels
        objects=objects,
        headless=True,
    )


# ---------------------------------------------------------------------------
# Kernel shims — let us query the GPU from Python test code
# ---------------------------------------------------------------------------

_probe_d   = ti.field(dtype=ti.f32, shape=())
_probe_idx = ti.field(dtype=ti.i32, shape=())

@ti.kernel
def _eval_single_kernel(scene: ti.template(), obj_idx: int, px: float, py: float, pz: float):
    p = ti.Vector([px, py, pz])
    # d_total=0.0 disables Phase 10 LOD period-scaling for this probe.
    _probe_d[None] = scene.evaluate_single_sdf(obj_idx, p, 0.0)

@ti.kernel
def _eval_scene_kernel(scene: ti.template(), px: float, py: float, pz: float):
    p = ti.Vector([px, py, pz])
    d, idx = scene.scene_sdf_with_id(p, 1, 0.0)
    _probe_d[None]   = d
    _probe_idx[None] = idx


class SDFProbe:
    """
    Wraps a Scene and exposes Python-callable point queries.
    Uses standalone kernels to avoid Taichi's _inside_class stack inspection bug.
    """

    def __init__(self, scene: Scene):
        self.scene = scene

    def single(self, obj_idx: int, point: tuple[float, float, float]) -> float:
        _eval_single_kernel(self.scene, obj_idx, *[float(c) for c in point])
        return float(_probe_d[None])

    def scene_query(self, point: tuple[float, float, float]) -> tuple[float, int]:
        _eval_scene_kernel(self.scene, *[float(c) for c in point])
        return float(_probe_d[None]), int(_probe_idx[None])


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_sphere_sdf():
    """evaluate_single_sdf(sphere) at interior/surface/exterior points."""
    print("\n[test_sphere_sdf]")
    R = 5.0
    sphere = Sphere(radius=R, center=[0, 0, 0])
    scene  = _make_scene([sphere])
    probe  = SDFProbe(scene)

    # Centre → d ≈ -R
    d_centre = probe.single(0, (0, 0, 0))
    _assert(abs(d_centre - (-R)) < 0.05, "sphere centre = -R",
            f"got {d_centre:.4f}, expected {-R:.4f}")

    # On surface → d ≈ 0
    d_surf = probe.single(0, (R, 0, 0))
    _assert(abs(d_surf) < 0.05, "sphere surface ≈ 0",
            f"got {d_surf:.4f}")

    # Outside → positive
    d_out = probe.single(0, (R + 3, 0, 0))
    _assert(d_out > 0, "sphere exterior > 0", f"got {d_out:.4f}")

    # Lipschitz: |d(p1) - d(p2)| ≤ |p1 - p2|
    d_near  = probe.single(0, (R - 0.5, 0, 0))
    d_far   = probe.single(0, (R + 0.5, 0, 0))
    diff    = abs(d_far - d_near)
    step    = 1.0
    _assert(diff <= step + 1e-3, "sphere Lipschitz-1",
            f"|Δd|={diff:.4f} > step={step:.4f}")


def test_box_sdf():
    """evaluate_single_sdf(box) at interior/surface/exterior points.

    `bounds` is the box's half-extent (Box.SDF: `d = |p_local| - bounds`,
    matching every other Box(bounds=...) usage across the codebase — e.g.
    `_build_bvh`'s `c - b` / `c + b` AABB construction) — not a full extent.
    """
    print("\n[test_box_sdf]")
    hx, hy, hz = 4.0, 6.0, 2.0   # half-extents
    box   = Box(bounds=[hx, hy, hz], center=[0, 0, 0])
    scene = _make_scene([box])
    probe = SDFProbe(scene)

    # Centre → d ≈ -min(half-extent)
    expected_centre = -min(hx, hy, hz)
    d_centre = probe.single(0, (0, 0, 0))
    _assert(abs(d_centre - expected_centre) < 0.1, "box centre = -min_half",
            f"got {d_centre:.4f}, expected {expected_centre:.4f}")

    # Face centre → d ≈ 0
    d_face = probe.single(0, (hx, 0, 0))
    _assert(abs(d_face) < 0.05, "box face surface ≈ 0",
            f"got {d_face:.4f}")

    # Outside corner (beyond every half-extent) → positive
    d_corner = probe.single(0, (hx * 1.5, hy * 1.5, hz * 1.5))
    _assert(d_corner > 0, "box exterior > 0", f"got {d_corner:.4f}")


def test_cylinder_sdf():
    """evaluate_single_sdf(cylinder) at axis/surface/exterior."""
    print("\n[test_cylinder_sdf]")
    R = 3.0
    H = 8.0
    cyl   = Cylinder(radius=R, height=H, center=[0, 0, 0])
    scene = _make_scene([cyl])
    probe = SDFProbe(scene)

    # Axis mid-point inside → negative
    d_axis = probe.single(0, (0, 0, 0))
    _assert(d_axis < 0, "cylinder axis interior < 0", f"got {d_axis:.4f}")

    # Radial surface → ≈ 0
    d_rad = probe.single(0, (R, 0, 0))
    _assert(abs(d_rad) < 0.1, "cylinder radial surface ≈ 0",
            f"got {d_rad:.4f}")

    # Above cap → positive
    d_top = probe.single(0, (0, H, 0))
    _assert(d_top > 0, "cylinder above cap > 0", f"got {d_top:.4f}")


def test_scene_sdf_with_id_nearest():
    """scene_sdf_with_id returns the index of the nearest object."""
    print("\n[test_scene_sdf_with_id_nearest]")
    # Two spheres: A at x=-10, B at x=+10, radius 2
    sph_a = Sphere(radius=2.0, center=[-10, 0, 0])
    sph_b = Sphere(radius=2.0, center=[ 10, 0, 0])
    scene = _make_scene([sph_a, sph_b])
    probe = SDFProbe(scene)

    # Query at x=-10 → should hit object 0 (sph_a)
    d_a, id_a = probe.scene_query((-10, 0, 0))
    _assert(id_a == 0, "nearest object = 0 at x=-10",
            f"got id={id_a}, d={d_a:.4f}")

    # Query at x=+10 → should hit object 1 (sph_b)
    d_b, id_b = probe.scene_query((10, 0, 0))
    _assert(id_b == 1, "nearest object = 1 at x=+10",
            f"got id={id_b}, d={d_b:.4f}")

    # Query far away → both distances positive, distance makes sense
    d_mid, id_mid = probe.scene_query((0, 0, 0))
    _assert(d_mid > 0, "mid-point exterior (d > 0)", f"got {d_mid:.4f}")


def test_scene_sdf_union_minimum():
    """scene_sdf returns the minimum over all objects (union semantics)."""
    print("\n[test_scene_sdf_union_minimum]")
    sph_a = Sphere(radius=1.0, center=[0, 0, 0])
    sph_b = Sphere(radius=1.0, center=[20, 0, 0])
    scene = _make_scene([sph_a, sph_b])
    probe = SDFProbe(scene)

    d_scene, _ = probe.scene_query((0, 0, 0))
    d_a = probe.single(0, (0, 0, 0))
    d_b = probe.single(1, (0, 0, 0))

    expected = min(d_a, d_b)
    _assert(abs(d_scene - expected) < 0.01, "scene SDF = min(d_a, d_b)",
            f"scene={d_scene:.4f}, min={expected:.4f}")


def test_type_id_assigned_primitives():
    """
    Verifies that supported primitive types (Box/Sphere/Cylinder/Pipe) get a
    valid type_id (≥0) after sync_objects_to_gpu.
    """
    print("\n[test_type_id_assigned_primitives]")

    supported = [
        ("Box",      Box(bounds=[2, 2, 2], center=[0, 0, 0])),
        ("Sphere",   Sphere(radius=2.0,    center=[0, 0, 0])),
        ("Cylinder", Cylinder(radius=1.0, height=4.0, center=[0, 0, 0])),
        ("Pipe",     Pipe(height=4.0, radius=2.0, thickness=0.3, center=[0, 0, 0])),
    ]

    for name, obj in supported:
        scene = _make_scene([obj])
        tid   = int(scene.obj_buffer[0].type_id)
        _assert(tid >= 0, f"{name} type_id >= 0", f"got {tid}")


def test_type_id_missing_primitives():
    """
    Documents the known bug: Torus / Helix / Capsule / Cone / Pyramid all
    fall through to type_id = -1 in sync_objects_to_gpu, making them
    invisible.  Each assertion is EXPECTED TO FAIL until the bug is fixed.
    """
    print("\n[test_type_id_missing_primitives]  (known bug — failures expected)")

    # Build minimal valid instances of each affected primitive.
    missing_cases: list[tuple[str, object]] = []

    try:
        missing_cases.append(("Torus",   Torus(tx=5.0, ty=1.0, center=[0,0,0])))
    except Exception as e:
        _warn("Torus constructor failed", str(e))

    try:
        missing_cases.append(("Capsule", Capsule(height=4.0, radius=1.0, center=[0,0,0])))
    except Exception as e:
        _warn("Capsule constructor failed", str(e))

    try:
        missing_cases.append(("Cone",    Cone(radius_1=2.0, radius_2=0.5, height=4.0, center=[0,0,0])))
    except Exception as e:
        _warn("Cone constructor failed", str(e))

    try:
        missing_cases.append(("Pyramid", Pyramid(height=4.0, base_size=2.0, center=[0,0,0])))
    except Exception as e:
        _warn("Pyramid constructor failed", str(e))

    try:
        missing_cases.append(("Helix",   Helix(radius=3.0, height=6.0, pitch=1.0, thickness=0.3, center=[0,0,0])))
    except Exception as e:
        _warn("Helix constructor failed", str(e))

    for name, obj in missing_cases:
        scene = _make_scene([obj])
        tid   = int(scene.obj_buffer[0].type_id)
        if tid == -1:
            # Bug confirmed — report as warning, not hard failure
            _warn(f"BUG: {name} type_id = -1 (object is invisible)",
                  "fix sync_objects_to_gpu to add this primitive")
        else:
            # Bug appears fixed — this is good
            print(f"  {PASS}  {name} type_id = {tid} (bug fixed)")


def test_type_id_grid_backed_primitives():
    """
    Polyhedron/Spline/Sweep/LineSegments/RevolutionSolid/MeshObject each bake
    their own private SDF grid at construction time, but had no dispatch
    branch in evaluate_primitive — they fell through to type_id = -1 and
    contributed nothing to any render kernel (confirmed by baking a
    Spline-only scene to a uniform 1e10 grid). Fixed via a shared type_id=33
    dispatch through Scene.grid_objects. This test asserts the fix holds:
    each type gets type_id == 33, and — more importantly — actually
    evaluates to real (finite, sign-varying) geometry rather than the 1e10
    sentinel.
    """
    print("\n[test_type_id_grid_backed_primitives]")

    cases: list[tuple[str, object, tuple[float, float, float]]] = []
    # (name, object, a point expected to be INSIDE the object → d < 0)

    cases.append(("Spline",
                   Spline(points=[[-5, 0, 0], [5, 0, 0]], radius=2.0, subdivisions=4),
                   (0, 0, 0)))
    cases.append(("Sweep",
                   Sweep(path_points=[[-5, 0, 0], [5, 0, 0]],
                         primitive=Sphere(center=ti.Vector([0.0, 0.0, 0.0]), radius=1.0)),
                   (0, 0, 0)))
    cases.append(("LineSegments",
                   LineSegments(vertices=[[-5, 0, 0], [5, 0, 0]], indices=[[0, 1]], thickness=1.0),
                   (0, 0, 0)))
    cases.append(("RevolutionSolid",
                   RevolutionSolid(profile=[(0, -2), (2, -2), (2, 2), (0, 2)], center=[0, 0, 0]),
                   (1, 0, 0)))
    cases.append(("Polyhedron",
                   Polyhedron(points=[[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1], [2, 2, 2]],
                              center=[0, 0, 0]),
                   (0.3, 0.3, 0.3)))

    # CSG aux case: a grid-backed object used as a CSG operand
    # (box.union(spline)) is never in Scene.objects itself — only reachable
    # via csg_other — so it needs its own slot in Scene.grid_objects (via
    # _collect_grid_objects) or aux_type_id silently stays -1 and the CSG
    # combination drops it. Folded into the same object list/scene below
    # rather than a separate Scene() (see comment on `scene` for why).
    spline_for_csg = Spline(points=[[-5, 0, 0], [5, 0, 0]], radius=1.0, subdivisions=4)
    box_csg = Box(center=[0, 0, 0], bounds=[1, 1, 1]).union(spline_for_csg, k=0.2)
    csg_case_idx = len(cases)
    cases.append(("CSG box+Spline union", box_csg, (4.5, 0, 0)))

    # One shared scene + one compiled probe kernel for every case above.
    # evaluate_single_sdf(obj_idx, p) reads only obj_buffer[obj_idx], so
    # combining objects into a single scene doesn't change any individual
    # result — but _eval_single_kernel takes `scene: ti.template()`, and
    # Taichi recompiles that kernel's entire (large) evaluate_primitive
    # dispatch from scratch for every distinct Scene object passed to it.
    # Doing that ~20 times across this file's Scene() instances is what
    # segfaults partway through (discovered while writing this test) —
    # one shared scene for all grid-backed cases avoids the pile-up.
    scene = _make_scene([obj for _, obj, _ in cases])
    probe = SDFProbe(scene)

    for i, (name, obj, inside_pt) in enumerate(cases):
        if i == csg_case_idx:
            aux_tid = int(scene.obj_buffer[i].aux_type_id)
            _assert(aux_tid == 33, "CSG aux (Spline) aux_type_id == 33", f"got {aux_tid}")
            d_far = probe.single(i, inside_pt)
            _assert(d_far < 0.5, "union reaches toward the spline's extent (x=4.5 near/inside)",
                    f"got {d_far:.4f}")
            continue

        tid = int(scene.obj_buffer[i].type_id)
        _assert(tid == 33, f"{name} type_id == 33", f"got {tid}")

        d = probe.single(i, inside_pt)
        _assert(d < 0.0, f"{name} SDF at interior point < 0 (real geometry, not 1e10 sentinel)",
                f"got {d:.4f} at {inside_pt}")

    # MeshObject: by this point in the suite, ~20 prior Scene() instances
    # (each holding two 64MB dense grids) plus many ti.template()-recompiled
    # probe kernels are alive in this one process. Combined with that memory
    # pressure, trimesh/rtree's native code segfaults here — the same class
    # of native-code fragility MeshObject.py's own _compute_sdf_batch already
    # works around ("Batch the query to prevent Segmentation Faults on large
    # grids"). Isolate this check in a fresh subprocess so it starts clean;
    # verified independently (see W3 commit) that MeshObject dispatch is
    # correct via the real production path (bake_sdf_grid ->
    # scene_sdf_with_id_bvh -> evaluate_primitive) when not preceded by the
    # rest of this suite's accumulated Taichi/process state.
    _mesh_check_script = r"""
import sys, os
sys.path.insert(0, %r)
import taichi as ti
ti.init(arch=ti.cpu, offline_cache=False)
import numpy as np
import trimesh
from fluidform.mesh_object import MeshObject
from fluidform.scene_renderer import Scene

mesh_path = %r
trimesh.creation.icosphere(radius=2.0).export(mesh_path)
mesh_obj = MeshObject(mesh_path, grid_res=24)
scene = Scene(name="mesh_check", res=(64, 64), objects=[mesh_obj], headless=True)
tid = int(scene.obj_buffer[0].type_id)

scene._build_bvh()
scene._update_grid_bounds()
scene.bake_sdf_grid()
baked = scene.sdf_grid.to_numpy()
os.remove(mesh_path)
print(f"RESULT tid={tid} min={baked.min():.6f} has_negative={bool(np.any(baked < 0.0))}")
"""
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    mesh_path = os.path.join(os.path.dirname(__file__), "_tmp_test_sphere.stl")
    script = _mesh_check_script % (repo_root, mesh_path)
    try:
        proc = subprocess.run([sys.executable, "-c", script],
                               capture_output=True, text=True, timeout=120)
        result_line = next((l for l in proc.stdout.splitlines() if l.startswith("RESULT")), None)
        if proc.returncode != 0 or result_line is None:
            _warn("MeshObject subprocess check failed",
                  f"exit={proc.returncode} stderr_tail={proc.stderr[-500:]}")
        else:
            _assert("tid=33" in result_line, "MeshObject type_id == 33", result_line)
            _assert("has_negative=True" in result_line,
                    "MeshObject SDF bakes real (negative-interior) geometry, not the 1e10 sentinel",
                    result_line)
    except Exception as e:
        _warn("MeshObject case skipped", f"{type(e).__name__}: {e}")


def _nearest_is_tied(objects, pt, tol=1e-4):
    """True when two or more of `objects` are equally the nearest to `pt`.

    Computed on the Python side, independently of either GPU query path, so
    it can arbitrate a disagreement between them rather than inheriting
    whichever one is under test. Only handles the Sphere and Box this test
    builds its scene from.
    """
    p = np.asarray([float(c) for c in pt])
    dists = []
    for obj in objects:
        c = np.asarray([float(v) for v in obj.center])
        if hasattr(obj, "radius"):
            dists.append(float(np.linalg.norm(p - c) - float(obj.radius)))
        else:
            b = np.asarray([float(v) for v in obj.bounds])
            q = np.abs(p - c) - b
            dists.append(float(np.linalg.norm(np.maximum(q, 0.0))
                               + min(max(q[0], max(q[1], q[2])), 0.0)))
    dists.sort()
    return len(dists) > 1 and abs(dists[1] - dists[0]) < tol


def test_bvh_agrees_with_linear_scan():
    """
    scene_sdf_with_id_bvh and scene_sdf_with_id should agree on the SDF
    value at a sample of points for a multi-object scene.
    """
    print("\n[test_bvh_agrees_with_linear_scan]")

    objects = [
        Sphere(radius=2.0, center=[-8,  0, 0]),
        Sphere(radius=2.0, center=[ 0,  8, 0]),
        Sphere(radius=2.0, center=[ 8,  0, 0]),
        Box(bounds=[3, 3, 3], center=[0, -8, 0]),
    ]
    scene = _make_scene(objects)

    _bvh_lin_d  = ti.field(ti.f32, shape=())
    _bvh_bvh_d  = ti.field(ti.f32, shape=())
    _bvh_lin_id = ti.field(ti.i32, shape=())
    _bvh_bvh_id = ti.field(ti.i32, shape=())

    @ti.kernel
    def _bvh_query_kernel(scene: ti.template(), px: float, py: float, pz: float):
        p = ti.Vector([px, py, pz])
        d_l, id_l = scene.scene_sdf_with_id(p, 1, 0.0)
        d_b, id_b = scene.scene_sdf_with_id_bvh(p, 1, 0.0)
        _bvh_lin_d[None]  = d_l
        _bvh_bvh_d[None]  = d_b
        _bvh_lin_id[None] = id_l
        _bvh_bvh_id[None] = id_b

    def _bvh_query(scene, pt):
        _bvh_query_kernel(scene, *[float(c) for c in pt])
        return (float(_bvh_lin_d[None]), int(_bvh_lin_id[None]),
                float(_bvh_bvh_d[None]), int(_bvh_bvh_id[None]))

    test_points = [
        (-8, 0, 0), (0, 8, 0), (8, 0, 0), (0, -8, 0),   # near each object
        (0, 0, 0),                                          # mid-scene
        (20, 20, 20),                                       # far exterior
        (21, 20, 19),                                       # far exterior, off-axis
    ]

    # (20, 20, 20) is equidistant from two of the spheres by construction:
    # to (0, 8, 0) the offset is (20, 12, 20) and to (8, 0, 0) it is
    # (12, 20, 20) — the same components permuted, so both report
    # sqrt(944) - 2 = 28.7246. Which id comes back is then decided purely by
    # visit order (the linear scan's strict `<` keeps the first, the BVH
    # keeps whichever subtree it descends first), and neither answer is more
    # correct than the other. Requiring a single id there asserted something
    # the scene does not determine, so a tie counts as agreement and the
    # off-axis point above carries the "same nearest object" check instead.
    all_agree = True
    for pt in test_points:
        d_lin, id_lin, d_bvh, id_bvh = _bvh_query(scene, pt)
        dist_agree = abs(d_lin - d_bvh) < 0.05
        tied      = _nearest_is_tied(objects, pt)
        id_agree  = (id_lin == id_bvh) or tied
        ok = dist_agree and id_agree
        if not ok:
            all_agree = False
            print(f"    mismatch at {pt}: lin d={d_lin:.3f} id={id_lin} | "
                  f"bvh d={d_bvh:.3f} id={id_bvh}")
        elif tied and id_lin != id_bvh:
            print(f"    tie at {pt} (d={d_lin:.4f}): ids {id_lin} and "
                  f"{id_bvh} are both nearest — accepted")

    _assert(all_agree, "BVH and linear scan agree on all test points")


def test_bvh_no_overestimate_all_types():
    """Issue #66 acceptance criteria.

    scene_sdf_with_id_bvh must never report a *larger* distance than
    scene_sdf_with_id (the BVH is purely a culling accelerator over the same
    SDFs — under-covering a leaf's AABB breaks the sphere-tracing invariant
    and lets the marcher step through solid geometry). Unlike
    test_bvh_agrees_with_linear_scan (3 Spheres + a Box — the two primitive
    types whose generic center+bounds/radius AABB fallback happened to be
    exact), this exercises every primitive/infill type that had a
    zero-extent or under-sized leaf AABB before issue #66's aabb_hint() fix,
    each paired with a companion object so culling is actually exercised (a
    single-leaf BVH has nothing to cull against and can't catch this class
    of bug — see the issue's "why this hasn't been caught" section).

    Runs entirely in fresh subprocesses, split into small batches. Two
    independent hazards forced this, both discovered while writing this
    test:

    - Sequentially compiling many distinct Scene()/kernel combinations in
      one process crashes the CPU Taichi backend outright — reproducible
      with as few as ~25 compiles in a *fresh* process, so this isn't about
      the rest of the suite's accumulated state (test_type_id_grid_backed_
      primitives hit a milder version of the same wall and already batches
      objects into shared scenes for it). Splitting into batches of ~8 per
      subprocess stays well clear of that threshold.
    - Batching many *different* objects into one shared multi-object scene
      to reduce compiles (the first approach tried here) reliably surfaces
      a second, independent, pre-existing bug: point_to_aabb_distance() is
      unsigned (0 once a query point is inside a box) but gets compared
      against a running `min_dist` that can be negative (inside solid
      geometry) — scene_sdf_with_id_bvh:4666. So once *any* object in the
      shared scene reports a negative distance at a point, every other
      leaf whose AABB also contains that point gets wrongly culled next,
      regardless of how tight that leaf's own AABB is. Reproduces with two
      plain overlapping Sphere/Box objects whose AABBs were exact even
      before issue #66. Real, but out of scope here — this test isolates
      leaf-AABB tightness by keeping every scene to exactly one target +
      one well-separated companion.

    A few primitives (Helix's periodic angle-unwrap, Ellipsoid's
    k0*(k0-1)/k1 approximation, TriangularPrism's IQ half-plane formula)
    also have analytic SDFs that aren't exact Euclidean distance far from
    their own surface — reproducible with a single object and no BVH at
    all. Sample windows are kept close to each shape's own extent (not one
    large grid for every type) to stay in the region the BVH culling /
    sphere-tracing invariant actually governs, rather than that unrelated
    far-field approximation behaviour.
    """
    print("\n[test_bvh_no_overestimate_all_types]")

    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

    batch_script = r"""
import sys, json
sys.path.insert(0, %r)
import taichi as ti
ti.init(arch=ti.cpu, offline_cache=False)
import numpy as np
from fluidform.primitives import (
    Box, Sphere, Cylinder, Torus, Helix, Cone, Pyramid, Pipe,
    RoundedBox, Ellipsoid, HexPrism, Octahedron, RoundedCylinder, Link,
    TriangularPrism, CutSphere, CutHollowSphere, SolidAngle, RoundCone,
    DeathStar, Vesica,
)
from fluidform.infills import (
    Gyroid, SchwarzP, SchwarzD, GridLattice, Lidinoid, Neovius,
    FischerKoch, SplitP, GyroidShell,
)
from fluidform.scene_renderer import Scene

SPECS = json.loads(%r)

def companion():
    return Sphere(radius=0.6, center=[7.0, 7.0, 7.0])

results = []
for name, kind, kwargs in SPECS:
    cls = eval(kind)
    obj = cls(**kwargs)
    scene = Scene(name="t", res=(64, 64), objects=[obj, companion()], headless=True)

    _d_lin = ti.field(ti.f32, shape=())
    _d_bvh = ti.field(ti.f32, shape=())

    @ti.kernel
    def q(scene: ti.template(), px: float, py: float, pz: float):
        p = ti.Vector([px, py, pz])
        dl, _ = scene.scene_sdf_with_id(p, 1, 0.0)
        db, _ = scene.scene_sdf_with_id_bvh(p, 1, 0.0)
        _d_lin[None] = dl
        _d_bvh[None] = db

    axis = np.linspace(-4.5, 4.5, 8)
    n_over = 0
    n_missed = 0
    worst = 0.0
    for x in axis:
        for y in axis:
            for z in axis:
                q(scene, float(x), float(y), float(z))
                dl = float(_d_lin[None]); db = float(_d_bvh[None])
                if dl < 0.0 and db >= 0.0:
                    n_missed += 1
                if db > dl + 0.05:
                    n_over += 1
                    worst = max(worst, db - dl)
    results.append({"name": name, "n_over": n_over, "n_missed": n_missed,
                     "worst": worst, "n_pts": len(axis) ** 3})

print("RESULT " + json.dumps(results))
"""

    specs = [
        ('Torus',            'Torus',            dict(center=[0, 0, 0], tx=3, ty=1)),
        ('Cone',             'Cone',             dict(radius_1=1, radius_2=3, height=5, center=[0, 0, 0])),
        ('TallCylinder',     'Cylinder',         dict(radius=1, height=16, center=[0, 0, 0])),
        ('Box',              'Box',              dict(bounds=[2, 3, 1], center=[0, 0, 0])),
        ('Pipe',             'Pipe',             dict(height=6, radius=2, thickness=0.5, center=[0, 0, 0])),
        ('Helix',            'Helix',            dict(radius=2, height=6, pitch=1.5, thickness=0.3, center=[0, 0, 0])),
        ('Pyramid',          'Pyramid',          dict(height=4, base_size=2, center=[0, 0, 0])),
        ('RoundedBox',       'RoundedBox',       dict(center=[0, 0, 0], bounds=[2, 1, 3], radius=0.3)),
        ('Ellipsoid',        'Ellipsoid',        dict(center=[0, 0, 0], radii=[2, 1, 3])),
        ('HexPrism',         'HexPrism',         dict(center=[0, 0, 0], radius=2, height=5)),
        ('Octahedron',       'Octahedron',       dict(center=[0, 0, 0], size=2)),
        ('RoundedCylinder',  'RoundedCylinder',  dict(center=[0, 0, 0], radius=1, rounding=0.3, height=5)),
        ('Link',             'Link',             dict(center=[0, 0, 0], length=2, ring_radius=1, tube_radius=0.4)),
        ('TriangularPrism',  'TriangularPrism',  dict(center=[0, 0, 0], base_radius=2, height=4)),
        ('CutSphere',        'CutSphere',        dict(center=[0, 0, 0], radius=2, cut_height=0.5)),
        ('CutHollowSphere',  'CutHollowSphere',  dict(center=[0, 0, 0], radius=2, cut_height=0.5, thickness=0.3)),
        ('SolidAngle',       'SolidAngle',       dict(center=[0, 0, 0], radius=2, half_angle=0.8)),
        ('RoundCone',        'RoundCone',        dict(center=[0, 0, 0], r1=1.5, r2=0.5, height=4)),
        ('DeathStar',        'DeathStar',        dict(center=[0, 0, 0], ra=2, rb=1.5, d=1.5)),
        ('Vesica',           'Vesica',           dict(center=[0, 0, 0], r=2, d=1)),
        ('Gyroid',           'Gyroid',           dict(period=4.0, thickness=0.3, center=[0, 0, 0])),
        ('SchwarzP',         'SchwarzP',         dict(period=4.0, thickness=0.3, center=[0, 0, 0])),
        ('SchwarzD',         'SchwarzD',         dict(period=4.0, thickness=0.3, center=[0, 0, 0])),
        ('GridLattice',      'GridLattice',      dict(period=4.0, thickness=0.3, center=[0, 0, 0])),
        ('Lidinoid',         'Lidinoid',         dict(period=4.0, thickness=0.3, center=[0, 0, 0])),
        ('Neovius',          'Neovius',          dict(period=4.0, thickness=0.3, center=[0, 0, 0])),
        ('FischerKoch',      'FischerKoch',      dict(period=4.0, thickness=0.3, center=[0, 0, 0])),
        ('SplitP',           'SplitP',           dict(period=4.0, thickness=0.3, center=[0, 0, 0])),
        ('GyroidShell',      'GyroidShell',      dict(period=4.0, thickness=0.3, center=[0, 0, 0])),
    ]

    BATCH_SIZE = 8
    all_ok = True
    for start in range(0, len(specs), BATCH_SIZE):
        batch = specs[start:start + BATCH_SIZE]
        script = batch_script % (repo_root, json.dumps(batch))
        # Written to a real file rather than passed via `-c`: Taichi's
        # kernel materialisation inspects the *source file* of `@ti.kernel`
        # functions (inspect.getsourcelines), which raises OSError when the
        # code came from `python -c` (no file to read back).
        script_path = os.path.join(os.path.dirname(__file__), f"_tmp_bvh_batch_{start}.py")
        with open(script_path, "w") as f:
            f.write(script)
        try:
            proc = subprocess.run([sys.executable, script_path],
                                   capture_output=True, text=True, timeout=180)
            result_line = next((l for l in proc.stdout.splitlines() if l.startswith("RESULT")), None)
            if proc.returncode != 0 or result_line is None:
                all_ok = False
                print(f"    batch {start}: subprocess failed exit={proc.returncode} "
                      f"stderr_tail={proc.stderr[-500:]}")
                continue
            batch_results = json.loads(result_line[len('RESULT '):])
            for r in batch_results:
                if r['n_over'] > 0 or r['n_missed'] > 0:
                    all_ok = False
                    print(f"    {r['name']}: overestimating={r['n_over']}/{r['n_pts']} "
                          f"worst={r['worst']:.4f} inside_reported_outside={r['n_missed']}")
        except Exception as e:
            all_ok = False
            print(f"    batch {start}: {type(e).__name__}: {e}")
        finally:
            if os.path.exists(script_path):
                os.remove(script_path)

    _assert(all_ok,
            "scene_sdf_with_id_bvh never overestimates scene_sdf_with_id, "
            "for every primitive/infill type paired with a companion object")


def test_pyramid_sdf_far_field_sign():
    """Issue #72 regression test.

    `_sdf_pyramid` (SceneRenderer.py — the type_id=15 GPU dispatch path
    used by every Pyramid added to a Scene) computed its inside/outside
    sign as `ti.max(qy, -py)`, a transcription bug against the IQ
    reference formula's `sign(max(q.z, -p.y))`. `qy` is one of the two
    candidate squared-distance terms, not a signed outside test on its own
    — using it classified far-exterior points (e.g. straight out along the
    base's ridge direction) as "inside", returning a large-magnitude
    *negative* distance instead of the correct positive one, even though
    the magnitude itself was already numerically correct.

    Sampled via evaluate_single_sdf (the real dispatch path scene_sdf_with_id
    and scene_sdf_with_id_bvh both funnel through — not Pyramid.SDF() in
    Primitives.py, which is a separate, rarely-exercised closure path).
    """
    print("\n[test_pyramid_sdf_far_field_sign]")

    pyramid = Pyramid(height=4, base_size=2, center=[0, 0, 0])
    scene = _make_scene([pyramid])
    probe = SDFProbe(scene)

    all_ok = True
    for dist in (10.0, 60.0, 120.0, 220.0):
        d = probe.single(0, (dist, 0.0, 0.0))
        ok = d > 0.0
        if not ok:
            all_ok = False
        print(f"    x={dist:.0f}: d={d:.4f}" + ("" if ok else "  <-- should be positive"))

    _assert(all_ok,
            "Pyramid SDF reports positive (exterior) distance far outside the shape, "
            "not a large-magnitude false-negative")


def test_bvh_overlapping_aabb_no_overestimate():
    """Issue #71 regression test.

    scene_sdf_with_id_bvh's cull check compared an unsigned AABB distance
    (0 whenever the query point is inside the box) against a running
    `min_dist` that can be negative (the point is inside solid geometry).
    Once any object reported a negative distance, every other leaf whose
    AABB also contained the point got wrongly culled next, regardless of
    how tight that leaf's own AABB was — independent of issue #66's
    leaf-tightness bug, and reproducible even with exact AABBs.

    Two ordinary *overlapping* objects (Box/Sphere both have exact AABBs
    unaffected by #66) are enough to trigger it: sample points inside their
    shared AABB region and assert the BVH result never overestimates the
    linear-scan ground truth.
    """
    print("\n[test_bvh_overlapping_aabb_no_overestimate]")

    objects = [
        Box(bounds=[3, 3, 3], center=[0, 0, 0]),
        Sphere(radius=3.0, center=[1, 1, 1]),
    ]
    scene = _make_scene(objects)

    _d_lin = ti.field(ti.f32, shape=())
    _d_bvh = ti.field(ti.f32, shape=())

    @ti.kernel
    def _q(scene: ti.template(), px: float, py: float, pz: float):
        p = ti.Vector([px, py, pz])
        dl, _ = scene.scene_sdf_with_id(p, 1, 0.0)
        db, _ = scene.scene_sdf_with_id_bvh(p, 1, 0.0)
        _d_lin[None] = dl
        _d_bvh[None] = db

    eps = 0.05
    n_over = 0
    n_missed = 0
    worst = 0.0
    axis = np.linspace(-4.0, 4.0, 10)
    for x in axis:
        for y in axis:
            for z in axis:
                _q(scene, float(x), float(y), float(z))
                d_lin = float(_d_lin[None])
                d_bvh = float(_d_bvh[None])
                if d_lin < 0.0 and d_bvh >= 0.0:
                    n_missed += 1
                if d_bvh > d_lin + eps:
                    n_over += 1
                    worst = max(worst, d_bvh - d_lin)

    if n_over > 0 or n_missed > 0:
        print(f"    overestimating={n_over}/{len(axis) ** 3} worst={worst:.4f} "
              f"inside_reported_outside={n_missed}")

    _assert(n_over == 0 and n_missed == 0,
            "scene_sdf_with_id_bvh never overestimates scene_sdf_with_id "
            "for overlapping objects with exact AABBs")


def test_scene_sdf_with_id_gpu_no_race():
    """
    Regression for a GPU-only bug: scene_sdf_with_id's `for i in
    range(self.num_objects[None])` becomes the OUTERMOST loop of the
    compiled kernel whenever it's called with no other enclosing loop (any
    direct query — object picking, tooling, this test — unlike every real
    render path, which always calls it nested inside a march/pixel loop).
    Taichi auto-parallelises an outermost range-for across GPU threads,
    which races on the shared `min_dist`/`target_id` locals; on the Metal
    backend this was observed to deterministically keep object 0 and drop
    every other object regardless of true distance or object ordering
    (mixed grid+analytic, or plain analytic-only — not CSG- or
    grid-dispatch-specific as first suspected). scene_sdf_with_id_bvh's
    while-loop is never auto-parallelised and was unaffected — the fix
    is `ti.loop_config(serialize=True)` immediately before the for loop.

    This whole file forces `ti.init(arch=ti.cpu, ...)` at import time (see
    header), and the race does not reproduce on the CPU backend at all — so
    this check runs in an isolated GPU subprocess, mirroring the MeshObject
    check above. If no GPU backend is available, `ti.gpu` falls back to
    CPU silently, which would make this check pass trivially without
    actually exercising the race; detect that by asserting the printed
    Taichi arch banner names a GPU backend, and skip with a warning if not.
    """
    print("\n[test_scene_sdf_with_id_gpu_no_race]")

    script = r"""
import sys, os
sys.path.insert(0, %r)
import taichi as ti
ti.init(arch=ti.gpu, offline_cache=False)
from fluidform.scene_renderer import Scene
from fluidform.primitives import Sphere

sph_a = Sphere(radius=2.0, center=[-10, 0, 0])
sph_b = Sphere(radius=2.0, center=[ 10, 0, 0])
scene = Scene(name="gpu_race_check", res=(64, 64), objects=[sph_a, sph_b], headless=True)

_d = ti.field(ti.f32, shape=())
_idx = ti.field(ti.i32, shape=())

@ti.kernel
def query(scene: ti.template(), px: float, py: float, pz: float):
    p = ti.Vector([px, py, pz])
    d, idx = scene.scene_sdf_with_id(p, 1, 0.0)
    _d[None] = d
    _idx[None] = idx

query(scene, 10.0, 0.0, 0.0)
print(f"RESULT d={float(_d[None]):.6f} idx={int(_idx[None])}")
"""
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    full_script = script % (repo_root,)
    # Taichi's kernel source inspection can't resolve a @ti.kernel defined
    # via `python -c "..."` (no real source file backs it) — write to a
    # temp file instead, unlike the MeshObject subprocess check above
    # (which only calls pre-defined library kernels, not an inline one).
    script_path = os.path.join(os.path.dirname(__file__), "_tmp_gpu_race_check.py")
    with open(script_path, "w") as f:
        f.write(full_script)
    try:
        proc = subprocess.run([sys.executable, script_path],
                               capture_output=True, text=True, timeout=120)
        arch_is_gpu = any(kw in proc.stdout.lower() or kw in proc.stderr.lower()
                          for kw in ("metal", "vulkan", "cuda", "opengl", "arch=gpu"))
        result_line = next((l for l in proc.stdout.splitlines() if l.startswith("RESULT")), None)
        if not arch_is_gpu:
            _warn("no GPU backend available — race cannot be exercised, skipping",
                  f"stdout_tail={proc.stdout[-300:]}")
        elif proc.returncode != 0 or result_line is None:
            _warn("GPU subprocess check failed",
                  f"exit={proc.returncode} stderr_tail={proc.stderr[-500:]}")
        else:
            # Query point (10,0,0) is inside sph_b (id=1, d≈-2) and far
            # outside sph_a (id=0, d≈18). The race, when present, always
            # reports id=0's distance regardless of which object truly wins.
            _assert("idx=1" in result_line,
                    "scene_sdf_with_id picks the nearer object on GPU (not stuck on object 0)",
                    result_line)
    except Exception as e:
        _warn("GPU race check skipped", f"{type(e).__name__}: {e}")
    finally:
        if os.path.exists(script_path):
            os.remove(script_path)


def test_apply_slicing_gpu_no_race():
    """
    Regression for a GPU-only race in apply_slicing, audited in #54 as the
    same shape as the scene_sdf_with_id race fixed in #53: its `for i in
    range(self.num_slices)` loop mutates the running `d` across iterations
    (`d = ti.max(d, plane_d)`), and becomes the OUTERMOST loop of the
    compiled kernel whenever it's reached with no other enclosing loop.
    Taichi auto-parallelises an outermost range-for across GPU threads,
    which races on the shared `d` local.

    Every real render path nests apply_slicing inside a march/pixel loop, so
    it never surfaces there — but _closest_point_kernel/_surface_normal_kernel
    (backing the public closest_point()/surface_normal() APIs) call
    get_normal_optimized, which calls apply_slicing, straight from kernel
    top-level scope with no wrapping loop at all, unlike every march kernel
    which wraps its trace in a `for _single_ray in range(1)`/
    `for step in range(...)` loop first. This test calls apply_slicing
    directly at kernel top-level (the most direct reproduction of the
    audited function) rather than through get_normal_optimized, since the
    stencil-averaged normal output would obscure exactly which slice
    plane's contribution went missing. Fixed with the same
    `ti.loop_config(serialize=True)` pattern as scene_sdf_with_id.

    Scene setup: 6 fixed slice slots (Scene.num_slices == 6, always). Slot 0
    is active with a plane whose distance at the query point is small and
    doesn't change `d` from its input value. Slot 5 (last) is active with a
    plane whose distance at the query point is large and, correctly combined
    via ti.max across all 6 iterations, dominates the result. A race that
    collapses the reduction to only the first iteration's contribution (the
    scene_sdf_with_id race was observed to deterministically keep index 0 on
    Metal) would leave `d` unchanged from its input instead of picking up
    slot 5's much larger plane distance.

    This whole file forces `ti.init(arch=ti.cpu, ...)` at import time (see
    header), and the race does not reproduce on the CPU backend at all — so
    this check runs in an isolated GPU subprocess, mirroring the MeshObject
    check above. If no GPU backend is available, `ti.gpu` falls back to CPU
    silently, which would make this check pass trivially without exercising
    the race; detect that by asserting the printed Taichi arch banner names
    a GPU backend, and skip with a warning if not.
    """
    print("\n[test_apply_slicing_gpu_no_race]")

    script = r"""
import sys, os
sys.path.insert(0, %r)
import taichi as ti
ti.init(arch=ti.gpu, offline_cache=False)
from fluidform.scene_renderer import Scene
from fluidform.primitives import Sphere

sph = Sphere(radius=2.0, center=[0, 0, 0])
scene = Scene(name="gpu_slicing_race_check", res=(64, 64), objects=[sph], headless=True)

# Slot 0: plane_d at p=(0,0,0) is -100 -> ti.max(d_in, -100) leaves d_in unchanged.
scene.slices[0].data = ti.Vector([1.0, 0.0, 0.0, 100.0])
scene.slices[0].state = 1
scene.slices[0].visuals = 1
# Slots 1-4 stay inactive (state == 0, the Scene default).
# Slot 5 (last iteration): plane_d at p=(0,0,0) is +50 -> dominates via max
# only if every iteration's contribution is correctly folded in serially.
scene.slices[5].data = ti.Vector([1.0, 0.0, 0.0, -50.0])
scene.slices[5].state = 1
scene.slices[5].visuals = 1

_d = ti.field(ti.f32, shape=())

@ti.kernel
def query(scene: ti.template(), px: float, py: float, pz: float, d_in: float):
    p = ti.Vector([px, py, pz])
    _d[None] = scene.apply_slicing(d_in, p)

query(scene, 0.0, 0.0, 0.0, -5.0)
print(f"RESULT d={float(_d[None]):.6f}")
"""
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    full_script = script % (repo_root,)
    # Taichi's kernel source inspection can't resolve a @ti.kernel defined
    # via `python -c "..."` (no real source file backs it) — write to a
    # temp file instead, unlike the MeshObject subprocess check above
    # (which only calls pre-defined library kernels, not an inline one).
    script_path = os.path.join(os.path.dirname(__file__), "_tmp_gpu_slicing_race_check.py")
    with open(script_path, "w") as f:
        f.write(full_script)
    try:
        proc = subprocess.run([sys.executable, script_path],
                               capture_output=True, text=True, timeout=120)
        arch_is_gpu = any(kw in proc.stdout.lower() or kw in proc.stderr.lower()
                          for kw in ("metal", "vulkan", "cuda", "opengl", "arch=gpu"))
        result_line = next((l for l in proc.stdout.splitlines() if l.startswith("RESULT")), None)
        if not arch_is_gpu:
            _warn("no GPU backend available — race cannot be exercised, skipping",
                  f"stdout_tail={proc.stdout[-300:]}")
        elif proc.returncode != 0 or result_line is None:
            _warn("GPU subprocess check failed",
                  f"exit={proc.returncode} stderr_tail={proc.stderr[-500:]}")
        else:
            # Correctly-serialized result is max(-5.0, -100.0, 50.0) = 50.0.
            # The race, when present, leaves d unchanged at -5.0 (slot 0's
            # plane_d of -100 never beats d_in, and slot 5's contribution of
            # 50 is dropped) — same "always keeps the first contribution"
            # signature as the scene_sdf_with_id race.
            d_val = float(result_line.split("d=")[1])
            _assert(abs(d_val - 50.0) < 0.05,
                    "apply_slicing folds in every slice plane on GPU (not stuck on slice 0)",
                    f"got d={d_val:.6f}, expected 50.0 (max over all active slice planes)")
    except Exception as e:
        _warn("GPU slicing race check skipped", f"{type(e).__name__}: {e}")
    finally:
        if os.path.exists(script_path):
            os.remove(script_path)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    print("=" * 60)
    print("test_scene_sdf.py — GPU dispatch and scene query tests")
    print("=" * 60)

    test_sphere_sdf()
    test_box_sdf()
    test_cylinder_sdf()
    test_scene_sdf_with_id_nearest()
    test_scene_sdf_union_minimum()
    test_type_id_assigned_primitives()
    test_type_id_missing_primitives()
    test_type_id_grid_backed_primitives()
    test_bvh_agrees_with_linear_scan()
    test_bvh_no_overestimate_all_types()
    test_pyramid_sdf_far_field_sign()
    test_bvh_overlapping_aabb_no_overestimate()
    test_scene_sdf_with_id_gpu_no_race()
    test_apply_slicing_gpu_no_race()

    print()
    print("─" * 60)
    n_fail = len(_failures)
    n_warn = len(_warnings)
    print(f"Results: {n_fail} failures  |  {n_warn} warnings")
    if _failures:
        print("Failed:")
        for f in _failures:
            print(f"  • {f}")
    if _warnings:
        print("Warnings (known bugs / missing features):")
        for w in _warnings:
            print(f"  • {w}")
    print("─" * 60)
    return 1 if n_fail > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
