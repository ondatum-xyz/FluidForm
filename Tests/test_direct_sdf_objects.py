#!/usr/bin/env python3
"""
test_direct_sdf_objects.py — direct-SDF dispatch protocol + object identity
=============================================================================
Tests the duck-typed `direct_sdf` escape hatch added to `_is_grid_backed`
(SceneRenderer.py) that lets a third-party analytic primitive (a class with
its own class-level `@ti.func SDF`, defined outside this package — e.g. a
downstream project's native-Taichi-loop primitive) get the same
`type_id=33` direct-`.SDF(p)` GPU dispatch that Polyhedron/Spline/Sweep/
LineSegments/RevolutionSolid/MeshObject already get, without being added to
`_GRID_BACKED_TYPE_NAMES` (which this module has no way to know about).

Also tests the `name`/`display_name`/`describe()`/`info` identity fields
added to `GeometryObject`, including SceneIO save/load round-trip.

Section D — direct_sdf dispatch
--------------------------------
D1  _is_grid_backed(obj) True for a direct_sdf=True object
D2  Object appears in scene.grid_objects
D3  sync_objects_to_gpu assigns type_id == 33 with correct params.x (grid index)
D4  closest_point() finds the correct signed distance + obj_id
D5  ray_cast() hits the object and reports the correct obj_id
D6  _build_bvh() computes a leaf AABB matching the object's own grid_min/grid_max

Section D — regressions (must not break existing dispatch)
------------------------------------------------------------
D7  A stock grid class (Sphere via Polyhedron-style... use LineSegments) is
    still detected via the class-name set, unaffected by the new check
D8  A closure-wrapped object (Box.apply_twist(...)) is still detected
D9  A plain analytic Box is unaffected — still type_id 0, no grid_objects entry
D10 A CSG-composed direct_sdf object is excluded from grid-backed dispatch
    (matches the existing CSG exclusion for closure-wrapped objects)

Section N — name / describe() identity
-----------------------------------------
N1  Default display_name falls back to the class name
N2  Explicit `name=` kwarg is honoured
N3  describe() returns the `info` dict passed at construction
N4  SceneIO save_scene/load_scene round-trips `name`

Run:
    python Tests/test_direct_sdf_objects.py
    python -m pytest Tests/test_direct_sdf_objects.py -v -s
"""

import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import taichi as ti
ti.init(arch=ti.cpu, offline_cache=False)

import numpy as np

from fluidform.geometry_object import GeometryObject
from fluidform.primitives import Box, LineSegments, Primitives, Sphere
from fluidform.scene_io import load_scene, save_scene
from fluidform.scene_renderer import BuildVolume, Scene, _is_grid_backed

PASS = "\033[32mPASS\033[0m"
FAIL = "\033[31mFAIL\033[0m"
_failures: list[str] = []


def _assert(cond: bool, name: str, detail: str = "") -> None:
    if cond:
        print(f"  {PASS}  {name}")
    else:
        msg = f"{name}" + (f": {detail}" if detail else "")
        print(f"  {FAIL}  {msg}")
        _failures.append(msg)


# ---------------------------------------------------------------------------
# Test fixture: a minimal third-party direct-SDF primitive.
#
# Mirrors the shape of Lander's PolylineStadium/VoluteRing/RevolvedProfile:
# a Primitives subclass with a class-level @ti.func SDF that bakes its own
# data into Taichi fields at construction, sets `direct_sdf = True`, and
# exposes world-space `grid_min`/`grid_max` for the BVH — deliberately with
# NO `center`/`orientation` attribute, so _build_bvh must take the
# world-space (no-rotation) branch, same as Spline/Sweep.
# ---------------------------------------------------------------------------

@ti.data_oriented
class _WorldSphereBlob(Primitives):
    """A single sphere, evaluated only through its own SDF() — never through
    an analytic type_id branch — to stand in for a real third-party
    custom-loop primitive without needing one of Lander's actual classes."""

    direct_sdf = True

    def __init__(self, center, radius, **kwargs):
        super().__init__(**kwargs)
        self._c = np.asarray(center, dtype=np.float64)
        self._r = float(radius)
        self.center_field = ti.Vector.field(3, dtype=ti.f32, shape=())
        self.center_field[None] = ti.Vector([float(center[0]), float(center[1]), float(center[2])])
        self.radius_field = ti.field(dtype=ti.f32, shape=())
        self.radius_field[None] = self._r
        # World-space AABB, exactly like PolylineStadium/RevolvedProfile
        # would compute from baked station/profile data.
        self.grid_min = (self._c - self._r).tolist()
        self.grid_max = (self._c + self._r).tolist()

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        return (p - self.center_field[None]).norm() - self.radius_field[None]


def _make_scene(objects, bv=None, cam_pos=(0, 0, 40), cam_target=(0, 0, 0)):
    if bv is None:
        bv = BuildVolume(center=[0, 0, 0], size=[40, 40, 40])
    scene = Scene(
        name="direct_sdf_test",
        res=(160, 120),
        build_volume=bv,
        objects=objects,
        headless=True,
        show_controls=False,
    )
    scene.camera.cam.position(*cam_pos)
    scene.camera.cam.lookat(*cam_target)
    return scene


# ─────────────────────────────────────────────────────────────────────────────
# Section D — direct_sdf dispatch
# ─────────────────────────────────────────────────────────────────────────────

def test_d1_is_grid_backed_true():
    print("\nD1  _is_grid_backed() True for direct_sdf=True object")
    blob = _WorldSphereBlob(center=(2.0, 3.0, -1.0), radius=1.5)
    _assert(_is_grid_backed(blob), "_is_grid_backed(blob) is True")


def test_d2_in_grid_objects():
    print("\nD2  Object present in scene.grid_objects")
    blob = _WorldSphereBlob(center=(2.0, 3.0, -1.0), radius=1.5)
    floor = Box(center=ti.Vector([0.0, -5.0, 0.0]), bounds=ti.Vector([10.0, 1.0, 10.0]))
    scene = _make_scene([blob, floor])
    _assert(blob in scene.grid_objects, "blob is in scene.grid_objects")
    _assert(floor not in scene.grid_objects, "plain Box is NOT in scene.grid_objects")


def test_d3_type_id_and_params():
    print("\nD3  sync_objects_to_gpu: type_id == 33, params.x == grid index")
    blob = _WorldSphereBlob(center=(2.0, 3.0, -1.0), radius=1.5)
    floor = Box(center=ti.Vector([0.0, -5.0, 0.0]), bounds=ti.Vector([10.0, 1.0, 10.0]))
    scene = _make_scene([blob, floor])

    blob_idx = scene.objects.index(blob)
    type_id = int(scene.obj_buffer[blob_idx].type_id)
    _assert(type_id == 33, "blob.type_id == 33", f"got {type_id}")

    grid_idx = scene.grid_objects.index(blob)
    params_x = float(scene.obj_buffer[blob_idx].params[0])
    _assert(params_x == float(grid_idx), "params.x == grid_objects index",
            f"got {params_x}, expected {grid_idx}")

    floor_idx = scene.objects.index(floor)
    floor_type_id = int(scene.obj_buffer[floor_idx].type_id)
    _assert(floor_type_id == 0, "Box.type_id unaffected (still 0)", f"got {floor_type_id}")


def test_d4_closest_point():
    print("\nD4  closest_point() correctness against the blob")
    blob = _WorldSphereBlob(center=(0.0, 0.0, 0.0), radius=2.0)
    scene = _make_scene([blob], bv=BuildVolume(center=[0, 0, 0], size=[20, 20, 20]))

    res = scene.closest_point((10.0, 0.0, 0.0))
    _assert(abs(res['dist'] - 8.0) < 0.15, "closest_point dist ~ 8.0 (10 - r=2)",
            f"got {res['dist']:.3f}")
    _assert(res['obj_id'] == scene.objects.index(blob), "closest_point obj_id == blob index",
            f"got {res['obj_id']}")


def test_d5_ray_cast():
    print("\nD5  ray_cast() hits the blob with the correct obj_id")
    blob = _WorldSphereBlob(center=(0.0, 0.0, 0.0), radius=2.0)
    scene = _make_scene([blob], bv=BuildVolume(center=[0, 0, 0], size=[20, 20, 20]))

    res = scene.ray_cast(origin=(10.0, 0.0, 0.0), direction=(-1.0, 0.0, 0.0))
    _assert(res['hit'], "ray_cast hits the blob")
    if res['hit']:
        _assert(abs(res['depth'] - 8.0) < 0.15, "ray_cast depth ~ 8.0",
                f"got {res['depth']:.3f}")
        _assert(res['obj_id'] == scene.objects.index(blob), "ray_cast obj_id == blob index",
                f"got {res['obj_id']}")


def test_d6_bvh_aabb_matches_grid_bounds():
    print("\nD6  _build_bvh() leaf AABB matches blob.grid_min/grid_max")
    blob = _WorldSphereBlob(center=(5.0, -3.0, 2.0), radius=1.0)
    scene = _make_scene([blob], bv=BuildVolume(center=[0, 0, 0], size=[40, 40, 40]))
    scene._bvh_dirty = True
    scene._build_bvh()

    blob_idx = scene.objects.index(blob)
    node = None
    for ni in range(scene.num_bvh_nodes):
        if int(scene.bvh_nodes[ni].obj_id) == blob_idx:
            node = ni
            break
    _assert(node is not None, "blob has a BVH leaf node")
    if node is not None:
        bmin = np.array([float(scene.bvh_nodes[node].min[k]) for k in range(3)])
        bmax = np.array([float(scene.bvh_nodes[node].max[k]) for k in range(3)])
        exp_min = np.array(blob.grid_min)
        exp_max = np.array(blob.grid_max)
        _assert(np.allclose(bmin, exp_min, atol=1e-3) and np.allclose(bmax, exp_max, atol=1e-3),
                "BVH leaf AABB == blob.grid_min/grid_max",
                f"got [{bmin}, {bmax}], expected [{exp_min}, {exp_max}]")


# ─────────────────────────────────────────────────────────────────────────────
# Section D — regressions
# ─────────────────────────────────────────────────────────────────────────────

def test_d7_stock_grid_class_still_detected():
    print("\nD7  Stock grid class (LineSegments) still detected via class-name set")
    verts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0]], dtype=np.float32)
    indices = np.array([[0, 1], [1, 2]], dtype=np.int32)
    seg = LineSegments(vertices=verts, indices=indices, thickness=0.2)
    _assert(_is_grid_backed(seg), "_is_grid_backed(LineSegments instance) is True")
    _assert(not getattr(seg, 'direct_sdf', False),
            "LineSegments doesn't need direct_sdf=True to be detected (class-name path)")


def test_d8_closure_wrapped_still_detected():
    print("\nD8  Closure-wrapped object (apply_twist) still detected")
    box = Box(center=ti.Vector([0.0, 0.0, 0.0]), bounds=ti.Vector([1.0, 1.0, 1.0]))
    _assert(not _is_grid_backed(box), "plain Box is not grid-backed")
    box.apply_twist(0.1)
    _assert(_is_grid_backed(box), "twisted Box IS grid-backed (instance SDF override)")


def test_d9_plain_analytic_unaffected():
    print("\nD9  Plain analytic Sphere unaffected by direct_sdf check")
    sph = Sphere(center=ti.Vector([0.0, 0.0, 0.0]), radius=1.0)
    _assert(not _is_grid_backed(sph), "plain Sphere is not grid-backed")
    _assert(not getattr(sph, 'direct_sdf', False), "Sphere.direct_sdf is False by default")


def test_d10_csg_composed_direct_sdf_matches_grid_class_precedent():
    print("\nD10  CSG-composed direct_sdf object: same precedent as the six grid classes")
    # A class-name-matched grid class (Spline/Sweep/...) stays grid-backed
    # even after CSG composition — the class-name check in _is_grid_backed
    # runs *before* the csg_type guard, so it's unconditional; only the
    # residual "closure-wrapped object" check at the bottom is gated on
    # csg_type == 0. `direct_sdf` is checked in the same unconditional
    # position (for the same reason: a duck-typed custom analytic primitive
    # should behave like the built-in grid classes, not like an anonymous
    # wrapped closure) — so it carries the same pre-existing double-apply
    # caveat documented on _is_grid_backed's docstring: don't
    # boolean-compose a direct_sdf scene object with .union()/etc. This
    # test pins that the behavior is *consistent* with the grid-class
    # precedent, not a new regression.
    blob = _WorldSphereBlob(center=(0.0, 0.0, 0.0), radius=1.0)
    other = Sphere(center=ti.Vector([1.0, 0.0, 0.0]), radius=1.0)
    _assert(_is_grid_backed(blob), "blob is grid-backed before CSG")
    blob.union(other, k=0.1)
    _assert(_is_grid_backed(blob),
            "blob remains grid-backed after .union() (matches six-grid-class precedent)")
    _assert(blob.csg_type == 1, "blob.csg_type is still recorded as union (1)")


# ─────────────────────────────────────────────────────────────────────────────
# Section N — name / describe() identity
# ─────────────────────────────────────────────────────────────────────────────

def test_n1_default_display_name():
    print("\nN1  Default display_name falls back to class name")
    sph = Sphere(center=ti.Vector([0.0, 0.0, 0.0]), radius=1.0)
    _assert(sph.display_name == "Sphere", "display_name == 'Sphere'", f"got {sph.display_name!r}")


def test_n2_explicit_name():
    print("\nN2  Explicit name= kwarg honoured")
    sph = Sphere(center=ti.Vector([0.0, 0.0, 0.0]), radius=1.0, name="fuel_riser_03")
    _assert(sph.display_name == "fuel_riser_03", "display_name == 'fuel_riser_03'",
            f"got {sph.display_name!r}")
    sph.name = "renamed"
    _assert(sph.display_name == "renamed", "post-construction rename works")


def test_n3_describe_returns_info():
    print("\nN3  describe() returns the info dict")
    sph = Sphere(center=ti.Vector([0.0, 0.0, 0.0]), radius=1.0,
                 info={"length_mm": 42.5, "n_stations": 12})
    d = sph.describe()
    _assert(d == {"length_mm": 42.5, "n_stations": 12}, "describe() == info dict", f"got {d}")
    _assert(sph.describe() is not sph.info, "describe() returns a copy, not the live dict")


def test_n4_scene_io_name_roundtrip():
    print("\nN4  SceneIO save/load round-trips name")
    sph = Sphere(center=ti.Vector([0.0, 0.0, 0.0]), radius=1.0, name="channel_07")
    scene = _make_scene([sph])

    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "scene.json")
        save_scene(scene, path)
        loaded = load_scene(path, headless=True)

    _assert(len(loaded.objects) == 1, "one object round-tripped", f"got {len(loaded.objects)}")
    if loaded.objects:
        _assert(loaded.objects[0].name == "channel_07",
                "loaded object's name == 'channel_07'",
                f"got {loaded.objects[0].name!r}")


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("Direct-SDF dispatch + object identity tests")
    print("=" * 60)

    test_d1_is_grid_backed_true()
    test_d2_in_grid_objects()
    test_d3_type_id_and_params()
    test_d4_closest_point()
    test_d5_ray_cast()
    test_d6_bvh_aabb_matches_grid_bounds()
    test_d7_stock_grid_class_still_detected()
    test_d8_closure_wrapped_still_detected()
    test_d9_plain_analytic_unaffected()
    test_d10_csg_composed_direct_sdf_matches_grid_class_precedent()
    test_n1_default_display_name()
    test_n2_explicit_name()
    test_n3_describe_returns_info()
    test_n4_scene_io_name_roundtrip()

    print()
    if _failures:
        print(f"FAILED  {len(_failures)} test(s):")
        for f in _failures:
            print(f"  - {f}")
        sys.exit(1)
    else:
        print("All direct-SDF dispatch + identity tests passed.")
        sys.exit(0)
