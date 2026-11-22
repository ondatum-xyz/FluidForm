#!/usr/bin/env python3
"""
test_direct_sdf_objects.py — direct_sdf refusal + its CustomSDF replacement + object identity
=============================================================================================
A third-party class with its own class-level `@ti.func SDF` (`direct_sdf`,
e.g. a downstream project's native-Taichi-loop primitive) used to get a
type_id=33 GPU dispatch. Since plan step 5 FluidForm doesn't evaluate Taichi
SDFs: such a class raises a TypeError naming CustomSDF when it enters a
Scene, and the same shape written as a CustomSDF answers the scene queries.

Also tests the `name`/`display_name`/`describe()`/`info` identity fields
added to `GeometryObject`, including SceneIO save/load round-trip.

Section D — direct_sdf
----------------------
D1  a direct_sdf object raises a TypeError naming CustomSDF in a Scene,
    and `_is_grid_backed` still reports it (the scene-box path reads its
    world grid_min/grid_max)
D4  closest_point() on the CustomSDF blob: signed distance + obj_id
D5  ray_cast() hits it with the correct obj_id (needs wgpu)
D6  the scene box (scene_aabb) is the blob's world box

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

from fluidform import CustomSDF
from fluidform.primitives import Primitives, Sphere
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


class _CustomBlob(CustomSDF):
    """The same sphere as a CustomSDF (WGSL + NumPy), as the error message advises."""
    WGSL = "return length(p) - k[0];"
    LIPSCHITZ, EXACT = 1.0, True

    def __init__(self, center, radius, **kw):
        super().__init__(center=center, **kw)
        self.radius = float(radius)

    def sdf_params(self):
        return (self.radius,)

    def sdf_numpy(self, p, k):
        return np.linalg.norm(p, axis=1) - k[0]

    def sdf_bounds(self):
        r = self.radius
        return (-r, -r, -r), (r, r, r)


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

def test_d1_refused():
    print("\nD1  a direct_sdf object is refused, pointing at CustomSDF")
    blob = _WorldSphereBlob(center=(2.0, 3.0, -1.0), radius=1.5)
    _assert(_is_grid_backed(blob), "_is_grid_backed(blob) is True")
    try:
        _make_scene([blob])
        _assert(False, "Scene([direct_sdf]) raises")
    except TypeError as e:
        _assert("CustomSDF" in str(e), "Scene([direct_sdf]) raises a TypeError naming CustomSDF", str(e)[:80])


def test_d4_closest_point():
    print("\nD4  closest_point() correctness against the CustomSDF blob")
    blob = _CustomBlob(center=(0.0, 0.0, 0.0), radius=2.0)
    scene = _make_scene([blob], bv=BuildVolume(center=[0, 0, 0], size=[20, 20, 20]))

    res = scene.closest_point((10.0, 0.0, 0.0))
    _assert(abs(res['dist'] - 8.0) < 0.15, "closest_point dist ~ 8.0 (10 - r=2)",
            f"got {res['dist']:.3f}")
    _assert(res['obj_id'] == scene.objects.index(blob), "closest_point obj_id == blob index",
            f"got {res['obj_id']}")


def test_d5_ray_cast():
    print("\nD5  ray_cast() hits the CustomSDF blob with the correct obj_id")
    from fluidform.ir import wgsl_run
    if not wgsl_run.available():
        print("  [SKIP] no wgpu adapter")
        return
    blob = _CustomBlob(center=(0.0, 0.0, 0.0), radius=2.0)
    scene = _make_scene([blob], bv=BuildVolume(center=[0, 0, 0], size=[20, 20, 20]))

    res = scene.ray_cast(origin=(10.0, 0.0, 0.0), direction=(-1.0, 0.0, 0.0))
    _assert(res['hit'], "ray_cast hits the blob")
    if res['hit']:
        _assert(abs(res['depth'] - 8.0) < 0.15, "ray_cast depth ~ 8.0",
                f"got {res['depth']:.3f}")
        _assert(res['obj_id'] == scene.objects.index(blob), "ray_cast obj_id == blob index",
                f"got {res['obj_id']}")


def test_d6_scene_box():
    print("\nD6  scene_aabb is the CustomSDF blob's world box")
    blob = _CustomBlob(center=(5.0, -3.0, 2.0), radius=1.0)
    scene = _make_scene([blob], bv=BuildVolume(center=[0, 0, 0], size=[40, 40, 40]))
    lo, hi = scene.scene_aabb
    _assert(np.allclose(lo, [4.0, -4.0, 1.0], atol=1e-3) and np.allclose(hi, [6.0, -2.0, 3.0], atol=1e-3),
            "scene_aabb == centre -/+ radius", f"got [{lo}, {hi}]")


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
    print("direct_sdf refusal + object identity tests")
    print("=" * 60)

    test_d1_refused()
    test_d4_closest_point()
    test_d5_ray_cast()
    test_d6_scene_box()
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
        print("All direct_sdf + identity tests passed.")
        sys.exit(0)
