#!/usr/bin/env python3
"""
test_scene_io.py — SceneIO save/load round-trip tests.

Covers Docs/TESTING.md section 4:
  - save_scene + load_scene: all primitive attrs match (dict equality after round-trip)
  - CSG relationships (csg_type, csg_k, csg_other) survive
  - All 8 material fields survive
  - MeshObject / FluidSystem emit UserWarning, not exception
  - Build volume, camera, lights survive round-trip
  - Loaded scene → sync_objects_to_gpu() → no crash (smoke test)
  - Unknown class name in JSON → graceful skip (no exception; warning emitted)
  - Output file is valid JSON

Usage
-----
    python Tests/test_scene_io.py
    python -m pytest Tests/test_scene_io.py -v
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import warnings

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import taichi as ti

ti.init(arch=ti.cpu, offline_cache=False)

from fluidform.geometry_object import Material
from fluidform.primitives import Box, Sphere
from fluidform.scene_io import _serialise_obj, load_scene, save_scene
from fluidform.scene_renderer import BuildVolume, Camera, Scene

# ---------------------------------------------------------------------------
# Assertion harness
# ---------------------------------------------------------------------------

PASS = "\033[32mPASS\033[0m"
FAIL = "\033[31mFAIL\033[0m"

_failures: list[str] = []


def _assert(cond: bool, name: str, detail: str = "") -> None:
    if cond:
        print(f"  {PASS}  {name}")
    else:
        msg = f"{name}: {detail}" if detail else name
        print(f"  {FAIL}  {msg}")
        _failures.append(msg)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _v3_close(a, b, tol: float = 1e-5) -> bool:
    """Return True if two 3-vectors are element-wise within *tol*."""
    return all(abs(float(a[i]) - float(b[i])) < tol for i in range(3))


def _make_scene(objects=None, build_volume=None, camera=None, lights=None) -> Scene:
    return Scene(
        name="test_scene_io",
        res=(64, 64),
        objects=objects or [],
        build_volume=build_volume,
        camera=camera,
        lights=lights,
        headless=True,
    )


def _tmp_path() -> str:
    """Return a temporary file path (caller is responsible for deletion)."""
    fd, path = tempfile.mkstemp(suffix=".json")
    os.close(fd)
    return path


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_primitive_attrs_roundtrip():
    """save + load preserves Sphere center/radius and Box center/bounds."""
    print("\n[test_primitive_attrs_roundtrip]")

    sphere = Sphere(center=[1.0, 2.0, 3.0], radius=2.5)
    box = Box(center=[-1.0, 0.0, 1.0], bounds=ti.Vector([4.0, 5.0, 6.0]))
    scene = _make_scene([sphere, box])

    path = _tmp_path()
    try:
        save_scene(scene, path)
        loaded = load_scene(path, headless=True)

        _assert(len(loaded.objects) == 2, "loaded scene has 2 objects",
                f"got {len(loaded.objects)}")

        s_loaded = loaded.objects[0]
        b_loaded = loaded.objects[1]

        _assert(
            abs(float(s_loaded.radius) - 2.5) < 1e-5,
            "Sphere radius preserved",
            f"got {s_loaded.radius}",
        )
        _assert(
            _v3_close(s_loaded.center, [1.0, 2.0, 3.0]),
            "Sphere center preserved",
            f"got {list(s_loaded.center)}",
        )
        _assert(
            _v3_close(b_loaded.center, [-1.0, 0.0, 1.0]),
            "Box center preserved",
            f"got {list(b_loaded.center)}",
        )
        _assert(
            _v3_close(b_loaded.bounds, [4.0, 5.0, 6.0]),
            "Box bounds preserved",
            f"got {list(b_loaded.bounds)}",
        )
    finally:
        os.unlink(path)


def test_csg_survives_roundtrip():
    """csg_type, csg_k, and csg_other class survive a save/load cycle."""
    print("\n[test_csg_survives_roundtrip]")

    sphere = Sphere(center=[0.0, 0.0, 0.0], radius=2.0)
    box = Box(center=[0.5, 0.0, 0.0], bounds=ti.Vector([1.0, 1.0, 1.0]))
    sphere.union(box, k=0.15)
    scene = _make_scene([sphere])

    path = _tmp_path()
    try:
        save_scene(scene, path)
        loaded = load_scene(path, headless=True)

        _assert(len(loaded.objects) >= 1, "at least 1 object loaded")
        obj = loaded.objects[0]

        _assert(obj.csg_type == 1, "csg_type=1 (union) preserved",
                f"got {obj.csg_type}")
        _assert(abs(float(obj.csg_k) - 0.15) < 1e-5, "csg_k=0.15 preserved",
                f"got {obj.csg_k}")
        _assert(obj.csg_other is not None, "csg_other is not None after load")
        if obj.csg_other is not None:
            _assert(
                obj.csg_other.__class__.__name__ == "Box",
                "csg_other class is Box",
                f"got {obj.csg_other.__class__.__name__}",
            )
    finally:
        os.unlink(path)


def test_all_material_fields_survive():
    """All 8 material fields (color, alpha, metallic, roughness, ior,
    diffusivity, emissivity, radiance) are identical after round-trip."""
    print("\n[test_all_material_fields_survive]")

    sphere = Sphere(center=[0.0, 0.0, 0.0], radius=1.0)
    sphere.material = Material(
        color=ti.Vector([0.8, 0.3, 0.1]),
        alpha=0.75,
        metallic=0.5,
        roughness=0.4,
        ior=1.5,
        diffusivity=0.2,
        emissivity=0.05,
        radiance=ti.Vector([0.1, 0.2, 0.3]),
    )
    scene = _make_scene([sphere])

    path = _tmp_path()
    try:
        save_scene(scene, path)
        loaded = load_scene(path, headless=True)

        _assert(len(loaded.objects) >= 1, "object loaded")
        m = loaded.objects[0].material

        _assert(_v3_close(m.color, [0.8, 0.3, 0.1]), "color preserved",
                f"got {list(m.color)}")
        _assert(abs(float(m.alpha) - 0.75) < 1e-5, "alpha preserved",
                f"got {m.alpha}")
        _assert(abs(float(m.metallic) - 0.5) < 1e-5, "metallic preserved",
                f"got {m.metallic}")
        _assert(abs(float(m.roughness) - 0.4) < 1e-5, "roughness preserved",
                f"got {m.roughness}")
        _assert(abs(float(m.ior) - 1.5) < 1e-5, "ior preserved",
                f"got {m.ior}")
        _assert(abs(float(m.diffusivity) - 0.2) < 1e-5, "diffusivity preserved",
                f"got {m.diffusivity}")
        _assert(abs(float(m.emissivity) - 0.05) < 1e-5, "emissivity preserved",
                f"got {m.emissivity}")
        _assert(_v3_close(m.radiance, [0.1, 0.2, 0.3]), "radiance preserved",
                f"got {list(m.radiance)}")
    finally:
        os.unlink(path)


def test_skip_classes_emit_warning():
    """MeshObject and FluidSystem produce UserWarning via _serialise_obj, not an exception."""
    print("\n[test_skip_classes_emit_warning]")

    for cls_name in ("MeshObject", "FluidSystem", "PointCloud"):
        MockCls = type(cls_name, (), {})
        mock_obj = MockCls()

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = _serialise_obj(mock_obj)

        _assert(result is None, f"{cls_name}: _serialise_obj returns None")
        _assert(
            any(issubclass(w.category, UserWarning) for w in caught),
            f"{cls_name}: UserWarning emitted",
            f"warnings: {[str(w.message) for w in caught]}",
        )


def test_build_volume_camera_lights_survive():
    """Build volume attrs, camera position/target, and light data are preserved."""
    print("\n[test_build_volume_camera_lights_survive]")

    bv = BuildVolume(
        center=[1.0, 2.0, 3.0],
        size=[100.0, 80.0, 60.0],
        shape="box",
        build_direction=[0.0, 1.0, 0.0],
        self_supporting_angle_deg=45.0,
        layer_height=0.3,
    )
    cam = Camera(pos=(5.0, 3.0, -10.0), target=(0.0, 1.0, 0.0))
    lights = [
        {"type": "directional", "pos": [0.5, 1.0, 0.5], "color": [1.0, 0.9, 0.8], "intensity": 2.0},
        {"type": "point",       "pos": [0.0, 5.0, 0.0], "color": [0.2, 0.5, 0.9], "intensity": 1.2},
        {"type": "point",       "pos": [0.0, -5.0, 0.0],"color": [0.7, 0.5, 0.3], "intensity": 0.8},
    ]
    sphere = Sphere(center=[0.0, 0.0, 0.0], radius=1.0)
    scene = _make_scene([sphere], build_volume=bv, camera=cam, lights=lights)

    path = _tmp_path()
    try:
        save_scene(scene, path)
        loaded = load_scene(path, headless=True)

        # Build volume
        _assert(loaded.build_volume is not None, "build_volume loaded")
        if loaded.build_volume is not None:
            lbv = loaded.build_volume
            _assert(_v3_close(lbv.center_val, [1.0, 2.0, 3.0]),
                    "bv center_val preserved", f"got {list(lbv.center_val)}")
            _assert(_v3_close(lbv.size_val, [100.0, 80.0, 60.0]),
                    "bv size_val preserved", f"got {list(lbv.size_val)}")
            _assert(abs(lbv.layer_height - 0.3) < 1e-5,
                    "bv layer_height preserved", f"got {lbv.layer_height}")

        # Camera
        lpos = loaded.camera.cam.curr_position
        ltgt = loaded.camera.cam.curr_lookat
        _assert(_v3_close(lpos, [5.0, 3.0, -10.0]),
                "camera position preserved", f"got {list(lpos)}")
        _assert(_v3_close(ltgt, [0.0, 1.0, 0.0]),
                "camera target preserved", f"got {list(ltgt)}")

        # Lights: check first light intensity and color
        l0 = loaded.lights[0]
        _assert(abs(float(l0.intensity) - 2.0) < 1e-4,
                "light[0] intensity preserved", f"got {l0.intensity}")
        _assert(_v3_close(l0.color, [1.0, 0.9, 0.8]),
                "light[0] color preserved", f"got {list(l0.color)}")
        _assert(int(l0.type) == 1, "light[0] type=directional (1)",
                f"got {l0.type}")
    finally:
        os.unlink(path)


def test_loaded_scene_sync_no_crash():
    """Loading a scene and calling sync_objects_to_gpu() does not raise."""
    print("\n[test_loaded_scene_sync_no_crash]")

    sphere = Sphere(center=[0.0, 0.0, 0.0], radius=1.5)
    box = Box(center=[2.0, 0.0, 0.0], bounds=ti.Vector([1.0, 1.0, 1.0]))
    scene = _make_scene([sphere, box])

    path = _tmp_path()
    try:
        save_scene(scene, path)
        loaded = load_scene(path, headless=True)

        ok = True
        try:
            loaded.sync_objects_to_gpu()
        except Exception as e:
            ok = False
            _assert(False, "sync_objects_to_gpu() after load — no exception", str(e))
            return

        _assert(ok, "sync_objects_to_gpu() after load — no exception")
    finally:
        os.unlink(path)


def test_unknown_class_graceful_skip():
    """_serialise_obj with an unknown class name emits a warning and returns None."""
    print("\n[test_unknown_class_graceful_skip]")

    UnknownCls = type("UnknownPrimitive", (), {})
    mock_obj = UnknownCls()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = _serialise_obj(mock_obj)

    _assert(result is None, "unknown class: _serialise_obj returns None")
    _assert(
        any(issubclass(w.category, UserWarning) for w in caught),
        "unknown class: UserWarning emitted",
        f"warnings: {[str(w.message) for w in caught]}",
    )


def test_unknown_class_in_json_load():
    """load_scene with an unknown class name in the JSON skips the object gracefully."""
    print("\n[test_unknown_class_in_json_load]")

    data = {
        "fluidform_version": "1.0",
        "name": "test_unknown",
        "resolution": [64, 64],
        "objects": [
            {
                "class": "UnknownPrimitive",
                "attrs": {"center": [0.0, 0.0, 0.0]},
                "material": {
                    "color": [1.0, 1.0, 1.0], "alpha": 1.0,
                    "metallic": 0.0, "roughness": 0.5,
                    "ior": 1.5, "diffusivity": 0.0,
                    "emissivity": 0.0, "radiance": [0.0, 0.0, 0.0],
                },
                "csg_type": 0,
                "csg_k": 0.0,
            }
        ],
        "lights": [],
    }

    path = _tmp_path()
    try:
        with open(path, "w") as f:
            json.dump(data, f)

        ok = True
        loaded = None
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                loaded = load_scene(path, headless=True)
            except Exception as e:
                ok = False
                _assert(False, "load_scene with unknown class — no exception", str(e))
                return

        _assert(ok, "load_scene with unknown class — no exception")
        _assert(
            loaded is not None and len(loaded.objects) == 0,
            "unknown object skipped (scene has 0 objects)",
            f"got {len(loaded.objects) if loaded else 'None'} objects",
        )
        _assert(
            any(issubclass(w.category, UserWarning) for w in caught),
            "UserWarning emitted for unknown class",
            f"warnings: {[str(w.message) for w in caught]}",
        )
    finally:
        os.unlink(path)


def test_output_is_valid_json():
    """save_scene produces a file that is valid JSON."""
    print("\n[test_output_is_valid_json]")

    sphere = Sphere(center=[0.0, 0.0, 0.0], radius=1.0)
    sphere.material = Material(
        color=ti.Vector([0.2, 0.6, 1.0]),
        roughness=0.5,
    )
    scene = _make_scene([sphere])

    path = _tmp_path()
    try:
        save_scene(scene, path)

        ok = True
        parsed = None
        try:
            with open(path) as f:
                parsed = json.loads(f.read())
        except json.JSONDecodeError as e:
            ok = False
            _assert(False, "output is valid JSON", str(e))
            return

        _assert(ok, "output is valid JSON")
        _assert("fluidform_version" in parsed, "JSON contains fluidform_version key")
        _assert("objects" in parsed, "JSON contains objects key")
        _assert(isinstance(parsed["objects"], list), "objects is a list")
        _assert(len(parsed["objects"]) == 1, "1 object in JSON",
                f"got {len(parsed['objects'])}")
    finally:
        os.unlink(path)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> int:
    test_primitive_attrs_roundtrip()
    test_csg_survives_roundtrip()
    test_all_material_fields_survive()
    test_skip_classes_emit_warning()
    test_build_volume_camera_lights_survive()
    test_loaded_scene_sync_no_crash()
    test_unknown_class_graceful_skip()
    test_unknown_class_in_json_load()
    test_output_is_valid_json()

    print()
    if _failures:
        print(f"FAILED: {len(_failures)} test(s) failed:")
        for f in _failures:
            print(f"  - {f}")
        return 1
    else:
        n = 9
        print(f"All {n} tests passed.")
        return 0


if __name__ == "__main__":
    sys.exit(main())
