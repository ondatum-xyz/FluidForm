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
  - The printed flag survives (absent in older files: printed)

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

from fluidform.vec import Vec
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
    box = Box(center=[-1.0, 0.0, 1.0], bounds=Vec([4.0, 5.0, 6.0]))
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
    box = Box(center=[0.5, 0.0, 0.0], bounds=Vec([1.0, 1.0, 1.0]))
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
        color=Vec([0.8, 0.3, 0.1]),
        alpha=0.75,
        metallic=0.5,
        roughness=0.4,
        ior=1.5,
        diffusivity=0.2,
        emissivity=0.05,
        radiance=Vec([0.1, 0.2, 0.3]),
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
    box = Box(center=[2.0, 0.0, 0.0], bounds=Vec([1.0, 1.0, 1.0]))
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
        color=Vec([0.2, 0.6, 1.0]),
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
# Shape round-trips: the loaded object's SDF must match the saved one's
# ---------------------------------------------------------------------------

import inspect

import numpy as np

import fluidform as _ff
from fluidform import scene_io as _sio

_POINTS = np.random.RandomState(0).uniform(-3.0, 3.0, (1500, 3))
# A rotation (20, 30, 40 degrees XYZ) as a unit quaternion (x, y, z, w).
_QUAT = (0.2392983, 0.1893928, 0.3922192, 0.8681973)
_CTOR_VALUES = dict(
    center=(0.1, 0.2, 0.3), bounds=(1.0, 0.7, 0.5), radii=(1.0, 0.7, 0.5), radius=1.0,
    height=1.5, tx=1.0, ty=0.3, radius_1=0.8, radius_2=0.3, pitch=0.5, thickness=0.15,
    base_size=1.0, size=1.0, rounding=0.1, length=1.0, ring_radius=0.5, tube_radius=0.1,
    base_radius=0.7, cut_height=0.3, half_angle=0.6, r1=0.6, r2=0.3, ra=1.0, rb=0.8,
    d=0.9, r=1.0, period=1.3)


def _file_roundtrip(objects):
    """Save *objects* in a scene file and load them back (warnings captured)."""
    path = _tmp_path()
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            save_scene(_make_scene(objects), path)
            loaded = load_scene(path, headless=True)
        return loaded.objects, [str(w.message) for w in caught
                                if not issubclass(w.category, DeprecationWarning)]
    finally:
        os.unlink(path)


def _sdf_error(a, b) -> float:
    return float(np.abs(a.evaluate(_POINTS) - b.evaluate(_POINTS)).max())


def test_every_saved_class_reloads_same_shape():
    """Every class save_scene writes loads back with the same SDF (Link used to fail to load)."""
    print("\n[test_every_saved_class_reloads_same_shape]")
    objs = []
    for name in _sio._PRIMITIVE_ATTRS:
        cls = getattr(_ff, name)
        params = inspect.signature(cls).parameters
        kw = {k: v for k, v in _CTOR_VALUES.items() if k in params}
        if "orientation" in params:
            kw["orientation"] = _QUAT
        objs.append(cls(**kw))
    loaded, warned = _file_roundtrip(objs)
    _assert(len(loaded) == len(objs), f"all {len(objs)} classes reload",
            f"got {len(loaded)}; warnings: {warned}")
    for a, b in zip(objs, loaded):
        err = _sdf_error(a, b)
        _assert(err < 1e-5, f"{a.__class__.__name__} SDF matches", f"max error {err}")


def test_operator_chains_reload_same_shape():
    """Chained CSG, nested operands and deformations survive (only the last CSG used to)."""
    print("\n[test_operator_chains_reload_same_shape]")
    chain = Box(center=(0, 0, 0), bounds=(1, 1, 1))
    chain.union(Sphere(center=(1, 0, 0), radius=0.5), k=0.0)
    chain.subtraction(Sphere(center=(0, 1, 0), radius=0.5), k=0.1)

    nested_operand = Sphere(center=(1, 0, 0), radius=0.5)
    nested_operand.subtraction(Sphere(center=(1, 0, 0), radius=0.3), k=0.0)
    nested = Box(center=(0, 0, 0), bounds=(1, 1, 1)).union(nested_operand, k=0.0)
    # Operators added to the operand after composition aren't part of `nested`.
    nested_operand.apply_twist(2.0)

    deformed = Box(center=(0.2, 0, 0), bounds=(1.5, 0.3, 0.3))
    deformed.apply_twist(0.8).apply_bend(0.3).apply_shear(k_xy=0.2)
    patterned = Sphere(center=(0, 0, 0), radius=0.3)
    patterned.apply_pattern_linear((1, 0, 0), 0.8, 3).apply_pattern_circular(4)
    grid = Sphere(center=(0, 0, 0), radius=0.2).apply_pattern_grid((0.7, 0.7, 0.7), (2, 2, 2))
    tiled = Sphere(center=(0, 0, 0), radius=0.3).tile(period_x=1.2, count_x=3, period_z=1.0)
    shell = Sphere(center=(0, 0, 0), radius=1.0).as_surface().thicken(0.2)
    rough = Box(center=(0, 0, 0), bounds=(1, 1, 1)).surface_roughen(2.0, 0.05, 3)

    objs = [chain, nested, deformed, patterned, grid, tiled, shell, rough]
    labels = ["chained CSG", "nested operand", "twist/bend/shear", "linear+circular pattern",
              "grid pattern", "tile", "as_surface+thicken", "surface_roughen"]
    loaded, warned = _file_roundtrip(objs)
    _assert(len(loaded) == len(objs), "all operator objects reload",
            f"got {len(loaded)}; warnings: {warned}")
    for label, a, b in zip(labels, objs, loaded):
        err = _sdf_error(a, b)
        _assert(err < 1e-5, f"{label} SDF matches", f"max error {err}")


def test_lattice_state_reloads():
    """coord_type, invert and field-driven lattice_type survive a round-trip."""
    print("\n[test_lattice_state_reloads]")
    cyl = _ff.Gyroid(period=2.0, thickness=0.3).set_cylindrical()
    polar = _ff.SchwarzP(period=2.0, thickness=0.3).set_polar()
    inv = _ff.Gyroid(period=2.0, thickness=0.3, lattice_type="sheet", invert=True)
    field = _ff.Gyroid(period=2.0, thickness=0.3, lattice_type="sheet").set_field_driven()
    loaded, warned = _file_roundtrip([cyl, polar, inv, field])
    _assert(len(loaded) == 4, "all lattices reload", f"warnings: {warned}")
    for label, a, b in zip(["cylindrical", "polar", "invert"], [cyl, polar, inv], loaded):
        err = _sdf_error(a, b)
        _assert(err < 1e-5, f"{label} lattice SDF matches", f"max error {err}")
    _assert(loaded[3].lattice_type == field.lattice_type, "field-driven lattice_type preserved",
            f"got {loaded[3].lattice_type}, expected {field.lattice_type}")


def test_unsavable_operand_skips_whole_object():
    """An object whose CSG operand can't be saved is skipped with a warning, not saved without it."""
    print("\n[test_unsavable_operand_skips_whole_object]")

    class Custom(Sphere):
        pass

    host = Box(center=(0, 0, 0), bounds=(1, 1, 1))
    host.subtraction(Custom(center=(0, 0, 0), radius=0.5), k=0.0)
    _assert(not _sio.can_save(host), "can_save() is False")
    loaded, warned = _file_roundtrip([host, Sphere(center=(3, 0, 0), radius=1.0)])
    _assert(len(loaded) == 1 and loaded[0].__class__.__name__ == "Sphere",
            "only the savable object is written", f"got {[o.__class__.__name__ for o in loaded]}")
    _assert(any("operand" in w for w in warned), "warning names the operand", f"warnings: {warned}")


def test_format_version_written():
    """The file records its format version and the FluidForm release that wrote it."""
    print("\n[test_format_version_written]")
    path = _tmp_path()
    try:
        save_scene(_make_scene([Sphere(center=(0, 0, 0), radius=1.0)]), path)
        with open(path) as f:
            data = json.load(f)
        _assert(data.get("format_version") == _sio.FORMAT_VERSION, "format_version written")
        _assert(data.get("fluidform_version") == _ff.__version__, "fluidform_version is the release")
    finally:
        os.unlink(path)


def test_printed_flag_survives():
    """An object's printed flag round-trips; a file without it (older versions) loads as printed."""
    print("\n[test_printed_flag_survives]")
    ref = Sphere(center=(3, 0, 0), radius=1.0, name="Reference")
    ref.printed = False
    loaded, _ = _file_roundtrip([Box(center=(0, 0, 0), bounds=(1, 1, 1)), ref])
    _assert(len(loaded) == 2 and getattr(loaded[0], "printed", True) is True and loaded[1].printed is False,
            "printed=False survives, printed objects stay printed",
            f"got {[getattr(o, 'printed', True) for o in loaded]}")
    rec = _serialise_obj(ref)
    rec.pop("printed")
    old = _sio._deserialise_obj(rec)
    _assert(getattr(old, "printed", True) is True, "no printed key (an older file): printed")


def test_too_many_lights_warns():
    """Scene(lights=...) warns when given more lights than its 3 slots (they were dropped silently)."""
    print("\n[test_too_many_lights_warns]")
    light = {"type": "point", "pos": (1.0, 2.0, 3.0), "color": (1.0, 1.0, 1.0)}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _make_scene([], lights=[light] * 5)
    msgs = [str(w.message) for w in caught if not issubclass(w.category, DeprecationWarning)]
    _assert(any("5 lights given" in m for m in msgs), "warning for 5 lights", f"warnings: {msgs}")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _make_scene([], lights=[light] * 3)
    msgs = [str(w.message) for w in caught if not issubclass(w.category, DeprecationWarning)]
    _assert(not any("lights given" in m for m in msgs), "no warning for 3 lights", f"warnings: {msgs}")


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
    test_every_saved_class_reloads_same_shape()
    test_operator_chains_reload_same_shape()
    test_lattice_state_reloads()
    test_unsavable_operand_skips_whole_object()
    test_format_version_written()
    test_printed_flag_survives()
    test_too_many_lights_warns()

    print()
    if _failures:
        print(f"FAILED: {len(_failures)} test(s) failed:")
        for f in _failures:
            print(f"  - {f}")
        return 1
    else:
        n = 16
        print(f"All {n} tests passed.")
        return 0


if __name__ == "__main__":
    sys.exit(main())
