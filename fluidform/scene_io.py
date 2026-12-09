"""
fluidform/scene_io.py
====================
JSON serialisation and deserialisation for FluidForm scenes.

Saves and restores:
  • Build volume (center, size, shape, build direction, layer height)
  • Camera pose (position, target)
  • Scene settings (name, resolution, background colour, theme)
  • All primitive objects with their constructor parameters and materials
  • Every operator on an object, in order: CSG (union, subtraction,
    intersection, blend radius, with nested operands), twist/bend/shear,
    patterns, tile, surface_roughen, as_surface/thicken (format 2)
  • Lights

**What is NOT saved**:
  • FluidSystem, MeshObject, ScanObject, PointCloud — these depend on external data or
    dynamic state; they are skipped with a warning.
  • Compiled shaders — the restored scene compiles its own on first render.
  • Field objects — these are skipped (field data may be large / GPU-resident).
  • Objects that can't be written exactly (a CSG operand of an unsaved class,
    an ``.SDF`` set on the object) — skipped with a warning, not saved as the
    wrong shape; ``can_save()`` reports them.

Usage
-----
    from fluidform.scene_io import save_scene, load_scene

    save_scene(scene, "my_design.json")
    scene = load_scene("my_design.json")
"""

from __future__ import annotations

import json
import logging
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import __version__, extensions
from .vec import Vec

log = logging.getLogger("fluidform")

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _vec_to_list(v) -> list:
    """Convert a vector (a Vec, array, sequence, or anything with ``to_numpy()``) to a
    list of floats; raises TypeError for a scalar."""
    if hasattr(v, "to_numpy"):
        v = v.to_numpy()
    return [float(x) for x in v]


def _list_to_vec(lst: list) -> Vec:
    return Vec(lst)


def _extract_material(mat) -> Dict[str, Any]:
    """Serialise a Material to a plain dict."""
    return {
        "color":       _vec_to_list(mat.color),
        "alpha":       float(mat.alpha),
        "metallic":    float(mat.metallic),
        "roughness":   float(mat.roughness),
        "ior":         float(mat.ior),
        "diffusivity": float(mat.diffusivity),
        "emissivity":  float(mat.emissivity),
        "radiance":    _vec_to_list(mat.radiance),
        "coat":        float(mat.coat),
        "coat_roughness": float(mat.coat_roughness),
        "attenuation_distance": float(mat.attenuation_distance),
        "scatter": float(mat.scatter),
        "anisotropy": float(mat.anisotropy),
    }


def _apply_material(obj, mat_dict: Dict[str, Any]) -> None:
    """Apply a serialised material dict back onto an object's .material."""
    from fluidform.geometry_object import Material
    obj.material = Material(
        color=Vec(mat_dict["color"]),
        alpha=mat_dict["alpha"],
        metallic=mat_dict["metallic"],
        roughness=mat_dict["roughness"],
        ior=mat_dict["ior"],
        diffusivity=mat_dict["diffusivity"],
        emissivity=mat_dict["emissivity"],
        radiance=Vec(mat_dict["radiance"]),
        coat=mat_dict.get("coat", 0.0),
        coat_roughness=mat_dict.get("coat_roughness", 0.0),
        attenuation_distance=mat_dict.get("attenuation_distance", 0.0),
        scatter=mat_dict.get("scatter", 0.0),
        anisotropy=mat_dict.get("anisotropy", 0.0),
    )


# ---------------------------------------------------------------------------
# Per-class serialisation helpers
# ---------------------------------------------------------------------------

# Map class name → list of attribute names to capture
_PRIMITIVE_ATTRS: Dict[str, List[str]] = {
    "Box":               ["center", "bounds", "orientation"],
    "Sphere":            ["center", "radius"],
    "Cylinder":          ["center", "radius", "height", "orientation"],
    "Torus":             ["center", "tx", "ty", "orientation"],
    "Capsule":           ["center", "height", "radius", "orientation"],
    "Cone":              ["center", "r1", "r2", "h", "orientation"],
    "Helix":             ["center", "radius", "height", "pitch", "thickness", "orientation"],
    "Pipe":              ["center", "height", "radius", "thickness", "orientation"],
    "Pyramid":           ["center", "h", "base", "orientation"],
    "RoundedBox":        ["center", "bounds", "radius", "orientation"],
    "Ellipsoid":         ["center", "radii", "orientation"],
    "HexPrism":          ["center", "radius", "height", "orientation"],
    "Octahedron":        ["center", "size", "orientation"],
    "RoundedCylinder":   ["center", "radius", "rounding", "height", "orientation"],
    "Link":              ["center", "length", "ring_r", "tube_r", "orientation"],
    "TriangularPrism":   ["center", "base_radius", "height", "orientation"],
    "CutSphere":         ["center", "radius", "cut_height", "orientation"],
    "CutHollowSphere":   ["center", "radius", "cut_height", "thickness", "orientation"],
    "SolidAngle":        ["center", "radius", "half_angle", "orientation"],
    "RoundCone":         ["center", "r1", "r2", "height", "orientation"],
    "DeathStar":         ["center", "ra", "rb", "d", "orientation"],
    "Vesica":            ["center", "r", "d", "orientation"],
    # TPMS / lattice
    "Gyroid":            ["center", "period", "thickness", "orientation", "lattice_type", "coord_type", "invert"],
    "SchwarzP":          ["center", "period", "thickness", "orientation", "lattice_type", "coord_type", "invert"],
    "SchwarzD":          ["center", "period", "thickness", "orientation", "lattice_type", "coord_type", "invert"],
    "Lidinoid":          ["center", "period", "thickness", "orientation", "lattice_type", "coord_type", "invert"],
    "Neovius":           ["center", "period", "thickness", "orientation", "lattice_type", "coord_type", "invert"],
    "FischerKoch":       ["center", "period", "thickness", "orientation", "lattice_type", "coord_type", "invert"],
    "SplitP":            ["center", "period", "thickness", "orientation", "lattice_type", "coord_type", "invert"],
    "GyroidShell":       ["center", "period", "thickness", "orientation", "coord_type", "invert"],
    "GridLattice":       ["center", "period", "thickness", "orientation", "grid_type_id", "coord_type", "lattice_type", "invert"],
}

_SKIP_CLASSES = {"MeshObject", "ScanObject", "FluidSystem", "PointCloud"}


# The operators a saved object may carry: GeometryObject methods, replayed
# by name on load. A whitelist, so a file can't call anything else.
_CSG_METHODS = {"union": 1, "subtraction": 2, "intersection": 3}
_OP_METHODS = set(_CSG_METHODS) | {
    "surface_roughen", "tile", "apply_twist", "apply_bend", "apply_shear",
    "apply_pattern_linear", "apply_pattern_grid", "apply_pattern_circular",
    "as_surface", "thicken", "displace",
}

# Newest file format load_scene() reads. 2 added the per-object "ops" list
# (every CSG and deformation call, in order); 1 kept only the last CSG.
FORMAT_VERSION = 2


def _calls(obj, n_calls=None):
    calls = tuple(getattr(obj, "_ir_calls", ()))
    return calls if n_calls is None else calls[:n_calls]


def _unsavable_reason(obj, n_calls=None) -> Optional[str]:
    """Why save_scene() can't write *obj* exactly (None if it can).
    ``n_calls`` limits it to its first operators (a CSG operand as it was
    when it was composed)."""
    cls = obj.__class__.__name__
    if cls in _SKIP_CLASSES:
        return f"{cls} objects cannot be serialised"
    if cls not in _PRIMITIVE_ATTRS and extensions.object_type(cls) is None:
        return f"unknown primitive class '{cls}'"
    if "SDF" in vars(obj):
        return "it has an .SDF function of its own"
    calls = _calls(obj, n_calls)
    n_ops = len(getattr(obj, "_ir_ops", ()))
    if n_calls is None and len(calls) != n_ops:
        return "its SDF was modified outside the operator methods"
    for call in calls:
        if call is None or call["method"] not in _OP_METHODS:
            return "it carries an operator scene files can't store"
        if call["method"] == "displace" and not isinstance(call["kwargs"].get("pattern"), dict):
            return "its displace() height map is an array (scene files store patterns, text and image files)"
        if call["method"] in _CSG_METHODS:
            operand = call.get("operand")
            if operand is None:
                return "a CSG operand is not a GeometryObject"
            why = _unsavable_reason(operand, call.get("operand_calls"))
            if why is not None:
                return f"its {call['method']} operand can't be saved ({why})"
    return None


def can_save(obj) -> bool:
    """Whether save_scene() can write *obj* exactly: a built-in primitive or
    infill whose CSG operands and deformations can all be saved too. Other
    objects are skipped with a warning."""
    return _unsavable_reason(obj) is None


def _serialise_attrs(obj) -> Dict[str, Any]:
    attrs = {}
    cls = obj.__class__.__name__
    if cls in _PRIMITIVE_ATTRS:
        names = _PRIMITIVE_ATTRS[cls]
    else:                                   # a library's type (fluidform.extensions)
        t = extensions.object_type(cls)
        names = t.attrs if t is not None else ()
    for attr in names:
        val = getattr(obj, attr, None)
        if val is None:
            continue
        # Vectors to lists; scalars as they are
        try:
            attrs[attr] = _vec_to_list(val)
        except Exception:
            attrs[attr] = float(val) if not isinstance(val, (bool, int)) else val
    return attrs


def _apply_finish(obj, rec: Dict[str, Any]) -> None:
    """The saved production finish (``fluidform.finishes``), if any."""
    if rec.get("finish"):
        from .finishes import finish_from_dict
        try:
            obj.finish = finish_from_dict(rec["finish"])
        except Exception as e:                       # noqa: BLE001
            warnings.warn(f"[SceneIO] '{rec['class']}': its finish was not loaded ({e})")


def _record(obj, n_calls=None) -> Dict[str, Any]:
    """*obj* (already checked by _unsavable_reason) as a dict."""
    record: Dict[str, Any] = {
        "class":    obj.__class__.__name__,
        "attrs":    _serialise_attrs(obj),
        "material": _extract_material(obj.material),
    }
    if getattr(obj, "name", None):
        record["name"] = obj.name
    if getattr(obj, "finish", None) is not None:
        record["finish"] = obj.finish.to_dict()
    if not getattr(obj, "enabled", True):
        record["enabled"] = False
    if not getattr(obj, "printed", True):
        # Left out of printed_only exports; absent (older files) means printed.
        record["printed"] = False
    ops = []
    last_csg = None
    for call in _calls(obj, n_calls):
        op = {"method": call["method"], "kwargs": dict(call["kwargs"])}
        if call["method"] in _CSG_METHODS:
            op["operand"] = _record(call["operand"], call.get("operand_calls"))
            last_csg = (call, op)
        ops.append(op)
    record["ops"] = ops
    # Format 1 fields, for older FluidForm versions (they apply only this
    # last CSG). load_scene reads "ops" when it's there.
    if last_csg is None:
        record["csg_type"], record["csg_k"] = 0, 0.0
    else:
        call, op = last_csg
        record["csg_type"] = _CSG_METHODS[call["method"]]
        record["csg_k"] = float(call["kwargs"].get("k", 0.0))
        record["csg_other_class"] = op["operand"]["class"]
        record["csg_other_attrs"] = op["operand"]["attrs"]
        record["csg_other_material"] = op["operand"]["material"]
    return record


def _serialise_obj(obj) -> Optional[Dict[str, Any]]:
    """Serialise a single geometry object to a dict. Returns None (with a
    warning) for one that can't be written exactly."""
    why = _unsavable_reason(obj)
    if why is not None:
        name = getattr(obj, "name", None)
        label = f"{obj.__class__.__name__} '{name}'" if name else obj.__class__.__name__
        warnings.warn(f"[SceneIO] {label} skipped: {why}.", stacklevel=4)
        return None
    return _record(obj)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def scene_to_dict(scene) -> Dict[str, Any]:
    """*scene* as the dict `save_scene` writes (objects that can't be written
    exactly are left out, with a warning)."""
    data: Dict[str, Any] = {
        "format_version": FORMAT_VERSION,
        # The FluidForm release that wrote the file (format 1 files have
        # "1.0" here, which was never a release).
        "fluidform_version": __version__,
        "name": scene.name if hasattr(scene, "name") else "untitled",
        "resolution": list(scene.res),
    }

    # Build volume
    if scene.build_volume:
        bv = scene.build_volume
        data["build_volume"] = {
            "center":    _vec_to_list(bv.center_val),
            "size":      _vec_to_list(bv.size_val),
            "shape":     "cylinder" if bv.shape_id == 1 else "box",
            "build_direction": _vec_to_list(bv.build_direction),
            "self_supporting_angle_deg": float(bv.self_supporting_angle_deg),
            "layer_height": float(bv.layer_height),
        }

    # Camera
    cam = scene.camera
    data["camera"] = {
        "pos":    _vec_to_list(cam.pos),
        "target": _vec_to_list(cam.target),
    }

    # Scene settings. Issue #176: these used to be read from scene.uniforms,
    # which hold zeros until the first render syncs them -- so a scene saved
    # straight after building came back with a black background, no
    # gradient and the theme's look lost. Save the scene's own settings: the
    # theme by name, and a background colour only when one was set
    # explicitly (otherwise the theme's own applies on load).
    settings = {
        "theme":        getattr(scene, "current_theme", "Classic"),
        "use_gradient": bool(scene.use_gradient),
    }
    if getattr(scene, "background_color", None) is not None:
        settings["background_color"] = _vec_to_list(scene.background_color)
    data["settings"] = settings

    # Lights
    lights_out = []
    for i in range(scene.num_lights):
        lgt = scene.lights[i]
        lights_out.append({
            "type":      "directional" if int(lgt.type) == 1 else "point",
            "pos":       _vec_to_list(lgt.pos),
            "color":     _vec_to_list(lgt.color),
            "intensity": float(lgt.intensity),
        })
    data["lights"] = lights_out

    # Objects
    objects_out = []
    for obj in scene.objects:
        rec = _serialise_obj(obj)
        if rec is not None:
            objects_out.append(rec)
    data["objects"] = objects_out
    return data


def save_scene(scene, path: str) -> None:
    """Serialise *scene* to a JSON file at *path*.

    Parameters
    ----------
    scene : Scene — FluidForm scene instance.
    path  : str   — output path, e.g. ``"design.json"``.
    """
    data = scene_to_dict(scene)
    objects_out = data["objects"]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    # numpy int/float types are not JSON-serialisable by default
    class _NumpyEncoder(json.JSONEncoder):
        def default(self, obj):
            import numpy as np
            if isinstance(obj, np.integer):
                return int(obj)
            if isinstance(obj, np.floating):
                return float(obj)
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            return super().default(obj)

    with open(path, "w") as f:
        json.dump(data, f, indent=2, cls=_NumpyEncoder)

    log.info(f"[SceneIO] Saved {len(objects_out)} objects → {path}")


def load_scene(path: str, show_controls: bool = False, headless: bool = False):
    """Restore a scene from a JSON file previously saved with :func:`save_scene`.

    Parameters
    ----------
    path          : str  — path to the ``.json`` file.
    show_controls : bool — whether to open the controls panel window.
    headless      : bool — whether to run without a display.

    Returns
    -------
    Scene — a fully initialised (but not yet precompiled) scene.
    """
    with open(path) as f:
        data = json.load(f)
    scene = scene_from_dict(data, show_controls=show_controls, headless=headless, source=path)
    log.info(f"[SceneIO] Loaded {len(scene.objects)} objects from '{path}'")
    return scene


def scene_from_dict(data: Dict[str, Any], show_controls: bool = False, headless: bool = False,
                    source: str = "scene"):
    """A scene from a dict as `scene_to_dict` makes (and `save_scene` writes)."""
    path = source
    if int(data.get("format_version", 1)) > FORMAT_VERSION:
        warnings.warn(
            f"[SceneIO] '{path}' is scene format {data['format_version']}, newer than "
            f"this FluidForm reads ({FORMAT_VERSION}); some of it may not load.",
            stacklevel=2)

    # Lazy imports to avoid circular issues
    from fluidform.scene_renderer import Scene, BuildVolume, Camera

    # Build volume
    bv = None
    if "build_volume" in data:
        bvd = data["build_volume"]
        bv = BuildVolume(
            center=bvd["center"],
            size=bvd["size"],
            shape=bvd.get("shape", "box"),
            build_direction=bvd.get("build_direction", (0, 1, 0)),
            self_supporting_angle_deg=bvd.get("self_supporting_angle_deg", 45.0),
            layer_height=bvd.get("layer_height", 0.2),
        )

    # Camera
    cam = None
    if "camera" in data:
        cd = data["camera"]
        cam = Camera(pos=cd["pos"], target=cd["target"])

    # Lights
    lights = None
    if data.get("lights"):
        lights = []
        for ld in data["lights"]:
            lights.append({
                "type":      ld.get("type", "directional"),
                "pos":       ld["pos"],
                "color":     ld.get("color", [1, 1, 1]),
                "intensity": ld.get("intensity", 1.0),
            })

    # Objects
    objects = []
    for rec in data.get("objects", []):
        obj = _deserialise_obj(rec)
        if obj is not None:
            objects.append(obj)

    # Settings
    settings = data.get("settings", {})
    theme = settings.get("theme", "Classic")
    bg = settings.get("background_color", None)
    use_gradient = settings.get("use_gradient", True)
    if "theme" not in settings and bg is not None and list(bg) == [0, 0, 0] \
            and not settings.get("use_gradient", False):
        # Written before #176: these are the unsynced uniforms' zeros, not
        # a choice of black. Load with the default theme's look instead.
        bg, use_gradient = None, True

    scene = Scene(
        name=data.get("name", "untitled"),
        res=tuple(data.get("resolution", [1280, 720])),
        camera=cam,
        build_volume=bv,
        lights=lights,
        theme=theme,
        background_color=bg,
        use_gradient=use_gradient,
        show_controls=show_controls,
        objects=objects,
        headless=headless,
    )
    return scene


# ---------------------------------------------------------------------------
# Deserialisation helpers
# ---------------------------------------------------------------------------

def _make_obj(cls_name: str, attrs: Dict[str, Any]):
    """Instantiate a primitive from its class name and attribute dict."""
    import fluidform.primitives as P
    import fluidform.infills as I

    # Normalise vectors
    def v3(key, default=(0, 0, 0)):
        val = attrs.get(key, default)
        return Vec(val) if isinstance(val, (list, tuple)) else val

    def v4(key, default=(0, 0, 0, 1)):
        val = attrs.get(key, default)
        return Vec(val) if isinstance(val, (list, tuple)) else val

    ori = v4("orientation")

    class_map = {
        # Primitives
        "Box":               lambda: P.Box(
            center=v3("center"), bounds=Vec(attrs["bounds"]), orientation=ori),
        "Sphere":            lambda: P.Sphere(
            center=v3("center"), radius=attrs["radius"]),
        "Cylinder":          lambda: P.Cylinder(
            center=v3("center"), radius=attrs["radius"],
            height=attrs["height"], orientation=ori),
        "Torus":             lambda: P.Torus(
            center=v3("center"), tx=attrs["tx"], ty=attrs["ty"], orientation=ori),
        "Capsule":           lambda: P.Capsule(
            center=v3("center"), height=attrs["height"],
            radius=attrs["radius"], orientation=ori),
        "Cone":              lambda: P.Cone(
            radius_1=attrs["r1"], radius_2=attrs["r2"],
            height=attrs["h"], center=v3("center"), orientation=ori),
        "Helix":             lambda: P.Helix(
            center=v3("center"), radius=attrs["radius"],
            height=attrs["height"], pitch=attrs["pitch"],
            thickness=attrs["thickness"], orientation=ori),
        "Pipe":              lambda: P.Pipe(
            center=v3("center"), height=attrs["height"],
            radius=attrs["radius"], thickness=attrs["thickness"],
            orientation=ori),
        "Pyramid":           lambda: P.Pyramid(
            height=attrs["h"], base_size=attrs["base"],
            center=v3("center"), orientation=ori),
        "RoundedBox":        lambda: P.RoundedBox(
            center=v3("center"), bounds=Vec(attrs["bounds"]),
            radius=attrs["radius"], orientation=ori),
        "Ellipsoid":         lambda: P.Ellipsoid(
            center=v3("center"), radii=Vec(attrs["radii"]), orientation=ori),
        "HexPrism":          lambda: P.HexPrism(
            center=v3("center"), radius=attrs["radius"],
            height=attrs["height"], orientation=ori),
        "Octahedron":        lambda: P.Octahedron(
            center=v3("center"), size=attrs["size"], orientation=ori),
        "RoundedCylinder":   lambda: P.RoundedCylinder(
            center=v3("center"), radius=attrs["radius"],
            rounding=attrs["rounding"], height=attrs["height"], orientation=ori),
        "Link":              lambda: P.Link(
            center=v3("center"), length=attrs["length"],
            ring_radius=attrs["ring_r"], tube_radius=attrs["tube_r"], orientation=ori),
        "TriangularPrism":   lambda: P.TriangularPrism(
            center=v3("center"), base_radius=attrs["base_radius"],
            height=attrs["height"], orientation=ori),
        "CutSphere":         lambda: P.CutSphere(
            center=v3("center"), radius=attrs["radius"],
            cut_height=attrs["cut_height"], orientation=ori),
        "CutHollowSphere":   lambda: P.CutHollowSphere(
            center=v3("center"), radius=attrs["radius"],
            cut_height=attrs["cut_height"], thickness=attrs["thickness"],
            orientation=ori),
        "SolidAngle":        lambda: P.SolidAngle(
            center=v3("center"), radius=attrs["radius"],
            half_angle=attrs["half_angle"], orientation=ori),
        "RoundCone":         lambda: P.RoundCone(
            center=v3("center"), r1=attrs["r1"], r2=attrs["r2"],
            height=attrs["height"], orientation=ori),
        "DeathStar":         lambda: P.DeathStar(
            center=v3("center"), ra=attrs["ra"], rb=attrs["rb"],
            d=attrs["d"], orientation=ori),
        "Vesica":            lambda: P.Vesica(
            center=v3("center"), r=attrs["r"], d=attrs["d"], orientation=ori),
        # Lattice / TPMS
        "Gyroid":    lambda: I.Gyroid(
            period=attrs["period"], thickness=attrs["thickness"],
            center=v3("center"), orientation=ori,
            lattice_type='sheet' if attrs.get("lattice_type", 0) == 1 else 'skeletal'),
        "SchwarzP":  lambda: I.SchwarzP(
            period=attrs["period"], thickness=attrs["thickness"],
            center=v3("center"), orientation=ori,
            lattice_type='sheet' if attrs.get("lattice_type", 0) == 1 else 'skeletal'),
        "SchwarzD":  lambda: I.SchwarzD(
            period=attrs["period"], thickness=attrs["thickness"],
            center=v3("center"), orientation=ori,
            lattice_type='sheet' if attrs.get("lattice_type", 0) == 1 else 'skeletal'),
        "Lidinoid":  lambda: I.Lidinoid(
            period=attrs["period"], thickness=attrs["thickness"],
            center=v3("center"), orientation=ori,
            lattice_type='sheet' if attrs.get("lattice_type", 0) == 1 else 'skeletal'),
        "Neovius":   lambda: I.Neovius(
            period=attrs["period"], thickness=attrs["thickness"],
            center=v3("center"), orientation=ori,
            lattice_type='sheet' if attrs.get("lattice_type", 0) == 1 else 'skeletal'),
        "FischerKoch": lambda: I.FischerKoch(
            period=attrs["period"], thickness=attrs["thickness"],
            center=v3("center"), orientation=ori,
            lattice_type='sheet' if attrs.get("lattice_type", 0) == 1 else 'skeletal'),
        "SplitP":    lambda: I.SplitP(
            period=attrs["period"], thickness=attrs["thickness"],
            center=v3("center"), orientation=ori,
            lattice_type='sheet' if attrs.get("lattice_type", 0) == 1 else 'skeletal'),
        "GyroidShell": lambda: I.GyroidShell(
            period=attrs["period"], thickness=attrs["thickness"],
            center=v3("center"), orientation=ori),
        "GridLattice": lambda: I.GridLattice(
            period=attrs["period"], thickness=attrs["thickness"],
            center=v3("center"), orientation=ori,
            grid_type={0: 'orthogonal', 1: 'diagonal', 2: 'reinforced'}.get(
                attrs.get("grid_type_id", 0), 'orthogonal')),
    }

    factory = class_map.get(cls_name)
    if factory is None and cls_name:
        t = extensions.object_type(cls_name)            # a library's type (fluidform.extensions)
        if t is not None:
            factory = lambda: t.factory(dict(attrs))   # noqa: E731
    if factory is None:
        warnings.warn(f"[SceneIO] Cannot deserialise '{cls_name}' — skipped.")
        return None

    try:
        obj = factory()
    except Exception as e:
        warnings.warn(f"[SceneIO] Failed to construct '{cls_name}': {e}")
        return None

    # Lattice state the constructors don't take: set_cylindrical()/
    # set_polar() (coord_type), invert, and the raw lattice_type, which
    # set_field_driven()/set_field_type_driven() offset by 10/20.
    for attr in ("coord_type", "invert"):
        if attr in attrs and hasattr(obj, attr):
            setattr(obj, attr, int(attrs[attr]))
    if "lattice_type" in attrs and hasattr(obj, "lattice_type"):
        obj.lattice_type = attrs["lattice_type"]
    return obj


def _deserialise_obj(rec: Dict[str, Any]):
    """Reconstruct a geometry object (with its CSG operands and
    deformations) from a dict; None, with a warning, if any part of it
    can't be built (a partial object would be the wrong shape)."""
    obj = _make_obj(rec["class"], rec.get("attrs", {}))
    if obj is None:
        return None

    if rec.get("name"):
        obj.name = rec["name"]
    if rec.get("enabled") is False:
        obj.enabled = False
    if rec.get("printed") is False:
        obj.printed = False

    if "ops" in rec:
        for op in rec["ops"]:
            method = op.get("method")
            if method not in _OP_METHODS:
                warnings.warn(f"[SceneIO] '{rec['class']}' skipped: unknown operator {method!r}.")
                return None
            args = ()
            if method in _CSG_METHODS:
                operand = _deserialise_obj(op.get("operand") or {"class": None})
                if operand is None:
                    warnings.warn(f"[SceneIO] '{rec['class']}' skipped: its {method} operand failed to load.")
                    return None
                args = (operand,)
            try:
                getattr(obj, method)(*args, **op.get("kwargs", {}))
            except Exception as e:
                warnings.warn(f"[SceneIO] '{rec['class']}' skipped: {method}() failed: {e}")
                return None
        # After the operators: as_surface() changes the material's alpha,
        # and the saved material is already the final one.
        _apply_material(obj, rec["material"])
        _apply_finish(obj, rec)
        return obj

    # Format 1: only the last CSG was saved.
    _apply_material(obj, rec["material"])
    _apply_finish(obj, rec)
    csg_type = rec.get("csg_type", 0)
    csg_k    = rec.get("csg_k", 0.0)
    if csg_type != 0 and rec.get("csg_other_class"):
        other = _make_obj(rec["csg_other_class"], rec.get("csg_other_attrs", {}))
        if other is not None:
            _apply_material(other, rec.get("csg_other_material", rec["material"]))
            if csg_type == 1:
                obj.union(other, k=csg_k)
            elif csg_type == 2:
                obj.subtraction(other, k=csg_k)
            elif csg_type == 3:
                obj.intersection(other, k=csg_k)

    return obj
