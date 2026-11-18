"""
fluidform/scene_io.py
====================
JSON serialisation and deserialisation for FluidForm scenes.

Saves and restores:
  • Build volume (center, size, shape, build direction, layer height)
  • Camera pose (position, target)
  • Scene settings (name, resolution, background colour, theme)
  • All primitive objects with their constructor parameters and materials
  • CSG relationships (union, subtraction, intersection, blend radius)
  • Lights

**What is NOT saved**:
  • FluidSystem, MeshObject, PointCloud — these depend on external data or
    dynamic state; they are skipped with a warning.
  • Compiled Taichi kernels — the restored scene will recompile on first use.
  • Field objects — these are skipped (field data may be large / GPU-resident).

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

import taichi as ti

log = logging.getLogger("fluidform")

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _vec_to_list(v) -> list:
    """Convert a ti.Vector or sequence to a plain Python list."""
    try:
        return list(v.to_numpy())
    except AttributeError:
        return list(v)


def _list_to_vec(lst: list) -> ti.math.vec3:
    return ti.Vector(lst)


def _extract_material(mat) -> Dict[str, Any]:
    """Serialise a Taichi Material struct to a plain dict."""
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
    }


def _apply_material(obj, mat_dict: Dict[str, Any]) -> None:
    """Apply a serialised material dict back onto an object's .material."""
    from fluidform.geometry_object import Material
    obj.material = Material(
        color=ti.Vector(mat_dict["color"]),
        alpha=mat_dict["alpha"],
        metallic=mat_dict["metallic"],
        roughness=mat_dict["roughness"],
        ior=mat_dict["ior"],
        diffusivity=mat_dict["diffusivity"],
        emissivity=mat_dict["emissivity"],
        radiance=ti.Vector(mat_dict["radiance"]),
        coat=mat_dict.get("coat", 0.0),
        coat_roughness=mat_dict.get("coat_roughness", 0.0),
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
    "Gyroid":            ["center", "period", "thickness", "orientation", "lattice_type", "coord_type"],
    "SchwarzP":          ["center", "period", "thickness", "orientation", "lattice_type", "coord_type"],
    "SchwarzD":          ["center", "period", "thickness", "orientation", "lattice_type", "coord_type"],
    "Lidinoid":          ["center", "period", "thickness", "orientation", "lattice_type", "coord_type"],
    "Neovius":           ["center", "period", "thickness", "orientation", "lattice_type", "coord_type"],
    "FischerKoch":       ["center", "period", "thickness", "orientation", "lattice_type", "coord_type"],
    "SplitP":            ["center", "period", "thickness", "orientation", "lattice_type", "coord_type"],
    "GyroidShell":       ["center", "period", "thickness", "orientation", "coord_type"],
    "GridLattice":       ["center", "period", "thickness", "orientation", "grid_type_id", "coord_type"],
}

_SKIP_CLASSES = {"MeshObject", "FluidSystem", "PointCloud"}


def can_save(obj) -> bool:
    """Whether save_scene() can write *obj* (a built-in primitive or
    infill); other objects are skipped with a warning."""
    cls = obj.__class__.__name__
    return cls in _PRIMITIVE_ATTRS and cls not in _SKIP_CLASSES


def _serialise_obj(obj) -> Optional[Dict[str, Any]]:
    """Serialise a single geometry object to a dict.  Returns None for unsupported types."""
    cls = obj.__class__.__name__

    if cls in _SKIP_CLASSES:
        warnings.warn(
            f"[SceneIO] {cls} objects cannot be serialised — skipped.",
            stacklevel=4,
        )
        return None

    if cls not in _PRIMITIVE_ATTRS:
        warnings.warn(
            f"[SceneIO] Unknown primitive class '{cls}' — skipped.",
            stacklevel=4,
        )
        return None

    attrs = {}
    for attr in _PRIMITIVE_ATTRS[cls]:
        val = getattr(obj, attr, None)
        if val is None:
            continue
        # Try to convert ti.Vector / numpy to list; leave scalars as-is
        try:
            attrs[attr] = _vec_to_list(val)
        except Exception:
            attrs[attr] = float(val) if not isinstance(val, (bool, int)) else val

    record: Dict[str, Any] = {
        "class":    cls,
        "attrs":    attrs,
        "material": _extract_material(obj.material),
        "csg_type": obj.csg_type,
        "csg_k":    float(obj.csg_k),
    }
    if getattr(obj, "name", None):
        record["name"] = obj.name

    # CSG child reference — stored by index; resolved during load
    if obj.csg_other is not None:
        record["csg_other_class"] = obj.csg_other.__class__.__name__
        record["csg_other_attrs"] = {}
        for attr in _PRIMITIVE_ATTRS.get(obj.csg_other.__class__.__name__, []):
            val = getattr(obj.csg_other, attr, None)
            if val is None:
                continue
            try:
                record["csg_other_attrs"][attr] = _vec_to_list(val)
            except Exception:
                record["csg_other_attrs"][attr] = float(val) if not isinstance(val, (bool, int)) else val
        record["csg_other_material"] = _extract_material(obj.csg_other.material)

    return record


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def save_scene(scene, path: str) -> None:
    """Serialise *scene* to a JSON file at *path*.

    Parameters
    ----------
    scene : Scene — FluidForm scene instance.
    path  : str   — output path, e.g. ``"design.json"``.
    """
    data: Dict[str, Any] = {
        "fluidform_version": "1.0",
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

    # Camera — position/lookat live on the inner ti.ui.Camera object (.cam)
    cam = scene.camera
    ti_cam = cam.cam
    data["camera"] = {
        "pos":    _vec_to_list(ti_cam.curr_position),
        "target": _vec_to_list(ti_cam.curr_lookat),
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
    if float(getattr(scene, "exposure", 1.0)) != 1.0:
        settings["exposure"] = float(scene.exposure)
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
    scene.exposure = float(settings.get("exposure", 1.0))

    log.info(f"[SceneIO] Loaded {len(objects)} objects from '{path}'")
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
        return ti.Vector(val) if isinstance(val, (list, tuple)) else val

    def v4(key, default=(0, 0, 0, 1)):
        val = attrs.get(key, default)
        return ti.Vector(val) if isinstance(val, (list, tuple)) else val

    ori = v4("orientation")

    class_map = {
        # Primitives
        "Box":               lambda: P.Box(
            center=v3("center"), bounds=ti.Vector(attrs["bounds"]), orientation=ori),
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
            center=v3("center"), bounds=ti.Vector(attrs["bounds"]),
            radius=attrs["radius"], orientation=ori),
        "Ellipsoid":         lambda: P.Ellipsoid(
            center=v3("center"), radii=ti.Vector(attrs["radii"]), orientation=ori),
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
            ring_r=attrs["ring_r"], tube_r=attrs["tube_r"], orientation=ori),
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
    if factory is None:
        warnings.warn(f"[SceneIO] Cannot deserialise '{cls_name}' — skipped.")
        return None

    try:
        return factory()
    except Exception as e:
        warnings.warn(f"[SceneIO] Failed to construct '{cls_name}': {e}")
        return None


def _deserialise_obj(rec: Dict[str, Any]):
    """Reconstruct a geometry object (and its CSG child) from a dict."""
    obj = _make_obj(rec["class"], rec.get("attrs", {}))
    if obj is None:
        return None

    if rec.get("name"):
        obj.name = rec["name"]

    _apply_material(obj, rec["material"])

    # Restore CSG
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
