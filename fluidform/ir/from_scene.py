"""A Taichi ``Scene`` as the WGSL renderer's inputs.

``wgsl_inputs(scene)`` reads what ``wgsl_run.WgslScene`` and its shading need
from a ``scene_renderer.Scene``: the objects' IR trees, the scene's baked grid
when its cache is on (``grid_store.scene_grid``), one ``wgsl_scene.Material``
per object, the lights and the environment, as the Taichi uniforms hold them,
and the editor state (``editor``: build volume, slices, picked object).
Needs wgpu.
"""
from __future__ import annotations

import dataclasses


def _vec(v):
    return tuple(float(x) for x in (v.to_numpy() if hasattr(v, "to_numpy") else v))


def wgsl_inputs(scene, **kw):
    """``(WgslScene, materials, lights, env)`` for ``scene``; ``kw`` goes to
    ``WgslScene``. Bakes the grid first if it is stale."""
    from . import scene_field, wgsl_run
    from ..grid_store import scene_grid
    scene._ensure_grid_clean()
    scene.sync_uniforms()          # once, at build: Taichi kernels run after this may read them
    f = read_fields(scene)
    mats, lights, env = materials(scene), f["lights"], environment(scene, f)
    grid = scene_grid(scene)
    vol = scene_field.volume(scene)
    ws = wgsl_run.WgslScene(trees(scene, f), grid=grid, grid_store=scene.grid_store if grid is not None else None,
                            volumes=() if vol is None else (vol,), **kw)
    ws.set_editor(editor(scene, f))
    ws.set_hidden(hidden(scene, f))
    return ws, mats, lights, env


def trees(scene, fields=None):
    """The objects' trees as the WGSL renderer draws them: Taichi-only parts baked
    (``bake.wgsl_tree``) and field-driven lattices given the scene's field."""
    from . import bake, scene_field
    show, density, on, strength, version = (fields or read_fields(scene, ("field",)))["field"]
    return [scene_field.with_field(bake.wgsl_tree(o), scene, (on, strength)) for o in scene.objects]


def hidden(scene, fields=None):
    """One flag per object: not drawn (``enabled`` off, or a reference while
    ``show_references`` is off), as ``Scene._eval_obj_sdf`` and its callers skip them."""
    from ..references import References
    show_refs = (fields or read_fields(scene, ("refs",)))["refs"]
    return [int(not getattr(o, "enabled", True) or (isinstance(o, References) and not show_refs))
            for o in scene.objects]


def _paint(obj):
    """The paint for an object whose class colours its surface per point, else None."""
    from ..references import Gizmo, RefImage
    from .wgsl_scene import AxesPaint, ImagePaint
    if type(obj).get_material is Gizmo.get_material:
        return AxesPaint(_vec(obj.center), float(obj.size), float(obj.thickness))
    if type(obj).get_material is RefImage.get_material:
        return ImagePaint(_vec(obj.center), _vec(obj.basis_r), _vec(obj.basis_u), float(obj.width),
                          float(obj.height), float(obj.opacity), _texture(obj))
    from . import bake
    if bake.custom_material(obj):
        return bake.paint(obj)
    return None


def _texture(obj):
    """A RefImage's pixels as one array per texture (a fresh read would count as a change)."""
    img = getattr(obj, "texture_image", None)
    if img is None:
        img = obj.texture_image = obj.texture.to_numpy()
    return img


def editor(scene, fields=None):
    """The scene's ``wgsl_scene.Editor``, from the values ``sync_uniforms`` would
    write (the build volume, the theme) and the slices (``fields``: ``read_fields``)."""
    from .wgsl_scene import BuildVolume, Editor
    bv = scene.build_volume
    vol = None
    if bv is not None:
        vol = BuildVolume(_vec(bv.center_val), _vec(bv.bounds_val), int(bv.shape_id), float(bv.line_thickness),
                          _vec(scene.active_theme_bbox), _vec(scene.active_theme_floor), float(bv.bbox_alpha),
                          float(bv.floor_alpha))
    f = fields or read_fields(scene, ("slices", "field"))
    view = None
    show, density = f["field"][:2]
    if show:
        from . import scene_field
        from .wgsl_scene import FieldView
        lo, hi = scene_field.box(scene)
        view = FieldView(scene_field.volume(scene), lo, hi, float(scene.field_obj.grid_size[0]) * 0.5, density)
    return Editor(vol, bool(scene.show_bbox), bool(scene.show_floor), scene.oob_mode == 0 and vol is not None,
                  f["slices"], _vec(scene.active_theme_slice_in), _vec(scene.active_theme_slice_out),
                  float(scene.slice_sdf_density), int(scene.picked_object_id), field=view,
                  printability=printability(scene))


def printability(scene):
    """The Build tab's overhang and minimum-feature tints (``wgsl_scene.Printability``), or
    None when neither is on: what ``Scene.render`` passes ``apply_overhang_overlay`` and
    ``apply_feature_overlay``."""
    import math
    from .wgsl_scene import Printability
    bv = scene.build_volume
    overhang = bool(scene.show_overhang) and bv is not None
    features = getattr(scene, "_feature_view", None) if scene._feature_overlay_ready() else None
    if not overhang and features is None:
        return None
    pr = Printability(features=features, feature_alpha=float(scene.feature_overlay_alpha),
                      skip=tuple(0 if getattr(o, "printed", True) else 1 for o in scene.objects))
    if overhang:
        pr.overhang = True
        pr.build_dir = _vec(bv.build_direction)
        pr.sin_threshold = math.sin(float(bv.self_supporting_angle))
        pr.plate_h, pr.plate_tol = float(bv.plate_height()), float(scene._plate_tolerance())
        pr.overhang_alpha = float(scene.overhang_overlay_alpha)
    return pr


# The scene state held in Taichi fields, by part (each read costs a few ms on Metal)
FIELD_PARTS = ("lights", "slices", "sky", "hdri", "refs", "field")


def read_fields(scene, parts=FIELD_PARTS, into=None):
    """The Taichi-field parts of the view (``FIELD_PARTS``) as Python values, into ``into``."""
    from .wgsl_scene import Light, Slice
    out = {} if into is None else into
    if "lights" in parts:
        L = scene.lights.to_numpy()
        out["lights"] = [Light(tuple(map(float, L["pos"][i])), tuple(map(float, L["color"][i])),
                               float(L["intensity"][i]), int(L["type"][i])) for i in range(scene.num_lights)]
    if "slices" in parts:
        sl = []
        if scene.has_slices:
            S = scene.slices.to_numpy()
            for i in range(scene.num_slices):
                if int(S["state"][i]):
                    d = tuple(map(float, S["data"][i]))
                    sl.append(Slice(d[:3], d[3], int(S["state"][i]), int(S["visuals"][i])))
        out["slices"] = tuple(sl)
    if "sky" in parts:
        out["sky"] = (bool(scene.skylight_enabled[None]), _vec(scene.skylight_color[None]),
                      float(scene.skylight_intensity[None]))
    if "hdri" in parts:
        out["hdri"] = (int(scene.hdri_enabled[None]) == 1, float(scene.hdri_exposure[None]))
    if "refs" in parts:
        out["refs"] = int(scene.show_references[None]) != 0
    if "field" in parts:   # (show volumetric, its density, influence on, strength, the samples' version)
        out["field"] = (False, 0.2, False, 0.0, 0)
        if scene.has_field:
            out["field"] = (bool(scene.show_field_volumetric[None]), float(scene.field_viz_density[None]),
                            bool(scene.enable_field_influence[None]), float(scene.field_influence_strength[None]),
                            int(getattr(scene.field_obj, "version", 0)))
    return out


def materials(scene):
    from .wgsl_scene import Material
    return [Material(_vec(o.material.color), float(o.material.metallic), float(o.material.roughness),
                     float(o.material.emissivity), _vec(o.material.radiance), float(o.material.alpha),
                     float(o.material.ior), float(o.material.coat), float(o.material.coat_roughness), _paint(o))
            for o in scene.objects]


def environment(scene, fields):
    from .wgsl_scene import Environment
    sky_on, sky_col, sky_int = fields["sky"]
    hdri_on, exposure = fields["hdri"]
    light = getattr(scene, "active_theme_light", None)
    light_sky = getattr(scene, "active_theme_light_sky", None)
    return Environment(_vec(scene.active_theme_bg), _vec(scene.active_theme_sky), bool(scene.use_gradient),
                       sky_on, sky_col, sky_int, _hdri_image(scene) if hdri_on else None, exposure,
                       None if light is None else _vec(light), None if light_sky is None else _vec(light_sky),
                       float(getattr(scene, "exposure", 1.0)))


def _fingerprint(x):
    """A comparable value for a dataclass tree holding arrays (an HDRI, a texture)."""
    import dataclasses
    import numpy as np
    if dataclasses.is_dataclass(x):
        return tuple(_fingerprint(getattr(x, f.name)) for f in dataclasses.fields(x))
    if isinstance(x, (list, tuple)):
        return tuple(_fingerprint(v) for v in x)
    if isinstance(x, np.ndarray):
        return (x.shape, id(x), float(x.sum()) if x.size < 4096 else x.size)
    return x


class SceneSync:
    """Keeps a ``WgslScene`` and its ``PathSession`` in step with a ``Scene``.

    :meth:`update` once per frame: an object edit (``scene._scene_dirty``, set by
    ``sync_objects_to_gpu`` and ``sync_materials``) rewrites the changed trees
    (``set_tree``, no recompile) or, if the object set or a structure changed,
    builds a new scene and session; the materials, lights, environment, editor
    state and visibility are compared each call (``check_view``) and pushed only
    when they differ. ``session`` is the current ``PathSession``: a presenter
    must re-read ``session.display`` after :meth:`update` returns True."""

    def __init__(self, scene, res, **session_kw):
        self.scene = scene
        self.res = tuple(res)
        self.session_kw = session_kw
        self.ws = self.session = None
        self._rebuild()

    def _rebuild(self):
        from .wgsl_scene import group_key
        sc = self.scene
        ws, mats, lights, env = wgsl_inputs(sc)
        self.ws = ws
        self._keys = [group_key(t) for t in ws.layout.trees]
        self._values = [list(map(float, _param_values(t))) for t in ws.layout.trees]
        self.session = ws.session(self.res, mats, lights, env, **self.session_kw)
        self._view = self._read_view()
        self._pushed = self._view
        self._field_state = self._fields["field"]
        sc._scene_dirty = False

    def _read_view(self, parts=FIELD_PARTS):
        """The view: Python state every call, the Taichi-field ``parts`` re-read (the rest kept)."""
        sc = self.scene
        f = read_fields(sc, parts, getattr(self, "_fields", None))
        self._fields = f
        mats, lights, env, ed, hid = materials(sc), f["lights"], environment(sc, f), editor(sc, f), hidden(sc, f)
        return dict(mats=mats, lights=lights, env=env, editor=ed, hidden=hid,
                    fp=(_fingerprint(mats), _fingerprint(lights), _fingerprint(env), _fingerprint(ed), tuple(hid)))

    def resize(self, res):
        self.res = tuple(res)
        self.session.resize(self.res)

    def update(self, check_view=True, parts=None) -> bool:
        """Bring the WGSL side up to date. True if ``session`` is a new object.
        ``check_view``: compare the view, re-reading the Taichi-field ``parts`` of it
        (default all, ``FIELD_PARTS``)."""
        from .wgsl_scene import group_key
        sc = self.scene
        new = False
        if sc._scene_dirty:
            sc._scene_dirty = False
            sc._ensure_grid_clean()
            new_trees = trees(sc, self._fields)
            keys = [group_key(t) for t in new_trees]
            grid_now = sc.use_sdf_cache[None] == 1
            if keys != self._keys or grid_now != (self.ws.layout.grid is not None):
                cam = self.session._cam
                self._rebuild()
                if cam is not None:
                    self.session.set_camera(*cam)
                return True
            for i, t in enumerate(new_trees):
                v = list(map(float, _param_values(t)))
                if v != self._values[i]:
                    self.ws.set_tree(i, t)
                    self._values[i] = v
            if self.ws.layout.grid is not None:
                from ..grid_store import scene_grid
                g = scene_grid(sc)
                if g is not None and g != self.ws.layout.grid:
                    self.ws.set_grid(g)
            self.session.mark_scene_dirty()
            check_view = True
        if check_view:
            v = self._read_view(FIELD_PARTS if parts is None else parts)
            old = self._pushed
            if v["fp"] != old["fp"]:
                fm, fl, fe, fd, fh = v["fp"]
                om, ol, oe, od, oh = old["fp"]
                if (fm, fl) == (om, ol) and fe != oe and _fingerprint(
                        dataclasses.replace(v["env"], exposure=old["env"].exposure)) == oe:
                    self.session.set_exposure(v["env"].exposure)      # tone map only: no restart
                elif (fm, fl, fe) != (om, ol, oe):
                    self.session.update(v["mats"], v["lights"], v["env"])
                if fh != oh:
                    self.ws.set_hidden(v["hidden"])
                    self.session.mark_scene_dirty()
                if fd != od:
                    self.session.set_editor(v["editor"])
                self._pushed = v
            fs, old_fs = self._fields["field"], self._field_state
            if fs != old_fs:                  # the Field tab, or update_field
                self._field_state = fs
                if fs[2:4] != old_fs[2:4]:    # influence on/off or its strength: the trees change
                    sc._scene_dirty = True
                    return self.update(check_view=False) or new
                if fs[4] != old_fs[4]:
                    self.ws.refresh()
                    self.session.mark_scene_dirty()
        return new


def _param_values(tree):
    from . import nodes as n
    return n.param_values(tree)


def _hdri_image(scene):
    """The scene's HDRI as (H, W, 3): ``load_hdri``'s image, or read back from
    ``hdri_pixels`` once (pixels set directly) and kept, so it stays one array."""
    img = getattr(scene, "hdri_image", None)
    if img is None:
        img = scene.hdri_image = scene.hdri_pixels.to_numpy().transpose(1, 0, 2)
    return img
