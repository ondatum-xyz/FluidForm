"""A ``Scene`` as the WGSL renderer's inputs.

``wgsl_inputs(scene)`` reads what ``wgsl_run.WgslScene`` and its shading need
from a ``scene_renderer.Scene``: the objects' IR trees, the scene's baked grid
when its cache is on (``grid_store.scene_grid``), one ``wgsl_scene.Material``
per object, the lights and the environment, and the editor state (``editor``:
build volume, slices, picked object). All of it is plain Python state on the
scene, read straight off its attributes.
Needs wgpu.
"""
from __future__ import annotations


def _vec(v):
    return tuple(float(x) for x in (v.to_numpy() if hasattr(v, "to_numpy") else v))


def wgsl_inputs(scene, **kw):
    """``(WgslScene, materials, lights, env)`` for ``scene``; ``kw`` goes to
    ``WgslScene``. Bakes the grid first if it is stale."""
    from . import scene_field, wgsl_run
    from ..grid_store import scene_grid
    scene._ensure_grid_clean()
    f = read_fields(scene)
    ts = trees(scene, f)   # (before materials: they reuse its production reports)
    mats, lights, env = materials(scene), f["lights"], environment(scene, f)
    grid = scene_grid(scene)
    vol = scene_field.volume(scene)
    ws = wgsl_run.WgslScene(ts, grid=grid, grid_store=scene.grid_store if grid is not None else None,
                            volumes=() if vol is None else (vol,), **kw)
    ws.set_editor(editor(scene, f))
    ws.set_hidden(hidden(scene, f))
    return ws, mats, lights, env


def trees(scene, fields=None):
    """The objects' trees as the WGSL renderer draws them: field-driven lattices
    given the scene's field, and each object's production finish (render only:
    the exports read ``to_ir()``)."""
    from . import scene_field
    show, density, on, strength, version = (fields or read_fields(scene, ("field",)))["field"]
    out = []
    for o in scene.objects:
        ir = o.to_ir()
        t = scene_field.with_field(ir, scene, (on, strength))
        fin = getattr(o, "finish", None)
        if fin is not None:
            rep = _current_report(o, ir)   # after check_production: the part as the method makes it
            if rep is not None:
                t = rep.made(t)
            t = fin.node(t)
        out.append(t)
    return out


def _current_report(obj, tree=None):
    """``production.current(obj)``, remembered on the object against the report
    and the finish it was found for: ``trees`` finds it from the tree it has
    just built, and ``_paint`` (read on every view check) reuses that answer
    instead of building and comparing the part's IR again. A change to the part
    marks the scene dirty, so ``trees`` runs again before the next view check."""
    from .. import production
    rep = obj.__dict__.get("_production")
    fin = getattr(obj, "finish", None)
    if rep is None or fin is None:
        return None
    rec = fin.to_dict()
    memo = obj.__dict__.get("_production_shown")
    if tree is None and memo is not None and memo[0] is rep and memo[1] == rec:
        return memo[2]
    cur = production.current(obj, tree)
    obj.__dict__["_production_shown"] = (rep, rec, cur)
    return cur


def hidden(scene, fields=None):
    """One flag per object: not drawn (``enabled`` off, or a reference while
    ``show_references`` is off), as ``Scene._eval_obj_sdf`` and its callers skip them."""
    from ..references import References
    show_refs = (fields or read_fields(scene, ("refs",)))["refs"]
    return [int(not getattr(o, "enabled", True) or (isinstance(o, References) and not show_refs))
            for o in scene.objects]


def _paint(obj):
    """The paint for an object whose class colours its surface per point, else None.
    An overlay set on the object (``physics.show_stress``) wins."""
    overlay = getattr(obj, "overlay_paint", None)
    if overlay is not None:
        return overlay
    from ..references import Gizmo, RefImage
    from .wgsl_scene import AxesPaint, ImagePaint
    if type(obj).get_material is Gizmo.get_material:
        return AxesPaint(_vec(obj.center), float(obj.size), float(obj.thickness))
    if type(obj).get_material is RefImage.get_material:
        return ImagePaint(_vec(obj.center), _vec(obj.basis_r), _vec(obj.basis_u), float(obj.width),
                          float(obj.height), float(obj.opacity), _texture(obj))
    if getattr(obj, "finish", None) is not None and "_production" in obj.__dict__:
        rep = _current_report(obj)
        q = rep.paint(obj) if rep is not None else None
        if q is not None:   # the production check's violations, tinted
            return q
    from . import bake
    if bake.custom_material(obj):
        return bake.paint(obj)
    return None


def _texture(obj):
    """A RefImage's pixels, (H, W, 4) float32."""
    return obj.texture_image


def editor(scene, fields=None):
    """The scene's ``wgsl_scene.Editor``: the build volume, the theme's editor colours
    and the slices (``fields``: ``read_fields``)."""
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
                  printability=printability(scene), red=scene.oob_mode == 1 and vol is not None)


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


# The parts of the view read_fields() returns
FIELD_PARTS = ("lights", "slices", "sky", "hdri", "refs", "field")


def read_fields(scene, parts=FIELD_PARTS, into=None):
    """The lights, slices, skylight, HDRI switch, reference visibility and field-tab
    state (``FIELD_PARTS``) as the WGSL side's values, into ``into``."""
    from .wgsl_scene import Light, Slice
    out = {} if into is None else into
    if "lights" in parts:
        out["lights"] = [Light(_vec(L.pos), _vec(L.color), float(L.intensity), int(L.type))
                         for L in scene.lights[:scene.num_lights]]
    if "slices" in parts:
        sl = []
        if scene.has_slices:
            for S in scene.slices[:scene.num_slices]:
                if int(S.state):
                    d = _vec(S.data)
                    sl.append(Slice(d[:3], d[3], int(S.state), int(S.visuals)))
        out["slices"] = tuple(sl)
    if "sky" in parts:
        out["sky"] = (bool(scene.skylight_enabled), _vec(scene.skylight_color), float(scene.skylight_intensity))
    if "hdri" in parts:
        out["hdri"] = (int(scene.hdri_enabled) == 1, float(scene.hdri_exposure))
    if "refs" in parts:
        out["refs"] = int(scene.show_references) != 0
    if "field" in parts:   # (show volumetric, its density, influence on, strength, the samples' version)
        out["field"] = (False, 0.2, False, 0.0, 0)
        if scene.has_field:
            out["field"] = (bool(scene.show_field_volumetric), float(scene.field_viz_density),
                            bool(scene.enable_field_influence), float(scene.field_influence_strength),
                            int(getattr(scene.field_obj, "version", 0)))
    return out


def materials(scene):
    from .wgsl_scene import Material
    return [Material(_vec(o.material.color), float(o.material.metallic), float(o.material.roughness),
                     float(o.material.emissivity), _vec(o.material.radiance), float(o.material.alpha),
                     float(o.material.ior), float(o.material.coat), float(o.material.coat_roughness), _paint(o),
                     float(getattr(o.material, "attenuation_distance", 0.0)), float(getattr(o.material, "scatter", 0.0)),
                     float(getattr(o.material, "anisotropy", 0.0)))
            for o in scene.objects]


def environment(scene, fields):
    from .wgsl_scene import Environment
    sky_on, sky_col, sky_int = fields["sky"]
    hdri_on, exposure = fields["hdri"]
    return Environment(_vec(scene.active_theme_bg), _vec(scene.active_theme_sky), bool(scene.use_gradient),
                       sky_on, sky_col, sky_int, _hdri_image(scene) if hdri_on else None, exposure,
                       float(scene.light_env_scale), float(scene.exposure),
                       shadow_catcher=bool(getattr(scene, "shadow_catcher", False)),
                       catcher_height=scene._shadow_catcher_height() if getattr(scene, "shadow_catcher", False) else 0.0,
                       catcher_strength=float(getattr(scene, "shadow_catcher_strength", 1.0)))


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
        self.session = ws.session(self.res, mats, lights, env, low=getattr(sc, "render_mode", "full") == "low",
                                  **self.session_kw)
        self._view = self._read_view()
        self._pushed = self._view
        self._field_state = self._fields["field"]
        sc._scene_dirty = False

    def _read_view(self, parts=FIELD_PARTS):
        """The view, with the ``read_fields`` ``parts`` re-read (the rest kept)."""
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
        ``check_view``: compare the view, re-reading the ``read_fields`` ``parts`` of it
        (default all, ``FIELD_PARTS``)."""
        from .wgsl_scene import group_key
        sc = self.scene
        new = False
        if sc._scene_dirty:
            sc._scene_dirty = False
            sc._ensure_grid_clean()
            new_trees = trees(sc, self._fields)
            keys = [group_key(t) for t in new_trees]
            grid_now = int(sc.use_sdf_cache) == 1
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
                if (fm, fl, fe) != (om, ol, oe):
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
    """The scene's HDRI as (H, W, 3) (``load_hdri``'s image), or None if none is loaded."""
    return getattr(scene, "hdri_image", None)
