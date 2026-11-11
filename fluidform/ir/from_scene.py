"""A Taichi ``Scene`` as the WGSL renderer's inputs.

``wgsl_inputs(scene)`` reads what ``wgsl_run.WgslScene`` and its shading need
from a ``scene_renderer.Scene``: the objects' IR trees, the scene's baked grid
when its cache is on (``grid_store.scene_grid``), one ``wgsl_scene.Material``
per object, the lights and the environment, as the Taichi uniforms hold them,
and the editor state (``editor``: build volume, slices, picked object).
Needs wgpu.
"""
from __future__ import annotations


def _vec(v):
    return tuple(float(x) for x in (v.to_numpy() if hasattr(v, "to_numpy") else v))


def wgsl_inputs(scene, **kw):
    """``(WgslScene, materials, lights, env)`` for ``scene``; ``kw`` goes to
    ``WgslScene``. Bakes the grid first if it is stale."""
    from . import wgsl_run
    from .wgsl_scene import Environment, Light, Material
    from ..grid_store import scene_grid
    scene._ensure_grid_clean()
    scene.sync_uniforms()
    u = scene.uniforms[None]
    lights = [Light(_vec(scene.lights[i].pos), _vec(scene.lights[i].color), float(scene.lights[i].intensity),
                    int(scene.lights[i].type)) for i in range(scene.num_lights)]
    hdri = None
    if int(scene.hdri_enabled[None]) == 1:
        hdri = _hdri_image(scene)
    env = Environment(_vec(u.bg_color), _vec(u.sky_zenith_color), bool(u.use_gradient),
                      bool(u.skylight_enabled), _vec(u.skylight_color), float(u.skylight_intensity),
                      hdri, float(scene.hdri_exposure[None]))
    mats = [Material(_vec(o.material.color), float(o.material.metallic), float(o.material.roughness),
                     float(o.material.emissivity), _vec(o.material.radiance), float(o.material.alpha),
                     float(o.material.ior), float(o.material.coat), float(o.material.coat_roughness), _paint(o))
            for o in scene.objects]
    grid = scene_grid(scene)
    ws = wgsl_run.WgslScene([o.to_ir() for o in scene.objects], grid=grid,
                            grid_store=scene.grid_store if grid is not None else None, **kw)
    ws.set_editor(editor(scene))
    ws.set_hidden(hidden(scene))
    return ws, mats, lights, env


def hidden(scene):
    """One flag per object: not drawn (``enabled`` off, or a reference while
    ``show_references`` is off), as ``Scene._eval_obj_sdf`` and its callers skip them."""
    from ..references import References
    show_refs = int(scene.show_references[None]) != 0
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
                          float(obj.height), float(obj.opacity), obj.texture.to_numpy())
    return None


def editor(scene):
    """The scene's ``wgsl_scene.Editor`` as its uniforms and slices hold it
    (call ``scene.sync_uniforms()`` first for the theme's current colours)."""
    from .wgsl_scene import BuildVolume, Editor, Slice
    u = scene.uniforms[None]
    vol = None
    if scene.build_volume is not None:
        vol = BuildVolume(_vec(u.bv_center), _vec(u.bv_bounds), int(u.bv_shape), float(u.bv_thickness),
                          _vec(u.bv_bbox_color), _vec(u.bv_floor_color), float(u.bv_bbox_alpha),
                          float(u.bv_floor_alpha))
    slices = []
    if scene.has_slices:
        for i in range(scene.num_slices):
            s = scene.slices[i]
            if int(s.state):
                d = _vec(s.data)
                slices.append(Slice(d[:3], d[3], int(s.state), int(s.visuals)))
    return Editor(vol, bool(u.show_bbox), bool(u.show_floor), scene.oob_mode == 0 and vol is not None,
                  tuple(slices), _vec(u.slice_color_in), _vec(u.slice_color_out),
                  float(u.slice_sdf_density), int(scene.picked_object_id))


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
        sc._scene_dirty = False

    def _read_view(self):
        from .wgsl_scene import Environment, Light, Material  # noqa: F401
        sc = self.scene
        sc.sync_uniforms()
        _, mats, lights, env = _shading_inputs(sc)
        return dict(mats=mats, lights=lights, env=env, editor=editor(sc), hidden=hidden(sc),
                    fp=(_fingerprint(mats), _fingerprint(lights), _fingerprint(env),
                        _fingerprint(editor(sc)), tuple(hidden(sc))))

    def resize(self, res):
        self.res = tuple(res)
        self.session.resize(self.res)

    def update(self, check_view=True) -> bool:
        """Bring the WGSL side up to date. True if ``session`` is a new object."""
        from .wgsl_scene import group_key
        sc = self.scene
        new = False
        if sc._scene_dirty:
            sc._scene_dirty = False
            sc._ensure_grid_clean()
            trees = [o.to_ir() for o in sc.objects]
            keys = [group_key(t) for t in trees]
            grid_now = sc.use_sdf_cache[None] == 1
            if keys != self._keys or grid_now != (self.ws.layout.grid is not None):
                cam = self.session._cam
                self._rebuild()
                if cam is not None:
                    self.session.set_camera(*cam)
                return True
            for i, t in enumerate(trees):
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
            v = self._read_view()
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
        return new


def _param_values(tree):
    from . import nodes as n
    return n.param_values(tree)


def _shading_inputs(scene):
    """``wgsl_inputs`` without building a scene: (None, materials, lights, env)."""
    from .wgsl_scene import Environment, Light, Material
    u = scene.uniforms[None]
    lights = [Light(_vec(scene.lights[i].pos), _vec(scene.lights[i].color), float(scene.lights[i].intensity),
                    int(scene.lights[i].type)) for i in range(scene.num_lights)]
    hdri = None
    if int(scene.hdri_enabled[None]) == 1:
        hdri = _hdri_image(scene)
    env = Environment(_vec(u.bg_color), _vec(u.sky_zenith_color), bool(u.use_gradient),
                      bool(u.skylight_enabled), _vec(u.skylight_color), float(u.skylight_intensity),
                      hdri, float(scene.hdri_exposure[None]))
    mats = [Material(_vec(o.material.color), float(o.material.metallic), float(o.material.roughness),
                     float(o.material.emissivity), _vec(o.material.radiance), float(o.material.alpha),
                     float(o.material.ior), float(o.material.coat), float(o.material.coat_roughness), _paint(o))
            for o in scene.objects]
    return None, mats, lights, env


def _hdri_image(scene):
    """The scene's HDRI as (H, W, 3): ``load_hdri``'s image, or read back from
    ``hdri_pixels`` once (pixels set directly) and kept, so it stays one array."""
    img = getattr(scene, "hdri_image", None)
    if img is None:
        img = scene.hdri_image = scene.hdri_pixels.to_numpy().transpose(1, 0, 2)
    return img
