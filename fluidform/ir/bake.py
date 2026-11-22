"""A class's own ``get_material(p)`` as a baked grid, so the WGSL renderer can draw it.

A class that overrides ``get_material(p)`` (a colour that varies over the part) is
baked by :func:`paint`: Taichi samples its material at the vertices of a grid
(:data:`PAINT_CELLS`) over the part's box, and the WGSL renderer interpolates it
(``wgsl_scene.VolumePaint``). It is redone when the box or the base ``material``
changes. ``get_material`` is a ``@ti.func``, so this goes with Taichi (step 9 of
Docs/plans/after_0.2.0.md); the shape itself never comes from Taichi any more
(a user ``direct_sdf`` class raises: write it as a ``CustomSDF``).
"""
from __future__ import annotations

import logging

import numpy as np

log = logging.getLogger(__name__)

MAX_SIDE = 512         # samples along any one axis
PAD = 2                # cells of padding round the box
PAINT_CELLS = 262_144  # material samples per painted part: 64^3, 12 MB (three vec4 each)


def _attr_box(obj):
    """World (lo, hi) from the object's grid/bounds attributes, else its ``set_sdf_bounds``
    certificate, or None."""
    lo = getattr(obj, "grid_min", None)
    hi = getattr(obj, "grid_max", None)
    if lo is None or hi is None:
        lo, hi = getattr(obj, "bounds_min", None), getattr(obj, "bounds_max", None)
    if lo is None or hi is None:
        hint = getattr(obj, "sdf_bounds_hint", None)
        cert = hint(include_ir=False) if callable(hint) else None
        if cert is None:
            return None
        return np.asarray(cert[0], np.float64), np.asarray(cert[1], np.float64)   # already world
    lo, hi = np.asarray([float(v) for v in lo]), np.asarray([float(v) for v in hi])
    center = getattr(obj, "center", None)
    if center is None:
        return lo, hi
    c = np.asarray([float(v) for v in center])
    q = getattr(obj, "orientation", None)
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    if q is not None:
        from .numpy_eval import _rotate
        corners = _rotate(corners, tuple(float(v) for v in q))
    pts = corners + c
    return pts.min(axis=0), pts.max(axis=0)


def grid_shape(lo, hi, cells):
    """Samples per axis (each >= 2 PAD + 4, <= MAX_SIDE) for near-cubic cells over lo..hi."""
    ext = np.maximum(np.asarray(hi) - np.asarray(lo), 1e-6)
    h = (float(np.prod(ext)) / cells) ** (1.0 / 3.0)
    return tuple(int(v) for v in np.clip(np.ceil(ext / h) + 1, 2 * PAD + 4, MAX_SIDE))


# -- materials ----------------------------------------------------------------------------

def custom_material(obj) -> bool:
    """Whether ``obj``'s class overrides ``GeometryObject.get_material``."""
    from ..geometry_object import GeometryObject
    fn = getattr(type(obj), "get_material", None)
    return fn is not None and fn is not GeometryObject.get_material


def _materials_at(obj, pts) -> np.ndarray:
    """``obj.get_material(p)`` at each point, on Taichi: (N, 3, 4) float32, the rows the
    WGSL renderer reads (``WgslScene._shade_inputs``): (colour, metallic), (emission,
    roughness), (alpha, ior, coat, coat roughness). A new kernel each call: Taichi reads
    the object's attributes (its ``material`` among them) when it traces one."""
    import taichi as ti

    def k(o, p, out):
        for i in range(p.shape[0]):
            m = o.get_material(ti.Vector([p[i, 0], p[i, 1], p[i, 2]]))
            e = ti.Vector([0.0, 0.0, 0.0])
            if m.emissivity > 0.001:
                e = m.radiance * m.emissivity * 10.0
            out[i, 0, 0], out[i, 0, 1], out[i, 0, 2], out[i, 0, 3] = m.color[0], m.color[1], m.color[2], m.metallic
            out[i, 1, 0], out[i, 1, 1], out[i, 1, 2], out[i, 1, 3] = e[0], e[1], e[2], m.roughness
            out[i, 2, 0], out[i, 2, 1], out[i, 2, 2], out[i, 2, 3] = m.alpha, m.ior, m.coat, m.coat_roughness
    # this module's annotations are strings (``from __future__``), which Taichi can't read
    k.__annotations__ = {"o": ti.template(), "p": ti.types.ndarray(), "out": ti.types.ndarray()}
    pts = np.ascontiguousarray(pts, np.float32)
    out = np.zeros((len(pts), 3, 4), np.float32)
    ti.kernel(k)(obj, pts, out)
    return out


def _material_key(m) -> tuple:
    names = ("color", "alpha", "metallic", "roughness", "ior", "emissivity", "radiance", "coat", "coat_roughness")
    return tuple(tuple(float(x) for x in v) if hasattr(v, "__len__") else float(v)
                 for v in (getattr(m, k) for k in names))


def paint(obj, cells=PAINT_CELLS):
    """``obj``'s ``get_material`` as a ``wgsl_scene.VolumePaint`` over its box (cached on
    ``obj`` by box, ``cells`` and base material), or None if the part has no box or the
    override gives one material everywhere (the base material then draws it)."""
    from . import analysis
    from .wgsl_scene import VolumePaint
    b = analysis.bounds(obj.to_ir())
    if b is None:
        b = _attr_box(obj)
    if b is None:
        log.info(f"[FluidForm] {type(obj).__name__}.get_material has no box to bake over: "
                 "the WGSL renderer draws its base material")
        return None
    lo, hi = np.asarray(b[0], np.float64), np.asarray(b[1], np.float64)
    shape = grid_shape(lo, hi, cells)
    h = (hi - lo) / (np.asarray(shape) - 1 - 2).clip(1)
    lo, hi = lo - h, hi + h                       # a cell past the box each side
    key = (tuple(map(float, lo)), tuple(map(float, hi)), cells, _material_key(obj.material))
    cached = obj.__dict__.get("_ir_paint")
    if cached is not None and cached[0] == key:
        return cached[1]
    import time
    t = time.perf_counter()
    axes = [np.linspace(lo[i], hi[i], shape[i], dtype=np.float32) for i in range(3)]
    pts = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    m = _materials_at(obj, pts)
    q = None
    if np.ptp(m, axis=0).max() > 0.0:
        q = VolumePaint(tuple(map(float, lo)), tuple(map(float, hi)), m.reshape(*shape, 3, 4))
        log.info(f"[FluidForm] baked {type(obj).__name__}.get_material for the WGSL renderer: "
                 f"{'x'.join(map(str, shape))} samples ({time.perf_counter() - t:.1f}s)")
    obj.__dict__["_ir_paint"] = (key, q)
    return q
