"""Taichi-only parts as baked grids, so the WGSL renderer can draw them.

A user ``direct_sdf`` class is a :class:`~.nodes.Native` node: its formula is
Taichi code the other backends can't run. :func:`wgsl_tree` returns an
object's tree with each Native leaf replaced by a :class:`~.nodes.GridSDF` of
its field, sampled once by Taichi (``taichi_lower``) at the vertices of a grid
over the leaf's box, so the rest of the tree (operators, CSG with IR shapes)
stays exact and only the Native part is an approximation.

The box is the Native's own ``bounds``, else the object's ``grid_min`` /
``grid_max`` or ``bounds_min`` / ``bounds_max`` (local to ``center`` and
``orientation`` when it has them, as ``Scene._object_world_aabb`` reads them),
else the world box it declared with ``set_sdf_bounds`` (dropped when its SDF or
placement changes), padded by two cells. A Native with none stays Native (the
WGSL renderer refuses it). Outside the box the field is the distance to the box plus the
smallest sample on its faces: for a field whose surface lies inside the box,
the path to the surface crosses a face, so that is still a lower bound. A box
the part reaches past (a face sample at or under zero: hand-set ``grid_min`` /
``grid_max`` too tight) is grown on those sides and baked again, or the box's
surface would draw as a wall.

The grid's cells are as near cubic as the box allows, with ``cells`` samples
(default :data:`CELLS`) in all; a bake is kept on the object and redone only
when its box or ``cells`` changes (a direct_sdf class reads its attributes when
Taichi traces it, so the Taichi renderer doesn't see other edits either).

A class that overrides ``get_material(p)`` (a colour that varies over the part) is
baked the same way by :func:`paint`: Taichi samples its material at the vertices of
a coarser grid (:data:`PAINT_CELLS`) over the part's box, and the WGSL renderer
interpolates it (``wgsl_scene.VolumePaint``). It is redone when the box or the
base ``material`` changes.
"""
from __future__ import annotations

import logging

import numpy as np

from . import nodes as n

log = logging.getLogger(__name__)

CELLS = 8_000_000      # samples per baked part: 200^3, 32 MB of float32
MAX_SIDE = 512         # samples along any one axis
PAD = 2                # cells of padding round the box
_CHUNK = 1 << 21       # points per Taichi evaluation
PAINT_CELLS = 262_144  # material samples per painted part: 64^3, 12 MB (three vec4 each)


def natives(tree) -> list:
    return [nd for nd in n.walk(tree) if isinstance(nd, n.Native)]


def unbounded(obj, tree=None) -> list:
    """The Native leaves of ``obj``'s tree that have no box to bake over."""
    tree = obj.to_ir() if tree is None else tree
    return [nd for nd in natives(tree) if box(obj, nd, nd is tree) is None]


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


def box(obj, node, top: bool):
    """The box to bake ``node`` over: its bounds, else (for the object's own
    primitive, ``top``) the object's attributes; None if neither."""
    if node.bounds is not None:
        lo, hi = node.bounds
        return np.asarray(lo, np.float64), np.asarray(hi, np.float64)
    return _attr_box(obj) if top else None


def grid_shape(lo, hi, cells=CELLS):
    """Samples per axis (each >= 2 PAD + 4, <= MAX_SIDE) for near-cubic cells over lo..hi."""
    ext = np.maximum(np.asarray(hi) - np.asarray(lo), 1e-6)
    h = (float(np.prod(ext)) / cells) ** (1.0 / 3.0)
    return tuple(int(v) for v in np.clip(np.ceil(ext / h) + 1, 2 * PAD + 4, MAX_SIDE))


def sample(node, lo, hi, shape) -> np.ndarray:
    """``node`` (any tree, Native included) at the vertices of the grid, on Taichi."""
    from . import taichi_lower
    prog = taichi_lower.compile(node)
    axes = [np.linspace(lo[i], hi[i], shape[i], dtype=np.float32) for i in range(3)]
    out = np.empty(int(np.prod(shape)), np.float32)
    nyz = shape[1] * shape[2]
    for s in range(0, out.size, _CHUNK):
        idx = np.arange(s, min(s + _CHUNK, out.size))
        pts = np.column_stack([axes[0][idx // nyz], axes[1][(idx // shape[2]) % shape[1]], axes[2][idx % shape[2]]])
        out[s:s + len(idx)] = prog.evaluate(pts)
    return out.reshape(shape)


def _face_min(a):
    return float(min(a[0].min(), a[-1].min(), a[:, 0].min(), a[:, -1].min(), a[:, :, 0].min(), a[:, :, -1].min()))


def tighten(node, lo, hi, cells=CELLS):
    """lo..hi shrunk to the surface, from a coarse pass of ``cells / 64`` samples.
    A field that is a lower bound on the distance (as the tracer needs) is at most
    half a cell diagonal at the vertex nearest any surface point, so the vertices
    at or under that, grown by a cell, hold the surface."""
    shape = grid_shape(lo, hi, max(cells // 64, 4096))
    a = sample(node, lo, hi, shape)
    h = (hi - lo) / (np.asarray(shape) - 1)
    near = np.argwhere(a <= 0.5 * float(np.linalg.norm(h)))
    if not len(near):
        return lo, hi
    return np.maximum(lo + (near.min(axis=0) - 1) * h, lo), np.minimum(lo + (near.max(axis=0) + 1) * h, hi)


def _faces_reached(a) -> np.ndarray:
    """(3, 2) bool: whether the part reaches each face (low, high per axis) of the grid."""
    return np.array([[a.take(0, axis=k).min() <= 0.0, a.take(-1, axis=k).min() <= 0.0] for k in range(3)])


GROW = 4               # times a box the part reaches past is grown before the bake gives up


def bake(node, lo, hi, cells=CELLS) -> n.GridSDF:
    """A GridSDF (vertex samples, mode 2) of ``node`` over lo..hi (tightened to the
    surface) padded by PAD cells; grown on the sides the part reaches past."""
    from .grids import Grid
    lo, hi = np.asarray(lo, np.float64), np.asarray(hi, np.float64)
    for attempt in range(GROW + 1):
        tlo, thi = tighten(node, lo, hi, cells)
        shape = grid_shape(tlo, thi, cells)
        h = (thi - tlo) / (np.asarray(shape) - 1 - 2 * PAD).clip(1)
        glo, ghi = tlo - PAD * h, thi + PAD * h
        a = sample(node, glo, ghi, shape)
        reached = _faces_reached(a)
        if not reached.any():
            break
        if attempt == GROW:
            log.warning("[FluidForm] a Taichi-only part reaches past its box on every try: the WGSL "
                        "renderer draws it clipped there (set grid_min / grid_max to hold it)")
            break
        ext = np.maximum(hi - lo, 1e-3)
        lo, hi = lo - reached[:, 0] * ext, hi + reached[:, 1] * ext
    lo, hi = glo, ghi
    scale = tuple(float(v) for v in (np.asarray(shape) - 1) / (hi - lo))
    return n.GridSDF(tuple(lo), scale, tuple(hi), Grid(array=a), 2, max(_face_min(a), 0.0))


def _replace(node, swap):
    if isinstance(node, n.Native):
        return swap.get(id(node), node)
    if not node.CHILDREN:
        return node
    kids = {c: n.map_child(getattr(node, c), lambda x: _replace(x, swap)) for c in node.CHILDREN}
    if all(kids[c] is getattr(node, c) for c in node.CHILDREN):
        return node
    import dataclasses
    return dataclasses.replace(node, **kids)


def wgsl_tree(obj, cells=CELLS):
    """``obj.to_ir()`` with every Native it can bound baked into a grid
    (cached on ``obj`` by box and ``cells``)."""
    tree = obj.to_ir()
    found = natives(tree)
    if not found:
        return tree
    cache = obj.__dict__.setdefault("_ir_bakes", {})
    swap = {}
    for i, nd in enumerate(found):
        b = box(obj, nd, nd is tree)
        if b is None:
            continue
        key = (i, tuple(map(float, b[0])), tuple(map(float, b[1])), cells)
        g = cache.get(key)
        if g is None:
            import time
            t = time.perf_counter()
            g = cache[key] = bake(nd, *b, cells=cells)
            log.info(f"[FluidForm] baked {type(obj).__name__}'s Taichi SDF for the WGSL renderer: "
                     f"{'x'.join(map(str, g.grid.shape))} samples, cell {1.0 / min(g.gscale):.3g} "
                     f"({time.perf_counter() - t:.1f}s)")
        swap[id(nd)] = g
    return _replace(tree, swap)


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
    b = analysis.bounds(wgsl_tree(obj))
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
