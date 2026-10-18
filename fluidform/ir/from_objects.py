"""IR for an existing GeometryObject's base shape.

:func:`primitive` describes an object *before* any operator: an IR node
when the IR knows its class's formula, else a :class:`~.nodes.Native`
wrapping the class's own ``@ti.func SDF``, which computes exactly what
the closures called. Operators (``union``, ``apply_twist``, ...) are
layered on top by ``GeometryObject.to_ir``.

A class is only described by an IR node when its SDF *is* the stock one
(``cls.SDF is Box.SDF``, ...) and so are the helpers that SDF calls: a
subclass overriding any of them gets ``Native``, never a wrong formula.
"""
from . import nodes as n


def _vec(v, size):
    t = tuple(float(x) for x in v)
    if len(t) != size:
        raise ValueError(f"expected {size} components, got {len(t)}")
    return t


def _stock_transform(cls):
    """True if to_local and the quaternion helpers it calls are unmodified."""
    from ..geometry_object import GeometryObject as G
    return (cls.to_local is G.to_local and cls.rotate_vector is G.rotate_vector
            and cls.quat_inv is G.quat_inv)


def _known(obj):
    from ..infills import Gyroid, Lattice
    from ..primitives import Box, Sphere

    cls = type(obj)
    if cls.SDF is Sphere.SDF:  # (p - center).norm() - radius: no rotation
        return n.Sphere(float(obj.radius)).at(_vec(obj.center, 3))
    if not _stock_transform(cls):
        return None
    if cls.SDF is Box.SDF:
        return n.Box(_vec(obj.bounds, 3)).at(_vec(obj.center, 3), _vec(obj.orientation, 4))
    if (cls.SDF is Lattice.SDF and cls._level_set is Gyroid._level_set
            and cls.apply_coords is Lattice.apply_coords
            and cls._coord_safety_factor is Lattice._coord_safety_factor
            and cls._norm_const == 0.5 and obj.coord_type == 0):
        # Lattice.SDF thresholds |val| when lattice_type == 0 and val
        # otherwise (sheet, and the field-driven +10/+20 codes alike).
        return n.Gyroid(float(obj.period), float(obj.thickness),
                        sheet=obj.lattice_type != 0, invert=bool(obj.invert)
                        ).at(_vec(obj.center, 3), _vec(obj.orientation, 4))
    return None


def native_bounds(obj):
    """World AABB of obj's class SDF from ``aabb_hint`` (local frame, placed
    by center/orientation as SceneRenderer._build_bvh does), or None."""
    from . import analysis
    hint = obj.aabb_hint()
    if hint is None or not hasattr(obj, "center"):
        return None
    q = _vec(getattr(obj, "orientation", n.IDENTITY_QUAT), 4)
    box = n.Box(tuple((hi - lo) / 2 for lo, hi in zip(*hint)))
    mid = tuple((lo + hi) / 2 for lo, hi in zip(*hint))
    # The hint box's centre is mid in the local frame: place it like a child.
    placed = n.Transform(n.Transform(box, mid), _vec(obj.center, 3), q)
    return analysis.bounds(placed)


def primitive(obj) -> n.Node:
    """IR for obj's class-level SDF, ignoring any operators applied to it."""
    try:
        node = _known(obj)
    except (TypeError, ValueError, AttributeError):
        node = None  # unusual attribute types: the class SDF still works
    if node is not None:
        return node
    cls = type(obj)
    try:
        bounds = native_bounds(obj)
    except (TypeError, ValueError, AttributeError):
        bounds = None
    return n.Native(cls.SDF.__get__(obj, cls), bounds)
