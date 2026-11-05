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


def _builders():
    """class -> (obj -> IR node in the local frame), for the classes whose
    SDF the IR describes. Built on first use: it imports the whole library."""
    global _BUILDERS
    if _BUILDERS is None:
        from .. import primitives as P
        f = float
        _BUILDERS = {
            P.Torus: lambda o: n.Torus(f(o.tx), f(o.ty)),
            P.Cylinder: lambda o: n.Cylinder(f(o.radius), f(o.height)),
            P.Pipe: lambda o: n.Pipe(f(o.height), f(o.radius), f(o.thickness)),
            P.RoundedBox: lambda o: n.RoundedBox(_vec(o.bounds, 3), f(o.radius)),
            P.Ellipsoid: lambda o: n.Ellipsoid(_vec(o.radii, 3)),
            P.RoundedCylinder: lambda o: n.RoundedCylinder(f(o.radius), f(o.rounding), f(o.height)),
            P.Link: lambda o: n.Link(f(o.length), f(o.ring_r), f(o.tube_r)),
            P.RoundCone: lambda o: n.RoundCone(f(o.r1), f(o.r2), f(o.height)),
            P.Cone: lambda o: n.Cone(f(o.r1), f(o.r2), f(o.h)),
            P.Pyramid: lambda o: n.Pyramid(f(o.h), f(o.base)),
            P.HexPrism: lambda o: n.HexPrism(f(o.radius), f(o.height)),
            P.Octahedron: lambda o: n.Octahedron(f(o.size)),
            P.TriangularPrism: lambda o: n.TriangularPrism(f(o.base_radius), f(o.height)),
            P.CutSphere: lambda o: n.CutSphere(f(o.radius), f(o.cut_height)),
            P.CutHollowSphere: lambda o: n.CutHollowSphere(f(o.radius), f(o.cut_height), f(o.thickness)),
            P.SolidAngle: lambda o: n.SolidAngle(f(o.radius), f(o.half_angle)),
            P.DeathStar: lambda o: n.DeathStar(f(o.ra), f(o.rb), f(o.d)),
            P.Vesica: lambda o: n.Vesica(f(o.r), f(o.d)),
            P.Helix: lambda o: n.Helix(f(o.radius), f(o.height), f(o.pitch), f(o.thickness)),
            P.Thread: lambda o: n.Thread(f(o.major_r), f(o.half_len), f(o.pitch), f(o.taper_r),
                                         f(o.thread_depth), bool(o.external)),
        }
    return _BUILDERS


_BUILDERS = None


def _tpms_classes():
    """infills class -> IR node, for the level-set lattices."""
    from .. import infills as I
    return {I.Gyroid: n.Gyroid, I.SchwarzP: n.SchwarzP, I.SchwarzD: n.SchwarzD,
            I.Lidinoid: n.Lidinoid, I.Neovius: n.Neovius,
            I.FischerKoch: n.FischerKoch, I.SplitP: n.SplitP}


def _known(obj):
    from ..infills import GridLattice, Lattice
    from ..primitives import Box, Sphere

    cls = type(obj)
    if cls.SDF is Sphere.SDF:  # (p - center).norm() - radius: no rotation
        return n.Sphere(float(obj.radius)).at(_vec(obj.center, 3))
    if not _stock_transform(cls):
        return None
    placed = lambda node: node.at(_vec(obj.center, 3), _vec(obj.orientation, 4))
    if cls.SDF is Box.SDF:
        return placed(n.Box(_vec(obj.bounds, 3)))
    for base, make in _builders().items():
        if cls.SDF is base.SDF:
            return placed(make(obj))
    stock_coords = (cls.apply_coords is Lattice.apply_coords
                    and cls._coord_safety_factor is Lattice._coord_safety_factor
                    and getattr(obj, "coord_type", None) == 0)
    if cls.SDF is Lattice.SDF and stock_coords:
        for base, node in _tpms_classes().items():
            if cls._level_set is base._level_set and cls._norm_const == base._norm_const:
                # Lattice.SDF thresholds |val| when lattice_type == 0 and val
                # otherwise (sheet, and the field-driven +10/+20 codes alike).
                return placed(node(float(obj.period), float(obj.thickness),
                                   sheet=obj.lattice_type != 0, invert=bool(obj.invert)))
    if cls.SDF is GridLattice.SDF and stock_coords:
        return placed(n.GridLattice(float(obj.period), float(obj.thickness), int(obj.grid_type_id)))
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
