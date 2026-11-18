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
import numpy as np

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


#: PointClouds with at least this many slots get a spatial hash in WGSL.
_HASH_FROM = 4096


def _quat_y_to(d):
    """Unit quaternion (x, y, z, w) rotating +Y onto the direction ``d``."""
    d = np.asarray(d, dtype=float)
    d = d / np.linalg.norm(d)
    if d[1] < -1.0 + 1e-9:
        return (1.0, 0.0, 0.0, 0.0)  # a half turn about X
    q = np.array([d[2] * 1.0 - 0.0, 0.0, -d[0], 1.0 + d[1]])  # (y x d, 1 + y . d)
    return tuple(float(v) for v in q / np.linalg.norm(q))


def _quat_from_axes(r, u, nrm):
    """Unit quaternion (x, y, z, w) of the rotation whose columns are r, u, n."""
    m = np.column_stack([r, u, nrm]).astype(float)
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0.0:
        s = 2.0 * np.sqrt(tr + 1.0)
        q = [(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, 0.25 * s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2.0 * np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
        q = [0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s, (m[2, 1] - m[1, 2]) / s]
    elif m[1, 1] > m[2, 2]:
        s = 2.0 * np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
        q = [(m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s, (m[0, 2] - m[2, 0]) / s]
    else:
        s = 2.0 * np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
        q = [(m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s, (m[1, 0] - m[0, 1]) / s]
    q = np.array(q)
    return tuple(float(v) for v in q / np.linalg.norm(q))


def _reference(obj):
    """IR for a References subclass (visual guides in the world frame), or None."""
    from ..references import Gizmo, RefImage, RefLine, RefPlane
    cls = type(obj)
    v3 = lambda v: _vec(v, 3)
    if cls.SDF is RefPlane.SDF:
        plane = n.Slab(float(obj.thickness)).at(v3(obj.center), _quat_y_to(v3(obj.normal)))
        if not obj.has_clip:
            return plane
        c = obj.clip_center if obj.has_clip_center else obj.center
        half = tuple(0.5 * float(x) for x in v3(obj.clip_size))
        return n.Intersect(plane, n.Box(half).at(v3(c)), 0.0)
    if cls.SDF is RefLine.SDF:
        a, b = np.asarray(v3(obj.start)), np.asarray(v3(obj.end))
        length = float(np.linalg.norm(b - a))
        t = float(obj.thickness)
        if length < 1e-9:
            return n.Sphere(t).at(tuple(a))  # the library's segment degenerates to a point
        return n.RoundCone(t, t, length).at(tuple(0.5 * (a + b)), _quat_y_to(b - a))
    if cls.SDF is Gizmo.SDF:
        return n.GizmoAxes(float(obj.size), float(obj.thickness)).at(v3(obj.center))
    if cls.SDF is RefImage.SDF:
        half = (0.5 * float(obj.width), 0.5 * float(obj.height), float(obj.thickness))
        return n.Box(half).at(v3(obj.center), _quat_from_axes(v3(obj.basis_r), v3(obj.basis_u), v3(obj.basis_n)))
    return None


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


def _grid_node(obj, mode):
    """A GridSDF for a grid-backed primitive (its baked field and placement), in the object's own frame."""
    from .grids import Grid
    field = obj.mesh_sdf_grid if hasattr(obj, "mesh_sdf_grid") else obj.sdf_field
    if mode == 1 and not getattr(obj, "num_planes", 0):
        return None  # degenerate: no hull
    grid = getattr(obj, "_ir_grid", None)
    if grid is None or grid.field is not field:
        planes = None
        if mode == 1:
            try:  # reading a field is Python-scope only; see prepare()
                planes = np.concatenate([obj.plane_normals.to_numpy(), obj.plane_dists.to_numpy()[:, None]], axis=1)
            except AssertionError:
                return None
        grid = obj._ir_grid = Grid(field=field, planes=planes,
                                   plane_fields=(obj.plane_normals, obj.plane_dists) if mode == 1 else None)  # one Grid per baked field: a stable structure
    if not (grid.shape[0] == grid.shape[1] == grid.shape[2]):
        return None
    if hasattr(obj, "mesh_sdf_grid"):  # MeshObject: vertex samples, a padding_min margin
        gmin, gmax = _vec(obj.bounds_min, 3), _vec(obj.bounds_max, 3)
        scale = tuple((grid.shape[0] - 1) / float(s) for s in _vec(obj.grid_size, 3))
        return n.GridSDF(gmin, scale, gmax, grid, 2, float(obj.padding_min))
    gmin, gmax, inv = (_vec(v, 3) for v in (obj.grid_min, obj.grid_max, obj.inv_grid_size))
    scale = inv if mode == 2 else tuple(i * grid.shape[0] for i in inv)
    return n.GridSDF(gmin, scale, gmax, grid, mode, float(getattr(obj, "grid_margin", 1.0)))  # RevolutionSolid pads its own grid


def prepare(obj):
    """Read a grid-backed or section object's baked data now, in Python scope.
    Its IR tree is built while a kernel is traced, where Taichi fields can't be
    read; this caches what that build needs."""
    from ..evolving_section import EvolvingSection, SectionStrip
    if isinstance(obj, (EvolvingSection, SectionStrip)):
        from .sections import spec_for
        try:
            spec_for(obj)  # reads the section's tables into the cached spec
        except (TypeError, ValueError, AttributeError):
            pass
    if (hasattr(obj, "sdf_field") or hasattr(obj, "mesh_sdf_grid")) and not hasattr(obj, "_ir_grid"):
        from ..primitives import Polyhedron
        try:
            _grid_node(obj, 1 if isinstance(obj, Polyhedron) else 0)
        except (TypeError, ValueError, AttributeError):
            pass


def _curvilinear(obj, cls):
    """CircularGyroid / SphericalGyroid / BlendedGyroid -> CurvilinearGyroid, or None."""
    from .. import infills as I
    if cls.SDF is not I._CurvilinearGyroid.SDF or float(cls._trust) != n.CurvilinearGyroid.TRUST:
        return None
    f = float
    if cls._field is I.CircularGyroid._field:
        w, mask, m_phi = (0.0, 1.0, 0.0), 2, 0.0
    elif cls._field is I.SphericalGyroid._field:
        w, mask, m_phi = (0.0, 0.0, 1.0), 4, f(obj.m_phi)
    elif cls._field is I.BlendedGyroid._field:
        w = (f(obj.w_planar), f(obj.w_cyl), f(obj.w_sph))
        mask = (1 if w[0] > 0 else 0) | (2 if w[1] > 0 else 0) | (4 if w[2] > 0 else 0)
        m_phi = f(obj.m_phi)
    else:
        return None
    return n.CurvilinearGyroid(f(obj.period), f(obj.thickness), f(obj.n_theta), m_phi, f(obj.axis_floor),
                               *w, mask=mask, sheet=obj.lattice_type != 0, invert=bool(obj.invert))


def _known(obj):
    from ..infills import (Gyroid, GridLattice, GyroidShell, Lattice,
                           _CurvilinearGyroid)
    from ..evolving_section import EvolvingSection, SectionStrip
    from ..fluid_system import FluidSystem
    from ..fractal_manifold import FractalManifold
    from ..mesh_object import MeshObject
    from ..point_cloud import PointCloud
    from ..primitives import (Box, LineSegments, Polyhedron, RevolutionSolid, Sphere,
                              Spline)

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
    stock_coords = (getattr(cls, "apply_coords", None) is Lattice.apply_coords
                    and getattr(cls, "_coord_safety_factor", None) is Lattice._coord_safety_factor
                    and getattr(obj, "coord_type", None) in (0, 1, 2))
    coords = int(getattr(obj, "coord_type", 0))
    # set_field_driven adds 10 to lattice_type, set_field_type_driven 20: the
    # renderer strips the code and lets the scene's field drive the thickness or
    # the skeletal/sheet blend (FieldThickness / FieldBlend; no field until the
    # scene supplies one: ir.scene_field.with_field).
    code = float(getattr(obj, "lattice_type", 0))
    drive = 2 if code >= 19.5 else 1 if code >= 9.5 else 0
    base_type = code - 10.0 * drive
    if cls.SDF is Lattice.SDF and stock_coords:
        for base, node in _tpms_classes().items():
            if cls._level_set is base._level_set and cls._norm_const == base._norm_const:
                lattice = lambda sheet: node(float(obj.period), float(obj.thickness),
                                             sheet=sheet, invert=bool(obj.invert), coords=coords)
                where = (_vec(obj.center, 3), _vec(obj.orientation, 4))
                if drive == 2:
                    return n.FieldBlend(lattice(False), lattice(True), *where, base=int(base_type > 0.5))
                if drive == 1:
                    return n.FieldThickness(lattice(base_type > 0.5), *where)
                # Lattice.SDF thresholds |val| when lattice_type == 0 and val otherwise.
                return placed(lattice(obj.lattice_type != 0))
    if cls.SDF is GyroidShell.SDF and stock_coords and cls._level_set is Gyroid._level_set \
            and cls._norm_const == Gyroid._norm_const:
        # (the renderer packs the shell's and the grid lattice's params.z without the
        # field codes, so a field never drives them)
        return placed(n.GyroidShell(float(obj.period), float(obj.thickness), coords=coords))
    if cls.SDF is GridLattice.SDF and stock_coords:
        return placed(n.GridLattice(float(obj.period), float(obj.thickness), int(obj.grid_type_id), coords))
    if cls.SDF is Polyhedron.SDF:
        node = _grid_node(obj, 1)
        return None if node is None else placed(node)
    if cls.SDF is RevolutionSolid.SDF:
        return placed(_grid_node(obj, 2))
    if cls.SDF is Spline.SDF or cls.SDF is LineSegments.SDF:  # a Sweep samples as a Spline; world frame
        return _grid_node(obj, 0)
    if cls.SDF is FractalManifold.SDF:
        t = lambda v: tuple(float(x) for x in v)
        return placed(n.FractalTree(
            int(obj.levels), bool(obj.mirror), float(obj.root_y), float(obj.end_y), float(obj.leaf_y),
            float(obj.stem_r), float(obj.tube_r), float(obj.stem_len), float(obj.blend),
            tuple(t(s) for s in obj.steps), t(obj.radii), (t(obj.bounds_min), t(obj.bounds_max))))
    ref = _reference(obj)
    if ref is not None:
        return ref
    if cls.SDF is PointCloud.SDF:  # points are stored in the world frame
        from .grids import Cloud
        cloud = getattr(obj, "_ir_cloud", None)
        if cloud is None:
            cloud = obj._ir_cloud = Cloud(obj.points, obj.current_count, obj.max_points)
        r = float(obj.radius)
        if obj.max_points < _HASH_FROM:
            return n.PointSet(r, cloud)
        # The WGSL backend bins big clouds: cutoff = r + k ln(N / eps), eps = 1e-3,
        # which bounds the field's error near the surface by k eps (nodes.PointSet).
        cutoff = r + 0.5 * r * float(np.log(obj.max_points / 1e-3))
        return n.PointSet(r, cloud, 32, cutoff)
    if cls.SDF is FluidSystem.SDF:  # particles are stored in the world frame
        from .grids import Particles
        particles = getattr(obj, "_ir_particles", None)
        if particles is None:
            particles = obj._ir_particles = Particles(obj)
        return n.FluidSet(float(obj.radius), particles)
    if cls.SDF is SectionStrip.SDF:
        from .sections import spec_for
        spec = spec_for(obj)
        if spec is not None:
            return n.SectionSolid(spec).at(_vec(obj.center, 3))
    if cls.SDF is EvolvingSection.SDF:
        from .sections import spec_for
        spec = spec_for(obj)
        if spec is not None:
            return placed(n.SectionSolid(spec))
    if cls.SDF is MeshObject.SDF:  # world frame
        return _grid_node(obj, 2)
    if issubclass(cls, _CurvilinearGyroid):
        node = _curvilinear(obj, cls)
        if node is not None:
            return placed(node)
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
    custom = getattr(obj, "custom_ir", None)
    if custom is not None:   # a CustomSDF: its own WGSL + NumPy formula, in the local frame
        return custom().at(_vec(obj.center, 3), _vec(obj.orientation, 4))
    cls = type(obj)
    try:
        bounds = native_bounds(obj)
    except (TypeError, ValueError, AttributeError):
        bounds = None
    return n.Native(cls.SDF.__get__(obj, cls), bounds)
