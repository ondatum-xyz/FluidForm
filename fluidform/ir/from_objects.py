"""IR for an existing GeometryObject's base shape.

:func:`primitive` describes an object *before* any operator: an IR node
when the IR knows its class's formula. Operators (``union``,
``apply_twist``, ...) are layered on top by ``GeometryObject.to_ir``.

A class is described by the formula of the nearest library class in its
MRO (:func:`library_class`); a user subclass that defines a Taichi SDF or
one of the helpers the library's formulas used to call (``_HOOKS``) has a
formula of its own FluidForm can't run, which raises :class:`DirectSDFError`
(pointing at ``CustomSDF``), never a wrong one.
"""
import numpy as np

from . import nodes as n


def _vec(v, size):
    t = tuple(float(x) for x in v)
    if len(t) != size:
        raise ValueError(f"expected {size} components, got {len(t)}")
    return t


#: Names a user subclass may not define: an SDF of its own, or (as a Taichi
#: function, recognised without importing Taichi) a helper the stock formulas
#: were once built from.
_HOOKS = ("SDF", "to_local", "rotate_vector", "quat_inv", "_level_set", "_norm_const",
          "apply_coords", "_coord_safety_factor", "_field", "_trust")


# Library base classes with no formula of their own: a user subclass that
# adds none gets the direct_sdf guidance, not "degenerate input".
_ABSTRACT = frozenset({"GeometryObject", "Primitives", "Lattice"})


class _NotLoaded:
    """Stands in for a class whose module isn't imported: no object is one."""


def _loaded(module, *names):
    """Classes from ``fluidform.<module>`` if it is already imported, else
    ``_NotLoaded`` (an object of the class implies its module is loaded).
    Keeps a plain scene from paying for trimesh (mesh_object, ~1.3 s) and the
    section tables (evolving_section, ~0.5 s) the first time it builds IR."""
    import sys
    mod = sys.modules.get("fluidform." + module)
    out = tuple(getattr(mod, nm) if mod is not None else _NotLoaded for nm in names)
    return out if len(out) > 1 else out[0]


def _is_library(c) -> bool:
    return c.__module__.startswith("fluidform.")


def _overrides_formula(c) -> bool:
    """Whether class ``c`` itself gives a formula: an ``SDF`` of any kind, or
    one of the other ``_HOOKS`` as a ``@ti.func`` (a plain Python method that
    happens to share a hook's name is left alone)."""
    v = vars(c)
    if "SDF" in v:
        return True
    return any(getattr(v.get(h), "_is_taichi_function", False) for h in _HOOKS[1:])


def library_class(cls):
    """The nearest fluidform class in ``cls``'s MRO, or None when a user
    class before it overrides the formula (:func:`_overrides_formula`)."""
    for c in cls.__mro__:
        if _is_library(c):
            return c
        if _overrides_formula(c):
            return None
    return None


def _formula(lib, table):
    """The first class of ``lib``'s MRO that is a key of ``table``, or None."""
    return next((c for c in lib.__mro__ if c in table), None)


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
    cls = _formula(library_class(type(obj)) or object, (RefPlane, RefLine, Gizmo, RefImage))
    v3 = lambda v: _vec(v, 3)
    if cls is RefPlane:
        plane = n.Slab(float(obj.thickness)).at(v3(obj.center), _quat_y_to(v3(obj.normal)))
        if not obj.has_clip:
            return plane
        c = obj.clip_center if obj.has_clip_center else obj.center
        half = tuple(0.5 * float(x) for x in v3(obj.clip_size))
        return n.Intersect(plane, n.Box(half).at(v3(c)), 0.0)
    if cls is RefLine:
        a, b = np.asarray(v3(obj.start)), np.asarray(v3(obj.end))
        length = float(np.linalg.norm(b - a))
        t = float(obj.thickness)
        if length < 1e-9:
            return n.Sphere(t).at(tuple(a))  # the library's segment degenerates to a point
        return n.RoundCone(t, t, length).at(tuple(0.5 * (a + b)), _quat_y_to(b - a))
    if cls is Gizmo:
        return n.GizmoAxes(float(obj.size), float(obj.thickness)).at(v3(obj.center))
    if cls is RefImage:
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
            planes = np.concatenate([np.asarray(obj.plane_normals, np.float64).reshape(-1, 3),
                                     np.asarray(obj.plane_dists, np.float64).reshape(-1, 1)], axis=1)
        grid = obj._ir_grid = Grid(field=field, planes=planes)  # one Grid per baked field: a stable structure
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
    """Build and cache a grid-backed or section object's IR data (its Grid, its
    SectionSpec) ahead of the first ``to_ir()``."""
    EvolvingSection, SectionStrip = _loaded("evolving_section", "EvolvingSection", "SectionStrip")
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
    f = float
    if cls is I.CircularGyroid:
        w, mask, m_phi = (0.0, 1.0, 0.0), 2, 0.0
    elif cls is I.SphericalGyroid:
        w, mask, m_phi = (0.0, 0.0, 1.0), 4, f(obj.m_phi)
    elif cls is I.BlendedGyroid:
        w = (f(obj.w_planar), f(obj.w_cyl), f(obj.w_sph))
        mask = (1 if w[0] > 0 else 0) | (2 if w[1] > 0 else 0) | (4 if w[2] > 0 else 0)
        m_phi = f(obj.m_phi)
    else:
        return None
    return n.CurvilinearGyroid(f(obj.period), f(obj.thickness), f(obj.n_theta), m_phi, f(obj.axis_floor),
                               *w, mask=mask, sheet=obj.lattice_type != 0, invert=bool(obj.invert))


def _known(obj):
    from .. import infills as I
    from ..fractal_manifold import FractalManifold
    EvolvingSection, SectionStrip = _loaded("evolving_section", "EvolvingSection", "SectionStrip")
    MeshObject = _loaded("mesh_object", "MeshObject")
    # (these two still store their state in Taichi fields: only an object of one
    # implies Taichi is there)
    FluidSystem = _loaded("fluid_system", "FluidSystem")
    PointCloud = _loaded("point_cloud", "PointCloud")
    from ..primitives import (Box, LineSegments, Polyhedron, RevolutionSolid, Sphere,
                              Spline)

    lib = library_class(type(obj))
    if lib is None:
        return None
    if _formula(lib, (Sphere,)) is Sphere:  # (p - center).norm() - radius: no rotation
        return n.Sphere(float(obj.radius)).at(_vec(obj.center, 3))
    placed = lambda node: node.at(_vec(obj.center, 3), _vec(obj.orientation, 4))
    builders = _builders()
    base = _formula(lib, {Box: None, **builders})
    if base is Box:
        return placed(n.Box(_vec(obj.bounds, 3)))
    if base is not None:
        return placed(builders[base](obj))
    coords = int(getattr(obj, "coord_type", 0))
    stock_coords = coords in (0, 1, 2) and getattr(obj, "coord_type", None) is not None
    # set_field_driven adds 10 to lattice_type, set_field_type_driven 20: the
    # renderer strips the code and lets the scene's field drive the thickness or
    # the skeletal/sheet blend (FieldThickness / FieldBlend; no field until the
    # scene supplies one: ir.scene_field.with_field).
    code = float(getattr(obj, "lattice_type", 0))
    drive = 2 if code >= 19.5 else 1 if code >= 9.5 else 0
    base_type = code - 10.0 * drive
    tpms = _tpms_classes()
    lattice = _formula(lib, {I.GyroidShell: None, I.GridLattice: None, I._CurvilinearGyroid: None, **tpms})
    if lattice is I.GyroidShell and stock_coords:
        # (the renderer packs the shell's and the grid lattice's params.z without the
        # field codes, so a field never drives them)
        return placed(n.GyroidShell(float(obj.period), float(obj.thickness), coords=coords))
    if lattice is I.GridLattice and stock_coords:
        return placed(n.GridLattice(float(obj.period), float(obj.thickness), int(obj.grid_type_id), coords))
    if lattice is I._CurvilinearGyroid:
        node = _curvilinear(obj, lib)
        return None if node is None else placed(node)
    if lattice in tpms and stock_coords:
        node = tpms[lattice]
        make = lambda sheet: node(float(obj.period), float(obj.thickness),
                                  sheet=sheet, invert=bool(obj.invert), coords=coords)
        where = (_vec(obj.center, 3), _vec(obj.orientation, 4))
        if drive == 2:
            return n.FieldBlend(make(False), make(True), *where, base=int(base_type > 0.5))
        if drive == 1:
            return n.FieldThickness(make(base_type > 0.5), *where)
        # skeletal (|val| - t) when lattice_type == 0, sheet otherwise
        return placed(make(obj.lattice_type != 0))
    field_backed = _formula(lib, (Polyhedron, RevolutionSolid, Spline, LineSegments, FractalManifold,
                                  PointCloud, FluidSystem, SectionStrip, EvolvingSection, MeshObject))
    if field_backed is Polyhedron:
        node = _grid_node(obj, 1)
        return None if node is None else placed(node)
    if field_backed is RevolutionSolid:
        return placed(_grid_node(obj, 2))
    if field_backed in (Spline, LineSegments):  # a Sweep samples as a Spline; world frame
        return _grid_node(obj, 0)
    if field_backed is FractalManifold:
        t = lambda v: tuple(float(x) for x in v)
        return placed(n.FractalTree(
            int(obj.levels), bool(obj.mirror), float(obj.root_y), float(obj.end_y), float(obj.leaf_y),
            float(obj.stem_r), float(obj.tube_r), float(obj.stem_len), float(obj.blend),
            tuple(t(s) for s in obj.steps), t(obj.radii), (t(obj.bounds_min), t(obj.bounds_max))))
    ref = _reference(obj)
    if ref is not None:
        return ref
    if field_backed is PointCloud:  # points are stored in the world frame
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
    if field_backed is FluidSystem:  # particles are stored in the world frame
        from .grids import Particles
        particles = getattr(obj, "_ir_particles", None)
        if particles is None:
            particles = obj._ir_particles = Particles(obj)
        return n.FluidSet(float(obj.radius), particles)
    if field_backed in (SectionStrip, EvolvingSection):
        from .sections import spec_for
        spec = spec_for(obj)
        if spec is None:
            raise direct_sdf_error(obj, f"uses a section generator FluidForm can't evaluate "
                                        f"({type(obj.section).__name__})")
        node = n.SectionSolid(spec)
        return node.at(_vec(obj.center, 3)) if field_backed is SectionStrip else placed(node)
    if field_backed is MeshObject:  # world frame
        return _grid_node(obj, 2)
    return None


DIRECT_SDF_HELP = (
    "FluidForm no longer evaluates Taichi SDFs (a `direct_sdf` class, or an `.SDF` "
    "function of your own). Write the shape as a fluidform.CustomSDF (its formula as WGSL "
    "text plus a NumPy function) or compose it from library shapes; "
    "Docs/DIRECT_SDF_TO_IR.md shows how.")


class DirectSDFError(TypeError):
    """A shape FluidForm can't evaluate: only a Taichi function of the user's
    own describes it (see DIRECT_SDF_HELP). A TypeError, so code catching
    that still works; Scene re-raises only this one."""


def direct_sdf_error(obj, what=None) -> DirectSDFError:
    """The error for a shape only a Taichi function describes (see DIRECT_SDF_HELP)."""
    name = obj.__name__ if isinstance(obj, type) else type(obj).__name__
    return DirectSDFError(f"{name} {what or 'defines its own Taichi SDF'}. {DIRECT_SDF_HELP}")


def primitive(obj) -> n.Node:
    """IR for obj's class-level SDF, ignoring any operators applied to it.
    Raises TypeError for a class whose SDF the IR doesn't describe (a user
    ``direct_sdf`` class: see :func:`direct_sdf_error`)."""
    custom = getattr(obj, "custom_ir", None)
    if custom is not None:   # a CustomSDF: its own WGSL + NumPy formula, in the local frame
        return custom().at(_vec(obj.center, 3), _vec(obj.orientation, 4))
    lib = library_class(type(obj))
    if lib is None:   # a user class overrides the formula
        raise direct_sdf_error(obj)
    node = _known(obj)
    if node is None:
        if lib.__name__ in _ABSTRACT:   # a user shape with no formula FluidForm knows
            raise direct_sdf_error(obj, "has no formula FluidForm can evaluate")
        raise ValueError(f"this {type(obj).__name__} has no IR form (degenerate input?)")
    return node
