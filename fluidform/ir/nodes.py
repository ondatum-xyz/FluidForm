"""SDF IR node types.

A shape is a tree of immutable nodes. Each node has three kinds of field:

- ``CHILDREN``: sub-shapes (other nodes), or a field holding a tuple of them.
- ``STATIC``: values that change the generated code (an axis, a mode
  flag). Changing one is a different *structure* and needs a new compile.
- ``PARAMS``: numbers the generated code reads from a parameter buffer at
  run time (a radius, a blend radius, a transform). Changing one never
  recompiles.

A field in none of the three (``Custom.bounds``) is metadata for the
analyses: it never reaches generated code.

``structural_key(node)`` hashes only the node types and STATIC values, so
two shapes that differ only in PARAMS share one compiled program.
``param_values(node)`` flattens the PARAMS in the same order every backend
uses to assign buffer slots: a node's own params, then each child's, in
pre-order.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
from typing import ClassVar, Iterator

IDENTITY_QUAT = (0.0, 0.0, 0.0, 1.0)


def _vec(v, n, name):
    t = tuple(float(x) for x in v)
    if len(t) != n:
        raise ValueError(f"{name} needs {n} components, got {len(t)}")
    return t


@dataclass(frozen=True)
class Node:
    """Base class. Subclasses list their fields in the three ClassVars."""
    CHILDREN: ClassVar[tuple[str, ...]] = ()
    STATIC: ClassVar[tuple[str, ...]] = ()
    # (name, number of floats). Size 1 is stored as a float, >1 as a tuple.
    PARAMS: ClassVar[tuple[tuple[str, int], ...]] = ()

    def __post_init__(self):
        for name, size in self.PARAMS:
            v = getattr(self, name)
            object.__setattr__(self, name, float(v) if size == 1 else _vec(v, size, name))
        for name in self.CHILDREN:
            v = getattr(self, name)
            if not (isinstance(v, Node) or (isinstance(v, tuple) and all(isinstance(c, Node) for c in v))):
                raise TypeError(f"{type(self).__name__}.{name} must be a Node or a tuple of Nodes")

    def children(self) -> tuple[Node, ...]:
        out = []
        for name in self.CHILDREN:
            v = getattr(self, name)
            out.extend(v if isinstance(v, tuple) else (v,))
        return tuple(out)

    @property
    def n_params(self) -> int:
        return sum(size for _, size in self.PARAMS)

    # --- Builders, so trees read like the existing GeometryObject API ---
    def at(self, center, quat=IDENTITY_QUAT) -> Transform:
        return Transform(self, center, quat)

    def twist(self, k, axis=1, pivot=(0.0, 0.0, 0.0)) -> Twist:
        return Twist(self, k, pivot, axis)

    def shear(self, k, pivot=(0.0, 0.0, 0.0)) -> Shear:
        return Shear(self, k, pivot)

    def shell(self, half=0.0) -> Shell:
        return Shell(self, half)

    def union(self, other, k=0.0) -> Union:
        return Union(self, other, k)

    def subtract(self, other, k=0.0) -> Subtract:
        return Subtract(self, other, k)

    def intersect(self, other, k=0.0) -> Intersect:
        return Intersect(self, other, k)

    def __repr__(self):
        args = [repr(getattr(self, f.name)) for f in fields(self)]
        return f"{type(self).__name__}({', '.join(args)})"


# --- Primitives (local frame, centred on the origin) ---

@dataclass(frozen=True, repr=False)
class Sphere(Node):
    radius: float
    PARAMS = (("radius", 1),)


@dataclass(frozen=True, repr=False)
class Box(Node):
    half: tuple  # half-extents, like Box(bounds=...)
    PARAMS = (("half", 3),)


@dataclass(frozen=True, repr=False)
class _Tpms(Node):
    """A triply periodic level-set lattice (``infills.Lattice``):
    ``NORM * (|val| - thickness) / freq`` (skeletal) or ``NORM * (val -
    thickness) / freq`` (``sheet``), with ``val`` the subclass's level set at
    ``p * freq``, negated when ``invert``. ``GRAD`` is the largest |grad| of
    the unit-frequency level set, so the SDF's Lipschitz constant is
    ``NORM * GRAD`` whatever the period."""
    period: float
    thickness: float
    sheet: bool = False
    invert: bool = False
    coords: int = 0  # 0 Cartesian, 1 cylindrical (r, theta, y), 2 polar (r, theta, phi)
    STATIC = ("sheet", "invert", "coords")
    PARAMS = (("period", 1), ("thickness", 1))
    NORM: ClassVar[float] = 0.5
    GRAD: ClassVar[float] = 1.7320508075688772


class Gyroid(_Tpms):
    """Cartesian gyroid, as ``infills.Gyroid`` (``sheet`` = lattice_type 'sheet')."""


class GyroidShell(_Tpms):
    """``infills.GyroidShell``: the gyroid's two-sided shell,
    ``NORM * (|val| - thickness / 2) / freq`` (``sheet`` and ``invert`` are
    unused)."""


class SchwarzP(_Tpms):
    """``infills.SchwarzP``: cos x + cos y + cos z."""


class SchwarzD(_Tpms):
    """``infills.SchwarzD``."""


class Lidinoid(_Tpms):
    """``infills.Lidinoid`` (NORM 0.41; NORM * GRAD = 0.99). Its level set is
    steeper than the Gyroid's: the shared 0.5 gave L = 1.21 and sphere tracing
    stepped through thin walls (#186)."""
    NORM: ClassVar[float] = 0.41
    GRAD: ClassVar[float] = 2.42


class Neovius(_Tpms):
    """``infills.Neovius`` (NORM 0.14; NORM * GRAD = 0.98). |grad| reaches 7
    (at x = pi/2, y = z = 0): the old 0.25 gave L = 1.75 and sphere tracing
    stepped through thin walls (#186)."""
    NORM: ClassVar[float] = 0.14
    GRAD: ClassVar[float] = 7.0


class FischerKoch(_Tpms):
    """``infills.FischerKoch`` (NORM 0.4)."""
    NORM: ClassVar[float] = 0.4
    GRAD: ClassVar[float] = 2.45


class SplitP(_Tpms):
    """``infills.SplitP`` (NORM 0.25)."""
    NORM: ClassVar[float] = 0.25
    GRAD: ClassVar[float] = 3.62


@dataclass(frozen=True, repr=False)
class GridLattice(Node):
    """``infills.GridLattice``: struts of radius ``thickness`` along the
    cell axes (``kind`` 0, orthogonal), the cell diagonals (1) or both (2)."""
    period: float
    thickness: float
    kind: int = 0
    coords: int = 0
    STATIC = ("kind", "coords")
    PARAMS = (("period", 1), ("thickness", 1))

    def __post_init__(self):
        super().__post_init__()
        if self.kind not in (0, 1, 2):
            raise ValueError(f"kind must be 0, 1 or 2, got {self.kind}")


# --- Closed-form primitives (local frame, centred on the origin, as the
# classes in ``fluidform.primitives``; ``Y`` is up unless noted) ---

@dataclass(frozen=True, repr=False)
class Torus(Node):
    """Ring of radius ``major`` in the XZ plane, tube radius ``minor``."""
    major: float
    minor: float
    PARAMS = (("major", 1), ("minor", 1))


@dataclass(frozen=True, repr=False)
class Cylinder(Node):
    radius: float
    height: float  # total
    PARAMS = (("radius", 1), ("height", 1))


@dataclass(frozen=True, repr=False)
class Pipe(Node):
    height: float  # total
    radius: float  # of the wall's midline
    thickness: float
    PARAMS = (("height", 1), ("radius", 1), ("thickness", 1))


@dataclass(frozen=True, repr=False)
class RoundedBox(Node):
    half: tuple  # half-extents including the rounding
    radius: float
    PARAMS = (("half", 3), ("radius", 1))


@dataclass(frozen=True, repr=False)
class Ellipsoid(Node):
    """IQ's approximate SDF: |grad| exceeds 1 on a stretched ellipsoid."""
    radii: tuple
    PARAMS = (("radii", 3),)


@dataclass(frozen=True, repr=False)
class CurvilinearGyroid(Node):
    """``infills.CircularGyroid`` / ``SphericalGyroid`` / ``BlendedGyroid``: the
    gyroid on cylindrical or spherical coordinates, or a blend of the planar,
    cylindrical and spherical fields. ``mask`` (STATIC) says which fields are
    evaluated (1 planar, 2 cylindrical, 4 spherical); ``w_*`` weight them.
    The distance is ``TRUST * d / max(|grad|, freq / 2)``, a first-order
    estimate."""
    period: float
    thickness: float
    n_theta: float
    m_phi: float
    axis_floor: float
    w_planar: float
    w_cyl: float
    w_sph: float
    mask: int = 2
    sheet: bool = False
    invert: bool = False
    STATIC = ("mask", "sheet", "invert")
    PARAMS = (("period", 1), ("thickness", 1), ("n_theta", 1), ("m_phi", 1), ("axis_floor", 1),
              ("w_planar", 1), ("w_cyl", 1), ("w_sph", 1))
    TRUST: ClassVar[float] = 0.6


@dataclass(frozen=True, repr=False)
class GridSDF(Node):
    """A baked distance grid (``grids.Grid``), as the grid-backed primitives
    (``Polyhedron``, ``Spline``, ``Sweep``, ``LineSegments``,
    ``RevolutionSolid``) sample it. ``gmin``/``gmax`` are the grid's corners
    and ``gscale`` its cells per unit length on each axis. ``mode`` (STATIC):

    - 0: samples at cell centres, trilinear inside the grid less a half-cell
      border; elsewhere the distance to the grid's box plus ``margin``.
    - 1: as 0, but elsewhere the exact planes of a convex polyhedron.
    - 2: samples at vertices, clamped cells inside the box; elsewhere as 0.
    """
    gmin: tuple
    gscale: tuple
    gmax: tuple
    grid: object
    mode: int = 0
    margin: float = 1.0
    STATIC = ("grid", "mode")
    PARAMS = (("gmin", 3), ("gscale", 3), ("gmax", 3), ("margin", 1))


@dataclass(frozen=True, repr=False)
class SectionSolid(Node):
    """An ``EvolvingSection`` in its local frame: the solid where a section
    generator's field lies in a band, clipped to its envelope and ends. All
    of it (generator, band, length, twist) is in ``spec``
    (``sections.SectionSpec``, compared by identity), so it has no PARAMS."""
    spec: object
    STATIC = ("spec",)


@dataclass(frozen=True, repr=False)
class Slab(Node):
    """The infinite sheet ``|y| - half`` (``references.RefPlane``'s plane, in
    its own frame: place it with a ``Transform``). Unbounded."""
    half: float
    PARAMS = (("half", 1),)


@dataclass(frozen=True, repr=False)
class GizmoAxes(Node):
    """``references.Gizmo``: an origin sphere (radius 2 t), three axis lines of
    radius ``thickness`` t and length ``size`` and an arrow head on each (10 t
    tall, 2.5 t wide at the base). The head's distance is to its surface only
    (never negative) and jumps at its base plane, as in the library."""
    size: float
    thickness: float
    PARAMS = (("size", 1), ("thickness", 1))


@dataclass(frozen=True, repr=False)
class PointSet(Node):
    """``point_cloud.PointCloud``: spheres of ``radius`` at a changing list
    of points (``grids.Cloud``, world frame), joined by an exponential smooth
    minimum with ``k = radius / 2``: ``-k log sum exp(-(|p - p_i| - radius) / k)``.
    No point: no surface (the field is +inf).

    ``cells`` > 0 asks the WGSL backend for a spatial hash: the points binned
    into ``cells``^3 cells of at least ``cutoff`` on a side, and each sample
    sums only the 27 cells round it. That drops terms from points over
    ``cutoff`` away (a relative error of ``N exp(-(cutoff - radius) / k)`` in
    the sum, so ``cutoff = radius + k ln(N / eps)`` bounds the field by
    ``k eps`` near the surface); where no point is that close the field is the
    lower bound ``cutoff - radius - k ln N``, floored at ``k``. NumPy always
    sums every point."""
    radius: float
    cloud: object
    cells: int = 0
    cutoff: float = 0.0
    STATIC = ("cloud", "cells", "cutoff")
    PARAMS = (("radius", 1),)


@dataclass(frozen=True, repr=False)
class FluidSet(Node):
    """``fluid_system.FluidSystem``: the metaball field of a fluid's
    particles (``grids.Particles``, world frame). It starts from
    ``min(FLUID_BACKGROUND, margin - radius)``, ``margin`` the distance from
    ``p`` to the boundary of the block of cells it searches (so no particle
    outside the block is nearer), and folds in, one particle at a time,
    ``|p - p_i| - radius`` by the polynomial smooth union of
    ``GeometryObject.smooth_union`` with ``FLUID_K``, over the particles
    binned in the (in-range) 3 x 3 x 3 cells round the cell holding ``p``
    (``floor((p - origin) / spacing)``), the cells in x, y, z order and the
    particles of a cell by index. The fold is order dependent, which the
    library makes repeatable by sorting each cell, and the field is not a
    distance bound: it can exceed the distance to its own surface by at most
    ``FLUID_K``, given ``radius + FLUID_K < spacing``."""
    radius: float
    particles: object
    STATIC = ("particles",)
    PARAMS = (("radius", 1),)


@dataclass(frozen=True, repr=False)
class FieldThickness(Node):
    """A field-driven lattice (``Lattice.set_field_driven``): ``child`` (a level-set lattice, ``GyroidShell`` or
    ``GridLattice`` in its own frame) placed at ``center`` / ``quat``, its
    thickness times ``m = clamp(v, 0.1, 2)`` with ``v = strength`` times the
    scene field's sample (``grids.Volume`` over ``lo..hi``, smoothstep-trilinear,
    zero outside) at this node's own point, unrotated. A lattice's distance
    is linear in its thickness, so that is the child's value less
    ``(m - 1) * NORM * thickness / (freq * safety)`` (half that for the
    shell; ``(m - 1) * thickness`` for the grid lattice). ``field`` None (no
    field, or the scene's influence off): the placed child as it is."""
    child: Node
    center: tuple
    quat: tuple
    lo: tuple = (0.0, 0.0, 0.0)
    hi: tuple = (1.0, 1.0, 1.0)
    strength: float = 1.0
    field: object = None
    CHILDREN = ("child",)
    STATIC = ("field",)
    PARAMS = (("center", 3), ("quat", 4), ("lo", 3), ("hi", 3), ("strength", 1))


@dataclass(frozen=True, repr=False)
class FieldBlend(Node):
    """A field-type-driven level-set lattice (``Lattice.set_field_type_driven``):
    ``mix(skeletal, sheet, clamp(v, 0, 1))``
    (the two children: the same lattice thresholded at ``|val|`` and at
    ``val``, in its own frame) placed at ``center`` / ``quat``, ``v`` as for
    :class:`FieldThickness`. ``field`` None: the ``sheet`` child if ``base``
    is 1, else the skeletal one."""
    skeletal: Node
    sheet: Node
    center: tuple
    quat: tuple
    lo: tuple = (0.0, 0.0, 0.0)
    hi: tuple = (1.0, 1.0, 1.0)
    strength: float = 1.0
    field: object = None
    base: int = 0
    CHILDREN = ("skeletal", "sheet")
    STATIC = ("field", "base")
    PARAMS = (("center", 3), ("quat", 4), ("lo", 3), ("hi", 3), ("strength", 1))


def field_scale(child: Node) -> float:
    """The thickness coefficient of a :class:`FieldThickness` child: NORM for a
    level-set lattice, NORM / 2 for the shell, and the grid lattice's 1 (whose
    distance has no frequency or safety divisor)."""
    if isinstance(child, GyroidShell):
        return child.NORM * 0.5
    if isinstance(child, _Tpms):
        return child.NORM
    if isinstance(child, GridLattice):
        return 1.0
    raise TypeError(f"no field thickness for {type(child).__name__}")


FLUID_BACKGROUND = 2.0
FLUID_K = 0.35


@dataclass(frozen=True, repr=False)
class FractalTree(Node):
    """``fractal_manifold.FractalManifold.channel``: a stem, ``levels`` forks
    and a tube bank, folded across each node's mirror plane. Everything is
    STATIC (the library bakes it all as compile-time constants), so two trees
    of the same spec share one structure: ``steps[k]`` is level ``k``'s branch
    vector, ``radii[k]`` its radius, ``blend`` the fillet as a fraction of a
    radius (0: sharp), ``box`` the (lo, hi) corners of its AABB hint."""
    levels: int
    mirror: bool
    root_y: float
    end_y: float
    leaf_y: float
    stem_r: float
    tube_r: float
    stem_len: float
    blend: float
    steps: tuple
    radii: tuple
    box: tuple
    STATIC = ("levels", "mirror", "root_y", "end_y", "leaf_y", "stem_r", "tube_r", "stem_len",
              "blend", "steps", "radii", "box")


@dataclass(frozen=True, repr=False)
class Helix(Node):
    """``primitives.Helix``: a tube of radius ``thickness`` wound ``radius``
    from the Y axis, ``pitch`` per turn, clipped to ``height``. The distance
    is measured along Y, so it is not a Euclidean bound."""
    radius: float
    height: float
    pitch: float
    thickness: float
    PARAMS = (("radius", 1), ("height", 1), ("pitch", 1), ("thickness", 1))


@dataclass(frozen=True, repr=False)
class Thread(Node):
    """``primitives.Thread``: a helical thread form on the Y axis. The
    surface radius is ``major_r + taper h - depth t`` for a phase ``t`` in
    [0, 1] (0 at the crest, 1 at the root); ``external`` False negates the
    radial term, which leaves the solid outside the pocket (unbounded)."""
    major_r: float
    half_len: float
    pitch: float
    taper: float
    depth: float
    external: bool = True
    STATIC = ("external",)
    PARAMS = (("major_r", 1), ("half_len", 1), ("pitch", 1), ("taper", 1), ("depth", 1))


@dataclass(frozen=True, repr=False)
class RoundedCylinder(Node):
    radius: float  # outer, including the rounding
    rounding: float
    height: float  # total, including the rounding
    PARAMS = (("radius", 1), ("rounding", 1), ("height", 1))


@dataclass(frozen=True, repr=False)
class Link(Node):
    length: float  # half-length of the straight part
    ring_radius: float
    tube_radius: float
    PARAMS = (("length", 1), ("ring_radius", 1), ("tube_radius", 1))


@dataclass(frozen=True, repr=False)
class RoundCone(Node):
    """Capsule with unequal end radii; ``Capsule(...)`` is the r1 == r2 case."""
    r1: float  # at y = -height / 2
    r2: float  # at y = +height / 2
    height: float
    PARAMS = (("r1", 1), ("r2", 1), ("height", 1))


@dataclass(frozen=True, repr=False)
class Cone(Node):
    """Truncated cone, flat ends: ``r1`` at y = -height / 2, ``r2`` at +."""
    r1: float
    r2: float
    height: float
    PARAMS = (("r1", 1), ("r2", 1), ("height", 1))


@dataclass(frozen=True, repr=False)
class Pyramid(Node):
    """Square pyramid, base side ``base`` at y = -height / 2, apex at +."""
    height: float
    base: float
    PARAMS = (("height", 1), ("base", 1))


@dataclass(frozen=True, repr=False)
class HexPrism(Node):
    radius: float  # circumradius
    height: float
    PARAMS = (("radius", 1), ("height", 1))


@dataclass(frozen=True, repr=False)
class Octahedron(Node):
    size: float
    PARAMS = (("size", 1),)


@dataclass(frozen=True, repr=False)
class TriangularPrism(Node):
    """Equilateral triangle of circumradius ``base_radius`` along Z."""
    base_radius: float
    height: float  # total, along Z
    PARAMS = (("base_radius", 1), ("height", 1))


@dataclass(frozen=True, repr=False)
class CutSphere(Node):
    radius: float
    cut_height: float
    PARAMS = (("radius", 1), ("cut_height", 1))


@dataclass(frozen=True, repr=False)
class CutHollowSphere(Node):
    radius: float
    cut_height: float
    thickness: float
    PARAMS = (("radius", 1), ("cut_height", 1), ("thickness", 1))


@dataclass(frozen=True, repr=False)
class SolidAngle(Node):
    radius: float
    half_angle: float
    PARAMS = (("radius", 1), ("half_angle", 1))


@dataclass(frozen=True, repr=False)
class DeathStar(Node):
    ra: float
    rb: float
    d: float
    PARAMS = (("ra", 1), ("rb", 1), ("d", 1))


@dataclass(frozen=True, repr=False)
class Vesica(Node):
    r: float
    d: float
    PARAMS = (("r", 1), ("d", 1))


# --- Domain operations (warp the point, then evaluate the child) ---

@dataclass(frozen=True, repr=False)
class Transform(Node):
    """Rigid placement: child evaluated at rotate(p - center, quat^-1)."""
    child: Node
    center: tuple
    quat: tuple = IDENTITY_QUAT  # (x, y, z, w), as GeometryObject.orientation
    CHILDREN = ("child",)
    PARAMS = (("center", 3), ("quat", 4))


@dataclass(frozen=True, repr=False)
class Twist(Node):
    """``GeometryObject.apply_twist``: rotate the plane normal to ``axis`` by
    ``k`` radians per unit along it, about ``pivot``."""
    child: Node
    k: float
    pivot: tuple = (0.0, 0.0, 0.0)
    axis: int = 1
    CHILDREN = ("child",)
    STATIC = ("axis",)
    PARAMS = (("k", 1), ("pivot", 3))

    def __post_init__(self):
        super().__post_init__()
        if self.axis not in (0, 1, 2):
            raise ValueError(f"axis must be 0, 1 or 2, got {self.axis}")


@dataclass(frozen=True, repr=False)
class Shear(Node):
    """``GeometryObject.apply_shear`` about ``pivot``. ``k`` is
    (k_xy, k_xz, k_yx, k_yz, k_zx, k_zy): axis a moves by k_ab * coordinate b."""
    child: Node
    k: tuple
    pivot: tuple = (0.0, 0.0, 0.0)
    CHILDREN = ("child",)
    PARAMS = (("k", 6), ("pivot", 3))

    def matrix(self):
        """The 3x3 map applied to (p - pivot), as nested tuples."""
        xy, xz, yx, yz, zx, zy = self.k
        return ((1.0, xy, xz), (yx, 1.0, yz), (zx, zy, 1.0))


@dataclass(frozen=True, repr=False)
class Bend(Node):
    """``GeometryObject.apply_bend``: a bar along X becomes an arc in the XY
    plane about ``pivot`` (curvature ``k``; the centre of curvature is at
    pivot + (0, 1/k, 0)). The field is the child's at the bent point times
    the library's distance rescale ``clamp(r * |k|, 0.25, 1)``."""
    child: Node
    k: float
    pivot: tuple = (0.0, 0.0, 0.0)
    CHILDREN = ("child",)
    PARAMS = (("k", 1), ("pivot", 3))


@dataclass(frozen=True, repr=False)
class Tile(Node):
    """``GeometryObject.tile``: domain repetition in world coordinates.
    ``period`` is the spacing per axis (0 = no repetition on that axis);
    ``half`` is ``(count - 1) / 2`` copies each side (an even count has its extra copy on the
    negative side; -1 = infinite)."""
    child: Node
    period: tuple = (0.0, 0.0, 0.0)
    half: tuple = (-1.0, -1.0, -1.0)
    CHILDREN = ("child",)
    PARAMS = (("period", 3), ("half", 3))


@dataclass(frozen=True, repr=False)
class PatternLinear(Node):
    """``apply_pattern_linear``: ``count`` copies ``spacing`` apart along
    ``direction`` (normalised when evaluated), in world coordinates."""
    child: Node
    direction: tuple
    spacing: float
    count: float
    CHILDREN = ("child",)
    PARAMS = (("direction", 3), ("spacing", 1), ("count", 1))


@dataclass(frozen=True, repr=False)
class PatternGrid(Node):
    """``apply_pattern_grid``: a finite rectangular grid of copies."""
    child: Node
    spacing: tuple
    count: tuple
    CHILDREN = ("child",)
    PARAMS = (("spacing", 3), ("count", 3))


@dataclass(frozen=True, repr=False)
class PatternCircular(Node):
    """``apply_pattern_circular``: ``count`` copies around the world Y axis."""
    child: Node
    count: float
    CHILDREN = ("child",)
    PARAMS = (("count", 1),)


@dataclass(frozen=True, repr=False)
class Roughen(Node):
    """``GeometryObject.surface_roughen``: the child's distance plus
    ``magnitude`` times fractal value noise of the *world* point (``scale`` is
    its spatial frequency; ``octaves`` is rounded to an integer, at least 0)."""
    child: Node
    scale: float = 1.0
    magnitude: float = 0.1
    octaves: float = 4.0
    CHILDREN = ("child",)
    PARAMS = (("scale", 1), ("magnitude", 1), ("octaves", 1))


@dataclass(frozen=True, repr=False)
class Finish(Node):
    """A production method's surface, drawn by the renderer only
    (``fluidform.finishes``): never part of ``obj.to_ir()``, so exports keep the
    designed zero set. ``method`` (STATIC) is "fdm", "powder", "resin" or "cnc".

    ``h = dot(p, axis) - origin`` is the height along the build axis. The layered
    methods take the child at each layer's mid-height plane, extruded through the
    layer (stair steps on slopes), plus ``seam * 4 t^2`` (``t`` the position in
    the layer, -0.5..0.5: a groove at each layer line). "fdm" adds ridges of
    height ``ridge`` and pitch ``width`` on exposed top and bottom skins:
    ``perimeters`` concentric loops inside the outline, then a raster at
    ``angle`` (radians), turned 90 degrees on alternate layers. "powder" adds
    3-octave value noise of frequency ``rough_scale`` and height ``rough``, times
    ``1 + downskin`` on faces turned down. "cnc" is not layered: ball-end
    scallops of stepover ``width`` from a tool of radius ``ridge``, cut along
    ``angle`` on faces turned toward ``axis``.

    The field is continuous and Lipschitz (``analysis.lipschitz``), so the
    tracer can step on it: the child is divided by ``child_lip`` (its own
    Lipschitz bound, at least 1; ``finishes`` fills it in), the layers are
    joined so the field has no jump at layer planes or band edges, the ridges
    and grain fade out at the edges of the regions they belong to, and the
    normals that weight them are taken over a wide tetrahedron with a floored
    length (``numpy_eval.finish_tap``)."""
    child: Node
    method: str = "fdm"
    axis: tuple = (0.0, 1.0, 0.0)
    origin: float = 0.0
    layer: float = 0.2
    seam: float = 0.0
    ridge: float = 0.0
    width: float = 0.45
    perimeters: float = 2.0
    angle: float = 0.785398
    rough: float = 0.0
    rough_scale: float = 10.0
    downskin: float = 0.0
    child_lip: float = 1.0
    CHILDREN = ("child",)
    STATIC = ("method",)
    PARAMS = (("axis", 3), ("origin", 1), ("layer", 1), ("seam", 1), ("ridge", 1), ("width", 1),
              ("perimeters", 1), ("angle", 1), ("rough", 1), ("rough_scale", 1), ("downskin", 1),
              ("child_lip", 1))

    METHODS: ClassVar[tuple[str, ...]] = ("fdm", "powder", "resin", "cnc")

    def __post_init__(self):
        super().__post_init__()
        if self.method not in self.METHODS:
            raise ValueError(f"Finish.method must be one of {self.METHODS}, got {self.method!r}")


@dataclass(frozen=True, repr=False)
class Displace(Node):
    """``GeometryObject.displace``: the child's surface moved along its normal by
    ``depth`` times a height map (``fluidform.textures``), so the texture is part
    of the shape. ``height`` (STATIC) is the map as a ``grids.Volume`` ``(nu, nv, 1)``,
    bilinear, wrapped when ``repeat`` (STATIC) is 1, else zero outside one tile.

    ``q = R (p - center)`` (``rot`` holds R's rows) is the pattern's frame and
    ``size`` a tile's width and height in mm. ``mapping`` (STATIC):

    - "planar": tile coordinates ``q.xy / size + 0.5``, weighted by
      ``clamp(n . R[2], 0, 1)``: faces turned toward the frame's z.
    - "triplanar": the three axis projections of ``q / size``, weighted by
      ``|n_i|^sharp`` (``n`` in the frame), normalised.
    - "cylindrical": around the frame's z: ``u = atan2(q.y, q.x) / 2 pi`` times
      ``round(2 pi radius / size.x)`` tiles (``2 pi radius / size.x`` unrounded
      for a map placed once, so it keeps its width, faded to zero over ``tap``
      of arc toward the seam behind it), ``v = q.z / size.y``, weighted by
      ``clamp(n . r_hat, 0, 1)`` and faded in from 0.5 to 0.75 of ``radius``.

    ``n`` is the child's normal from a tetrahedral difference of step ``tap``,
    divided by ``max(|g|, 0.5)``. Within ``band`` of the child's surface the value
    is ``g = (d - depth H) / lip``, with ``lip`` a bound on that expression's
    gradient (``GeometryObject.displace`` computes it). The surface moves at most
    ``|depth|``, so ``d - max(depth, 0)`` (``d + max(-depth, 0)`` inside) is a
    lower bound too: the node is the larger of the two where ``g >= 0`` (the
    smaller where it is negative), and that shifted child alone farther out.
    With ``band = tap = 4 |depth|`` and ``lip >= 5/3`` the two agree at the
    band's edge, so the field is continuous and 1-Lipschitz."""
    child: Node
    height: object
    center: tuple = (0.0, 0.0, 0.0)
    rot: tuple = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
    size: tuple = (1.0, 1.0)
    depth: float = 0.1
    sharp: float = 4.0
    radius: float = 1.0
    tap: float = 0.4
    band: float = 0.4
    lip: float = 1.0
    mapping: str = "triplanar"
    repeat: int = 1
    CHILDREN = ("child",)
    STATIC = ("height", "mapping", "repeat")
    PARAMS = (("center", 3), ("rot", 9), ("size", 2), ("depth", 1), ("sharp", 1), ("radius", 1), ("tap", 1),
              ("band", 1), ("lip", 1))

    MAPPINGS: ClassVar[tuple[str, ...]] = ("planar", "triplanar", "cylindrical")

    def __post_init__(self):
        super().__post_init__()
        if self.mapping not in self.MAPPINGS:
            raise ValueError(f"Displace.mapping must be one of {self.MAPPINGS}, got {self.mapping!r}")


# --- Distance operations ---

@dataclass(frozen=True, repr=False)
class Shell(Node):
    """|d| - half: ``as_surface`` (half = 0) and ``thicken`` (half = t / 2)."""
    child: Node
    half: float = 0.0
    CHILDREN = ("child",)
    PARAMS = (("half", 1),)


@dataclass(frozen=True, repr=False)
class Custom(Node):
    """A user formula in two forms, so it runs without Taichi: ``wgsl`` is the
    body of ``fn(p: vec3<f32>) -> f32`` (``p`` in the node's local frame;
    ``k`` is ``array<f32, N>`` holding ``params``), and ``fn(p, k)`` is the same
    formula in NumPy (``p`` an (N, 3) float64 array, ``k`` the params as a
    tuple; returns N distances). ``PFX_`` in ``wgsl`` and ``helpers`` becomes a
    prefix unique to the node, so helper functions declared in ``helpers``
    never clash. ``bounds`` (lo, hi) of the solid and ``lipschitz`` (an upper
    bound on |grad|; None is unknown) are metadata for the analyses, as is ``exact`` (the
    field equals the distance to the solid outside it, so a sublevel set {d <= level}
    lies within ``bounds`` grown by ``level``; without it only the solid's own box is
    known, and a smooth union with it has no box).

    ``inputs`` are child shapes whose distances the formula reads: in WGSL,
    ``PFX_in0(q)`` is input 0's distance at ``q`` (``PFX_in1`` the next, and so on;
    callable from ``helpers`` too), and ``fn`` is called as ``fn(p, k, in0, in1, ...)``
    with each ``in`` a function from (M, 3) points to M distances. Both read the
    input in the Custom's own frame. Their params come after the Custom's own, in
    the usual pre-order. ``bounds`` and ``lipschitz`` are still the formula's own:
    the analyses don't look through to the inputs.

    ``params`` are live: change one and nothing recompiles. The WGSL text,
    helpers and ``fn`` are the structure."""
    wgsl: str
    fn: object
    params: tuple = ()
    helpers: str = ""
    bounds: object = None      # metadata only
    lipschitz: object = None   # metadata only
    exact: bool = False        # metadata only: the field is the true distance outside the solid
    inputs: tuple = ()
    CHILDREN = ("inputs",)
    STATIC = ("wgsl", "helpers", "fn", "n_k")

    def __post_init__(self):
        object.__setattr__(self, "params", tuple(float(x) for x in self.params))
        object.__setattr__(self, "inputs", tuple(self.inputs))
        super().__post_init__()   # the class's PARAMS is empty: params is already a float tuple
        # the slot count follows the tuple: an instance attribute shadows the class's
        object.__setattr__(self, "PARAMS", (("params", len(self.params)),) if self.params else ())

    @property
    def n_k(self) -> int:
        return len(self.params)

    def __repr__(self):
        return f"Custom({getattr(self.fn, '__qualname__', type(self.fn).__name__)})"


# --- Combiners (k > 0 is the polynomial smooth blend, k <= 0 is hard) ---

@dataclass(frozen=True, repr=False)
class _Binary(Node):
    a: Node
    b: Node
    k: float = 0.0
    CHILDREN = ("a", "b")
    PARAMS = (("k", 1),)


class Union(_Binary):
    pass


class Subtract(_Binary):
    """``a`` with ``b`` cut away."""


class Intersect(_Binary):
    pass


# --- Tree utilities ---

def map_child(value, f):
    """``f`` applied to a CHILDREN field: a node, or each node of a tuple. The
    same object back when nothing changed, so a rebuild can be skipped."""
    if isinstance(value, tuple):
        out = tuple(f(c) for c in value)
        return value if all(a is b for a, b in zip(out, value)) else out
    return f(value)


def walk(node: Node) -> Iterator[Node]:
    """Pre-order traversal: the order PARAMS are assigned buffer slots.
    Iterative, so a deep boolean chain doesn't hit the recursion limit."""
    stack = [node]
    while stack:
        n = stack.pop()
        yield n
        stack.extend(reversed(n.children()))


def structural_key(node: Node) -> tuple:
    """Hashable description of everything that changes generated code.
    Built bottom-up with an explicit stack: recursing two frames per level hit
    Python's limit at about 500-deep boolean chains."""
    keys: dict[int, tuple] = {}
    stack = [(node, False)]
    while stack:
        n, ready = stack.pop()
        if id(n) in keys:
            continue
        kids = n.children()
        if not ready:
            stack.append((n, True))
            stack.extend((c, False) for c in kids if id(c) not in keys)
            continue
        keys[id(n)] = (type(n).__name__,
                       tuple(getattr(n, s) for s in n.STATIC),
                       tuple(keys[id(c)] for c in kids))
    return keys[id(node)]


def param_values(node: Node) -> list[float]:
    """Every PARAM in the tree, flattened in slot order."""
    out: list[float] = []
    for n in walk(node):
        for name, size in n.PARAMS:
            v = getattr(n, name)
            out.extend(v if isinstance(v, tuple) else [v])
    return out
