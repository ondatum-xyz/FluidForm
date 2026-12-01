import math
from .geometry_object import GeometryObject

class Lattice(GeometryObject):
    """Base class of the lattice infills. Not used directly.

    A lattice fills all space; intersect it with a body to bound it.

    Args:
        lattice_type: ``'skeletal'`` (a wall along the surface, ``|f| < thickness``)
            or ``'sheet'`` (one side of it filled solid, ``f < thickness``).
        invert: Negate the level-set value, which selects the other of the
            two channel networks.
        **kwargs: Material and label keywords; see `GeometryObject`.
    """
    # TPMS periods finer than this (mm) cannot be resolved by the scene's
    # narrow-band bake grid, so they fall back to analytic evaluation.
    # Phase 10 raised it from 2.0 to 4.0 mm, keeping about ten 256³-grid voxels
    # per period over a 100 mm build volume (~0.4 mm/voxel).
    BAKEABLE_MIN_PERIOD = 4.0

    # Normalisation constant of the TPMS distance, NORM * (|val| - t) / freq
    # (val -> distance scaling; the IR node's NORM, fluidform.ir.nodes). It
    # must stay <= 1 / max|grad val| or sphere tracing steps through thin
    # walls (#186). 0.5 suits the Gyroid, Schwarz P and Schwarz D (|grad| up
    # to sqrt(3)); the steeper level sets override it.
    _norm_const = 0.5

    def __init__(self, lattice_type='skeletal', invert=False, **kwargs):
        super().__init__(**kwargs)
        # lattice_type: 'skeletal' (thickened surface/struts) or 'sheet' (solid volume bounded by surface)
        self.lattice_type = 1 if lattice_type == 'sheet' else 0
        self.coord_type = 0 # 0: Cartesian, 1: Cylindrical, 2: Polar
        # invert: negate the level-set value before thresholding. A balanced
        # TPMS (Gyroid, SchwarzP, SchwarzD) partitions space into two
        # complementary labyrinths on either side of val == 0; a 'sheet'
        # lattice with invert=False carves the val < thickness side, and
        # invert=True carves the val > -thickness side — the other
        # labyrinth of the same surface. Pairing the two (with a shared
        # negative thickness, e.g. -wall_half) yields two non-mixing
        # channel networks separated by a thin skeletal wall of the same
        # surface, which is how TPMS heat-exchanger cores split one volume
        # into two fluid domains.
        self.invert = 1 if invert else 0
        # Lattices set `period` in subclass __init__; bakeable is recomputed
        # on demand from that period (see property below).

    @property
    def bakeable(self) -> bool:
        period = getattr(self, 'period', None)
        if period is None:
            return True
        return period >= Lattice.BAKEABLE_MIN_PERIOD

    @bakeable.setter
    def bakeable(self, value: bool) -> None:
        # Base GeometryObject.__init__ writes self.bakeable = True before
        # subclasses set `period`. Swallow that write — the property is the
        # source of truth for lattices.
        pass

    def set_cartesian(self):
        self.coord_type = 0
        return self

    def set_cylindrical(self):
        self.coord_type = 1
        return self

    def set_polar(self):
        self.coord_type = 2
        return self

    def set_field_driven(self):
        self.lattice_type += 10.0
        return self

    def set_field_type_driven(self):
        self.lattice_type += 20.0
        return self

# Alias for backward compatibility
Infills = Lattice

class Gyroid(Lattice):
    """A gyroid lattice: ``sin x cos y + sin y cos z + sin z cos x``.

    ``x, y, z`` are scaled by ``2π / period``. The lattice fills all space;
    intersect it with a body to bound it.

    Args:
        period: Edge length of one unit cell.
        thickness: Level-set offset that sets how much material there is,
            compared with the surface function directly. It is not a wall
            thickness in mm.
        center: Centre in world space.
        orientation: Rotation as a unit quaternion ``(x, y, z, w)``.
        lattice_type: ``'skeletal'`` or ``'sheet'``; see `Lattice`.
        **kwargs: Material and label keywords; see `GeometryObject`.
    """
    def __init__(self, period, thickness, center=(0.0, 0.0, 0.0), orientation=(0.0, 0.0, 0.0, 1.0), lattice_type='skeletal', **kwargs):
        super().__init__(lattice_type=lattice_type, **kwargs)
        self.period = period
        self.thickness = thickness
        self.center = center
        self.orientation = orientation

class SchwarzP(Lattice):
    """A Schwarz P (primitive) lattice: ``cos x + cos y + cos z``.

    ``x, y, z`` are scaled by ``2π / period``. The lattice fills all space;
    intersect it with a body to bound it.

    Args:
        period: Edge length of one unit cell.
        thickness: Level-set offset that sets how much material there is,
            compared with the surface function directly. It is not a wall
            thickness in mm.
        center: Centre in world space.
        orientation: Rotation as a unit quaternion ``(x, y, z, w)``.
        lattice_type: ``'skeletal'`` or ``'sheet'``; see `Lattice`.
        **kwargs: Material and label keywords; see `GeometryObject`.
    """
    def __init__(self, period, thickness, center=(0.0, 0.0, 0.0), orientation=(0.0, 0.0, 0.0, 1.0), lattice_type='skeletal', **kwargs):
        super().__init__(lattice_type=lattice_type, **kwargs)
        self.period = period
        self.thickness = thickness
        self.center = center
        self.orientation = orientation

class SchwarzD(Lattice):
    """A Schwarz D (diamond) lattice:
    ``sin x sin y sin z + sin x cos y cos z + cos x sin y cos z + cos x cos y sin z``.

    ``x, y, z`` are scaled by ``2π / period``. The lattice fills all space;
    intersect it with a body to bound it.

    Args:
        period: Edge length of one unit cell.
        thickness: Level-set offset that sets how much material there is,
            compared with the surface function directly. It is not a wall
            thickness in mm.
        center: Centre in world space.
        orientation: Rotation as a unit quaternion ``(x, y, z, w)``.
        lattice_type: ``'skeletal'`` or ``'sheet'``; see `Lattice`.
        **kwargs: Material and label keywords; see `GeometryObject`.
    """
    def __init__(self, period, thickness, center=(0.0, 0.0, 0.0), orientation=(0.0, 0.0, 0.0, 1.0), lattice_type='skeletal', **kwargs):
        super().__init__(lattice_type=lattice_type, **kwargs)
        self.period = period
        self.thickness = thickness
        self.center = center
        self.orientation = orientation

class GridLattice(Lattice):
    """
    A strut-based lattice composed of an infinite grid of connected rods.

    Not a TPMS level-set surface (no level-set formula) — the strut
    distance field needs its own domain-repetition + segment-distance SDF,
    so its IR is its own GridLattice node (fluidform.ir.from_objects).
    """
    def __init__(self, period, thickness, center=(0.0, 0.0, 0.0), orientation=(0.0, 0.0, 0.0, 1.0), grid_type='orthogonal', **kwargs):
        kwargs.pop('lattice_type', None)
        super().__init__(lattice_type='skeletal', **kwargs)
        self.period = period
        self.thickness = thickness
        self.center = center
        self.orientation = orientation

        self.grid_type_id = 0
        if grid_type == 'diagonal': self.grid_type_id = 1
        elif grid_type == 'reinforced': self.grid_type_id = 2

class Lidinoid(Lattice):
    """A lidinoid lattice.

    ``x, y, z`` are scaled by ``2π / period``. The lattice fills all space;
    intersect it with a body to bound it.

    Args:
        period: Edge length of one unit cell.
        thickness: Level-set offset that sets how much material there is,
            compared with the surface function directly. It is not a wall
            thickness in mm.
        center: Centre in world space.
        orientation: Rotation as a unit quaternion ``(x, y, z, w)``.
        lattice_type: ``'skeletal'`` or ``'sheet'``; see `Lattice`.
        **kwargs: Material and label keywords; see `GeometryObject`.
    """
    # |grad val| reaches 2.42: 1 / 2.42 ~= 0.413 (the shared 0.5 overestimated
    # distance by up to 21%, #186).
    _norm_const = 0.41

    def __init__(self, period, thickness, center=(0.0, 0.0, 0.0), orientation=(0.0, 0.0, 0.0, 1.0), lattice_type='skeletal', **kwargs):
        super().__init__(lattice_type=lattice_type, **kwargs)
        self.period = period
        self.thickness = thickness
        self.center = center
        self.orientation = orientation

class Neovius(Lattice):
    """A Neovius lattice: ``3 (cos x + cos y + cos z) + 4 cos x cos y cos z``.

    ``x, y, z`` are scaled by ``2π / period``. The lattice fills all space;
    intersect it with a body to bound it.

    Args:
        period: Edge length of one unit cell.
        thickness: Level-set offset that sets how much material there is,
            compared with the surface function directly. It is not a wall
            thickness in mm.
        center: Centre in world space.
        orientation: Rotation as a unit quaternion ``(x, y, z, w)``.
        lattice_type: ``'skeletal'`` or ``'sheet'``; see `Lattice`.
        **kwargs: Material and label keywords; see `GeometryObject`.
    """
    # 3 (cos x + cos y + cos z) + 4 cos x cos y cos z: |grad| reaches 7 (at
    # x = pi/2, y = z = 0), so 1/7 ~= 0.143. The old 0.25 overestimated
    # distance by up to 75% and sphere tracing tunnelled (#186).
    _norm_const = 0.14

    def __init__(self, period, thickness, center=(0.0, 0.0, 0.0), orientation=(0.0, 0.0, 0.0, 1.0), lattice_type='skeletal', **kwargs):
        super().__init__(lattice_type=lattice_type, **kwargs)
        self.period = period
        self.thickness = thickness
        self.center = center
        self.orientation = orientation


# ── Additional TPMS types ─────────────────────────────────────────────────────

class FischerKoch(Lattice):
    """Fischer–Koch S surface — a triply periodic minimal surface with
    six-fold local symmetry.  Formula (level-set approximation):

        cos(2x)·sin(y)·cos(z) + cos(x)·cos(2y)·sin(z) + sin(x)·cos(y)·cos(2z) = t

    Parameters match the other Lattice classes: ``period``, ``thickness``,
    ``lattice_type`` ('skeletal' or 'sheet'), optional ``center`` / ``orientation``.
    """
    # Level-set gradient reaches ~2.44 (vs 1.73 for the Gyroid), so the shared
    # 0.5 scale overestimates distance by up to ~22% and the sphere tracer
    # overshoots thin walls. 1/2.44 ~= 0.41 -> 0.4 stays conservative.
    _norm_const = 0.4

    def __init__(self, period, thickness,
                 center=(0.0, 0.0, 0.0),
                 orientation=(0.0, 0.0, 0.0, 1.0),
                 lattice_type='skeletal', **kwargs):
        super().__init__(lattice_type=lattice_type, **kwargs)
        self.period      = period
        self.thickness   = thickness
        self.center      = center
        self.orientation = orientation


class SplitP(Lattice):
    """Split-P surface — a genuine TPMS (two interpenetrating, connected
    channels).  Level-set:

        1.1·(sin2x·sinz·cosy + sin2y·sinx·cosz + sin2z·siny·cosx)
        - 0.2·(cos2x·cos2y + cos2y·cos2z + cos2z·cos2x)
        - 0.4·(cos2x + cos2y + cos2z) = t

    (The earlier cos(x±y)-sum formula was not a TPMS: its t>0.5 region is a
    lattice of sealed spherical pockets, which showed up as a defect at the
    centre of each cell.)

    Parameters match the other Lattice classes.
    """
    # Level set spans about +-1.8 with gradient up to ~3.6 (Gyroid: 1.73), so
    # the shared 0.5 scale would overestimate distance; 1/4 stays conservative.
    _norm_const = 0.25

    def __init__(self, period, thickness,
                 center=(0.0, 0.0, 0.0),
                 orientation=(0.0, 0.0, 0.0, 1.0),
                 lattice_type='skeletal', **kwargs):
        super().__init__(lattice_type=lattice_type, **kwargs)
        self.period      = period
        self.thickness   = thickness
        self.center      = center
        self.orientation = orientation


class GyroidShell(Gyroid):
    """Gyroid-Shell — a solid-shell variant of the Gyroid where material fills
    a symmetric slab around the gyroid iso-surface rather than the skeletal
    strut network.  Equivalent to ``Gyroid(lattice_type='sheet')`` but with
    an explicit two-sided thickness clamp that keeps the shell centred on the
    zero-crossing regardless of the sign convention.

        |sin(x)cos(y) + sin(y)cos(z) + sin(z)cos(x)| < thickness/2

    The result is a constant-wall-thickness membrane — ideal for thin-walled
    lattice structures in 3D printing.

    Parameters match the other Lattice classes.  ``lattice_type`` is ignored
    (always shell behaviour). Subclasses Gyroid for its parameters;
    its IR is a GyroidShell node, whose symmetric two-sided thickness clamp
    differs from the skeletal/sheet switch of the other lattices.
    """
    def __init__(self, period, thickness,
                 center=(0.0, 0.0, 0.0),
                 orientation=(0.0, 0.0, 0.0, 1.0),
                 **kwargs):
        # Force skeletal mode — SDF is overridden with symmetric shell logic
        super().__init__(period, thickness, center=center, orientation=orientation,
                          lattice_type='skeletal', **kwargs)


# ── Curvilinear gyroids ───────────────────────────────────────────────────────
#
# A gyroid is G(a, b, c) = sin a cos b + sin b cos c + sin c cos a. Planar
# is (a, b, c) = (x, y, z) f. The curvilinear variants put the same G on a
# curvilinear coordinate system, so the surface keeps the gyroid's topology
# (one connected, genuinely 3D minimal-surface network) and only its cells
# bend:
#
#   cylindrical  (a, b, c) = (r f, N theta, y f)       about the y axis
#   spherical    (a, b, c) = (rho f, N theta, M phi)   about the origin,
#                                                      pole along +y
#
# Two traps the earlier versions fell into:
#
#   * Every coordinate must appear. A level set like sin r cos y + sin y cos r
#     + sin r cos r never uses theta, so it is a function of (r, y) alone:
#     its zero set is a stack of closed rings, not a network. And mapping
#     (x, y, z) -> (rho, theta, phi) -> back to Cartesian is the identity.
#   * theta must enter as N * theta with N an *integer*, or the surface has
#     a seam where atan2 jumps. With integer N, sin(N theta) and cos(N theta)
#     are continuous all the way round.
#
# Each helper returns (value, |grad G|) in world units. The gradient comes
# from the chain rule (dr = 1, d(theta) = 1/r, d(phi) = 1/rho), so
# value / |grad| is a first-order distance to the surface in any system, and
# a wall of fixed thickness is a fixed offset of it. The axis (cylinder) and
# the pole line (sphere) are mathematically singular: there the angular
# cells shrink to nothing and the gradient floors out at `axis_floor`.


def even_periods(radius, period):
    """Integer number of gyroid periods round a circle of `radius`, rounded to
    an even number so a coarse lattice at twice the period still closes."""
    import math
    return max(2, 2 * round(math.pi * radius / period))


class _CurvilinearGyroid(Lattice):
    """Shared SDF for the curvilinear gyroids: thickness is in level-set
    units like the other TPMS lattices; the distance estimate divides by the
    local gradient, so the wall stays a sensible width wherever the cells
    stretch."""

    # Fraction of the first-order distance to trust: the level set is not
    # linear, and sphere tracing must never overshoot.
    _trust = 0.6


class CircularGyroid(_CurvilinearGyroid):
    """Cylindrical gyroid: cells wrap round the y (fan) axis.

    `n_theta` is the number of periods round the axis, an integer; by
    default the count that gives about `period` mm of arc at `ref_radius`
    (cells are narrower inside it and wider outside). The pattern has
    n_theta-fold rotational symmetry, not full axial symmetry.
    """

    def __init__(self, period, thickness,
                 center=(0.0, 0.0, 0.0),
                 orientation=(0.0, 0.0, 0.0, 1.0),
                 ref_radius=25.0, n_theta=None,
                 lattice_type='skeletal', **kwargs):
        super().__init__(lattice_type=lattice_type, **kwargs)
        self.period = period
        self.thickness = thickness
        self.center = center
        self.orientation = orientation
        self.freq = 2.0 * math.pi / period
        self.n_theta = float(n_theta if n_theta is not None else even_periods(ref_radius, period))
        self.axis_floor = 0.25 * period


class SphericalGyroid(_CurvilinearGyroid):
    """Spherical gyroid: cells radiate from the origin, pole along +y.

    `n_theta` periods in azimuth (an integer), `m_phi` per radian of polar
    angle; by default the counts that give about `period` mm at `ref_radius`.
    """

    def __init__(self, period, thickness,
                 center=(0.0, 0.0, 0.0),
                 orientation=(0.0, 0.0, 0.0, 1.0),
                 ref_radius=25.0, n_theta=None, m_phi=None,
                 lattice_type='skeletal', **kwargs):
        super().__init__(lattice_type=lattice_type, **kwargs)
        self.period = period
        self.thickness = thickness
        self.center = center
        self.orientation = orientation
        self.freq = 2.0 * math.pi / period
        self.n_theta = float(n_theta if n_theta is not None else even_periods(ref_radius, period))
        self.m_phi = float(m_phi if m_phi is not None else 2.0 * math.pi * ref_radius / period)
        self.axis_floor = 0.25 * period


class BlendedGyroid(_CurvilinearGyroid):
    """Constant-weight blend of the planar, cylindrical and spherical gyroids.

    The blend is of level-set values, which is exact only where one weight
    is 1; between them the surface is a smooth compromise that can pinch off
    cavities (the cooler example seals those after building).
    `weights` = (planar, cylindrical, spherical), normalised to sum to 1.
    """

    def __init__(self, period, thickness, weights=(1.0, 0.0, 0.0),
                 center=(0.0, 0.0, 0.0),
                 orientation=(0.0, 0.0, 0.0, 1.0),
                 ref_radius=25.0, lattice_type='skeletal', **kwargs):
        super().__init__(lattice_type=lattice_type, **kwargs)
        self.period = period
        self.thickness = thickness
        self.center = center
        self.orientation = orientation
        self.freq = 2.0 * math.pi / period
        total = float(sum(weights)) or 1.0
        self.w_planar, self.w_cyl, self.w_sph = (float(x) / total for x in weights)
        self.n_theta = float(even_periods(ref_radius, period))
        self.m_phi = float(2.0 * math.pi * ref_radius / period)
        self.axis_floor = 0.25 * period
