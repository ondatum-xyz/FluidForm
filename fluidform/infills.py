import taichi as ti
from .geometry_object import GeometryObject

@ti.data_oriented
class Lattice(GeometryObject):
    # TPMS periods finer than this (mm) cannot be resolved by the scene's
    # narrow-band bake grid, so they fall back to analytic evaluation.
    # Phase 10 raised it from 2.0 to 4.0 mm, keeping about ten 256³-grid voxels
    # per period over a 100 mm build volume (~0.4 mm/voxel).
    BAKEABLE_MIN_PERIOD = 4.0

    # Normalisation constant in the shared TPMS SDF() below (val -> distance
    # scaling). 0.5 is correct for every 3-term level-set formula; Neovius'
    # 4-term formula has steeper gradients and overrides this to 0.25.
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

    @ti.func
    def apply_coords(self, p: ti.math.vec3) -> ti.math.vec3:
        res = p
        if self.coord_type == 1:
            r = ti.Vector([p.x, p.z]).norm()
            theta = ti.atan2(p.z, p.x)
            res = ti.Vector([r, theta, p.y])
        elif self.coord_type == 2:
            r = p.norm()
            theta = ti.atan2(p.z, p.x)
            phi = ti.acos(p.y / (r + 1e-6))
            res = ti.Vector([r, theta, phi])
        return res

    @ti.func
    def _level_set(self, sp: ti.math.vec3) -> ti.f32:
        """Raw TPMS level-set value at scaled, mapped local coordinates.

        Every concrete TPMS subclass overrides this with its own trig
        formula; SDF() below turns the shared value into a signed distance
        so the period scaling / skeletal-vs-sheet thickening logic only
        exists once instead of once per surface type.
        """
        return 0.0

    @ti.func
    def _coord_safety_factor(self, p_mapped: ti.math.vec3) -> ti.f32:
        """Conservative distance-scale correction near a cylindrical/polar origin.

        apply_coords() maps (x,y,z) -> (r, theta, ...); theta is an angle, so
        a fixed change in theta corresponds to a *physical* (Cartesian) arc
        length of only r*dtheta. The plain SDF below assumes the level-set's
        Cartesian gradient magnitude is ~freq (true for the Cartesian
        mapping, where every mapped axis is already a Euclidean length), but
        for the angular axis the true gradient is ~freq/r. As r -> 0 that
        blows up while the formula keeps dividing by the constant freq, so
        the reported "distance" becomes a large overestimate close to the
        axis/center — the sphere tracer overshoots and steps clean through
        lattice walls there, rendering the core as falsely solid regardless
        of thickness (see Examples/Basic/example_lattices.py row 3).
        Scaling the divisor by max(1, 1/r) keeps the estimate conservative
        (never overshoots) at the cost of smaller/slower steps very close to
        the axis; it does not move the zero-level surface itself.
        """
        safety = 1.0
        if self.coord_type == 1 or self.coord_type == 2:
            r = p_mapped.x
            safety = ti.max(1.0, 1.0 / ti.max(r, 1e-3))
        return safety

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        p_local = self.to_local(p, self.center, self.orientation)
        p_mapped = self.apply_coords(p_local)
        safety = self._coord_safety_factor(p_mapped)

        freq = 2.0 * ti.math.pi / self.period
        sp = p_mapped * freq
        val = self._level_set(sp)
        if self.invert:
            val = -val

        d = val
        if self.lattice_type == 0: # Skeletal
            d = ti.abs(val) - self.thickness
        else: # Sheet
            d = val - self.thickness

        return self._norm_const * d / (freq * safety)

# Alias for backward compatibility
Infills = Lattice

@ti.data_oriented
class Gyroid(Lattice):
    def __init__(self, period, thickness, center=ti.Vector([0.0, 0.0, 0.0]), orientation=ti.Vector([0.0, 0.0, 0.0, 1.0]), lattice_type='skeletal', **kwargs):
        super().__init__(lattice_type=lattice_type, **kwargs)
        self.period = period
        self.thickness = thickness
        self.center = center
        self.orientation = orientation

    @ti.func
    def _level_set(self, sp: ti.math.vec3) -> ti.f32:
        return ti.sin(sp.x) * ti.cos(sp.y) + ti.sin(sp.y) * ti.cos(sp.z) + ti.sin(sp.z) * ti.cos(sp.x)

@ti.data_oriented
class SchwarzP(Lattice):
    def __init__(self, period, thickness, center=ti.Vector([0.0, 0.0, 0.0]), orientation=ti.Vector([0.0, 0.0, 0.0, 1.0]), lattice_type='skeletal', **kwargs):
        super().__init__(lattice_type=lattice_type, **kwargs)
        self.period = period
        self.thickness = thickness
        self.center = center
        self.orientation = orientation

    @ti.func
    def _level_set(self, sp: ti.math.vec3) -> ti.f32:
        return ti.cos(sp.x) + ti.cos(sp.y) + ti.cos(sp.z)

@ti.data_oriented
class SchwarzD(Lattice):
    def __init__(self, period, thickness, center=ti.Vector([0.0, 0.0, 0.0]), orientation=ti.Vector([0.0, 0.0, 0.0, 1.0]), lattice_type='skeletal', **kwargs):
        super().__init__(lattice_type=lattice_type, **kwargs)
        self.period = period
        self.thickness = thickness
        self.center = center
        self.orientation = orientation

    @ti.func
    def _level_set(self, sp: ti.math.vec3) -> ti.f32:
        return (ti.sin(sp.x) * ti.sin(sp.y) * ti.sin(sp.z) +
                ti.sin(sp.x) * ti.cos(sp.y) * ti.cos(sp.z) +
                ti.cos(sp.x) * ti.sin(sp.y) * ti.cos(sp.z) +
                ti.cos(sp.x) * ti.cos(sp.y) * ti.sin(sp.z))

@ti.data_oriented
class GridLattice(Lattice):
    """
    A strut-based lattice composed of an infinite grid of connected rods.

    Not a TPMS level-set surface (no `_level_set` override) — the strut
    distance field needs its own domain-repetition + segment-distance SDF,
    so this overrides SDF() directly instead of using Lattice's template.
    """
    def __init__(self, period, thickness, center=ti.Vector([0.0, 0.0, 0.0]), orientation=ti.Vector([0.0, 0.0, 0.0, 1.0]), grid_type='orthogonal', **kwargs):
        kwargs.pop('lattice_type', None)
        super().__init__(lattice_type='skeletal', **kwargs)
        self.period = period
        self.thickness = thickness
        self.center = center
        self.orientation = orientation

        self.grid_type_id = 0
        if grid_type == 'diagonal': self.grid_type_id = 1
        elif grid_type == 'reinforced': self.grid_type_id = 2

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        p_local = self.to_local(p, self.center, self.orientation)
        p_mapped = self.apply_coords(p_local)

        # Domain repetition
        q = (ti.math.fract(p_mapped / self.period + 0.5) - 0.5) * self.period
        qa = ti.abs(q)

        dist = 1e10

        # Distance to axes (struts)
        if ti.static(self.grid_type_id == 0 or self.grid_type_id == 2):
            d_ortho = ti.min(ti.Vector([qa.y, qa.z]).norm(), ti.min(ti.Vector([qa.x, qa.z]).norm(), ti.Vector([qa.x, qa.y]).norm()))
            dist = ti.min(dist, d_ortho)

        # Diagonal struts (Center to Corners)
        if ti.static(self.grid_type_id == 1 or self.grid_type_id == 2):
            # Segment from (0,0,0) to (0.5, 0.5, 0.5) * period in folded space
            corner = ti.Vector([0.5, 0.5, 0.5]) * self.period
            h = ti.math.clamp(qa.dot(corner) / corner.dot(corner), 0.0, 1.0)
            d_diag = (qa - corner * h).norm()
            dist = ti.min(dist, d_diag)

        return dist - self.thickness

@ti.data_oriented
class Lidinoid(Lattice):
    def __init__(self, period, thickness, center=ti.Vector([0.0, 0.0, 0.0]), orientation=ti.Vector([0.0, 0.0, 0.0, 1.0]), lattice_type='skeletal', **kwargs):
        super().__init__(lattice_type=lattice_type, **kwargs)
        self.period = period
        self.thickness = thickness
        self.center = center
        self.orientation = orientation

    @ti.func
    def _level_set(self, sp: ti.math.vec3) -> ti.f32:
        sx, sy, sz = ti.sin(sp.x), ti.sin(sp.y), ti.sin(sp.z)
        cx, cy, cz = ti.cos(sp.x), ti.cos(sp.y), ti.cos(sp.z)
        c2x, c2y, c2z = ti.cos(2.0*sp.x), ti.cos(2.0*sp.y), ti.cos(2.0*sp.z)
        return 0.5 * (sx*cy*cz + cx*sy*cz + cx*cy*sz) - 0.5 * (c2x*c2y + c2y*c2z + c2z*c2x)

@ti.data_oriented
class Neovius(Lattice):
    _norm_const = 0.25

    def __init__(self, period, thickness, center=ti.Vector([0.0, 0.0, 0.0]), orientation=ti.Vector([0.0, 0.0, 0.0, 1.0]), lattice_type='skeletal', **kwargs):
        super().__init__(lattice_type=lattice_type, **kwargs)
        self.period = period
        self.thickness = thickness
        self.center = center
        self.orientation = orientation

    @ti.func
    def _level_set(self, sp: ti.math.vec3) -> ti.f32:
        cx, cy, cz = ti.cos(sp.x), ti.cos(sp.y), ti.cos(sp.z)
        return 3.0 * (cx + cy + cz) + 4.0 * cx * cy * cz


# ── Additional TPMS types ─────────────────────────────────────────────────────

@ti.data_oriented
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
                 center=ti.Vector([0.0, 0.0, 0.0]),
                 orientation=ti.Vector([0.0, 0.0, 0.0, 1.0]),
                 lattice_type='skeletal', **kwargs):
        super().__init__(lattice_type=lattice_type, **kwargs)
        self.period      = period
        self.thickness   = thickness
        self.center      = center
        self.orientation = orientation

    @ti.func
    def _level_set(self, sp: ti.math.vec3) -> ti.f32:
        sx, sy, sz   = ti.sin(sp.x), ti.sin(sp.y), ti.sin(sp.z)
        cx, cy, cz   = ti.cos(sp.x), ti.cos(sp.y), ti.cos(sp.z)
        c2x, c2y, c2z = ti.cos(2.0*sp.x), ti.cos(2.0*sp.y), ti.cos(2.0*sp.z)
        return c2x*sy*cz + cx*c2y*sz + sx*cy*c2z


@ti.data_oriented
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
                 center=ti.Vector([0.0, 0.0, 0.0]),
                 orientation=ti.Vector([0.0, 0.0, 0.0, 1.0]),
                 lattice_type='skeletal', **kwargs):
        super().__init__(lattice_type=lattice_type, **kwargs)
        self.period      = period
        self.thickness   = thickness
        self.center      = center
        self.orientation = orientation

    @ti.func
    def _level_set(self, sp: ti.math.vec3) -> ti.f32:
        sx, sy, sz = ti.sin(sp.x), ti.sin(sp.y), ti.sin(sp.z)
        cx, cy, cz = ti.cos(sp.x), ti.cos(sp.y), ti.cos(sp.z)
        c2x, c2y, c2z = ti.cos(2.0*sp.x), ti.cos(2.0*sp.y), ti.cos(2.0*sp.z)
        return (1.1 * (ti.sin(2.0*sp.x)*sz*cy + ti.sin(2.0*sp.y)*sx*cz + ti.sin(2.0*sp.z)*sy*cx)
                - 0.2 * (c2x*c2y + c2y*c2z + c2z*c2x)
                - 0.4 * (c2x + c2y + c2z))


@ti.data_oriented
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
    (always shell behaviour). Subclasses Gyroid to reuse its ``_level_set``
    trig formula; overrides SDF() because the shell's symmetric two-sided
    thickness clamp is a different combination step than the base template's
    skeletal/sheet switch.
    """
    def __init__(self, period, thickness,
                 center=ti.Vector([0.0, 0.0, 0.0]),
                 orientation=ti.Vector([0.0, 0.0, 0.0, 1.0]),
                 **kwargs):
        # Force skeletal mode — SDF is overridden with symmetric shell logic
        super().__init__(period, thickness, center=center, orientation=orientation,
                          lattice_type='skeletal', **kwargs)

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        p_local = self.to_local(p, self.center, self.orientation)
        p_mapped = self.apply_coords(p_local)
        safety = self._coord_safety_factor(p_mapped)

        freq = 2.0 * ti.math.pi / self.period
        sp   = p_mapped * freq
        val  = self._level_set(sp)

        # Symmetric two-sided shell: |val| - half_thickness
        half_t = self.thickness * 0.5
        d = ti.abs(val) - half_t

        return self._norm_const * d / (freq * safety)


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

@ti.func
def _gyroid_abc(a: ti.f32, b: ti.f32, c: ti.f32):
    """(G, dG/da, dG/db, dG/dc) of the gyroid level set."""
    sa, ca = ti.sin(a), ti.cos(a)
    sb, cb = ti.sin(b), ti.cos(b)
    sc, cc = ti.sin(c), ti.cos(c)
    return ti.Vector([sa * cb + sb * cc + sc * ca,
                      ca * cb - sc * sa,
                      cb * cc - sa * sb,
                      cc * ca - sb * sc])


@ti.func
def gyroid_planar_field(p: ti.math.vec3, f: ti.f32) -> ti.math.vec2:
    """Planar gyroid at frequency f (rad/mm): (G, |grad G|)."""
    q = _gyroid_abc(p.x * f, p.y * f, p.z * f)
    return ti.Vector([q[0], f * ti.sqrt(q[1] * q[1] + q[2] * q[2] + q[3] * q[3])])


@ti.func
def gyroid_cylindrical_field(p: ti.math.vec3, f: ti.f32, n_theta: ti.f32,
                             axis_floor: ti.f32) -> ti.math.vec2:
    """Cylindrical gyroid about the y axis: (G, |grad G|).

    n_theta is the (integer-valued) number of gyroid periods round the axis.
    """
    r = ti.sqrt(p.x * p.x + p.z * p.z)
    theta = ti.atan2(p.z, p.x)
    q = _gyroid_abc(r * f, n_theta * theta, p.y * f)
    gt = n_theta / ti.max(r, axis_floor)
    return ti.Vector([q[0], ti.sqrt((q[1] * f) ** 2 + (q[2] * gt) ** 2 + (q[3] * f) ** 2)])


@ti.func
def gyroid_spherical_field(p: ti.math.vec3, f: ti.f32, n_theta: ti.f32, m_phi: ti.f32,
                           axis_floor: ti.f32) -> ti.math.vec2:
    """Spherical gyroid about the origin, pole along +y: (G, |grad G|).

    n_theta (integer-valued) periods in azimuth, m_phi periods per radian of
    polar angle.
    """
    rho = ti.sqrt(p.x * p.x + p.y * p.y + p.z * p.z) + 1e-6
    d_axis = ti.sqrt(p.x * p.x + p.z * p.z)
    theta = ti.atan2(p.z, p.x)
    phi = ti.atan2(d_axis, p.y)
    q = _gyroid_abc(rho * f, n_theta * theta, m_phi * phi)
    gt = n_theta / ti.max(d_axis, axis_floor)
    gp = m_phi / rho
    return ti.Vector([q[0], ti.sqrt((q[1] * f) ** 2 + (q[2] * gt) ** 2 + (q[3] * gp) ** 2)])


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

    @ti.func
    def _field(self, p_local: ti.math.vec3) -> ti.math.vec2:
        return ti.Vector([0.0, 1.0])

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        p_local = self.to_local(p, self.center, self.orientation)
        fg = self._field(p_local)
        val = fg.x
        if self.invert:
            val = -val
        d = val
        if self.lattice_type == 0:    # skeletal
            d = ti.abs(val) - self.thickness
        else:                         # sheet
            d = val - self.thickness
        return self._trust * d / ti.max(fg.y, 0.5 * self.freq)


@ti.data_oriented
class CircularGyroid(_CurvilinearGyroid):
    """Cylindrical gyroid: cells wrap round the y (fan) axis.

    `n_theta` is the number of periods round the axis, an integer; by
    default the count that gives about `period` mm of arc at `ref_radius`
    (cells are narrower inside it and wider outside). The pattern has
    n_theta-fold rotational symmetry, not full axial symmetry.
    """

    def __init__(self, period, thickness,
                 center=ti.Vector([0.0, 0.0, 0.0]),
                 orientation=ti.Vector([0.0, 0.0, 0.0, 1.0]),
                 ref_radius=25.0, n_theta=None,
                 lattice_type='skeletal', **kwargs):
        super().__init__(lattice_type=lattice_type, **kwargs)
        self.period = period
        self.thickness = thickness
        self.center = center
        self.orientation = orientation
        self.freq = 2.0 * ti.math.pi / period
        self.n_theta = float(n_theta if n_theta is not None else even_periods(ref_radius, period))
        self.axis_floor = 0.25 * period

    @ti.func
    def _field(self, p_local: ti.math.vec3) -> ti.math.vec2:
        return gyroid_cylindrical_field(p_local, self.freq, self.n_theta, self.axis_floor)


@ti.data_oriented
class SphericalGyroid(_CurvilinearGyroid):
    """Spherical gyroid: cells radiate from the origin, pole along +y.

    `n_theta` periods in azimuth (an integer), `m_phi` per radian of polar
    angle; by default the counts that give about `period` mm at `ref_radius`.
    """

    def __init__(self, period, thickness,
                 center=ti.Vector([0.0, 0.0, 0.0]),
                 orientation=ti.Vector([0.0, 0.0, 0.0, 1.0]),
                 ref_radius=25.0, n_theta=None, m_phi=None,
                 lattice_type='skeletal', **kwargs):
        super().__init__(lattice_type=lattice_type, **kwargs)
        self.period = period
        self.thickness = thickness
        self.center = center
        self.orientation = orientation
        self.freq = 2.0 * ti.math.pi / period
        self.n_theta = float(n_theta if n_theta is not None else even_periods(ref_radius, period))
        self.m_phi = float(m_phi if m_phi is not None else 2.0 * ti.math.pi * ref_radius / period)
        self.axis_floor = 0.25 * period

    @ti.func
    def _field(self, p_local: ti.math.vec3) -> ti.math.vec2:
        return gyroid_spherical_field(p_local, self.freq, self.n_theta, self.m_phi, self.axis_floor)


@ti.data_oriented
class BlendedGyroid(_CurvilinearGyroid):
    """Constant-weight blend of the planar, cylindrical and spherical gyroids.

    The blend is of level-set values, which is exact only where one weight
    is 1; between them the surface is a smooth compromise that can pinch off
    cavities (the cooler example seals those after building).
    `weights` = (planar, cylindrical, spherical), normalised to sum to 1.
    """

    def __init__(self, period, thickness, weights=(1.0, 0.0, 0.0),
                 center=ti.Vector([0.0, 0.0, 0.0]),
                 orientation=ti.Vector([0.0, 0.0, 0.0, 1.0]),
                 ref_radius=25.0, lattice_type='skeletal', **kwargs):
        super().__init__(lattice_type=lattice_type, **kwargs)
        self.period = period
        self.thickness = thickness
        self.center = center
        self.orientation = orientation
        self.freq = 2.0 * ti.math.pi / period
        total = float(sum(weights)) or 1.0
        self.w_planar, self.w_cyl, self.w_sph = (float(x) / total for x in weights)
        self.n_theta = float(even_periods(ref_radius, period))
        self.m_phi = float(2.0 * ti.math.pi * ref_radius / period)
        self.axis_floor = 0.25 * period

    @ti.func
    def _field(self, p_local: ti.math.vec3) -> ti.math.vec2:
        fg = ti.Vector([0.0, 0.0])
        if ti.static(self.w_planar > 0.0):
            fg += self.w_planar * gyroid_planar_field(p_local, self.freq)
        if ti.static(self.w_cyl > 0.0):
            fg += self.w_cyl * gyroid_cylindrical_field(p_local, self.freq, self.n_theta, self.axis_floor)
        if ti.static(self.w_sph > 0.0):
            fg += self.w_sph * gyroid_spherical_field(p_local, self.freq, self.n_theta, self.m_phi, self.axis_floor)
        return fg
