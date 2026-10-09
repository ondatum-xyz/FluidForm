"""
Advanced: Additive-Manufacturing Showcase
=========================================
A lightweight A-frame bearing bracket, prepared for 3D printing: it sits
on the print bed of a build volume, with overhang analysis switched on,
a solid skin round a variable-density lattice core, and fastener and
bearing reference parts that don't get printed.

The part: a bolt-down base plate carrying two legs that lean in to a boss
round a 608 skateboard bearing (22 mm OD), with a shaft through it. It's
cut away front-right so the core shows.

What it demonstrates
--------------------
  - BuildVolume with `self_supporting_angle_deg` and `layer_height`, and
    the overhang overlay (`scene.show_overhang`, `overhang_overlay_alpha`)
  - Designing out supports: every downward-facing exterior surface is at
    least 5 deg steeper than the printer's limit. The legs lean at that
    angle, the boss hangs from a teardrop keel, the bearing bore has a
    truncated teardrop roof, and the lightening window between the legs
    has a pointed (unfilleted) apex.
  - Four objects, one per material, each a custom `direct_sdf` part with
    its own bounds_min / bounds_max and the front-right cutaway built into
    its SDF. Few objects with much detail each compile and trace far
    faster than many library objects joined by CSG.
  - A closed skin: `BracketSkin` is the part's outer solid minus an inner
    cavity, so the lattice is fully enclosed, while the bolt lugs and the
    load node under the bearing stay solid (100% infill)
  - Variable-density infill in one SDF (`BracketCore`), two ways:
      * zones: a dense Schwarz-D lattice in the base plate, which carries
        the bolt preload, and a sparser Gyroid in the legs, each clipped to
        the skin's own cavity boxes (grown 0.3 mm into the skin so they
        bond), so the lattice fills the cavity and never pokes out
      * grading: the leg Gyroid's wall thickness is a closed-form function
        of the distance to the load points (each leg's foot and head), so
        its walls thicken toward the joints and thin out mid-span.
        (Features/example_field_infill.py drives a lattice from a
        PointCloudField instead.)
  - Reference parts with `printed = False` (bearing and shaft in steel;
    the bearing shield and four M5 cap screws in black): left out of the
    overhang check and of `with scene.printed_only():`

Key parameters (build_bracket_objects)
--------------------------------------
  axis_height        bearing axis height above the bed (mm)
  bore_d / boss_wall bearing seat diameter and the wall round it
  leg_width          in-plane width of each leg
  skin               solid wall round the lattice core
  self_supporting_deg  the printer's limit, from vertical (BuildVolume's
                     convention); slopes are designed 5 deg inside it
  leg_period / leg_thickness     graded Gyroid in the legs
  plate_period / plate_thickness_lattice  dense Schwarz-D in the base plate
  sparse_mult        the leg Gyroid's wall thickness mid-span, as a multiple
                     of leg_thickness (rises to 2x at the load points)
  load_radius        how far the thickening reaches round each load point
  cutaway            cut away the front-right quarter to show the core
  references         add the bearing, shaft and screws
CAMERA_POS (module level) sets the view.

Run:
    python Examples/Advanced/example_am_showcase.py

Startup: about 9 s on a cold kernel cache (was 39 s with 17 library
objects), about 1.1 s once cached; about 36 ms a frame at 1280x720 in
Direct mode.

The geometry lives in build_bracket_objects() / build_scene() so it can be
reused headlessly, e.g. build_scene(headless=True, res=(640, 360)).
"""

import math
from dataclasses import dataclass, replace

import taichi as ti

from fluidform.GeometryObject import GeometryObject, Material
from fluidform.SceneRenderer import BuildVolume, Camera, Scene

# ── Materials ────────────────────────────────────────────────────────────────
# Pale grey skin and blue lattice (both one print, coloured apart so the core
# reads), steel references. No reds: the overhang overlay paints in red.
SKIN = Material(color=ti.Vector([0.80, 0.82, 0.84]), alpha=1.0, metallic=0.0,
                roughness=0.6, ior=1.45)
LATTICE = Material(color=ti.Vector([0.30, 0.56, 0.85]), alpha=1.0, metallic=0.0,
                   roughness=0.5, ior=1.45)
STEEL = Material(color=ti.Vector([0.72, 0.73, 0.75]), alpha=1.0, metallic=1.0,
                 roughness=0.25, ior=1.45)
BLACK_OXIDE = Material(color=ti.Vector([0.12, 0.12, 0.13]), alpha=1.0, metallic=1.0,
                       roughness=0.4, ior=1.45)

# Printed slopes are this much steeper than the printer's limit, so none of
# them sits right on the threshold (same margin as main.py).
_OVERHANG_MARGIN_DEG = 5.0

# From the cut-away side and above, looking at the middle of the part: the
# section through the bore, the plate and the right leg, with the finished
# left half behind it.
CAMERA_POS = (110.0, 88.0, 152.0)


@dataclass(frozen=True)
class _Spec:
    """Every derived dimension in mm. X across the A-frame, Y up (the build
    direction, bed at Y = 0), Z along the bearing axis."""

    axis_y: float       # bearing axis height
    bore_r: float
    boss_r: float
    depth: float        # half-depth (Z) of the legs and boss
    roof: float         # bore roof flat, above the axis
    c: float            # cos / sin of the print angle (from horizontal)
    s: float
    apex: float         # window apex height
    leg_w: float
    plate_t: float
    plate_hx: float     # plate half-extents in X / Z
    plate_hz: float
    corner_r: float     # plate's rounded vertical corners
    bolt_x: float
    bolt_z: float
    bolt_r: float
    skin: float
    cav_hx: float       # plate cavity X half-extent (the lugs are outside it)
    leg_y0: float       # leg cavity's end centres, as heights on the leg midline
    leg_y1: float
    window_round: float
    plate_fillet: float
    boss_fillet: float
    cutaway: bool

    @property
    def tan(self) -> float:
        return self.s / self.c

    @property
    def leg_mid(self) -> float:
        # The right leg is the band apex*c <= x*s + y*c <= apex*c + leg_w;
        # this is its midline's offset.
        return self.apex * self.c + 0.5 * self.leg_w

    def leg_point(self, y):
        """Right leg midline at height y."""
        return ((self.leg_mid - y * self.c) / self.s, y)

    def leg_cavity(self, side):
        """(center, half-extents, angle) of one leg's cavity box. side = +1
        is the right leg. Local X runs along the leg, local Y across it."""
        x0, y0 = self.leg_point(self.leg_y0)
        x1, y1 = self.leg_point(self.leg_y1)
        half_len = 0.5 * math.hypot(x1 - x0, y1 - y0)
        center = (side * 0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.0)
        half = (half_len, 0.5 * self.leg_w - self.skin, self.depth - self.skin)
        # The right leg runs up and to the left: pi - the print angle.
        angle = (math.pi - math.atan2(self.s, self.c)) if side > 0 else math.atan2(self.s, self.c)
        return center, half, angle

    @property
    def top(self) -> float:
        return self.axis_y + self.boss_r


def _spec(axis_height, bore_d, boss_wall, leg_width, frame_depth, plate_size,
          plate_thickness, bolt_d, bolt_pitch, skin, self_supporting_deg, cutaway):
    # self_supporting_deg is from vertical (BuildVolume's convention); the
    # geometry wants the slope from horizontal, plus the margin.
    angle = math.radians(90.0 - self_supporting_deg + _OVERHANG_MARGIN_DEG)
    c, s = math.cos(angle), math.sin(angle)
    bore_r = bore_d / 2.0
    boss_r = bore_r + boss_wall
    # The boss's keel apex sits boss_r / cos below the axis. The window's
    # apex stays 6 mm under it, so the fillet joining boss to legs
    # (boss_fillet < 6) never reaches it and blunts it into a flat ceiling.
    apex = axis_height - boss_r / c - 6.0
    plate_t = plate_thickness
    if apex < plate_t + 8.0:
        raise ValueError("axis_height too low for a window between the legs")
    hx, hz = plate_size[0] / 2.0, plate_size[1] / 2.0
    bolt_x, bolt_z = bolt_pitch[0] / 2.0, bolt_pitch[1] / 2.0
    bolt_r = bolt_d / 2.0
    # The plate's lattice stops a skin short of each bolt lug, so the lugs
    # (round the clearance holes) print solid.
    cav_hx = bolt_x - 2.0 * bolt_r - skin

    spec = _Spec(axis_y=axis_height, bore_r=bore_r, boss_r=boss_r,
                 depth=frame_depth / 2.0, roof=bore_r + 2.0, c=c, s=s, apex=apex,
                 leg_w=leg_width, plate_t=plate_t, plate_hx=hx, plate_hz=hz,
                 corner_r=6.0, bolt_x=bolt_x, bolt_z=bolt_z, bolt_r=bolt_r,
                 skin=skin, cav_hx=cav_hx, leg_y0=0.0, leg_y1=0.0,
                 window_round=4.0, plate_fillet=4.0, boss_fillet=3.0, cutaway=cutaway)

    # Leg cavity ends. Bottom: the end face's lowest corner stays half a mm
    # above the plate's bottom skin; the cavity runs on down into the
    # plate's, so the core is one connected volume. Top: the inner corner
    # stops half a mm short of the centre plane, so above it the load node
    # under the bearing is solid, and (with the cutaway) the left leg's
    # lattice never shows in the cut-away quarter.
    h = 0.5 * leg_width - skin
    y0 = skin + 0.5 + h * c
    y1 = (spec.leg_mid - (0.5 + h * s) * s) / c
    spec = replace(spec, leg_y0=y0, leg_y1=y1)
    lo_x = spec.leg_point(y0)[0] + h * s
    if lo_x > cav_hx:
        raise ValueError("legs land outside the plate's cavity; widen bolt_pitch")
    return spec


# ── SDF helpers (compile-time-constant arguments fold away) ─────────────────

@ti.func
def _smooth_min(a: ti.f32, b: ti.f32, k: ti.f32) -> ti.f32:
    """Cubic smooth union: a fillet of size ~k. Only ever adds material,
    and only in concave corners, so a fillet never makes a slope shallower
    than the two faces it joins."""
    h = ti.max(k - ti.abs(a - b), 0.0) / k
    return ti.min(a, b) - h * h * h * k / 6.0


@ti.func
def _smooth_max(a: ti.f32, b: ti.f32, k: ti.f32) -> ti.f32:
    h = ti.max(k - ti.abs(a - b), 0.0) / k
    return ti.max(a, b) + h * h * h * k / 6.0


@ti.func
def _teardrop_r(y: ti.f32, x: ti.f32, c: ti.f32, s: ti.f32) -> ti.f32:
    """Teardrop "radius" in the (x, y) plane: plain radius above, and below
    the tangent points the distance to two faces at acos(c) from horizontal
    meeting in a V under the centre. `<= R` is a disc with a printable keel.
    Pass -y for a pointed roof instead. Lipschitz 1, like a radius."""
    r = ti.Vector([x, y]).norm()
    t = r
    if -y > r * c:
        t = ti.abs(x) * s - y * c
    return t


@ti.func
def _box(q, half):
    # Untyped: `half` is a compile-time ti.Vector attribute, not a traced value.
    d = ti.abs(q) - half
    return ti.max(d, 0.0).norm() + ti.min(ti.max(d.x, ti.max(d.y, d.z)), 0.0)


@ti.func
def _cut(d: ti.f32, p: ti.math.vec3, on: ti.template()) -> ti.f32:
    """Quarter-section cutaway: remove the x > 0, z > 0 quadrant (towards
    the camera)."""
    out = d
    if ti.static(on):
        out = ti.max(d, ti.min(p.x, p.z))
    return out


@ti.func
def _ring(dr: ti.f32, h: ti.f32, half_h) -> ti.f32:
    """Exact distance to a solid of revolution with a rectangular section:
    `dr` is the signed radial distance off its wall (r - radius for a
    cylinder, |r - mid| - half_wall for a ring), `h` the axial offset from
    its middle."""
    d = ti.Vector([dr, ti.abs(h) - half_h])
    return ti.min(ti.max(d.x, d.y), 0.0) + ti.max(d, 0.0).norm()


@ti.data_oriented
class BracketSkin(GeometryObject):
    """The printed bracket minus its lattice: outer solid, bearing bore and
    bolt holes, hollowed by the same boxes the lattice zones fill.

    `direct_sdf = True` sends it through the renderer's direct `.SDF(p)`
    dispatch (see SceneRenderer._is_grid_backed): analytic, never baked,
    and it doesn't need the object's one CSG slot. Every dimension is a
    Python float, folded into the kernel as a constant.
    """

    direct_sdf = True

    def __init__(self, spec: _Spec, **kwargs):
        super().__init__(**kwargs)
        s = spec
        self.center = ti.Vector([0.0, 0.0, 0.0])
        self.axis_y, self.bore_r, self.boss_r = s.axis_y, s.bore_r, s.boss_r
        self.depth, self.roof = s.depth, s.roof
        self.c, self.s = s.c, s.s
        # Inner (window) and outer faces of the legs, as offsets along
        # their normal (sin, cos), folded about X = 0.
        self.inner_off = s.apex * s.c
        self.outer_off = s.apex * s.c + s.leg_w
        self.plate_t, self.plate_hx, self.plate_hz = s.plate_t, s.plate_hx, s.plate_hz
        self.corner_r = s.corner_r
        self.bolt_x, self.bolt_z, self.bolt_r = s.bolt_x, s.bolt_z, s.bolt_r
        self.window_round, self.plate_fillet, self.boss_fillet = (
            s.window_round, s.plate_fillet, s.boss_fillet)
        self.cutaway = 1 if s.cutaway else 0
        # Cavities: the plate's box, and the right leg's box (the left is
        # its mirror image), in the same frame as the lattice zone boxes.
        self.pc_center = ti.Vector([0.0, 0.5 * s.plate_t, 0.0])
        self.pc_half = ti.Vector([s.cav_hx, 0.5 * s.plate_t - s.skin, s.plate_hz - s.skin])
        lc, lh, la = s.leg_cavity(+1)
        self.lc_center = ti.Vector([lc[0], lc[1], 0.0])
        self.lc_half = ti.Vector(list(lh))
        self.lc_cos, self.lc_sin = math.cos(la), math.sin(la)
        # Local AABB for the BVH (offset by `center`).
        self.bounds_min = (-s.plate_hx - 0.5, -0.5, -s.plate_hz - 0.5)
        self.bounds_max = (s.plate_hx + 0.5, s.top + 0.5, s.plate_hz + 0.5)

    @ti.func
    def _cavity(self, p: ti.math.vec3) -> ti.f32:
        plate = _box(p - self.pc_center, self.pc_half)
        # Fold the left leg onto the right; then rotate into the box frame.
        q = ti.Vector([ti.abs(p.x), p.y, p.z]) - self.lc_center
        local = ti.Vector([self.lc_cos * q.x + self.lc_sin * q.y,
                           -self.lc_sin * q.x + self.lc_cos * q.y, q.z])
        return ti.min(plate, _box(local, self.lc_half))

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        ax = ti.abs(p.x)
        az = ti.abs(p.z)
        y = p.y - self.axis_y  # height relative to the bearing axis

        # Base plate: rounded in plan, on the bed.
        qx = ti.max(ax - self.plate_hx + self.corner_r, 0.0)
        qz = ti.max(az - self.plate_hz + self.corner_r, 0.0)
        plan = ti.Vector([qx, qz]).norm() - self.corner_r \
            + ti.min(ti.max(ax - self.plate_hx, az - self.plate_hz) + self.corner_r, 0.0)
        plate = ti.max(plan, p.y - self.plate_t)

        # Legs: the A between the outer faces, minus the window under the
        # inner faces. Both lean at the print angle, so the inner faces,
        # which face down, print without support. The window's two lower
        # corners are rounded; its apex is left sharp, since a rounded apex
        # is a flat ceiling.
        a_frame = ti.max(ax * self.s + p.y * self.c - self.outer_off, az - self.depth)
        window = _smooth_max(ax * self.s + p.y * self.c - self.inner_off,
                             self.plate_t - p.y, self.window_round)
        legs = ti.max(a_frame, -window)

        # Boss: a disc with a keel at the print angle under it, so its
        # underside never goes flatter than the legs.
        boss = ti.max(_teardrop_r(y, p.x, self.c, self.s) - self.boss_r, az - self.depth)

        solid = _smooth_min(plate, _smooth_min(legs, boss, self.boss_fillet), self.plate_fillet)

        # Bearing bore: a teardrop pointing up, truncated 2 mm over the
        # circle. The bearing sits on the round lower part; the flat is a
        # ~7 mm bridge, which any printer spans.
        bore = ti.max(_teardrop_r(-y, p.x, self.c, self.s) - self.bore_r, y - self.roof)
        # Bolt clearance holes: vertical, so they need nothing.
        holes = ti.Vector([ax - self.bolt_x, az - self.bolt_z]).norm() - self.bolt_r
        d = ti.max(solid, -ti.min(bore, holes))

        # Hollow it out: what's left is the skin round the lattice zones.
        d = ti.max(d, -self._cavity(p))

        if ti.static(self.cutaway):
            # Remove the quarter x > 0, z > 0 (towards the camera).
            d = ti.max(d, ti.min(p.x, p.z))
        # Nothing below the bed.
        return ti.max(d, -p.y)


# ── Lattice core ─────────────────────────────────────────────────────────────

@ti.data_oriented
class BracketCore(GeometryObject):
    """The lattice inside the skin's cavities, as one analytic SDF: a dense
    Schwarz-D in the plate's cavity box and a graded Gyroid in the leg
    cavity boxes (the left leg folded onto the right about x = 0).

    Each box is the skin's own cavity grown 0.3 mm into the skin, so core
    and skin bond with no seam and the lattice never pokes out. Both
    lattices are locked to world space, so they run on unbroken where the
    leg cavities open into the plate's.

    The Gyroid's wall thickness is graded in closed form: `sparse_mult` x
    `leg_thickness` mid-span, rising to 2 x `leg_thickness` at the load
    points (each leg's foot on the plate and its head under the boss),
    over a Gaussian of `load_radius` mm in XY.
    """

    direct_sdf = True

    def __init__(self, spec: _Spec, leg_period, leg_thickness, plate_period,
                 plate_thickness, sparse_mult, load_radius, **kwargs):
        super().__init__(**kwargs)
        s = spec
        g = 0.3  # grown into the skin
        self.center = ti.Vector([0.0, 0.0, 0.0])
        self.pc_center = ti.Vector([0.0, 0.5 * s.plate_t, 0.0])
        self.pc_half = ti.Vector([s.cav_hx + g, 0.5 * s.plate_t - s.skin + g, s.plate_hz - s.skin + g])
        lc, lh, la = s.leg_cavity(+1)
        self.lc_center = ti.Vector([lc[0], lc[1], 0.0])
        self.lc_half = ti.Vector([h + g for h in lh])
        self.lc_cos, self.lc_sin = math.cos(la), math.sin(la)
        # Load points on the right leg's midline, in XY.
        self.foot = ti.Vector(list(s.leg_point(s.plate_t)))
        self.head = ti.Vector(list(s.leg_point(s.leg_y1)))
        self.k_plate = 2.0 * math.pi / plate_period
        self.k_leg = 2.0 * math.pi / leg_period
        self.t_plate = plate_thickness
        self.t_base = sparse_mult * leg_thickness
        self.t_rise = (2.0 - sparse_mult) * leg_thickness
        self.inv_2r2 = 1.0 / (2.0 * load_radius ** 2)
        self.cutaway = bool(s.cutaway)
        # Local AABB for the BVH (offset by `center`): the plate cavity
        # spans the legs' X and Z, and they stop below the bearing axis.
        self.bounds_min = (-s.cav_hx - 0.5, s.skin - 0.5, -s.plate_hz)
        self.bounds_max = (s.cav_hx + 0.5, s.axis_y, s.plate_hz)

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        # TPMS walls: distance = (|level set| - t) / (1.5 k), as in
        # advanced_rocket_engine.py. The level set's gradient is about
        # k * sqrt(2) on the surface.
        q = p * self.k_plate
        schwarz_d = (ti.sin(q.x) * ti.sin(q.y) * ti.sin(q.z) + ti.sin(q.x) * ti.cos(q.y) * ti.cos(q.z)
                     + ti.cos(q.x) * ti.sin(q.y) * ti.cos(q.z) + ti.cos(q.x) * ti.cos(q.y) * ti.sin(q.z))
        plate = ti.max(_box(p - self.pc_center, self.pc_half),
                       (ti.abs(schwarz_d) - self.t_plate) / (1.5 * self.k_plate))

        # Legs: fold the left onto the right, then rotate into the box frame.
        f = ti.Vector([ti.abs(p.x), p.y, p.z]) - self.lc_center
        local = ti.Vector([self.lc_cos * f.x + self.lc_sin * f.y,
                           -self.lc_sin * f.x + self.lc_cos * f.y, f.z])
        r = p * self.k_leg
        gyroid = (ti.sin(r.x) * ti.cos(r.y) + ti.sin(r.y) * ti.cos(r.z)
                  + ti.sin(r.z) * ti.cos(r.x))
        xy = ti.Vector([ti.abs(p.x), p.y])
        d2 = ti.min((xy - self.foot).norm_sqr(), (xy - self.head).norm_sqr())
        t = self.t_base + self.t_rise * ti.exp(-d2 * self.inv_2r2)
        legs = ti.max(_box(local, self.lc_half), (ti.abs(gyroid) - t) / (1.5 * self.k_leg))

        return _cut(ti.min(plate, legs), p, self.cutaway)


# ── Reference parts (not printed) ────────────────────────────────────────────

@ti.data_oriented
class BearingAndShaft(GeometryObject):
    """The 608 bearing's races and the 8 mm shaft through it. The bearing
    (7 mm wide) sits flush with the bracket's front face."""

    direct_sdf = True

    def __init__(self, spec: _Spec, **kwargs):
        super().__init__(**kwargs)
        self.center = ti.Vector([0.0, 0.0, 0.0])
        self.axis_y = spec.axis_y
        self.z_b = spec.depth - 3.5
        # Races as (mid radius, half wall): outer 1.8 mm, inner 2 mm.
        self.outer = (spec.bore_r - 0.9, 0.9)
        self.inner = (5.0, 1.0)
        z0, z1 = -spec.depth - 7.0, spec.depth + 23.0
        self.shaft_mid, self.shaft_half = 0.5 * (z0 + z1), 0.5 * (z1 - z0)
        self.cutaway = bool(spec.cutaway)
        R = spec.bore_r + 0.5
        self.bounds_min = (-R, spec.axis_y - R, z0 - 0.5)
        self.bounds_max = (R, spec.axis_y + R, z1 + 0.5)

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        r = ti.Vector([p.x, p.y - self.axis_y]).norm()
        h = p.z - self.z_b
        races = ti.min(_ring(ti.abs(r - self.outer[0]) - self.outer[1], h, 3.5),
                       _ring(ti.abs(r - self.inner[0]) - self.inner[1], h, 3.5))
        shaft = _ring(r - 4.0, p.z - self.shaft_mid, self.shaft_half)
        return _cut(ti.min(races, shaft), p, self.cutaway)


@ti.data_oriented
class ShieldAndScrews(GeometryObject):
    """The bearing's black shield, and four M5 socket-head cap screws in
    the bolt holes (folded into one quadrant). Only the shield is cut away."""

    direct_sdf = True

    def __init__(self, spec: _Spec, **kwargs):
        super().__init__(**kwargs)
        self.center = ti.Vector([0.0, 0.0, 0.0])
        self.axis_y = spec.axis_y
        self.z_b = spec.depth - 3.5
        self.bolt = ti.Vector([spec.bolt_x, spec.bolt_z])
        self.plate_t = spec.plate_t
        self.cutaway = bool(spec.cutaway)
        hx, hz = spec.bolt_x + 4.75, spec.bolt_z + 4.75
        self.bounds_min = (-hx, -0.5, -hz)
        self.bounds_max = (hx, spec.axis_y + 9.8, hz)

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        # Shield: the annulus between the races, 6.4 mm wide.
        r = ti.Vector([p.x, p.y - self.axis_y]).norm()
        shield = _cut(_ring(ti.abs(r - 7.6) - 1.7, p.z - self.z_b, 3.2), p, self.cutaway)

        # Screws: 8.5 mm head, 5 mm tall, on a 5 mm shank through the plate,
        # with a 4 mm hex socket 3 mm deep.
        a = ti.Vector([ti.abs(p.x), ti.abs(p.z)]) - self.bolt
        rs = a.norm()
        y_head = p.y - self.plate_t
        head = _ring(rs - 4.25, y_head - 2.5, 2.5)
        hexr = ti.max(ti.abs(a.x), 0.5 * ti.abs(a.x) + 0.866 * ti.abs(a.y)) - 2.0
        head = ti.max(head, -ti.max(hexr, 2.0 - y_head))
        shank = _ring(rs - 2.5, p.y - 0.5 * self.plate_t, 0.5 * self.plate_t)
        # The screws stay whole: the front-right one lies wholly inside the
        # cut-away quarter, and its head shows the hole it sits in.
        return ti.min(shield, ti.min(head, shank))


# ── Builders ─────────────────────────────────────────────────────────────────

def build_bracket_objects(
    axis_height: float = 70.0,
    bore_d: float = 22.0,           # 608 bearing outside diameter
    boss_wall: float = 8.0,
    leg_width: float = 16.0,
    frame_depth: float = 28.0,      # legs and boss, along the bearing axis
    plate_size: tuple = (116.0, 44.0),
    plate_thickness: float = 12.0,
    bolt_d: float = 5.5,            # M5 clearance
    bolt_pitch: tuple = (100.0, 28.0),
    skin: float = 1.6,              # four 0.4 mm perimeters
    self_supporting_deg: float = 45.0,
    leg_period: float = 8.0,
    leg_thickness: float = 0.5,
    plate_period: float = 6.0,
    plate_thickness_lattice: float = 0.7,
    sparse_mult: float = 0.55,
    load_radius: float = 7.0,
    cutaway: bool = True,
    references: bool = True,
):
    """Build the bracket. Returns (objects, spec): the skin, the core and,
    with `references`, the steel and black reference parts."""
    spec = _spec(axis_height, bore_d, boss_wall, leg_width, frame_depth, plate_size,
                 plate_thickness, bolt_d, bolt_pitch, skin, self_supporting_deg, cutaway)

    skin_obj = BracketSkin(spec, name="Bracket skin", info={"role": "Printed skin"})
    skin_obj.material = SKIN
    core = BracketCore(spec, leg_period, leg_thickness, plate_period, plate_thickness_lattice,
                       sparse_mult, load_radius, name="Lattice core",
                       info={"role": "Printed infill"})
    core.material = LATTICE
    objects = [skin_obj, core]

    if references:
        steel = BearingAndShaft(spec, name="608 bearing races + 8 mm shaft")
        steel.material = STEEL
        black = ShieldAndScrews(spec, name="Bearing shield + M5 screws")
        black.material = BLACK_OXIDE
        for r in (steel, black):
            # Not part of the print: skipped by the overhang overlay and by
            # `with scene.printed_only():` (mesh export, printability checks).
            r.printed = False
            objects.append(r)
    return objects, spec


def build_scene(*, headless: bool = False, res: tuple = (1280, 720),
                show_controls: bool = True, overhang: bool = True, **geometry) -> Scene:
    """The interactive scene, or a headless one for renders. Extra keyword
    arguments go to build_bracket_objects()."""
    self_supporting = geometry.get("self_supporting_deg", 45.0)
    objects, spec = build_bracket_objects(**geometry)

    build_volume = BuildVolume(
        center=[0.0, 60.0, 0.0],
        size=[180.0, 120.0, 120.0],   # floor (the bed) at Y = 0
        self_supporting_angle_deg=self_supporting,
        layer_height=0.2,
    )
    camera = Camera(pos=CAMERA_POS, target=(0.0, 0.42 * spec.top, 0.0))
    scene = Scene(
        name="AM Showcase: Bearing Bracket",
        res=res,
        camera=camera,
        build_volume=build_volume,
        theme="Classic",
        show_controls=show_controls,
        objects=objects,
        headless=headless,
    )
    # Overhang overlay: printed faces steeper than the limit get painted.
    # Expect it on the lattice's own tiny ceilings and the plate cavity's
    # roof (bridged over the lattice every few mm), not on the exterior.
    scene.show_overhang = overhang
    scene.overhang_overlay_alpha = 0.6
    return scene


if __name__ == "__main__":
    build_scene().start()
