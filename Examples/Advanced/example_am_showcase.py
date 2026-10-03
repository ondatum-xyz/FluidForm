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
  - A closed skin: the custom `BracketSkin` is the part's outer solid
    minus an inner cavity, so the lattice is fully enclosed, while the bolt
    lugs and the load node under the bearing stay solid (100% infill)
  - Variable-density infill, two ways:
      * zones: a dense Schwarz-D lattice in the base plate, which carries
        the bolt preload, and a sparser Gyroid in the legs
      * a field: the leg Gyroid is `set_field_driven()` by a
        PointCloudField seeded from the load points (leg feet and heads),
        so its walls thicken toward the joints and thin out mid-span
  - Each lattice zone is a library Box intersected with a library lattice,
    using each object's one CSG slot; the boxes are exactly the skin's
    cavity, so the lattice fills it with no gaps and never pokes out
  - Reference objects with `printed = False` (bearing, shaft, cap screws):
    left out of the overhang check and of `with scene.printed_only():`

Key parameters (build_bracket_objects)
--------------------------------------
  axis_height        bearing axis height above the bed (mm)
  bore_d / boss_wall bearing seat diameter and the wall round it
  leg_width          in-plane width of each leg
  skin               solid wall round the lattice core
  self_supporting_deg  the printer's limit, from vertical (BuildVolume's
                     convention); slopes are designed 5 deg inside it
  leg_period / leg_thickness     graded Gyroid in the legs
  plate_period / plate_thickness dense Schwarz-D in the base plate
  sparse_mult        field multiplier on the leg Gyroid's wall thickness
                     mid-span (rises to the 2.0 cap at the joints)
  cutaway            cut away the front-right quarter to show the core

Run:
    python Examples/Advanced/example_am_showcase.py

Expected startup: about a minute of cold Taichi compile on first run (one
custom analytic SDF plus a handful of primitive and lattice types), a few
seconds once Taichi's offline cache is warm.

The geometry lives in build_bracket_objects() / build_scene() so it can be
reused headlessly, e.g. build_scene(headless=True, res=(640, 360)).
"""

import math
from dataclasses import dataclass, replace

import numpy as np
import taichi as ti

from fluidform.Field import PointCloudField
from fluidform.GeometryObject import GeometryObject, Material
from fluidform.Infills import Gyroid, SchwarzD
from fluidform.Primitives import Box, Cylinder, Pipe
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
SHIELD = Material(color=ti.Vector([0.15, 0.15, 0.16]), alpha=1.0, metallic=0.0,
                  roughness=0.5, ior=1.45)

# Printed slopes are this much steeper than the printer's limit, so none of
# them sits right on the threshold (same margin as main.py).
_OVERHANG_MARGIN_DEG = 5.0

# Quaternion turning a Y-axis primitive (Cylinder, Pipe) onto the Z axis.
_Y_TO_Z = ti.Vector([math.sin(math.pi / 4), 0.0, 0.0, math.cos(math.pi / 4)])


def _quat_z(theta):
    """xyzw quaternion for a rotation of `theta` about world Z."""
    return ti.Vector([0.0, 0.0, math.sin(theta / 2), math.cos(theta / 2)])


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


# ── Variable-density field ───────────────────────────────────────────────────

def _load_field(spec, sigma=3.0, load_radius=7.0, peak_weight=4):
    """A PointCloudField that's flat over the part and rises round the load
    points: where each leg meets the plate and the load node.

    Points sit on a regular grid at spacing sigma, so their Gaussians sum
    to a smooth, near-constant field. Near a load point each grid point is
    repeated (up to 1 + peak_weight times), which raises the field there
    smoothly. Returns (field, baseline) where baseline is the field's
    value mid-leg, away from every load point.
    """
    # The field's cells must be >= 2 sigma: it only gathers points from the
    # 3x3x3 neighbouring cells, so this keeps every point within 3 sigma.
    cell = 2.0 * sigma
    lo = np.array([-spec.cav_hx - 3 * cell, -2 * cell, -spec.plate_hz - 2 * cell])
    res = np.ceil((np.array([spec.cav_hx + 3 * cell, spec.leg_y1 + 3 * cell,
                             spec.plate_hz + 2 * cell]) - lo) / cell).astype(int)
    hi = lo + res * cell

    axes = [np.arange(lo[i] + 0.5 * sigma, hi[i], sigma) for i in range(3)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)

    # Load points in XY; each acts along the whole depth (Z).
    feet = spec.leg_point(spec.plate_t)
    heads = spec.leg_point(spec.leg_y1)
    loads = np.array([[feet[0], feet[1]], [-feet[0], feet[1]],
                      [heads[0], heads[1]], [-heads[0], heads[1]]])
    d2 = ((grid[:, None, :2] - loads[None]) ** 2).sum(-1).min(1)
    weight = 1 + np.rint(peak_weight * np.exp(-d2 / (2 * load_radius ** 2))).astype(int)
    pts = np.repeat(grid, weight, axis=0).astype(np.float32)

    field = PointCloudField(res=tuple(int(r) for r in res), bounds_min=tuple(lo),
                            bounds_max=tuple(hi), sigma=sigma, max_points=len(pts))
    points = ti.Vector.field(3, dtype=ti.f32, shape=len(pts))
    points.from_numpy(pts)
    field.update_field(points, len(pts))

    mid = spec.leg_point(0.5 * (spec.plate_t + spec.leg_y1))
    idx = ((np.array([mid[0], mid[1], 0.0]) - lo) / cell).astype(int)
    baseline = float(field.field.to_numpy()[tuple(idx)])
    return field, baseline


# ── Builders ─────────────────────────────────────────────────────────────────

def _zone(center, half, lattice, angle=0.0, name=""):
    """One lattice zone: a Box (the cavity, or a cut-away part of it)
    intersected with a lattice. Uses the Box's one CSG slot."""
    box = Box(center=ti.Vector(list(center)), bounds=ti.Vector(list(half)),
              orientation=_quat_z(angle), name=name)
    zone = box.intersection(lattice, k=0.0)
    zone.material = LATTICE
    return zone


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
    cutaway: bool = True,
    references: bool = True,
):
    """Build the bracket. Returns (objects, field, field_strength, spec).

    field_strength scales the PointCloudField so the leg Gyroid's wall
    thickness multiplier is `sparse_mult` mid-span; Scene clamps the
    multiplier to [0.1, 2.0], so it tops out at 2.0 near the joints.
    """
    spec = _spec(axis_height, bore_d, boss_wall, leg_width, frame_depth, plate_size,
                 plate_thickness, bolt_d, bolt_pitch, skin, self_supporting_deg, cutaway)

    skin_obj = BracketSkin(spec, name="Bracket skin", info={"role": "Printed skin"})
    skin_obj.material = SKIN
    objects = [skin_obj]

    # Lattice zones. Each box is exactly a skin cavity (grown 0.3 mm into
    # the skin so they bond with no seam), or the part of one left by the
    # cutaway. Every lattice is phase-locked to world space, so the pieces
    # of one cavity join up seamlessly.
    g = 0.3
    ph = spec.plate_t * 0.5
    pz = spec.plate_hz - spec.skin
    plate_hy = ph - spec.skin + g
    lattices_plate = lambda: SchwarzD(period=plate_period, thickness=plate_thickness_lattice)
    if cutaway:
        objects.append(_zone((0.0, ph, -0.5 * (pz + g)), (spec.cav_hx + g, plate_hy, 0.5 * (pz + g)),
                             lattices_plate(), name="Plate core (rear)"))
        objects.append(_zone((-0.5 * (spec.cav_hx + g), ph, 0.5 * (pz + g)),
                             (0.5 * (spec.cav_hx + g), plate_hy, 0.5 * (pz + g)),
                             lattices_plate(), name="Plate core (front left)"))
    else:
        objects.append(_zone((0.0, ph, 0.0), (spec.cav_hx + g, plate_hy, pz + g),
                             lattices_plate(), name="Plate core"))

    for side in (+1, -1):
        center, half, angle = spec.leg_cavity(side)
        half = (half[0] + g, half[1] + g, half[2] + g)
        if cutaway and side > 0:
            # Right leg: rear half only. (The left leg ends short of the
            # centre plane, so it's never in the cut-away quarter.)
            center = (center[0], center[1], -0.5 * half[2])
            half = (half[0], half[1], 0.5 * half[2])
        gyroid = Gyroid(period=leg_period, thickness=leg_thickness).set_field_driven()
        objects.append(_zone(center, half, gyroid, angle,
                             name=f"{'Right' if side > 0 else 'Left'} leg core"))

    if references:
        objects += _reference_objects(spec)

    field, baseline = _load_field(spec)
    return objects, field, sparse_mult / max(baseline, 1e-6), spec


def _reference_objects(spec):
    """Bearing, shaft and cap screws: there to check fit, not printed."""
    refs = []
    y = spec.axis_y
    z_b = spec.depth - 3.5  # 7 mm wide bearing, flush with the front face
    for name, radius, thick, height, mat in (
        ("608 outer race", spec.bore_r - 0.9, 1.8, 7.0, STEEL),
        ("608 shield", 7.6, 3.4, 6.4, SHIELD),
        ("608 inner race", 5.0, 2.0, 7.0, STEEL),
    ):
        refs.append(Pipe(height=height, radius=radius, thickness=thick,
                         center=ti.Vector([0.0, y, z_b]), orientation=_Y_TO_Z, name=name))
        refs[-1].material = mat
    shaft = Cylinder(radius=4.0, height=2.0 * spec.depth + 30.0,
                     center=ti.Vector([0.0, y, 8.0]), orientation=_Y_TO_Z, name="8 mm shaft")
    shaft.material = STEEL
    refs.append(shaft)

    # M5 socket-head cap screws in the bolt holes.
    for sx in (-1, 1):
        for sz in (-1, 1):
            x, z = sx * spec.bolt_x, sz * spec.bolt_z
            head = Cylinder(radius=4.25, height=5.0, center=ti.Vector([x, spec.plate_t + 2.5, z]),
                            name="M5 screw head")
            shank = Cylinder(radius=2.5, height=spec.plate_t, center=ti.Vector([x, 0.5 * spec.plate_t, z]),
                             name="M5 screw shank")
            head.material = shank.material = BLACK_OXIDE
            refs += [head, shank]

    for r in refs:
        # Not part of the print: skipped by the overhang overlay and by
        # `with scene.printed_only():` (mesh export, printability checks).
        r.printed = False
    return refs


def build_scene(*, headless: bool = False, res: tuple = (1280, 720),
                show_controls: bool = True, overhang: bool = True, **geometry) -> Scene:
    """The interactive scene, or a headless one for renders. Extra keyword
    arguments go to build_bracket_objects()."""
    self_supporting = geometry.get("self_supporting_deg", 45.0)
    objects, field, strength, spec = build_bracket_objects(**geometry)

    build_volume = BuildVolume(
        center=[0.0, 60.0, 0.0],
        size=[180.0, 120.0, 120.0],   # floor (the bed) at Y = 0
        self_supporting_angle_deg=self_supporting,
        layer_height=0.2,
    )
    # From the cut-away side and above: the section through the bore, the
    # plate and the right leg, with the finished left half behind it.
    camera = Camera(pos=(104.0, 90.0, 146.0), target=(0.0, 34.0, 0.0))
    scene = Scene(
        name="AM Showcase: Bearing Bracket",
        res=res,
        camera=camera,
        build_volume=build_volume,
        theme="Classic",
        show_controls=show_controls,
        objects=objects,
        field=field,
        headless=headless,
    )
    scene.field_influence_strength[None] = strength
    # Overhang overlay: printed faces steeper than the limit get painted.
    # Expect it on the lattice's own tiny ceilings and the plate cavity's
    # roof (bridged over the lattice every few mm), not on the exterior.
    scene.show_overhang = overhang
    scene.overhang_overlay_alpha = 0.6
    return scene


if __name__ == "__main__":
    build_scene().start()
