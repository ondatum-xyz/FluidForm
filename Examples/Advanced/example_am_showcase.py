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
    angle, the housing hangs from a keel at the same angle, and the
    lightening window between the legs has a pointed (unfilleted) apex.
    The bearing seat is plain round, as a bearing needs; its crown is a
    22 mm arch, which bridges without support.
  - Four objects, one per material, each a custom `direct_sdf` part with
    its own bounds_min / bounds_max and the front-right cutaway built into
    its SDF. Few objects with much detail each compile and trace far
    faster than many library objects joined by CSG.
  - A closed skin: `BracketSkin` is the part's outer solid minus the same
    solid shrunk by the skin thickness, so the skin is one even wall all
    over, round the bore too, and the lattice fills the plate, the legs
    and the bearing housing right up to it. Pads round the bolt holes,
    under the screw heads, stay solid.
  - Load-graded infill (`BracketCore`): one Gyroid through the whole
    cavity, its wall thickness a closed-form function of the distance to
    the nearest load (the bearing seat, the legs' feet, the bolts), so it
    is dense where the load goes in and sparse in between.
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
  lattice_period / lattice_thickness   the Gyroid's cell and wall
  sparse_mult        wall thickness far from every load, as a multiple of
                     lattice_thickness (rises to 2x at the loads)
  load_radius        how far the thickening reaches round each load
  cutaway            cut away the front-right quarter to show the core
  references         add the bearing, shaft and screws
CAMERA_POS (module level) sets the view.

Run:
    python Examples/Advanced/example_am_showcase.py

Startup: about 9 s on a cold kernel cache (was 39 s with 17 library
objects), about 1.2 s once cached; about 36 ms a frame at 1280x720 in
Direct mode.

The geometry lives in build_bracket_objects() / build_scene() so it can be
reused headlessly, e.g. build_scene(headless=True, res=(640, 360)).
"""

import math
from dataclasses import dataclass

import taichi as ti

from fluidform.geometry_object import GeometryObject, Material
from fluidform.scene_renderer import BuildVolume, Camera, Scene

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
    pad_r: float        # solid pad round each bolt hole, under the screw head
    skin: float
    window_round: float
    plate_fillet: float
    boss_fillet: float
    cutaway: bool

    @property
    def leg_mid(self) -> float:
        # The right leg is the band apex*c <= x*s + y*c <= apex*c + leg_w;
        # this is its midline's offset.
        return self.apex * self.c + 0.5 * self.leg_w

    def leg_point(self, y):
        """Right leg midline at height y."""
        return ((self.leg_mid - y * self.c) / self.s, y)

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
    if apex < plate_thickness + 8.0:
        raise ValueError("axis_height too low for a window between the legs")
    bolt_r = bolt_d / 2.0
    return _Spec(axis_y=axis_height, bore_r=bore_r, boss_r=boss_r, depth=frame_depth / 2.0,
                 c=c, s=s, apex=apex, leg_w=leg_width, plate_t=plate_thickness,
                 plate_hx=plate_size[0] / 2.0, plate_hz=plate_size[1] / 2.0, corner_r=6.0,
                 bolt_x=bolt_pitch[0] / 2.0, bolt_z=bolt_pitch[1] / 2.0, bolt_r=bolt_r,
                 pad_r=bolt_r + 2.0 * skin + 1.0, skin=skin, window_round=4.0,
                 plate_fillet=4.0, boss_fillet=3.0, cutaway=cutaway)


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
    Lipschitz 1, like a radius."""
    r = ti.Vector([x, y]).norm()
    t = r
    if -y > r * c:
        t = ti.abs(x) * s - y * c
    return t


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
    """The printed bracket minus its lattice: the outer solid with the
    bearing bore and bolt holes, hollowed by `cavity()`, which is the same
    solid shrunk by `skin` all round. So the skin is a uniform wall
    everywhere, round the bore too, and the lattice (`BracketCore`) fills
    the plate, the legs and the boss alike. Only a pad round each bolt hole,
    under the screw head, stays solid.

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
        self.depth = s.depth
        self.c, self.s = s.c, s.s
        # Inner (window) and outer faces of the legs, as offsets along
        # their normal (sin, cos), folded about X = 0.
        self.inner_off = s.apex * s.c
        self.outer_off = s.apex * s.c + s.leg_w
        self.plate_t, self.plate_hx, self.plate_hz = s.plate_t, s.plate_hx, s.plate_hz
        self.corner_r = s.corner_r
        self.bolt_x, self.bolt_z, self.bolt_r, self.pad_r = s.bolt_x, s.bolt_z, s.bolt_r, s.pad_r
        self.skin = s.skin
        self.window_round, self.plate_fillet, self.boss_fillet = (
            s.window_round, s.plate_fillet, s.boss_fillet)
        self.cutaway = bool(s.cutaway)
        # Local AABB for the BVH (offset by `center`).
        self.bounds_min = (-s.plate_hx - 0.5, -0.5, -s.plate_hz - 0.5)
        self.bounds_max = (s.plate_hx + 0.5, s.top + 0.5, s.plate_hz + 0.5)

    @ti.func
    def outer(self, p: ti.math.vec3) -> ti.f32:
        """The part's outer solid, before any holes."""
        ax = ti.abs(p.x)
        az = ti.abs(p.z)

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

        # Boss: a round housing with a keel at the print angle under it, so
        # its underside never goes flatter than the legs. (The bearing seat
        # inside it stays round.)
        boss = ti.max(_teardrop_r(p.y - self.axis_y, p.x, self.c, self.s) - self.boss_r, az - self.depth)

        solid = _smooth_min(plate, _smooth_min(legs, boss, self.boss_fillet), self.plate_fillet)
        return ti.max(solid, -p.y)  # nothing below the bed

    @ti.func
    def _bore(self, p: ti.math.vec3) -> ti.f32:
        # A plain round seat for the bearing. Its crown is the one overhang
        # on the part: a 22 mm arch, which bridges without support.
        return ti.Vector([p.x, p.y - self.axis_y]).norm() - self.bore_r

    @ti.func
    def _bolt_r(self, p: ti.math.vec3) -> ti.f32:
        return ti.Vector([ti.abs(p.x) - self.bolt_x, ti.abs(p.z) - self.bolt_z]).norm()

    @ti.func
    def cavity(self, p: ti.math.vec3) -> ti.f32:
        """Where the lattice goes: the outer solid shrunk by the skin, a
        skin clear of the bore, and clear of each bolt's solid pad."""
        d = ti.max(self.outer(p) + self.skin, self.skin - self._bore(p))
        return ti.max(d, self.pad_r - self._bolt_r(p))

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        holes = ti.min(self._bore(p), self._bolt_r(p) - self.bolt_r)
        d = ti.max(ti.max(self.outer(p), -holes), -self.cavity(p))
        return _cut(d, p, self.cutaway)


# ── Lattice core ─────────────────────────────────────────────────────────────

@ti.data_oriented
class BracketCore(GeometryObject):
    """The lattice: one Gyroid filling the skin's whole cavity (grown 0.3 mm
    into the skin, so they bond with no seam and the lattice never pokes
    out), its wall thickness graded by how close it is to a load path.

    Graded in closed form: `sparse_mult` x `lattice_thickness` far from the
    loads, rising to 2 x `lattice_thickness` over a Gaussian of
    `load_radius` mm round each load: the bearing seat (whose load comes
    down both sides of the bore into the legs), each leg's foot on the
    plate, and each bolt. One lattice type, denser where the load is.
    """

    direct_sdf = True

    def __init__(self, skin: BracketSkin, spec: _Spec, lattice_period, lattice_thickness,
                 sparse_mult, load_radius, **kwargs):
        super().__init__(**kwargs)
        s = spec
        self.host = skin
        self.center = ti.Vector([0.0, 0.0, 0.0])
        self.axis_y, self.bore_r = s.axis_y, s.bore_r
        self.bolt = ti.Vector([s.bolt_x, s.bolt_z])
        self.foot = ti.Vector(list(s.leg_point(s.plate_t)))  # right leg's, in XY
        self.k = 2.0 * math.pi / lattice_period
        self.t_base = sparse_mult * lattice_thickness
        self.t_rise = (2.0 - sparse_mult) * lattice_thickness
        self.inv_2r2 = 1.0 / (2.0 * load_radius ** 2)
        self.cutaway = bool(s.cutaway)
        self.bounds_min = skin.bounds_min
        self.bounds_max = (skin.bounds_max[0], s.top, skin.bounds_max[2])

    @ti.func
    def load_distance(self, p: ti.math.vec3) -> ti.f32:
        """Distance to the nearest load: the bearing seat, a leg's foot (in
        XY: each acts along the whole depth) or a bolt's axis."""
        seat = ti.abs(ti.Vector([p.x, p.y - self.axis_y]).norm() - self.bore_r)
        foot = (ti.Vector([ti.abs(p.x), p.y]) - self.foot).norm()
        bolt = (ti.Vector([ti.abs(p.x), ti.abs(p.z)]) - self.bolt).norm()
        return ti.min(seat, ti.min(foot, bolt))

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        q = p * self.k
        gyroid = (ti.sin(q.x) * ti.cos(q.y) + ti.sin(q.y) * ti.cos(q.z)
                  + ti.sin(q.z) * ti.cos(q.x))
        d = self.load_distance(p)
        t = self.t_base + self.t_rise * ti.exp(-d * d * self.inv_2r2)
        # Distance = (|level set| - t) / (1.5 k), as in
        # advanced_rocket_engine.py: the gradient is about k * sqrt(2) on
        # the surface. World-locked, so it runs on unbroken from plate to
        # legs to boss.
        lattice = (ti.abs(gyroid) - t) / (1.5 * self.k)
        return _cut(ti.max(self.host.cavity(p) - 0.3, lattice), p, self.cutaway)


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
    lattice_period: float = 7.0,
    lattice_thickness: float = 0.55,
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
    core = BracketCore(skin_obj, spec, lattice_period, lattice_thickness, sparse_mult, load_radius, name="Lattice core",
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
