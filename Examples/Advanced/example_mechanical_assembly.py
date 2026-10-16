"""
Advanced: Single-Stage Gearbox Assembly
=======================================
A parametric spur-gear reducer built as a multi-part mechanical assembly:
a cast-iron housing split at the shaft line, its lid lifted off in an
exploded layout, a steel pinion driving a bronze wheel, two stepped shafts
with parallel keys, four deep-groove ball bearings, and threaded flange
bolts. The front-right quarter of the housing and lid is cut away through
the pinion axis, so the gear mesh, the wheel's web and the bearings in
their bores are all on show.

What it demonstrates
--------------------
  - Parts derived from a few driving parameters. Centre distance, pitch,
    tip and root radii come from the module and tooth counts; the output
    shaft is sized from the input shaft by torque (d ~ ratio^(1/3)); the
    bearings and keys are looked up from (abridged) 62xx and ISO 6885
    tables by shaft diameter; the housing cavity, bearing bosses, split
    flange and bolt pattern are all placed from those. Change the module
    and the whole assembly follows.
  - True involute gear teeth from a closed-form polar SDF (no mesh, no
    grid bake), phased so the pinion and wheel actually interleave.
  - A custom `direct_sdf` GeometryObject subclass (as main.py does) for the
    multi-feature parts. The housing and lid are the SAME closed casting
    SDF, split by a half-space at the shaft line, so their bores, flange
    faces and bolt holes always line up. No part spends GeometryObject's
    one-CSG-op-per-object budget.
  - Stock `Thread` primitives (true helical ISO profiles) for the flange
    bolts and the oil-filler plug, evaluated inside one fasteners part
    together with their hex heads and nuts.

Driving parameters (build_gearbox_objects / build_scene keyword arguments)
--------------------------------------------------------------------------
  module          gear module, mm                          default 3.0
  pinion_teeth    input pinion tooth count                 default 14
  wheel_teeth     output wheel tooth count                 default 34
  input_shaft_d   input shaft / bearing bore, mm           default 20
  bolt            flange bolt thread designation           default "M8"
  explode         lid lift, mm (bolts lift twice this)     default 25
  cutaway         remove the front-right housing quarter   default True

Run:
    python Examples/Advanced/example_mechanical_assembly.py

Expected startup: under ten seconds of kernel compilation in the default
raster mode, even on a cold Taichi cache; about a second once cached. The
Ray Trace kernel compiles on first toggle into RT mode (~75 s cold).
"""

import math

import taichi as ti

from fluidform.geometry_object import GeometryObject
from fluidform.primitives import Thread, lookup_thread
from fluidform.scene_renderer import BuildVolume, Camera, Scene


# ═══════════════════════════════════════════════════════════════════════════
#  Catalogue data: what a designer would look up rather than compute.
# ═══════════════════════════════════════════════════════════════════════════

# 62xx deep-groove ball bearings: bore d -> (outer D, width B), mm.
BEARINGS_62XX = {
    10: (30, 9), 12: (32, 10), 15: (35, 11), 17: (40, 12), 20: (47, 14),
    25: (52, 15), 30: (62, 16), 35: (72, 17), 40: (80, 18), 45: (85, 19),
    50: (90, 20), 55: (100, 21), 60: (110, 22),
}

# ISO 6885 parallel keys: shaft d in (lo, hi] -> (width b, height h, shaft
# keyway depth t1), mm.
KEYS_ISO6885 = [
    (10, 12, 4, 4, 2.5), (12, 17, 5, 5, 3.0), (17, 22, 6, 6, 3.5),
    (22, 30, 8, 7, 4.0), (30, 38, 10, 8, 5.0), (38, 44, 12, 8, 5.0),
    (44, 50, 14, 9, 5.5), (50, 58, 16, 10, 6.0), (58, 65, 18, 11, 7.0),
]

PRESSURE_ANGLE = math.radians(20.0)

# Materials, as GeometryObject keyword arguments.
CAST_IRON = dict(color=(0.30, 0.31, 0.33), metallic=0.55, roughness=0.75)
SHAFT_STEEL = dict(color=(0.78, 0.78, 0.80), metallic=1.0, roughness=0.18)
PINION_STEEL = dict(color=(0.55, 0.56, 0.60), metallic=1.0, roughness=0.32)  # case-hardened, darker
BRONZE = dict(color=(0.80, 0.52, 0.24), metallic=1.0, roughness=0.35)
BEARING_STEEL = dict(color=(0.88, 0.88, 0.90), metallic=1.0, roughness=0.08)
KEY_STEEL = dict(color=(0.36, 0.36, 0.38), metallic=0.9, roughness=0.4)     # black-oxide
ZINC_PLATED = dict(color=(0.80, 0.82, 0.70), metallic=1.0, roughness=0.3)   # yellow-passivated bolts


def _bearing_for(d):
    if d not in BEARINGS_62XX:
        raise ValueError(f"no 62xx bearing with a {d} mm bore; pick one of {sorted(BEARINGS_62XX)}")
    return BEARINGS_62XX[d]


def _bearing_code(d):
    return "62" + {10: "00", 12: "01", 15: "02", 17: "03"}.get(d, f"{d // 5:02d}")


def _key_for(d):
    for lo, hi, b, h, t1 in KEYS_ISO6885:
        if lo < d <= hi:
            return b, h, t1
    raise ValueError(f"no ISO 6885 key for a {d} mm shaft")


def _involute(alpha):
    return math.tan(alpha) - alpha


# ═══════════════════════════════════════════════════════════════════════════
#  Design: every dimension, derived from the driving parameters.
# ═══════════════════════════════════════════════════════════════════════════

class _Design:
    """Plain-float dimensions of the whole assembly, mm. World axes: shafts
    along Z, the shaft line at height `ys`, the base on the bed at y = 0."""

    def __init__(self, module, pinion_teeth, wheel_teeth, input_shaft_d, bolt,
                 explode, cutaway):
        m = float(module)
        self.m = m
        self.explode = float(explode)
        self.cutaway = bool(cutaway)
        ratio = wheel_teeth / pinion_teeth
        self.ratio = ratio

        # Gears. Standard full-depth teeth: addendum m, dedendum 1.25 m.
        self.face = 8.0 * m
        self.gears = []
        for n in (pinion_teeth, wheel_teeth):
            rp = 0.5 * m * n
            self.gears.append(dict(
                n=n, rp=rp, rt=rp + m, rf=rp - 1.25 * m,
                rb=rp * math.cos(PRESSURE_ANGLE),
                # Half the tooth's angular thickness at the pitch circle
                # (pi m / 2 of arc), less a little backlash, plus inv(20 deg)
                # so psi(r) = psi0 - inv(alpha_r) is the involute flank.
                psi0=math.pi / (2 * n) - 0.04 * m / rp + _involute(PRESSURE_ANGLE),
            ))
        self.centre_distance = 0.5 * m * (pinion_teeth + wheel_teeth)

        # Shafts: torque scales by the ratio and shaft strength by d^3, so
        # the output shaft is the next catalogue bore above d_in * ratio^(1/3).
        d_in = int(input_shaft_d)
        d_out_min = d_in * ratio ** (1.0 / 3.0)
        d_out = min(d for d in BEARINGS_62XX if d >= d_out_min - 0.5)
        self.shafts = []
        for d in (d_in, d_out):
            D, B = _bearing_for(d)
            kb, kh, kt1 = _key_for(d)
            ball_d = 0.3 * (D - d)
            pitch_r = 0.25 * (D + d)
            self.shafts.append(dict(
                d=d, rs=0.5 * d, D=D, B=B,
                key_b=kb, key_h=kh, key_t1=kt1,
                key_t2=kh - kt1 + 0.3,            # hub keyway depth, 0.3 clearance
                ball_r=0.5 * ball_d, pitch_r=pitch_r,
                n_balls=int(2 * math.pi * pitch_r / (1.65 * ball_d)),
                boss_r=0.5 * D + 0.35 * d + 2.0,  # cast wall round the bearing seat
            ))

        # Each gear's rim must survive its own keyway.
        for g, s in zip(self.gears, self.shafts):
            rim = g["rf"] - (s["rs"] + s["key_t2"])
            if rim < 1.2 * m:
                raise ValueError(
                    f"{g['n']}-tooth gear has only {rim:.1f} mm of rim over its "
                    f"{s['d']} mm shaft's keyway; use more teeth or a larger module")

        # Housing cavity: a circle round each gear (tip plus clearance) over
        # a sump box. The housing is centred on x = 0.
        clear = 2.0 * m + 2.0
        self.wall = max(6.0, 2.2 * m)
        self.cav_r = [g["rt"] + clear for g in self.gears]
        a = self.centre_distance
        self.x_p = -0.5 * (a + self.cav_r[1] - self.cav_r[0])
        self.x_g = self.x_p + a
        self.sx = [self.x_p, self.x_g]
        self.floor_y = self.wall                       # inner sump floor
        self.ys = self.floor_y + self.cav_r[1] + 1.5 * m
        self.zi = 0.5 * self.face + clear              # cavity half-depth
        self.blend = 3.0 * m                           # saddle between the gear humps

        # Bearings sit just inside each end wall's outer face, bosses round them.
        self.bearing_z = [self.zi + 2.0 + 0.5 * s["B"] for s in self.shafts]
        self.boss_z = max(self.zi + 5.0 + s["B"] for s in self.shafts)

        # Split flange and bolts.
        spec = lookup_thread(bolt)
        bd = spec.nominal_dia_mm
        self.bolt = bolt
        self.bolt_pitch = spec.pitch_mm
        self.bolt_hole_r = 0.55 * bd
        self.head_s = 1.6 * bd                         # hex across flats
        self.head_k = 0.7 * bd
        self.nut_m = 0.8 * bd
        self.flange_t = 0.9 * bd                       # each half
        self.flange_w = 2.4 * bd + 2.0
        corner = self.head_s / math.sqrt(3.0)          # hex half across corners
        z_row = self.zi + self.wall + 0.5 * self.flange_w
        x_lo = self.x_p - self.cav_r[0] - self.wall
        x_hi = self.x_g + self.cav_r[1] + self.wall
        self.x_lo, self.x_hi = x_lo, x_hi
        # Two bolts flank each bearing boss on each side; one closes each end.
        bolts = [(x_lo - 0.5 * self.flange_w, 0.0), (x_hi + 0.5 * self.flange_w, 0.0)]
        for sx, s in zip(self.sx, self.shafts):
            off = s["boss_r"] + corner + 1.5
            x = sx - off if sx < 0.0 else sx + off
            bolts += [(x, z_row), (x, -z_row)]
        # The cutaway quarter (x > pinion axis, z > 0) loses its hardware too.
        self.bolts = [b for b in bolts if not (self.cutaway and b[0] > self.x_p and b[1] > 0.0)]
        self.bolt_len = 2.0 * self.flange_t + self.nut_m + 2.0 * spec.pitch_mm
        self.bolt_lift = 2.0 * self.explode

        # Base plate with four hold-down holes.
        self.base_t = max(self.wall, 1.2 * bd)
        self.base_hx = 0.5 * (x_hi - x_lo) + 2.2 * bd
        self.base_x = 0.5 * (x_lo + x_hi)
        self.base_hz = self.zi + self.wall + 3.5 * bd
        self.base_hole_r = 0.6 * bd
        inset = 1.3 * bd
        self.base_holes = [(self.base_x + sxn * (self.base_hx - inset), szn * (self.base_hz - inset))
                           for sxn in (-1.0, 1.0) for szn in (-1.0, 1.0)]

        # Oil-filler plug on top of the pinion hump.
        plug = "M16x1.5"
        pspec = lookup_thread(plug)
        self.plug = plug
        self.plug_r = 0.5 * pspec.nominal_dia_mm
        self.plug_x = self.x_p
        self.plug_top = self.ys + self.cav_r[0] + self.wall + 3.0   # top of the pad, assembled
        self.plug_pad_r = self.plug_r + 6.0
        self.plug_len = self.wall + 3.0
        self.plug_head_s = 22.0
        self.plug_head_k = 8.0

        # Shafts: one end just outside its bearing, the other out through
        # the boss as a keyed drive stub -- input to the front (+z), output
        # to the back, as on a typical inline reducer.
        self.stub_dir = [1.0, -1.0]
        self.stub_len = [1.6 * s["d"] for s in self.shafts]
        self.shaft_z = []                              # (z_min, z_max) per shaft
        for sd, L in zip(self.stub_dir, self.stub_len):
            ends = (-sd * (self.boss_z + 2.0), sd * (self.boss_z + L))
            self.shaft_z.append((min(ends), max(ends)))


# ═══════════════════════════════════════════════════════════════════════════
#  SDF building blocks
# ═══════════════════════════════════════════════════════════════════════════

@ti.func
def _smin(a: ti.f32, b: ti.f32, k: ti.f32) -> ti.f32:
    h = ti.max(k - ti.abs(a - b), 0.0) / k
    return ti.min(a, b) - h * h * k * 0.25


@ti.func
def _box2(x: ti.f32, y: ti.f32, hx: ti.f32, hy: ti.f32) -> ti.f32:
    dx = ti.abs(x) - hx
    dy = ti.abs(y) - hy
    return ti.sqrt(ti.max(dx, 0.0) ** 2 + ti.max(dy, 0.0) ** 2) + ti.min(ti.max(dx, dy), 0.0)


@ti.func
def _stadium(x: ti.f32, z: ti.f32, half_w: ti.f32, half_len: ti.f32) -> ti.f32:
    """2D slot along z: a feather key / end-milled keyway outline."""
    u = ti.max(ti.abs(z) - (half_len - half_w), 0.0)
    return ti.sqrt(x * x + u * u) - half_w


@ti.func
def _hex_nut(x: ti.f32, y: ti.f32, z: ti.f32, s: ti.f32, half_h: ti.f32) -> ti.f32:
    """Hex prism along Y, across-flats s, with the usual 30-degree chamfer."""
    ax, az = ti.abs(x), ti.abs(z)
    flat = ti.max(az, 0.8660254 * ax + 0.5 * az) - 0.5 * s
    hexp = ti.max(flat, ti.abs(y) - half_h)
    r = ti.sqrt(x * x + z * z)
    chamfer = (r - 0.475 * s) * 0.5 + (ti.abs(y) - half_h) * 0.8660254
    return ti.max(hexp, chamfer)


# Part selectors.
_HOUSING, _LID, _PINION, _WHEEL, _SHAFTS, _KEYS, _BEARINGS, _FASTENERS = range(8)


@ti.data_oriented
class GearboxPart(GeometryObject):
    """One part of the gearbox, selected by `part`.

    `direct_sdf = True` routes it through the renderer's direct `.SDF(p)`
    dispatch. Every dimension is a plain Python float or list, folded into
    the kernel as a compile-time constant; `ti.static` picks the part's
    branch, so each instance compiles only its own geometry.
    """

    direct_sdf = True

    def __init__(self, part, design, bounds, threads=(), **kwargs):
        super().__init__(**kwargs)
        self.threads = list(threads)
        g = design
        self.part = part
        self.center = ti.Vector([0.0, 0.0, 0.0])
        self.bounds_min, self.bounds_max = bounds

        # Flat copies for the @ti.func bodies.
        self.ys, self.wall, self.zi, self.floor_y = g.ys, g.wall, g.zi, g.floor_y
        self.sx = g.sx
        self.cav_r = g.cav_r
        self.x_lo_cav = g.x_p - g.cav_r[0]
        self.x_hi_cav = g.x_g + g.cav_r[1]
        self.blend = g.blend
        self.boss_r = [s["boss_r"] for s in g.shafts]
        self.bore_r = [0.5 * s["D"] for s in g.shafts]
        self.boss_z = g.boss_z
        self.flange_t, self.flange_w = g.flange_t, g.flange_w
        self.bolts = g.bolts
        self.bolt_hole_r = g.bolt_hole_r
        self.base_t, self.base_x, self.base_hx, self.base_hz = g.base_t, g.base_x, g.base_hx, g.base_hz
        self.base_holes, self.base_hole_r = g.base_holes, g.base_hole_r
        self.plug_x, self.plug_top, self.plug_pad_r, self.plug_r = g.plug_x, g.plug_top, g.plug_pad_r, g.plug_r
        self.cutaway = 1 if g.cutaway else 0
        self.x_cut = g.x_p
        self.lift = g.explode

        # Gear being drawn (pinion or wheel).
        gi = 1 if part == _WHEEL else 0
        gear, shaft = g.gears[gi], g.shafts[gi]
        self.gx = g.sx[gi]
        self.n_teeth = gear["n"]
        self.rt, self.rf, self.rb, self.psi0 = gear["rt"], gear["rf"], gear["rb"], gear["psi0"]
        self.half_face = 0.5 * g.face
        self.tip_chamfer = 0.5 * g.m
        # The pinion has a tooth on the line of centres (+x); the wheel is
        # turned half a tooth so a gap meets it there.
        self.phase = 0.0 if gi == 0 else math.pi - math.pi / gear["n"]
        self.g_rs = shaft["rs"]
        self.g_key_half_b = 0.5 * shaft["key_b"]
        self.g_key_top = shaft["rs"] + shaft["key_t2"]
        # The wheel gets a recessed web with lightening holes.
        self.web = 1 if gi == 1 else 0
        self.hub_r = 1.8 * shaft["rs"]
        self.rim_r = gear["rf"] - 2.0 * g.m
        self.web_half = 0.2 * g.face
        self.hole_rc = 0.5 * (self.hub_r + self.rim_r)
        self.hole_r = 0.3 * (self.rim_r - self.hub_r)

        # Shafts, keys, bearings: one entry per shaft.
        self.rs = [s["rs"] for s in g.shafts]
        self.shaft_zc = [0.5 * (a + b) for a, b in g.shaft_z]
        self.shaft_zh = [0.5 * (b - a) for a, b in g.shaft_z]
        self.collar_r = [s["rs"] + 0.12 * s["d"] + 1.0 for s in g.shafts]
        self.collar_z0 = 0.5 * g.face
        self.collar_z1 = [bz - 0.5 * s["B"] for bz, s in zip(g.bearing_z, g.shafts)]
        self.key_half_b = [0.5 * s["key_b"] for s in g.shafts]
        self.key_h = [s["key_h"] for s in g.shafts]
        self.key_t1 = [s["key_t1"] for s in g.shafts]
        # Gear-seat key runs most of the face width; the drive-stub key
        # most of the stub.
        self.key_seat_half = 0.5 * (g.face - 4.0)
        self.key_stub_z = [sd * (g.boss_z + 0.55 * L) for sd, L in zip(g.stub_dir, g.stub_len)]
        self.key_stub_half = [0.35 * L for L in g.stub_len]
        self.bearing_z = g.bearing_z
        self.bearing_half_b = [0.5 * s["B"] for s in g.shafts]
        self.bearing_d2 = [0.5 * s["d"] for s in g.shafts]
        self.ball_r = [s["ball_r"] for s in g.shafts]
        self.pitch_r = [s["pitch_r"] for s in g.shafts]
        self.n_balls = [s["n_balls"] for s in g.shafts]

        # Fasteners: hex heads (lifted with the exploded bolts) and nuts.
        self.head_s, self.head_half = g.head_s, 0.5 * g.head_k
        self.nut_half = 0.5 * g.nut_m
        self.head_y = g.ys + g.flange_t + g.explode + g.bolt_lift + 0.5 * g.head_k
        self.nut_y = g.ys - g.flange_t - 0.5 * g.nut_m
        self.plug_head_s, self.plug_head_half = g.plug_head_s, 0.5 * g.plug_head_k
        self.plug_head_y = g.plug_top + 2.0 * g.explode + 0.5 * g.plug_head_k

    # --- housing ---------------------------------------------------------

    @ti.func
    def _profile(self, x: ti.f32, y: ti.f32) -> ti.f32:
        """Cavity outline in the XY plane: a circle round each gear, blended
        into each other over the top, over a sump box below the shaft line."""
        c0 = ti.sqrt((x - self.sx[0]) ** 2 + (y - self.ys) ** 2) - self.cav_r[0]
        c1 = ti.sqrt((x - self.sx[1]) ** 2 + (y - self.ys) ** 2) - self.cav_r[1]
        sump = _box2(x - 0.5 * (self.x_lo_cav + self.x_hi_cav), y - 0.5 * (self.floor_y + self.ys),
                     0.5 * (self.x_hi_cav - self.x_lo_cav), 0.5 * (self.ys - self.floor_y))
        return ti.min(_smin(c0, c1, self.blend), sump)

    @ti.func
    def _casting(self, q: ti.math.vec3) -> ti.f32:
        """The whole closed housing, before it is split into base and lid."""
        prof = self._profile(q.x, q.y)
        az = ti.abs(q.z)
        body = ti.max(prof - self.wall, az - (self.zi + self.wall))
        flange = ti.max(ti.max(prof - self.wall - self.flange_w,
                               az - (self.zi + self.wall + self.flange_w)),
                        ti.abs(q.y - self.ys) - self.flange_t)
        base = ti.max(_box2(q.x - self.base_x, q.z, self.base_hx, self.base_hz),
                      ti.abs(q.y - 0.5 * self.base_t) - 0.5 * self.base_t)
        # Filler-plug pad: a short boss on top of the pinion hump only.
        pad = ti.max(ti.sqrt((q.x - self.plug_x) ** 2 + q.z * q.z) - self.plug_pad_r,
                     ti.max(q.y - self.plug_top, self.ys + self.cav_r[0] - q.y))
        solid = _smin(body, flange, 3.0)
        solid = _smin(solid, base, 5.0)
        solid = _smin(solid, pad, 4.0)
        bores = 1e9
        for i in ti.static(range(2)):
            rr = ti.sqrt((q.x - self.sx[i]) ** 2 + (q.y - self.ys) ** 2)
            solid = _smin(solid, ti.max(rr - self.boss_r[i], az - self.boss_z), 4.0)
            bores = ti.min(bores, rr - self.bore_r[i])
        holes = ti.max(ti.sqrt((q.x - self.plug_x) ** 2 + q.z * q.z) - self.plug_r, self.ys - q.y)
        for i in ti.static(range(len(self.bolts))):
            h = ti.sqrt((q.x - self.bolts[i][0]) ** 2 + (q.z - self.bolts[i][1]) ** 2) - self.bolt_hole_r
            holes = ti.min(holes, ti.max(h, ti.abs(q.y - self.ys) - self.flange_t - 1.0))
        for i in ti.static(range(len(self.base_holes))):
            holes = ti.min(holes, ti.sqrt((q.x - self.base_holes[i][0]) ** 2
                                          + (q.z - self.base_holes[i][1]) ** 2) - self.base_hole_r)
        cavity = ti.max(prof, az - self.zi)
        d = ti.max(solid, -ti.min(ti.min(cavity, bores), holes))
        if ti.static(self.cutaway):
            # Keep everything except the quarter with x past the pinion axis
            # and z toward the camera.
            d = ti.max(d, ti.min(q.x - self.x_cut, q.z))
        return d

    # --- gears -----------------------------------------------------------

    @ti.func
    def _gear(self, p: ti.math.vec3) -> ti.f32:
        x, y, z = p.x - self.gx, p.y - self.ys, p.z
        r = ti.sqrt(x * x + y * y)
        sector = 2.0 * math.pi / self.n_teeth
        th = ti.atan2(y, x) - self.phase
        th = th - sector * ti.floor(th / sector + 0.5)
        # Involute flank in polar form: half-angle psi(r) = psi0 - inv(alpha_r),
        # cos(alpha_r) = rb / r. Inside the base circle the flank runs radial.
        rr = ti.max(r, self.rb)
        cos_a = self.rb / rr
        inv_a = ti.sqrt(ti.max(rr * rr / (self.rb * self.rb) - 1.0, 0.0)) - ti.acos(cos_a)
        flank = (ti.abs(th) - (self.psi0 - inv_a)) * r * cos_a
        teeth = ti.min(ti.max(flank, r - self.rt), r - self.rf)
        d = ti.max(teeth, ti.abs(z) - self.half_face)
        d = ti.max(d, (r + ti.abs(z) - (self.rt + self.half_face - self.tip_chamfer)) * 0.7071)
        if ti.static(self.web):
            recess = ti.max(ti.max(self.hub_r - r, r - self.rim_r), self.web_half - ti.abs(z))
            d = -_smin(-d, recess, 2.0)
            hs = 2.0 * math.pi / 6.0
            ph = ti.atan2(y, x)
            ph = ph - hs * ti.floor(ph / hs + 0.5)
            hole = ti.sqrt((r * ti.cos(ph) - self.hole_rc) ** 2 + (r * ti.sin(ph)) ** 2) - self.hole_r
            d = ti.max(d, -hole)
        bore = ti.min(r - self.g_rs, _box2(x, y - 0.5 * self.g_key_top, self.g_key_half_b, 0.5 * self.g_key_top))
        return ti.max(d, -bore) * 0.9   # involute distance is approximate: stay conservative

    # --- shafts, keys, bearings ------------------------------------------

    @ti.func
    def _shafts(self, p: ti.math.vec3) -> ti.f32:
        d = 1e9
        for i in ti.static(range(2)):
            x, y, z = p.x - self.sx[i], p.y - self.ys, p.z
            r = ti.sqrt(x * x + y * y)
            zc, zh = self.shaft_zc[i], self.shaft_zh[i]
            core = ti.max(r - self.rs[i], ti.abs(z - zc) - zh)
            core = ti.max(core, (r + ti.abs(z - zc) - (self.rs[i] + zh - 1.0)) * 0.7071)
            # Spacer shoulders locate the gear between the bearings.
            cz = 0.5 * (self.collar_z0 + self.collar_z1[i])
            collar = ti.max(r - self.collar_r[i], ti.abs(ti.abs(z) - cz) - 0.5 * (self.collar_z1[i] - self.collar_z0))
            s = ti.min(core, collar)
            floor_y = self.rs[i] - self.key_t1[i]
            seat = ti.max(_stadium(x, z, self.key_half_b[i], self.key_seat_half), floor_y - y)
            stub = ti.max(_stadium(x, z - self.key_stub_z[i], self.key_half_b[i], self.key_stub_half[i]),
                          floor_y - y)
            d = ti.min(d, ti.max(s, -ti.min(seat, stub)))
        return d

    @ti.func
    def _keys(self, p: ti.math.vec3) -> ti.f32:
        d = 1e9
        for i in ti.static(range(2)):
            x, y, z = p.x - self.sx[i], p.y - self.ys, p.z
            yc = self.rs[i] - self.key_t1[i] + 0.5 * self.key_h[i]
            hy = ti.abs(y - yc) - 0.5 * self.key_h[i]
            seat = ti.max(_stadium(x, z, self.key_half_b[i], self.key_seat_half), hy)
            stub = ti.max(_stadium(x, z - self.key_stub_z[i], self.key_half_b[i], self.key_stub_half[i]), hy)
            d = ti.min(d, ti.min(seat, stub))
        return d

    @ti.func
    def _bearings(self, p: ti.math.vec3) -> ti.f32:
        d = 1e9
        for i in ti.static(range(2)):
            x, y = p.x - self.sx[i], p.y - self.ys
            zq = ti.abs(p.z) - self.bearing_z[i]     # front and rear bearing, mirrored
            r = ti.sqrt(x * x + y * y)
            gap = 0.7 * self.ball_r[i]
            outer = ti.max(ti.max(self.pitch_r[i] + gap - r, r - self.bore_r[i]),
                           ti.abs(zq) - self.bearing_half_b[i])
            inner = ti.max(ti.max(self.bearing_d2[i] - r, r - (self.pitch_r[i] - gap)),
                           ti.abs(zq) - self.bearing_half_b[i])
            sector = 2.0 * math.pi / self.n_balls[i]
            th = ti.atan2(y, x)
            th = th - sector * ti.floor(th / sector + 0.5)
            ball = ti.sqrt((r * ti.cos(th) - self.pitch_r[i]) ** 2 + (r * ti.sin(th)) ** 2 + zq * zq) - self.ball_r[i]
            d = ti.min(d, ti.min(ti.min(outer, inner), ball))
        return d

    @ti.func
    def _fasteners(self, p: ti.math.vec3) -> ti.f32:
        d = _hex_nut(p.x - self.plug_x, p.y - self.plug_head_y, p.z, self.plug_head_s, self.plug_head_half)
        for i in ti.static(range(len(self.bolts))):
            bx, bz = self.bolts[i][0], self.bolts[i][1]
            d = ti.min(d, _hex_nut(p.x - bx, p.y - self.head_y, p.z - bz, self.head_s, self.head_half))
            d = ti.min(d, _hex_nut(p.x - bx, p.y - self.nut_y, p.z - bz, self.head_s, self.nut_half))
        for i in ti.static(range(len(self.threads))):
            d = ti.min(d, self.threads[i].SDF(p))
        return d

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        d = 0.0
        if ti.static(self.part == _HOUSING):
            d = ti.max(self._casting(p), p.y - self.ys)
        elif ti.static(self.part == _LID):
            q = p - ti.Vector([0.0, self.lift, 0.0])
            d = ti.max(self._casting(q), self.ys - q.y)
        elif ti.static(self.part == _PINION or self.part == _WHEEL):
            d = self._gear(p)
        elif ti.static(self.part == _SHAFTS):
            d = self._shafts(p)
        elif ti.static(self.part == _KEYS):
            d = self._keys(p)
        elif ti.static(self.part == _BEARINGS):
            d = self._bearings(p)
        else:
            d = self._fasteners(p)
        return d


# ═══════════════════════════════════════════════════════════════════════════
#  Assembly
# ═══════════════════════════════════════════════════════════════════════════

def build_gearbox_objects(module=3.0, pinion_teeth=14, wheel_teeth=34, input_shaft_d=20,
                          bolt="M8", explode=25.0, cutaway=True):
    """Build every part from the driving parameters. Returns (objects, design)."""
    g = _Design(module, pinion_teeth, wheel_teeth, input_shaft_d, bolt, explode, cutaway)

    # Conservative world-space boxes for the BVH, one per part.
    top = g.plug_top + 2.0 * g.explode + g.plug_head_k + 2.0
    zmax = max(g.base_hz, g.boss_z) + 1.0
    xb = (g.base_x - g.base_hx - 1.0, g.base_x + g.base_hx + 1.0)
    housing_box = ((xb[0], -1.0, -zmax), (xb[1], g.ys + g.flange_t + 1.0, zmax))
    lid_box = ((g.x_lo - g.flange_w - 1.0, g.ys + g.explode - 1.0, -zmax),
               (g.x_hi + g.flange_w + 1.0, g.plug_top + g.explode + 1.0, zmax))

    def gear_box(i):
        x, rt = g.sx[i], g.gears[i]["rt"] + 1.0
        return ((x - rt, g.ys - rt, -0.5 * g.face - 1.0), (x + rt, g.ys + rt, 0.5 * g.face + 1.0))

    r_out = max(s["D"] for s in g.shafts) * 0.5 + 1.0
    z_axes = max(max(abs(a), abs(b)) for a, b in g.shaft_z) + 1.0
    axes_box = ((g.x_p - r_out, g.ys - r_out, -z_axes), (g.x_g + r_out, g.ys + r_out, z_axes))
    fastener_box = ((g.x_lo - g.flange_w - 2.0, g.ys - g.flange_t - g.nut_m - 1.0, -zmax),
                    (g.x_hi + g.flange_w + 2.0, top, zmax))

    # Bolt shanks and the filler plug are stock Thread primitives, lifted
    # with the exploded layout. They are evaluated inside the fasteners part
    # rather than added to the scene: the renderer has no GPU branch for
    # Thread's type_id (9) yet, so on its own a Thread would render nothing.
    y_top = g.ys + g.flange_t + g.explode + g.bolt_lift
    threads = [Thread(g.bolt, length=g.bolt_len, center=ti.Vector([bx, y_top - 0.5 * g.bolt_len, bz]))
               for bx, bz in g.bolts]
    threads.append(Thread(g.plug, length=g.plug_len,
                          center=ti.Vector([g.plug_x, g.plug_top + 2.0 * g.explode - 0.5 * g.plug_len, 0.0])))

    parts = [
        (_HOUSING, "Housing", CAST_IRON, housing_box, "Cast-iron lower housing, split at the shaft line"),
        (_LID, "Lid", CAST_IRON, lid_box, f"Cast-iron cover, lifted {g.explode:.0f} mm"),
        (_PINION, "Pinion", PINION_STEEL, gear_box(0), f"{g.gears[0]['n']} teeth, m{g.m:g}"),
        (_WHEEL, "Wheel", BRONZE, gear_box(1), f"{g.gears[1]['n']} teeth, m{g.m:g}"),
        (_SHAFTS, "Shafts", SHAFT_STEEL, axes_box,
         f"d{g.shafts[0]['d']} input, d{g.shafts[1]['d']} output"),
        (_KEYS, "Keys", KEY_STEEL, axes_box, "ISO 6885 parallel keys"),
        (_BEARINGS, "Bearings", BEARING_STEEL, axes_box,
         f"{_bearing_code(g.shafts[0]['d'])} and {_bearing_code(g.shafts[1]['d'])} deep-groove ball bearings"),
        (_FASTENERS, "Fasteners", ZINC_PLATED, fastener_box,
         f"{len(g.bolts)} x {g.bolt} hex bolts and nuts, {g.plug} filler plug"),
    ]
    objects = []
    for part, name, mat, box, role in parts:
        objects.append(GearboxPart(part, g, box, threads=threads if part == _FASTENERS else (),
                                   name=name, info={"role": role}, **mat))
    return objects, g


def build_scene(headless=False, res=(1280, 720), show_controls=True, **params):
    """The gearbox scene. Extra keyword arguments are the driving parameters
    of build_gearbox_objects()."""
    objects, g = build_gearbox_objects(**params)
    print(f"[Gearbox] ratio {g.ratio:.2f}:1, centre distance {g.centre_distance:g} mm, "
          f"shafts d{g.shafts[0]['d']} / d{g.shafts[1]['d']}, {len(objects)} objects")

    span = g.base_hx * 2.0
    height = g.plug_top + 2.0 * g.explode + g.plug_head_k
    bv = BuildVolume(center=[g.base_x, 0.5 * height + 2.0, 0.0],
                     size=[span + 20.0, height + 4.0, max(2.0 * g.base_hz, 2.0 * max(abs(z) for zz in g.shaft_z for z in zz)) + 20.0])
    # Front-right and above: straight into the cutaway quarter.
    camera = Camera(pos=(g.base_x + span * 0.8, g.ys + span * 0.6, span * 1.45),
                    target=(g.base_x + 0.02 * span, g.ys + 12.0, 0.0))
    return Scene(name="Gearbox Assembly", res=res, camera=camera, build_volume=bv,
                 theme="Classic", show_controls=show_controls, objects=objects,
                 headless=headless, rt_enabled=False)


if __name__ == "__main__":
    build_scene().start()
