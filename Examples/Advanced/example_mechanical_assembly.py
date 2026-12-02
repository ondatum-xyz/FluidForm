"""
Advanced: Printed Gearbox Housing
=================================
A single-stage spur-gear reducer (14:34, module 3, 72 mm centres) whose housing
is printed in AlSi10Mg instead of cast in grey iron. Same gears, shafts, 62xx
bearings, shaft heights, foot bolt pattern, flange bolt count and oil plugs as
the cast-iron housing it replaces (`baseline="cast"`, built from the same
design numbers); the printed one is a 3 mm skin wrapped in vertical cooling
fins, with keeled bearing bosses, bolt lugs on 47 deg wedges, a pointed roof
and oil gutters that feed the bearings.

The duty is mass-critical: the reduction stage of an electric drive that
is carried rather than bolted to a floor (a mobile machine's wheel drive, a
large robot joint or an eVTOL actuator's first stage), which is why it has
case-carburised gears and rolling bearings sized for a 20,000 h life rather
than the heaviest housing that will do.

Against the cast-iron housing (same internals, same 90 C oil limit, and its
own cast fins and ribs): about 3.4x lighter at the same rated power. Both
housings are limited by their 6204 input bearing at 5.4 kW, not by heat:
the cast one sheds enough for 7.5 kW, the printed one 13.4 kW (1.8x), so
with bigger bearings the printed housing could carry about 2.4x more. The
example prints the comparison (`print_report`).

The parts
---------
  Housing, lid   Printed AlSi10Mg, split at the shaft line. Each half prints
                 the way up it sits in the assembly: the base on its floor,
                 the lid on its split face, so neither needs a support:
                 - the cavity roof is two pointed (teardrop) arches round the
                   gears, 47 deg flanks, so no ceiling overhangs 45 deg;
                 - the bearing bosses grow a 47 deg keel underneath that lands
                   on the fin below each bore;
                 - the bolt lugs and the sealing land stand on 47 deg wedges;
                 - the horizontal drain hole has a teardrop crown;
                 - fins are vertical plates, 2 mm thick on a 9 mm pitch, that
                   wrap the end walls and the roof (they also stiffen the end
                   walls that carry the bearings).
                 Bearing seats print 0.5 mm undersize on the radius and are
                 bored to size after printing (the lid seats keep a crown
                 groove above the bore, which feeds oil to the bearing);
                 tapped holes print at 6.0 mm and are drilled 6.8 and tapped.
                 Gutters inside the base, under the split face, catch the oil
                 that runs down the lid's end walls and run it into the
                 bearing bores.
  Gears          Involute pinion and wheel, 20 deg, profile-shifted +0.3/-0.3
                 so the 14-tooth pinion isn't undercut, from a closed-form
                 polar SDF phased so they interleave. Case-carburised
                 18CrNiMo7-6, rated by a simplified ISO 6336.
  Shafts, keys,  Shafts sized from the input by torque; ISO 6885 keys and 62xx
  bearings       deep-groove ball bearings looked up by shaft diameter.
  Fasteners      ISO 4762 M8 cap screws into tapped lugs, DIN 908 M16x1.5
                 fill and drain plugs, all with stock `Thread` primitives.

Everything is one `CustomSDF` per part, written once in WGSL (the renderer)
and once in NumPy (the analysis and the tests). Base and lid are the same
closed housing split by a half-space at the shaft line, so their bores, bolt
holes and faces always line up.

Numbers and assumptions
-----------------------
  duty        1450 rpm input (4-pole motor, 50 Hz); application factor 1.25
  oil         90 C sump limit, ambient 25 C; the housing surface is taken at
              the oil temperature (splash-wetted walls, as ISO/TR 14179-1)
  losses      ISO/TR 14179-2 style: mesh loss mu_mz * H_V (Ohlendorf's tooth
              loss factor, mu_mz = 0.06), bearings M = 0.5 mu F d (SKF,
              mu = 0.0015), one lip seal per shaft stub P = 7.69e-6 d^2 n (SKF).
              Churning of a dip-lubricated wheel at 3 m/s is left out: a
              constant no-load loss would only widen the printed housing's
              advantage
  heat        Q = sum over the housing's outer surface (marching cubes on the
              part's own SDF) of h * A * dT: vertical faces Churchill-Chu,
              upward faces 0.54/0.15 Ra^n, downward 0.27 Ra^1/4, radiation
              eps = 0.9 (painted) on every outer face; fin channels from
              Bar-Cohen & Rohsenow (isothermal parallel plates), fin
              efficiency tanh(mL)/mL with k = 130 W/m K. The mounting face
              (on the bed) is taken to dissipate nothing
  gears       simplified ISO 6336: K_v = 1.1, K_Hbeta = K_Fbeta = 1.3,
              Y_F*Y_S from the usual chart fit 3.4 + 13.2/z - 27.9x/z +
              0.092x^2, Z_L*Z_v*Z_R = 0.92; 18CrNiMo7-6 case-carburised,
              sigma_Hlim 1500 MPa, sigma_Flim 500 MPa (ISO 6336-5, MQ);
              minimum safety factors S_H 1.0, S_F 1.4
  stiffness   each end wall is a deep cantilever from the bore down to the
              feet, width the boss plus 45 deg spread: bending + shear for the
              horizontal tooth load, column for the vertical; the printed
              wall adds the fins under the bore. Checked against half the
              ISO 1328-1 class 7 helix tolerance
  materials   housing AlSi10Mg (2.67 g/cm^3, E 70 GPa) against EN-GJL-250
              grey iron (7.2 g/cm^3, E 110 GPa, k 48 W/m K, 6.6 mm minimum
              cast wall)
  cast fins   the baseline is cast with fins, as a real one would be: plates
              that wrap its sides, roof and end walls like the printed ones,
              6.6 mm at the edge farthest from the parting line with 1 deg of
              draft per face, 25 mm tall on a 24 mm pitch (a 15 mm gap keeps
              the sand between them mouldable), a fin under each bore that
              is also the end wall's rib out to the boss face, clear of the
              flange bolts and the fill plug. The same heat and stiffness
              models count them
  interfaces  bearing data, ISO 273 clearance holes, ISO 4762 heads, DIN 908
              plugs and tap drills are rounded catalogue values: check the
              standard (and the bearing maker's fit tables for an aluminium
              housing) before cutting metal

Driving parameters (build_gearbox_objects / build_scene keyword arguments)
--------------------------------------------------------------------------
  module          gear module, mm                          default 3.0
  pinion_teeth    input pinion tooth count                 default 14
  wheel_teeth     output wheel tooth count                 default 34
  input_shaft_d   input shaft / bearing bore, mm           default 20
  bolt            flange bolt thread designation           default "M8"
  explode         lid lift, mm (bolts lift twice this)     default 25
  cutaway         remove the front-right housing quarter   default True
  baseline        "printed" (default) or "cast"            default "printed"

Run:
    python Examples/Advanced/example_mechanical_assembly.py              # viewer
    python Examples/Advanced/example_mechanical_assembly.py --cast       # the cast-iron baseline
    python Examples/Advanced/example_mechanical_assembly.py --report     # the comparison only
    python Examples/Advanced/example_mechanical_assembly.py --render out.png [--quick] [--cast]
"""

import math
import sys

import numpy as np

from fluidform import BuildVolume, Camera, CustomSDF, Scene, Thread
from fluidform.primitives import lookup_thread


# ═══════════════════════════════════════════════════════════════════════════
#  Catalogue data: what a designer would look up rather than compute.
# ═══════════════════════════════════════════════════════════════════════════

# 62xx deep-groove ball bearings: bore d -> (outer D, width B, dynamic C kN), mm.
BEARINGS_62XX = {
    10: (30, 9, 5.07), 12: (32, 10, 6.89), 15: (35, 11, 7.8), 17: (40, 12, 9.95),
    20: (47, 14, 13.5), 25: (52, 15, 14.8), 30: (62, 16, 20.3), 35: (72, 17, 27.0),
    40: (80, 18, 32.5), 45: (85, 19, 35.1), 50: (90, 20, 37.1), 55: (100, 21, 46.2),
    60: (110, 22, 55.3),
}

# ISO 6885 parallel keys: shaft d in (lo, hi] -> (width b, height h, shaft
# keyway depth t1), mm.
KEYS_ISO6885 = [
    (10, 12, 4, 4, 2.5), (12, 17, 5, 5, 3.0), (17, 22, 6, 6, 3.5),
    (22, 30, 8, 7, 4.0), (30, 38, 10, 8, 5.0), (38, 44, 12, 8, 5.0),
    (44, 50, 14, 9, 5.5), (50, 58, 16, 10, 6.0), (58, 65, 18, 11, 7.0),
]

PRESSURE_ANGLE = math.radians(20.0)
PROFILE_SHIFT = 0.3          # pinion +x, wheel -x (V-zero: centre distance unchanged)

# Printing.
OVERHANG = 45.0              # deg from horizontal: the steepest overhang that prints unsupported
DESIGN_ANGLE = 47.0          # deg: what the printed features are drawn at (2 deg margin)
_COS = math.cos(math.radians(DESIGN_ANGLE))
_SIN = math.sin(math.radians(DESIGN_ANGLE))
_TAN = math.tan(math.radians(DESIGN_ANGLE))
_INV = 1.0 / math.sqrt(1.0 + _TAN * _TAN)          # normalises a 47 deg wedge term: y against a flat direction
_INVB = 1.0 / (1.0 + _TAN)                          # ... y against the skin distance, whose gradient may tilt up
_CT = 1.0 / _TAN                                    # dr/dy of a 47 deg cone
_INVC = 1.0 / math.sqrt(1.0 + _CT * _CT)
SKIN = 3.0                   # mm, printed wall
END_WALL = 4.0               # mm, the end walls that carry the bearings (in-plane shear stiffness)
FIN_T = 2.0                  # mm, fin thickness
FIN_PITCH_TARGET = 9.0       # mm (Bar-Cohen optimum gap ~6.7 mm for these fins)
FIN_H = 30.0                 # mm, fin height off the skin
BOSS_CLEAR = 3.0             # mm, fins cut back round each boss face
T_MIN = 2.0                  # mm, the thinnest wall the printed housing may have
STOCK = 0.5                  # mm on the radius, bearing seats bored after printing
LAND_W = 6.0                 # mm, sealing land beyond the skin
LAND_T = 6.0                 # mm, land (and lid lug) thickness at the split face
TAP_PRINT_R = 3.0            # M8: printed 6.0, drilled 6.8 (tap drill), tapped M8
CLEAR_R = 4.5                # ISO 273 medium, M8: 9.0
HEAD_R = 6.5                 # ISO 4762 M8: d_k 13
HEAD_K = 8.0                 #              k 8
POCKET_R = 7.5               # head clearance through the fins
BOLT_E = 10.0                # bolt axis from the skin (leaves 2.5 mm of fin beside the head pocket)
LUG_R = 9.0
TAP_DEPTH = 20.0             # 2.5 d into aluminium
LUG_L = 23.0
FOOT_R, FOOT_H = 10.0, 10.0
PLUG = "M16x1.5"             # DIN 908 fill and drain plugs
PLUG_PRINT_R = 7.0           # printed 14.0, drilled 14.5, tapped M16x1.5
GUTTER_W, GUTTER_H = 6.0, 4.0  # oil gutter corbel: width off the end wall, depth at its lip
GROOVE_W, GROOVE_D = 3.0, 3.0  # the groove along it (leaves a 3 mm lip)

# Materials (physics).
RHO_AL, E_AL, G_AL, K_AL = 2.67, 70e3, 26.3e3, 130.0       # g/cm^3, MPa, MPa, W/m K
RHO_CI, E_CI, G_CI = 7.2, 110e3, 43.7e3
CAST_WALL_MIN = 6.0          # mm, grey-iron sand casting minimum wall
CAST_FIN_H = 25.0            # mm, cast fin height off the skin (about 3.5x its thickness)
CAST_FIN_PITCH = 22.0        # mm target; a 15 mm gap leaves the sand between fins strong enough to mould
CAST_DRAFT = 1.0             # deg per face on the fins, thicker toward the parting line
K_CI = 48.0                  # W/m K, EN-GJL-250

# Duty, thermal and gear rating constants.
N_IN = 1450.0                # rpm
K_A, K_V, K_BETA = 1.25, 1.1, 1.3
Z_E, Z_LVR = 189.8, 0.92
SIGMA_HLIM, SIGMA_FLIM, Y_ST = 1500.0, 500.0, 2.0
S_HMIN, S_FMIN = 1.0, 1.4
MU_MESH, MU_BEARING = 0.06, 0.0015
L10H_REQUIRED = 20000.0       # h: 8 h a day for 10 years
T_OIL, T_AMB, EMISSIVITY = 90.0, 25.0, 0.9
SIGMA_SB = 5.670e-8

# Materials, as GeometryObject keyword arguments.
ALSI10MG = dict(color=(0.64, 0.65, 0.67), metallic=0.85, roughness=0.55)   # bead-blasted print
CAST_IRON = dict(color=(0.30, 0.31, 0.33), metallic=0.55, roughness=0.75)
SHAFT_STEEL = dict(color=(0.78, 0.78, 0.80), metallic=1.0, roughness=0.18)
PINION_STEEL = dict(color=(0.55, 0.56, 0.60), metallic=1.0, roughness=0.32)  # case-hardened, darker
WHEEL_STEEL = dict(color=(0.47, 0.45, 0.50), metallic=1.0, roughness=0.30)
BEARING_STEEL = dict(color=(0.88, 0.88, 0.90), metallic=1.0, roughness=0.08)
KEY_STEEL = dict(color=(0.36, 0.36, 0.38), metallic=0.9, roughness=0.4)     # black-oxide
BLACK_OXIDE = dict(color=(0.16, 0.16, 0.17), metallic=0.9, roughness=0.35)  # cap screws
ZINC_PLATED = dict(color=(0.80, 0.82, 0.70), metallic=1.0, roughness=0.3)   # yellow-passivated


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
    along Z, the shaft line at height `ys`, the base on the bed at y = 0.
    The cast housing's dimensions are the plain names (wall, flange_t, ...);
    the printed housing's start with p_."""

    def __init__(self, module, pinion_teeth, wheel_teeth, input_shaft_d, bolt,
                 explode, cutaway):
        m = float(module)
        self.m = m
        self.explode = float(explode)
        self.cutaway = bool(cutaway)
        ratio = wheel_teeth / pinion_teeth
        self.ratio = ratio

        # Gears. Full-depth teeth (addendum m, dedendum 1.25 m), V-zero
        # profile shift: the pinion's teeth grow by x m, the wheel's shrink.
        self.face = 8.0 * m
        self.gears = []
        for n, x in ((pinion_teeth, PROFILE_SHIFT), (wheel_teeth, -PROFILE_SHIFT)):
            rp = 0.5 * m * n
            self.gears.append(dict(
                n=n, x=x, rp=rp, rt=rp + m * (1.0 + x), rf=rp - m * (1.25 - x),
                rb=rp * math.cos(PRESSURE_ANGLE),
                # Half the tooth's angular thickness at the pitch circle
                # (m (pi/2 + 2 x tan a) of arc), less a little backlash, plus
                # inv(20 deg) so psi(r) = psi0 - inv(alpha_r) is the flank.
                psi0=(math.pi / 2 + 2 * x * math.tan(PRESSURE_ANGLE)) / n - 0.04 * m / rp
                     + _involute(PRESSURE_ANGLE),
            ))
        self.centre_distance = 0.5 * m * (pinion_teeth + wheel_teeth)

        # Shafts: torque scales by the ratio and shaft strength by d^3, so
        # the output shaft is the next catalogue bore above d_in * ratio^(1/3).
        d_in = int(input_shaft_d)
        d_out_min = d_in * ratio ** (1.0 / 3.0)
        d_out = min(d for d in BEARINGS_62XX if d >= d_out_min - 0.5)
        self.shafts = []
        for d in (d_in, d_out):
            D, B, C = _bearing_for(d)
            kb, kh, kt1 = _key_for(d)
            ball_d = 0.3 * (D - d)
            pitch_r = 0.25 * (D + d)
            self.shafts.append(dict(
                d=d, rs=0.5 * d, D=D, B=B, C=C * 1000.0,
                key_b=kb, key_h=kh, key_t1=kt1,
                key_t2=kh - kt1 + 0.3,            # hub keyway depth, 0.3 clearance
                ball_r=0.5 * ball_d, pitch_r=pitch_r,
                n_balls=int(2 * math.pi * pitch_r / (1.65 * ball_d)),
                boss_r=0.5 * D + 0.35 * d + 2.0,  # wall round the bearing seat
            ))

        # Each gear's rim must survive its own keyway.
        for g, s in zip(self.gears, self.shafts):
            rim = g["rf"] - (s["rs"] + s["key_t2"])
            if rim < 1.2 * m:
                raise ValueError(
                    f"{g['n']}-tooth gear has only {rim:.1f} mm of rim over its "
                    f"{s['d']} mm shaft's keyway; use more teeth or a larger module")

        # Cavity: a circle round each gear (tip plus clearance) over a sump
        # box. The housing is centred on x = 0.
        clear = 2.0 * m + 2.0
        self.wall = max(CAST_WALL_MIN, 2.2 * m)
        self.cav_r = [g["rt"] + clear for g in self.gears]
        a = self.centre_distance
        self.x_p = -0.5 * (a + self.cav_r[1] - self.cav_r[0])
        self.x_g = self.x_p + a
        self.sx = [self.x_p, self.x_g]
        self.x_lo_cav = self.x_p - self.cav_r[0]
        self.x_hi_cav = self.x_g + self.cav_r[1]
        self.floor_y = self.wall                       # inner sump floor (cast)
        self.ys = self.floor_y + self.cav_r[1] + 1.5 * m
        self.zi = 0.5 * self.face + clear              # cavity half-depth
        self.blend = 3.0 * m                           # saddle between the gear humps (cast)

        # Bearings sit just inside each end wall's outer face, bosses round them.
        self.bearing_z = [self.zi + 2.0 + 0.5 * s["B"] for s in self.shafts]
        self.boss_z = max(self.zi + 5.0 + s["B"] for s in self.shafts)

        # ---- the cast housing: split flange with through bolts and nuts ----
        spec = lookup_thread(bolt)
        bd = spec.nominal_dia_mm
        self.bolt = bolt
        self.bolt_d = bd
        self.bolt_pitch = spec.pitch_mm
        self.bolt_hole_r = 0.55 * bd
        self.head_s = 1.6 * bd                         # hex across flats
        self.head_k = 0.7 * bd
        self.nut_m = 0.8 * bd
        self.flange_t = 0.9 * bd                       # each half
        self.flange_w = 2.4 * bd + 2.0
        corner = self.head_s / math.sqrt(3.0)          # hex half across corners
        z_row = self.zi + self.wall + 0.5 * self.flange_w
        x_lo = self.x_lo_cav - self.wall
        x_hi = self.x_hi_cav + self.wall
        self.x_lo, self.x_hi = x_lo, x_hi
        # Two bolts flank each bearing boss on each side; one closes each end.
        bolts = [(x_lo - 0.5 * self.flange_w, 0.0), (x_hi + 0.5 * self.flange_w, 0.0)]
        for sx, s in zip(self.sx, self.shafts):
            off = s["boss_r"] + corner + 1.5
            x = sx - off if sx < 0.0 else sx + off
            bolts += [(x, z_row), (x, -z_row)]
        self.bolts = [b for b in bolts if not self._cut(b)]
        self.bolt_len = 2.0 * self.flange_t + self.nut_m + 2.0 * spec.pitch_mm
        self.bolt_lift = 2.0 * self.explode

        # Base plate with four hold-down holes: the foot bolt pattern both
        # housings share.
        self.base_t = max(self.wall, 1.2 * bd)
        self.base_hx = 0.5 * (x_hi - x_lo) + 2.2 * bd
        self.base_x = 0.5 * (x_lo + x_hi)
        self.base_hz = self.zi + self.wall + 3.5 * bd
        self.base_hole_r = 0.6 * bd
        inset = 1.3 * bd
        self.base_holes = [(self.base_x + sxn * (self.base_hx - inset), szn * (self.base_hz - inset))
                           for sxn in (-1.0, 1.0) for szn in (-1.0, 1.0)]

        # Oil plugs: fill on top of the pinion hump, drain low in the wheel end.
        pspec = lookup_thread(PLUG)
        self.plug = PLUG
        self.plug_r = 0.5 * pspec.nominal_dia_mm
        self.plug_x = self.x_p
        self.plug_top = self.ys + self.cav_r[0] + self.wall + 3.0   # top of the cast pad
        self.plug_pad_r = self.plug_r + 6.0
        self.plug_len = 12.0
        self.plug_collar_r, self.plug_collar_h = 12.0, 3.0         # DIN 908 collar
        self.drain_r = self.plug_r                                  # tapped: thread major
        self.drain_boss_r = self.plug_r + 5.0
        self.drain_len = 12.0                                       # spot face past the wall
        self.drain_y = self.floor_y + self.plug_r                   # cast: flush with the floor

        # Cast fins: plates across the housing that wrap its sides, roof and
        # end walls (stopping at the boss faces, so under each bore they are
        # also the end wall's ribs), at sand-casting proportions: the cast
        # wall thick at the edge farthest from the parting line, CAST_DRAFT
        # per face thicker toward it, a fin under each bore. They stop clear
        # of the flange bolts (a wrench-sized box) and the fill plug.
        self.c_ft = self.wall
        self.c_hf = CAST_FIN_H
        self.c_tan = math.tan(math.radians(CAST_DRAFT))
        self.c_inv = 1.0 / math.sqrt(1.0 + self.c_tan ** 2)
        self.c_dh = max(self.ys, self.cav_r[1] + self.wall + self.c_hf)        # farthest fin edge from the split
        self.c_hmax = 0.5 * self.c_ft + self.c_tan * self.c_dh                  # half-thickness at the split
        self.c_pitch = a / max(1, round(a / CAST_FIN_PITCH))
        k_lo = math.ceil((x_lo + self.c_hmax + 0.5 - self.x_p) / self.c_pitch)
        k_hi = math.floor((x_hi - self.c_hmax - 0.5 - self.x_p) / self.c_pitch)
        self.c_fins_x = [self.x_p + k * self.c_pitch for k in range(k_lo, k_hi + 1)]
        self.c_fin_xlo = self.c_fins_x[0] - self.c_hmax - 0.25
        self.c_fin_xhi = self.c_fins_x[-1] + self.c_hmax + 0.25
        self.c_bolt_clear = self.head_s                                        # box half-side round each bolt
        self.c_plug_clear = self.plug_collar_r + 3.0

        # ---- the printed housing --------------------------------------------
        t = SKIN
        self.p_t = t
        self.p_floor = t
        self.p_x_lo = self.x_lo_cav - t
        self.p_x_hi = self.x_hi_cav + t
        self.p_zo = self.zi + END_WALL                               # end wall outer face
        self.p_hf = FIN_H
        n_pitch = max(1, round(a / FIN_PITCH_TARGET))
        self.p_pitch = a / n_pitch                                   # a fin under each bore
        k_lo = math.ceil((self.p_x_lo + 0.5 * FIN_T + 0.5 - self.x_p) / self.p_pitch)
        k_hi = math.floor((self.p_x_hi - 0.5 * FIN_T - 0.5 - self.x_p) / self.p_pitch)
        self.p_cut = []                                              # (half-width, half-height) past each boss
        for s in self.shafts:
            b = s["boss_r"] + BOSS_CLEAR
            self.p_cut.append(((math.ceil(b / self.p_pitch - 0.5) + 0.5) * self.p_pitch, b))
        self.p_k = (k_lo, k_hi)
        self.p_fins_x = [self.x_p + k * self.p_pitch for k in range(k_lo, k_hi + 1)]
        self.p_fin_xlo = self.p_fins_x[0] - 0.5 * FIN_T - 0.25
        self.p_fin_xhi = self.p_fins_x[-1] + 0.5 * FIN_T + 0.25
        self.p_bore_r = [0.5 * s["D"] - STOCK for s in self.shafts]
        # Bolts: one at each end, one outboard of each boss front and back.
        # Each lug is a stadium from the bolt to the nearest point of the skin.
        # The head pocket through the fins is a rectangle whose x sides fall
        # in the gaps between fins (a round pocket would shave fins to
        # slivers where it grazes them), so a bolt among the fins sits
        # midway between two, past its boss.
        bolts = [(self.p_x_lo - BOLT_E, 0.0), (self.p_x_hi + BOLT_E, 0.0)]
        self.p_pockets = [POCKET_R, POCKET_R]                        # half-width in x of each pocket
        p = self.p_pitch
        for sx, s in zip(self.sx, self.shafts):
            sgn = -1.0 if sx < 0.0 else 1.0
            x, w = sx + sgn * (s["boss_r"] + POCKET_R + 1.0), POCKET_R
            if x + w > self.p_fin_xlo and x - w < self.p_fin_xhi:
                k = sgn * (s["boss_r"] + p + 0.5 - 0.5 * p) / p
                k = math.ceil(k) if sgn > 0 else math.floor(k)
                x, w = sx + (k + 0.5 * sgn) * p, p
            bolts += [(x, self.p_zo + BOLT_E), (x, -(self.p_zo + BOLT_E))]
            self.p_pockets += [w, w]
        # Each pocket as (x centre, x half-width): one whose outer side would
        # land on the sealing land past the end wall runs on past it instead
        # of shaving the land's slope to a sliver.
        pk = []
        for (bx, _), w in zip(bolts, self.p_pockets):
            e0, e1 = bx - w, bx + w
            if self.p_x_hi - 1.0 < e1 < self.p_x_hi + LAND_W + 1.0:
                e1 = self.p_x_hi + LAND_W + 1.0
            if self.p_x_lo - LAND_W - 1.0 < e0 < self.p_x_lo + 1.0:
                e0 = self.p_x_lo - LAND_W - 1.0
            pk.append((0.5 * (e0 + e1), 0.5 * (e1 - e0)))
        self.p_pockets = pk
        self.p_bolts = [b for b in bolts if not self._cut(b)]
        self.p_lugs = []
        for bx, bz in bolts:
            ax = min(max(bx, self.p_x_lo), self.p_x_hi)
            az = min(max(bz, -self.p_zo), self.p_zo)
            self.p_lugs.append((bx, bz, ax, az, math.hypot(bx - ax, bz - az) + LUG_R))
        self.p_lugs_all = bolts
        self.p_feet = []
        for hx, hz in self.base_holes:
            self.p_feet.append((hx, hz, min(max(hx, self.p_x_lo), self.p_x_hi),
                                min(max(hz, -self.p_zo), self.p_zo)))
        # Fill pad on the pinion arch, standing above the fins.
        ridge = self.ys + (self.cav_r[0] + t) / _COS                 # top of the pinion arch
        self.p_pad_yc = ridge - 4.0                                  # the pad's cone starts below the ridge
        self.p_plug_top = ridge + self.p_hf + 3.0
        self.p_drain_y = self.p_floor + self.plug_r                # machined thread flush with the floor
        self.p_bolt_len = LAND_T + 2.0 * bd + 1.0                   # M8 x 23 (round up to 25)

        # Shafts: one end just outside its bearing, the other out through
        # the boss as a keyed drive stub -- input to the front (+z), output
        # to the back, as on a typical inline reducer.
        self.stub_dir = [1.0, -1.0]
        self.stub_len = [1.6 * s["d"] for s in self.shafts]
        self.shaft_z = []                              # (z_min, z_max) per shaft
        for sd, L in zip(self.stub_dir, self.stub_len):
            ends = (-sd * (self.boss_z + 2.0), sd * (self.boss_z + L))
            self.shaft_z.append((min(ends), max(ends)))

    def _cut(self, b):
        """True if the cutaway quarter (x past the pinion axis, z toward the
        camera) takes this bolt."""
        return self.cutaway and b[0] > self.x_p and b[1] > 0.0


# ═══════════════════════════════════════════════════════════════════════════
#  SDF building blocks, in WGSL (the renderer) and NumPy (everything else)
# ═══════════════════════════════════════════════════════════════════════════

def _f(v):
    """A Python number as a WGSL f32 literal."""
    return f"({float(v)!r})"


_WGSL_BLOCKS = f"""
fn PFX_smin(a: f32, c: f32, kk: f32) -> f32 {{
    let h = max(kk - abs(a - c), 0.0) / kk;
    return min(a, c) - h * h * kk * 0.25;
}}
fn PFX_box2(x: f32, y: f32, hx: f32, hy: f32) -> f32 {{
    let dx = abs(x) - hx;
    let dy = abs(y) - hy;
    return length(vec2<f32>(max(dx, 0.0), max(dy, 0.0))) + min(max(dx, dy), 0.0);
}}
// 2D slot along z: a feather key / end-milled keyway outline.
fn PFX_stadium(x: f32, z: f32, half_w: f32, half_len: f32) -> f32 {{
    let u = max(abs(z) - (half_len - half_w), 0.0);
    return length(vec2<f32>(x, u)) - half_w;
}}
// Hex prism along Y, across-flats s, with the usual 30-degree chamfer.
fn PFX_hex_nut(x: f32, y: f32, z: f32, s: f32, half_h: f32) -> f32 {{
    let ax = abs(x);
    let az = abs(z);
    let flat = max(az, 0.8660254 * ax + 0.5 * az) - 0.5 * s;
    let hexp = max(flat, abs(y) - half_h);
    let chamfer = (length(vec2<f32>(x, z)) - 0.475 * s) * 0.5 + (abs(y) - half_h) * 0.8660254;
    return max(hexp, chamfer);
}}
// Teardrop round +y: a circle of radius r with flanks {DESIGN_ANGLE:g} deg from
// horizontal meeting at a point above it (convex, exact outside).
fn PFX_tear(x: f32, y: f32, r: f32) -> f32 {{
    let ax = abs(x);
    let hh = r * {_f(1.0 / _COS)};
    let s = ax * {_f(_COS)} - (y - hh) * {_f(_SIN)};
    let apex = length(vec2<f32>(ax, y - hh));
    let circ = length(vec2<f32>(ax, y)) - r;
    let flank = ax * {_f(_SIN)} + y * {_f(_COS)} - r;
    return select(select(flank, circ, s > r * {_f(_TAN)}), apex, s < 0.0);
}}
// Distance in a plane from (x, z) to the segment (bx, bz)-(ax, az).
fn PFX_seg2(x: f32, z: f32, bx: f32, bz: f32, ax: f32, az: f32) -> f32 {{
    let pa = vec2<f32>(x - bx, z - bz);
    let ba = vec2<f32>(ax - bx, az - bz);
    let h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-12), 0.0, 1.0);
    return length(pa - ba * h);
}}
"""


def _hyp(u, v):
    return np.sqrt(u * u + v * v)


def _smin(a, b, k):
    h = np.maximum(k - np.abs(a - b), 0.0) / k
    return np.minimum(a, b) - h * h * k * 0.25


def _box2(x, y, hx, hy):
    dx = np.abs(x) - hx
    dy = np.abs(y) - hy
    return _hyp(np.maximum(dx, 0.0), np.maximum(dy, 0.0)) + np.minimum(np.maximum(dx, dy), 0.0)


def _stadium(x, z, half_w, half_len):
    """2D slot along z: a feather key / end-milled keyway outline."""
    u = np.maximum(np.abs(z) - (half_len - half_w), 0.0)
    return _hyp(x, u) - half_w


def _hex_nut(x, y, z, s, half_h):
    """Hex prism along Y, across-flats s, with the usual 30-degree chamfer."""
    ax, az = np.abs(x), np.abs(z)
    flat = np.maximum(az, 0.8660254 * ax + 0.5 * az) - 0.5 * s
    hexp = np.maximum(flat, np.abs(y) - half_h)
    chamfer = (_hyp(x, z) - 0.475 * s) * 0.5 + (np.abs(y) - half_h) * 0.8660254
    return np.maximum(hexp, chamfer)


def _tear(x, y, r):
    """Teardrop round +y: a circle of radius r with DESIGN_ANGLE flanks
    meeting at a point r / cos(angle) above its centre."""
    ax = np.abs(x)
    hh = r / _COS
    s = ax * _COS - (y - hh) * _SIN
    apex = _hyp(ax, y - hh)
    circ = _hyp(ax, y) - r
    flank = ax * _SIN + y * _COS - r
    return np.where(s < 0.0, apex, np.where(s > r * _TAN, circ, flank))


def _seg2(x, z, bx, bz, ax, az):
    """Distance in a plane from (x, z) to the segment (bx, bz)-(ax, az)."""
    pax, paz = x - bx, z - bz
    bax, baz = ax - bx, az - bz
    h = np.clip((pax * bax + paz * baz) / max(bax * bax + baz * baz, 1e-12), 0.0, 1.0)
    return _hyp(pax - bax * h, paz - baz * h)


# Part selectors.
(_HOUSING, _LID, _PINION, _WHEEL, _SHAFTS, _KEYS, _BEARINGS, _FASTENERS,
 _CAST_HOUSING, _CAST_LID) = range(10)


class GearboxPart(CustomSDF):
    """One part of the gearbox, selected by `part`.

    Every dimension is a plain Python float or list, written into the part's
    WGSL as a literal (lists unrolled), so each instance carries only its own
    geometry. The fasteners part adds the stock `Thread` primitives to it
    through `custom_ir()`. `machined=False` gives the housing as it comes off
    the printer (undersize seats and tap holes) instead of as assembled.
    """

    EXACT = False
    LIPSCHITZ = 1.0

    def __init__(self, part, design, bounds, threads=(), machined=True, cast=False, **kwargs):
        super().__init__(**kwargs)
        self.threads = list(threads)
        g = design
        self.g = g
        self.part = part
        self.machined = bool(machined)
        self.cast = bool(cast)                 # fasteners: hex bolts and nuts for the cast flange
        self.bounds_min, self.bounds_max = bounds

        # Flat copies for the SDF bodies.
        self.ys, self.wall, self.zi, self.floor_y = g.ys, g.wall, g.zi, g.floor_y
        self.sx = g.sx
        self.cav_r = g.cav_r
        self.x_lo_cav = g.x_lo_cav
        self.x_hi_cav = g.x_hi_cav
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
        self.c_ft, self.c_hf, self.c_tan, self.c_inv = g.c_ft, g.c_hf, g.c_tan, g.c_inv
        self.c_dh, self.c_hmax, self.c_pitch = g.c_dh, g.c_hmax, g.c_pitch
        self.c_fin_xlo, self.c_fin_xhi = g.c_fin_xlo, g.c_fin_xhi
        self.c_bolt_clear, self.c_plug_clear = g.c_bolt_clear, g.c_plug_clear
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

        # Fasteners, cast flange: hex heads (lifted with the exploded bolts) and nuts.
        self.head_s, self.head_half = g.head_s, 0.5 * g.head_k
        self.nut_half = 0.5 * g.nut_m
        self.head_y = g.ys + g.flange_t + g.explode + g.bolt_lift + 0.5 * g.head_k
        self.nut_y = g.ys - g.flange_t - 0.5 * g.nut_m
        # Printed: cap-screw heads on the lid lugs, plug collars.
        self.cap_y = g.ys + LAND_T + g.explode + g.bolt_lift + 0.5 * HEAD_K
        self.fill_top = (g.p_plug_top if not cast else g.plug_top) + 2.0 * g.explode
        drain_face = (g.p_x_hi if not cast else g.x_hi) + g.drain_len
        self.drain_face = drain_face + g.explode
        self.drain_y_hw = g.p_drain_y if not cast else g.drain_y

        # Printed housing.
        self.p_t, self.p_floor, self.p_zo, self.p_hf = g.p_t, g.p_floor, g.p_zo, g.p_hf
        self.p_x_lo, self.p_x_hi = g.p_x_lo, g.p_x_hi
        self.p_pitch, self.p_fin_x0 = g.p_pitch, g.x_p
        self.p_cut = g.p_cut
        self.p_k = g.p_k
        self.p_fin_xlo, self.p_fin_xhi = g.p_fin_xlo, g.p_fin_xhi
        self.p_lugs = g.p_lugs
        self.p_pockets = g.p_pockets
        self.p_feet = g.p_feet
        self.p_pad_yc, self.p_plug_top = g.p_pad_yc, g.p_plug_top
        self.p_drain_y = g.p_drain_y
        self.p_bore_r = g.p_bore_r
        self.tap_r = 0.5 * g.bolt_d if machined else TAP_PRINT_R
        self.plug_hole_r = g.plug_r if machined else PLUG_PRINT_R
        self.drain_x_face = g.p_x_hi + g.drain_len

        if part in (_HOUSING, _LID):
            self.HELPERS = _WGSL_BLOCKS + self._wgsl_printed()
        elif part in (_CAST_HOUSING, _CAST_LID):
            self.HELPERS = _WGSL_BLOCKS + self._wgsl_casting()
        else:
            self.HELPERS = _WGSL_BLOCKS
        self.WGSL = self._wgsl_body()

    def sdf_bounds(self):
        return self.bounds_min, self.bounds_max

    def custom_ir(self):
        """The fasteners are this part's heads, nuts and collars plus the stock
        Thread primitives (bolt shanks, plugs); every other part is just its
        own formula."""
        node = super().custom_ir()
        if self.part == _FASTENERS:
            from fluidform.ir import from_objects, nodes as n
            for t in self.threads:
                node = n.Union(node, from_objects.primitive(t))
        return node

    # --- printed housing -------------------------------------------------

    def _wgsl_printed(self):
        """PFX_pprofile and PFX_pcast, the closed printed housing (see _pcast)."""
        t = self.p_t
        sumpc = (0.5 * (self.x_lo_cav + self.x_hi_cav), 0.5 * (self.p_floor + self.ys))
        sumph = (0.5 * (self.x_hi_cav - self.x_lo_cav), 0.5 * (self.ys - self.p_floor))
        out = f"""
fn PFX_pprofile(x: f32, y: f32) -> f32 {{
    let c0 = PFX_tear(x - {_f(self.sx[0])}, y - {_f(self.ys)}, {_f(self.cav_r[0])});
    let c1 = PFX_tear(x - {_f(self.sx[1])}, y - {_f(self.ys)}, {_f(self.cav_r[1])});
    let sump = PFX_box2(x - {_f(sumpc[0])}, y - {_f(sumpc[1])}, {_f(sumph[0])}, {_f(sumph[1])});
    return min(min(c0, c1), sump);
}}
fn PFX_pbody(x: f32, y: f32, az: f32) -> f32 {{
    let outer = min(PFX_pprofile(x, y), PFX_box2(x - {_f(sumpc[0])}, y - {_f(0.5 * self.ys - 10.0)}, {_f(sumph[0])}, {_f(0.5 * self.ys + 10.0)}));
    return max(outer - {_f(t)}, az - {_f(self.p_zo)});
}}
fn PFX_pfin(q: vec3<f32>, xk: f32) -> f32 {{
    let az = abs(q.z);
    var zone = max(PFX_pbody(xk, q.y, az) - {_f(self.p_hf)}, -q.y);
"""
        for i in range(2):
            w, b = self.p_cut[i]
            out += (f"    zone = max(zone, -max(max(abs(q.x - {_f(self.sx[i])}) - {_f(w)}, {_f(self.ys - b)} - q.y),"
                    f" max((q.y - {_f(self.ys + b)} - {_f(_TAN)} * (az - {_f(self.boss_z)})) * {_f(_INV)}, {_f(self.boss_z)} - az)));\n")
        out += f"""    return max(abs(q.x - xk) - {_f(0.5 * FIN_T)}, zone);
}}
fn PFX_pcast(q: vec3<f32>) -> f32 {{
    let prof = PFX_pprofile(q.x, q.y);
    let az = abs(q.z);
    let body = PFX_pbody(q.x, q.y, az);
    var solid = body;
    let xk = {_f(self.p_fin_x0)} + {_f(self.p_pitch)} * round((q.x - {_f(self.p_fin_x0)}) / {_f(self.p_pitch)});
    var fins = min(min(PFX_pfin(q, xk - {_f(self.p_pitch)}), PFX_pfin(q, xk)), PFX_pfin(q, xk + {_f(self.p_pitch)}));
    fins = min(fins, {_f(2.0 * self.p_pitch - 0.5 * FIN_T)} - abs(q.x - xk));
    fins = max(fins, max({_f(self.p_fin_xlo)} - q.x, q.x - {_f(self.p_fin_xhi)}));
    solid = min(solid, fins);
    let land = max(body - {_f(LAND_W)}, (abs(q.y - {_f(self.ys)}) - {_f(LAND_T)} - {_f(_TAN)} * ({_f(LAND_W)} - body)) * {_f(_INVB)});
    solid = min(solid, land);
"""
        for bx, bz, ax, az, E in self.p_lugs:
            out += (f"    solid = min(solid, max(max(PFX_seg2(q.x, q.z, {_f(bx)}, {_f(bz)}, {_f(ax)}, {_f(az)}) - {_f(LUG_R)},"
                    f" q.y - {_f(self.ys + LAND_T)}),"
                    f" ({_f(self.ys - LUG_L)} - {_f(_TAN)} * ({_f(E)} - body) - q.y) * {_f(_INVB)}));\n")
        for hx, hz, ax, az in self.p_feet:
            out += (f"    solid = min(solid, max(max(PFX_seg2(q.x, q.z, {_f(hx)}, {_f(hz)}, {_f(ax)}, {_f(az)}) - {_f(FOOT_R)},"
                    f" q.y - {_f(FOOT_H)}), -q.y));\n")
        for i in range(2):
            out += (f"    solid = min(solid, max(PFX_tear(q.x - {_f(self.sx[i])}, abs(q.y - {_f(self.ys)}), {_f(self.boss_r[i])}),"
                    f" az - {_f(self.boss_z)}));\n")
        out += f"""    let rho = length(vec2<f32>(q.x - {_f(self.plug_x)}, q.z));
    let pad = max(max(rho - {_f(self.plug_pad_r)}, (rho - {_f(self.plug_pad_r)} + {_f(_CT)} * ({_f(self.p_pad_yc)} - q.y)) * {_f(_INVC)}),
                  q.y - {_f(self.p_plug_top)});
    solid = min(solid, pad);
    let dboss = max(max(PFX_tear(q.z, {_f(self.p_drain_y)} - q.y, {_f(self.g.drain_boss_r)}), q.x - {_f(self.drain_x_face)}),
                    max(-q.y, {_f(self.x_hi_cav - 5.0)} - q.x));
    solid = min(solid, dboss);
    var bores = 1e9;
"""
        for i in range(2):
            out += f"    bores = min(bores, PFX_tear(q.x - {_f(self.sx[i])}, q.y - {_f(self.ys)}, {_f(self.p_bore_r[i])}));\n"
            if self.machined:
                out += (f"    bores = min(bores, length(vec2<f32>(q.x - {_f(self.sx[i])}, q.y - {_f(self.ys)}))"
                        f" - {_f(self.bore_r[i])});\n")
        out += f"""    var air = min(max(prof, az - {_f(self.zi)}), bores);
    air = min(air, max(rho - {_f(self.plug_hole_r)}, {_f(self.ys + 1.0)} - q.y));
    air = min(air, max(PFX_tear(q.z, q.y - {_f(self.p_drain_y)}, {_f(self.plug_hole_r)}), {_f(self.x_hi_cav - 1.0)} - q.x));
"""
        for (bx, bz, _, _, _), w in zip(self.p_lugs, self.p_pockets):
            out += f"""    {{
        let rb = length(vec2<f32>(q.x - {_f(bx)}, q.z - {_f(bz)}));
        air = min(air, max(rb - {_f(CLEAR_R)}, {_f(self.ys)} - q.y));
        air = min(air, max(PFX_box2(q.x - {_f(w[0])}, q.z - {_f(bz)}, {_f(w[1])}, {_f(POCKET_R)}), {_f(self.ys + LAND_T)} - q.y));
        air = min(air, max(max(rb - {_f(self.tap_r)}, {_f(self.ys - TAP_DEPTH)} - q.y), q.y - {_f(self.ys)}));
    }}
"""
        for hx, hz in self.base_holes:
            out += f"    air = min(air, length(vec2<f32>(q.x - {_f(hx)}, q.z - {_f(hz)})) - {_f(self.base_hole_r)});\n"
        zc0 = self.zi - GUTTER_W
        gc = self.zi - 0.5 * GROOVE_W
        out += f"""    var d = max(solid, -air);
    let zc = az - {_f(zc0)};
    var gut = max(max(max(-zc, az - {_f(self.zi + 0.5)}), max(q.y - {_f(self.ys)}, prof - 0.5)),
                  ({_f(self.ys - GUTTER_H)} - {_f(_TAN)} * zc - q.y) * {_f(_INV)});
    gut = max(gut, -max(abs(az - {_f(gc)}) - {_f(0.5 * GROOVE_W)}, {_f(self.ys - GROOVE_D)} - q.y));
    gut = max(gut, -min(abs(q.x - {_f(self.sx[0])}) - {_f(self.bore_r[0] + 1.0)}, abs(q.x - {_f(self.sx[1])}) - {_f(self.bore_r[1] + 1.0)}));
    d = min(d, gut);
"""
        if self.cutaway:
            out += f"    d = max(d, min(q.x - {_f(self.x_cut)}, q.z));\n"
        return out + "    return d;\n}\n"

    def _pprofile(self, x, y):
        """Cavity outline in the XY plane: a pointed arch round each gear over
        a sump box."""
        c0 = _tear(x - self.sx[0], y - self.ys, self.cav_r[0])
        c1 = _tear(x - self.sx[1], y - self.ys, self.cav_r[1])
        sump = _box2(x - 0.5 * (self.x_lo_cav + self.x_hi_cav), y - 0.5 * (self.p_floor + self.ys),
                     0.5 * (self.x_hi_cav - self.x_lo_cav), 0.5 * (self.ys - self.p_floor))
        return np.minimum(np.minimum(c0, c1), sump)

    def _p_outer(self, x, y, prof):
        """The skin's outer outline: the cavity outline with its sump run on
        down through the bed, so the skin meets the bed square (a rounded
        bottom edge would be a small overhang)."""
        cx, hx = 0.5 * (self.x_lo_cav + self.x_hi_cav), 0.5 * (self.x_hi_cav - self.x_lo_cav)
        return np.minimum(prof, _box2(x - cx, y - (0.5 * self.ys - 10.0), hx, 0.5 * self.ys + 10.0))

    def _p_body(self, x, y, z):
        """The skin's outer solid (cavity included); > 0 is the distance out of it."""
        return np.maximum(self._p_outer(x, y, self._pprofile(x, y)) - self.p_t, np.abs(z) - self.p_zo)

    def _p_air(self, x, y, z):
        """Everything printed or machined away inside the housing: cavity, bores, holes."""
        prof = self._pprofile(x, y)
        az = np.abs(z)
        bores = np.full_like(x, 1e9)
        for i in range(2):
            bores = np.minimum(bores, _tear(x - self.sx[i], y - self.ys, self.p_bore_r[i]))
            if self.machined:
                bores = np.minimum(bores, _hyp(x - self.sx[i], y - self.ys) - self.bore_r[i])
        rho = _hyp(x - self.plug_x, z)
        air = np.minimum(np.maximum(prof, az - self.zi), bores)
        air = np.minimum(air, np.maximum(rho - self.plug_hole_r, (self.ys + 1.0) - y))
        air = np.minimum(air, np.maximum(_tear(z, y - self.p_drain_y, self.plug_hole_r), (self.x_hi_cav - 1.0) - x))
        for (bx, bz, _, _, _), w in zip(self.p_lugs, self.p_pockets):
            rb = _hyp(x - bx, z - bz)
            air = np.minimum(air, np.maximum(rb - CLEAR_R, self.ys - y))
            air = np.minimum(air, np.maximum(_box2(x - w[0], z - bz, w[1], POCKET_R), (self.ys + LAND_T) - y))
            air = np.minimum(air, np.maximum(np.maximum(rb - self.tap_r, (self.ys - TAP_DEPTH) - y), y - self.ys))
        for hx, hz in self.base_holes:
            air = np.minimum(air, _hyp(x - hx, z - hz) - self.base_hole_r)
        return air, bores

    def _p_fin(self, x, y, az, xk, half):
        """One vertical fin plate centred on x = xk, `half` thick each side.
        Its outline is the skin offset by p_hf, taken at the fin's own x, so
        its edge is square to its faces (no knife edge over the roof's slope)."""
        zone = np.maximum(self._p_outer_body(xk, y, az) - self.p_hf, -y)
        # Past the boss faces the fins stop short of the bearing covers:
        # whole fins go (the cut's sides fall in the gaps, so no fin is
        # shaved to a sliver), over a flat floor and under a 47 deg roof
        # that slopes in z, so each fin's end is square and prints.
        for i in range(2):
            w, b = self.p_cut[i]
            cut = np.maximum(np.maximum(np.abs(x - self.sx[i]) - w, (self.ys - b) - y),
                             np.maximum((y - (self.ys + b) - _TAN * (az - self.boss_z)) * _INV, self.boss_z - az))
            zone = np.maximum(zone, -cut)
        return np.maximum(np.abs(x - xk) - half, zone)

    def _p_outer_body(self, x, y, az):
        return np.maximum(self._p_outer(x, y, self._pprofile(x, y)) - self.p_t, az - self.p_zo)

    def _pcast(self, x, y, z, fins="fins"):
        """The whole closed printed housing, before it is split into base and
        lid. `fins`: "fins" (the part), "none" (no fins) or "fill" (the fin
        zone solid: the envelope the thermal model radiates from)."""
        prof = self._pprofile(x, y)
        az = np.abs(z)
        body = np.maximum(self._p_outer(x, y, prof) - self.p_t, az - self.p_zo)
        solid = body
        if fins != "none":
            # The two fins either side of x, exactly (each fin's own field is
            # 1-Lipschitz, so their min is too).
            if fins == "fill":
                # The fins' smooth outer envelope, first fin face to last.
                fin = np.maximum(self._p_fin(x, y, az, x, 1.0),
                                 np.maximum(self.p_fin_xlo - x, x - self.p_fin_xhi))
            else:
                # The three fins nearest x exactly, and for every other fin
                # the bound |x - x_j| - t/2 >= 2 p - |x - x_k| - t/2: the min
                # is continuous and 1-Lipschitz. Clipped to the finned span.
                p = self.p_pitch
                xk = self.p_fin_x0 + p * np.round((x - self.p_fin_x0) / p)
                fin = np.minimum(np.minimum(self._p_fin(x, y, az, xk - p, 0.5 * FIN_T),
                                            self._p_fin(x, y, az, xk, 0.5 * FIN_T)),
                                 self._p_fin(x, y, az, xk + p, 0.5 * FIN_T))
                fin = np.minimum(fin, (2.0 * p - 0.5 * FIN_T) - np.abs(x - xk))
                fin = np.maximum(fin, np.maximum(self.p_fin_xlo - x, x - self.p_fin_xhi))
            solid = np.minimum(solid, fin)
        # Sealing land round the split face, on a 47 deg wedge each side.
        land = np.maximum(body - LAND_W, (np.abs(y - self.ys) - LAND_T - _TAN * (LAND_W - body)) * _INVB)
        solid = np.minimum(solid, land)
        # Bolt lugs: flat top under the lid's cap screw, a tapped boss below
        # the split face standing on a wedge back to the wall.
        for bx, bz, ax, az_, E in self.p_lugs:
            lug = np.maximum(np.maximum(_seg2(x, z, bx, bz, ax, az_) - LUG_R, y - (self.ys + LAND_T)),
                             ((self.ys - LUG_L) - _TAN * (E - body) - y) * _INVB)
            solid = np.minimum(solid, lug)
        for hx, hz, ax, az_ in self.p_feet:
            foot = np.maximum(np.maximum(_seg2(x, z, hx, hz, ax, az_) - FOOT_R, y - FOOT_H), -y)
            solid = np.minimum(solid, foot)
        # Bearing bosses pointed top and bottom: a keel underneath, landing on
        # the fin below the bore, and a crown that closes over the bore's own.
        for i in range(2):
            boss = np.maximum(_tear(x - self.sx[i], np.abs(y - self.ys), self.boss_r[i]), az - self.boss_z)
            solid = np.minimum(solid, boss)
        # Fill pad on the pinion arch: a cylinder over a 47 deg cone.
        rho = _hyp(x - self.plug_x, z)
        pad = np.maximum(np.maximum(rho - self.plug_pad_r,
                                    (rho - self.plug_pad_r + _CT * (self.p_pad_yc - y)) * _INVC),
                         y - self.p_plug_top)
        solid = np.minimum(solid, pad)
        # Drain boss low on the wheel end, keeled, standing on the bed.
        dboss = np.maximum(np.maximum(_tear(z, self.p_drain_y - y, self.g.drain_boss_r), x - self.drain_x_face),
                           np.maximum(-y, (self.x_hi_cav - 5.0) - x))
        solid = np.minimum(solid, dboss)
        air, bores = self._p_air(x, y, z)
        d = np.maximum(solid, -air)
        # Oil gutters: a 47 deg corbel along each end wall under the split
        # face, with a groove along it.
        zc = az - (self.zi - GUTTER_W)
        gut = np.maximum(np.maximum(np.maximum(-zc, az - (self.zi + 0.5)), np.maximum(y - self.ys, prof - 0.5)),
                         ((self.ys - GUTTER_H) - _TAN * zc - y) * _INV)
        gc = self.zi - 0.5 * GROOVE_W
        gut = np.maximum(gut, -np.maximum(np.abs(az - gc) - (0.5 * GROOVE_W), (self.ys - GROOVE_D) - y))
        # The gutters stop square either side of each bore, so the oil runs
        # off their ends onto the bearings.
        gut = np.maximum(gut, -np.minimum(np.abs(x - self.sx[0]) - (self.bore_r[0] + 1.0),
                                          np.abs(x - self.sx[1]) - (self.bore_r[1] + 1.0)))
        d = np.minimum(d, gut)
        if self.cutaway:
            d = np.maximum(d, np.minimum(x - self.x_cut, z))
        return d

    # --- cast housing (the baseline) --------------------------------------

    def _wgsl_casting(self):
        """PFX_profile and PFX_casting, the closed cast housing (see _casting)."""
        sumpc = (0.5 * (self.x_lo_cav + self.x_hi_cav), 0.5 * (self.floor_y + self.ys))
        sumph = (0.5 * (self.x_hi_cav - self.x_lo_cav), 0.5 * (self.ys - self.floor_y))
        g = self.g
        out = f"""
fn PFX_profile(x: f32, y: f32) -> f32 {{
    let c0 = length(vec2<f32>(x - {_f(self.sx[0])}, y - {_f(self.ys)})) - {_f(self.cav_r[0])};
    let c1 = length(vec2<f32>(x - {_f(self.sx[1])}, y - {_f(self.ys)})) - {_f(self.cav_r[1])};
    let sump = PFX_box2(x - {_f(sumpc[0])}, y - {_f(sumpc[1])}, {_f(sumph[0])}, {_f(sumph[1])});
    return min(PFX_smin(c0, c1, {_f(self.blend)}), sump);
}}
fn PFX_cskin(x: f32, y: f32, az: f32) -> f32 {{
    return max(PFX_profile(x, y) - {_f(self.wall)}, az - {_f(self.zi + self.wall)});
}}
fn PFX_cfin(q: vec3<f32>, xk: f32) -> f32 {{
    let az = abs(q.z);
    let zone = max(max(PFX_cskin(xk, q.y, az) - {_f(self.c_hf)}, -q.y), az - {_f(self.boss_z)});
    let half = {_f(0.5 * self.c_ft)} + {_f(self.c_tan)} * max({_f(self.c_dh)} - abs(q.y - {_f(self.ys)}), 0.0);
    return max((abs(q.x - xk) - half) * {_f(self.c_inv)}, zone);
}}
fn PFX_casting(q: vec3<f32>) -> f32 {{
    let prof = PFX_profile(q.x, q.y);
    let az = abs(q.z);
    let body = max(prof - {_f(self.wall)}, az - {_f(self.zi + self.wall)});
    let flange = max(max(prof - {_f(self.wall + self.flange_w)}, az - {_f(self.zi + self.wall + self.flange_w)}),
                     abs(q.y - {_f(self.ys)}) - {_f(self.flange_t)});
    let base = max(PFX_box2(q.x - {_f(self.base_x)}, q.z, {_f(self.base_hx)}, {_f(self.base_hz)}),
                   abs(q.y - {_f(0.5 * self.base_t)}) - {_f(0.5 * self.base_t)});
    let pad = max(length(vec2<f32>(q.x - {_f(self.plug_x)}, q.z)) - {_f(self.plug_pad_r)},
                  max(q.y - {_f(self.plug_top)}, {_f(self.ys + self.cav_r[0])} - q.y));
    let dboss = max(max(length(vec2<f32>(q.y - {_f(g.drain_y)}, q.z)) - {_f(g.drain_boss_r)}, q.x - {_f(g.x_hi + g.drain_len)}),
                    {_f(self.x_hi_cav)} - q.x);
    var solid = PFX_smin(body, flange, 3.0);
    solid = PFX_smin(solid, base, 5.0);
    solid = PFX_smin(solid, pad, 4.0);
    solid = min(solid, dboss);
    var bores = 1e9;
"""
        for i in range(2):
            out += f"""    {{
        let rr = length(vec2<f32>(q.x - {_f(self.sx[i])}, q.y - {_f(self.ys)}));
        solid = PFX_smin(solid, max(rr - {_f(self.boss_r[i])}, az - {_f(self.boss_z)}), 4.0);
        bores = min(bores, rr - {_f(self.bore_r[i])});
    }}
"""
        p, x0 = self.c_pitch, self.sx[0]
        out += f"""    let xk = {_f(x0)} + {_f(p)} * round((q.x - {_f(x0)}) / {_f(p)});
    var fins = min(min(PFX_cfin(q, xk - {_f(p)}), PFX_cfin(q, xk)), PFX_cfin(q, xk + {_f(p)}));
    fins = min(fins, ({_f(2.0 * p - self.c_hmax)} - abs(q.x - xk)) * {_f(self.c_inv)});
    fins = max(fins, max({_f(self.c_fin_xlo)} - q.x, q.x - {_f(self.c_fin_xhi)}));
"""
        for bx, bz in self.bolts:
            out += (f"    fins = max(fins, -PFX_box2(q.x - {_f(bx)}, q.z - {_f(bz)},"
                    f" {_f(self.c_bolt_clear)}, {_f(self.c_bolt_clear)}));\n")
        out += (f"    fins = max(fins, -max(length(vec2<f32>(q.x - {_f(self.plug_x)}, q.z)) - {_f(self.c_plug_clear)},"
                f" {_f(self.ys)} - q.y));\n")
        out += "    solid = PFX_smin(solid, fins, 2.0);\n"
        out += f"    var holes = max(length(vec2<f32>(q.x - {_f(self.plug_x)}, q.z)) - {_f(self.plug_r)}, {_f(self.ys)} - q.y);\n"
        out += (f"    holes = min(holes, max(length(vec2<f32>(q.y - {_f(g.drain_y)}, q.z)) - {_f(g.drain_r)},"
                f" {_f(self.x_hi_cav - 1.0)} - q.x));\n")
        out += f"    let in_flange = abs(q.y - {_f(self.ys)}) - {_f(self.flange_t + 1.0)};\n"
        for bx, bz in self.bolts:
            out += (f"    holes = min(holes, max(length(vec2<f32>(q.x - {_f(bx)}, q.z - {_f(bz)}))"
                    f" - {_f(self.bolt_hole_r)}, in_flange));\n")
        for hx, hz in self.base_holes:
            out += f"    holes = min(holes, length(vec2<f32>(q.x - {_f(hx)}, q.z - {_f(hz)})) - {_f(self.base_hole_r)});\n"
        out += f"""    let cavity = max(prof, az - {_f(self.zi)});
    var d = max(solid, -min(min(cavity, bores), holes));
"""
        if self.cutaway:
            out += f"    d = max(d, min(q.x - {_f(self.x_cut)}, q.z));\n"
        return out + "    return d;\n}\n"

    def _profile(self, x, y):
        """Cast cavity outline in the XY plane: a circle round each gear,
        blended into each other over the top, over a sump box below the shaft line."""
        c0 = _hyp(x - self.sx[0], y - self.ys) - self.cav_r[0]
        c1 = _hyp(x - self.sx[1], y - self.ys) - self.cav_r[1]
        sump = _box2(x - 0.5 * (self.x_lo_cav + self.x_hi_cav), y - 0.5 * (self.floor_y + self.ys),
                     0.5 * (self.x_hi_cav - self.x_lo_cav), 0.5 * (self.ys - self.floor_y))
        return np.minimum(_smin(c0, c1, self.blend), sump)

    def _cast_air(self, x, y, z):
        prof = self._profile(x, y)
        az = np.abs(z)
        bores = np.full_like(x, 1e9)
        for i in range(2):
            bores = np.minimum(bores, _hyp(x - self.sx[i], y - self.ys) - self.bore_r[i])
        holes = np.maximum(_hyp(x - self.plug_x, z) - self.plug_r, self.ys - y)
        holes = np.minimum(holes, np.maximum(_hyp(y - self.g.drain_y, z) - self.g.drain_r, (self.x_hi_cav - 1.0) - x))
        in_flange = np.abs(y - self.ys) - (self.flange_t + 1.0)
        for bx, bz in self.bolts:
            holes = np.minimum(holes, np.maximum(_hyp(x - bx, z - bz) - self.bolt_hole_r, in_flange))
        for hx, hz in self.base_holes:
            holes = np.minimum(holes, _hyp(x - hx, z - hz) - self.base_hole_r)
        cavity = np.maximum(prof, az - self.zi)
        return np.minimum(np.minimum(cavity, bores), holes)

    def _c_skin(self, x, y, az):
        """The cast housing's plain outer skin (no flange, bosses or fins)."""
        return np.maximum(self._profile(x, y) - self.wall, az - (self.zi + self.wall))

    def _c_fin(self, x, y, az, xk, fill=False):
        """One cast fin plate on x = xk: the skin offset by c_hf at the fin's
        own x, out to the boss faces, its half-thickness growing by the draft
        toward the parting line (normalised, so still 1-Lipschitz). `fill`:
        the envelope alone, no thickness."""
        zone = np.maximum(np.maximum(self._c_skin(xk, y, az) - self.c_hf, -y), az - self.boss_z)
        if fill:
            return zone
        half = 0.5 * self.c_ft + self.c_tan * np.maximum(self.c_dh - np.abs(y - self.ys), 0.0)
        return np.maximum((np.abs(x - xk) - half) * self.c_inv, zone)

    def _c_fins(self, x, y, z, fill=False):
        az = np.abs(z)
        if fill:
            fin = self._c_fin(x, y, az, x, fill=True)
        else:
            # The three fins nearest x exactly, a lower bound for the rest
            # (as the printed fins).
            p, x0 = self.c_pitch, self.sx[0]
            xk = x0 + p * np.round((x - x0) / p)
            fin = np.minimum(np.minimum(self._c_fin(x, y, az, xk - p), self._c_fin(x, y, az, xk)),
                             self._c_fin(x, y, az, xk + p))
            fin = np.minimum(fin, (2.0 * p - self.c_hmax - np.abs(x - xk)) * self.c_inv)
        fin = np.maximum(fin, np.maximum(self.c_fin_xlo - x, x - self.c_fin_xhi))
        for bx, bz in self.bolts:
            fin = np.maximum(fin, -_box2(x - bx, z - bz, self.c_bolt_clear, self.c_bolt_clear))
        return np.maximum(fin, -np.maximum(_hyp(x - self.plug_x, z) - self.c_plug_clear, self.ys - y))

    def _casting(self, x, y, z, fins="fins"):
        """The whole closed cast housing, before it is split into base and
        lid. `fins`: "fins" (the part), "none" or "fill" (the fin zone solid,
        the envelope the thermal model radiates from)."""
        prof = self._profile(x, y)
        az = np.abs(z)
        body = np.maximum(prof - self.wall, az - (self.zi + self.wall))
        flange = np.maximum(np.maximum(prof - (self.wall + self.flange_w),
                                       az - (self.zi + self.wall + self.flange_w)),
                            np.abs(y - self.ys) - self.flange_t)
        base = np.maximum(_box2(x - self.base_x, z, self.base_hx, self.base_hz),
                          np.abs(y - 0.5 * self.base_t) - 0.5 * self.base_t)
        # Filler-plug pad: a short boss on top of the pinion hump only.
        pad = np.maximum(_hyp(x - self.plug_x, z) - self.plug_pad_r,
                         np.maximum(y - self.plug_top, (self.ys + self.cav_r[0]) - y))
        g = self.g
        dboss = np.maximum(np.maximum(_hyp(y - g.drain_y, z) - g.drain_boss_r, x - (g.x_hi + g.drain_len)),
                           self.x_hi_cav - x)
        solid = _smin(body, flange, 3.0)
        solid = _smin(solid, base, 5.0)
        solid = _smin(solid, pad, 4.0)
        solid = np.minimum(solid, dboss)
        for i in range(2):
            rr = _hyp(x - self.sx[i], y - self.ys)
            solid = _smin(solid, np.maximum(rr - self.boss_r[i], az - self.boss_z), 4.0)
        if fins != "none":
            solid = _smin(solid, self._c_fins(x, y, z, fill=fins == "fill"), 2.0)
        d = np.maximum(solid, -self._cast_air(x, y, z))
        if self.cutaway:
            # Keep everything except the quarter with x past the pinion axis
            # and z toward the camera.
            d = np.maximum(d, np.minimum(x - self.x_cut, z))
        return d

    # --- gears -----------------------------------------------------------

    def _wgsl_gear(self):
        sector = 2.0 * math.pi / self.n_teeth
        out = f"""let x = p.x - {_f(self.gx)};
    let y = p.y - {_f(self.ys)};
    let z = p.z;
    let r = length(vec2<f32>(x, y));
    var th = atan2(y, x) - {_f(self.phase)};
    th = th - {_f(sector)} * floor(th / {_f(sector)} + 0.5);
    let rr = max(r, {_f(self.rb)});
    let cos_a = {_f(self.rb)} / rr;
    let ta = sqrt((rr - {_f(self.rb)}) * (rr + {_f(self.rb)})) / {_f(self.rb)};
    let inv_a = ta - atan(ta);
    let flank = (abs(th) - ({_f(self.psi0)} - inv_a)) * r * cos_a;
    let teeth = min(max(flank, r - {_f(self.rt)}), r - {_f(self.rf)});
    var d = max(teeth, abs(z) - {_f(self.half_face)});
    d = max(d, (r + abs(z) - {_f(self.rt + self.half_face - self.tip_chamfer)}) * 0.7071);
"""
        if self.web:
            hs = 2.0 * math.pi / 6.0
            out += f"""    let recess = max(max({_f(self.hub_r)} - r, r - {_f(self.rim_r)}), {_f(self.web_half)} - abs(z));
    d = -PFX_smin(-d, recess, 2.0);
    var ph = atan2(y, x);
    ph = ph - {_f(hs)} * floor(ph / {_f(hs)} + 0.5);
    let hole = length(vec2<f32>(r * cos(ph) - {_f(self.hole_rc)}, r * sin(ph))) - {_f(self.hole_r)};
    d = max(d, -hole);
"""
        out += f"""    let bore = min(r - {_f(self.g_rs)}, PFX_box2(x, y - {_f(0.5 * self.g_key_top)}, {_f(self.g_key_half_b)}, {_f(0.5 * self.g_key_top)}));
    return max(d, -bore) * 0.9;"""
        return out

    def _gear(self, p):
        x, y, z = p[:, 0] - self.gx, p[:, 1] - self.ys, p[:, 2]
        r = _hyp(x, y)
        sector = 2.0 * math.pi / self.n_teeth
        th = np.arctan2(y, x) - self.phase
        th = th - sector * np.floor(th / sector + 0.5)
        # Involute flank in polar form: half-angle psi(r) = psi0 - inv(alpha_r),
        # cos(alpha_r) = rb / r, inv(alpha) = tan(alpha) - alpha. Inside the
        # base circle the flank runs radial. tan(alpha) from (r - rb)(r + rb)
        # keeps its precision near the base circle in f32.
        rr = np.maximum(r, self.rb)
        cos_a = self.rb / rr
        ta = np.sqrt((rr - self.rb) * (rr + self.rb)) / self.rb
        inv_a = ta - np.arctan(ta)
        flank = (np.abs(th) - (self.psi0 - inv_a)) * r * cos_a
        teeth = np.minimum(np.maximum(flank, r - self.rt), r - self.rf)
        d = np.maximum(teeth, np.abs(z) - self.half_face)
        d = np.maximum(d, (r + np.abs(z) - (self.rt + self.half_face - self.tip_chamfer)) * 0.7071)
        if self.web:
            recess = np.maximum(np.maximum(self.hub_r - r, r - self.rim_r), self.web_half - np.abs(z))
            d = -_smin(-d, recess, 2.0)
            hs = 2.0 * math.pi / 6.0
            ph = np.arctan2(y, x)
            ph = ph - hs * np.floor(ph / hs + 0.5)
            hole = _hyp(r * np.cos(ph) - self.hole_rc, r * np.sin(ph)) - self.hole_r
            d = np.maximum(d, -hole)
        bore = np.minimum(r - self.g_rs, _box2(x, y - 0.5 * self.g_key_top, self.g_key_half_b, 0.5 * self.g_key_top))
        return np.maximum(d, -bore) * 0.9   # involute distance is approximate: stay conservative

    # --- shafts, keys, bearings ------------------------------------------

    def _wgsl_axes(self):
        out = "var d = 1e9;\n"
        for i in range(2):
            out += f"""    {{
        let x = p.x - {_f(self.sx[i])};
        let y = p.y - {_f(self.ys)};
        let z = p.z;
        let r = length(vec2<f32>(x, y));
"""
            if self.part == _SHAFTS:
                zc, zh = self.shaft_zc[i], self.shaft_zh[i]
                cz = 0.5 * (self.collar_z0 + self.collar_z1[i])
                floor_y = self.rs[i] - self.key_t1[i]
                out += f"""        var core = max(r - {_f(self.rs[i])}, abs(z - {_f(zc)}) - {_f(zh)});
        core = max(core, (r + abs(z - {_f(zc)}) - {_f(self.rs[i] + zh - 1.0)}) * 0.7071);
        let collar = max(r - {_f(self.collar_r[i])}, abs(abs(z) - {_f(cz)}) - {_f(0.5 * (self.collar_z1[i] - self.collar_z0))});
        let s = min(core, collar);
        let seat = max(PFX_stadium(x, z, {_f(self.key_half_b[i])}, {_f(self.key_seat_half)}), {_f(floor_y)} - y);
        let stub = max(PFX_stadium(x, z - {_f(self.key_stub_z[i])}, {_f(self.key_half_b[i])}, {_f(self.key_stub_half[i])}), {_f(floor_y)} - y);
        d = min(d, max(s, -min(seat, stub)));
"""
            elif self.part == _KEYS:
                yc = self.rs[i] - self.key_t1[i] + 0.5 * self.key_h[i]
                out += f"""        let hy = abs(y - {_f(yc)}) - {_f(0.5 * self.key_h[i])};
        let seat = max(PFX_stadium(x, z, {_f(self.key_half_b[i])}, {_f(self.key_seat_half)}), hy);
        let stub = max(PFX_stadium(x, z - {_f(self.key_stub_z[i])}, {_f(self.key_half_b[i])}, {_f(self.key_stub_half[i])}), hy);
        d = min(d, min(seat, stub));
"""
            else:
                gap = 0.7 * self.ball_r[i]
                sector = 2.0 * math.pi / self.n_balls[i]
                out += f"""        let zq = abs(z) - {_f(self.bearing_z[i])};
        let wide = abs(zq) - {_f(self.bearing_half_b[i])};
        let outer = max(max({_f(self.pitch_r[i] + gap)} - r, r - {_f(self.bore_r[i])}), wide);
        let inner = max(max({_f(self.bearing_d2[i])} - r, r - {_f(self.pitch_r[i] - gap)}), wide);
        var th = atan2(y, x);
        th = th - {_f(sector)} * floor(th / {_f(sector)} + 0.5);
        let ball = length(vec3<f32>(r * cos(th) - {_f(self.pitch_r[i])}, r * sin(th), zq)) - {_f(self.ball_r[i])};
        d = min(d, min(min(outer, inner), ball));
"""
            out += "    }\n"
        return out + "    return d;"

    def _shafts(self, p):
        d = np.full(len(p), 1e9)
        for i in range(2):
            x, y, z = p[:, 0] - self.sx[i], p[:, 1] - self.ys, p[:, 2]
            r = _hyp(x, y)
            zc, zh = self.shaft_zc[i], self.shaft_zh[i]
            core = np.maximum(r - self.rs[i], np.abs(z - zc) - zh)
            core = np.maximum(core, (r + np.abs(z - zc) - (self.rs[i] + zh - 1.0)) * 0.7071)
            # Spacer shoulders locate the gear between the bearings.
            cz = 0.5 * (self.collar_z0 + self.collar_z1[i])
            collar = np.maximum(r - self.collar_r[i],
                                np.abs(np.abs(z) - cz) - 0.5 * (self.collar_z1[i] - self.collar_z0))
            s = np.minimum(core, collar)
            floor_y = self.rs[i] - self.key_t1[i]
            seat = np.maximum(_stadium(x, z, self.key_half_b[i], self.key_seat_half), floor_y - y)
            stub = np.maximum(_stadium(x, z - self.key_stub_z[i], self.key_half_b[i], self.key_stub_half[i]),
                              floor_y - y)
            d = np.minimum(d, np.maximum(s, -np.minimum(seat, stub)))
        return d

    def _keys(self, p):
        d = np.full(len(p), 1e9)
        for i in range(2):
            x, y, z = p[:, 0] - self.sx[i], p[:, 1] - self.ys, p[:, 2]
            yc = self.rs[i] - self.key_t1[i] + 0.5 * self.key_h[i]
            hy = np.abs(y - yc) - 0.5 * self.key_h[i]
            seat = np.maximum(_stadium(x, z, self.key_half_b[i], self.key_seat_half), hy)
            stub = np.maximum(_stadium(x, z - self.key_stub_z[i], self.key_half_b[i], self.key_stub_half[i]), hy)
            d = np.minimum(d, np.minimum(seat, stub))
        return d

    def _bearings(self, p):
        d = np.full(len(p), 1e9)
        for i in range(2):
            x, y = p[:, 0] - self.sx[i], p[:, 1] - self.ys
            zq = np.abs(p[:, 2]) - self.bearing_z[i]     # front and rear bearing, mirrored
            r = _hyp(x, y)
            gap = 0.7 * self.ball_r[i]
            wide = np.abs(zq) - self.bearing_half_b[i]
            outer = np.maximum(np.maximum((self.pitch_r[i] + gap) - r, r - self.bore_r[i]), wide)
            inner = np.maximum(np.maximum(self.bearing_d2[i] - r, r - (self.pitch_r[i] - gap)), wide)
            sector = 2.0 * math.pi / self.n_balls[i]
            th = np.arctan2(y, x)
            th = th - sector * np.floor(th / sector + 0.5)
            ball = np.sqrt((r * np.cos(th) - self.pitch_r[i]) ** 2 + (r * np.sin(th)) ** 2 + zq * zq) - self.ball_r[i]
            d = np.minimum(d, np.minimum(np.minimum(outer, inner), ball))
        return d

    # --- fasteners (heads, nuts and collars; the threads join in custom_ir) --

    def _wgsl_fasteners(self):
        cr, ch = self.g.plug_collar_r, self.g.plug_collar_h
        out = (f"var d = max(length(vec2<f32>(p.x - {_f(self.plug_x)}, p.z)) - {_f(cr)},"
               f" abs(p.y - {_f(self.fill_top + 0.5 * ch)}) - {_f(0.5 * ch)});\n")
        out += (f"    d = min(d, max(length(vec2<f32>(p.y - {_f(self.drain_y_hw)}, p.z)) - {_f(cr)},"
                f" abs(p.x - {_f(self.drain_face + 0.5 * ch)}) - {_f(0.5 * ch)}));\n")
        if self.cast:
            for bx, bz in self.bolts:
                out += (f"    d = min(d, PFX_hex_nut(p.x - {_f(bx)}, p.y - {_f(self.head_y)}, p.z - {_f(bz)}, "
                        f"{_f(self.head_s)}, {_f(self.head_half)}));\n")
                out += (f"    d = min(d, PFX_hex_nut(p.x - {_f(bx)}, p.y - {_f(self.nut_y)}, p.z - {_f(bz)}, "
                        f"{_f(self.head_s)}, {_f(self.nut_half)}));\n")
        else:
            for bx, bz in self.g.p_bolts:
                out += (f"    d = min(d, max(max(length(vec2<f32>(p.x - {_f(bx)}, p.z - {_f(bz)})) - {_f(HEAD_R)},"
                        f" abs(p.y - {_f(self.cap_y)}) - {_f(0.5 * HEAD_K)}),"
                        f" -PFX_hex_nut(p.x - {_f(bx)}, p.y - {_f(self.cap_y + 0.5 * HEAD_K)}, p.z - {_f(bz)}, 6.0, 4.0)));\n")
        return out + "    return d;"

    def _fasteners(self, p):
        x, y, z = p[:, 0], p[:, 1], p[:, 2]
        cr, ch = self.g.plug_collar_r, self.g.plug_collar_h
        d = np.maximum(_hyp(x - self.plug_x, z) - cr, np.abs(y - (self.fill_top + 0.5 * ch)) - 0.5 * ch)
        d = np.minimum(d, np.maximum(_hyp(y - self.drain_y_hw, z) - cr,
                                     np.abs(x - (self.drain_face + 0.5 * ch)) - 0.5 * ch))
        if self.cast:
            for bx, bz in self.bolts:
                d = np.minimum(d, _hex_nut(x - bx, y - self.head_y, z - bz, self.head_s, self.head_half))
                d = np.minimum(d, _hex_nut(x - bx, y - self.nut_y, z - bz, self.head_s, self.nut_half))
        else:
            for bx, bz in self.g.p_bolts:
                # Cap-screw head with its 6 mm hex socket (4 mm deep from the top).
                head = np.maximum(_hyp(x - bx, z - bz) - HEAD_R, np.abs(y - self.cap_y) - 0.5 * HEAD_K)
                sock = _hex_nut(x - bx, y - (self.cap_y + 0.5 * HEAD_K), z - bz, 6.0, 4.0)
                d = np.minimum(d, np.maximum(head, -sock))
        return d

    # --- SDF ---------------------------------------------------------------

    def _wgsl_body(self):
        if self.part == _HOUSING:
            return f"return max(max(PFX_pcast(p), p.y - {_f(self.ys)}), -p.y);"
        if self.part == _LID:
            return (f"let q = p - vec3<f32>(0.0, {_f(self.lift)}, 0.0);\n"
                    f"    return max(PFX_pcast(q), {_f(self.ys)} - q.y);")
        if self.part == _CAST_HOUSING:
            return f"return max(max(PFX_casting(p), p.y - {_f(self.ys)}), -p.y);"
        if self.part == _CAST_LID:
            return (f"let q = p - vec3<f32>(0.0, {_f(self.lift)}, 0.0);\n"
                    f"    return max(PFX_casting(q), {_f(self.ys)} - q.y);")
        if self.part in (_PINION, _WHEEL):
            return self._wgsl_gear()
        if self.part in (_SHAFTS, _KEYS, _BEARINGS):
            return self._wgsl_axes()
        return self._wgsl_fasteners()

    def sdf_numpy(self, p, k):
        x, y, z = p[:, 0], p[:, 1], p[:, 2]
        if self.part == _HOUSING:
            # Cut at the bed: nothing below y = 0.
            return np.maximum(np.maximum(self._pcast(x, y, z), y - self.ys), -y)
        if self.part == _LID:
            y = y - self.lift
            return np.maximum(self._pcast(x, y, z), self.ys - y)
        if self.part == _CAST_HOUSING:
            return np.maximum(np.maximum(self._casting(x, y, z), y - self.ys), -y)
        if self.part == _CAST_LID:
            y = y - self.lift
            return np.maximum(self._casting(x, y, z), self.ys - y)
        if self.part in (_PINION, _WHEEL):
            return self._gear(p)
        if self.part == _SHAFTS:
            return self._shafts(p)
        if self.part == _KEYS:
            return self._keys(p)
        if self.part == _BEARINGS:
            return self._bearings(p)
        return self._fasteners(p)


# ═══════════════════════════════════════════════════════════════════════════
#  Assembly
# ═══════════════════════════════════════════════════════════════════════════

def _housing_boxes(g, cast):
    """Conservative world-space boxes (base, lid) for one housing."""
    zmax = max(g.base_hz, g.boss_z, g.p_zo + g.p_hf, max(abs(hz) for _, hz in g.base_holes) + FOOT_R) + 1.0
    if cast:
        top = max(g.plug_top, g.ys + max(g.cav_r) + g.wall + g.c_hf + 0.5 * g.blend)
        xb = (min(g.base_x - g.base_hx, g.x_lo - g.flange_w) - 1.0,
              max(g.base_x + g.base_hx, g.x_hi + g.flange_w, g.x_hi + g.drain_len) + 1.0)
        return (((xb[0], -1.0, -zmax), (xb[1], g.ys + g.flange_t + 1.0, zmax)),
                ((xb[0], g.ys + g.explode - 1.0, -zmax), (xb[1], top + g.explode + 1.0, zmax)))
    top = max(g.p_plug_top, g.ys + (g.cav_r[1] + g.p_t) / _COS + g.p_hf)
    xs = [x for x, _, _, _, _ in g.p_lugs] + [x for x, _, _, _ in g.p_feet]
    xb = (min(min(xs) - LUG_R - FOOT_R, g.p_x_lo) - 1.0,
          max(max(xs) + LUG_R + FOOT_R, g.p_x_hi + g.drain_len) + 1.0)
    zmax = max(zmax, max(abs(z) for _, z, _, _, _ in g.p_lugs) + LUG_R + 1.0)
    return (((xb[0], -1.0, -zmax), (xb[1], g.ys + 1.0, zmax)),
            ((xb[0], g.ys + g.explode - 1.0, -zmax), (xb[1], top + g.explode + 1.0, zmax)))


def build_gearbox_objects(module=3.0, pinion_teeth=14, wheel_teeth=34, input_shaft_d=20,
                          bolt="M8", explode=25.0, cutaway=True, baseline="printed", machined=True):
    """Build every part from the driving parameters. Returns (objects, design).
    `baseline="cast"` builds the cast-iron housing in place of the printed one."""
    g = _Design(module, pinion_teeth, wheel_teeth, input_shaft_d, bolt, explode, cutaway)
    cast = baseline == "cast"
    housing_box, lid_box = _housing_boxes(g, cast)

    def gear_box(i):
        x, rt = g.sx[i], g.gears[i]["rt"] + 1.0
        return ((x - rt, g.ys - rt, -0.5 * g.face - 1.0), (x + rt, g.ys + rt, 0.5 * g.face + 1.0))

    r_out = max(s["D"] for s in g.shafts) * 0.5 + 1.0
    z_axes = max(max(abs(a), abs(b)) for a, b in g.shaft_z) + 1.0
    axes_box = ((g.x_p - r_out, g.ys - r_out, -z_axes), (g.x_g + r_out, g.ys + r_out, z_axes))

    # Bolt shanks and the plugs are stock Thread primitives, lifted with the
    # exploded layout, joined into the fasteners part so all the hardware is
    # one object.
    zmax = housing_box[1][2]
    if cast:
        y_top = g.ys + g.flange_t + g.explode + g.bolt_lift
        threads = [Thread(g.bolt, length=g.bolt_len, center=(bx, y_top - 0.5 * g.bolt_len, bz))
                   for bx, bz in g.bolts]
        fill_top = g.plug_top + 2.0 * g.explode
        drain_face = g.x_hi + g.drain_len + g.explode
        drain_y = g.drain_y
        bolts, head_top = g.bolts, g.ys + g.flange_t + g.explode + g.bolt_lift + g.head_k
        bolt_lo = g.ys - g.flange_t - g.nut_m
    else:
        y_top = g.ys + LAND_T + g.explode + g.bolt_lift
        threads = [Thread(g.bolt, length=g.p_bolt_len, center=(bx, y_top - 0.5 * g.p_bolt_len, bz))
                   for bx, bz in g.p_bolts]
        fill_top = g.p_plug_top + 2.0 * g.explode
        drain_face = g.p_x_hi + g.drain_len + g.explode
        drain_y = g.p_drain_y
        bolts, head_top = g.p_bolts, y_top + HEAD_K
        bolt_lo = y_top - g.p_bolt_len
    threads.append(Thread(g.plug, length=g.plug_len,
                          center=(g.plug_x, fill_top - 0.5 * g.plug_len, 0.0)))
    s2 = math.sqrt(0.5)
    threads.append(Thread(g.plug, length=g.plug_len, orientation=(0.0, 0.0, s2, s2),
                          center=(drain_face - 0.5 * g.plug_len, drain_y, 0.0)))
    bx = [b[0] for b in bolts] + [g.plug_x]
    fastener_box = ((min(min(bx) - 10.0, g.plug_x - 14.0), min(bolt_lo, drain_y - 14.0) - 1.0, -zmax),
                    (max(max(bx) + 10.0, drain_face + g.plug_collar_h + 1.0), max(head_top, fill_top + 4.0) + 1.0, zmax))

    if cast:
        housing = [(_CAST_HOUSING, "Housing", CAST_IRON, housing_box,
                    "Cast-iron lower housing (EN-GJL-250), split at the shaft line"),
                   (_CAST_LID, "Lid", CAST_IRON, lid_box, f"Cast-iron cover, lifted {g.explode:.0f} mm")]
        hw = (ZINC_PLATED, f"{len(g.bolts)} x {g.bolt} hex bolts and nuts, {g.plug} fill and drain plugs")
    else:
        housing = [(_HOUSING, "Housing", ALSI10MG, housing_box,
                    "Printed AlSi10Mg base: 3 mm skin, wrap-round fins, keeled bosses, oil gutters"),
                   (_LID, "Lid", ALSI10MG, lid_box, f"Printed AlSi10Mg lid, lifted {g.explode:.0f} mm")]
        hw = (BLACK_OXIDE, f"{len(g.p_bolts)} x ISO 4762 {g.bolt} cap screws, DIN 908 {g.plug} fill and drain plugs")
    parts = housing + [
        (_PINION, "Pinion", PINION_STEEL, gear_box(0), f"{g.gears[0]['n']} teeth, m{g.m:g}, x = +{PROFILE_SHIFT:g}"),
        (_WHEEL, "Wheel", WHEEL_STEEL, gear_box(1), f"{g.gears[1]['n']} teeth, m{g.m:g}, x = -{PROFILE_SHIFT:g}"),
        (_SHAFTS, "Shafts", SHAFT_STEEL, axes_box,
         f"d{g.shafts[0]['d']} input, d{g.shafts[1]['d']} output"),
        (_KEYS, "Keys", KEY_STEEL, axes_box, "ISO 6885 parallel keys"),
        (_BEARINGS, "Bearings", BEARING_STEEL, axes_box,
         f"{_bearing_code(g.shafts[0]['d'])} and {_bearing_code(g.shafts[1]['d'])} deep-groove ball bearings"),
        (_FASTENERS, "Fasteners", hw[0], fastener_box, hw[1]),
    ]
    objects = []
    for part, name, mat, box, role in parts:
        objects.append(GearboxPart(part, g, box, threads=threads if part == _FASTENERS else (),
                                   machined=machined, cast=cast, name=name, info={"role": role}, **mat))
    return objects, g


def housing_parts(baseline="printed", machined=False, **params):
    """(base, lid, design) of one housing as it sits assembled (no lift, no
    cutaway): for the analyses and the tests. `machined=False` is as printed."""
    params = {**params, "explode": 0.0, "cutaway": False}
    objs, g = build_gearbox_objects(baseline=baseline, machined=machined, **params)
    return objs[0], objs[1], g


# ═══════════════════════════════════════════════════════════════════════════
#  Engineering: gear rating, losses, heat, stiffness, mass
# ═══════════════════════════════════════════════════════════════════════════

def _contact_ratios(g):
    a = PRESSURE_ANGLE
    eps = []
    for gear in g.gears:
        aa = math.acos(gear["rb"] / gear["rt"])
        eps.append(gear["n"] / (2.0 * math.pi) * (math.tan(aa) - math.tan(a)))
    return eps[0] + eps[1], eps[0], eps[1]


def gear_rating(g, power_w, n_in=N_IN):
    """Simplified ISO 6336 at `power_w` input: stresses, safety factors and
    bearing loads and lives."""
    z1, z2 = g.gears[0]["n"], g.gears[1]["n"]
    u = z2 / z1
    m, b = g.m, g.face
    d1 = m * z1
    w1 = 2.0 * math.pi * n_in / 60.0
    t1 = power_w / w1                                   # N m
    ft = 2.0 * t1 / (d1 * 1e-3)                         # N
    ea, _, _ = _contact_ratios(g)
    z_h = math.sqrt(2.0 / (math.cos(PRESSURE_ANGLE) * math.sin(PRESSURE_ANGLE)))
    z_eps = math.sqrt((4.0 - ea) / 3.0)
    k_h = K_A * K_V * K_BETA
    sig_h = z_h * Z_E * z_eps * math.sqrt(ft * (u + 1.0) / (d1 * b * u) * k_h)
    y_eps = 0.25 + 0.75 / ea
    sig_f, s_f = [], []
    for gear in g.gears:
        z, x = gear["n"], gear["x"]
        y_fs = 3.4 + 13.2 / z - 27.9 * x / z + 0.092 * x * x
        s = ft / (b * m) * y_fs * y_eps * k_h
        sig_f.append(s)
        s_f.append(SIGMA_FLIM * Y_ST / s)
    s_h = SIGMA_HLIM * Z_LVR / sig_h
    # Bearings: the gear sits midway, so each bearing takes half the tooth
    # normal force.
    fn = ft / math.cos(PRESSURE_ANGLE)
    lives = []
    for i, s in enumerate(g.shafts):
        n = n_in / (u if i else 1.0)
        f = 0.5 * fn * K_A
        lives.append((s["C"] / f) ** 3 * 1e6 / (60.0 * n))
    return dict(power_w=power_w, torque_in=t1, ft=ft, eps_alpha=ea, sigma_h=sig_h, s_h=s_h,
                sigma_f=sig_f, s_f=s_f, bearing_load=0.5 * fn, l10h=lives)


def mechanical_limit(g):
    """Input power at which the gears reach S_H = S_Hmin or S_F = S_Fmin, W."""
    r = gear_rating(g, 1000.0)
    p_h = 1000.0 * (r["s_h"] / S_HMIN) ** 2          # sigma_H ~ sqrt(P)
    p_f = 1000.0 * min(r["s_f"]) / S_FMIN            # sigma_F ~ P
    return min(p_h, p_f)


def losses(g, power_w, n_in=N_IN):
    """Power lost at `power_w` input, W: (mesh, bearings, seals)."""
    z1, z2 = g.gears[0]["n"], g.gears[1]["n"]
    u = z2 / z1
    ea, e1, e2 = _contact_ratios(g)
    h_v = math.pi * (u + 1.0) / (z1 * u) * (1.0 - ea + e1 * e1 + e2 * e2)     # Ohlendorf
    mesh = power_w * MU_MESH * h_v
    r = gear_rating(g, power_w, n_in)
    bear = 0.0
    for i, s in enumerate(g.shafts):
        w = 2.0 * math.pi * (n_in / (u if i else 1.0)) / 60.0
        bear += 2.0 * 0.5 * MU_BEARING * r["bearing_load"] * (s["d"] * 1e-3) * w
    seals = sum(7.69e-6 * s["d"] ** 2 * (n_in / (u if i else 1.0)) for i, s in enumerate(g.shafts))
    return mesh, bear, seals


def _air():
    """Air at the film temperature: k, nu, alpha, beta, dT."""
    tf = 0.5 * (T_OIL + T_AMB) + 273.15
    nu, pr, k = 1.86e-5, 0.703, 0.0285
    return k, nu, nu / pr, 1.0 / tf, T_OIL - T_AMB


def _rayleigh(L):
    k, nu, alpha, beta, dt = _air()
    return 9.81 * beta * dt * L ** 3 / (nu * alpha)


def h_vertical(L):
    """Churchill-Chu, a vertical plate of height L (m), W/m^2 K."""
    k, nu, alpha, _, _ = _air()
    pr = nu / alpha
    ra = _rayleigh(L)
    nu_l = (0.825 + 0.387 * ra ** (1 / 6) / (1 + (0.492 / pr) ** (9 / 16)) ** (8 / 27)) ** 2
    return nu_l * k / L


def h_up(L):
    k = _air()[0]
    ra = _rayleigh(L)
    return (0.54 * ra ** 0.25 if ra < 1e7 else 0.15 * ra ** (1 / 3)) * k / L


def h_down(L):
    k = _air()[0]
    return 0.27 * _rayleigh(L) ** 0.25 * k / L


def h_radiation():
    ts, ta = T_OIL + 273.15, T_AMB + 273.15
    return EMISSIVITY * SIGMA_SB * (ts * ts + ta * ta) * (ts + ta)


def h_channel(gap, L):
    """Bar-Cohen & Rohsenow, natural convection between isothermal vertical
    plates `gap` apart and L tall (m)."""
    k = _air()[0]
    el = _rayleigh(gap) * gap / L
    nu_s = (576.0 / el ** 2 + 2.873 / math.sqrt(el)) ** -0.5
    return nu_s * k / gap


def _outer_surface(part, f, lo, hi, step):
    """Marching cubes on f (the closed housing, or its fin envelope); returns
    (areas m^2, unit normals, centroids mm) of the outer faces."""
    from skimage import measure
    lo, hi = np.asarray(lo, float) - 2 * step, np.asarray(hi, float) + 2 * step
    shape = np.ceil((hi - lo) / step).astype(int) + 1
    axes = [lo[a] + step * np.arange(shape[a]) for a in range(3)]
    X, Y, Z = np.meshgrid(*axes, indexing="ij")
    d = f(X.ravel(), Y.ravel(), Z.ravel()).reshape(shape)
    verts, faces, _, _ = measure.marching_cubes(d, 0.0, spacing=(step,) * 3)
    verts += lo
    tri = verts[faces]
    c = tri.mean(axis=1)
    cr = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = 0.5 * np.linalg.norm(cr, axis=1)
    h = 0.25 * step
    gr = np.stack([f(*(c + h * e).T) - f(*(c - h * e).T) for e in np.eye(3)], 1)
    n = gr / np.maximum(np.linalg.norm(gr, axis=1, keepdims=True), 1e-12)
    # Outer only: drop the cavity, bores and holes (anything within ~1 mm
    # of the air inside), and the mounting face on the bed.
    air = part._p_air(*c.T)[0] if part.part == _HOUSING else part._cast_air(*c.T)
    keep = (air > 1.0) & ~((n[:, 1] < -0.9) & (c[:, 1] < 1.0))
    return area[keep] * 1e-6, n[keep], c[keep]


def heat_dissipation(baseline="printed", step=1.5, **params):
    """Heat the housing sheds at the oil-temperature limit, W, and its parts."""
    base, lid, g = housing_parts(baseline, machined=True, **params)
    lo = np.minimum(np.asarray(base.bounds_min), np.asarray(lid.bounds_min))
    hi = np.maximum(np.asarray(base.bounds_max), np.asarray(lid.bounds_max))
    printed = baseline != "cast"
    if printed:
        def env(x, y, z):
            return np.maximum(base._pcast(x, y, z, fins="fill"), -y)
    else:
        def env(x, y, z):
            return np.maximum(base._casting(x, y, z, fins="fill"), -y)
    area, n, c = _outer_surface(base, env, lo, hi, step)
    dt = T_OIL - T_AMB
    height = (hi[1] - lo[1]) * 1e-3
    plan = (hi[0] - lo[0]) * (hi[2] - lo[2]) * 1e-6
    l_plan = plan / (2.0 * ((hi[0] - lo[0]) + (hi[2] - lo[2])) * 1e-3)
    hr = h_radiation()
    up, down = n[:, 1] > 0.5, n[:, 1] < -0.5
    out = dict(height_m=height, h_rad=hr)
    # Each housing's fins: (positions, pitch, mean thickness, height, k, the
    # part with and without them, the skin they stand on, their x span).
    if printed:
        fins_x, pitch, t_fin, hf, k_fin = g.p_fins_x, g.p_pitch, FIN_T, g.p_hf, K_AL
        part_fn, skin = base._pcast, base._p_body(*c.T)
        span = (g.p_fin_xlo, g.p_fin_xhi)
    else:
        fins_x, pitch, hf, k_fin = g.c_fins_x, g.c_pitch, g.c_hf, K_CI
        t_fin = g.c_ft + g.c_tan * g.c_dh            # mean of tip and root, near enough
        part_fn = base._casting
        skin = np.where(np.abs(c[:, 2]) < g.boss_z, base._c_skin(c[:, 0], c[:, 1], np.abs(c[:, 2])), -1e9)
        span = (g.c_fin_xlo, g.c_fin_xhi)
    # (fin tips radiate as their envelope; the channels between are below)
    tip = (np.abs(skin - hf) < step) & (c[:, 0] > span[0] + 0.5) & (c[:, 0] < span[1] - 0.5)
    vert = ~up & ~down & ~tip
    a_v, a_up, a_dn, a_tip = area[vert].sum(), area[up & ~tip].sum(), area[down & ~tip].sum(), area[tip].sum()
    q = dt * ((h_vertical(height) + hr) * a_v + (h_up(l_plan) + hr) * a_up
              + (h_down(l_plan) + hr) * a_dn + hr * a_tip)
    out.update(a_vertical=a_v, a_up=a_up, a_down=a_dn, a_tip=a_tip, q_flat=q)
    # Fin side area from the part itself: each fin's slice, both faces.
    s_tot, heights = 0.0, []
    hs = 0.5
    yy = np.arange(0.0, hi[1] + hs, hs)
    zz = np.arange(lo[2], hi[2] + hs, hs)
    Y, Z = np.meshgrid(yy, zz, indexing="ij")
    for xf in fins_x:
        X = np.full(Y.size, xf)
        with_f = part_fn(X, Y.ravel(), Z.ravel(), fins="fins") < 0.0
        without = part_fn(X, Y.ravel(), Z.ravel(), fins="none") < 0.0
        s = np.count_nonzero(with_f & ~without) * hs * hs * 1e-6
        s_tot += s
        heights.append(s / (2.0 * hf * 1e-3))           # two end walls' worth
    a_fin = 2.0 * s_tot
    L = max(float(np.mean(heights)), 0.02)
    gap = (pitch - t_fin) * 1e-3
    hc = h_channel(gap, L)
    mfin = math.sqrt(2.0 * hc / (k_fin * t_fin * 1e-3))
    lc = (hf + 0.5 * t_fin) * 1e-3
    eta = math.tanh(mfin * lc) / (mfin * lc)
    a_gap = a_tip * (1.0 - t_fin / pitch)
    q_fin = dt * hc * (eta * a_fin + a_gap)
    out.update(a_fin=a_fin, h_channel=hc, fin_eff=eta, fin_height_m=L, q_fins=q_fin)
    q += q_fin
    out["q"] = q
    return out


def thermal_rating(g, q):
    """Input power whose losses equal q, W."""
    p1 = 1000.0
    mesh, bear, seals = losses(g, p1)
    return max(0.0, (q - seals) / ((mesh + bear) / p1))


def seat_deflection(g, power_w, baseline="printed"):
    """Bore-seat deflection under the tooth load at `power_w`, um (the worse
    of the two shafts), from the end-wall cantilever model."""
    r = gear_rating(g, power_w)
    fy = 0.5 * r["ft"] * K_A
    fx = 0.5 * r["ft"] * math.tan(PRESSURE_ANGLE) * K_A
    worst = 0.0
    for i, s in enumerate(g.shafts):
        h = g.ys - 0.5 * s["D"]
        b = 2.0 * s["boss_r"] + h
        if baseline == "cast":
            t, E, G = g.wall, E_CI, G_CI
            # The fins under the bore are the end wall's ribs, over the depth
            # they stand out from it (to the boss face).
            n_fin = sum(1 for xf in g.c_fins_x if abs(xf - g.sx[i]) < 0.5 * b)
            ky_extra = n_fin * E * g.c_ft * (g.boss_z - (g.zi + g.wall)) / h
        else:
            t, E, G = END_WALL, E_AL, G_AL
            n_fin = sum(1 for xf in g.p_fins_x if abs(xf - g.sx[i]) < 0.5 * b)
            ky_extra = n_fin * E * FIN_T * (g.boss_z - g.p_zo) / h   # only the depth that runs past the boss cut
        I = t * b ** 3 / 12.0
        kx = 1.0 / (h ** 3 / (3.0 * E * I) + h / (5.0 / 6.0 * G * t * b))
        ky = E * t * b / h + ky_extra
        worst = max(worst, 1e3 * math.hypot(fx / kx, fy / ky))
    return worst


def helix_tolerance(g):
    """ISO 1328-1 class 7 total helix deviation F_beta for the pinion, um."""
    d1 = g.m * g.gears[0]["n"]
    return 2.0 * (0.1 * math.sqrt(d1) + 0.63 * math.sqrt(g.face) + 4.2)


def housing_mass(baseline="printed", step=0.75, backend=None, **params):
    """Mass of base plus lid, g, from the parts' own fields on a voxel grid."""
    base, lid, g = housing_parts(baseline, machined=True, **params)
    if backend is None:
        backend = _backend()
    vol = 0.0
    for part in (base, lid):
        lo, hi = map(np.asarray, part.sdf_bounds())
        axes = [np.arange(lo[a] + 0.5 * step, hi[a], step) for a in range(3)]
        n = 0
        for xs in np.array_split(axes[0], max(1, len(axes[0]) // 40)):
            P = np.stack(np.meshgrid(xs, axes[1], axes[2], indexing="ij"), -1).reshape(-1, 3)
            n += int(np.count_nonzero(np.asarray(part.evaluate(P, backend=backend)) < 0.0))
        vol += n * step ** 3 / 1000.0
    return vol * (RHO_CI if baseline == "cast" else RHO_AL)


def _backend():
    try:
        from fluidform.ir import wgsl_run
        return "wgsl" if wgsl_run.available() else "numpy"
    except Exception:
        return "numpy"


def bearing_limit(g, life_h=L10H_REQUIRED):
    """Input power at which the weaker 62xx bearing's L10h falls to `life_h`, W."""
    r = gear_rating(g, 1000.0)
    return 1000.0 * min(l / life_h for l in r["l10h"]) ** (1.0 / 3.0)     # L ~ P^-3


def compare(**params):
    """The printed housing against the cast one, same gears, shafts and
    bearings: mass, heat shed, thermal rating, and the internals' limits."""
    g = _Design(params.get("module", 3.0), params.get("pinion_teeth", 14), params.get("wheel_teeth", 34),
                params.get("input_shaft_d", 20), params.get("bolt", "M8"), 0.0, False)
    out = dict(p_gears=mechanical_limit(g), p_bearings=bearing_limit(g))
    for kind in ("cast", "printed"):
        heat = heat_dissipation(kind, **params)
        p_th = thermal_rating(g, heat["q"])
        # What the housing lets the gears carry: its own (thermal) limit or the gears'.
        p_h = min(p_th, out["p_gears"])
        out[kind] = dict(mass_g=housing_mass(kind, **params), heat=heat, p_thermal=p_th, p_housing=p_h,
                         p_rated=min(p_h, out["p_bearings"]), gears=gear_rating(g, p_h),
                         deflection_um=seat_deflection(g, p_h, kind), losses=losses(g, p_h))
    out["mass_ratio"] = out["cast"]["mass_g"] / out["printed"]["mass_g"]
    out["thermal_ratio"] = out["printed"]["p_thermal"] / out["cast"]["p_thermal"]
    out["heat_ratio"] = out["printed"]["heat"]["q"] / out["cast"]["heat"]["q"]
    out["helix_tol_um"] = helix_tolerance(g)
    out["design"] = g
    return out


def print_report(c=None):
    c = c or compare()
    g = c["design"]
    b0, b1 = (_bearing_code(s["d"]) for s in g.shafts)
    print(f"  Gearbox {g.gears[0]['n']}:{g.gears[1]['n']} (i = {g.ratio:.2f}), m{g.m:g}, "
          f"a = {g.centre_distance:g} mm, {N_IN:.0f} rpm in, oil limit {T_OIL:.0f} C")
    print(f"  Internals (both housings): gears limit at {c['p_gears'] / 1e3:.1f} kW, "
          f"{b0}/{b1} bearings at {c['p_bearings'] / 1e3:.1f} kW for L10h {L10H_REQUIRED:.0f} h")
    print(f"  {'':30s}{'cast iron':>11s}{'printed':>11s}")
    rows = [
        ("housing mass, kg", lambda k: c[k]["mass_g"] / 1e3, "{:11.2f}"),
        ("heat shed at the limit, W", lambda k: c[k]["heat"]["q"], "{:11.0f}"),
        ("  of which by the fins, W", lambda k: c[k]["heat"].get("q_fins", 0.0), "{:11.0f}"),
        ("thermal rating, kW", lambda k: c[k]["p_thermal"] / 1e3, "{:11.2f}"),
        ("housing limit (thermal, gears)", lambda k: c[k]["p_housing"] / 1e3, "{:11.2f}"),
        ("  S_H there", lambda k: c[k]["gears"]["s_h"], "{:11.2f}"),
        ("  S_F (pinion) there", lambda k: c[k]["gears"]["s_f"][0], "{:11.2f}"),
        ("  bearing-seat deflection, um", lambda k: c[k]["deflection_um"], "{:11.1f}"),
        ("  L10h input bearing, h", lambda k: c[k]["gears"]["l10h"][0], "{:11.0f}"),
        ("rated with these bearings, kW", lambda k: c[k]["p_rated"] / 1e3, "{:11.2f}"),
    ]
    for label, fn, fmt in rows:
        print(f"  {label:30s}" + fmt.format(fn("cast")) + fmt.format(fn("printed")))
    same = abs(c["printed"]["p_rated"] - c["cast"]["p_rated"]) < 1.0
    print(f"  Printed: {c['mass_ratio']:.1f}x lighter" + (" at the same rated power" if same else "")
          + f"; {c['heat_ratio']:.1f}x the heat shed, {c['thermal_ratio']:.1f}x the thermal rating.")
    print(f"  Seat deflection limit {0.5 * c['helix_tol_um']:.1f} um (half the ISO 1328-1 class 7 helix tolerance).")
    if c["printed"]["p_housing"] > c["p_bearings"]:
        print(f"  NOTE: past {c['p_bearings'] / 1e3:.1f} kW the {b0} input bearing is the limit, not the housing:"
              f" to use the printed housing's rating, fit bearings with about"
              f" {(c['printed']['p_housing'] / c['p_bearings']):.1f}x the dynamic capacity.")


# ═══════════════════════════════════════════════════════════════════════════
#  Scene
# ═══════════════════════════════════════════════════════════════════════════

def build_scene(headless=False, res=(1280, 720), show_controls=True, **params):
    """The gearbox scene. Extra keyword arguments are the driving parameters
    of build_gearbox_objects()."""
    objects, g = build_gearbox_objects(**params)
    cast = params.get("baseline", "printed") == "cast"
    print(f"[Gearbox] ratio {g.ratio:.2f}:1, centre distance {g.centre_distance:g} mm, "
          f"shafts d{g.shafts[0]['d']} / d{g.shafts[1]['d']}, {'cast' if cast else 'printed'} housing, "
          f"{len(objects)} objects")
    lo = np.min([o.bounds_min for o in objects[:2]], axis=0)
    hi = np.max([o.bounds_max for o in objects], axis=0)
    span = hi[0] - lo[0]
    height = hi[1]
    bv = BuildVolume(center=[0.5 * (lo[0] + hi[0]), 0.5 * height + 2.0, 0.0],
                     size=[span + 20.0, height + 4.0, 2.0 * max(abs(lo[2]), hi[2]) + 20.0])
    # Front-right and above: straight into the cutaway quarter.
    cx = 0.5 * (lo[0] + hi[0])
    camera = Camera(pos=(cx + span * 0.75, g.ys + span * 0.65, span * 1.35),
                    target=(cx + 0.02 * span, g.ys + 18.0, 0.0))
    return Scene(name="Printed Gearbox" if not cast else "Cast Gearbox", res=res, camera=camera,
                 build_volume=bv, theme="Classic", show_controls=show_controls, objects=objects,
                 headless=headless, rt_enabled=False)


def render(path, quick=False, baseline="printed"):
    """A headless path-traced three-quarter view: lid on, the front-right
    quarter cut away so the gears show, the gears in colour (a straw pinion,
    a blue wheel, so the mesh reads), on a dark backdrop."""
    from fluidform import Material
    res, spp = ((800, 500), 24) if quick else ((1600, 1000), 256)
    objects, g = build_gearbox_objects(explode=0.0, cutaway=True, baseline=baseline)
    looks = {"Pinion": (0.82, 0.60, 0.26), "Wheel": (0.26, 0.44, 0.72)}
    for o in objects:
        if o.name in looks:
            o.material = Material(color=looks[o.name], alpha=1.0, metallic=0.9, roughness=0.3, ior=1.5)
        elif o.name in ("Housing", "Lid") and baseline != "cast":
            # Bead-blasted aluminium reads near white under the sky at its
            # catalogue albedo: a shade darker, a little less rough.
            o.material = Material(color=(0.46, 0.48, 0.51), alpha=1.0, metallic=0.85, roughness=0.45, ior=1.5)
    # Aim at the middle of the housing's box and frame it to fill the picture.
    lo = np.min([o.bounds_min for o in objects[:2]], axis=0)
    hi = np.max([o.bounds_max for o in objects[:2]], axis=0)
    c, span = 0.5 * (lo + hi), hi[0] - lo[0]
    camera = Camera(pos=(c[0] + 0.88 * span, c[1] + 0.66 * span, c[2] + 1.16 * span), target=tuple(c))
    scene = Scene(name="Printed Gearbox" if baseline != "cast" else "Cast Gearbox", res=res, camera=camera,
                  objects=objects, headless=True, build_volume=None, background_color=(0.02, 0.02, 0.03),
                  use_gradient=False, rt_enabled=False)
    scene.show_bbox = False
    scene.show_floor = False
    scene.set_skylight(color=(0.8, 0.85, 0.9), intensity=0.3)
    scene.set_sun_lighting(direction=(0.5, 0.8, 0.6), color=(1.0, 0.97, 0.92), intensity=3.0)
    scene.render_mode = "full"
    scene.save_image(path, samples=spp, bounces=4)
    print(f"  wrote {path}")


if __name__ == "__main__":
    args = sys.argv[1:]

    def _opt(name, default=None):
        return args[args.index(name) + 1] if name in args else default

    baseline = "cast" if "--cast" in args else "printed"
    if "--report" in args:
        print_report()
    elif "--render" in args:
        render(_opt("--render"), quick="--quick" in args, baseline=baseline)
    else:
        build_scene(baseline=baseline).start()
