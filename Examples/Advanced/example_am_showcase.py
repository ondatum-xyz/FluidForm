"""
Advanced: Printed Bearing Pedestal (Additive-Manufacturing Showcase)
====================================================================
A pedestal for a 608 bearing (8 mm shaft, 22 mm OD), printed in AlSi10Mg by
laser powder-bed fusion (LPBF) to replace a pedestal machined from 6061. The
interfaces are the same: the bearing axis sits 70 mm above the mounting face,
and four M5 socket-head cap screws (ISO 4762) go in counterbores on a
100 x 28 mm pattern. Inside the part:

  - two legs of a truss, whose centre lines run from the bolt lines straight
    into the bearing axis, so the bearing load goes down the legs as tension
    and compression rather than bending
  - the legs and the boss are a 1.2 mm skin round one lattice core
  - a round boss holds the bearing, and solid feet carry the counterbores

Against the machined pedestal (`baseline()`: a 116 x 44 x 12 base plate and a
40 x 16 mm upright milled from one billet, the same bore and the same bolts):
about 2.6x lighter (108 g against 280 g) and 2.2x stiffer in the weakest
radial direction, so about 5.8x the stiffness per gram. The report
(`print_report`) gives the numbers, from the reduced-order model under
"Numbers and assumptions".

It prints with no support anywhere: no printed face, inside or out, hangs out
further than 45 deg from vertical:

  - The legs lean 54.5 deg from horizontal. Their inner faces taper at
    53 deg up to a crotch just under the boss, so the boss stands on them.
  - The bearing bore is printed as an undersize teardrop: its crown points up
    at 50 deg, and the finished bore is machined round from it.
  - The cavity ceilings follow the legs' upper faces, and under the boss the
    cavity is roofed by a 50 deg keel.
  - The lattice is a BCC strut lattice stretched 2:1 in the build direction,
    so every strut climbs at 54.7 deg.

There are no islands: every layer stands on the one below it. Four 3 mm drain
holes go up through the feet into the cavity floor, between the lattice's
foot nodes, so loose powder pours out and no pocket is sealed.

What it shows about the library
-------------------------------
  - `BuildVolume` with `self_supporting_angle_deg` and the overhang overlay
    (`scene.show_overhang`). Open it with `--printed` to see the as-built
    part: nothing outside the bed contact turns red.
  - Four objects, one per material, each a `CustomSDF` (written once in WGSL
    for the renderer and once in NumPy), with a declared Lipschitz bound:
      * the skin (the outer solid minus its holes and minus the lattice cavity)
      * the core (the graded lattice, clipped to the cavity)
      * two unprinted reference parts: the bearing and shaft, and the screws
  - The same parts as built (`machined=False`) and as finished
    (`machined=True`: bore and face machined).
  - Load-graded infill in closed form: the struts are 1.0 mm across mid-leg
    and thicken to 1.5 mm at the leg ends, where the frame's end moments sit.
  - References with `printed = False`: left out of the overhang check and of
    `with scene.printed_only():`.

Numbers and assumptions
-----------------------
Check every value from a standard against that standard before cutting
metal: they are rounded here.

    bearing     608 (ISO 15): d 8, D 22, B 7 mm; C 3.45 kN, C0 1.37 kN.
                Housing seat 22 H7 (+0/+21 um), 7 mm deep from the front face,
                over a 19 mm shoulder (housing shoulder Da max 20 mm).
    machining   The bore is printed as a teardrop, its crown 0.5 mm inside the
                19 mm shoulder, so boring the seat and the shoulder leaves the
                whole seat round. The feet are printed 0.5 mm deep into the
                bed and face-milled flat to the datum: the axis is 70 mm above
                the finished face.
    screws      M5 ISO 4762 (head dk 8.5, k 5; bearing face dw 8.0).
                Clearance 5.5 mm (ISO 273 medium); counterbore 10 x 5.4 deep.
                VDI 2230 assembly preload, 8.8, mu_G 0.12, 90 % yield:
                F_M 7.1 kN. Surface pressure under the head is checked against
                p_G, taken as 0.9 R_m of each alloy (VDI 2230 Part 1 tabulates
                p_G per alloy; use those values for a real joint).
    load        design radial load 500 N in any direction in the bearing plane
                (a third of C0); stresses also at C0.
    materials   printed AlSi10Mg (LPBF, stress relieved): rho 2.67 g/cm^3,
                E 70 GPa, Rp0.2 180 MPa, R_m 330 MPa. Baseline 6061-T6:
                rho 2.70, E 68.9 GPa, Rp0.2 276 MPa, R_m 310 MPa.
    printing    LPBF. Self-supporting limit 45 deg from vertical; every
                designed slope is at least 5 deg inside it. Minimum wall
                0.4 mm, minimum strut 0.5 mm (skin 1.2, struts 1.0 to 1.5).
    model       A 2D frame (direct stiffness, Timoshenko beams) for both parts,
                in the bearing plane.
                  - Printed: the legs are clamped at the feet and rigid inside
                    the boss.
                  - Baseline: the upright stands on the base plate, and the
                    plate is clamped along its bolt lines (generous to the
                    baseline: real bolted joints are softer).
                  - Leg section: skin plus core. The core modulus comes from
                    Gibson-Ashby scaling, E*/E = C (rho*)^2, with
                    Gibson & Ashby, "Cellular Solids", 2nd ed., 1997, ch. 5.
                    C is 0.3, below the open-cell foam value of 1, because
                    printed strut lattices measure under it. rho* is measured
                    from the geometry.
                  - Checks:
                      * Euler buckling of the legs (K = 1, pinned:
                        conservative)
                      * the bearing seat's out-of-roundness, from Roark's
                        thin ring under diametral load: dD = 0.149 W R^3 / EI
                        (Young & Budynas, "Roark's Formulas", 7th ed.,
                        Table 9.2 case 1; a free ring, an upper bound),
                        against half the H7 band
                      * skin panel buckling (k = 4)
                      * pressure under the screw heads

Key parameters (make_spec)
--------------------------
  axis_height   bearing axis above the finished mounting face (mm)
  bolt_pitch    (X, Z) bolt pattern; the legs land on the X bolt lines
  leg_width     in-plane width of each leg; `depth` is the part's depth
                along the axis
  boss_r        outside radius of the bearing boss
  skin          skin round the lattice
  lattice_cell  the lattice's cell across (it is twice that tall)
  strut_r       strut radius mid-leg; `strut_rise` is how much thicker it
                gets at the leg ends
  machined      bore and face as finished (True) or as built (False)
  cutaway       cut away the front-right quarter to show the core

Run:
    python Examples/Advanced/example_am_showcase.py             # finished, cut away, with bearing and screws
    python Examples/Advanced/example_am_showcase.py --printed   # as built, with the overhang overlay
    python Examples/Advanced/example_am_showcase.py --report    # the comparison only
    python Examples/Advanced/example_am_showcase.py --render bracket.png
"""

import math
import sys
from dataclasses import dataclass

import numpy as np

from fluidform import BuildVolume, Camera, CustomSDF, Material, Scene

# ── Numbers (see "Numbers and assumptions") ──────────────────────────────────

# 608 bearing (ISO 15) and its housing
BRG_D, BRG_BORE, BRG_B = 22.0, 8.0, 7.0
BRG_C, BRG_C0 = 3450.0, 1370.0           # N
SEAT_H7_UM = 21.0                        # H7 band for 18-30 mm
SHOULDER_D = 19.0                        # <= Da max 20
# M5 x ISO 4762 in an ISO 273 medium clearance hole, counterbored
M5_DK, M5_K, M5_DW = 8.5, 5.0, 8.0
M5_CLEAR = 5.5
M5_CB_D, M5_CB_DEPTH = 10.0, 5.4
M5_PRELOAD = 7100.0                      # N, VDI 2230, 8.8, mu_G 0.12, 90 %
# Machining
FACE_STOCK = 0.5                         # face-milled off the feet
BORE_STOCK = 0.5                         # least stock at the teardrop crown
# Load
DESIGN_LOAD = 500.0                      # N, radial, any direction
# Materials: (rho g/cm^3, E MPa, Rp0.2 MPa, R_m MPa)
ALSI10MG = (2.67, 70.0e3, 180.0, 330.0)
AL6061_T6 = (2.70, 68.9e3, 276.0, 310.0)
NU = 0.33
GIBSON_ASHBY_C = 0.3
# Printing
PRINT_LIMIT_DEG = 45.0                   # from vertical (BuildVolume's convention)
OVERHANG_MARGIN_DEG = 5.0
MIN_WALL, MIN_STRUT = 0.4, 0.5           # mm, LPBF AlSi10Mg

# ── Materials (render) ───────────────────────────────────────────────────────
# Pale grey skin and blue lattice (one print, coloured apart so the core
# reads), steel references. No reds: the overhang overlay paints in red.
SKIN = Material(color=(0.80, 0.82, 0.84), alpha=1.0, metallic=0.0,
                roughness=0.6, ior=1.45)
LATTICE = Material(color=(0.30, 0.56, 0.85), alpha=1.0, metallic=0.0,
                   roughness=0.5, ior=1.45)
STEEL = Material(color=(0.72, 0.73, 0.75), alpha=1.0, metallic=1.0,
                 roughness=0.25, ior=1.45)
BLACK_OXIDE = Material(color=(0.12, 0.12, 0.13), alpha=1.0, metallic=1.0,
                       roughness=0.4, ior=1.45)

# From the cut-away side and above.
CAMERA_POS = (105.0, 95.0, 150.0)


# ── Spec ─────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Spec:
    """Every derived dimension in mm. X across the frame, Y up (the build
    direction; the bed at Y = 0, the finished face at Y = y0), Z along the
    bearing axis (the bearing goes in from +Z)."""

    y0: float            # finished mounting face (datum)
    axis_y: float
    cl: float            # cos / sin of the legs' angle from horizontal
    sl: float
    cp: float            # cos / sin of the print angle (keel, bore crown)
    sp: float
    leg_w: float
    hd: float            # half-depth (Z) of legs and boss
    boss_r: float
    seat_r: float
    seat_z0: float       # the seat runs from here to the front face (z = hd)
    shoulder_r: float
    bore_p: float        # printed teardrop bore radius
    bolt_x: float
    bolt_z: float
    bolt_r: float
    cb_r: float
    cb_floor: float
    pad_hx: float        # foot pad half-size, round each bolt line
    pad_hz: float
    pad_top: float
    pad_corner: float
    skin: float
    floor_y: float       # lattice cavity floor
    in_nx: float         # inner faces: the plane through the foot's inner edge
    in_ny: float         # on the bed and the crotch under the boss,
    in_c: float          # in-leg where in_nx*|x| + in_ny*y >= in_c
    drain_x: float       # vertical drains up through each cavity floor,
    drain_z: float       # at (+-drain_x, +-drain_z); none if drain_r is 0
    drain_r: float
    cell: float          # lattice cell across; 2x tall
    strut_r: float
    strut_rise: float
    grade_r: float
    a_joint: float       # along-leg distance from the axis to the boss edge
    a_foot: float        # ... and to the top of the foot
    boss_fillet: float
    pad_fillet: float
    machined: bool
    cutaway: bool

    def leg_x(self, y):
        """X of the right leg's centre line at height y."""
        return self.bolt_x * (self.axis_y - y) / (self.axis_y - self.y0)

    @property
    def top(self):
        return self.axis_y + self.boss_r

    @property
    def leg_angle_deg(self):
        return math.degrees(math.atan2(self.sl, self.cl))

    @property
    def x_max(self):
        return self.bolt_x + self.pad_hx          # the legs are cut at the feet's outer faces


def make_spec(axis_height=70.0, bolt_pitch=(100.0, 28.0), leg_width=18.0, depth=16.0,
              boss_r=18.0, skin=1.2, pad_height=11.0, pad_size=(16.0, 44.0),
              lattice_cell=6.0, strut_r=0.5, strut_rise=0.25, grade_radius=6.0,
              drains=True, machined=False, cutaway=False) -> Spec:
    y0 = FACE_STOCK
    axis_y = y0 + axis_height
    bolt_x, bolt_z = 0.5 * bolt_pitch[0], 0.5 * bolt_pitch[1]
    theta = math.atan2(axis_height, bolt_x)          # centre line: bolt line -> axis
    print_angle = math.radians(90.0 - PRINT_LIMIT_DEG + OVERHANG_MARGIN_DEG)
    if theta < print_angle:
        raise ValueError(f"legs at {math.degrees(theta):.1f} deg would overhang: raise the axis or "
                         "narrow the bolt pattern")
    cp, sp = math.cos(print_angle), math.sin(print_angle)
    hd = 0.5 * depth
    cb_r = 0.5 * M5_CB_D
    if bolt_z - cb_r < hd + 0.75:
        raise ValueError("counterbores would cut into the legs: widen the Z bolt pitch")
    seat_r, shoulder_r = 0.5 * BRG_D, 0.5 * SHOULDER_D
    pad_top = y0 + pad_height
    sl, cl = math.sin(theta), math.cos(theta)
    # The inner faces taper the legs: from the foot's inner edge on the bed up
    # to a crotch 1 mm under the boss, so the round boss sits wholly on the
    # legs and nothing hangs below the crotch.
    x_in = bolt_x - 0.5 * leg_width / sl
    y_crotch = axis_y - boss_r - 1.0
    L_in = math.hypot(x_in, y_crotch)
    if math.atan2(y_crotch, x_in) < print_angle:
        raise ValueError("the legs' inner faces would overhang")
    floor_y = pad_top + skin
    # Drains between the lattice's foot nodes (they sit on a cell-sized grid
    # from the origin), so they cut no strut: inside the cavity floor, inside
    # the leg's foot all the way down to the bed, clear of the counterbores.
    drain_r, dz = 1.5, 0.5 * lattice_cell
    floor_hi = (0.5 * leg_width - skin - (floor_y - axis_y) * cl) / sl
    ok = [x for x in (lattice_cell * (i + 0.5) for i in range(int(bolt_x / lattice_cell) + 2))
          if x - drain_r >= x_in + 0.5 and x + drain_r <= floor_hi - 0.5
          and math.hypot(x - bolt_x, bolt_z - dz) >= 0.5 * M5_CB_D + drain_r + 1.0]
    if drains and not ok:
        raise ValueError("no room for powder drains between the lattice nodes")
    drain_x = ok[-1] if ok else 0.0
    spec = Spec(
        y0=y0, axis_y=axis_y, cl=cl, sl=sl, cp=cp, sp=sp, leg_w=leg_width, hd=hd,
        boss_r=boss_r, seat_r=seat_r, seat_z0=hd - BRG_B, shoulder_r=shoulder_r,
        bore_p=(shoulder_r - BORE_STOCK) * cp,
        bolt_x=bolt_x, bolt_z=bolt_z, bolt_r=0.5 * M5_CLEAR, cb_r=cb_r, cb_floor=pad_top - M5_CB_DEPTH,
        pad_hx=0.5 * pad_size[0], pad_hz=0.5 * pad_size[1], pad_top=pad_top, pad_corner=4.0,
        skin=skin, floor_y=floor_y,
        in_nx=y_crotch / L_in, in_ny=x_in / L_in, in_c=x_in * y_crotch / L_in,
        drain_x=drain_x, drain_z=dz, drain_r=drain_r if drains else 0.0,
        cell=lattice_cell, strut_r=strut_r, strut_rise=strut_rise, grade_r=grade_radius,
        a_joint=boss_r, a_foot=(axis_y - pad_top) / sl,
        boss_fillet=3.0, pad_fillet=2.0, machined=bool(machined), cutaway=bool(cutaway))
    return spec


# ── SDF pieces, NumPy (each mirrored in WGSL below) ──────────────────────────

def _hyp(u, v):
    return np.sqrt(u * u + v * v)


def _smin(a, b, k):
    """Cubic smooth union: a fillet of size ~k, only in concave corners.
    Its gradient is a convex blend of the two, so it is 1-Lipschitz and a
    fillet's slope lies between the two faces it joins."""
    h = np.maximum(k - np.abs(a - b), 0.0) / k
    return np.minimum(a, b) - h * h * h * k / 6.0


def _teardrop_r(y, x, c, s):
    """Teardrop "radius" pointing down (-y): plain radius above, and below
    the tangent points the distance to two faces at acos(c) from horizontal
    meeting in a V under the centre. 1-Lipschitz, like a radius."""
    r = _hyp(x, y)
    return np.where(-y > r * c, np.abs(x) * s - y * c, r)


def _rrect(u, v, hx, hz, rc):
    """Exact 2D distance to a rounded rectangle."""
    qx, qz = np.abs(u) - hx + rc, np.abs(v) - hz + rc
    return _hyp(np.maximum(qx, 0.0), np.maximum(qz, 0.0)) + np.minimum(np.maximum(qx, qz), 0.0) - rc


def _ring(dr, h, half_h):
    """Exact distance to a solid of revolution with a rectangular section."""
    qx, qy = dr, np.abs(h) - half_h
    return np.minimum(np.maximum(qx, qy), 0.0) + _hyp(np.maximum(qx, 0.0), np.maximum(qy, 0.0))


def _xyz(p):
    p = np.asarray(p, dtype=np.float64).reshape(-1, 3)
    return p[:, 0], p[:, 1], p[:, 2]


def outer(p, s: Spec):
    """The part's outer solid, as built, before any holes: legs, boss, feet."""
    x, y, z = _xyz(p)
    ax, az, dy = np.abs(x), np.abs(z), y - s.axis_y
    o = ax * s.sl + dy * s.cl                        # across the right leg (folded)
    inner = s.in_c - (ax * s.in_nx + y * s.in_ny)    # < 0 on the leg side of the inner face
    # Cut a fillet's width inside the feet's outer faces: below the feet's
    # tops a leg's outer face would otherwise run on outboard of the foot,
    # past the bolts (and cut flush, the fillet would bulge it proud).
    legs = np.maximum(np.maximum(np.maximum(np.maximum(o - 0.5 * s.leg_w, inner), az - s.hd), -y),
                      ax - (s.bolt_x + s.pad_hx - s.pad_fillet))
    boss = np.maximum(_hyp(x, dy) - s.boss_r, az - s.hd)
    pads = np.maximum(np.maximum(_rrect(ax - s.bolt_x, z, s.pad_hx, s.pad_hz, s.pad_corner), y - s.pad_top), -y)
    # Clipped at the bed again: the fillet between legs and pads would
    # otherwise dip under it where both stand on it.
    return np.maximum(_smin(_smin(legs, boss, s.boss_fillet), pads, s.pad_fillet), -y)


def bore(p, s: Spec):
    """The bearing bore: a teardrop with its crown up as built; as finished,
    the H7 seat from the front face over the shoulder bore."""
    x, y, z = _xyz(p)
    if s.machined:
        r = _hyp(x, y - s.axis_y)
        return np.minimum(np.maximum(r - s.seat_r, s.seat_z0 - z), r - s.shoulder_r)
    return _teardrop_r(s.axis_y - y, x, s.cp, s.sp) - s.bore_p


def screw_holes(p, s: Spec):
    """Clearance holes, counterbores, and the clear column above each
    counterbore (room for the head and the hex key)."""
    x, y, z = _xyz(p)
    rb = _hyp(np.abs(x) - s.bolt_x, np.abs(z) - s.bolt_z)
    return np.minimum(rb - s.bolt_r, np.maximum(rb - s.cb_r, s.cb_floor - y))


def drains(p, s: Spec):
    """Powder drains: vertical holes up from the bed through each leg's
    foot, 0.5 mm into its cavity, between the lattice's foot nodes."""
    x, y, z = _xyz(p)
    if s.drain_r <= 0.0:
        return np.full_like(x, 1e9)
    d = _hyp(np.abs(x) - s.drain_x, np.abs(z) - s.drain_z) - s.drain_r
    return np.maximum(d, y - (s.floor_y + 0.5))


def holes(p, s: Spec):
    return np.minimum(np.minimum(bore(p, s), screw_holes(p, s)), drains(p, s))


def cavity(p, s: Spec):
    """Where the lattice goes: each leg shrunk by the skin, above a floor
    over the foot, outside the boss grown by the skin (whose keel makes the
    cavity's top end a 50 deg ceiling)."""
    x, y, z = _xyz(p)
    ax, az, dy = np.abs(x), np.abs(z), y - s.axis_y
    o = ax * s.sl + dy * s.cl
    inner = s.in_c - (ax * s.in_nx + y * s.in_ny)
    d = np.maximum(np.maximum(o - (0.5 * s.leg_w - s.skin), inner + s.skin), az - (s.hd - s.skin))
    d = np.maximum(d, s.floor_y - y)
    return np.maximum(d, s.boss_r + s.skin - _teardrop_r(dy, x, s.cp, s.sp))


def strut_radius(p, s: Spec):
    """Strut radius: strut_r mid-leg, + strut_rise over a Gaussian of grade_r
    at each end of the leg (the boss and the foot)."""
    x, y, _ = _xyz(p)
    along = np.abs(x) * s.cl - (y - s.axis_y) * s.sl
    dl = np.minimum(np.abs(along - s.a_joint), np.abs(along - s.a_foot))
    return s.strut_r + s.strut_rise * np.exp(-dl * dl / (2.0 * s.grade_r ** 2))


def lattice(p, s: Spec):
    """A body-centred strut lattice, cell `cell` across and 2 x `cell` tall,
    nodes on the cavity floor. Folded into one octant of a cell, the only
    strut is the half-diagonal from the node at the origin to the corner, so
    the distance is to one segment (exact: the cell's mirror planes are the
    lattice's). Every strut climbs at atan(2 / sqrt 2) = 54.7 deg."""
    x, y, z = _xyz(p)
    e = np.array([0.5 * s.cell, s.cell, 0.5 * s.cell])
    q = np.stack([x, y - s.floor_y, z], 1)
    f = q - np.floor(q / (2.0 * e) + 0.5) * (2.0 * e)
    a = np.abs(f)
    t = np.clip((a * e).sum(1) / (e @ e), 0.0, 1.0)
    d = np.linalg.norm(a - t[:, None] * e, axis=1)
    return d - strut_radius(p, s)


def _finish(d, p, s: Spec):
    x, y, z = _xyz(p)
    if s.machined:
        d = np.maximum(d, s.y0 - y)
    if s.cutaway:
        d = np.maximum(d, np.minimum(x, z))
    return d


def skin_sdf(p, s: Spec):
    d = np.maximum(np.maximum(outer(p, s), -holes(p, s)), -cavity(p, s))
    return _finish(d, p, s)


def core_sdf(p, s: Spec):
    # Grown 0.3 mm into the skin, so the two bond with no seam.
    d = np.maximum(np.maximum(cavity(p, s) - 0.3, lattice(p, s)), -holes(p, s))
    return _finish(d, p, s)


def part_sdf(p, s: Spec):
    """The printed part: skin and core together."""
    return np.minimum(skin_sdf(p, s), core_sdf(p, s))


# ── The same in WGSL ─────────────────────────────────────────────────────────

_WGSL_COMMON = """
fn PFX_smin(a: f32, b: f32, kk: f32) -> f32 {
    let h = max(kk - abs(a - b), 0.0) / kk;
    return min(a, b) - h * h * h * kk / 6.0;
}
fn PFX_teardrop_r(y: f32, x: f32, c: f32, s: f32) -> f32 {
    let r = length(vec2<f32>(x, y));
    return select(r, abs(x) * s - y * c, -y > r * c);
}
fn PFX_rrect(u: f32, v: f32, hx: f32, hz: f32, rc: f32) -> f32 {
    let qx = abs(u) - hx + rc;
    let qz = abs(v) - hz + rc;
    return length(max(vec2<f32>(qx, qz), vec2<f32>(0.0))) + min(max(qx, qz), 0.0) - rc;
}
fn PFX_outer(p: vec3<f32>) -> f32 {
    let ax = abs(p.x);
    let az = abs(p.z);
    let dy = p.y - PFX_axis_y;
    let o = ax * PFX_sl + dy * PFX_cl;
    let inner = PFX_in_c - (ax * PFX_in_nx + p.y * PFX_in_ny);
    let legs = max(max(max(max(o - 0.5 * PFX_leg_w, inner), az - PFX_hd), -p.y),
                   ax - (PFX_bolt_x + PFX_pad_hx - PFX_pad_fillet));
    let boss = max(length(vec2<f32>(p.x, dy)) - PFX_boss_r, az - PFX_hd);
    let pads = max(max(PFX_rrect(ax - PFX_bolt_x, p.z, PFX_pad_hx, PFX_pad_hz, PFX_pad_corner),
                       p.y - PFX_pad_top), -p.y);
    return max(PFX_smin(PFX_smin(legs, boss, PFX_boss_fillet), pads, PFX_pad_fillet), -p.y);
}
fn PFX_screw_holes(p: vec3<f32>) -> f32 {
    let rb = length(vec2<f32>(abs(p.x) - PFX_bolt_x, abs(p.z) - PFX_bolt_z));
    return min(rb - PFX_bolt_r, max(rb - PFX_cb_r, PFX_cb_floor - p.y));
}
fn PFX_cavity(p: vec3<f32>) -> f32 {
    let ax = abs(p.x);
    let az = abs(p.z);
    let dy = p.y - PFX_axis_y;
    let o = ax * PFX_sl + dy * PFX_cl;
    let inner = PFX_in_c - (ax * PFX_in_nx + p.y * PFX_in_ny);
    var d = max(max(o - (0.5 * PFX_leg_w - PFX_skin), inner + PFX_skin), az - (PFX_hd - PFX_skin));
    d = max(d, PFX_floor_y - p.y);
    return max(d, PFX_boss_r + PFX_skin - PFX_teardrop_r(dy, p.x, PFX_cp, PFX_sp));
}
fn PFX_lattice(p: vec3<f32>) -> f32 {
    let e = vec3<f32>(0.5 * PFX_cell, PFX_cell, 0.5 * PFX_cell);
    let q = vec3<f32>(p.x, p.y - PFX_floor_y, p.z);
    let f = q - floor(q / (2.0 * e) + vec3<f32>(0.5)) * (2.0 * e);
    let a = abs(f);
    let t = clamp(dot(a, e) / dot(e, e), 0.0, 1.0);
    let along = abs(p.x) * PFX_cl - (p.y - PFX_axis_y) * PFX_sl;
    let dl = min(abs(along - PFX_a_joint), abs(along - PFX_a_foot));
    let r = PFX_strut_r + PFX_strut_rise * exp(-dl * dl * PFX_inv_2g2);
    return length(a - t * e) - r;
}
"""

_WGSL_BORE_PRINTED = """
fn PFX_bore(p: vec3<f32>) -> f32 {
    return PFX_teardrop_r(PFX_axis_y - p.y, p.x, PFX_cp, PFX_sp) - PFX_bore_p;
}
"""

_WGSL_BORE_MACHINED = """
fn PFX_bore(p: vec3<f32>) -> f32 {
    let r = length(vec2<f32>(p.x, p.y - PFX_axis_y));
    return min(max(r - PFX_seat_r, PFX_seat_z0 - p.z), r - PFX_shoulder_r);
}
"""

_WGSL_RING = """
fn PFX_ring(dr: f32, h: f32, half_h: f32) -> f32 {
    let q = vec2<f32>(dr, abs(h) - half_h);
    return min(max(q.x, q.y), 0.0) + length(max(q, vec2<f32>(0.0)));
}
"""


def _consts(values):
    """WGSL constants for a dict of Python floats."""
    return "".join(f"const PFX_{k}: f32 = {float(v)!r};\n" for k, v in values.items())


def _spec_consts(s: Spec):
    keys = ("y0", "axis_y", "cl", "sl", "cp", "sp", "leg_w", "hd", "boss_r", "seat_r", "seat_z0",
            "shoulder_r", "bore_p", "bolt_x", "bolt_z", "bolt_r", "cb_r", "cb_floor", "pad_hx", "pad_hz",
            "pad_top", "pad_corner", "skin", "floor_y", "in_nx", "in_ny", "in_c", "drain_x", "drain_z", "drain_r", "cell", "strut_r", "strut_rise",
            "a_joint", "a_foot", "boss_fillet", "pad_fillet")
    v = {k: getattr(s, k) for k in keys}
    v["inv_2g2"] = 1.0 / (2.0 * s.grade_r ** 2)
    drains = ("let d = length(vec2<f32>(abs(p.x) - PFX_drain_x, abs(p.z) - PFX_drain_z)) - PFX_drain_r;\n"
              "    return max(d, p.y - (PFX_floor_y + 0.5));" if s.drain_r > 0.0 else "return 1e9;")
    drains = f"fn PFX_drains(p: vec3<f32>) -> f32 {{\n    {drains}\n}}\n"
    return (_consts(v) + _WGSL_COMMON + drains
            + (_WGSL_BORE_MACHINED if s.machined else _WGSL_BORE_PRINTED))


def _wgsl_finish(s: Spec):
    return (("\n    d = max(d, PFX_y0 - p.y);" if s.machined else "")
            + ("\n    d = max(d, min(p.x, p.z));" if s.cutaway else "") + "\n    return d;")


_WGSL_HOLES = "min(min(PFX_bore(p), PFX_screw_holes(p)), PFX_drains(p))"


class BracketSkin(CustomSDF):
    """The printed part minus its lattice: the outer solid with the bore,
    screw holes and drains cut, hollowed by the lattice cavity."""

    LIPSCHITZ = 1.05     # max/min of 1-Lipschitz pieces (measured 1.00 in the tests)

    def __init__(self, spec: Spec, **kwargs):
        super().__init__(**kwargs)
        self.spec = spec
        self.HELPERS = _spec_consts(spec)
        self.WGSL = (f"var d = max(max(PFX_outer(p), -{_WGSL_HOLES}), -PFX_cavity(p));"
                     + _wgsl_finish(spec))

    def sdf_bounds(self):
        s = self.spec
        return (-s.x_max - 0.5, -0.5, -s.pad_hz - 0.5), (s.x_max + 0.5, s.top + 0.5, s.pad_hz + 0.5)

    def sdf_numpy(self, p, k):
        return skin_sdf(p, self.spec)


class BracketCore(CustomSDF):
    """The lattice in both legs' cavities, graded thicker at the leg ends."""

    LIPSCHITZ = 1.1      # 1 + the radius grading's slope (measured in the tests)

    def __init__(self, spec: Spec, **kwargs):
        super().__init__(**kwargs)
        self.spec = spec
        self.HELPERS = _spec_consts(spec)
        self.WGSL = (f"var d = max(max(PFX_cavity(p) - 0.3, PFX_lattice(p)), -{_WGSL_HOLES});"
                     + _wgsl_finish(spec))

    def sdf_bounds(self):
        s = self.spec
        x = (0.5 * s.leg_w + (s.axis_y - s.floor_y) * s.cl) / s.sl + 0.5
        return (-x, s.floor_y - 0.5, -s.hd - 0.5), (x, s.axis_y, s.hd + 0.5)

    def sdf_numpy(self, p, k):
        return core_sdf(p, self.spec)


# ── Reference parts (not printed) ────────────────────────────────────────────

class BearingAndShaft(CustomSDF):
    """The 608's races and the 8 mm shaft, the bearing in its seat. Drawn in
    the finished part only (the as-built bore is undersize)."""

    LIPSCHITZ = 1.0
    EXACT = False

    def __init__(self, spec: Spec, **kwargs):
        super().__init__(**kwargs)
        s = spec
        self.axis_y = s.axis_y
        self.z_b = s.hd - 0.5 * BRG_B
        self.outer = (s.seat_r - 0.9, 0.9)
        self.inner = (5.0, 1.0)
        z0, z1 = -s.hd - 8.0, s.hd + 22.0
        self.shaft_mid, self.shaft_half = 0.5 * (z0 + z1), 0.5 * (z1 - z0)
        self.cutaway = s.cutaway
        R = s.seat_r + 0.5
        self.bounds = ((-R, s.axis_y - R, z0 - 0.5), (R, s.axis_y + R, z1 + 0.5))
        self.HELPERS = _consts(dict(axis_y=self.axis_y, z_b=self.z_b, o_mid=self.outer[0], o_half=self.outer[1],
                                    i_mid=self.inner[0], i_half=self.inner[1], shaft_mid=self.shaft_mid,
                                    shaft_half=self.shaft_half, bh=0.5 * BRG_B)) + _WGSL_RING
        self.WGSL = """let r = length(vec2<f32>(p.x, p.y - PFX_axis_y));
    let h = p.z - PFX_z_b;
    let races = min(PFX_ring(abs(r - PFX_o_mid) - PFX_o_half, h, PFX_bh),
                    PFX_ring(abs(r - PFX_i_mid) - PFX_i_half, h, PFX_bh));
    var d = min(races, PFX_ring(r - 4.0, p.z - PFX_shaft_mid, PFX_shaft_half));""" + \
            ("\n    d = max(d, min(p.x, p.z));" if self.cutaway else "") + "\n    return d;"

    def sdf_bounds(self):
        return self.bounds

    def sdf_numpy(self, p, k):
        x, y, z = _xyz(p)
        r = _hyp(x, y - self.axis_y)
        h = z - self.z_b
        races = np.minimum(_ring(np.abs(r - self.outer[0]) - self.outer[1], h, 0.5 * BRG_B),
                           _ring(np.abs(r - self.inner[0]) - self.inner[1], h, 0.5 * BRG_B))
        d = np.minimum(races, _ring(r - 4.0, z - self.shaft_mid, self.shaft_half))
        return np.maximum(d, np.minimum(x, z)) if self.cutaway else d


class Screws(CustomSDF):
    """Four M5 x 12 ISO 4762 cap screws, heads in the counterbores, shanks
    running on into the machine frame under the mounting face."""

    LIPSCHITZ = 1.0

    def __init__(self, spec: Spec, **kwargs):
        super().__init__(**kwargs)
        s = spec
        self.s = s
        self.y_bot = s.cb_floor - 12.0
        hx, hz = s.bolt_x + 0.5 * M5_DK + 0.5, s.bolt_z + 0.5 * M5_DK + 0.5
        self.bounds = ((-hx, self.y_bot - 0.5, -hz), (hx, s.cb_floor + M5_K + 0.5, hz))
        self.HELPERS = _consts(dict(bolt_x=s.bolt_x, bolt_z=s.bolt_z, cb_floor=s.cb_floor,
                                    hr=0.5 * M5_DK, hk=0.5 * M5_K, y_bot=self.y_bot)) + _WGSL_RING
        self.WGSL = """let a = vec2<f32>(abs(p.x) - PFX_bolt_x, abs(p.z) - PFX_bolt_z);
    let rs = length(a);
    let yh = p.y - PFX_cb_floor;
    var head = PFX_ring(rs - PFX_hr, yh - PFX_hk, PFX_hk);
    let hexr = max(abs(a.x), 0.5 * abs(a.x) + 0.866 * abs(a.y)) - 2.0;
    head = max(head, -max(hexr, 2.0 - yh));
    let shank = PFX_ring(rs - 2.5, p.y - 0.5 * (PFX_cb_floor + PFX_y_bot), 0.5 * (PFX_cb_floor - PFX_y_bot));
    return min(head, shank);"""

    def sdf_bounds(self):
        return self.bounds

    def sdf_numpy(self, p, k):
        s = self.s
        x, y, z = _xyz(p)
        ax, az = np.abs(x) - s.bolt_x, np.abs(z) - s.bolt_z
        rs = _hyp(ax, az)
        yh = y - s.cb_floor
        head = _ring(rs - 0.5 * M5_DK, yh - 0.5 * M5_K, 0.5 * M5_K)
        hexr = np.maximum(np.abs(ax), 0.5 * np.abs(ax) + 0.866 * np.abs(az)) - 2.0   # 4 mm hex socket
        head = np.maximum(head, -np.maximum(hexr, 2.0 - yh))
        shank = _ring(rs - 2.5, y - 0.5 * (s.cb_floor + self.y_bot), 0.5 * (s.cb_floor - self.y_bot))
        return np.minimum(head, shank)


# ── Builders ─────────────────────────────────────────────────────────────────

def build_bracket_objects(references: bool = True, **spec_kw):
    """The skin, the core and (with `references`) the screws and, in the
    finished part, the bearing and shaft. Returns (objects, spec)."""
    spec = make_spec(**spec_kw)
    skin = BracketSkin(spec, name="Pedestal skin", info={"role": "Printed skin (AlSi10Mg)"})
    skin.material = SKIN
    core = BracketCore(spec, name="Lattice core", info={"role": "Printed lattice"})
    core.material = LATTICE
    objects = [skin, core]
    if references:
        refs = []
        if spec.machined:
            steel = BearingAndShaft(spec, name="608 bearing races + 8 mm shaft")
            steel.material = STEEL
            refs.append(steel)
        screws = Screws(spec, name="M5 x 12 ISO 4762 screws")
        screws.material = BLACK_OXIDE
        refs.append(screws)
        for r in refs:
            # Not part of the print: skipped by the overhang overlay and by
            # `with scene.printed_only():` (mesh export, printability checks).
            r.printed = False
            objects.append(r)
    return objects, spec


def build_scene(*, headless: bool = False, res: tuple = (1280, 720), show_controls: bool = True,
                overhang: bool | None = None, machined: bool = True, cutaway: bool = True,
                references: bool = True, **spec_kw) -> Scene:
    """The scene: finished and cut away by default; `machined=False` for the
    part as built, with the overhang overlay on."""
    objects, spec = build_bracket_objects(references=references, machined=machined, cutaway=cutaway, **spec_kw)
    build_volume = BuildVolume(center=[0.0, 60.0, 0.0], size=[180.0, 120.0, 120.0],
                               self_supporting_angle_deg=PRINT_LIMIT_DEG, layer_height=0.03)
    camera = Camera(pos=CAMERA_POS, target=(0.0, 0.42 * spec.top, 0.0))
    scene = Scene(name="Printed Bearing Pedestal", res=res, camera=camera, build_volume=build_volume,
                  theme="Classic", show_controls=show_controls, objects=objects, headless=headless)
    # Overhang overlay: printed faces past the limit get painted. As built,
    # nothing but the bed contact should be. As finished, the round seat's
    # crown is (it was machined there, not printed).
    scene.show_overhang = (not machined) if overhang is None else overhang
    scene.overhang_overlay_alpha = 0.6
    return scene


# ── Reduced-order structural model ───────────────────────────────────────────

def _frame_element(E, A, I, As, L, G):
    """Local stiffness of a 2D Timoshenko beam (u, v, rot at both ends)."""
    phi = 12.0 * E * I / (G * As * L * L)
    a = E * A / L
    b = E * I / (L ** 3 * (1.0 + phi))
    k = np.zeros((6, 6))
    k[0, 0] = k[3, 3] = a
    k[0, 3] = k[3, 0] = -a
    k[1, 1] = k[4, 4] = 12.0 * b
    k[1, 4] = k[4, 1] = -12.0 * b
    k[1, 2] = k[2, 1] = k[1, 5] = k[5, 1] = 6.0 * L * b
    k[2, 4] = k[4, 2] = k[4, 5] = k[5, 4] = -6.0 * L * b
    k[2, 2] = k[5, 5] = (4.0 + phi) * L * L * b
    k[2, 5] = k[5, 2] = (2.0 - phi) * L * L * b
    return k


@dataclass
class Section:
    E: float
    A: float          # E-weighted (stiffness) area, in the skin's material
    I: float          # in-plane, E-weighted
    As: float         # shear area
    c: float          # extreme fibre, in-plane
    I_weak: float     # out-of-plane, for buckling


def tube_section(E, w, d, t, core_ratio=0.0) -> Section:
    """A w (in-plane) x d rectangular tube of wall t, its inside filled with
    a core of modulus core_ratio * E."""
    wi, di = w - 2.0 * t, d - 2.0 * t
    A = w * d - wi * di * (1.0 - core_ratio)
    I = (d * w ** 3 - di * wi ** 3 * (1.0 - core_ratio)) / 12.0
    Iw = (w * d ** 3 - wi * di ** 3 * (1.0 - core_ratio)) / 12.0
    return Section(E, A, I, 2.0 * t * w, 0.5 * w, Iw)


def solid_section(E, w, d) -> Section:
    return Section(E, w * d, d * w ** 3 / 12.0, 5.0 / 6.0 * w * d, 0.5 * w, w * d ** 3 / 12.0)


_RIGID = Section(1e9, 1e6, 1e9, 1e6, 1.0, 1e9)


class Frame:
    """A 2D frame by the direct stiffness method: nodes (x, y), Timoshenko
    elements, fixed nodes, a force at one node."""

    def __init__(self):
        self.nodes, self.fixed, self.elems = [], set(), []

    def node(self, xy, fixed=False):
        self.nodes.append(np.asarray(xy, float))
        if fixed:
            self.fixed.add(len(self.nodes) - 1)
        return len(self.nodes) - 1

    def elem(self, i, j, sec: Section, name=""):
        self.elems.append((i, j, sec, name))

    def _T(self, i, j):
        d = self.nodes[j] - self.nodes[i]
        L = float(np.hypot(*d))
        c, s = d / L
        R = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
        T = np.zeros((6, 6))
        T[:3, :3] = R
        T[3:, 3:] = R
        return T, L

    def solve(self, load_node, F):
        n = len(self.nodes)
        K = np.zeros((3 * n, 3 * n))
        for i, j, sec, _ in self.elems:
            T, L = self._T(i, j)
            k = T.T @ _frame_element(sec.E, sec.A, sec.I, sec.As, L, sec.E / (2.0 * (1.0 + NU))) @ T
            dofs = [3 * i, 3 * i + 1, 3 * i + 2, 3 * j, 3 * j + 1, 3 * j + 2]
            K[np.ix_(dofs, dofs)] += k
        free = [d for d in range(3 * n) if d // 3 not in self.fixed]
        f = np.zeros(3 * n)
        f[3 * load_node:3 * load_node + 2] = F
        u = np.zeros(3 * n)
        u[free] = np.linalg.solve(K[np.ix_(free, free)], f[free])
        return u

    def stiffness(self, node):
        """2x2 translational stiffness at a node (no moment applied there)."""
        flex = np.stack([self.solve(node, e)[3 * node:3 * node + 2] for e in np.eye(2)], 1)
        return np.linalg.inv(0.5 * (flex + flex.T))

    def member_forces(self, u):
        """(name, N, max |M|, section) per element, rigid links skipped."""
        out = []
        for i, j, sec, name in self.elems:
            if sec is _RIGID:
                continue
            T, L = self._T(i, j)
            ue = np.concatenate([u[3 * i:3 * i + 3], u[3 * j:3 * j + 3]])
            f = _frame_element(sec.E, sec.A, sec.I, sec.As, L, sec.E / (2.0 * (1.0 + NU))) @ (T @ ue)
            out.append((name, -f[0], max(abs(f[2]), abs(f[5])), sec, L))
        return out


def _frame_report(frame: Frame, node: int, load: float, E_skin: float):
    """Stiffness and the worst stresses over every radial load direction."""
    K = frame.stiffness(node)
    sigma, n_comp = 0.0, 0.0
    for ang in np.radians(np.arange(0.0, 360.0, 5.0)):
        u = frame.solve(node, load * np.array([math.cos(ang), math.sin(ang)]))
        for _, N, M, sec, L in frame.member_forces(u):
            # Strain in the outer fibre, times the skin's modulus.
            sigma = max(sigma, E_skin * (abs(N) / (sec.E * sec.A) + M * sec.c / (sec.E * sec.I)))
            n_comp = max(n_comp, -N)
    eig = np.linalg.eigvalsh(K)
    return {"K": K, "k_min": float(eig[0]), "k_max": float(eig[1]), "sigma": sigma, "compression": n_comp}


def leg_width_at(s: Spec, a: float) -> float:
    """In-plane width of a leg at along-leg distance `a` from the axis,
    across its centre line: from the inner face to the outer one."""
    x, y = a * s.cl, s.axis_y - a * s.sl
    inner = (x * s.in_nx + y * s.in_ny - s.in_c) / (s.in_nx * s.sl + s.in_ny * s.cl)
    return 0.5 * s.leg_w + inner


def printed_frame(s: Spec, core_density: float, segments: int = 6) -> tuple:
    """The legs as `segments` Timoshenko beams each, clamped at the top of
    the feet, their sections following the taper (each segment takes its
    width at the end nearer the foot, the narrower one), rigid in the boss.
    Returns (frame, load node, narrowest section)."""
    E = ALSI10MG[1]
    ratio = GIBSON_ASHBY_C * core_density ** 2
    f = Frame()
    c = f.node((0.0, s.axis_y))
    a = np.linspace(s.a_foot, s.a_joint, segments + 1)
    secs = [tube_section(E, leg_width_at(s, a[i]), 2.0 * s.hd, s.skin, ratio) for i in range(segments)]
    for sgn in (1.0, -1.0):
        prev = f.node((sgn * a[0] * s.cl, s.axis_y - a[0] * s.sl), fixed=True)
        for i in range(segments):
            nxt = f.node((sgn * a[i + 1] * s.cl, s.axis_y - a[i + 1] * s.sl))
            f.elem(prev, nxt, secs[i], "leg")
            prev = nxt
        f.elem(prev, c, _RIGID)
    return f, c, secs[0]


# Baseline: a 6061-T6 pedestal milled from one billet: base plate with the
# same footprint and counterbored M5 pattern, an upright as deep as the
# printed part, the same bore. Same axis height above the mounting face.
BASE_PLATE = (116.0, 44.0, 12.0)
BASE_UPRIGHT = (40.0, 16.0)              # width (X), depth (Z)
BASE_TOP_WALL = 9.0                      # metal over the bore


def baseline(s: Spec | None = None) -> dict:
    """The machined pedestal's mass and structural numbers."""
    s = s or make_spec()
    rho, E = AL6061_T6[0], AL6061_T6[1]
    px, pz, pt = BASE_PLATE
    bw, bd = BASE_UPRIGHT
    h_ax = s.axis_y - s.y0
    up_h = h_ax + s.seat_r + BASE_TOP_WALL - pt
    seat = math.pi * (s.seat_r ** 2 * BRG_B + s.shoulder_r ** 2 * (bd - BRG_B))
    screws = 4 * math.pi * (s.bolt_r ** 2 * (pt - M5_CB_DEPTH) + s.cb_r ** 2 * M5_CB_DEPTH)
    vol = px * pz * pt + bw * bd * up_h - seat - screws
    f = Frame()
    c = f.node((0.0, h_ax))
    base = f.node((0.0, 0.5 * pt))
    below = f.node((0.0, h_ax - s.seat_r))
    f.elem(base, below, solid_section(E, bw, bd), "upright")
    f.elem(below, c, _RIGID)
    plate = solid_section(E, pt, pz)
    plate = Section(E, pz * pt, pz * pt ** 3 / 12.0, 5.0 / 6.0 * pz * pt, 0.5 * pt, pt * pz ** 3 / 12.0)
    for sgn in (1.0, -1.0):
        edge = f.node((sgn * 0.5 * bw, 0.5 * pt))
        bolt = f.node((sgn * s.bolt_x, 0.5 * pt), fixed=True)
        f.elem(base, edge, _RIGID)
        f.elem(edge, bolt, plate, "plate")
    r = _frame_report(f, c, DESIGN_LOAD, E)
    r.update(volume_cm3=vol / 1000.0, mass_g=vol / 1000.0 * rho,
             ring=(s.seat_r, BASE_TOP_WALL, bd), material=AL6061_T6)
    return r


def ring_ovalisation(load, r_in, t, b, E):
    """Roark Table 9.2 case 1: change in diameter of a thin ring of mean
    radius R under diametral loads W, 0.1488 W R^3 / EI."""
    R = r_in + 0.5 * t
    return 0.1488 * load * R ** 3 / (E * b * t ** 3 / 12.0)


def measure(s: Spec | None = None, samples: int = 400_000, backend: str = "numpy", seed: int = 1) -> dict:
    """Volume of the finished printed part and the lattice's relative
    density, by sampling the SDFs (stratified on a jittered grid)."""
    s = s or make_spec()
    fin = Spec(**{**s.__dict__, "machined": True, "cutaway": False})
    skin, core = BracketSkin(fin), BracketCore(fin)
    rng = np.random.default_rng(seed)
    lo, hi = map(np.asarray, skin.sdf_bounds())
    n = max(int(round(samples ** (1 / 3))), 8)
    g = np.stack(np.meshgrid(*[np.arange(n)] * 3, indexing="ij"), -1).reshape(-1, 3)
    P = lo + (g + rng.random(g.shape)) / n * (hi - lo)

    def ev(obj, Q):
        if backend == "numpy":
            return obj.sdf_numpy(Q, ())
        return np.asarray(obj.evaluate(Q, backend=backend), np.float64)

    solid = np.minimum(ev(skin, P), ev(core, P)) < 0.0
    vol = float(solid.mean() * np.prod(hi - lo)) / 1000.0
    # Relative density, deep inside the cavity (clear of the bonded seam).
    clo, chi = map(np.asarray, core.sdf_bounds())
    Q = clo + rng.random((samples // 2, 3)) * (chi - clo)
    Q = Q[cavity(Q, fin) < -0.6]
    rho_rel = float((ev(core, Q) < 0.0).mean())
    return {"volume_cm3": vol, "mass_g": vol * ALSI10MG[0], "core_density": rho_rel}


def compare(s: Spec | None = None, samples: int = 400_000, backend: str = "numpy") -> dict:
    """The printed pedestal against the machined one."""
    s = s or make_spec()
    m = measure(s, samples, backend)
    frame, c, sec = printed_frame(s, m["core_density"])
    p = _frame_report(frame, c, DESIGN_LOAD, ALSI10MG[1])
    b = baseline(s)
    E_p, E_b = ALSI10MG[1], AL6061_T6[1]
    leg_L = s.a_foot - s.a_joint
    p_cr = math.pi ** 2 * E_p * min(sec.I, sec.I_weak) / leg_L ** 2
    panel = s.leg_w - 2.0 * s.skin
    a_head = 0.25 * math.pi * (M5_DW ** 2 - M5_CLEAR ** 2)
    p.update(m)
    p["buckling_factor"] = p_cr / max(p["compression"], 1e-9)
    p["skin_buckling_mpa"] = 4.0 * math.pi ** 2 * E_p / (12.0 * (1 - NU ** 2)) * (s.skin / panel) ** 2
    p["ovalisation_um"] = 1e3 * ring_ovalisation(DESIGN_LOAD, s.seat_r, s.boss_r - s.seat_r, 2.0 * s.hd, E_p)
    b["ovalisation_um"] = 1e3 * ring_ovalisation(DESIGN_LOAD, s.seat_r, BASE_TOP_WALL, BASE_UPRIGHT[1], E_b)
    head_p = M5_PRELOAD / a_head
    for r, mat in ((p, ALSI10MG), (b, AL6061_T6)):
        r["deflection_um"] = 1e3 * DESIGN_LOAD / r["k_min"]
        r["safety_yield"] = mat[2] / r["sigma"]
        r["safety_yield_c0"] = mat[2] / (r["sigma"] * BRG_C0 / DESIGN_LOAD)
        r["head_pressure"] = head_p
        r["head_pressure_limit"] = 0.9 * mat[3]
        r["specific_stiffness"] = r["k_min"] / r["mass_g"]
    return {"printed": p, "baseline": b, "mass_ratio": b["mass_g"] / p["mass_g"],
            "stiffness_ratio": p["k_min"] / b["k_min"],
            "specific_stiffness_ratio": p["specific_stiffness"] / b["specific_stiffness"]}


def print_report(cmp: dict | None = None, s: Spec | None = None) -> dict:
    s = s or make_spec()
    cmp = cmp or compare(s)
    p, b = cmp["printed"], cmp["baseline"]
    lim = 0.5 * SEAT_H7_UM
    print("  Printed bearing pedestal (LPBF AlSi10Mg) vs machined 6061-T6 pedestal, "
          f"608 bearing, axis {s.axis_y - s.y0:.0f} mm, {DESIGN_LOAD:.0f} N radial")
    print(f"    {'':28s}{'printed':>12s}{'machined':>12s}")
    rows = [("mass (g)", p["mass_g"], b["mass_g"], "{:.0f}"),
            ("weakest radial k (kN/mm)", p["k_min"] / 1e3, b["k_min"] / 1e3, "{:.1f}"),
            ("stiffest radial k (kN/mm)", p["k_max"] / 1e3, b["k_max"] / 1e3, "{:.1f}"),
            ("k per gram (N/mm/g)", p["specific_stiffness"], b["specific_stiffness"], "{:.0f}"),
            ("seat deflection (um)", p["deflection_um"], b["deflection_um"], "{:.1f}"),
            ("peak stress (MPa)", p["sigma"], b["sigma"], "{:.1f}"),
            ("yield safety at C0", p["safety_yield_c0"], b["safety_yield_c0"], "{:.0f}"),
            (f"seat out-of-round (um, <{lim:.1f})", p["ovalisation_um"], b["ovalisation_um"], "{:.1f}"),
            ("head pressure / p_G (MPa)", p["head_pressure"], b["head_pressure"], "{:.0f}")]
    for name, a, c, fmt in rows:
        print(f"    {name:28s}{fmt.format(a):>12s}{fmt.format(c):>12s}")
    print(f"    {'':28s}{'/ ' + format(p['head_pressure_limit'], '.0f'):>12s}"
          f"{'/ ' + format(b['head_pressure_limit'], '.0f'):>12s}")
    print(f"    lattice relative density {p['core_density']:.2f}; leg buckling factor "
          f"{p['buckling_factor']:.0f}; skin panel buckling {p['skin_buckling_mpa']:.0f} MPa")
    print(f"  {cmp['mass_ratio']:.1f}x lighter, {cmp['stiffness_ratio']:.2f}x as stiff in the weakest direction: "
          f"{cmp['specific_stiffness_ratio']:.1f}x the stiffness per gram")
    return cmp


def _backend():
    try:
        from fluidform.ir import wgsl_run
        return "wgsl" if wgsl_run.available() else "numpy"
    except Exception:
        return "numpy"


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--report" in args:
        print_report(compare(backend=_backend()))
    elif "--render" in args:
        path = args[args.index("--render") + 1]
        scene = build_scene(headless=True, res=(1280, 720), show_controls=False, overhang=False)
        scene.save_image(path, samples=256)
        print(f"  wrote {path}")
    else:
        print_report(compare(backend=_backend()))
        build_scene(machined="--printed" not in args, cutaway="--printed" not in args).start()
