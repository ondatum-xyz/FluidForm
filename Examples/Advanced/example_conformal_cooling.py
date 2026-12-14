"""
Advanced: Conformal-Cooled Mould Core Insert
============================================
The core insert of an injection mould for a polypropylene tray (2.5 mm wall),
printed in maraging steel 1.2709 and aged, because its cooling channel can't
be drilled. One Ø4.1 teardrop channel spirals six turns up the core's walls,
round the top fillet and in across the top, 7 mm under the moulding surface
all the way, then drops down the core's axis to the outlet. It replaces a
machined H13 insert with the same block, core and interfaces, cooled the
usual way: two baffles in drilled wells under the top, fed by straight
drillings.

Against that insert, with the same water at the same flow, the moulding
surface runs 3.7x more evenly (hottest minus coolest point under the
plastic), and the cycle is 1.33x shorter, because the cooling time is set by
the hottest spot on the core. `--report` prints the comparison:

                                 printed    machined
    hottest surface (C)             46.6        78.5
    coolest surface (C)             37.0        42.9
    spread, max - min (K)            9.6        35.7
    cooling time (s)                10.4        15.5
    cycle time (s)                  15.4        20.5
    pressure drop (bar)             1.79         --
    mass (kg)                       5.10        4.97

and `--map PATH` draws it: both moulding surfaces side by side on one colour
scale, laid flat (the core's top in the middle, the fillet and walls folded
out round it). The machined core runs hot in a band round its fillet, far
from both baffles; the printed one is even all over.

    * Core insert (steel)  -- the mounting block (its top is the parting
                              plane) with the drafted, rounded core rising
                              out of it: the inside shape of the tray. Solid.
    * Coolant (teal)       -- the water. A G1/8 inlet on +X feeds a gallery
                              and a riser up into the spiral's start, at the
                              foot of the wall; the spiral climbs one pitch a
                              turn and ends on the top, where a connector
                              takes it to the axis and a riser drops it to
                              the outlet gallery and the G1/8 outlet on -X.
    * Fittings & dowels    -- G1/8 hose nipples in the ports, Ø8 locating
                              dowels in the parting plane.
    * Moulded tray         -- the moulding, shown ejected above the core
                              (in the viewer; the render leaves it out).

Why the core is solid
---------------------
The heat goes from the plastic through the skin into the spiral 7 mm below;
the steel inside the spiral carries almost none of it. `compare()` solves the
insert again with that interior (71 cm^3, 11 % of the melt) left hollow, the
limit any lattice there would approach: the hottest surface and the cycle
come out the same to 0.1. So a lattice core could save at most 11 % of the
print (5.9 of 53 h), and buys nothing in cooling. It would cost powder drains
in the back face, a closed core to clear of powder and check, and a skin that
leans on a lattice against the cavity pressure. Solid steel is the better
part.

Interfaces (rounded: check the standard before cutting metal)
-------------------------------------------------------------
    coolant ports  G1/8 (ISO 228-1, BSPP): printed Ø8.0 teardrop, drilled
                   Ø8.8 and tapped, spot face Ø15 for the sealing washer. A
                   parallel thread seals on the washer face, so the teardrop
                   crown left above the thread does no harm.
    mounting       4x M8 tapped from the back face, 16 deep: printed Ø6.0,
                   drilled Ø6.8 (tap drill), 90 deg cone ends.
    dowels         2x Ø8 H7 in the parting plane, printed Ø7.6 and reamed.
    ejector pins   4x Ø3 H7 through the block under the tray's flange,
                   printed Ø2.6 and reamed.
    `machined=False` gives the part as printed (the STL to print);
    `machined=True` (the default) the finished insert the fittings sit in.

Printing (LPBF, block on the plate, core up, no supports)
---------------------------------------------------------
Outside: vertical block walls, a drafted core and an upward-facing top and
parting plane. Inside: every bore that runs flatter than 45 deg has a teardrop
crown pointing up. The spiral's is 50 deg and drawn in true (w, y) offsets
from its path, so it points straight up round the fillet too; the extra 5 deg
cover the tilt its climb gives the real ceiling. The risers and holes are
vertical with 45 deg cone ends. Every void opens to a face, so the powder
drains.

Numbers and assumptions (`compare()`)
-------------------------------------
    moulding   PP, wall s = 2.5 mm, melt 230 C, ejected at 100 C (wall centre),
               k = 0.17 W/m K, rho = 900 kg/m^3, c = 2.1 kJ/kg K, 50 %
               crystalline (207 J/g at 100 %): 376 kJ/kg to remove. The core
               takes half, spread over the contact area; 5 s for injection,
               opening and ejection on top of the cooling time.
    cooling    the standard cooling-time formula for a plate cooled on both
    time       sides, t = s^2 / (pi^2 a) ln[(4/pi)(T_melt - T_w)/(T_eject - T_w)],
               with T_w the HOTTEST point of the core under the plastic, and
               the cycle-average heat flux iterated with it.
    conduction steady, cycle-averaged, 3D finite differences (1 mm cells) on
               the real geometry: the insert's NumPy SDF, voxelised. Steel k:
               printed and aged 1.2709 20 W/m K (EOS MS1 data); H13 25 W/m K.
               Untouched faces are adiabatic.
    coolant    water at 30 C, 4 L/min through each insert. Convection from
               Dittus-Boelter, Nu = 0.023 Re^0.8 Pr^0.4, on each bore's
               hydraulic diameter (teardrop 4.1 mm; drilled Ø8; baffled Ø12
               wells, 6.2 mm per half). No credit for the spiral's Dean
               vortices. Pressure drop: Churchill friction (as-printed
               roughness 40 um) plus 3-K fittings at the risers.
    channel    centre 7 mm under the surface, Ø4.1 with a 3.2 mm crown, pitch
               7.35 mm (2.1 mm of steel from a crown to the next loop), 6
               turns, 1.08 m. The crown leaves 3.8 mm of steel under the
               plastic on the top: a plate of span 4.1 mm under 60 MPa cavity
               pressure bends to 0.5 p (L/t)^2 = 35 MPa, nothing against aged
               maraging steel's ~1900 MPa yield.
    print time 12 cm^3/h melted (1.2709 at 40 um, one laser, EOS M 290 class).

Run:
    python Examples/Advanced/example_conformal_cooling.py              # viewer (quarter cut away)
    python Examples/Advanced/example_conformal_cooling.py --report [--map map.png]   # the comparison
    python Examples/Advanced/example_conformal_cooling.py --render out.png [--quick] [--samples N]
    python Examples/Advanced/example_conformal_cooling.py --stl insert.stl   # as printed
"""

import math
import sys
from dataclasses import dataclass, replace


import numpy as np

from fluidform import BuildVolume, Camera, CustomSDF, Material, Scene


# ═══════════════════════════════════════════════════════════════════════════
#  Materials
# ═══════════════════════════════════════════════════════════════════════════

def _mat(color, alpha=1.0, metallic=0.0, roughness=0.5, ior=1.45) -> Material:
    return Material(color=tuple(color), alpha=alpha, metallic=metallic,
                    roughness=roughness, ior=ior)


TOOL_STEEL = dict(color=(0.66, 0.67, 0.70), metallic=1.0, roughness=0.28)
# The render's steel: smoky and nearly clear, so the channel shows through it.
# Low IORs so neither scrambles the channel walls seen through them.
SMOKED_STEEL = dict(color=(0.62, 0.66, 0.72), alpha=0.22, metallic=0.2, roughness=0.05, ior=1.12)
COOLANT = dict(color=(0.05, 0.80, 0.72), alpha=0.7, roughness=0.02, ior=1.15)
BRASS = dict(color=(0.86, 0.66, 0.32), metallic=1.0, roughness=0.25)
POLYPROPYLENE = dict(color=(0.95, 0.42, 0.10), roughness=0.45)

_BODY, _COOLANT, _HARDWARE, _MOULDING = range(4)

OVERHANG = 45.0        # deg from horizontal: the steepest overhang that prints unsupported
MIN_WEB = 2.0          # mm of steel between the water and any other void
SQ2 = math.sqrt(2.0)
BIG = 1e4
SPIRAL_CAP = 1.5       # mm: the spiral's field is exact up to here, a bound beyond
# The spiral's crown is steeper than 45 deg: its section is drawn in the
# vertical (w, y) plane, but the loop climbs and its plan angle drifts against
# the plan normal, which tilts the real ceiling by up to a few degrees.
CROWN_DEG = 50.0
CROWN_S, CROWN_C = math.sin(math.radians(CROWN_DEG)), math.cos(math.radians(CROWN_DEG))
KC = 1.0 / CROWN_C     # crown height over bore radius (sqrt 2 at 45 deg)


# ═══════════════════════════════════════════════════════════════════════════
#  Design: every derived dimension, computed once in Python
# ═══════════════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class InsertSpec:
    # Core plan (a stadium at the parting plane) and profile.
    a: float; b: float; rc: float          # plan half-sizes (x, z) and corner radius
    H: float; Ht: float                    # parting-plane y and core-top y
    sin_t: float; cos_t: float             # wall draft
    Rf: float                              # top fillet radius
    wc: float; yc: float                   # fillet centre in the (w, y) profile plane
    L1: float                              # wall length, parting plane -> fillet
    # Channel.
    d: float; r: float; pitch: float
    rho_c: float                           # fillet radius of the channel's own path
    s_top: float                           # channel arc length where it reaches the top
    s0: float; turns: int; s_end: float    # spiral start, number of turns, end
    x_in: float; y_in: float               # spiral start (top of the inlet riser), on +X
    x_out: float; y_out: float             # spiral end, on the top on +X; the connector runs to the axis
    y_gal_in: float; y_gal_out: float      # gallery heights (inlet +X, outlet -X)
    # Block and features.
    A: float; Bz: float; block_r: float
    bolt_x: float; bolt_z: float; m8_r: float; m8_depth: float
    eject_x: float; eject_z: float; eject_r: float
    dowel_z: float; dowel_r: float; dowel_hole_r: float; dowel_depth: float; dowel_proud: float
    port_r: float; port_depth: float; tap_r: float; spot_r: float; spot_depth: float
    # Moulding.
    t: float; lip: float; lift: float
    fillet_k: float
    cutaway: bool
    machined: bool


def design_insert(core_half_x=44.0, core_half_z=30.0, core_height=36.0, draft_deg=3.0,
                  top_fillet=12.0, channel_depth=7.0, channel_r=2.05, pitch=7.35,
                  part_wall=2.5, eject_lift=55.0, cutaway=True, machined=True) -> InsertSpec:
    H = 34.0                                   # block height = parting plane
    Ht = H + core_height
    th = math.radians(draft_deg)
    sin_t, cos_t = math.sin(th), math.cos(th)
    Rf, d, r = top_fillet, channel_depth, channel_r
    if Rf - d < 1.5 * r:
        raise ValueError("top_fillet must exceed channel_depth by 1.5 channel radii, "
                         "or the channel can't follow the fillet")
    if Rf - d - KC * r < SPIRAL_CAP + 0.2:
        raise ValueError("the channel's crown comes too close to the top fillet's centre")
    if pitch < r + KC * r + MIN_WEB:
        raise ValueError(f"pitch must leave {MIN_WEB} mm of steel between a crown and the next loop")
    rc = core_half_z                           # a stadium: its inner offsets stay smooth

    # Profile plane: w = plan distance outside the core outline (exact stadium
    # SDF), y = height. The wall is the line w cos + (y - H) sin = 0; the
    # fillet centre sits Rf inside both it and the top.
    yc = Ht - Rf
    wc = (-Rf - (yc - H) * sin_t) / cos_t
    t1w, t1y = wc + Rf * cos_t, yc + Rf * sin_t           # wall/fillet tangent point
    L1 = -t1w * sin_t + (t1y - H) * cos_t                 # along the wall from (0, H)
    rho_c = Rf - d
    s_top = L1 + rho_c * (math.pi / 2.0 - th)

    # Spiral: starts low on the wall and ends on the top where the next loop
    # in would bend tighter than 1.5 bores (a loop of plan radius 3r).
    s0 = -2.0                                  # starts in the block, under the foot of the wall
    w_min = -(core_half_z - 3.0 * r)
    turns = int((s_top + (wc - w_min) - s0) // pitch)
    s_end = s0 + turns * pitch
    if s_end < s_top:
        raise ValueError("channel never reaches the top; reduce pitch")
    w_in = -s0 * sin_t - d * cos_t
    y_in = H + s0 * cos_t - d * sin_t
    w_out = wc - (s_end - s_top)

    A, Bz = core_half_x + 26.0, core_half_z + 24.0
    return InsertSpec(
        a=core_half_x, b=core_half_z, rc=rc, H=H, Ht=Ht,
        sin_t=sin_t, cos_t=cos_t, Rf=Rf, wc=wc, yc=yc, L1=L1,
        d=d, r=r, pitch=pitch, rho_c=rho_c, s_top=s_top, s0=s0, turns=turns, s_end=s_end,
        x_in=core_half_x + w_in, y_in=y_in, x_out=core_half_x + w_out, y_out=Ht - d,
        y_gal_in=16.0, y_gal_out=8.0,
        A=A, Bz=Bz, block_r=6.0,
        # M8 tapped from the back: printed Ø6.0, tap drill Ø6.8.
        bolt_x=A - 10.0, bolt_z=Bz - 10.0, m8_r=3.4 if machined else 3.0, m8_depth=16.0,
        # Ejector pins push the moulding's flange, on the core's long sides: Ø3 H7, printed Ø2.6.
        eject_x=0.4 * (core_half_x - rc) + 8.0, eject_z=core_half_z + 3.5,
        eject_r=1.5 if machined else 1.3,
        # Ø8 H7 dowel holes, printed Ø7.6.
        dowel_z=Bz - 10.0, dowel_r=4.0, dowel_hole_r=4.0 if machined else 3.8,
        dowel_depth=12.0, dowel_proud=8.0,
        # G1/8: printed Ø8.0 teardrop; tap drill Ø8.8, spot face Ø15.
        port_r=4.0, port_depth=12.0, tap_r=4.4, spot_r=7.5, spot_depth=0.5,
        t=part_wall, lip=7.0, lift=eject_lift,
        fillet_k=3.0,
        cutaway=cutaway, machined=machined,
    )


# ═══════════════════════════════════════════════════════════════════════════
#  The formula: WGSL (the renderer) and NumPy (everything else), step for step
# ═══════════════════════════════════════════════════════════════════════════

_WGSL_BLOCKS = """
fn PFX_smin(a: f32, c: f32, kk: f32) -> f32 {
    let h = max(kk - abs(a - c), 0.0) / kk;
    return min(a, c) - h * h * h * kk / 6.0;
}
// Exact 2D SDF of a rounded rectangle (inside and out).
fn PFX_round_rect(x: f32, z: f32, hx: f32, hz: f32, rad: f32) -> f32 {
    let q = vec2<f32>(abs(x) - hx + rad, abs(z) - hz + rad);
    return length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0) - rad;
}
// Capped cylinder from radial distance and axial coordinate.
fn PFX_cyl(radial: f32, axial: f32, lo: f32, hi: f32) -> f32 {
    let da = abs(axial - 0.5 * (lo + hi)) - 0.5 * (hi - lo);
    return min(max(radial, da), 0.0) + length(vec2<f32>(max(radial, 0.0), max(da, 0.0)));
}
// A shape's 2D field `a` extruded and capped `b` past its end face.
fn PFX_capped(a: f32, b: f32) -> f32 {
    return min(max(a, b), 0.0) + length(vec2<f32>(max(a, 0.0), max(b, 0.0)));
}
// 2D regular hexagon SDF, flats facing +-v.
fn PFX_hex(u: f32, v: f32, apothem: f32) -> f32 {
    let kx = -0.8660254;
    let ky = 0.5;
    let kz = 0.57735;
    var c = abs(vec2<f32>(u, v));
    c = c - 2.0 * min(kx * c.x + ky * c.y, 0.0) * vec2<f32>(kx, ky);
    let e = clamp(c.x, -kz * apothem, kz * apothem);
    return length(c - vec2<f32>(e, apothem)) * sign(c.y - apothem);
}
// Exact 2D teardrop: a circle of radius rad and its two tangents at angle b to the horizontal (sb = sin b,
// cb = cos b) up to the apex (0, rad / cb); u is up.
fn PFX_tdb(u: f32, v: f32, rad: f32, sb: f32, cb: f32) -> f32 {
    let x = abs(v);
    let tx = rad * sb;
    let tu = rad * cb;
    let t = clamp((tx - x) * cb + (u - tu) * sb, 0.0, rad * sb / cb);
    let d_seg = length(vec2<f32>(x - (tx - t * cb), u - (tu + t * sb)));
    let rr = length(vec2<f32>(x, u));
    let d_arc = select(length(vec2<f32>(x - tx, u - tu)), abs(rr - rad), u * sb <= x * cb);
    let inside = (rr < rad) || ((u * sb >= x * cb) && (x * sb + u * cb <= rad));
    let dd = min(d_seg, d_arc);
    return select(dd, -dd, inside);
}
// The 45 deg teardrop: a horizontal bore prints without support.
fn PFX_td(u: f32, v: f32, rad: f32) -> f32 {
    return PFX_tdb(u, v, rad, 0.70710678, 0.70710678);
}
// A teardrop bore along the segment a -> c (crown up; a teardrop of revolution at the ends).
fn PFX_tds(p: vec3<f32>, a: vec3<f32>, c: vec3<f32>, rad: f32) -> f32 {
    let pa = p - a;
    let ca = c - a;
    let h = clamp(dot(pa, ca) / dot(ca, ca), 0.0, 1.0);
    let q = pa - ca * h;
    return PFX_td(q.y, length(vec2<f32>(q.x, q.z)), rad);
}
// (n, s, sin a, cos a) in the profile plane: depth below the core surface, arc length along the channel's
// path, and the direction a of the surface normal (the up vector in the channel's section).
fn PFX_profile(w: f32, y: f32) -> vec4<f32> {
    let along = -w * PFX_sin_t + (y - PFX_H) * PFX_cos_t;
    let h_wall = w * PFX_cos_t + (y - PFX_H) * PFX_sin_t;
    let h_top = y - PFX_Ht;
    var n = 0.0;
    var s = 0.0;
    var ang = PFX_theta;
    if (along <= PFX_L1) {
        n = max(h_wall, h_top);
        s = along;
    } else if (w <= PFX_wc) {
        n = max(h_wall, h_top);
        s = PFX_s_top + (PFX_wc - w);
        ang = 0.5 * PFX_PI;
    } else {
        let dw = w - PFX_wc;
        let dy = y - PFX_yc;
        n = sqrt(dw * dw + dy * dy) - PFX_Rf;
        ang = clamp(atan2(dy, dw), PFX_theta, 0.5 * PFX_PI);
        s = PFX_L1 + PFX_rho_c * (ang - PFX_theta);
    }
    return vec4<f32>(n, s, sin(ang), cos(ang));
}
// The channel's path in the profile plane: the point (w, y) at arc length s, depth d under the surface.
fn PFX_path(s: f32) -> vec2<f32> {
    if (s <= PFX_L1) {
        return vec2<f32>(-s * PFX_sin_t - PFX_d * PFX_cos_t, PFX_H + s * PFX_cos_t - PFX_d * PFX_sin_t);
    }
    if (s >= PFX_s_top) {
        return vec2<f32>(PFX_wc - (s - PFX_s_top), PFX_Ht - PFX_d);
    }
    let phi = PFX_theta + (s - PFX_L1) / PFX_rho_c;
    return vec2<f32>(PFX_wc + PFX_rho_c * cos(phi), PFX_yc + PFX_rho_c * sin(phi));
}
// The channel's section at arc length sc: a teardrop in the (w, y) plane, crown up.
fn PFX_sect(w: f32, y: f32, sc: f32, rad: f32) -> f32 {
    let c = PFX_path(sc);
    return PFX_tdb(y - c.y, w - c.x, rad, PFX_CROWN_S, PFX_CROWN_C);
}
// The conformal spiral: loop k sits where s = s0 + pitch * (k + angle / 2 pi); its two ends are capped on the seam.
fn PFX_spiral(p: vec3<f32>, w: f32, pr: vec4<f32>, rad: f32) -> f32 {
    let frac = (atan2(p.z, -p.x) + PFX_PI) * PFX_inv_2pi;
    let f = pr.y - PFX_s0 - PFX_pitch * frac;
    let ka = floor(f / PFX_pitch);
    let nd = pr.x + PFX_d;
    var best = 1e4;
    for (var j = 0; j < 2; j = j + 1) {
        let kc = clamp(ka + f32(j), 0.0, PFX_turns - 1.0);
        var dd = PFX_sect(w, p.y, pr.y - (f - kc * PFX_pitch), rad);
        if (kc == 0.0 && p.x > 0.0 && p.z < 0.0) { dd = max(dd, p.z); }
        if (kc == PFX_turns - 1.0 && p.x > 0.0 && p.z > 0.0) { dd = max(dd, -p.z); }
        best = min(best, dd);
    }
    if (p.x > 0.0 && p.z >= 0.0) {
        best = min(best, PFX_capped(PFX_sect(w, p.y, PFX_s0, rad), p.z));
    }
    if (p.x > 0.0 && p.z <= 0.0) {
        best = min(best, PFX_capped(PFX_sect(w, p.y, PFX_s_end, rad), -p.z));
    }
    return max(min(best, PFX_SPIRAL_CAP), abs(nd) - rad * PFX_KC);
}
// The whole circuit (spiral, risers, connector, galleries) at bore radius `rad`; galleries out to |x| = gal_end.
fn PFX_circuit(p: vec3<f32>, pr: vec4<f32>, rad: f32, gal_end: f32) -> f32 {
    var d = PFX_spiral(p, PFX_round_rect(p.x, p.z, PFX_a, PFX_b, PFX_rc), pr, rad);
    d = min(d, PFX_tds(p, vec3<f32>(PFX_x_in, PFX_y_gal_in, 0.0), vec3<f32>(PFX_x_in, PFX_y_in, 0.0), rad));
    d = min(d, PFX_tds(p, vec3<f32>(PFX_x_in, PFX_y_gal_in, 0.0), vec3<f32>(gal_end, PFX_y_gal_in, 0.0), rad));
    d = min(d, PFX_tds(p, vec3<f32>(PFX_x_out, PFX_y_out, 0.0), vec3<f32>(0.0, PFX_y_out, 0.0), rad));
    d = min(d, PFX_tds(p, vec3<f32>(0.0, PFX_y_gal_out, 0.0), vec3<f32>(0.0, PFX_y_out, 0.0), rad));
    d = min(d, PFX_tds(p, vec3<f32>(0.0, PFX_y_gal_out, 0.0), vec3<f32>(-gal_end, PFX_y_gal_out, 0.0), rad));
    return d;
}
// Port i (0 inlet on +X, 1 outlet on -X): (axial distance out of the face, radial distance, height off the axis).
fn PFX_port(p: vec3<f32>, i: f32) -> vec3<f32> {
    let sgn = 1.0 - 2.0 * i;
    let yg = PFX_y_gal_in * (1.0 - i) + PFX_y_gal_out * i;
    return vec3<f32>(sgn * p.x - PFX_A, length(vec2<f32>(p.y - yg, p.z)), p.y - yg);
}
// The port's hole in the steel: the printed teardrop, plus (machined) the tap drill and the spot face.
fn PFX_port_hole(p: vec3<f32>, i: f32) -> f32 {
    let f = PFX_port(p, i);
    var d = PFX_td(f.z, p.z, PFX_port_r);
    d = max(d, -f.x - PFX_port_depth);
    if (PFX_machined > 0.5) {
        d = min(d, PFX_cyl(f.y - PFX_tap_r, f.x, -PFX_port_depth, 1.0));
        d = min(d, PFX_cyl(f.y - PFX_spot_r, f.x, -PFX_spot_depth, 1.0));
    }
    return d;
}
// G1/8 hose nipple: shank in the tapped port, 14 AF hex, barbed tail, drilled through.
fn PFX_fitting(p: vec3<f32>, i: f32) -> f32 {
    let f = PFX_port(p, i);
    let u = f.x;
    let rad = f.y;
    let shank = PFX_cyl(rad - (PFX_tap_r - 0.05), u, 1.0 - PFX_port_depth, 0.5);
    let nut = max(PFX_hex(f.z, p.z, 7.0), abs(u - 3.5) - 3.5);
    let tail = PFX_cyl(rad - 3.6, u, 6.0, 22.0);
    let barb = max((rad - (4.9 - 0.3 * (u - 11.0))) * 0.958, abs(u - 13.0) - 2.0);
    let barb2 = max((rad - (4.9 - 0.3 * (u - 16.0))) * 0.958, abs(u - 18.0) - 2.0);
    let solid = min(min(shank, nut), min(tail, min(barb, barb2)));
    return max(solid, -PFX_cyl(rad - 2.2, u, -PFX_port_depth - 1.0, 23.0));
}
"""

_WGSL_PART = {
    _MOULDING: """
    let q = p - vec3<f32>(0.0, PFX_lift, 0.0);
    let w = PFX_round_rect(q.x, q.z, PFX_a, PFX_b, PFX_rc);
    let pr = PFX_profile(w, q.y);
    let surf = PFX_smin(q.y - PFX_H, max(pr.x, PFX_H - 4.0 - q.y), PFX_fillet_k);
    var d = max(abs(surf - 0.5 * PFX_t) - 0.5 * PFX_t, w - PFX_lip);""",
    _HARDWARE: """
    var d = min(PFX_fitting(p, 0.0), PFX_fitting(p, 1.0));
    let rad = length(vec2<f32>(p.x, abs(p.z) - PFX_dowel_z));
    let top = PFX_H + PFX_dowel_proud;
    var dowel = PFX_cyl(rad - (PFX_dowel_r - 0.05), p.y, PFX_H - PFX_dowel_depth, top);
    dowel = max(dowel, (rad + p.y - top - PFX_dowel_r + 1.0) * 0.70710678);
    d = min(d, dowel);""",
    _COOLANT: """
    var d = PFX_circuit(p, pr, PFX_r, PFX_A - PFX_port_depth) + 0.35;
    for (var i = 0; i < 2; i = i + 1) {
        let f = PFX_port(p, f32(i));
        d = min(d, PFX_cyl(f.y - 1.9, f.x, -PFX_port_depth - 0.5, 22.5));
    }""",
    _BODY: """
    let block = max(PFX_round_rect(p.x, p.z, PFX_A, PFX_Bz, PFX_block_r), abs(p.y - 0.5 * PFX_H) - 0.5 * PFX_H);
    let core = max(pr.x, PFX_H - 4.0 - p.y);
    var d = PFX_smin(block, core, PFX_fillet_k);
    var voids = PFX_circuit(p, pr, PFX_r, PFX_A + 1.0);
    voids = min(voids, min(PFX_port_hole(p, 0.0), PFX_port_hole(p, 1.0)));
    let ax = abs(p.x);
    let az = abs(p.z);
    let r_bolt = length(vec2<f32>(ax - PFX_bolt_x, az - PFX_bolt_z));
    let bolt = max(max(r_bolt - PFX_m8_r, (p.y + r_bolt - PFX_m8_depth - PFX_m8_r) * 0.70710678), -p.y - 1.0);
    let eject = length(vec2<f32>(ax - PFX_eject_x, az - PFX_eject_z)) - PFX_eject_r;
    let dowel = PFX_cyl(length(vec2<f32>(p.x, az - PFX_dowel_z)) - PFX_dowel_hole_r, p.y, PFX_H - PFX_dowel_depth, PFX_H + 1.0);
    voids = min(voids, min(min(bolt, eject), dowel));
    d = max(d, -voids);""",
}

# The body and the coolant both start from the profile coordinates.
_WGSL_CORE = """
    let w = PFX_round_rect(p.x, p.z, PFX_a, PFX_b, PFX_rc);
    let pr = PFX_profile(w, p.y);"""

# The cuts: the viewer's takes the +X/+Z quarter off, the render's the +Z half.
_CUTS = {None: "", "quarter": "min(p.x, p.z)", "half": "p.z"}


def _hyp(u, v):
    return np.sqrt(u * u + v * v)


def _smin(a, b, k):
    h = np.maximum(k - np.abs(a - b), 0.0) / k
    return np.minimum(a, b) - h * h * h * k / 6.0


def _round_rect(x, z, hx, hz, rad):
    """Exact 2D SDF of a rounded rectangle (inside and out)."""
    qx, qz = np.abs(x) - hx + rad, np.abs(z) - hz + rad
    return _hyp(np.maximum(qx, 0.0), np.maximum(qz, 0.0)) + np.minimum(np.maximum(qx, qz), 0.0) - rad


def _cyl(radial, axial, lo, hi):
    """Capped cylinder from radial distance and axial coordinate."""
    da = np.abs(axial - 0.5 * (lo + hi)) - 0.5 * (hi - lo)
    return np.minimum(np.maximum(radial, da), 0.0) + _hyp(np.maximum(radial, 0.0), np.maximum(da, 0.0))


def _capped(a, b):
    """A shape's 2D field `a` extruded, and capped `b` past its end face."""
    return np.minimum(np.maximum(a, b), 0.0) + _hyp(np.maximum(a, 0.0), np.maximum(b, 0.0))


def _hex(u, v, apothem):
    """2D regular hexagon SDF, flats facing +-v."""
    kx, ky, kz = -0.8660254, 0.5, 0.57735
    cx, cy = np.abs(u), np.abs(v)
    m = 2.0 * np.minimum(kx * cx + ky * cy, 0.0)
    cx, cy = cx - m * kx, cy - m * ky
    e = np.clip(cx, -kz * apothem, kz * apothem)
    return _hyp(cx - e, cy - apothem) * np.sign(cy - apothem)


def teardrop(u, v, rad, sb=1.0 / SQ2, cb=1.0 / SQ2):
    """Exact 2D SDF of a teardrop: a circle of radius `rad` and its two
    tangents at angle b to the horizontal (sb = sin b, cb = cos b; 45 deg by
    default) up to the apex (0, rad / cb). `u` is up, `v` across. A bore of
    this section prints without support: no part of its ceiling is flatter
    than b."""
    x = np.abs(v)
    tx, tu = rad * sb, rad * cb
    t = np.clip((tx - x) * cb + (u - tu) * sb, 0.0, rad * sb / cb)
    d_seg = _hyp(x - (tx - t * cb), u - (tu + t * sb))
    rr = _hyp(x, u)
    d_arc = np.where(u * sb <= x * cb, np.abs(rr - rad), _hyp(x - tx, u - tu))
    inside = (rr < rad) | ((u * sb >= x * cb) & (x * sb + u * cb <= rad))
    dd = np.minimum(d_seg, d_arc)
    return np.where(inside, -dd, dd)


def _tds(x, y, z, a, b, rad):
    """A teardrop bore along the segment a -> b (crown up; a teardrop of
    revolution at the ends, so a vertical riser is round with a cone on top)."""
    px, py, pz = x - a[0], y - a[1], z - a[2]
    bx, by, bz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
    h = np.clip((px * bx + py * by + pz * bz) / (bx * bx + by * by + bz * bz), 0.0, 1.0)
    qx, qy, qz = px - bx * h, py - by * h, pz - bz * h
    return teardrop(qy, _hyp(qx, qz), rad)


# ═══════════════════════════════════════════════════════════════════════════
#  The insert's parts
# ═══════════════════════════════════════════════════════════════════════════

class CoreInsertPart(CustomSDF):
    """One part of the insert (body, coolant, hardware or moulding), chosen by
    `part`. Every dimension is a Python float, written into the part's WGSL as
    a constant; only the branch this object needs is in it. `cut` takes a
    piece off for a look inside: "quarter" (+X/+Z), "half" (+Z) or None; by
    default the spec's `cutaway` gives the quarter."""

    # Measured (Tests/test_conformal_cooling.py S11: 1.07 at worst), with a
    # margin. Above 1 because the spiral's loop centre moves with the plan
    # angle (the climb), and the angle's gradient grows towards the axis.
    LIPSCHITZ_BY_PART = {_BODY: 1.2, _COOLANT: 1.2, _HARDWARE: 1.1, _MOULDING: 1.1}

    def __init__(self, part: int, spec: InsertSpec, cut="default", **kwargs):
        super().__init__(**kwargs)
        self.part = part
        self.spec = spec
        self.cut = ("quarter" if spec.cutaway else None) if cut == "default" else cut
        if self.cut not in _CUTS:
            raise ValueError(f"cut must be one of {list(_CUTS)}")
        self.LIPSCHITZ = self.LIPSCHITZ_BY_PART[part]
        for k, v in spec.__dict__.items():
            setattr(self, k, float(v) if not isinstance(v, bool) else (1 if v else 0))
        self.turns_i = int(spec.turns)
        self.inv_2pi = 1.0 / (2.0 * math.pi)
        self.theta = math.atan2(spec.sin_t, spec.cos_t)
        s = spec
        top = s.Ht + 2.0
        if part == _MOULDING:
            self.bounds_min = (-s.a - s.lip - 1.0, s.H + s.lift - 1.0, -s.b - s.lip - 1.0)
            self.bounds_max = (s.a + s.lip + 1.0, s.Ht + s.t + s.lift + 1.0, s.b + s.lip + 1.0)
        elif part == _HARDWARE:
            self.bounds_min = (-s.A - 24.0, 0.0, -s.Bz)
            self.bounds_max = (s.A + 24.0, s.H + s.dowel_proud + 1.0, s.Bz)
        elif part == _BODY:
            self.bounds_min = (-s.A - 1.0, -1.0, -s.Bz - 1.0)
            self.bounds_max = (s.A + 1.0, top, s.Bz + 1.0)
        else:  # the coolant lives inside the block, and reaches the fittings
            ext = s.A + 24.0
            self.bounds_min = (-ext, 0.0, -s.b - 1.0)
            self.bounds_max = (ext, top, s.b + 1.0)
        names = [k for k in spec.__dict__ if not isinstance(getattr(spec, k), bool)] + \
            ["theta", "inv_2pi", "machined"]
        consts = "".join(f"const PFX_{k}: f32 = {float(getattr(self, k))!r};\n" for k in names)
        self.HELPERS = (consts + f"const PFX_PI: f32 = {math.pi!r};\n"
                        + f"const PFX_SPIRAL_CAP: f32 = {SPIRAL_CAP!r};\n"
                        + f"const PFX_CROWN_S: f32 = {CROWN_S!r};\nconst PFX_CROWN_C: f32 = {CROWN_C!r};\n"
                        + f"const PFX_KC: f32 = {KC!r};\n" + _WGSL_BLOCKS)
        core = "" if part in (_MOULDING, _HARDWARE) else _WGSL_CORE
        cut = f"\n    d = max(d, {_CUTS[self.cut]});" if self.cut else ""
        self.WGSL = core + _WGSL_PART[part] + cut + "\n    return d;"

    def sdf_bounds(self):
        return self.bounds_min, self.bounds_max

    # --- the core profile ---------------------------------------------------

    def profile(self, w, y):
        """(n, s, sin a, cos a) for points (w, y) of the profile plane: n is
        the signed distance to the core surface (negative inside); s is arc
        length along the channel's path, the parallel curve `d` inside the
        surface, measured from the parting plane; a is the direction of the
        surface normal there (draft on the wall, 90 deg on the top), which
        tells the channel's section which way is up. Each point is assigned
        to the wall, fillet or top by which piece's normal it lies on."""
        st, ct = self.sin_t, self.cos_t
        along = -w * st + (y - self.H) * ct          # along the wall from (0, H)
        h_wall = w * ct + (y - self.H) * st
        h_top = y - self.Ht
        flat = np.maximum(h_wall, h_top)
        dw, dy = w - self.wc, y - self.yc
        ang = np.clip(np.arctan2(dy, dw), self.theta, 0.5 * math.pi)
        wall, top = along <= self.L1, w <= self.wc
        n = np.where(wall | top, flat, _hyp(dw, dy) - self.Rf)
        s = np.where(wall, along, np.where(top, self.s_top + (self.wc - w),
                                           self.L1 + self.rho_c * (ang - self.theta)))
        ang = np.where(wall, self.theta, np.where(top, 0.5 * math.pi, ang))
        return n, s, np.sin(ang), np.cos(ang)

    def path(self, s):
        """The channel's path in the profile plane: (w, y) at arc length s,
        depth d under the surface."""
        phi = self.theta + (s - self.L1) / self.rho_c
        cw = np.where(s <= self.L1, -s * self.sin_t - self.d * self.cos_t,
                      np.where(s >= self.s_top, self.wc - (s - self.s_top), self.wc + self.rho_c * np.cos(phi)))
        cy = np.where(s <= self.L1, self.H + s * self.cos_t - self.d * self.sin_t,
                      np.where(s >= self.s_top, self.Ht - self.d, self.yc + self.rho_c * np.sin(phi)))
        return cw, cy

    def _sect(self, w, y, sc, rad):
        """The channel's section at arc length sc: a teardrop in the (w, y)
        plane, crown straight up (also round the fillet)."""
        cw, cy = self.path(sc)
        return teardrop(y - cy, w - cw, rad, CROWN_S, CROWN_C)

    def spiral(self, x, y, z, w, pr, rad):
        """The conformal channel. Loop k is the tube round n = -d where
        s = s0 + pitch (k + angle / 2 pi): each turn climbs one pitch along the
        profile. A point is measured to the loops either side of it in s. The
        angle's seam is the +X axis, where the spiral starts (z < 0 side) and
        ends (z > 0 side): there each end is cut square on the seam, and the
        far side of the seam sees the end face (an extrusion capped by z), so
        the field stays continuous across it."""
        n, s, sa, ca = pr
        frac = (np.arctan2(z, -x) + math.pi) * self.inv_2pi
        f = s - self.s0 - self.pitch * frac
        ka = np.floor(f / self.pitch)
        nd = n + self.d
        last = self.turns_i - 1.0
        best = np.full(np.shape(f), BIG)
        for j in (0.0, 1.0):
            kc = np.clip(ka + j, 0.0, last)
            dd = self._sect(w, y, s - (f - kc * self.pitch), rad)
            dd = np.where((kc == 0.0) & (x > 0.0) & (z < 0.0), np.maximum(dd, z), dd)
            dd = np.where((kc == last) & (x > 0.0) & (z > 0.0), np.maximum(dd, -z), dd)
            best = np.minimum(best, dd)
        cap_s = _capped(self._sect(w, y, self.s0, rad), z)
        cap_e = _capped(self._sect(w, y, self.s_end, rad), -z)
        best = np.where((x > 0.0) & (z >= 0.0), np.minimum(best, cap_s), best)
        best = np.where((x > 0.0) & (z <= 0.0), np.minimum(best, cap_e), best)
        # Deeper than the fillet's centre the wall's and the top's s meet with a
        # jump; the channel is at least Rf - d - KC r away there. Clamp the
        # field below that and take the continuous bound |n + d| - KC r instead.
        return np.maximum(np.minimum(best, SPIRAL_CAP), np.abs(nd) - rad * KC)

    def segments(self, gal_end):
        """The circuit's straight bores, (a, b) pairs: inlet riser and gallery,
        connector to the axis, outlet riser and gallery."""
        s = self
        return (((s.x_in, s.y_gal_in, 0.0), (s.x_in, s.y_in, 0.0)),
                ((s.x_in, s.y_gal_in, 0.0), (gal_end, s.y_gal_in, 0.0)),
                ((s.x_out, s.y_out, 0.0), (0.0, s.y_out, 0.0)),
                ((0.0, s.y_gal_out, 0.0), (0.0, s.y_out, 0.0)),
                ((0.0, s.y_gal_out, 0.0), (-gal_end, s.y_gal_out, 0.0)))

    def circuit(self, x, y, z, pr, rad, gal_end):
        """The whole circuit at bore radius `rad`; the galleries run out to |x| = gal_end."""
        d = self.spiral(x, y, z, _round_rect(x, z, self.a, self.b, self.rc), pr, rad)
        for a, b in self.segments(gal_end):
            d = np.minimum(d, _tds(x, y, z, a, b, rad))
        return d

    def _port_frame(self, x, y, z, i):
        """Port i (0 = inlet on +X, 1 = outlet on -X): (axial distance out of
        the face, radial distance from the gallery axis, height off it)."""
        sgn = 1.0 - 2.0 * i
        yg = self.y_gal_in * (1 - i) + self.y_gal_out * i
        return sgn * x - self.A, _hyp(y - yg, z), y - yg

    def port_hole(self, x, y, z, i):
        """The port's hole in the steel: the printed teardrop and, machined,
        the G1/8 tap drill and the washer's spot face."""
        u, rad, v = self._port_frame(x, y, z, i)
        d = np.maximum(teardrop(v, z, self.port_r), -u - self.port_depth)
        if self.machined:
            d = np.minimum(d, _cyl(rad - self.tap_r, u, -self.port_depth, 1.0))
            d = np.minimum(d, _cyl(rad - self.spot_r, u, -self.spot_depth, 1.0))
        return d

    def _fitting(self, x, y, z, i):
        """G1/8 hose nipple: shank in the tapped port, 14 AF hex, barbed tail,
        drilled through."""
        u, rad, v = self._port_frame(x, y, z, i)
        shank = _cyl(rad - (self.tap_r - 0.05), u, 1.0 - self.port_depth, 0.5)
        nut = np.maximum(_hex(v, z, 7.0), np.abs(u - 3.5) - 3.5)
        tail = _cyl(rad - 3.6, u, 6.0, 22.0)
        barb = np.maximum((rad - (4.9 - 0.3 * (u - 11.0))) * 0.958, np.abs(u - 13.0) - 2.0)
        barb2 = np.maximum((rad - (4.9 - 0.3 * (u - 16.0))) * 0.958, np.abs(u - 18.0) - 2.0)
        solid = np.minimum(np.minimum(shank, nut), np.minimum(tail, np.minimum(barb, barb2)))
        return np.maximum(solid, -_cyl(rad - 2.2, u, -self.port_depth - 1.0, 23.0))

    def holes(self, x, y, z):
        """Mounting and service holes, folded by symmetry: M8 tapped from the
        back (90 deg cone ends), ejector-pin holes under the moulding's flange,
        dowel holes in the parting plane."""
        ax, az = np.abs(x), np.abs(z)
        r_bolt = _hyp(ax - self.bolt_x, az - self.bolt_z)
        bolt = np.maximum(np.maximum(r_bolt - self.m8_r, (y + r_bolt - self.m8_depth - self.m8_r) / SQ2), -y - 1.0)
        eject = _hyp(ax - self.eject_x, az - self.eject_z) - self.eject_r
        dowel = _cyl(_hyp(x, az - self.dowel_z) - self.dowel_hole_r, y, self.H - self.dowel_depth, self.H + 1.0)
        return np.minimum(np.minimum(bolt, eject), dowel)

    def envelope(self, x, y, z, n):
        """Block and core, root filleted: the insert's outside."""
        block = np.maximum(_round_rect(x, z, self.A, self.Bz, self.block_r), np.abs(y - 0.5 * self.H) - 0.5 * self.H)
        return _smin(block, np.maximum(n, self.H - 4.0 - y), self.fillet_k)

    # --- SDF ------------------------------------------------------------------

    def sdf_numpy(self, p, k):
        x, y, z = p[:, 0], p[:, 1], p[:, 2]
        if self.part == _MOULDING:
            y = y - self.lift
            w = _round_rect(x, z, self.a, self.b, self.rc)
            n = self.profile(w, y)[0]
            # The mould surface (parting plane + core, root filleted),
            # thickened outwards by the wall, trimmed to a flange.
            surf = _smin(y - self.H, np.maximum(n, self.H - 4.0 - y), self.fillet_k)
            d = np.maximum(np.abs(surf - 0.5 * self.t) - 0.5 * self.t, w - self.lip)
        elif self.part == _HARDWARE:
            d = np.minimum(self._fitting(x, y, z, 0), self._fitting(x, y, z, 1))
            # Locating dowels (one each side in z), chamfered top.
            rad = _hyp(x, np.abs(z) - self.dowel_z)
            top = self.H + self.dowel_proud
            dowel = _cyl(rad - (self.dowel_r - 0.05), y, self.H - self.dowel_depth, top)
            dowel = np.maximum(dowel, (rad + y - top - self.dowel_r + 1.0) / SQ2)
            d = np.minimum(d, dowel)
        else:
            w = _round_rect(x, z, self.a, self.b, self.rc)
            pr = self.profile(w, y)
            if self.part == _COOLANT:
                d = self.circuit(x, y, z, pr, self.r, self.A - self.port_depth) + 0.35
                for i in range(2):
                    u, rad, _ = self._port_frame(x, y, z, i)
                    d = np.minimum(d, _cyl(rad - 1.9, u, -self.port_depth - 0.5, 22.5))
            else:  # body
                d = self.envelope(x, y, z, pr[0])
                voids = self.circuit(x, y, z, pr, self.r, self.A + 1.0)
                voids = np.minimum(voids, np.minimum(self.port_hole(x, y, z, 0), self.port_hole(x, y, z, 1)))
                voids = np.minimum(voids, self.holes(x, y, z))
                d = np.maximum(d, -voids)
        if self.cut == "quarter":
            d = np.maximum(d, np.minimum(x, z))     # remove the +X/+Z quarter
        elif self.cut == "half":
            d = np.maximum(d, z)                    # remove the +Z half
        return d


# ═══════════════════════════════════════════════════════════════════════════
#  Builders
# ═══════════════════════════════════════════════════════════════════════════

def build_insert(cut="default", **params):
    """Build the insert's four parts: body, coolant, fittings and moulding.
    `cut` goes to every part (see CoreInsertPart); keyword arguments go to
    design_insert(). Returns (objects, spec)."""
    spec = design_insert(**params)
    parts = [
        (_BODY, "Core insert", TOOL_STEEL, "Maraging steel 1.2709 (printed, aged)"),
        (_COOLANT, "Coolant", COOLANT, "Conformal cooling circuit"),
        (_HARDWARE, "Fittings & dowels", BRASS, "G1/8 hose nipples, Ø8 dowels"),
        (_MOULDING, "Moulded tray", POLYPROPYLENE, "Moulding (ejected)"),
    ]
    objects = []
    for part, name, mat, role in parts:
        obj = CoreInsertPart(part, spec, cut=cut, name=name, info={"role": role})
        obj.material = _mat(**mat)
        objects.append(obj)
    # Neither the water, the fittings nor the moulding is printed with the insert.
    objects[1].printed = objects[2].printed = objects[3].printed = False
    return objects, spec


def render_objects(**params):
    """The render's parts: body, coolant and fittings, all cut on the core's
    axis (the +Z half off), the steel smoky and nearly clear. The cut opens
    the axial return, the connector, the inlet riser and both galleries on
    the section; the back half of the spiral shows through the steel, loop
    by loop up the wall, round the fillet and in across the top. The tray
    stays out of the picture: the temperature map (`--map`) tells its story."""
    objects, spec = build_insert(cut="half", **params)
    objects = objects[:3]
    objects[0].material = _mat(**SMOKED_STEEL)
    return objects, spec


def render(path, quick=False, samples=None, **params):
    """A headless path-traced picture of the cooling channel: the insert cut
    on its axis, the teal water inside the smoky steel, on a dark backdrop."""
    res, spp = ((800, 500), 24) if quick else ((1600, 1000), 256)
    objects, s = render_objects(**params)
    camera = Camera(pos=(0.55 * s.A, 2.0 * s.Ht, 2.2 * s.Bz), target=(0.0, 0.5 * s.Ht, -0.25 * s.b))
    scene = Scene(name="Conformal-Cooled Core Insert", res=res, camera=camera, objects=objects, headless=True,
                  build_volume=None, background_color=(0.02, 0.02, 0.03), use_gradient=False)
    scene.show_bbox = False
    scene.show_floor = False
    scene.set_skylight(color=(0.8, 0.85, 0.9), intensity=0.35)
    scene.set_sun_lighting(direction=(0.4, 0.8, 0.6), color=(1.0, 0.97, 0.92), intensity=3.0)
    scene.render_mode = "full"            # glass, metal and bounced light (the window opens in "low")
    scene.save_image(path, samples=samples or spp, bounces=6)
    print(f"  wrote {path}")
    return scene


def build_scene(headless=False, res=(1280, 720), show_controls=True, **params) -> Scene:
    """The insert in a scene, three-quarter view into the cutaway."""
    objects, s = build_insert(**params)
    top = s.Ht + s.t + s.lift
    build_volume = BuildVolume(center=[0.0, top * 0.5 + 2.0, 0.0],
                               size=[2.0 * s.A + 56.0, top + 6.0, 2.0 * s.Bz + 12.0])
    camera = Camera(pos=(2.6 * s.A, 1.25 * top, 3.6 * s.Bz), target=(0.0, 0.5 * top, 0.0))
    print(f"[Conformal cooling] {s.turns}-turn channel, Ø{2 * s.r:.1f} mm teardrop bore, "
          f"{s.d:.1f} mm under the surface, pitch {s.pitch:.1f} mm")
    return Scene(name="Conformal-Cooled Core Insert", res=res, camera=camera,
                 build_volume=build_volume, theme="Classic", show_controls=show_controls,
                 objects=objects, headless=headless)


def export_stl(path, step=0.4, **params):
    """Mesh the printed part (as printed, no cutaway) at `step` mm by
    marching cubes and write an STL."""
    import trimesh
    from skimage import measure
    objs, _ = build_insert(cutaway=False, machined=False, **params)
    body = objs[0]
    lo, hi = map(np.asarray, body.sdf_bounds())
    # Two and a half steps of margin: the half step keeps the faces that sit on round coordinates off
    # the sample planes at the default step, where marching cubes would make slivers of them.
    lo, hi = lo - 2.5 * step, hi + 2.5 * step
    shape = np.ceil((hi - lo) / step).astype(int) + 1
    axes = [lo[a] + step * np.arange(shape[a]) for a in range(3)]
    P = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    d = np.concatenate([body.evaluate(P[i:i + 1_000_000])
                        for i in range(0, len(P), 1_000_000)]).astype(np.float32).reshape(shape)
    d[np.abs(d) < 1e-6] = 1e-6       # a sample on a face is 0 on NumPy and +-1e-8 on the GPU: call both outside
    verts, faces, _, _ = measure.marching_cubes(d, 0.0, spacing=(step,) * 3)
    mesh = trimesh.Trimesh(verts + lo, faces[:, ::-1])
    mesh.export(path)
    return mesh


# ═══════════════════════════════════════════════════════════════════════════
#  The baseline: the same insert machined from H13, baffle-cooled
# ═══════════════════════════════════════════════════════════════════════════

WELL_X = 18.0          # two baffle wells on the long axis
WELL_R = 6.0           # Ø12 wells, drilled from the back face
WELL_TOP_GAP = 10.0    # steel left over the end of a well
BLADE = 1.5            # baffle blade thickness, mm
DRILL_R = 4.0          # Ø8 drillings


def drilled_fields(P, spec: InsertSpec):
    """The machined insert, cooled the conventional way: G1/8 in on +X at the
    inlet height, drilled Ø8 to a baffled Ø12 well under the core at +18,
    across at y = 8 to the second well at -18, and out on -X. Same block,
    core, holes and ports as the printed one; solid H13 inside.
    Returns (steel SDF, well-water SDF, drilled-water SDF)."""
    body = CoreInsertPart(_BODY, replace(spec, cutaway=False))
    x, y, z = P[:, 0], P[:, 1], P[:, 2]
    w = _round_rect(x, z, spec.a, spec.b, spec.rc)
    n = body.profile(w, y)[0]
    top = spec.Ht - WELL_TOP_GAP
    wells = np.minimum(_cyl(_hyp(x - WELL_X, z) - WELL_R, y, 4.0, top),
                       _cyl(_hyp(x + WELL_X, z) - WELL_R, y, 4.0, top))
    yi, yo = spec.y_gal_in, spec.y_gal_out
    drill = np.minimum(np.minimum(_cyl(_hyp(y - yi, z) - DRILL_R, x, WELL_X, spec.A + 1.0),
                                  _cyl(_hyp(y - yo, z) - DRILL_R, x, -WELL_X, WELL_X)),
                       _cyl(_hyp(y - yi, z) - DRILL_R, x, -spec.A - 1.0, -WELL_X))
    voids = np.minimum(np.minimum(wells, drill), np.minimum(body.port_hole(x, y, z, 0), body.port_hole(x, y, z, 1)))
    voids = np.minimum(voids, body.holes(x, y, z))
    steel = np.maximum(body.envelope(x, y, z, n), -voids)
    return steel, wells, drill


# ═══════════════════════════════════════════════════════════════════════════
#  The reduced-order thermal model (see "Numbers and assumptions")
# ═══════════════════════════════════════════════════════════════════════════

# Moulding (PP)
S_WALL = 2.5e-3        # m
T_MELT, T_EJECT = 230.0, 100.0
K_PP, RHO_PP, C_PP = 0.17, 900.0, 2100.0
DH_PP = C_PP * (T_MELT - T_EJECT) + 0.5 * 207e3      # J/kg removed
T_AUX = 5.0            # s: injection, opening, ejection, closing
# Steel
K_MARAGING = 20.0      # W/m K, 1.2709 printed and aged (EOS MS1 datasheet)
K_H13 = 25.0           # W/m K, H13 / 1.2344
RHO_MARAGING, RHO_H13 = 8.0, 7.8                     # g/cm^3
C_STEEL = 450.0        # J/kg K, both steels
BUILD_RATE = 12.0      # cm^3/h melted, 1.2709 at 40 um on a single-laser machine (EOS M 290 class)
INNER_WEB = 2.6        # mm: the core's interior starts this far inside the spiral's bore
# Water
T_WATER = 30.0
FLOW_LPM = 4.0
NU_W, K_W, PR_W, RHO_W = 0.80e-6, 0.615, 5.4, 996.0   # at 30 C
ROUGH_PRINTED = 40e-6  # m, as-printed channel wall
ROUGH_DRILLED = 5e-6
STAIR = math.pi / 4.0  # voxel faces overcount a curved wall's area by 4/pi on average
CELL = 1.0             # mm, finite-difference cell


def water_film(d_h, area):
    """(h, Re, v) for the coolant flow in a bore of hydraulic diameter d_h
    and flow area `area` (m, m^2): Dittus-Boelter, Nu = 0.023 Re^0.8 Pr^0.4."""
    v = FLOW_LPM / 60e3 / area
    re = v * d_h / NU_W
    return 0.023 * re ** 0.8 * PR_W ** 0.4 * K_W / d_h, re, v


def churchill(re, rel_rough):
    """Darcy friction factor (Churchill 1977, all regimes)."""
    a = (2.457 * math.log(1.0 / ((7.0 / re) ** 0.9 + 0.27 * rel_rough))) ** 16
    b = (37530.0 / re) ** 16
    return 8.0 * ((8.0 / re) ** 12 + 1.0 / (a + b) ** 1.5) ** (1.0 / 12.0)


def teardrop_section(r):
    """(area, wetted perimeter) of the spiral's teardrop of radius r: an arc
    of 2 (pi - b) and two tangents of length r tan b, b = CROWN_DEG."""
    b = math.radians(CROWN_DEG)
    return (math.pi - b + math.tan(b)) * r * r, (2.0 * (math.pi - b) + 2.0 * math.tan(b)) * r


def spiral_length(spec: InsertSpec, n=4000):
    """Length of the spiral's centreline (plan perimeter of each loop's
    offset of the stadium, plus the climb)."""
    frac = (np.arange(n * spec.turns) + 0.5) / n
    s = spec.s0 + spec.pitch * frac
    # depth-d path: on the wall its plan offset is w = -(s sin + d cos); on the top, wc - (s - s_top).
    w = np.where(s <= spec.L1, -(s * spec.sin_t + spec.d * spec.cos_t),
                 np.where(s >= spec.s_top, spec.wc - (s - spec.s_top), spec.wc + spec.rho_c * np.cos(
                     math.atan2(spec.sin_t, spec.cos_t) + (s - spec.L1) / spec.rho_c)))
    inset = -w
    perim = 4.0 * (spec.a - spec.rc) + 2.0 * math.pi * (spec.rc - inset)
    return float(np.sum(np.hypot(perim / n, spec.pitch / n)))


def hydraulics(spec: InsertSpec):
    """Film coefficients and pressure drop for both inserts at FLOW_LPM."""
    r = spec.r * 1e-3
    a_td, p_td = teardrop_section(r)
    dh_td = 4.0 * a_td / p_td
    h_td, re_td, v_td = water_film(dh_td, a_td)
    L_sp = spiral_length(spec) * 1e-3
    L_straight = (spec.A - spec.x_in + (spec.y_in - spec.y_gal_in) + spec.x_out
                  + (spec.y_out - spec.y_gal_out) + spec.A) * 1e-3
    f_td = churchill(re_td, ROUGH_PRINTED / dh_td)
    q_dyn = 0.5 * RHO_W * v_td ** 2
    # 3-K fittings (Darby): four 90 deg turns at the risers and connector, long radius in effect.
    k_fit = 4 * (800.0 / re_td + 0.14 * (1.0 + 4.0 / (dh_td * 39.37) ** 0.3))
    dp_conf = (f_td * (L_sp + L_straight) / dh_td + k_fit) * q_dyn
    a_drill = math.pi * (DRILL_R * 1e-3) ** 2
    h_drill, re_drill, v_drill = water_film(2 * DRILL_R * 1e-3, a_drill)
    a_half = 0.5 * math.pi * (WELL_R * 1e-3) ** 2 - BLADE * 1e-3 * WELL_R * 1e-3
    p_half = math.pi * WELL_R * 1e-3 + 2 * WELL_R * 1e-3
    dh_well = 4 * a_half / p_half
    h_well, re_well, v_well = water_film(dh_well, a_half)
    return dict(h_conformal=h_td, re_conformal=re_td, v_conformal=v_td, dh_conformal=dh_td,
                spiral_m=L_sp, dp_conformal_bar=dp_conf / 1e5,
                h_drill=h_drill, re_drill=re_drill, h_well=h_well, re_well=re_well, dh_well=dh_well)


def _grid(spec, h):
    lo = np.array([-spec.A, 0.0, -spec.Bz])
    hi = np.array([spec.A, spec.Ht + spec.t + 1.0, spec.Bz])
    n = np.ceil((hi - lo) / h).astype(int)
    axes = [lo[i] + h * (np.arange(n[i]) + 0.5) for i in range(3)]
    P = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    return P, tuple(n)


def _solve(k_cell, h_cell, plastic, a_contact, h):
    """Steady conduction on the voxel grid, per unit surface heat flux.
    k_cell: conductivity (0 = not solid); h_cell: film coefficient of water
    cells (0 = not water); plastic: moulding cells (the heat comes in across
    their faces with solid cells). Returns theta, the surface temperature rise
    above the water per W/m^2, at every solid face touching the plastic."""
    import scipy.sparse as sp
    from scipy.sparse.linalg import cg
    hm = h * 1e-3
    solid = k_cell > 0
    idx = -np.ones(k_cell.shape, np.int64)
    idx[solid] = np.arange(int(solid.sum()))
    N = int(solid.sum())
    rows, cols, vals = [], [], []
    diag = np.zeros(N)
    contact_k = []
    faces = []
    for ax in range(3):
        sl_a = [slice(None)] * 3
        sl_b = [slice(None)] * 3
        sl_a[ax] = slice(0, -1)
        sl_b[ax] = slice(1, None)
        sa, sb = tuple(sl_a), tuple(sl_b)
        for (s1, s2) in ((sa, sb), (sb, sa)):
            k1, k2 = k_cell[s1], k_cell[s2]
            i1 = idx[s1]
            # solid - solid
            m = (k1 > 0) & (k2 > 0)
            if s1 == sa:
                g = 2.0 * k1[m] * k2[m] / (k1[m] + k2[m]) * hm
                a, b = i1[m], idx[s2][m]
                rows += [a, b]
                cols += [b, a]
                vals += [-g, -g]
                np.add.at(diag, a, g)
                np.add.at(diag, b, g)
            # solid - water
            m = (k1 > 0) & (h_cell[s2] > 0)
            g = hm * hm / (0.5 * hm / k1[m] + 1.0 / (STAIR * h_cell[s2][m]))
            np.add.at(diag, i1[m], g)
            # solid - plastic: a contact face
            m = (k1 > 0) & plastic[s2]
            faces.append(i1[m])
            contact_k.append(k1[m])
    faces = np.concatenate(faces)
    contact_k = np.concatenate(contact_k)
    q_face = a_contact / len(faces)                    # W per (W/m^2), each face's share
    rhs = np.zeros(N)
    np.add.at(rhs, faces, q_face)
    diag += 1e-12
    A = sp.coo_matrix((np.concatenate(vals + [diag]), (np.concatenate(rows + [np.arange(N)]),
                                                         np.concatenate(cols + [np.arange(N)]))),
                      shape=(N, N)).tocsr()
    M = sp.diags(1.0 / A.diagonal())
    theta, info = cg(A, rhs, rtol=1e-8, maxiter=20000, M=M)
    if info != 0:
        raise RuntimeError(f"conduction solve did not converge ({info})")
    # Face temperature: the cell's, plus the drop over the half cell to the face.
    _solve.last_cells = np.flatnonzero(solid.ravel())[faces]
    return theta[faces] + (q_face / (hm * hm)) * 0.5 * hm / contact_k


def cooling_time(t_wall):
    """Cooling time (s) of a PP wall s against a mould surface at t_wall."""
    if t_wall >= T_EJECT:
        return math.inf
    a = K_PP / (RHO_PP * C_PP)
    return S_WALL ** 2 / (math.pi ** 2 * a) * math.log(4.0 / math.pi * (T_MELT - t_wall) / (T_EJECT - t_wall))


def cycle(theta_max):
    """Solve cooling time against the hottest surface point: the heat flux is
    the core's half of the moulding's heat per cycle, so a longer cycle runs
    the core cooler. Returns (cooling time, cycle time, q'')."""
    q_cycle = 0.5 * RHO_PP * S_WALL * DH_PP                # J/m^2 per shot into the core
    lo, hi = 0.1, 1e4
    for _ in range(200):
        t = 0.5 * (lo + hi)
        tc = cooling_time(T_WATER + q_cycle / (t + T_AUX) * theta_max)
        lo, hi = (t, hi) if tc > t else (lo, t)
    t = 0.5 * (lo + hi)
    return t, t + T_AUX, q_cycle / (t + T_AUX)


def compare(spec: InsertSpec = None, cell=CELL):
    """The printed insert against the machined, baffle-cooled one: surface
    temperatures under the plastic, cooling and cycle time, hydraulics, mass.
    Also solves the printed insert with its interior (the steel inside the
    spiral) left hollow: the most a lattice there could change."""
    spec = spec or design_insert()
    spec = replace(spec, cutaway=False, machined=True)
    hyd = hydraulics(spec)
    P, shape = _grid(spec, cell)
    mould = CoreInsertPart(_MOULDING, replace(spec, lift=0.0))
    plastic = (mould.sdf_numpy(P, None) < 0).reshape(shape)
    a_contact = plastic.sum() * (cell * 1e-3) ** 3 / (spec.t * 1e-3)

    body = CoreInsertPart(_BODY, spec)
    x, y, z = P[:, 0], P[:, 1], P[:, 2]
    w = _round_rect(x, z, spec.a, spec.b, spec.rc)
    pr = body.profile(w, y)
    steel = body.sdf_numpy(P, None) < 0
    water = body.circuit(x, y, z, pr, spec.r, spec.A - spec.port_depth) < 0
    h_conf = np.where(water & ~steel, hyd["h_conformal"], 0.0).reshape(shape)
    contact = plastic & ~steel.reshape(shape)
    th_c = _solve(np.where(steel, K_MARAGING, 0.0).reshape(shape), h_conf, contact, a_contact, cell)
    where_c = P[_solve.last_cells]

    st, wells, drill = drilled_fields(P, spec)
    k_dr = np.where(st < 0, K_H13, 0.0)
    h_dr = np.where(st < 0, 0.0, np.where(wells < 0, hyd["h_well"], np.where(drill < 0, hyd["h_drill"], 0.0)))
    th_d = _solve(k_dr.reshape(shape), h_dr.reshape(shape), plastic & (st >= 0).reshape(shape), a_contact, cell)
    where_d = P[_solve.last_cells]

    out = {"hydraulics": hyd, "contact_cm2": a_contact * 1e4, "spec": spec}
    for name, th, at in (("conformal", th_c, where_c), ("drilled", th_d, where_d)):
        tc, tcy, q = cycle(th.max())
        T = T_WATER + q * th
        out[name] = dict(hottest_at=tuple(at[np.argmax(th)]), coolest_at=tuple(at[np.argmin(th)]), T=T, at=at,
                         t_cool=tc, t_cycle=tcy, q_kw_m2=q / 1e3, T_max=float(T.max()), T_min=float(T.min()),
                         T_mean=float(T.mean()), spread=float(T.max() - T.min()))
    # Same cycle for both, to compare spreads on equal terms: the drilled insert's.
    q = out["drilled"]["q_kw_m2"] * 1e3
    out["conformal"]["spread_at_drilled_cycle"] = float(q * (th_c.max() - th_c.min()))
    out["spread_ratio"] = out["drilled"]["spread"] / out["conformal"]["spread"]
    out["cycle_ratio"] = out["drilled"]["t_cycle"] / out["conformal"]["t_cycle"]
    cc = (cell * 1e-1) ** 3                                  # cm^3 per cell
    out["printed_cm3"] = float(np.sum(steel)) * cc
    out["mass_printed_kg"] = out["printed_cm3"] * RHO_MARAGING / 1e3
    out["mass_drilled_kg"] = float(np.sum(st < 0)) * cc * RHO_H13 / 1e3
    out["melt_h"] = out["printed_cm3"] / BUILD_RATE

    # The interior: the steel more than a web inside the spiral (and clear of
    # the outlet riser), down to the galleries. Hollow it out, adiabatic, and
    # solve again: a lattice there lies between this and solid steel.
    inner = (steel & (pr[0] < -(spec.d + spec.r + INNER_WEB)) & (y > spec.H - 12.0)
             & (_hyp(x, z) > spec.r + INNER_WEB))
    th_h = _solve(np.where(steel & ~inner, K_MARAGING, 0.0).reshape(shape), h_conf, contact, a_contact, cell)
    tc_h, tcy_h, q_h = cycle(th_h.max())
    T_h = T_WATER + q_h * th_h
    out["interior"] = dict(cm3=float(np.sum(inner)) * cc, share=float(np.sum(inner) / np.sum(steel)),
                           melt_h=float(np.sum(inner)) * cc / BUILD_RATE,
                           T_max_hollow=float(T_h.max()), spread_hollow=float(T_h.max() - T_h.min()),
                           t_cycle_hollow=tcy_h)
    return out


def print_report(c=None):
    """The comparison, as a table."""
    c = c or compare()
    h, a, b, i = c["hydraulics"], c["conformal"], c["drilled"], c["interior"]
    print("\nConformal-cooled insert vs machined H13 insert with two baffles")
    print(f"  PP tray, wall {S_WALL * 1e3:.1f} mm, contact area {c['contact_cm2']:.0f} cm^2; "
          f"water {T_WATER:.0f} C at {FLOW_LPM:.0f} L/min")
    print(f"  {'':26s}{'printed':>12s}{'machined':>12s}")
    rows = [("hottest surface (C)", a["T_max"], b["T_max"], "{:12.1f}"),
            ("coolest surface (C)", a["T_min"], b["T_min"], "{:12.1f}"),
            ("mean surface (C)", a["T_mean"], b["T_mean"], "{:12.1f}"),
            ("spread, max - min (K)", a["spread"], b["spread"], "{:12.1f}"),
            ("cooling time (s)", a["t_cool"], b["t_cool"], "{:12.1f}"),
            ("cycle time (s)", a["t_cycle"], b["t_cycle"], "{:12.1f}"),
            ("heat flux (kW/m^2)", a["q_kw_m2"], b["q_kw_m2"], "{:12.1f}"),
            ("mass (kg)", c["mass_printed_kg"], c["mass_drilled_kg"], "{:12.2f}")]
    for name, va, vb, fmt in rows:
        print(f"  {name:26s}" + fmt.format(va) + fmt.format(vb))
    print(f"  => {c['spread_ratio']:.1f}x less surface temperature spread, "
          f"{c['cycle_ratio']:.2f}x shorter cycle")
    print(f"  conformal bore: Dh {h['dh_conformal'] * 1e3:.1f} mm, v {h['v_conformal']:.1f} m/s, "
          f"Re {h['re_conformal']:.0f}, h {h['h_conformal']:.0f} W/m^2K; spiral {h['spiral_m']:.2f} m, "
          f"pressure drop {h['dp_conformal_bar']:.2f} bar")
    print(f"  baffled wells: Re {h['re_well']:.0f}, h {h['h_well']:.0f} W/m^2K; "
          f"Ø8 drillings: Re {h['re_drill']:.0f}, h {h['h_drill']:.0f} W/m^2K")
    print(f"  solid core: {c['printed_cm3']:.0f} cm^3 melted, about {c['melt_h']:.0f} h at {BUILD_RATE:.0f} cm^3/h. "
          f"Its interior (inside the spiral) is {i['cm3']:.0f} cm^3, {100 * i['share']:.0f} % of that "
          f"({i['melt_h']:.1f} h); left hollow, the hottest surface is {i['T_max_hollow']:.1f} C "
          f"(solid {a['T_max']:.1f} C) and the cycle {i['t_cycle_hollow']:.1f} s")
    return c


# ═══════════════════════════════════════════════════════════════════════════
#  The temperature map: both moulding surfaces, laid flat, on one scale
# ═══════════════════════════════════════════════════════════════════════════

# Inferno, sampled at nine stops (cool = dark, hot = pale yellow).
_INFERNO = np.array([(0, 0, 4), (31, 12, 72), (85, 15, 109), (136, 34, 106), (186, 54, 85),
                     (227, 89, 51), (249, 140, 10), (249, 201, 50), (252, 255, 164)], float)
MAP_PX = 0.5           # mm per map pixel
MAP_ZOOM = 2           # screen pixels per map pixel


def developed(spec: InsertSpec, at):
    """The moulding surface laid flat, in plan: points of the core's top stay
    where they are, and the fillet, the walls and the parting-plane flange
    fold out round it, each point pushed out along the plan normal by its
    distance along the surface from the top's edge. Returns (X, Z, w_dev),
    w_dev the developed plan offset (the top's edge is at w_dev = wc)."""
    x, y, z = at[:, 0], at[:, 1], at[:, 2]
    w = _round_rect(x, z, spec.a, spec.b, spec.rc)
    st, ct = spec.sin_t, spec.cos_t
    theta = math.atan2(st, ct)
    along = -w * st + (y - spec.H) * ct
    ang = np.clip(np.arctan2(y - spec.yc, w - spec.wc), theta, 0.5 * math.pi)
    s_edge = spec.L1 + spec.Rf * (0.5 * math.pi - theta)
    s = np.where(w > 0.0, -w, np.where(along <= spec.L1, along,
                                       np.where(w <= spec.wc, s_edge + (spec.wc - w),
                                                spec.L1 + spec.Rf * (ang - theta))))
    w_dev = spec.wc + (s_edge - s)
    qx = np.sign(x) * np.maximum(np.abs(x) - (spec.a - spec.rc), 0.0)
    norm = np.maximum(_hyp(qx, z), 1e-9)
    return x + (w_dev - w) * qx / norm, z + (w_dev - w) * z / norm, w_dev


def surface_maps(c):
    """Both inserts' surface temperatures on one raster of the developed
    surface (MAP_PX mm pixels, NaN off the surface): (grids, extent, levels),
    levels the developed offsets of the top's edge and the parting line."""
    from scipy.spatial import cKDTree
    spec = c["spec"]
    pts = {k: developed(spec, c[k]["at"]) for k in ("conformal", "drilled")}
    wmax = max(float(p[2].max()) for p in pts.values()) + MAP_PX
    ex, ez = spec.a + wmax, spec.b + wmax
    gx = np.arange(-ex, ex + 1e-9, MAP_PX)
    gz = np.arange(-ez, ez + 1e-9, MAP_PX)
    X, Z = np.meshgrid(gx, gz)                     # rows run along +z: the map is seen from above
    region = _round_rect(X, Z, spec.a, spec.b, spec.rc) <= wmax
    grids = {}
    for k, (px, pz, _) in pts.items():
        # Folding the walls out stretches them round the ends; nearest-face
        # lookup within 2.5 mm fills the gaps that opens between face cells.
        dist, idx = cKDTree(np.stack([px, pz], 1)).query(np.stack([X.ravel(), Z.ravel()], 1),
                                                          distance_upper_bound=2.5)
        g = np.full(X.size, np.nan)
        hit = np.isfinite(dist)
        g[hit] = c[k]["T"][idx[hit]]
        g = g.reshape(X.shape)
        g[~region] = np.nan
        grids[k] = g
    s_edge = spec.L1 + spec.Rf * (0.5 * math.pi - math.atan2(spec.sin_t, spec.cos_t))
    return grids, (gx, gz), (spec.wc, spec.wc + s_edge)


def _colour(t):
    t = np.clip(np.nan_to_num(t), 0.0, 1.0) * (len(_INFERNO) - 1)
    i = np.minimum(t.astype(int), len(_INFERNO) - 2)
    f = (t - i)[..., None]
    return (_INFERNO[i] * (1 - f) + _INFERNO[i + 1] * f).astype(np.uint8)


def write_map(c, path):
    """A PNG of the two moulding surfaces side by side, laid flat (see
    developed()), on one colour scale: the printed insert on the left, the
    machined one on the right, each with its hottest point marked."""
    from PIL import Image, ImageDraw, ImageFont
    spec = c["spec"]
    grids, (gx, gz), levels = surface_maps(c)
    lo = math.floor(min(c[k]["T_min"] for k in grids) / 5.0) * 5.0
    hi = math.ceil(max(c[k]["T_max"] for k in grids) / 5.0) * 5.0
    font = ImageFont.load_default(size=22)
    small = ImageFont.load_default(size=16)
    ink, faint, paper = (25, 25, 30), (120, 120, 128), (255, 255, 255)
    ph, pw = grids["conformal"].shape[0] * MAP_ZOOM, grids["conformal"].shape[1] * MAP_ZOOM
    mx, top, gap, bar = 30, 96, 40, 130
    W, H = mx + 2 * pw + gap + bar, top + ph + 70
    img = Image.new("RGB", (W, H), paper)
    draw = ImageDraw.Draw(img)
    X, Z = np.meshgrid(gx, gz)
    rr = _round_rect(X, Z, spec.a, spec.b, spec.rc)
    lines = np.zeros(X.shape, bool)
    for lv in levels:
        lines |= np.abs(rr - lv) < 0.5 * MAP_PX
    titles = {"conformal": "Printed 1.2709, conformal spiral", "drilled": "Machined H13, two baffles"}
    for j, k in enumerate(("conformal", "drilled")):
        g = grids[k]
        rgb = _colour((g - lo) / (hi - lo))
        rgb[np.isnan(g)] = paper
        rgb[lines & ~np.isnan(g)] = (rgb[lines & ~np.isnan(g)] * 0.55 + 255 * 0.45).astype(np.uint8)
        panel = Image.fromarray(rgb).resize((pw, ph), Image.NEAREST)
        x0 = mx + j * (pw + gap)
        img.paste(panel, (x0, top))
        r = c[k]
        draw.text((x0, 14), titles[k], fill=ink, font=font)
        draw.text((x0, 46), f"hottest {r['T_max']:.1f} °C, coolest {r['T_min']:.1f} °C, "
                            f"spread {r['spread']:.1f} K", fill=ink, font=small)
        draw.text((x0, 68), f"cycle {r['t_cycle']:.1f} s", fill=ink, font=small)
        # The hottest point, ringed.
        hx, hz, _ = developed(spec, np.array([r["hottest_at"]]))
        u = x0 + (hx[0] - gx[0]) / MAP_PX * MAP_ZOOM
        v = top + (hz[0] - gz[0]) / MAP_PX * MAP_ZOOM
        draw.ellipse((u - 9, v - 9, u + 9, v + 9), outline=(0, 200, 255), width=3)
    # The colour bar.
    bx, by, bh = W - bar + 30, top, ph
    for i in range(bh):
        draw.line((bx, by + i, bx + 22, by + i), fill=tuple(int(v) for v in _colour(np.array(1.0 - i / (bh - 1)))))
    draw.rectangle((bx, by, bx + 22, by + bh), outline=ink)
    for tv in np.arange(lo, hi + 1e-9, 5.0 if hi - lo <= 60 else 10.0):
        yy = by + (hi - tv) / (hi - lo) * (bh - 1)
        draw.line((bx + 22, yy, bx + 28, yy), fill=ink)
        draw.text((bx + 32, yy - 8), f"{tv:.0f}", fill=ink, font=small)
    draw.text((bx - 6, by - 26), "°C", fill=ink, font=small)
    draw.text((mx, top + ph + 14),
              "Moulding surface, cycle-averaged, seen from above and laid flat: the core's top inside the inner "
              "line, the fillet and walls folded out", fill=faint, font=small)
    draw.text((mx, top + ph + 36),
              f"round it to the parting line, the flange outside. Water {T_WATER:.0f} °C, {FLOW_LPM:.0f} L/min in "
              f"each; ringed: the hottest point, which sets the cooling time.", fill=faint, font=small)
    img.save(path)
    print(f"  wrote {path}")
    return img


if __name__ == "__main__":
    args = sys.argv[1:]

    def _opt(name, default=None):
        return args[args.index(name) + 1] if name in args else default

    if "--report" in args or "--map" in args:
        c = print_report()
        if "--map" in args:
            write_map(c, _opt("--map"))
    elif "--render" in args:
        render(_opt("--render"), quick="--quick" in args,
               samples=int(_opt("--samples")) if "--samples" in args else None)
    elif "--stl" in args:
        mesh = export_stl(_opt("--stl"))
        print(f"  wrote {_opt('--stl')}: {len(mesh.faces):,} triangles")
    else:
        build_scene().start()
