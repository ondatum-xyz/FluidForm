"""
Advanced: Conformal-Cooled Mould Core Insert
============================================
An injection-mould core insert of the kind that is printed in tool steel
rather than machined, because its insides can't be drilled:

    * Core (tool steel)    -- a mounting block whose top is the parting plane,
                              with a drafted, rounded core rising out of it:
                              the inside shape of a moulded tray.
    * Conformal channel    -- one continuous cooling channel that spirals up
                              the core's walls and in across its top, held at
                              a constant depth under the moulding surface the
                              whole way. A drilled channel can only run in
                              straight lines; this one keeps the same distance
                              to every bit of plastic, so the part cools evenly.
    * Coolant (blue glass) -- the water inside the channel, risers and
                              galleries, so the circuit reads in the cutaway.
    * Graded lattice       -- the core's interior below the cooling skin is a
                              gyroid lattice, dense just under the skin (it
                              carries injection pressure and heat) and sparse
                              towards the middle (less steel to print).
    * Fittings & dowels    -- brass hose fittings in the side ports and two
      (brass)                 locating dowels in the parting plane.
    * Moulding (plastic)   -- the moulded tray itself, shown ejected above the
                              core, with the flange that the ejector pins push.

Derived geometry
----------------
Nothing in the cooling circuit is hand-placed. The core's cross-section is a
drafted wall, a top fillet and a flat top. Every point is given two
coordinates relative to that profile: its signed depth below the surface `n`
and the arc length `s` along the parallel curve `channel_depth` below it.
The channel is then the tube where `n = -channel_depth` and
`s = s0 + pitch * (turn + angle / 2 pi)`, which gives a spiral that keeps
its depth round the fillet and onto the top. The number of turns comes from
how far in across the top the spiral can go before its loops get too tight.
The inlet and outlet risers sit where the spiral starts and ends, so they
are derived too. The lattice zone is the same depth field pushed deeper,
and the moulding is the same surface thickened outwards.

All parts are `CustomSDF`s defined here, each written once in WGSL (the
renderer) and once in NumPy (everything else): five scene objects, no baked
grids, and no use of the one-CSG-op-per-object slot. A quarter is cut away (+X, +Z) to show the
channel section, the lattice, a riser and a gallery.

Key parameters (build_insert / build_scene keyword arguments, mm)
-----------------------------------------------------------------
    core_half_x, core_half_z, core_corner_r : core plan size and corner radius
    core_height, draft_deg, top_fillet      : core height, wall draft, top fillet
    channel_depth, channel_r, pitch         : channel centre depth, radius, turn pitch
    lattice_period, lattice_dense, lattice_sparse : gyroid cell and density grade
    part_wall, eject_lift                   : moulding wall thickness, display lift
    cutaway                                 : remove the +X/+Z quarter

Run:
    python Examples/Advanced/example_conformal_cooling.py

"""

import math
from dataclasses import dataclass

import taichi as ti

import numpy as np

from fluidform.custom_sdf import CustomSDF
from fluidform.geometry_object import Material
from fluidform.scene_renderer import BuildVolume, Camera, Scene


# ═══════════════════════════════════════════════════════════════════════════
#  Materials
# ═══════════════════════════════════════════════════════════════════════════

def _mat(color, alpha=1.0, metallic=0.0, roughness=0.5, ior=1.45) -> Material:
    return Material(color=ti.Vector(list(color)), alpha=alpha, metallic=metallic,
                    roughness=roughness, ior=ior)


TOOL_STEEL = dict(color=(0.66, 0.67, 0.70), metallic=1.0, roughness=0.28)
# The lattice is the same steel, left as-printed (no machining), so a darker,
# rougher finish tells it apart from the skin in the cutaway.
AS_PRINTED = dict(color=(0.50, 0.47, 0.44), metallic=1.0, roughness=0.6)
# Low IOR so the water doesn't scramble the channel walls seen through it.
COOLANT = dict(color=(0.10, 0.35, 0.95), alpha=0.35, roughness=0.02, ior=1.15)
BRASS = dict(color=(0.86, 0.66, 0.32), metallic=1.0, roughness=0.25)
POLYPROPYLENE = dict(color=(0.95, 0.42, 0.10), roughness=0.45)

_BODY, _LATTICE, _COOLANT, _HARDWARE, _MOULDING = range(5)


# ═══════════════════════════════════════════════════════════════════════════
#  Design: every derived dimension, computed once in Python
# ═══════════════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class InsertSpec:
    # Core plan (rounded rectangle at the parting plane) and profile.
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
    s0: float; turns: int                  # spiral start and number of turns
    x_in: float; y_in: float               # inlet riser (top of it)
    x_out: float; y_out: float             # outlet riser (top of it)
    y_gal_in: float; y_gal_out: float      # gallery heights
    sleeve_r: float                        # solid sleeve round the outlet riser
    # Block and features.
    A: float; Bz: float; block_r: float
    bolt_x: float; bolt_z: float; bolt_r: float; cbore_r: float; cbore_depth: float
    eject_x: float; eject_z: float; eject_r: float
    dowel_z: float; dowel_r: float; dowel_depth: float; dowel_proud: float
    port_r: float; port_depth: float
    # Lattice.
    cavity_depth: float; cavity_floor: float
    freq: float; level_dense: float; level_sparse: float; grade_depth: float
    # Moulding.
    t: float; lip: float; lift: float
    fillet_k: float
    cutaway: bool


def design_insert(core_half_x=44.0, core_half_z=30.0, core_corner_r=26.0,
                  core_height=36.0, draft_deg=3.0, top_fillet=12.0,
                  channel_depth=7.0, channel_r=2.2, pitch=7.0,
                  lattice_period=6.0, lattice_dense=1.0, lattice_sparse=0.12,
                  part_wall=2.5, eject_lift=55.0, cutaway=True) -> InsertSpec:
    H = 34.0                                   # block height = parting plane
    Ht = H + core_height
    th = math.radians(draft_deg)
    sin_t, cos_t = math.sin(th), math.cos(th)
    Rf, d, r = top_fillet, channel_depth, channel_r
    if Rf - d < 1.5 * r:
        raise ValueError("top_fillet must exceed channel_depth by 1.5 channel radii, "
                         "or the channel can't follow the fillet")

    # Profile plane: w = plan distance outside the core outline (exact rounded
    # rectangle SDF), y = height. The wall is the line w cos + (y - H) sin = 0;
    # the fillet centre sits Rf inside both it and the top.
    yc = Ht - Rf
    wc = (-Rf - (yc - H) * sin_t) / cos_t
    t1w, t1y = wc + Rf * cos_t, yc + Rf * sin_t           # wall/fillet tangent point
    L1 = -t1w * sin_t + (t1y - H) * cos_t                 # along the wall from (0, H)
    rho_c = Rf - d
    s_top = L1 + rho_c * (math.pi / 2.0 - th)

    # Spiral: starts low on the wall, ends where its last loop across the top
    # would get narrower than ~3 radii (either at the plan's short half-width
    # or at its corner radius, whichever is tighter).
    s0 = 1.5 * r + 2.5
    w_min = -min(core_half_z - r - 1.5, core_corner_r - r)
    s_max = s_top + (wc - w_min)
    turns = int((s_max - s0) // pitch)
    s_end = s0 + turns * pitch
    if s_end < s_top:
        raise ValueError("channel never reaches the top; reduce pitch")

    # Spiral start on the wall, end on the top: both on the +X axis (the
    # seam of the spiral's angle), where w = x - a.
    w_in = -s0 * sin_t - d * cos_t
    y_in = H + s0 * cos_t - d * sin_t
    w_out = wc - (s_end - s_top)

    A, Bz = core_half_x + 26.0, core_half_z + 24.0
    return InsertSpec(
        a=core_half_x, b=core_half_z, rc=core_corner_r, H=H, Ht=Ht,
        sin_t=sin_t, cos_t=cos_t, Rf=Rf, wc=wc, yc=yc, L1=L1,
        d=d, r=r, pitch=pitch, rho_c=rho_c, s_top=s_top, s0=s0, turns=turns,
        x_in=core_half_x + w_in, y_in=y_in,
        x_out=core_half_x + w_out, y_out=Ht - d,
        # Inlet gallery runs out to +X, outlet to -X; different heights so
        # neither crosses the other riser.
        y_gal_in=16.0, y_gal_out=8.0,
        sleeve_r=r + 2.5,
        A=A, Bz=Bz, block_r=6.0,
        bolt_x=A - 10.0, bolt_z=Bz - 10.0, bolt_r=4.5, cbore_r=7.5, cbore_depth=9.0,
        # Ejector pins push the moulding's flange, on the core's long sides.
        eject_x=0.4 * (core_half_x - core_corner_r) + 8.0,
        eject_z=core_half_z + 3.5, eject_r=1.5,
        dowel_z=Bz - 10.0, dowel_r=4.0, dowel_depth=12.0, dowel_proud=8.0,
        port_r=5.0, port_depth=8.0,
        cavity_depth=d + r + 2.6, cavity_floor=H - 12.0,
        freq=2.0 * math.pi / lattice_period,
        level_dense=lattice_dense, level_sparse=lattice_sparse,
        grade_depth=0.6 * core_half_z,
        t=part_wall, lip=7.0, lift=eject_lift,
        fillet_k=3.0,
        cutaway=cutaway,
    )


# ═══════════════════════════════════════════════════════════════════════════
#  The formula: WGSL (the renderer) and NumPy (everything else), step for step
# ═══════════════════════════════════════════════════════════════════════════

_WGSL_BLOCKS = """
fn PFX_smin(a: f32, c: f32, kk: f32) -> f32 {
    let h = max(kk - abs(a - c), 0.0) / kk;
    return min(a, c) - h * h * h * kk / 6.0;
}
fn PFX_smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = clamp((x - e0) / (e1 - e0), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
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
fn PFX_seg(p: vec3<f32>, a: vec3<f32>, c: vec3<f32>, radius: f32) -> f32 {
    let pa = p - a;
    let ca = c - a;
    let h = clamp(dot(pa, ca) / dot(ca, ca), 0.0, 1.0);
    return length(pa - ca * h) - radius;
}
// (n, s) in the profile plane: depth below the core surface and arc length along the channel's path.
fn PFX_profile(w: f32, y: f32) -> vec2<f32> {
    let along = -w * PFX_sin_t + (y - PFX_H) * PFX_cos_t;
    let h_wall = w * PFX_cos_t + (y - PFX_H) * PFX_sin_t;
    let h_top = y - PFX_Ht;
    var n = 0.0;
    var s = 0.0;
    if (along <= PFX_L1) {
        n = max(h_wall, h_top);
        s = along;
    } else if (w <= PFX_wc) {
        n = max(h_wall, h_top);
        s = PFX_s_top + (PFX_wc - w);
    } else {
        let dw = w - PFX_wc;
        let dy = y - PFX_yc;
        n = sqrt(dw * dw + dy * dy) - PFX_Rf;
        let ang = clamp(atan2(dy, dw), PFX_theta, 0.5 * PFX_PI);
        s = PFX_L1 + PFX_rho_c * (ang - PFX_theta);
    }
    return vec2<f32>(n, s);
}
// The conformal channel: a tube round n = -d whose arc length climbs one pitch per turn.
fn PFX_spiral(p: vec3<f32>, n: f32, s: f32, radius: f32) -> f32 {
    let frac = (atan2(p.z, -p.x) + PFX_PI) * PFX_inv_2pi;
    let f = s - PFX_s0 - PFX_pitch * frac;
    let k = clamp(floor(f / PFX_pitch + 0.5), 0.0, PFX_turns - 1.0);
    let g = f - k * PFX_pitch;
    return 0.9 * (length(vec2<f32>(n + PFX_d, g)) - radius);
}
// Spiral + both risers + both galleries, all of tube `radius`, the galleries out to |x| = gal_end.
fn PFX_circuit(p: vec3<f32>, n: f32, s: f32, radius: f32, gal_end: f32) -> f32 {
    var d = PFX_spiral(p, n, s, radius);
    d = min(d, PFX_seg(p, vec3<f32>(PFX_x_in, PFX_y_gal_in, 0.0), vec3<f32>(PFX_x_in, PFX_y_in, 0.0), radius));
    d = min(d, PFX_seg(p, vec3<f32>(PFX_x_in, PFX_y_gal_in, 0.0), vec3<f32>(gal_end, PFX_y_gal_in, 0.0), radius));
    d = min(d, PFX_seg(p, vec3<f32>(PFX_x_out, PFX_y_gal_out, 0.0), vec3<f32>(PFX_x_out, PFX_y_out, 0.0), radius));
    d = min(d, PFX_seg(p, vec3<f32>(PFX_x_out, PFX_y_gal_out, 0.0), vec3<f32>(-gal_end, PFX_y_gal_out, 0.0), radius));
    return d;
}
// Port i (0 inlet on +X, 1 outlet on -X): (axial distance out of the face, radial distance, height off the axis).
fn PFX_port(p: vec3<f32>, i: f32) -> vec3<f32> {
    let sgn = 1.0 - 2.0 * i;
    let yg = PFX_y_gal_in * (1.0 - i) + PFX_y_gal_out * i;
    return vec3<f32>(sgn * p.x - PFX_A, length(vec2<f32>(p.y - yg, p.z)), p.y - yg);
}
// Brass hose fitting: shank in the counterbore, hex, barbed tail, drilled through.
fn PFX_fitting(p: vec3<f32>, i: f32) -> f32 {
    let f = PFX_port(p, i);
    let u = f.x;
    let rad = f.y;
    let shank = PFX_cyl(rad - (PFX_port_r - 0.1), u, -PFX_port_depth, 0.5);
    let nut = max(PFX_hex(f.z, p.z, 7.5), abs(u - 3.5) - 3.5);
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
    let ns = PFX_profile(w, q.y);
    let surf = PFX_smin(q.y - PFX_H, max(ns.x, PFX_H - 4.0 - q.y), PFX_fillet_k);
    var d = max(abs(surf - 0.5 * PFX_t) - 0.5 * PFX_t, w - PFX_lip);""",
    _HARDWARE: """
    var d = min(PFX_fitting(p, 0.0), PFX_fitting(p, 1.0));
    let rad = length(vec2<f32>(p.x, abs(p.z) - PFX_dowel_z));
    let top = PFX_H + PFX_dowel_proud;
    var dowel = PFX_cyl(rad - (PFX_dowel_r - 0.05), p.y, PFX_H - PFX_dowel_depth, top);
    dowel = max(dowel, (rad + p.y - top - PFX_dowel_r + 1.0) * 0.7071);
    d = min(d, dowel);""",
    _LATTICE: """
    let depth = -(n + PFX_cavity_depth);
    let level = mix(PFX_level_dense, PFX_level_sparse, PFX_smoothstep(0.0, PFX_grade_depth, depth));
    let sp = p * PFX_freq;
    let g = sin(sp.x) * cos(sp.y) + sin(sp.y) * cos(sp.z) + sin(sp.z) * cos(sp.x);
    var d = max((abs(g) - level) * PFX_lat_scale, cavity - 0.2);""",
    _COOLANT: """
    var d = PFX_circuit(p, n, s, PFX_r - 0.35, PFX_A - PFX_port_depth);
    for (var i = 0; i < 2; i = i + 1) {
        let f = PFX_port(p, f32(i));
        d = min(d, PFX_cyl(f.y - 1.9, f.x, -PFX_port_depth - 0.5, 22.5));
    }""",
    _BODY: """
    let block = max(PFX_round_rect(p.x, p.z, PFX_A, PFX_Bz, PFX_block_r), abs(p.y - 0.5 * PFX_H) - 0.5 * PFX_H);
    let core = max(n, PFX_H - 4.0 - p.y);
    var d = PFX_smin(block, core, PFX_fillet_k);
    var voids = min(cavity, PFX_circuit(p, n, s, PFX_r, PFX_A + 1.0));
    for (var i = 0; i < 2; i = i + 1) {
        let f = PFX_port(p, f32(i));
        voids = min(voids, PFX_cyl(f.y - PFX_port_r, f.x, -PFX_port_depth, 1.0));
    }
    let ax = abs(p.x);
    let az = abs(p.z);
    let r_bolt = length(vec2<f32>(ax - PFX_bolt_x, az - PFX_bolt_z));
    let bolt = min(r_bolt - PFX_bolt_r, PFX_cyl(r_bolt - PFX_cbore_r, p.y, PFX_H - PFX_cbore_depth, PFX_H + 1.0));
    let eject = length(vec2<f32>(ax - PFX_eject_x, az - PFX_eject_z)) - PFX_eject_r;
    let dowel = PFX_cyl(length(vec2<f32>(p.x, az - PFX_dowel_z)) - PFX_dowel_r, p.y, PFX_H - PFX_dowel_depth, PFX_H + 1.0);
    voids = min(voids, min(min(bolt, eject), dowel));
    d = max(d, -voids);""",
}

# The body, lattice and coolant all start from the profile coordinates and the lattice cavity.
_WGSL_CORE = """
    let w = PFX_round_rect(p.x, p.z, PFX_a, PFX_b, PFX_rc);
    let ns = PFX_profile(w, p.y);
    let n = ns.x;
    let s = ns.y;
    let sleeve = length(vec2<f32>(p.x - PFX_x_out, p.z)) - PFX_sleeve_r;
    let cavity = max(max(n + PFX_cavity_depth, PFX_cavity_floor - p.y), -sleeve);"""


def _hyp(u, v):
    return np.sqrt(u * u + v * v)


def _smin(a, b, k):
    h = np.maximum(k - np.abs(a - b), 0.0) / k
    return np.minimum(a, b) - h * h * h * k / 6.0


def _smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _round_rect(x, z, hx, hz, rad):
    """Exact 2D SDF of a rounded rectangle (inside and out)."""
    qx, qz = np.abs(x) - hx + rad, np.abs(z) - hz + rad
    return _hyp(np.maximum(qx, 0.0), np.maximum(qz, 0.0)) + np.minimum(np.maximum(qx, qz), 0.0) - rad


def _cyl(radial, axial, lo, hi):
    """Capped cylinder from radial distance and axial coordinate."""
    da = np.abs(axial - 0.5 * (lo + hi)) - 0.5 * (hi - lo)
    return np.minimum(np.maximum(radial, da), 0.0) + _hyp(np.maximum(radial, 0.0), np.maximum(da, 0.0))


def _hex(u, v, apothem):
    """2D regular hexagon SDF, flats facing +-v."""
    kx, ky, kz = -0.8660254, 0.5, 0.57735
    cx, cy = np.abs(u), np.abs(v)
    m = 2.0 * np.minimum(kx * cx + ky * cy, 0.0)
    cx, cy = cx - m * kx, cy - m * ky
    e = np.clip(cx, -kz * apothem, kz * apothem)
    return _hyp(cx - e, cy - apothem) * np.sign(cy - apothem)


def _seg(x, y, z, a, b, radius):
    px, py, pz = x - a[0], y - a[1], z - a[2]
    bx, by, bz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
    h = np.clip((px * bx + py * by + pz * bz) / (bx * bx + by * by + bz * bz), 0.0, 1.0)
    return np.sqrt((px - bx * h) ** 2 + (py - by * h) ** 2 + (pz - bz * h) ** 2) - radius


# ═══════════════════════════════════════════════════════════════════════════
#  The insert's parts
# ═══════════════════════════════════════════════════════════════════════════

class CoreInsertPart(CustomSDF):
    """One part of the insert (body, lattice, coolant, hardware or moulding),
    chosen by `part`. Every dimension is a Python float, written into the
    part's WGSL as a constant; only the branch this object needs is in it."""

    def __init__(self, part: int, spec: InsertSpec, **kwargs):
        super().__init__(**kwargs)
        self.part = part
        for k, v in spec.__dict__.items():
            setattr(self, k, float(v) if not isinstance(v, bool) else (1 if v else 0))
        self.turns_i = int(spec.turns)
        self.inv_2pi = 1.0 / (2.0 * math.pi)
        self.theta = math.atan2(spec.sin_t, spec.cos_t)
        # Gyroid gradient <= ~2 freq, plus the slope the density grade adds.
        lip = 2.0 * spec.freq + 1.5 * (spec.level_dense - spec.level_sparse) / spec.grade_depth
        self.lat_scale = 1.0 / lip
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
        else:  # lattice / coolant live inside the block (coolant reaches the fittings)
            ext = s.A + 24.0 if part == _COOLANT else s.a + 1.0
            self.bounds_min = (-ext, 0.0, -s.b - 1.0)
            self.bounds_max = (ext, top, s.b + 1.0)
        names = [k for k in spec.__dict__ if not isinstance(getattr(spec, k), bool)] + \
            ["theta", "inv_2pi", "lat_scale"]
        consts = "".join(f"const PFX_{k}: f32 = {float(getattr(self, k))!r};\n" for k in names)
        self.HELPERS = consts + f"const PFX_PI: f32 = {math.pi!r};\n" + _WGSL_BLOCKS
        core = "" if part in (_MOULDING, _HARDWARE) else _WGSL_CORE
        cut = "\n    d = max(d, min(p.x, p.z));" if self.cutaway else ""
        self.WGSL = core + _WGSL_PART[part] + cut + "\n    return d;"

    def sdf_bounds(self):
        return self.bounds_min, self.bounds_max

    # --- the core profile ---------------------------------------------------

    def _profile(self, w, y):
        """(n, s) for points (w, y) of the profile plane: n is the signed
        distance to the core surface (negative inside); s is arc length along
        the channel's path, the parallel curve `d` inside the surface,
        measured from the parting plane. Each point is assigned to the wall,
        fillet or top by which piece's normal it lies on."""
        st, ct = self.sin_t, self.cos_t
        along = -w * st + (y - self.H) * ct          # along the wall from (0, H)
        h_wall = w * ct + (y - self.H) * st
        h_top = y - self.Ht
        flat = np.maximum(h_wall, h_top)
        dw, dy = w - self.wc, y - self.yc
        ang = np.clip(np.arctan2(dy, dw), self.theta, 0.5 * math.pi)
        wall, top = along <= self.L1, w <= self.wc
        n = np.where(wall | top, flat, _hyp(dw, dy) - self.Rf)
        s = np.where(wall, along, np.where(top, self.s_top + (self.wc - w), self.L1 + self.rho_c * (ang - self.theta)))
        return n, s

    def _spiral(self, x, z, n, s, radius):
        """The conformal channel: a tube round the curve n = -d whose arc
        length climbs one pitch per turn. The angle's seam is the +X axis,
        where the spiral starts (z < 0 side) and ends (z > 0 side)."""
        frac = (np.arctan2(z, -x) + math.pi) * self.inv_2pi
        f = s - self.s0 - self.pitch * frac
        k = np.clip(np.floor(f / self.pitch + 0.5), 0.0, self.turns_i - 1.0)
        g = f - k * self.pitch
        # 0.9: the angle term steepens g a little near the core's middle.
        return 0.9 * (_hyp(n + self.d, g) - radius)

    def _circuit(self, x, y, z, n, s, radius, gal_end):
        """Spiral + both risers + both galleries, all of tube `radius`. The
        galleries run out to |x| = gal_end."""
        d = self._spiral(x, z, n, s, radius)
        for a, b in (((self.x_in, self.y_gal_in, 0.0), (self.x_in, self.y_in, 0.0)),
                     ((self.x_in, self.y_gal_in, 0.0), (gal_end, self.y_gal_in, 0.0)),
                     ((self.x_out, self.y_gal_out, 0.0), (self.x_out, self.y_out, 0.0)),
                     ((self.x_out, self.y_gal_out, 0.0), (-gal_end, self.y_gal_out, 0.0))):
            d = np.minimum(d, _seg(x, y, z, a, b, radius))
        return d

    def _port_frame(self, x, y, z, i):
        """Port i (0 = inlet on +X, 1 = outlet on -X): (axial distance out of
        the face, radial distance from the gallery axis, height off it)."""
        sgn = 1.0 - 2.0 * i
        yg = self.y_gal_in * (1 - i) + self.y_gal_out * i
        return sgn * x - self.A, _hyp(y - yg, z), y - yg

    def _fitting(self, x, y, z, i):
        """Brass hose fitting: shank in the counterbore, hex, barbed tail,
        drilled through."""
        u, rad, v = self._port_frame(x, y, z, i)
        shank = _cyl(rad - (self.port_r - 0.1), u, -self.port_depth, 0.5)
        nut = np.maximum(_hex(v, z, 7.5), np.abs(u - 3.5) - 3.5)
        tail = _cyl(rad - 3.6, u, 6.0, 22.0)
        barb = np.maximum((rad - (4.9 - 0.3 * (u - 11.0))) * 0.958, np.abs(u - 13.0) - 2.0)
        barb2 = np.maximum((rad - (4.9 - 0.3 * (u - 16.0))) * 0.958, np.abs(u - 18.0) - 2.0)
        solid = np.minimum(np.minimum(shank, nut), np.minimum(tail, np.minimum(barb, barb2)))
        return np.maximum(solid, -_cyl(rad - 2.2, u, -self.port_depth - 1.0, 23.0))

    # --- SDF ------------------------------------------------------------------

    def sdf_numpy(self, p, k):
        x, y, z = p[:, 0], p[:, 1], p[:, 2]
        if self.part == _MOULDING:
            y = y - self.lift
            w = _round_rect(x, z, self.a, self.b, self.rc)
            n, _ = self._profile(w, y)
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
            dowel = np.maximum(dowel, (rad + y - top - self.dowel_r + 1.0) * 0.7071)
            d = np.minimum(d, dowel)
        else:
            w = _round_rect(x, z, self.a, self.b, self.rc)
            n, s = self._profile(w, y)
            # The cavity the lattice fills: the core's shape pushed
            # `cavity_depth` inside, with a floor below the parting plane, and
            # a solid sleeve left round the outlet riser that crosses it.
            sleeve = _hyp(x - self.x_out, z) - self.sleeve_r
            cavity = np.maximum(np.maximum(n + self.cavity_depth, self.cavity_floor - y), -sleeve)
            if self.part == _LATTICE:
                depth = -(n + self.cavity_depth)
                t = _smoothstep(0.0, self.grade_depth, depth)
                level = self.level_dense * (1.0 - t) + self.level_sparse * t
                sx, sy, sz = x * self.freq, y * self.freq, z * self.freq
                g = np.sin(sx) * np.cos(sy) + np.sin(sy) * np.cos(sz) + np.sin(sz) * np.cos(sx)
                # Overlap the skin slightly so the lattice is fused to it.
                d = np.maximum((np.abs(g) - level) * self.lat_scale, cavity - 0.2)
            elif self.part == _COOLANT:
                d = self._circuit(x, y, z, n, s, self.r - 0.35, self.A - self.port_depth)
                for i in range(2):
                    u, rad, _ = self._port_frame(x, y, z, i)
                    d = np.minimum(d, _cyl(rad - 1.9, u, -self.port_depth - 0.5, 22.5))
            else:  # body
                block = np.maximum(_round_rect(x, z, self.A, self.Bz, self.block_r),
                                   np.abs(y - 0.5 * self.H) - 0.5 * self.H)
                core = np.maximum(n, self.H - 4.0 - y)
                d = _smin(block, core, self.fillet_k)
                voids = np.minimum(cavity, self._circuit(x, y, z, n, s, self.r, self.A + 1.0))
                for i in range(2):
                    u, rad, _ = self._port_frame(x, y, z, i)
                    voids = np.minimum(voids, _cyl(rad - self.port_r, u, -self.port_depth, 1.0))
                # Mounting features, folded by symmetry: counterbored bolt
                # holes at the corners, ejector-pin holes under the moulding's
                # flange, dowel holes on the Z axis.
                ax, az = np.abs(x), np.abs(z)
                r_bolt = _hyp(ax - self.bolt_x, az - self.bolt_z)
                bolt = np.minimum(r_bolt - self.bolt_r,
                                  _cyl(r_bolt - self.cbore_r, y, self.H - self.cbore_depth, self.H + 1.0))
                eject = _hyp(ax - self.eject_x, az - self.eject_z) - self.eject_r
                dowel = _cyl(_hyp(x, az - self.dowel_z) - self.dowel_r, y, self.H - self.dowel_depth, self.H + 1.0)
                voids = np.minimum(voids, np.minimum(np.minimum(bolt, eject), dowel))
                d = np.maximum(d, -voids)
        if self.cutaway:
            d = np.maximum(d, np.minimum(x, z))     # remove the +X/+Z quarter
        return d


# ═══════════════════════════════════════════════════════════════════════════
#  Builders
# ═══════════════════════════════════════════════════════════════════════════

def build_insert(**params):
    """Build the insert's five parts. Keyword arguments go to design_insert().
    Returns (objects, spec)."""
    spec = design_insert(**params)
    parts = [
        (_BODY, "Core insert", TOOL_STEEL, "Tool steel (printed)"),
        (_LATTICE, "Graded gyroid", AS_PRINTED, "Graded lattice infill"),
        (_COOLANT, "Coolant", COOLANT, "Conformal cooling circuit"),
        (_HARDWARE, "Fittings & dowels", BRASS, "Hose fittings, locating dowels"),
        (_MOULDING, "Moulded tray", POLYPROPYLENE, "Moulding (ejected)"),
    ]
    objects = []
    for part, name, mat, role in parts:
        obj = CoreInsertPart(part, spec, name=name, info={"role": role})
        obj.material = _mat(**mat)
        objects.append(obj)
    # Neither the water nor the moulding is printed with the insert.
    objects[2].printed = objects[4].printed = False
    return objects, spec


def build_scene(headless=False, res=(1280, 720), show_controls=True, **params) -> Scene:
    """The insert in a scene, three-quarter view into the cutaway."""
    objects, s = build_insert(**params)
    top = s.Ht + s.t + s.lift
    build_volume = BuildVolume(center=[0.0, top * 0.5 + 2.0, 0.0],
                               size=[2.0 * s.A + 56.0, top + 6.0, 2.0 * s.Bz + 12.0])
    camera = Camera(pos=(2.6 * s.A, 1.25 * top, 3.6 * s.Bz), target=(0.0, 0.5 * top, 0.0))
    print(f"[Conformal cooling] {s.turns}-turn channel, {2 * s.r:.1f} mm bore, "
          f"{s.d:.1f} mm under the surface; inlet x={s.x_in:.1f}, outlet x={s.x_out:.1f}")
    return Scene(name="Conformal-Cooled Core Insert", res=res, camera=camera,
                 build_volume=build_volume, theme="Classic", show_controls=show_controls,
                 objects=objects, headless=headless, rt_enabled=False)


if __name__ == "__main__":
    build_scene().start()
