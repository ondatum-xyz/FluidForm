"""
Generative Engine Bracket
=========================
A Ti-6Al-4V bracket of the kind that holds an engine cowling while it's
lifted for service. It is the part of GE's 2013 jet-engine bracket challenge:
four 0.375 in bolts on a flat pad below and, above, a clevis holding a
0.75 in pin. The bracket here is topology-optimised for the challenge's four
load cases, printed by laser powder bed fusion without support, and then
compared with a bracket milled from billet. Both have the same interfaces and
are analysed by the same FEA.

At the same stiffness in every load case, and with both under the allowable
stress, the printed bracket is about 2.1x lighter: 368 g against 776 g.
`--report` prints the numbers:

    load case     stiffness: printed  machined  ratio   peak stress, MPa: printed  machined
    vertical            285.1 kN/mm      200.3   1.42                       235       333
    horizontal          385.9 kN/mm      170.3   2.27                       232       397
    42 deg              307.5 kN/mm      172.0   1.79                       291       582
    torsion             183.6 kN m/rad   129.2   1.42                       157       223
    allowable 598 MPa; on 1.5 mm voxels the ratios are 1.21, 2.02, 1.59, 1.21

The machined bracket is a fair baseline: its plate and block were thinned
until its peak stress (582 MPa) sat just under the allowable. The printed one
is stiffer than it in every case, by at least 1.42x, so the same method at the
baseline's stiffness exactly would be lighter still. Nothing here claims more
than the 2.1x.

How it is made
--------------
1. Design space   everything within ENV (144 x 66 x 96 mm) above the
                  mounting face, less the room a socket needs above each nut
                  and the rod end needs in the clevis gap (avoid regions).
                  The four bolt bosses and the two clevis arms are keep
                  regions: they are interfaces, drawn exactly afterwards.
2. Optimisation   SIMP with Heaviside projection and Langelaar's overhang
                  filter along +y (`fluidform.physics.optimise_topology`), on
                  3 mm voxels, over half the part (z >= 0). The three pin
                  loads are symmetric about z = 0 (u_z = 0 there) and the
                  torsion antisymmetric (u_x = u_y = 0), and each half carries
                  half of each pin load; the result is mirrored. The objective
                  is the four compliances, each weighted by 1 / the machined
                  bracket's compliance in that case (so it asks for the
                  baseline's stiffness in every case), with the torsion's
                  weight tripled. With all four weighted alike the torsion
                  came out weakest (0.99x at 10 %) while the others were up
                  to 2x stiff; the weight moves material to it. VOLUME_FRACTION
                  is the least, in steps of 0.01, at which the printed bracket
                  is at least as stiff in every case on both meshes: 10 %
                  (9 % gives 2.43x but falls to 0.94x in the vertical case on
                  1.5 mm voxels). The run takes about 5 minutes and is cached as
                  an .npz (FLUIDFORM_DATA, else ~/.cache/fluidform; the file
                  name hashes every input, so a stale result is never read).
3. Shape          the density's 0.5 level set becomes a distance field
                  (`TopologyResult.to_object`: only its largest piece, every
                  overhang the smoothed surface still has filled with a
                  45 deg cone, smoothed SMOOTH voxels). A `CustomSDF` reads
                  it (`sdf_inputs`), cuts it clear of the socket and rod-end
                  room, and draws the interfaces on it exactly: bosses, arms
                  as teardrops pointing down, the bores. No lattice: the
                  optimiser puts material only where the loads go, and its
                  members are already only about 10 mm across (twice the
                  filter radius). For stiffness, solid is the best use of
                  that mass, and a lattice inside members this small would
                  swap it for a weaker structure that is harder to inspect
                  and to clear of powder.

Printing
--------
The mounting face lies on the build plate, with the pin axis level. No face
overhangs more than 45 deg. On 0.5 mm voxels, every voxel rests on one of the
five below it, apart from about 50 mm^2 of short crowns, each bridging under
2 mm, and two single-voxel downward tips under the clevis arms. There are no
islands and no sealed pockets, so the powder drains. The pin bore prints as a
45 deg teardrop inscribed in the finished bore and is bored out to size. The
bolt holes print STOCK (0.5 mm) undersize and are reamed. `machined=False`
gives the part as printed. Below FOOT (1.5 mm) the section runs straight down
to the plate, so the first layers have no lip.

Numbers and assumptions
-----------------------
    loads       the challenge's, applied one at a time as limit loads: 8000 lbf
                up, 8500 lbf horizontal (along x), 9500 lbf at 42 deg from
                vertical, and a 5000 lb in torsion about x (a couple on the two
                arms). Each pin load acts on the half of the bores the pin
                bears on, spread evenly. Their directions in the bracket's
                frame are representative: the challenge's drawing isn't public
                in full.
    geometry    representative, not the challenge's model: the bolt pattern
                (120 x 72 mm), pin height (48 mm), arm size and gap, and the
                envelope. The hole size (25/64 in for a 0.375-24 bolt), the
                nut face and the 0.75 in pin follow the challenge's rules.
    supports    the bolts are rigid: the boss seats are fixed (all three
                displacements) under each nut face. The pin is rigid in the
                sense that its load is a fixed traction on the bores. Both make
                the stress singular at their edges. The peak stress reported is
                therefore the largest more than 2 voxels away from them
                (`stress_away`); the absolute voxel peaks are printed beside it
                (printed 570, machined 887 MPa).
    material    Ti-6Al-4V as the challenge gave it: yield 131 ksi (903 MPa).
                Ultimate 130 ksi (ASTM F3001 Grade 5 minimum). E 113.8 GPa,
                nu 0.342, 4.43 g/cm^3. The same material for both parts:
                HIPed printed Ti-6Al-4V meets wrought static strength, though
                not wrought fatigue (not modelled).
    allowable   min(F_ty, F_tu / 1.5) = 598 MPa at the limit loads (ultimate
                load = 1.5 x limit, FAR 25.303).
    FEA         linear elastic, 8-node voxel bricks, both parts on the same
                1.0 mm grid. It is not mesh-converged: compliance rises about
                12 % from 1.5 to 1.0 mm. The stiffness ratios move with the
                mesh, so the report gives them on 1.5 mm too. Stiffness is
                F^2 / compliance (M^2 / compliance for the torsion).
    mass        the parts' volume sampled on a 0.5 mm grid, x 4.43 g/cm^3.

This is a modelled comparison, not a qualified part. A real bracket would
also be checked for fatigue, buckling of its thin members, the bolt joint and
the pin's bending, and for the as-built surface, which would be machined at
the interfaces and, where fatigue matters, shot-peened or machined all over.

Run
---
    python Examples/Advanced/example_generative_bracket.py              # viewer
    python Examples/Advanced/example_generative_bracket.py --report     # numbers
    python Examples/Advanced/example_generative_bracket.py --render out.png [--quick]
    python Examples/Advanced/example_generative_bracket.py --stl out.stl
    (--reoptimise reruns the optimisation, ignoring the cache)

The first run optimises (about 5 minutes); after that, startup takes a few
seconds and `--report` about 1.5 minutes. Needs scipy.

Sources: the challenge (grabcad.com/challenges/ge-jet-engine-bracket-challenge);
Carter et al., "The GE aircraft engine bracket challenge: an experiment in
crowdsourcing for mechanical design concepts", SFF Symposium 2014.
"""

import hashlib
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from fluidform import Camera, CustomSDF, Material, Scene  # noqa: E402
from fluidform.physics import (  # noqa: E402
    FixedSupport, Force, LoadCase, MechanicalMaterial, analyse, optimise_topology,
)
from fluidform.physics.loads import VoxelGrid  # noqa: E402
from fluidform.physics.topology import TopologyResult  # noqa: E402

# ═══════════════════════════════════════════════════════════════════════════
#  The brief: GE's 2013 jet-engine bracket challenge
# ═══════════════════════════════════════════════════════════════════════════

IN = 25.4                  # mm
LBF = 4.4482216            # N

# Ti-6Al-4V as the challenge stated it: 131 ksi yield at 75 F (GE measured it on
# coupons built beside the parts). E, nu and density are the usual values.
TI64 = MechanicalMaterial(
    "Ti-6Al-4V (GE challenge)", youngs_modulus=113800.0, poisson_ratio=0.342, yield_strength=131 * 6.894757,
    density=4.43, process="LPBF / EBM, HIPed",
    note="Yield 131 ksi as stated in the GE challenge; UTS from ASTM F3001 Grade 5 minimum (130 ksi)",
    ultimate_strength=130 * 6.894757)
F_TY = TI64.yield_strength             # 903 MPa
F_TU = TI64.ultimate_strength          # 896 MPa
ULTIMATE_FACTOR = 1.5                  # ultimate load = 1.5 x limit load (FAR 25.303)
ALLOWABLE = min(F_TY, F_TU / ULTIMATE_FACTOR)   # MPa at the stated (limit) loads: 597

# The four load cases, as the challenge stated them, on the 0.75 in pin.
LOADS = {
    "vertical":   dict(force=8000 * LBF, angle=0.0),     # N, deg from vertical (towards +x)
    "horizontal": dict(force=8500 * LBF, angle=90.0),
    "42 deg":     dict(force=9500 * LBF, angle=42.0),
    "torsion":    dict(moment=5000 * LBF * IN),          # N mm, about the horizontal axis normal to the pin
}

# ── Interfaces (representative: the challenge's drawing isn't public in full) ──
PIN_R = 0.75 * IN / 2      # mm, the 0.75 in pin (interface 1)
HOLE_R = 0.3906 * IN / 2   # mm, 25/64 in close-clearance hole for a 0.375-24 bolt (interfaces 2-5)
NUT_FACE_R = 0.558 * IN / 2   # mm, the nut face's minimum OD (challenge rules)
BOSS_R = 11.0              # mm, bolt boss: the nut face plus 3.9 mm all round
BOSS_H = 8.0               # mm, bolt boss height (the joint's grip)
WRENCH_R = 12.0            # mm, socket clearance above each boss
BX, BZ = 60.0, 36.0        # mm, bolt pattern: x = +-BX, z = +-BZ
PIN_Y = 48.0               # mm, pin axis above the mounting face (the pin runs along z)
LUG_R = 17.0               # mm, outer radius of each clevis arm round the pin
GAP = 10.0                 # mm, half the clevis gap (20 mm for the rod end)
LUG_T = 12.0               # mm, each arm's thickness
SLOT_Y = PIN_Y - 24.0      # mm, the rod end's swing is kept clear above this, in the gap
SLOT_RC = 3.0              # mm, corner radius at the foot of the gap (a bull-nose cutter's)
ENV = (72.0, 66.0, 48.0)   # mm, design envelope: x +-72, y 0..66, z +-48
STOCK = 0.5                # mm a side left on the bolt holes for reaming

BOLTS = [(sx * BX, sz * BZ) for sx in (-1, 1) for sz in (-1, 1)]

# ── Printing ──
BUILD = "+y"               # the mounting face lies on the build plate
OVERHANG = 45.0            # deg from horizontal: the steepest ceiling that prints without support
# The pin bore runs level, so it prints as a 45 deg teardrop inscribed in the
# finished bore (its crown 0.5 mm inside it) and is bored out to size.
PIN_PRINT_R = (PIN_R - 0.5) / math.sqrt(2.0)

# ── Optimisation ──
CELL = 3.0                 # mm, voxel of the topology optimisation
FILTER = 1.6 * CELL        # mm, density filter radius: members at least ~2 x this
VOLUME_FRACTION = 0.10     # of the design space: the least (in steps of 0.01) as stiff as the baseline in
                           # every case on both 1.0 and 1.5 mm voxels (0.09 passes at 1.0 mm, not at 1.5)
ITERATIONS = 200           # a cap: it converges in about 90
EMPHASIS = {"torsion": 3.0}  # a case's weight over 1 / the baseline's compliance: torsion, else the weakest
FOOT = 1.5                 # mm: below this the design's section runs straight down to the plate (no lip)
SMOOTH = 0.35              # design voxels: the Gaussian that takes the voxel ripples off the surface

# ── The machined baseline (sized in `report`) ──
BASE_T = 8.0               # mm, base plate
BASE_W = 35.0              # mm, half width of the clevis block where it meets the plate
FILLET = 6.0               # mm, end-mill corner radius where block and plate meet
EDGE_R = 4.0               # mm, the block's vertical edges rounded

# ── Analysis ──
CHECK_CELL = 1.0           # mm, voxel of the comparison's FEA (both parts alike)


# ═══════════════════════════════════════════════════════════════════════════
#  Regions (NumPy, for the loads and the optimiser's keep and avoid masks)
# ═══════════════════════════════════════════════════════════════════════════

def _bolt_dist(P):
    """Distance in plan (x, z) to the nearest bolt axis."""
    d = np.full(len(P), np.inf)
    for bx, bz in BOLTS:
        d = np.minimum(d, np.hypot(P[:, 0] - bx, P[:, 2] - bz))
    return d


def _arm_slab(z):
    """Negative inside either clevis arm's thickness."""
    return np.maximum(np.abs(z) - (GAP + LUG_T), GAP - np.abs(z))


def _teardrop_np(x, y, r, cy, down=True):
    """2D convex hull of a circle (centre (0, cy), radius r) and a point r sqrt2
    below it (down) or above it: 45 deg flanks to a point."""
    yy = (y - cy) if down else (cy - y)
    q = np.abs(x)
    s = math.sqrt(0.5)
    # the flank: outward normal (s, -s), tangency at (r s, -r s); above it, the circle
    along = (q - r * s) * s + (yy + r * s) * s
    flank = (q * s - yy * s) - r
    return np.where(along > 0.0, np.hypot(q, yy) - r, flank)


def boss_keep(P):
    return np.maximum(_bolt_dist(P) - BOSS_R, np.maximum(-P[:, 1], P[:, 1] - BOSS_H))


def arm_keep(P):
    return np.maximum(_teardrop_np(P[:, 0], P[:, 1], LUG_R, PIN_Y), _arm_slab(P[:, 2]))


def clearance(P):
    """Negative where material may not go: a socket's room above each boss, and
    the rod end's room in the clevis gap."""
    wrench = np.maximum(_bolt_dist(P) - WRENCH_R, BOSS_H - P[:, 1])
    return np.minimum(wrench, _slot_np(P))


def _slot_np(P):
    """The clevis gap, open upwards from SLOT_Y, its foot's corners rounded SLOT_RC."""
    qx = np.abs(P[:, 2]) - (GAP - SLOT_RC)
    qy = (SLOT_Y + SLOT_RC) - P[:, 1]
    return np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - SLOT_RC


def _pin_bearing(direction, h, side=0):
    """The half of the bore surfaces the pin bears on when it pulls the bracket
    along ``direction`` (x, y): a band h either side of the bore (the voxel
    faces lie within it), in both arms (side 0) or one (+1: z > 0, -1: z < 0)."""
    d = np.asarray(direction, float) / np.linalg.norm(direction)

    def region(P):
        x, y = P[:, 0], P[:, 1] - PIN_Y
        band = np.abs(np.hypot(x, y) - PIN_R) - h
        zz = _arm_slab(P[:, 2])
        if side:
            zz = np.maximum(zz, -side * P[:, 2])
        return np.maximum(np.maximum(band, zz), -(x * d[0] + y * d[1]))
    return region


def _bolt_seats(h):
    """The rigid bolts and mounting face: each bolt's bore and the pad under its boss."""
    def region(P):
        r = _bolt_dist(P)
        bore = np.maximum(np.abs(r - HOLE_R) - h, P[:, 1] - BOSS_H)
        pad = np.maximum(r - BOSS_R, P[:, 1] - 0.5 * h)
        return np.minimum(bore, pad)
    return region


def load_cases(h=CELL, half=False):
    """The four challenge loads as ``LoadCase``s, for a voxel of h mm. Each
    pulls on the bracket through the half of the bores the pin bears on; the
    torsion is a couple, up on one arm and down on the other.

    ``half``: on the z >= 0 half of a part, with the mirror plane z = 0 as a
    symmetry plane (u_z = 0) for the three pin loads, which are symmetric in z,
    and as an antisymmetry plane (u_x = u_y = 0) for the torsion; each half
    carries half of each load."""
    fix = FixedSupport(_bolt_seats(h), name="bolts")
    plane = lambda P: P[:, 2]       # noqa: E731  (picks the faces on z = 0)
    k = 0.5 if half else 1.0
    cases = []
    for name, spec in LOADS.items():
        if "moment" in spec:
            f = spec["moment"] / (2.0 * (GAP + 0.5 * LUG_T))         # the couple across the arms' mid-planes
            items = [fix, Force(_pin_bearing((0.0, -1.0), h, +1), (0.0, -f, 0.0), name="arm +z")]
            if half:
                items.append(FixedSupport(plane, dofs="xy", name="antisymmetry"))
            else:
                items.append(Force(_pin_bearing((0.0, 1.0), h, -1), (0.0, f, 0.0), name="arm -z"))
        else:
            a = math.radians(spec["angle"])
            d = (math.sin(a), math.cos(a))
            items = [fix, Force(_pin_bearing(d, h), (k * spec["force"] * d[0], k * spec["force"] * d[1], 0.0),
                                name="pin")]
            if half:
                items.append(FixedSupport(plane, dofs="z", name="symmetry"))
        cases.append(LoadCase(name).add(*items))
    return cases


def stress_away(result, case, cells=2):
    """The peak von Mises stress more than ``cells`` voxels from a support or a
    load: where the model's rigid bolts and pin are idealisations, its
    stresses are singular (see the docstring)."""
    from scipy import ndimage
    g = result.grid
    loads = case.rasterise(g)
    node = (np.abs(loads.force).sum(-1) > 0) | loads.fixed.any(-1)
    vox = np.zeros(g.shape, bool)
    nx, ny, nz = g.shape
    for i in (0, 1):
        for j in (0, 1):
            for k in (0, 1):
                vox |= node[i:i + nx, j:j + ny, k:k + nz]
    near = ndimage.binary_dilation(vox, iterations=cells)
    vm = np.where(near, np.nan, result.von_mises)
    return float(np.nanmax(vm))


# ═══════════════════════════════════════════════════════════════════════════
#  Shapes (CustomSDF: each formula in WGSL for the renderer, NumPy for the rest)
# ═══════════════════════════════════════════════════════════════════════════

def _f(v):
    return f"{float(v):.9g}"


def _hull_normal(r, cy, ax, ay):
    """Outward normal (x, y) of the right flank of the hull of a circle (centre
    (0, cy), radius r) and the point (ax, ay) below it."""
    vx, vy = ax, ay - cy
    phi = math.atan2(vy, vx)
    th = phi + math.acos(r / math.hypot(vx, vy))
    return math.cos(th), math.sin(th)


_WGSL_COMMON = """
fn PFX_hull(q0: vec2<f32>, r: f32, cy: f32, n: vec2<f32>) -> f32 {
    // the hull of a circle (centre (0, cy), radius r) and a point below it,
    // mirrored in x: a flank of outward normal n, the circle above its tangency
    let q = vec2<f32>(abs(q0.x), q0.y - cy);
    let t = vec2<f32>(-n.y, n.x);
    if (dot(q - r * n, t) > 0.0) { return length(q) - r; }
    return dot(q, n) - r;
}
fn PFX_slab(v: f32, lo: f32, hi: f32) -> f32 { return max(lo - v, v - hi); }
fn PFX_bolts(p: vec3<f32>) -> f32 {
    var d = 1e9;
    for (var i = 0; i < 4; i = i + 1) {
        let sx = select(-1.0, 1.0, (i & 1) == 1);
        let sz = select(-1.0, 1.0, (i & 2) == 2);
        d = min(d, length(p.xz - vec2<f32>(sx * BX, sz * BZ)));
    }
    return d;
}
fn PFX_slot(p: vec3<f32>) -> f32 {
    // the clevis gap, open upwards from SLOT_Y, its foot's corners rounded SLOT_RC
    let q = vec2<f32>(abs(p.z) - (GAP - SLOT_RC), (SLOT_Y + SLOT_RC) - p.y);
    return length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0) - SLOT_RC;
}
fn PFX_arms(p: vec3<f32>, r: f32, n: vec2<f32>) -> f32 {
    return max(PFX_hull(p.xy, r, PIN_Y, n), max(abs(p.z) - (GAP + LUG_T), GAP - abs(p.z)));
}
"""
for _name, _value in (("SLOT_RC", SLOT_RC), ("SLOT_Y", SLOT_Y), ("BX", BX), ("BZ", BZ), ("PIN_Y", PIN_Y),
                      ("GAP", GAP), ("LUG_T", LUG_T)):
    _WGSL_COMMON = _WGSL_COMMON.replace(_name, _f(_value))


def _hull_np(x, y, r, cy, n):
    q = np.abs(x)
    yy = y - cy
    t = (-n[1], n[0])
    along = (q - r * n[0]) * t[0] + (yy - r * n[1]) * t[1]
    return np.where(along > 0.0, np.hypot(q, yy) - r, q * n[0] + yy * n[1] - r)


def _arms_np(P, r, n):
    return np.maximum(_hull_np(P[:, 0], P[:, 1], r, PIN_Y, n), _arm_slab(P[:, 2]))


_TEAR_N = (math.sqrt(0.5), -math.sqrt(0.5))     # a 45 deg flank down to a point


class DesignSpace(CustomSDF):
    """Where the bracket may be: the envelope, less the pin bore and the bolt
    holes; ``half``: only its z >= 0 half (the optimisation's model)."""

    HELPERS = _WGSL_COMMON
    LIPSCHITZ = 1.0

    def __init__(self, half=False, **kw):
        super().__init__(**kw)
        self.half = bool(half)
        self.WGSL = f"""
    let bx = abs(p - vec3<f32>(0.0, {_f(ENV[1] / 2)}, 0.0)) - vec3<f32>({_f(ENV[0])}, {_f(ENV[1] / 2)}, {_f(ENV[2])});
    var d = length(max(bx, vec3<f32>(0.0))) + min(max(bx.x, max(bx.y, bx.z)), 0.0);
    d = max(d, -(length(p.xy - vec2<f32>(0.0, {_f(PIN_Y)})) - {_f(PIN_R)}));
    {"d = max(d, -p.z);" if half else ""}
    return max(d, -(PFX_bolts(p) - {_f(HOLE_R)}));"""

    def sdf_numpy(self, p, k):
        b = np.abs(p - [0.0, ENV[1] / 2, 0.0]) - [ENV[0], ENV[1] / 2, ENV[2]]
        d = np.linalg.norm(np.maximum(b, 0.0), axis=1) + np.minimum(b.max(axis=1), 0.0)
        d = np.maximum(d, -(np.hypot(p[:, 0], p[:, 1] - PIN_Y) - PIN_R))
        if self.half:
            d = np.maximum(d, -p[:, 2])
        return np.maximum(d, -(_bolt_dist(p) - HOLE_R))

    def sdf_bounds(self):
        return (-ENV[0], 0.0, 0.0 if self.half else -ENV[2]), (ENV[0], ENV[1], ENV[2])


class PrintedBracket(CustomSDF):
    """The optimised bracket: the topology's distance field (input 0), clipped
    clear of the socket and rod-end room, with the interfaces drawn exactly on
    it: the four bolt bosses and the two clevis arms (teardrops pointing down,
    so they print). ``machined`` False: the part as printed (pin bore a
    teardrop inscribed in the finished bore, bolt holes STOCK undersize); True:
    as finished (bores to size). ``cut``: drop the z > 0 half, to show inside."""

    HELPERS = _WGSL_COMMON
    LIPSCHITZ = 1.05           # the topology field is a sampled distance, interpolated trilinearly

    def __init__(self, topo, machined=True, cut=False, **kw):
        super().__init__(**kw)
        self.topo, self.machined, self.cut = topo, bool(machined), bool(cut)
        pin = (f"length(p.xy - vec2<f32>(0.0, {_f(PIN_Y)})) - {_f(PIN_R)}" if machined else
               f"PFX_hull(vec2<f32>(p.x, {_f(2 * PIN_Y)} - p.y), {_f(PIN_PRINT_R)}, {_f(PIN_Y)}, "
               f"vec2<f32>({_f(_TEAR_N[0])}, {_f(_TEAR_N[1])}))")
        hole_r = HOLE_R if machined else HOLE_R - STOCK
        self.WGSL = f"""
    let tn = vec2<f32>({_f(_TEAR_N[0])}, {_f(_TEAR_N[1])});
    let wrench = max(PFX_bolts(p) - {_f(WRENCH_R)}, {_f(BOSS_H)} - p.y);
    var d = max(PFX_in0(vec3<f32>(p.x, max(p.y, {_f(FOOT)}), p.z)), -min(wrench, PFX_slot(p)));
    let boss = max(PFX_bolts(p) - {_f(BOSS_R)}, max(-p.y, p.y - {_f(BOSS_H)}));
    d = min(d, min(boss, PFX_arms(p, {_f(LUG_R)}, tn)));
    d = max(d, -p.y);
    d = max(d, -({pin}));
    d = max(d, -(PFX_bolts(p) - {_f(hole_r)}));
    {"d = max(d, -p.z);" if cut else ""}
    return d;"""

    def sdf_inputs(self):
        return (self.topo,)

    def sdf_numpy(self, p, k, topo):
        y = p[:, 1]
        d = np.maximum(topo(np.stack([p[:, 0], np.maximum(p[:, 1], FOOT), p[:, 2]], 1)), -clearance(p))
        d = np.minimum(d, np.minimum(boss_keep(p), _arms_np(p, LUG_R, _TEAR_N)))
        d = np.maximum(d, -y)
        if self.machined:
            pin = np.hypot(p[:, 0], y - PIN_Y) - PIN_R
            hole_r = HOLE_R
        else:
            pin = _hull_np(p[:, 0], 2 * PIN_Y - y, PIN_PRINT_R, PIN_Y, _TEAR_N)
            hole_r = HOLE_R - STOCK
        d = np.maximum(d, -pin)
        d = np.maximum(d, -(_bolt_dist(p) - hole_r))
        if self.cut:
            d = np.maximum(d, -p[:, 2])
        return d

    def sdf_bounds(self):
        lo, hi = self.topo.aabb_hint()
        lo = np.maximum(np.minimum(lo, [-BX - BOSS_R, 0.0, -BZ - BOSS_R]), [-ENV[0], 0.0, -ENV[2]])
        hi = np.minimum(np.maximum(hi, [BX + BOSS_R, PIN_Y + LUG_R, BZ + BOSS_R]), [ENV[0], ENV[1], ENV[2]])
        if self.cut:
            hi[2] = 0.0
        return tuple(float(v) for v in lo), tuple(float(v) for v in hi)


class MachinedBracket(CustomSDF):
    """The baseline, milled from billet on a 3-axis machine: a base plate
    (``base_t`` thick, rounded round the bolt bosses, which stand BOSS_H
    tall), a clevis block (the hull
    of the arms' round ends and a foot ``2 base_w`` long on the plate, filleted
    FILLET into it, its vertical edges rounded EDGE_R), the clevis slot milled down to SLOT_Y, spot faces for the
    nuts down to BOSS_H, and the same bores. ``cut`` as for the printed part."""

    HELPERS = _WGSL_COMMON
    LIPSCHITZ = 1.0

    def __init__(self, base_t=BASE_T, base_w=BASE_W, cut=False, **kw):
        super().__init__(**kw)
        self.base_t, self.base_w, self.cut = float(base_t), float(base_w), bool(cut)
        self.n = _hull_normal(LUG_R, PIN_Y, self.base_w, 0.0)
        self.WGSL = f"""
    let q = abs(p.xz) - vec2<f32>({_f(BX)}, {_f(BZ)});
    let plan = length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0) - {_f(BOSS_R)};
    let boss = max(PFX_bolts(p) - {_f(BOSS_R)}, max(-p.y, p.y - {_f(BOSS_H)}));
    let plate = min(max(plan, max(-p.y, p.y - {_f(self.base_t)})), boss);
    let e = vec2<f32>(PFX_hull(p.xy, {_f(LUG_R)}, {_f(PIN_Y)}, vec2<f32>({_f(self.n[0])}, {_f(self.n[1])})),
                      abs(p.z) - {_f(GAP + LUG_T)}) + {_f(EDGE_R)};
    let block = max(length(max(e, vec2<f32>(0.0))) + min(max(e.x, e.y), 0.0) - {_f(EDGE_R)}, -p.y);
    let h = max({_f(FILLET)} - abs(plate - block), 0.0) / {_f(FILLET)};
    var d = min(plate, block) - h * h * {_f(FILLET / 4)};
    d = max(d, max(-p.y, max(plan, p.y - {_f(ENV[1])})) );
    let spot = max(PFX_bolts(p) - {_f(WRENCH_R)}, {_f(BOSS_H)} - p.y);
    d = max(d, -min(spot, PFX_slot(p)));
    d = max(d, -(length(p.xy - vec2<f32>(0.0, {_f(PIN_Y)})) - {_f(PIN_R)}));
    d = max(d, -(PFX_bolts(p) - {_f(HOLE_R)}));
    {"d = max(d, -p.z);" if cut else ""}
    return d;"""

    def sdf_numpy(self, p, k):
        x, y, z = p[:, 0], p[:, 1], p[:, 2]
        qx, qz = np.abs(x) - BX, np.abs(z) - BZ
        plan = np.hypot(np.maximum(qx, 0), np.maximum(qz, 0)) + np.minimum(np.maximum(qx, qz), 0) - BOSS_R
        plate = np.minimum(np.maximum(plan, np.maximum(-y, y - self.base_t)), boss_keep(p))
        ex = _hull_np(x, y, LUG_R, PIN_Y, self.n) + EDGE_R
        ez = np.abs(z) - (GAP + LUG_T) + EDGE_R
        block = np.hypot(np.maximum(ex, 0), np.maximum(ez, 0)) + np.minimum(np.maximum(ex, ez), 0) - EDGE_R
        block = np.maximum(block, -y)
        h = np.maximum(FILLET - np.abs(plate - block), 0.0) / FILLET
        d = np.minimum(plate, block) - h * h * (FILLET / 4)
        d = np.maximum(d, np.maximum(-y, np.maximum(plan, y - ENV[1])))
        spot = np.maximum(_bolt_dist(p) - WRENCH_R, BOSS_H - y)
        d = np.maximum(d, -np.minimum(spot, _slot_np(p)))
        d = np.maximum(d, -(np.hypot(x, y - PIN_Y) - PIN_R))
        d = np.maximum(d, -(_bolt_dist(p) - HOLE_R))
        if self.cut:
            d = np.maximum(d, -z)
        return d

    def sdf_bounds(self):
        hi_z = 0.0 if self.cut else BZ + BOSS_R
        return (-BX - BOSS_R, 0.0, -BZ - BOSS_R), (BX + BOSS_R, PIN_Y + LUG_R, hi_z)


# ═══════════════════════════════════════════════════════════════════════════
#  The optimisation, cached
# ═══════════════════════════════════════════════════════════════════════════

def cache_dir() -> Path:
    return Path(os.environ.get("FLUIDFORM_DATA") or Path.home() / ".cache" / "fluidform")


def _design_key():
    """A hash of everything the optimisation depends on: a stale cache is never read."""
    spec = dict(loads=LOADS, pin=PIN_R, hole=HOLE_R, boss=(BOSS_R, BOSS_H, WRENCH_R), bolts=(BX, BZ),
                arms=(PIN_Y, LUG_R, GAP, LUG_T), slot=(SLOT_Y, SLOT_RC), env=ENV, build=BUILD, cell=CELL,
                filter=FILTER, vf=VOLUME_FRACTION, it=ITERATIONS, E=TI64.youngs_modulus, nu=TI64.poisson_ratio,
                base=(BASE_T, BASE_W, FILLET, EDGE_R), emphasis=EMPHASIS, version=1)
    return hashlib.sha1(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:12]


def cache_path() -> Path:
    return cache_dir() / f"generative_bracket_{_design_key()}.npz"


def optimise(verbose=True):
    """Run the topology optimisation on the half model (a few minutes): the
    stiffest bracket, for the four load cases together, that fills
    VOLUME_FRACTION of the design space and prints without support."""
    space = DesignSpace(half=True)
    cases = load_cases(CELL, half=True)
    # Each case weighs 1 / the machined baseline's compliance in it (same
    # voxels, whole part), so the objective is the sum of the printed part's
    # compliances relative to the baseline's: what matching its stiffness in
    # every case asks for. Even so the torsion comes out the weakest (0.99x
    # at 10 %, the others up to 2x), so EMPHASIS weighs it 3x.
    base = MachinedBracket()
    base.mechanical = TI64
    weights = [EMPHASIS.get(c.name, 1.0) / analyse(base, c, cell=CELL, tol=1e-6).compliance for c in load_cases(CELL)]
    if verbose:
        print(f"  optimising: {len(cases)} load cases at {CELL} mm voxels, {VOLUME_FRACTION:.0%} of the space, "
              f"printable along {BUILD} (a few minutes) ...", flush=True)

    def progress(it, rho, info):
        if verbose and it % 10 == 0:
            print(f"    iteration {it:3d}: weighted compliance {info['compliance']:.4g}, "
                  f"sharpness {info['beta']:g}", flush=True)

    return optimise_topology(space, cases, TI64, volume_fraction=VOLUME_FRACTION, cell=CELL, filter_radius=FILTER,
                             keep=[boss_keep, arm_keep], avoid=clearance, keep_loaded=False, build_direction=BUILD,
                             weights=weights, iterations=ITERATIONS, callback=progress)


def _mirror(a, grid_origin, cell):
    """The half model's (nx, ny, nz) array mirrored about z = 0 into the whole part's."""
    full = np.concatenate([a[:, :, ::-1], a], axis=2)
    origin = np.array(grid_origin, float)
    origin[2] = -a.shape[2] * float(cell[2])
    return full, origin


def topology(rerun=False, verbose=True) -> TopologyResult:
    """The optimised design for the whole part (mirrored from the half model),
    from the cache next to the user's other FluidForm data, or optimised now
    (and cached) when there is none."""
    path = cache_path()
    if path.exists() and not rerun:
        z = np.load(path)
        grid = VoxelGrid(z["solid"], z["origin"], z["cell"])
        hist = [{"compliance": float(c), "volume": float(v), "change": 0.0, "compliances": list(cc)}
                for c, v, cc in zip(z["compliance"], z["volume"], z["compliances"])]
        return TopologyResult(z["density"], grid, TI64, None, hist, VOLUME_FRACTION, bool(z["converged"]),
                              float(z["seconds"]), BUILD, None, z["smooth"])
    r = optimise(verbose)
    if abs(r.grid.origin[2]) > 1e-6:
        raise RuntimeError("the half model's grid should start on the mirror plane")
    dens, origin = _mirror(r.density, r.grid.origin, r.grid.cell)
    smooth, _ = _mirror(r.smooth_density, r.grid.origin, r.grid.cell)
    solid, _ = _mirror(r.grid.solid, r.grid.origin, r.grid.cell)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, density=dens, smooth=smooth, solid=solid, origin=origin, cell=r.grid.cell,
                        compliance=[h["compliance"] for h in r.history], volume=[h["volume"] for h in r.history],
                        compliances=[h["compliances"] for h in r.history], converged=r.converged,
                        seconds=r.seconds)
    os.replace(tmp, path)
    if verbose:
        print(f"  {r.summary()}; cached in {path}", flush=True)
    return topology(verbose=False)


# ═══════════════════════════════════════════════════════════════════════════
#  The parts, and the comparison
# ═══════════════════════════════════════════════════════════════════════════

TITANIUM = dict(color=(0.47, 0.45, 0.43), alpha=1.0, metallic=1.0, roughness=0.42, ior=1.5)


def _backend():
    try:
        from fluidform.ir import wgsl_run
        return "wgsl" if wgsl_run.available() else "numpy"
    except Exception:
        return "numpy"


def topology_shape(topo=None):
    """The optimised density's 0.5 level set as a distance field (smoothed
    half a design voxel, which takes out the projection's voxel ripples)."""
    topo = topo or topology()
    return topo.to_object(smooth=SMOOTH, one_piece=True, printable=True, name="Topology")


def build_parts(topo=None, machined=True, cut=False):
    """(printed bracket, machined baseline), with their materials."""
    shape = topology_shape(topo)
    printed = PrintedBracket(shape, machined=machined, cut=cut, name="Printed bracket")
    baseline = MachinedBracket(cut=cut, name="Machined baseline")
    for part in (printed, baseline):
        part.mechanical = TI64
    printed.material = Material(**TITANIUM)
    baseline.material = Material(color=(0.70, 0.74, 0.80), alpha=0.18, metallic=0.0, roughness=0.05, ior=1.1)
    return printed, baseline


def solid_volume(part, step=0.5):
    """mm^3, by sampling the part at ``step`` mm (voxel centres)."""
    lo, hi = map(np.asarray, part.sdf_bounds())
    axes = [np.arange(lo[a] + 0.5 * step, hi[a], step) for a in range(3)]
    backend, inside = _backend(), 0
    for x in axes[0]:
        P = np.stack(np.meshgrid([x], axes[1], axes[2], indexing="ij"), -1).reshape(-1, 3)
        inside += int((np.asarray(part.evaluate(P, backend=backend)) < 0.0).sum())
    return inside * step ** 3


def stiffness(name, compliance):
    """The load case's stiffness from its compliance C = F u: F^2 / C (N/mm),
    or M^2 / C for the torsion (N mm/rad). u is the work-conjugate deflection:
    the mean movement of the bearing surfaces along the load."""
    spec = LOADS[name]
    q = spec["moment"] if "moment" in spec else spec["force"]
    return q * q / compliance


def assess(part, cell=CHECK_CELL):
    """Each load case on ``part`` at ``cell`` mm voxels: compliance, stiffness,
    the peak von Mises stress away from the rigid bolts and pin, the absolute
    peak and the 99.9th percentile."""
    out = {}
    for case in load_cases(cell):
        r = analyse(part, case, cell=cell, tol=1e-6)
        out[case.name] = dict(compliance=r.compliance, k=stiffness(case.name, r.compliance),
                              peak=stress_away(r, case), max=r.max_von_mises, p999=r.percentile_von_mises(99.9),
                              converged=r.converged)
    return out


def compare(topo=None, cell=CHECK_CELL, coarse=1.5 * CHECK_CELL):
    """The printed bracket against the machined one, both on the same voxel
    FEA at ``cell`` mm: mass, stiffness and peak stress per load case."""
    topo = topo or topology()
    printed, baseline = build_parts(topo)
    c = {"cell": cell, "topology": topo}
    for key, part in (("printed", printed), ("baseline", baseline)):
        vol = solid_volume(part)
        c[key] = dict(volume=vol, mass=vol * TI64.density * 1e-3, cases=assess(part, cell))
    p, b = c["printed"], c["baseline"]
    c["mass_ratio"] = b["mass"] / p["mass"]
    c["stiffness_ratio"] = {n: p["cases"][n]["k"] / b["cases"][n]["k"] for n in LOADS}
    c["min_stiffness_ratio"] = min(c["stiffness_ratio"].values())
    c["peak"] = {k: max(v["peak"] for v in c[k]["cases"].values()) for k in ("printed", "baseline")}
    # The same comparison on voxels half as big again: how much the stiffness
    # ratios move with the mesh (bricks are too stiff in bending when a member
    # is only a few voxels thick, and the printed part's members are thinner)
    if coarse:
        cp, cb = assess(printed, coarse), assess(baseline, coarse)
        c["coarse"] = {"cell": coarse, "ratio": {n: cp[n]["k"] / cb[n]["k"] for n in LOADS}}
    return c


def print_report(c):
    p, b = c["printed"], c["baseline"]
    topo = c["topology"]
    print(f"Ti-6Al-4V engine bracket (GE 2013 challenge loads): topology-optimised and printed, vs machined from "
          f"billet; voxel FEA at {c['cell']} mm, both alike")
    print(f"  optimisation: {topo.iterations} iterations ({'converged' if topo.converged else 'stopped'}), "
          f"{topo.seconds:.0f} s at {CELL} mm voxels, half model, {VOLUME_FRACTION:.0%} of the design space")
    print(f"  mass          printed {p['mass']:7.0f} g   machined {b['mass']:7.0f} g   "
          f"-> {c['mass_ratio']:.2f}x lighter")
    print(f"  allowable     {ALLOWABLE:.0f} MPa at the challenge (limit) loads: min(F_ty {F_TY:.0f}, "
          f"F_tu {F_TU:.0f} / {ULTIMATE_FACTOR})")
    print(f"  {'load case':12s} {'stiffness: printed':>20s} {'machined':>10s} {'ratio':>6s}   "
          f"{'peak stress: printed':>21s} {'machined':>9s}  (MPa, >= 2 voxels from bolts and pin)")
    for n in LOADS:
        pc, bc = p["cases"][n], b["cases"][n]
        unit, scale = ("kN m/rad", 1e-6) if "moment" in LOADS[n] else ("kN/mm", 1e-3)
        print(f"  {n:12s} {pc['k'] * scale:11.1f} {unit:8s} {bc['k'] * scale:10.1f} {c['stiffness_ratio'][n]:6.2f}   "
              f"{pc['peak']:21.0f} {bc['peak']:9.0f}")
    print(f"  peak stress   printed {c['peak']['printed']:.0f} MPa ({c['peak']['printed'] / ALLOWABLE:.0%} of the "
          f"allowable), machined {c['peak']['baseline']:.0f} MPa ({c['peak']['baseline'] / ALLOWABLE:.0%})")
    worst = {k: max(v["max"] for v in c[k]["cases"].values()) for k in ("printed", "baseline")}
    print(f"  (absolute voxel peaks, at the edges of the rigid bolts and pin, where the model is singular: "
          f"printed {worst['printed']:.0f}, machined {worst['baseline']:.0f} MPa)")
    same = "at least as stiff in every case" if c["min_stiffness_ratio"] >= 1.0 else "NOT as stiff in every case"
    print(f"  -> {c['mass_ratio']:.2f}x lighter, {same} (weakest {c['min_stiffness_ratio']:.2f}x), "
          f"both under the allowable" if max(c["peak"].values()) <= ALLOWABLE else "  -> over the allowable")
    if "coarse" in c:
        r = c["coarse"]["ratio"]
        print(f"  mesh check, at {c['coarse']['cell']:g} mm voxels the stiffness ratios are "
              + ", ".join(f"{n} {v:.2f}" for n, v in r.items()))


# ═══════════════════════════════════════════════════════════════════════════
#  Scene, render, export
# ═══════════════════════════════════════════════════════════════════════════

class Pin(CustomSDF):
    """The 0.75 in pin through the clevis (a reference, not part of the bracket)."""

    LIPSCHITZ = 1.0
    WGSL = f"""
    let q = vec2<f32>(length(p.xy - vec2<f32>(0.0, {_f(PIN_Y)})) - {_f(PIN_R - 0.05)},
                      abs(p.z) - {_f(GAP + LUG_T + 6)});
    return length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0);"""

    def sdf_numpy(self, p, k):
        qx = np.hypot(p[:, 0], p[:, 1] - PIN_Y) - (PIN_R - 0.05)
        qy = np.abs(p[:, 2]) - (GAP + LUG_T + 6)
        return np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0)

    def sdf_bounds(self):
        r, h = PIN_R, GAP + LUG_T + 6
        return (-r, PIN_Y - r, -h), (r, PIN_Y + r, h)


def build_objects(topo=None, baseline_at=None):
    """The printed bracket, its pin and, ``baseline_at`` a (dx, dy, dz) offset,
    the machined baseline in glass beside it."""
    printed, baseline = build_parts(topo)
    pin = Pin(name="Pin")
    pin.material = Material(color=(0.85, 0.86, 0.88), alpha=1.0, metallic=1.0, roughness=0.12, ior=1.5)
    objs = [printed, pin]
    if baseline_at is not None:
        baseline.center = tuple(float(v) for v in baseline_at)
        objs.append(baseline)
    return objs


def _camera():
    return Camera(pos=(185.0, 135.0, 205.0), target=(-20.0, 18.0, -40.0))


def build_scene(*, res=(1280, 720), headless=False, show_controls=False, topo=None):
    return Scene(name="Generative engine bracket", res=res, camera=_camera(),
                 objects=build_objects(topo, baseline_at=(0.0, 0.0, -130.0)),
                 show_controls=show_controls, rt_enabled=False, headless=headless)


def render(path, quick=False):
    """A headless path-traced picture: the printed titanium bracket on its pin,
    the machined baseline it replaces behind it in clear glass."""
    res, spp = ((800, 500), 24) if quick else ((1600, 1000), 256)
    objs = build_objects(baseline_at=(-10.0, 0.0, -135.0))
    scene = Scene(name="Generative engine bracket", res=res, camera=_camera(), objects=objs, headless=True,
                  build_volume=None, background_color=(0.02, 0.02, 0.03), use_gradient=False)
    scene.show_bbox = False
    scene.show_floor = False
    scene.set_skylight(color=(0.8, 0.85, 0.9), intensity=0.35)
    scene.set_sun_lighting(direction=(0.5, 0.9, 0.45), color=(1.0, 0.97, 0.92), intensity=3.0)
    scene.render_mode = "full"            # metal, glass and bounced light (the window opens in "low")
    scene.save_image(path, samples=spp, bounces=6)
    print(f"  wrote {path}")


def export_stl(path, step=0.25, machined=False):
    """Mesh the bracket (as printed by default) by marching cubes at ``step`` mm and write an STL."""
    import trimesh
    from skimage import measure
    printed, _ = build_parts(machined=machined)
    lo, hi = map(np.asarray, printed.sdf_bounds())
    lo, hi = lo - 2 * step, hi + 2 * step
    shape = np.ceil((hi - lo) / step).astype(int) + 1
    axes = [lo[a] + step * np.arange(shape[a]) for a in range(3)]
    backend = _backend()
    vol = np.empty(shape, np.float32)
    for i in range(shape[0]):
        P = np.stack(np.meshgrid([axes[0][i]], axes[1], axes[2], indexing="ij"), -1).reshape(-1, 3)
        vol[i] = np.asarray(printed.evaluate(P, backend=backend), np.float32).reshape(shape[1], shape[2])
    verts, faces, _, _ = measure.marching_cubes(vol, 0.0, spacing=(step,) * 3)
    mesh = trimesh.Trimesh(verts + lo, faces[:, ::-1])
    mesh.export(path)
    print(f"  wrote {path}: {len(mesh.faces):,} triangles ({'finished' if machined else 'as printed'})")
    return mesh


if __name__ == "__main__":
    args = sys.argv[1:]

    def _opt(name):
        return args[args.index(name) + 1] if name in args else None

    topology(rerun="--reoptimise" in args)
    if "--render" in args:
        render(_opt("--render"), quick="--quick" in args)
    elif "--stl" in args:
        export_stl(_opt("--stl"))
    elif "--report" in args:
        print_report(compare())
    else:
        build_scene(show_controls=True).start()
