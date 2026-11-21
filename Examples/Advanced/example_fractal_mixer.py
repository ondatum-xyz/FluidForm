"""
Fractal Lamination Mixer Cartridge
==================================
A resin-printed (SLA/DLP) microfluidic cartridge that mixes two reagents by
multi-lamination, for a syringe-pump assay at 25 uL/min of each. Each fluid
enters through a 1/4-28 flat-bottom port and splits in two, five times over,
through a fractal distributor (`fluidform.fractal_manifold`: every port-to-jet
path the same length, Murray's-law radii) into 32 jets. The sample jets come
down into the crests of a corrugated lamination band, the reagent jets up into
its troughs. The band is a 45 deg zigzag, so the two fluids lie side by side
in 64 stripes about 1 mm wide. They mix by diffusion along a 20 mm run and
leave up a riser through a third port. All three ports are on the top face,
and four M3 holes in a base flange bolt the cartridge to a plate.

Against the conventional parts that do the same job (`compare()`):

* **Jet flow, 2.1x more uniform; arrival time, about 50x less spread.** The
  baseline is a single plenum: a flat box over the same 32 jets, fed at its
  centre (the best place to feed it), with the same jets, the same stem and the
  same hold-up as the tree's branches (51 mm^3, so 0.58 mm deep). Every jet's
  flow comes from a resistance network (below), with every channel diameter
  scattered by the printer's tolerance (Monte Carlo). As printed, the tree's jet
  flows vary by 7 % (coefficient of variation) and the plenum's by 15 %. With
  nominal geometry the tree is exactly even, while the plenum's centre jets
  take a third more than its corners (max/min 1.33). An uneven split means an
  uneven sample:reagent ratio from stripe to stripe. Fluid reaches every tree
  jet at the same moment, because every path holds the same volume and carries
  the same flow. In the plenum, the arrival time from inlet to jet (the
  time of flight, cell by cell) differs by nearly three times its mean between
  the centre and the corners, so a switch of sample or a wash smears out.
* **Mixing, 2.3x faster and 17x shorter.** The baseline is a plain T-mixer
  (an off-the-shelf 1/4-28 PEEK tee) with the same 1.5 mm outlet bore at the
  same flow. It lays the two fluids side by side once, each half the bore
  wide: 95 % mixed takes 680 s over 320 mm of tube. The cartridge's stripes are
  about a third as wide (1 mm, with a second fluid on both sides), and the wide
  band slows the flow down: 300 s over 18.5 mm. The band runs 20 mm past the
  last jets.

The cartridge is 26 x 45 x 35 mm on its flange; the fluid in it is about 0.3 mL.

How it prints
-------------
Upright, as modelled (+Y up), on its flange, with no support anywhere:

* Every ceiling inside is a 45 deg slope. The tree branches run at 45 deg.
  Every node where channels meet is a teardrop: a sphere with a 45 deg cone on
  top. That matters most in the reagent tree, which runs upward, where a round
  junction would leave a flat roof. The band's roof is a row of 45 deg
  ridges, the collector a horizontal teardrop, and every vertical bore that
  narrows above it ends in a 45 deg cone.
* Outside, the walls are vertical, the top edges are rounded and the bottom is
  the bed. No face points down.
* There are no islands, and every void opens to a port, so uncured resin
  drains and IPA flushes through all three circuits. The narrowest channel is a
  0.57 mm jet. Webs inside a circuit are at least 0.6 mm (resin's unsupported
  wall); walls between circuits, and to the outside, are at least 1 mm.

Numbers and assumptions
-----------------------
    fluids      water-like at 20 C: mu = 1.002 mPa s, rho = 998 kg/m^3; a small
                molecule's diffusivity D = 1e-9 m^2/s (a protein is ~5e-11:
                20x longer mixing)
    flow        25 uL/min of each fluid (1.5 mL/h), at 1:1
    network     Hagen-Poiseuille in every channel, R = 128 mu L / (pi d^4),
                plus Darby's 3-K fittings (Darby 2001, Chem. Eng. 108(4)): at
                these Reynolds numbers (well under 1) only the laminar K1/Re
                term matters, an extra resistance 2 K1 mu / (pi d^3). Each
                tree branch is a long-radius tee used as an elbow (K1 = 800),
                and each leaf a 45 deg long-radius elbow into its jet
                (K1 = 500). Each plenum jet is a sharp-edged entrance
                (Hooper's K1 = 160). Darby fitted K1 at higher Re, so its use
                down here is an extrapolation: a first-order network, not CFD.
    plenum      a Hele-Shaw sheet (conductance h^3 / 12 mu) over the jet grid,
                six cells per pitch, depth h set so its volume equals the
                tree's branches (0.58 mm). The jets and the stem are the same
                in both, so they cancel out of the comparison. Arrival times
                are the flux-weighted time of flight, upwind from the inlet;
                in the tree they are the sum of volume / flow along each path.
    tolerance   every channel diameter ~ N(0, 0.02 mm), independently: about
                +-0.05 mm at 2.5 sigma, typical of SLA for small holes. 400
                draws for the tree, 120 for the plenum.
    mixing      diffusion across stripes that alternate with period lambda:
                the slowest mode decays as exp(-4 pi^2 D t / lambda^2), so 95 %
                mixed (5 % of the initial contrast left) takes
                t95 = ln(20) lambda^2 / (4 pi^2 D) (Crank, The Mathematics of
                Diffusion, ch. 4). In the band, lambda = sqrt(2) x pitch: one
                sample and one reagent stripe, each crest to mid-slope and down
                the other side. In the T-mixer, the walls act as mirrors, so
                lambda = 2 x the bore. Mixing length = mean velocity x t95. The
                collector and riser count for nothing (conservative).
    ports       1/4-28 UNF flat-bottom, for 1/16 in OD tubing with flangeless
                fittings. Printed as a 5.0 mm pilot, 7.0 mm deep; drill #3
                (5.41 mm) and tap 1/4-28 to 6.5 mm after printing (0.2 mm
                radial stock). Flat seat, 1.0 mm through-hole. Check the
                fitting maker's port drawing before you tap.
    mounting    four M3 clearance holes, 3.4 mm (ISO 273 medium), in a 3 mm
                flange.
    resin       clear (about 1.18 g/cm^3). The minimums are from Formlabs'
                design guide: 0.6 mm unsupported wall, 0.5 mm channel.

Run:
    python Examples/Advanced/example_fractal_mixer.py              # interactive, front half cut away
    python Examples/Advanced/example_fractal_mixer.py --report     # the comparison only
    python Examples/Advanced/example_fractal_mixer.py --render mixer.png [--samples 256]
    python Examples/Advanced/example_fractal_mixer.py --stl mixer.stl
"""

import math
import sys
from dataclasses import dataclass

import numpy as np
import taichi as ti

from fluidform.custom_sdf import CustomSDF
from fluidform.fractal_manifold import FractalTreeSpec
from fluidform.geometry_object import Material
from fluidform.scene_renderer import BuildVolume, Camera, Scene

# ── Process, fluids, standards ───────────────────────────────────────────────
OVERHANG = 45.0          # deg from horizontal: the steepest overhang that prints unsupported
WALL_MIN = 0.6           # mm, least web inside one circuit (resin, unsupported)
WALL_SEAL = 1.0          # mm, least wall between circuits and to the outside
CHANNEL_MIN = 0.5        # mm, least channel (resin drains)
MU = 1.002e-3            # Pa s, water at 20 C
RHO = 998.0              # kg/m^3
D_SMALL = 1.0e-9         # m^2/s, a small molecule in water
FLOW_UL_MIN = 25.0       # uL/min of each fluid
SIGMA_D = 0.02           # mm, 1-sigma print scatter on a channel diameter
RHO_RESIN = 1.18         # g/cm^3, clear resin
MIX_MARGIN = 1.1         # band run = 1.1 x the 95 % mixing length

# Darby 3-K laminar coefficients K1 (the K1/Re term; the others are negligible here)
K1_TREE_SPLIT = 800.0    # long-radius tee used as an elbow: a smooth Y
K1_LEAF_BEND = 500.0     # 45 deg long-radius elbow: branch into jet
K1_SHARP_ENTRY = 160.0   # sharp-edged entrance (Hooper 2-K): plenum into jet

# 1/4-28 UNF flat-bottom port (check against the fitting maker's drawing)
PORT_PILOT_D = 5.0       # printed; drill #3 = 5.41 mm, then tap
PORT_TAP_DRILL_D = 5.41
PORT_DEPTH = 7.0         # pilot depth (thread to 6.5 mm)
PORT_THRU_D = 1.0        # through-hole below the flat seat (tubing ID)
PORT_SPACING = 12.0      # mm, least centre-to-centre (fitting heads ~10 mm)
M3_CLEAR_D = 3.4         # ISO 273 medium

SAMPLE_GLASS = dict(color=(0.88, 0.10, 0.18), ior=1.33)
REAGENT_GLASS = dict(color=(0.08, 0.30, 0.92), ior=1.33)
MIXED_GLASS = dict(color=(0.55, 0.15, 0.85), ior=1.33)
BODY_GLASS = dict(color=(0.86, 0.90, 0.93), ior=1.50, alpha=0.16)

SQ2 = math.sqrt(2.0)


def _glass(color, ior, alpha=0.3) -> Material:
    return Material(color=ti.Vector(list(color)), alpha=alpha, metallic=0.0, roughness=0.0, ior=ior)


# ── Design ───────────────────────────────────────────────────────────────────
@dataclass
class MixerDesign:
    """Every dimension in mm. +Y is up (the print direction); the band's crests
    are at y = 0, the flow runs along +Z down the band."""
    tree: FractalTreeSpec
    pitch: float           # jet pitch along X: crest to crest
    gap: float             # band thickness, vertical
    h_t: float             # leaf node to crest (sample) or trough (reagent): the jet
    xs0: float             # x of a crest (a sample jet column)
    bx: float              # band half-width along X (centred on x = 0)
    bz0: float             # band's closed end
    bz1: float             # band's open end: the collector's axis
    y_col: float           # collector axis
    r_col: float
    r_riser: float         # outlet riser
    sample_xz: tuple       # sample tree centre
    reagent_xz: tuple
    s_root: float          # sample tree's first split
    r_root: float          # reagent tree's first split
    stem_top: float        # top of the sample stem and both risers (where the crowns start)
    y_run: float           # reagent feed run axis
    z_riser: float         # reagent riser
    y_seat: float          # port flat seats
    y_top: float           # top face
    y_bed: float
    body_lo: tuple         # (x, z) of the upper block
    body_hi: tuple
    flange_hx: float
    flange_t: float
    hole_dx: float
    hole_dz: float
    corner_r: float
    top_r: float
    flow_ul_min: float = FLOW_UL_MIN

    @property
    def ports(self) -> dict:
        """Port centres (x, z) on the top face."""
        return {"sample": self.sample_xz, "reagent": (self.reagent_xz[0], self.z_riser),
                "outlet": (0.0, self.bz1)}

    def sample_jets(self) -> np.ndarray:
        return self.tree.tube_positions() + np.asarray(self.sample_xz)

    def reagent_jets(self) -> np.ndarray:
        return self.tree.tube_positions() + np.asarray(self.reagent_xz)


def design(levels: int = 5, pitch: float = 1.4, stem_d: float = 1.8, gap: float = 1.2, h_t: float = 1.6,
           flow_ul_min: float = FLOW_UL_MIN, outlet_d: float = 1.5) -> MixerDesign:
    if levels < 2:
        raise ValueError("the staggered banks need at least two levels (a grid, not a row)")
    tree = FractalTreeSpec(levels=levels, inlet_diameter=stem_d, width=pitch * (2 ** ((levels + 1) // 2) - 1),
                           branch_angle_deg=OVERHANG, tube_length=2.0 * h_t, inlet_length=1.5, blend=0.0,
                           mirror=False)
    px, pz = tree.tube_pitch
    hx_t, hz_t = tree.half_extent
    r_s, r_t = tree.stem_radius, tree.tube_radius
    # Sample tree a quarter pitch to -X/-Z, reagent a quarter to +X/+Z: the reagent
    # jets land on the troughs, half a pitch from the crests.
    sxz, rxz = (-0.25 * px, -0.25 * pz), (0.25 * px, 0.25 * pz)
    jet_x = hx_t + 0.25 * px                       # outermost jet centre, |x|
    jet_z = hz_t + 0.25 * pz
    bx = jet_x + r_t + 0.05
    bz0 = -(jet_z + r_t + 0.7)
    drop = sum(tree.drops)
    s_root = h_t + drop
    r_root = -(0.5 * px + gap + h_t + drop)
    stem_top = s_root + tree.inlet_length
    y_run = r_root - tree.inlet_length
    # Mixing run: long enough for the last stripes to reach 95 % at the design flow.
    lam = SQ2 * px
    t95 = math.log(20.0) * (lam * 1e-3) ** 2 / (4.0 * math.pi ** 2 * D_SMALL)
    u = 2.0 * flow_ul_min * 1e-9 / 60.0 / (gap * 2.0 * bx * 1e-6)
    bz1 = jet_z + MIX_MARGIN * u * t95 * 1e3
    r_col = 0.5 * (0.5 * px + gap) + 0.25           # covers the band's height with a little floor below
    y_col = -0.5 * (0.5 * px + gap)
    crown_thru = r_s * SQ2 - 0.5 * PORT_THRU_D     # where the crown is as narrow as the through-hole
    y_seat = stem_top + crown_thru + 1.0
    y_top = y_seat + PORT_DEPTH
    y_bed = y_run - r_s - 1.2
    z_riser = sxz[1] - PORT_SPACING
    pr = 0.5 * PORT_PILOT_D
    edge = pr + 2.0                                # port pilot to the outside
    body_lo = (-(bx + 1.4), z_riser - edge)
    body_hi = (bx + 1.4, bz1 + edge)
    hx_b = body_hi[0]
    flange_hx = hx_b + 6.0
    return MixerDesign(tree=tree, pitch=px, gap=gap, h_t=h_t, xs0=sxz[0] + tree.tube_positions()[:, 0].min(),
                       bx=bx, bz0=bz0, bz1=bz1, y_col=y_col, r_col=r_col, r_riser=0.5 * outlet_d,
                       sample_xz=sxz, reagent_xz=rxz, s_root=s_root, r_root=r_root, stem_top=stem_top,
                       y_run=y_run, z_riser=z_riser, y_seat=y_seat, y_top=y_top, y_bed=y_bed,
                       body_lo=body_lo, body_hi=body_hi, flange_hx=flange_hx, flange_t=3.0,
                       hole_dx=hx_b + 3.0, hole_dz=0.5 * (body_hi[1] - body_lo[1]) - 4.0,
                       corner_r=2.0, top_r=1.0, flow_ul_min=flow_ul_min)


# ── Parameters ───────────────────────────────────────────────────────────────
# k[0] part (0 body, 1 sample, 2 reagent, 3 mixed fluid), k[1] cutaway, k[2] cut x
LEVEL0 = 50          # per level k: L, drop, r at LEVEL0 + 3k
MAX_LEVELS = 8
N_PARAMS = LEVEL0 + 3 * MAX_LEVELS
PART = {"body": 0, "sample": 1, "reagent": 2, "mixed": 3,
        # pieces for the checks: the outside, every void (fluids and port pilots), the band
        "outer": 4, "voids": 5, "band": 6}


def pack_params(g: MixerDesign, part: str = "body", cutaway: bool = False) -> tuple:
    t = g.tree
    if t.levels > MAX_LEVELS:
        raise ValueError(f"at most {MAX_LEVELS} levels")
    k = np.zeros(N_PARAMS)
    k[0], k[1], k[2] = PART[part], float(cutaway), 0.0
    k[3:10] = (g.pitch, g.xs0, g.gap, g.bx, g.bz0, g.bz1, 0.0)
    k[10:15] = (g.y_col, g.r_col, g.r_riser, g.stem_top, 0.0)
    k[15:20] = (g.y_seat, g.y_top, 0.5 * PORT_PILOT_D, 0.5 * PORT_THRU_D, 0.0)
    k[20:24] = (g.sample_xz[0], g.sample_xz[1], g.s_root, t.stem_radius)
    k[24:29] = (g.reagent_xz[0], g.reagent_xz[1], g.r_root, g.y_run, g.z_riser)
    k[30:33] = (t.levels, g.h_t + t.tube_radius + 0.1, t.tube_radius)
    lo, hi = g.body_lo, g.body_hi
    k[33:45] = (g.y_bed, 0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), 0.5 * (hi[0] - lo[0]), 0.5 * (hi[1] - lo[1]),
                g.corner_r, g.top_r, g.flange_hx, g.flange_t, 0.5 * M3_CLEAR_D, g.hole_dx, g.hole_dz)
    for i in range(t.levels):
        k[LEVEL0 + 3 * i: LEVEL0 + 3 * i + 3] = (t.lengths[i], t.drops[i], t.radii[i])
    return tuple(float(v) for v in k)


# ── The field, in NumPy ──────────────────────────────────────────────────────
# Every void is built from shapes whose ceilings are no flatter than 45 deg, and a
# union's surface is made of its parts' surfaces, so the union prints too.

def _seg(p, b, r):
    """Capsule from the origin to b (p is (N, 3))."""
    h = np.clip((p * b).sum(1) / float(b @ b), 0.0, 1.0)
    return np.linalg.norm(p - h[:, None] * b, axis=1) - r


def _tear(rho, y, r):
    """Teardrop of revolution about a vertical axis: a sphere of radius r with a
    45 deg cone on top, apex r sqrt(2) above the centre (exact; an uneven capsule
    with the top radius 0)."""
    k = (y - rho) / SQ2
    cone = (rho + y) / SQ2 - r
    return np.where(k < 0.0, np.hypot(rho, y) - r, np.where(k > r, np.hypot(rho, y - r * SQ2), cone))


def _slab(x, lo, hi):
    return np.abs(x - 0.5 * (lo + hi)) - 0.5 * (hi - lo)


def _capped(a, b):
    return np.minimum(np.maximum(a, b), 0.0) + np.hypot(np.maximum(a, 0.0), np.maximum(b, 0.0))


def _vbore(p, x, z, y0, y1, r):
    """Vertical bore y0..y1: round bottom, a 45 deg crown on top."""
    rho = np.hypot(p[:, 0] - x, p[:, 2] - z)
    cap = np.hypot(rho, p[:, 1] - np.clip(p[:, 1], y0, y1)) - r
    return np.minimum(cap, _tear(rho, p[:, 1] - y1, r))


def _hrun(p, a, b, y, r):
    """Horizontal channel from (a.x, a.z) to (b.x, b.z) at height y with a
    teardrop section (a 45 deg crown along the top). The teardrop's field
    grows with the horizontal distance from its axis, so the distance to the
    swept shape is the teardrop's at the horizontal distance to the segment."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    q = np.stack([p[:, 0] - a[0], p[:, 2] - a[1]], 1)
    ab = b - a
    h = np.clip((q * ab).sum(1) / max(float(ab @ ab), 1e-12), 0.0, 1.0)
    rho = np.linalg.norm(q - h[:, None] * ab, axis=1)
    return _tear(rho, p[:, 1] - y, r)


def _tree(p, cx, cz, root, s, k):
    """A fractal tree from its first split down (s = +1) or up (s = -1) to its jets,
    folded at each split so it costs O(levels). Every node is a crowned sphere."""
    u = np.stack([p[:, 0] - cx, s * (p[:, 1] - root), p[:, 2] - cz], 1)
    n = int(k[30])
    d = _tear(np.hypot(u[:, 0], u[:, 2]), s * u[:, 1], k[23])
    for i in range(n):
        L, h, r = k[LEVEL0 + 3 * i], k[LEVEL0 + 3 * i + 1], k[LEVEL0 + 3 * i + 2]
        ax = 0 if i % 2 == 0 else 2
        u[:, ax] = np.abs(u[:, ax])
        step = np.zeros(3)
        step[ax], step[1] = L, -h
        d = np.minimum(d, _seg(u, step, r))
        u = u - step
        d = np.minimum(d, _tear(np.hypot(u[:, 0], u[:, 2]), s * u[:, 1], r))
    return np.minimum(d, _seg(u, np.array([0.0, -k[31], 0.0]), k[32]))


def _band(p, k):
    """The lamination band: a 45 deg zigzag, vertical thickness k[5], crests on
    the sample columns at y = 0, troughs half a pitch over at y = -pitch/2."""
    px, x0, g = k[3], k[4], k[5]
    w = p[:, 0] - x0
    w = np.abs(w - px * np.floor(w / px + 0.5))           # distance to the nearest crest column
    ceil = (p[:, 1] + w) / SQ2
    floor = (-g - w - p[:, 1]) / SQ2
    side = np.abs(p[:, 0]) - k[6]
    ends = _slab(p[:, 2], k[7], k[8])
    return np.maximum(np.maximum(ceil, floor), np.maximum(side, ends))


def components(p, k) -> dict:
    """Every piece of the cartridge's field at points p (N, 3), as a dict."""
    p = np.asarray(p, np.float64)
    r_s, r_thru, y_seat = k[23], k[18], k[15]
    top = k[13]
    band = _band(p, k)
    # Sample: stem down from its port, tree down to the crests.
    sx, sz = k[20], k[21]
    sample = np.minimum(_tree(p, sx, sz, k[22], 1.0, k), _vbore(p, sx, sz, k[22], top, r_s))
    sample = np.minimum(sample, _capped(np.hypot(p[:, 0] - sx, p[:, 2] - sz) - r_thru, _slab(p[:, 1], top, y_seat)))
    # Reagent: down a riser at the closed end, along a crowned run under the band,
    # up a stem and the tree to the troughs.
    rx, rz, rr, yr, zr = k[24], k[25], k[26], k[27], k[28]
    reagent = np.minimum(_tree(p, rx, rz, rr, -1.0, k), _vbore(p, rx, rz, yr, rr, r_s))
    reagent = np.minimum(reagent, _hrun(p, (rx, rz), (rx, zr), yr, r_s))
    reagent = np.minimum(reagent, _vbore(p, rx, zr, yr, top, r_s))
    reagent = np.minimum(reagent, _capped(np.hypot(p[:, 0] - rx, p[:, 2] - zr) - r_thru, _slab(p[:, 1], top, y_seat)))
    # Mixed: the band, a crowned collector across its open end, a riser to the outlet.
    bx, bz1, r_col = k[6], k[8], k[11]
    mixed = np.minimum(band, _hrun(p, (-bx + r_col, bz1), (bx - r_col, bz1), k[10], r_col))
    mixed = np.minimum(mixed, _vbore(p, 0.0, bz1, k[10], top, k[12]))
    mixed = np.minimum(mixed, _capped(np.hypot(p[:, 0], p[:, 2] - bz1) - r_thru, _slab(p[:, 1], top, y_seat)))
    # Port pilots (air: the fittings go here), open above the top face.
    pr, y_top = k[17], k[16]
    pocket = 1e9
    for x, z in ((sx, sz), (rx, zr), (0.0, bz1)):
        pocket = np.minimum(pocket, _capped(np.hypot(p[:, 0] - x, p[:, 2] - z) - pr, _slab(p[:, 1], y_seat, y_top + 2.0)))
    # Outside: an upper block with rounded vertical and top edges on a flange,
    # four M3 holes through the flange.
    y_bed, cx, cz, hx, hz, rc, rt, fhx, ft, hr, hdx, hdz = (k[33 + i] for i in range(12))
    qx, qz = np.abs(p[:, 0] - cx) - hx + rc, np.abs(p[:, 2] - cz) - hz + rc
    d2 = np.hypot(np.maximum(qx, 0), np.maximum(qz, 0)) + np.minimum(np.maximum(qx, qz), 0) - rc
    ea, eb = d2 + rt, p[:, 1] - y_top + rt
    block = np.hypot(np.maximum(ea, 0), np.maximum(eb, 0)) + np.minimum(np.maximum(ea, eb), 0) - rt
    block = np.maximum(block, y_bed - p[:, 1])
    fx, fz = np.abs(p[:, 0] - cx) - fhx + rc, np.abs(p[:, 2] - cz) - hz + rc
    f2 = np.hypot(np.maximum(fx, 0), np.maximum(fz, 0)) + np.minimum(np.maximum(fx, fz), 0) - rc
    flange = np.maximum(f2, _slab(p[:, 1], y_bed, y_bed + ft))
    holes = _capped(np.hypot(np.abs(p[:, 0] - cx) - hdx, np.abs(p[:, 2] - cz) - hdz) - hr,
                    _slab(p[:, 1], y_bed - 1.0, y_bed + ft + 1.0))
    outer = np.maximum(np.minimum(block, flange), -holes)
    return dict(band=band, sample=sample, reagent=reagent, mixed=mixed, pocket=pocket, outer=outer)


def mixer_sdf(p, k):
    c = components(p, k)
    part = int(k[0])
    if part == 1:
        return np.maximum(c["sample"], -c["band"])
    if part == 2:
        return np.maximum(c["reagent"], -c["band"])
    if part == 3:
        return c["mixed"]
    if part == 6:
        return c["band"]
    voids = np.minimum(np.minimum(c["sample"], c["reagent"]), np.minimum(c["mixed"], c["pocket"]))
    if part == 4:
        return c["outer"]
    if part == 5:
        return voids
    body = np.maximum(c["outer"], -voids)
    if k[1] > 0.5:
        body = np.maximum(body, np.asarray(p)[:, 0] - k[2])
    return body


# ── The same field, in WGSL ──────────────────────────────────────────────────
_HELPERS = """
const PFX_SQ2: f32 = 1.4142135623730951;
fn PFX_slab(x: f32, lo: f32, hi: f32) -> f32 { return abs(x - 0.5 * (lo + hi)) - 0.5 * (hi - lo); }
fn PFX_capped(a: f32, b: f32) -> f32 { return min(max(a, b), 0.0) + length(vec2<f32>(max(a, 0.0), max(b, 0.0))); }
fn PFX_seg(p: vec3<f32>, b: vec3<f32>, r: f32) -> f32 {
    let h = clamp(dot(p, b) / dot(b, b), 0.0, 1.0);
    return length(p - h * b) - r;
}
fn PFX_tear(rho: f32, y: f32, r: f32) -> f32 {
    let k = (y - rho) / PFX_SQ2;
    if (k < 0.0) { return length(vec2<f32>(rho, y)) - r; }
    if (k > r) { return length(vec2<f32>(rho, y - r * PFX_SQ2)); }
    return (rho + y) / PFX_SQ2 - r;
}
fn PFX_vbore(p: vec3<f32>, x: f32, z: f32, y0: f32, y1: f32, r: f32) -> f32 {
    let rho = length(vec2<f32>(p.x - x, p.z - z));
    let cap = length(vec2<f32>(rho, p.y - clamp(p.y, y0, y1))) - r;
    return min(cap, PFX_tear(rho, p.y - y1, r));
}
fn PFX_hrun(p: vec3<f32>, a: vec2<f32>, b: vec2<f32>, y: f32, r: f32) -> f32 {
    let q = vec2<f32>(p.x, p.z) - a;
    let ab = b - a;
    let h = clamp(dot(q, ab) / max(dot(ab, ab), 1e-12), 0.0, 1.0);
    return PFX_tear(length(q - h * ab), p.y - y, r);
}
fn PFX_rrect(x: f32, z: f32, hx: f32, hz: f32, rc: f32) -> f32 {
    let q = vec2<f32>(abs(x) - hx + rc, abs(z) - hz + rc);
    return length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0) - rc;
}"""

# The tree reads its level table from k, so it lives in the body (helpers can't see k).
_TREE = """
    {
        var u = vec3<f32>(p.x - CX, S * (p.y - ROOT), p.z - CZ);
        var d = PFX_tear(length(u.xz), S * u.y, k[23]);
        let n = u32(k[30]);
        for (var i = 0u; i < n; i++) {
            let L = k[50u + 3u * i]; let h = k[51u + 3u * i]; let r = k[52u + 3u * i];
            var step = vec3<f32>(0.0, -h, 0.0);
            if ((i & 1u) == 0u) { u.x = abs(u.x); step.x = L; } else { u.z = abs(u.z); step.z = L; }
            d = min(d, PFX_seg(u, step, r));
            u = u - step;
            d = min(d, PFX_tear(length(u.xz), S * u.y, r));
        }
        OUT = min(d, PFX_seg(u, vec3<f32>(0.0, -k[31], 0.0), k[32]));
    }"""

_BODY = """
let r_s = k[23]; let r_thru = k[18]; let y_seat = k[15]; let top = k[13];
// band
var w = p.x - k[4];
w = abs(w - k[3] * floor(w / k[3] + 0.5));
let band = max(max((p.y + w) / PFX_SQ2, (-k[5] - w - p.y) / PFX_SQ2), max(abs(p.x) - k[6], PFX_slab(p.z, k[7], k[8])));
// sample
let sx = k[20]; let sz = k[21];
var t_s = 0.0;
""" + _TREE.replace("CX", "sx").replace("CZ", "sz").replace("ROOT", "k[22]").replace("S *", "1.0 *").replace("OUT", "t_s") + """
var sample = min(t_s, PFX_vbore(p, sx, sz, k[22], top, r_s));
sample = min(sample, PFX_capped(length(vec2<f32>(p.x - sx, p.z - sz)) - r_thru, PFX_slab(p.y, top, y_seat)));
// reagent
let rx = k[24]; let rz = k[25]; let yr = k[27]; let zr = k[28];
var t_r = 0.0;
""" + _TREE.replace("CX", "rx").replace("CZ", "rz").replace("ROOT", "k[26]").replace("S *", "-1.0 *").replace("OUT", "t_r") + """
var reagent = min(t_r, PFX_vbore(p, rx, rz, yr, k[26], r_s));
reagent = min(reagent, PFX_hrun(p, vec2<f32>(rx, rz), vec2<f32>(rx, zr), yr, r_s));
reagent = min(reagent, PFX_vbore(p, rx, zr, yr, top, r_s));
reagent = min(reagent, PFX_capped(length(vec2<f32>(p.x - rx, p.z - zr)) - r_thru, PFX_slab(p.y, top, y_seat)));
// mixed
let bx = k[6]; let bz1 = k[8]; let r_col = k[11];
var mixed = min(band, PFX_hrun(p, vec2<f32>(-bx + r_col, bz1), vec2<f32>(bx - r_col, bz1), k[10], r_col));
mixed = min(mixed, PFX_vbore(p, 0.0, bz1, k[10], top, k[12]));
mixed = min(mixed, PFX_capped(length(vec2<f32>(p.x, p.z - bz1)) - r_thru, PFX_slab(p.y, top, y_seat)));
let part = k[0];
if (part > 0.5 && part < 1.5) { return max(sample, -band); }
if (part > 1.5 && part < 2.5) { return max(reagent, -band); }
if (part > 2.5 && part < 3.5) { return mixed; }
if (part > 5.5) { return band; }
// ports
let pr = k[17]; let y_top = k[16];
let pk = PFX_slab(p.y, y_seat, y_top + 2.0);
var pocket = PFX_capped(length(vec2<f32>(p.x - sx, p.z - sz)) - pr, pk);
pocket = min(pocket, PFX_capped(length(vec2<f32>(p.x - rx, p.z - zr)) - pr, pk));
pocket = min(pocket, PFX_capped(length(vec2<f32>(p.x, p.z - bz1)) - pr, pk));
// outside
let y_bed = k[33]; let cx = k[34]; let cz = k[35]; let rc = k[38]; let rt = k[39];
let d2 = PFX_rrect(p.x - cx, p.z - cz, k[36], k[37], rc);
let e = vec2<f32>(d2 + rt, p.y - y_top + rt);
let block = max(length(max(e, vec2<f32>(0.0))) + min(max(e.x, e.y), 0.0) - rt, y_bed - p.y);
let flange = max(PFX_rrect(p.x - cx, p.z - cz, k[40], k[37], rc), PFX_slab(p.y, y_bed, y_bed + k[41]));
let holes = PFX_capped(length(vec2<f32>(abs(p.x - cx) - k[43], abs(p.z - cz) - k[44])) - k[42],
                       PFX_slab(p.y, y_bed - 1.0, y_bed + k[41] + 1.0));
let outer = max(min(block, flange), -holes);
let voids = min(min(sample, reagent), min(mixed, pocket));
if (part > 3.5 && part < 4.5) { return outer; }
if (part > 4.5) { return voids; }
var body = max(outer, -voids);
if (k[1] > 0.5) { body = max(body, p.x - k[2]); }
return body;"""


class Mixer(CustomSDF):
    """One part of the cartridge (`part`: body, sample, reagent or mixed fluid)."""
    HELPERS = _HELPERS
    WGSL = _BODY
    LIPSCHITZ = 1.0

    def __init__(self, geo: MixerDesign, part: str = "body", cutaway: bool = False, **kw):
        super().__init__(**kw)
        self.geo, self.part, self.cutaway = geo, part, cutaway

    def sdf_params(self):
        return pack_params(self.geo, self.part, self.cutaway)

    def sdf_numpy(self, p, k):
        return mixer_sdf(p, k)

    def sdf_bounds(self):
        return mixer_bounds(self.geo)


def mixer_bounds(g: MixerDesign):
    lo = (min(g.body_lo[0], -g.flange_hx) - 0.5, g.y_bed - 0.5, g.body_lo[1] - 0.5)
    hi = (max(g.body_hi[0], g.flange_hx) + 0.5, g.y_top + 0.5, g.body_hi[1] + 0.5)
    return lo, hi


def build_mixer_objects(cutaway: bool = False, **params):
    """Sample, reagent, mixed fluid and the cartridge body. Keyword arguments go to `design()`."""
    geo = design(**params)
    n = geo.tree.tube_count
    sample = Mixer(geo, "sample", name="Sample", info={"role": f"Sample: port, fractal distributor, {n} jets"})
    reagent = Mixer(geo, "reagent", name="Reagent", info={"role": f"Reagent: port, feed run, distributor, {n} jets"})
    mixed = Mixer(geo, "mixed", name="Mixed fluid", info={"role": "Lamination band, collector, outlet riser"})
    body = Mixer(geo, "body", cutaway, name="Cartridge", info={"role": "Resin-printed cartridge body"})
    sample.material = _glass(**SAMPLE_GLASS)
    reagent.material = _glass(**REAGENT_GLASS)
    mixed.material = _glass(**MIXED_GLASS)
    body.material = _glass(**BODY_GLASS)
    for o in (sample, reagent, mixed):
        o.printed = False
    return [sample, reagent, mixed, body], geo


# ── Hydraulic network: the tree against a single plenum ──────────────────────
def r_pipe(length_mm, d_mm):
    """Hagen-Poiseuille resistance, Pa s / m^3."""
    return 128.0 * MU * length_mm * 1e-3 / (math.pi * (d_mm * 1e-3) ** 4)


def r_fitting(K1, d_mm):
    """A Darby 3-K fitting's laminar term K1/Re as a resistance: 2 K1 mu / (pi d^3)."""
    return 2.0 * K1 * MU / (math.pi * (d_mm * 1e-3) ** 3)


def _vol(length_mm, d_mm):
    return math.pi * 0.25 * (d_mm * 1e-3) ** 2 * length_mm * 1e-3


def tree_jets(g: MixerDesign, q_m3s: float, rng=None, sigma=0.0):
    """Every jet's flow (m^3/s) through one tree, and the time (s) its fluid takes
    from the first split to the jet's exit (the sum of volume / flow along the
    path). Each node splits its flow in inverse proportion to the two subtrees'
    resistances; `sigma` scatters every diameter."""
    t = g.tree

    def dia(d):
        return d + (rng.normal(0.0, sigma) if rng is not None else 0.0)

    def sub(i):
        if i == t.levels:
            dj = dia(2.0 * t.tube_radius)
            return {"R": r_pipe(g.h_t, dj) + r_fitting(K1_LEAF_BEND, dj), "V": _vol(g.h_t, dj)}
        kids = []
        for _ in (0, 1):
            db = dia(2.0 * t.radii[i])
            c = sub(i + 1)
            L = math.hypot(t.lengths[i], t.drops[i])
            c["Rb"], c["Vb"] = r_pipe(L, db) + r_fitting(K1_TREE_SPLIT, db), _vol(L, db)
            kids.append(c)
        rs = [c["Rb"] + c["R"] for c in kids]
        return {"R": 1.0 / (1.0 / rs[0] + 1.0 / rs[1]), "kids": kids, "rs": rs}

    flows, times = [], []

    def split(node, q, t_in):
        if "kids" not in node:
            flows.append(q)
            times.append(t_in + node["V"] / q)
            return
        g0, g1 = 1.0 / node["rs"][0], 1.0 / node["rs"][1]
        for c, gi in zip(node["kids"], (g0, g1)):
            qc = q * gi / (g0 + g1)
            split(c, qc, t_in + c["Vb"] / qc)

    split(sub(0), q_m3s, 0.0)
    return np.array(flows), np.array(times)


def tree_jet_flows(g: MixerDesign, q_m3s: float, rng=None, sigma=0.0) -> np.ndarray:
    return tree_jets(g, q_m3s, rng, sigma)[0]


def tree_branch_volume(g: MixerDesign) -> float:
    """mm^3 in the tree's branches (not the stem or jets, which the plenum shares)."""
    t = g.tree
    return sum(2 ** (i + 1) * math.pi * t.radii[i] ** 2 * math.hypot(t.lengths[i], t.drops[i])
               for i in range(t.levels))


def plenum_depth(g: MixerDesign) -> float:
    """A plenum over the jet grid holding what the tree's branches hold."""
    nx, nz = _grid(g)
    px, pz = g.tree.tube_pitch
    return tree_branch_volume(g) / (nx * px * nz * pz)


def _grid(g: MixerDesign):
    pos = g.tree.tube_positions()
    return len(np.unique(np.round(pos[:, 0], 6))), len(np.unique(np.round(pos[:, 1], 6)))


def plenum_jets(g: MixerDesign, q_m3s: float, depth: float | None = None, rng=None, sigma=0.0,
                cells: int = 6):
    """Every jet's flow (m^3/s) from a flat plenum over the jet grid, fed at its
    centre, and the time (s) its fluid takes from the inlet to the jet's exit.
    The plenum is a Hele-Shaw sheet of `depth` (mm; default: the tree's branch
    volume) on a grid of `cells` per pitch; each jet is a sink of conductance
    1 / R_jet. The times are the flux-weighted time of flight, upwind cell by
    cell from the inlet (Shahvali et al. 2012's finite-volume form)."""
    import scipy.sparse as sp
    import scipy.sparse.linalg as sl
    h = plenum_depth(g) if depth is None else depth
    nx, nz = _grid(g)
    px, pz = g.tree.tube_pitch
    Nx, Nz = nx * cells, nz * cells
    dx, dz = px / cells, pz / cells
    sheet = (h * 1e-3) ** 3 / (12.0 * MU)
    gx, gz = sheet * dz / dx, sheet * dx / dz
    idx = np.arange(Nx * Nz).reshape(Nx, Nz)
    a, b = idx[:-1, :].ravel(), idx[1:, :].ravel()
    c, d = idx[:, :-1].ravel(), idx[:, 1:].ravel()
    ea, eb = np.concatenate([a, c]), np.concatenate([b, d])
    eg = np.concatenate([np.full(len(a), gx), np.full(len(c), gz)])
    diag = np.zeros(Nx * Nz)
    np.add.at(diag, ea, eg)
    np.add.at(diag, eb, eg)
    jets, gj, vj = [], [], []
    for i in range(nx):
        for j in range(nz):
            dj = 2.0 * g.tree.tube_radius + (rng.normal(0.0, sigma) if rng is not None else 0.0)
            jets.append(idx[i * cells + cells // 2, j * cells + cells // 2])
            gj.append(1.0 / (r_pipe(g.h_t, dj) + r_fitting(K1_SHARP_ENTRY, dj)))
            vj.append(_vol(g.h_t, dj))
    jets, gj, vj = np.array(jets), np.array(gj), np.array(vj)
    diag[jets] += gj
    n = Nx * Nz
    A = sp.csr_matrix((np.concatenate([-eg, -eg, diag]),
                       (np.concatenate([ea, eb, np.arange(n)]), np.concatenate([eb, ea, np.arange(n)]))), shape=(n, n))
    rhs = np.zeros(n)
    inlet = idx[Nx // 2, Nz // 2]
    rhs[inlet] = q_m3s
    pres = sl.spsolve(A, rhs)
    qj = pres[jets] * gj
    # Time of flight: each cell's fluid is the flux-weighted mix of what flows in,
    # aged by the cell's volume over its throughput. Cells in falling pressure order.
    f = eg * (pres[ea] - pres[eb])                        # flux a -> b (negative: b -> a)
    up = np.where(f > 0, ea, eb)
    dn = np.where(f > 0, eb, ea)
    f = np.abs(f)
    q_in = np.zeros(n)
    np.add.at(q_in, dn, f)
    q_in[inlet] += q_m3s
    vcell = dx * dz * h * 1e-9
    tau = np.zeros(n)
    acc = np.zeros(n)                                     # sum of inflow x upstream tau
    order = np.argsort(-pres)
    by_up = np.argsort(up, kind="stable")
    start = np.searchsorted(up[by_up], np.arange(n))
    stop = np.searchsorted(up[by_up], np.arange(n), side="right")
    for cell in order:
        tau[cell] = (acc[cell] + vcell) / q_in[cell]
        e = by_up[start[cell]:stop[cell]]
        np.add.at(acc, dn[e], f[e] * tau[cell])
    return qj, tau[jets] + vj / qj


def plenum_jet_flows(g: MixerDesign, q_m3s: float, **kw) -> np.ndarray:
    return plenum_jets(g, q_m3s, **kw)[0]


def _cv(q):
    return float(np.std(q) / np.mean(q))


def _spread(t):
    return float((t.max() - t.min()) / t.mean())


def uniformity(g: MixerDesign, draws_tree: int = 400, draws_plenum: int = 120, seed: int = 1) -> dict:
    """Jet flow and arrival time, tree against plenum: nominal, and as printed
    (mean over Monte Carlo draws of the diameters)."""
    q = g.flow_ul_min * 1e-9 / 60.0
    (t0, a0), (p0, b0) = tree_jets(g, q), plenum_jets(g, q)
    rng = np.random.default_rng(seed)
    tr = [tree_jets(g, q, rng, SIGMA_D) for _ in range(draws_tree)]
    pl = [plenum_jets(g, q, rng=rng, sigma=SIGMA_D) for _ in range(draws_plenum)]
    cv_t, cv_p = [_cv(x[0]) for x in tr], [_cv(x[0]) for x in pl]
    sp_t, sp_p = [_spread(x[1]) for x in tr], [_spread(x[1]) for x in pl]
    return dict(tree_nominal_cv=_cv(t0), tree_nominal_maxmin=float(t0.max() / t0.min()),
                plenum_nominal_cv=_cv(p0), plenum_nominal_maxmin=float(p0.max() / p0.min()),
                plenum_depth_mm=plenum_depth(g), tree_cv=float(np.mean(cv_t)), plenum_cv=float(np.mean(cv_p)),
                tree_cv_p95=float(np.percentile(cv_t, 95)), plenum_cv_p95=float(np.percentile(cv_p, 95)),
                ratio=float(np.mean(cv_p) / np.mean(cv_t)),
                tree_arrival_s=float(a0.mean()), plenum_arrival_s=float(b0.mean()),
                tree_nominal_spread=_spread(a0), plenum_nominal_spread=_spread(b0),
                tree_spread=float(np.mean(sp_t)), plenum_spread=float(np.mean(sp_p)),
                spread_ratio=float(np.mean(sp_p) / np.mean(sp_t)), jets=len(t0))


# ── Mixing: the band against a T-mixer ───────────────────────────────────────
def t95(lam_mm: float, diffusivity: float = D_SMALL) -> float:
    """Seconds for stripes of period lambda to reach 95 % mixed (slowest mode to 5 %)."""
    return math.log(20.0) * (lam_mm * 1e-3) ** 2 / (4.0 * math.pi ** 2 * diffusivity)


def mixing(g: MixerDesign, bore_mm: float | None = None, diffusivity: float = D_SMALL) -> dict:
    """The cartridge's band against a T-mixer of `bore_mm` (default: the outlet
    bore) at the same total flow."""
    bore = 2.0 * g.r_riser if bore_mm is None else bore_mm
    q = 2.0 * g.flow_ul_min * 1e-9 / 60.0                  # m^3/s, both fluids
    lam = SQ2 * g.pitch
    t_band = t95(lam, diffusivity)
    area = g.gap * 2.0 * g.bx                               # mm^2: the band's section
    u_band = q / (area * 1e-6) * 1e3                        # mm/s
    jet_z = float(max(np.abs(g.sample_jets()[:, 1]).max(), np.abs(g.reagent_jets()[:, 1]).max()))
    run = g.bz1 - jet_z
    lam_t = 2.0 * bore
    t_t = t95(lam_t, diffusivity)
    u_t = q / (math.pi * (0.5 * bore * 1e-3) ** 2) * 1e3
    return dict(stripes=2 * g.tree.tube_count, lam_mm=lam, stripe_mm=0.5 * lam, t95_s=t_band, u_mm_s=u_band,
                l95_mm=u_band * t_band, run_mm=run, residence_s=run / u_band, tee_bore_mm=bore, tee_t95_s=t_t,
                tee_u_mm_s=u_t, tee_l95_mm=u_t * t_t, time_ratio=t_t / t_band, length_ratio=(u_t * t_t) / (u_band * t_band),
                re_jet=RHO * (0.5 * q / g.tree.tube_count) / (math.pi * (g.tree.tube_radius * 1e-3) ** 2)
                * 2 * g.tree.tube_radius * 1e-3 / MU)


def compare(g: MixerDesign, **kw) -> dict:
    return dict(uniformity=uniformity(g, **kw), mixing=mixing(g))


def print_report(g: MixerDesign, cmp: dict | None = None) -> None:
    cmp = cmp or compare(g)
    u, m, t = cmp["uniformity"], cmp["mixing"], g.tree
    lo, hi = mixer_bounds(g)
    print(f"  Fractal lamination mixer: 2 x {t.tube_count} jets ({2 * t.tube_radius:.2f} mm) at "
          f"{g.pitch:.2f} x {t.tube_pitch[1]:.2f} mm pitch, stems {t.inlet_diameter:.1f} mm, Murray radii; "
          f"cartridge {hi[0] - lo[0] - 1:.0f} x {hi[2] - lo[2] - 1:.0f} x {g.y_top - g.y_bed:.0f} mm")
    print(f"  Jet flow at {g.flow_ul_min:g} uL/min, against a centre-fed plenum holding the same "
          f"{tree_branch_volume(g):.0f} mm^3 ({u['plenum_depth_mm']:.2f} mm deep):")
    print(f"    nominal      tree CV {100 * u['tree_nominal_cv']:.1f} % (max/min {u['tree_nominal_maxmin']:.2f}), "
          f"plenum CV {100 * u['plenum_nominal_cv']:.1f} % (max/min {u['plenum_nominal_maxmin']:.2f})")
    print(f"    as printed   tree CV {100 * u['tree_cv']:.1f} % (p95 {100 * u['tree_cv_p95']:.1f}), "
          f"plenum CV {100 * u['plenum_cv']:.1f} % (p95 {100 * u['plenum_cv_p95']:.1f})  "
          f"-> {u['ratio']:.1f}x more uniform  [diameters +-{SIGMA_D:g} mm 1-sigma]")
    print(f"    arrival      inlet to jet in {u['tree_arrival_s']:.0f} s; spread across the jets "
          f"{100 * u['tree_spread']:.0f} % of that (tree) vs {100 * u['plenum_spread']:.0f} % (plenum)  "
          f"-> {u['spread_ratio']:.0f}x less")
    print(f"  Mixing (D = {D_SMALL:g} m^2/s), against a {m['tee_bore_mm']:g} mm T-mixer at the same flow:")
    print(f"    {m['stripes']} stripes {m['stripe_mm']:.2f} mm wide: 95 % mixed in {m['t95_s']:.0f} s over "
          f"{m['l95_mm']:.1f} mm  (T-mixer {m['tee_t95_s']:.0f} s over {m['tee_l95_mm']:.0f} mm)")
    print(f"    -> {m['time_ratio']:.1f}x faster, {m['length_ratio']:.0f}x shorter; band run {m['run_mm']:.1f} mm "
          f"(residence {m['residence_s']:.0f} s), jet Re {m['re_jet']:.3f}")
    print(f"  Ports: 3 x 1/4-28 flat-bottom (print {PORT_PILOT_D} mm, drill {PORT_TAP_DRILL_D} mm, tap); "
          f"4 x M3 clearance {M3_CLEAR_D} mm. Check the standards before tapping.")


# ── Scene, render, export ────────────────────────────────────────────────────
def build_mixer_scene(*, res=(1280, 720), show_controls=False, headless=False, theme="Classic", cutaway=True,
                      report=True, **params) -> Scene:
    objects, geo = build_mixer_objects(cutaway=cutaway, **params)
    if report:
        print_report(geo)
    lo, hi = map(np.asarray, mixer_bounds(geo))
    c = 0.5 * (lo + hi)
    size = hi - lo
    build_volume = BuildVolume(center=[c[0], 0.5 * (lo[1] + hi[1]), c[2]], size=list(size + 8.0),
                               shape="box", self_supporting_angle_deg=OVERHANG)
    d = float(max(size))
    camera = Camera(pos=(c[0] + 1.25 * d, c[1] + 0.55 * d, c[2] - 0.75 * d), target=(c[0], c[1] - 0.04 * d, c[2] + 0.02 * d))
    return Scene(name="Fractal Lamination Mixer", res=res, camera=camera, build_volume=build_volume,
                 theme=theme, show_controls=show_controls, objects=objects, rt_enabled=False, headless=headless)


def render(path: str, samples: int = 256, res=(1600, 1000)):
    """A headless path-traced picture of the cut-away cartridge."""
    scene = build_mixer_scene(res=res, headless=True, report=False)
    scene.save_image(path, samples=samples)
    return path


def export_stl(path: str, step: float = 0.1, **params):
    """The body, meshed by marching cubes at `step` mm."""
    import trimesh
    from skimage import measure
    geo = design(**params)
    body = Mixer(geo, "body")
    lo, hi = map(np.asarray, mixer_bounds(geo))
    shape = np.ceil((hi - lo) / step).astype(int) + 1
    axes = [lo[a] + step * np.arange(shape[a]) for a in range(3)]
    try:
        from fluidform.ir import wgsl_run
        backend = "wgsl" if wgsl_run.available() else "numpy"
    except Exception:
        backend = "numpy"
    d = np.empty(tuple(shape), np.float32)
    for i in range(shape[0]):
        P = np.stack(np.meshgrid([axes[0][i]], axes[1], axes[2], indexing="ij"), -1).reshape(-1, 3)
        d[i] = np.asarray(body.evaluate(P, backend=backend), np.float32).reshape(shape[1], shape[2])
    verts, faces, _, _ = measure.marching_cubes(d, 0.0, spacing=(step,) * 3)
    mesh = trimesh.Trimesh(verts + lo, faces[:, ::-1])
    mesh.export(path)
    return mesh


if __name__ == "__main__":
    args = sys.argv[1:]

    def _opt(name, default=None):
        return args[args.index(name) + 1] if name in args else default

    if "--report" in args:
        print_report(design())
    elif "--render" in args:
        print(f"  wrote {render(_opt('--render'), samples=int(_opt('--samples', 256)))}")
    elif "--stl" in args:
        mesh = export_stl(_opt("--stl"))
        print(f"  wrote {_opt('--stl')}: {len(mesh.faces):,} triangles")
    else:
        build_mixer_scene(show_controls=True).start()
