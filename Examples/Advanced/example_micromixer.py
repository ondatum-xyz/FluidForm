"""
Multilamination Micromixer Chip
===============================
A resin-printed chip that mixes an aqueous sample into a thicker reagent at
1 : 3, continuously, for a flow cell downstream. Two syringe pumps (or flow
controllers) feed it through threaded 1/4-28 flat-bottom ports on its top face. Inside,
each fluid is split by a branching tree of round tubes into its own set of
leaves (sample: 8, reagent: 9). Every leaf flattens into a slot as wide as its
share of the flow, and the 17 slots meet a wide, flat channel edge to edge, so
the two fluids enter as 17 thin alternating stripes. A taper then squeezes the
28 mm-wide sheet into a 0.5 mm channel. Since diffusion time goes as stripe
width squared, the stripes finish mixing a few centimetres later, where two
side-by-side streams from a tee would need metres. That channel snakes from
side to side across the chip's width, below the taper, in smooth half-round
bends, so 66 mm of it fits in 8 mm of chip: enough to mix even if every stripe
were twice as thick as the model says. The mixed stream leaves through a third
port in the bottom face, on the same axis as the inlets, so the chip sits
inline: in at the top, out at the bottom.

Against an off-the-shelf PEEK tee (1/4-28 flat-bottom, 0.5 mm bore) feeding a
channel with the same 0.5 x 0.5 mm section, at the same 200 uL/min: about
110x shorter to reach 99 % mixing (`report()` prints the numbers).

The chip prints standing on its end, with the flow running down the build
direction (+y up). That's what makes it printable without support:
    * every branch runs within SLOPE of vertical, and each fork is filleted
      only inside its bend (between the two centrelines), a concave corner
      whose faces turn smoothly from wall to wall; outside it a fillet that
      wide would swell the tubes' flanks into overhangs;
    * each leaf slides from its tree's layer into the mixing plane and turns
      from a round tube into a slot over LM, within SLOPE;
    * the walls between slots end as WEDGE_DEG knife edges (a 0.02 mm strip
      faces down where they meet the channel, a crease rather than an area);
    * the taper narrows downward, so its walls face up;
    * the snake's legs run level, across the chip's width (z), each under a
      gable roof at 90 - SLOPE = 52 deg. Its bends are half rings, and low
      on a ring the walls inside and outside the bend both face down, so a
      bend's section is pointed at 52 deg on both sides;
    * the threads are the full UN form: their downward flanks are the form's
      own 30 deg, half a millimetre of overhang a turn, which resin prints
      (chase them with a tap);
    * the outlet bore runs on down the flow axis to its port in the bottom
      face, and the bore and the port are each crowned with a 45 deg cone
      (the port's cone is drilled and faced away when it is finished).
Every channel runs to a port, so uncured resin drains and the chip can be
flushed. There are no sealed pockets.

How it is sized
---------------
1. Stripes   N_PERIODS cells of width LAM across the channel, each a
             sample stripe (SHARE_A of the cell) between two half reagent
             stripes. The channel walls cut through the middle of a reagent
             stripe, so the pattern is mirror-symmetric and the walls don't
             slow the mixing: 8 sample slots, 7 whole reagent slots, and a
             half slot at each wall.
2. Trees     a planar tree per fluid, on its own layer (sample at
             x = -LAYER, reagent at +LAYER). Each node sits at the
             flow-weighted mean of its leaves; each level is just long enough
             for every branch to stay within SLOPE of vertical. Branch radii
             follow Murray's law (r ~ q^1/3). Then each leaf's radius is
             solved so that every path from the port to the channel loses the
             same pressure at its design flow (the reagent's half-flow end
             leaves get narrower tubes). Stokes flow is linear, so the split
             holds at any total flow.
3. Mixing    the stripes thin as the taper squeezes the sheet (mass
             conservation, depth-averaged plug flow in the wide sheet). The
             segregation of a mirror-symmetric stripe pattern decays as a
             Fourier series in tau = integral of D dt / period^2 (Crank,
             The Mathematics of Diffusion, 2nd ed., sec. 4.3).
4. Snake     the narrow channel must leave 1 % of the segregation even if
             every stripe is STRIPE_MARGIN (2x) thicker than modelled,
             which takes 4x the diffusion. A straight channel that long
             would add 65 mm to the chip; folded into legs across the
             middle 21 mm of the chip's width, joined by half-round bends
             whose diameter is the pitch (two bends' points and SNAKE_WALL
             between them), it takes 8 mm. Each turn bends the stream in
             the plane its stripes are stacked in, so the inner stripes
             run a little faster round it; the turns alternate, so each
             one largely undoes the last. At Re 2.3 the Dean number in a
             turn is about 1, so the turns don't stir: the snake mixes by
             holding the fluid longer, not by folding it.

Numbers and assumptions
-----------------------
    fluids      sample 1.2 mPa s, reagent 4.0 mPa s (about 40 % glycerol),
                1 : 3 by volume, 200 uL/min in total, density 1000 kg/m^3.
                The mixed stream's viscosity is the Arrhenius log mixing rule
                (2.96 mPa s).
    diffusion   a small solute (dye-sized) at D = 1e-9 m^2/s in a 1 mPa s
                liquid, scaled by Stokes-Einstein (D ~ 1/mu) to the mixed
                viscosity throughout (3.4e-10 m^2/s): pessimistic upstream,
                where the sample side is thinner.
    hydraulics  Hagen-Poiseuille for round tubes; the exact series for a
                rectangular duct (Bruus, Theoretical Microfluidics, eq. 4.47)
                for the slots and channels, blended toward the round tube as
                a slot's corners round off. Re < 3 everywhere, so fitting
                losses are negligible.
    metering    the trees lose only a few pascals, about a millimetre of
                water head. A shared pressure source can't hold the 1 : 3
                ratio against reservoir levels, so pumps set the two flows.
                The trees' job is to split each flow evenly into its stripes.
    baseline    a PEEK tee (1/4-28 flat-bottom, 0.5 mm through-holes) and a
                channel of the chip's narrow section, 0.5 x 0.5 mm. The two
                streams enter side by side, which is one mirror cell of width
                2 x 0.5 mm, and are scored with the same Fourier model.
    caveats     the model is depth-averaged. In the square narrow channel the
                velocity varies across the width, so stripes near the side
                walls are thicker than average: that's what the snake's margin
                is for. `report()` prints how much thicker every stripe could
                be before the advantage drops to 2x. The win is in length (and
                so in channel volume and pressure). Mixing time gains less,
                about 6x, because the fluid spends most of its time crossing
                the slow, wide taper. The legs' gables add a third to their
                section (the bends' points two thirds); the model leaves them
                out, which understates the time the fluid spends there and
                overstates the pressure.
    process     desktop DLP/MSLA resin, 50 um pixels: channels >= 0.5 mm so
                resin drains, walls >= 0.35 mm, overhangs <= 45 deg (designed
                to SLOPE = 38 deg). Print upright on the chip's bottom face
                and flush with IPA through the ports.
    ports       1/4-28 UNF flat-bottom (IDEX/Upchurch style, 1/16" OD tube),
                6.5 deep. The threads are printed: right-hand, basic UN form,
                grown 0.05 mm radially. The inlets print finished: 4.5 mm of
                full thread and a flat floor (it faces up as it prints, so it
                is one layer's face). Chase the threads with a 1/4-28 tap.
                The outlet opens on the build-plate face, so its floor faces
                down as it prints: the bore is crowned with a 45 deg cone
                whose tip is at the 6.5 depth, and its thread stops where the
                crown starts, 3.1 mm in. Drill it #3 (5.41 mm) to 6.5, face
                the floor flat with an end mill and run a bottoming tap on to
                4.5 mm. Check the fitting maker's port drawing before cutting.

Each part is a `CustomSDF`. Its formula is written once in WGSL (for the
renderer) and once in NumPy (for everything else), with the design's numbers
baked into the text as constants.

Run:
    python Examples/Advanced/example_micromixer.py                  # interactive
    python Examples/Advanced/example_micromixer.py --report
    python Examples/Advanced/example_micromixer.py --render out.png [--quick]
    python Examples/Advanced/example_micromixer.py --stl chip.stl
"""

import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from fluidform import Camera, CustomSDF, Material, Scene  # noqa: E402

# ── Process (desktop DLP / MSLA resin) ───────────────────────────────────────
MIN_CHANNEL = 0.5     # mm, narrowest channel that drains
MIN_WALL = 0.35       # mm, thinnest wall between two channels
OVERHANG = 45.0       # deg from horizontal: the steepest ceiling that prints unsupported
SLOPE = 38.0          # deg from vertical: the steepest a channel is designed to run (margin under OVERHANG)

# ── Fluids and duty ──────────────────────────────────────────────────────────
MU_A = 1.2e-3         # Pa s, sample (aqueous)
MU_B = 4.0e-3         # Pa s, reagent (~40 % glycerol)
SHARE_A = 0.25        # sample : reagent = 1 : 3 by volume
Q_UL_MIN = 200.0      # uL/min, both together
RHO = 1000.0          # kg/m^3
D_REF = 1.0e-9        # m^2/s, solute diffusivity in a 1 mPa s liquid (Stokes-Einstein: D ~ 1/mu)
TARGET = 0.99         # mixing index (1 - sigma / sigma0) counted as mixed

# ── Layout (mm; y up = build direction, flow runs down; channel face at y = 0) ─
N_PERIODS = 8         # stripe cells across the channel
LAM = 3.5             # mm, cell width (a sample slot is then SHARE_A LAM - FIN = 0.525 mm wide)
W = N_PERIODS * LAM   # mm, wide channel
H = 0.5               # mm, channel depth (x)
WN = 0.5              # mm, narrow channel width (z)
L_SLAB = 1.0          # mm, wide channel before the taper
TAPER_DEG = 30.0      # taper half-angle
LAYER = 1.2           # mm, each tree's plane off the mixing plane (sample -x, reagent +x)
R0_A, R0_B = 0.30, 0.35   # mm, Murray base radius (one whole leaf's flow) of each tree
L_LEAF = 1.0          # mm, straight leaf below the last fork
LM = 3.0              # mm, run over which a leaf slides into the mixing plane and becomes a slot
FIN = MIN_WALL        # mm, wall between slots above the knife edges
EDGE = 0.02           # mm, what is left of that wall where it meets the channel
WEDGE_DEG = 30.0      # half-angle of the knife edge
CR = 0.05             # mm, corner radius of a slot
BLEND = 10.0           # fillet at each fork, x the radius of the branch it leaves x sin(the turn)
G_STEM = 1.0          # mm, straight stem above each tree's root
L_SLEW = 12.0         # mm, run over which a stem swings from its port to its tree's axis
L_SEAT_RUN = 2.0      # mm, straight stem below each port seat
Z_PORT = 5.8          # mm, inlet ports either side of the axis (sample -z, reagent +z)

# ── The snake (the narrow channel, folded across the chip's width below the taper) ─
STRIPE_MARGIN = 2.0   # the narrow channel reaches TARGET with every stripe this much thicker than modelled
G_ENTRY = 1.0         # mm, straight run from the taper's end down into the first bend
SNAKE_SPAN = 2 / 3    # the snake (its bends' points included) spans this share of the chip's width
SNAKE_WALL = 0.6      # mm, least resin between two passes of the snake, point to point
ROOF_DEG = 90.0 - SLOPE   # each leg's gable roof, deg from horizontal (52)

# ── Ports (1/4-28 UNF flat-bottom, threads printed; check the fitting maker's drawing) ─
PITCH = 25.4 / 28     # mm (28 tpi)
MAJOR_R = 25.4 / 8    # mm, basic major radius (1/4")
MINOR_R = MAJOR_R - 0.625 * math.sqrt(3) / 2 * PITCH   # internal thread's basic minor radius (5H/8 deep)
THREAD_CLR = 0.05     # mm, the printed form grown by this, radially (chase it with a tap)
THREAD_R = MINOR_R + THREAD_CLR   # mm, printed bore of every port
THREAD_L = 4.5        # mm, full thread from each port's face (the outlet's prints shorter: see `design`)
PORT_FINISH = 6.5     # mm, flat-bottom depth of every port
OUT_BORE_R = 0.4      # mm, outlet bore radius (cone crowned where it leaves the snake)
OUT_RUN = 2.0         # mm, outlet bore from the snake's last leg down to its port's finished floor
CHIP_T = 6.5          # mm, chip half-thickness (x): the inlet threads on their layers set it
CHIP_EDGE = 2.0       # mm, least resin round the channels at the chip's sides
CHIP_CORNER = 1.5     # mm, vertical edges rounded
GAP = 0.004           # mm, the chip's cavity is this much bigger than the fluid (no shared render surface)

# topologies: nested leaf indices, root first (a bare int is a leaf)
TOPO_A = [[[0, 1], [2, 3]], [[4, 5], [6, 7]]]
TOPO_B = [[[0, 1], [2, 3]], 4, [[5, 6], [7, 8]]]


# ═══════════════════════════════════════════════════════════════════════════
#  Reduced-order model
# ═══════════════════════════════════════════════════════════════════════════

def tube_resistance(r_mm, length_mm, mu):
    """Hagen-Poiseuille resistance (Pa s / m^3) of a round tube: 8 mu L / (pi r^4)."""
    r, L = r_mm * 1e-3, length_mm * 1e-3
    return 8.0 * mu * L / (math.pi * r ** 4)


def duct_resistance(w_mm, h_mm, length_mm, mu):
    """Exact series for a w x h rectangular duct (Bruus eq. 4.47):
    R = 12 mu L / (a^3 b [1 - (192 a / pi^5 b) sum_odd tanh(n pi b / 2a) / n^5]), a <= b."""
    a, b = sorted((w_mm * 1e-3, h_mm * 1e-3))
    s = sum(math.tanh(n * math.pi * b / (2 * a)) / n ** 5 for n in (1, 3, 5, 7, 9, 11))
    return 12.0 * mu * length_mm * 1e-3 / (a ** 3 * b * (1.0 - 192.0 * a / (math.pi ** 5 * b) * s))


def section_resistance(hx, hz, cr, length_mm, mu):
    """A rounded-rectangle section (half-sizes hx, hz, corner cr): the rectangle's duct resistance, blended toward
    the round tube of the same area as the corners round off (cr -> min(hx, hz))."""
    rect = duct_resistance(2 * hx, 2 * hz, length_mm, mu)
    rho = cr / max(min(hx, hz), 1e-9)
    if rho < 1e-6:
        return rect
    area = 4 * hx * hz - (4 - math.pi) * cr * cr
    tube = tube_resistance(math.sqrt(area / math.pi), length_mm, mu)
    return (1 - rho) * rect + rho * tube


def mix_viscosity(f=SHARE_A):
    """Arrhenius log mixing by volume fraction."""
    return math.exp(f * math.log(MU_A) + (1 - f) * math.log(MU_B))


def diffusivity():
    """Solute diffusivity in the mixed stream, m^2/s (Stokes-Einstein from D_REF at 1 mPa s)."""
    return D_REF * 1e-3 / mix_viscosity()


def segregation(tau, f=SHARE_A, nterms=400):
    """sigma / sigma0 of a mirror-symmetric stripe cell (width f of one fluid centred, no flux at the cell edges)
    after tau = integral D dt / period^2 (Crank, sec. 4.3: each cosine mode's variance decays as
    exp(-8 pi^2 n^2 tau))."""
    n = np.arange(1, nterms + 1)
    var = np.sum(2.0 * np.sin(n * math.pi * f) ** 2 / (n * math.pi) ** 2 * np.exp(-8.0 * math.pi ** 2 * n ** 2 * tau))
    return math.sqrt(max(var, 0.0) / (f * (1 - f)))


def tau_needed(target=TARGET, f=SHARE_A):
    """The tau at which the mixing index 1 - sigma/sigma0 reaches target."""
    return brentq(lambda t: 1.0 - segregation(t, f) - target, 1e-6, 10.0, xtol=1e-12)


def q_total():
    """Total flow, m^3/s."""
    return Q_UL_MIN * 1e-9 / 60.0


# ═══════════════════════════════════════════════════════════════════════════
#  The design: stripes, trees, channel and chip
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class Leaf:
    z: float              # mm, centre across the channel
    q: float              # flow, in whole leaves
    share: float          # mm, stripe width at the channel face
    r: float = 0.0        # mm, tube radius (solved)
    a: float = 0.0        # mm, slot half-width above the knife edges
    b: float = 0.0        # mm, slot half-width at the channel face
    k: float = 1.0        # Lipschitz scale of its morph zone


@dataclass
class Seg:
    y0: float
    z0: float
    y1: float
    z1: float
    r: float
    q: float
    leaf: int = -1        # the leaf it ends in, or -1 for an inner branch
    parent: int = -1      # index of the segment it grows from (-1: the stem)


@dataclass
class Tree:
    name: str
    mu: float
    x: float              # its layer
    z_port: float
    r0: float
    leaves: list
    segs: list = field(default_factory=list)
    stem_r: float = 0.0
    q_m3s: float = 0.0    # its fluid's flow


def _leaves():
    """Leaf positions and flows: sample at the cell centres; reagent whole slots between, a half slot at each wall."""
    sa, sb = SHARE_A * LAM, (1 - SHARE_A) * LAM
    A = [Leaf((i - (N_PERIODS - 1) / 2) * LAM, 1.0, sa) for i in range(N_PERIODS)]
    zh = W / 2 - sb / 4
    B = [Leaf(-zh, 0.5, sb / 2)] + [Leaf(k * LAM, 1.0, sb) for k in range(-(N_PERIODS // 2 - 1), N_PERIODS // 2)] \
        + [Leaf(zh, 0.5, sb / 2)]
    for lf in A + B:
        lf.a = lf.share / 2 - FIN / 2
        lf.b = lf.share / 2 - EDGE / 2
    return A, B


def _group(t, leaves):
    idx = [t] if isinstance(t, int) else [i for c in t for i in _group(c, leaves)[0]]
    q = sum(leaves[i].q for i in idx)
    z = sum(leaves[i].q * leaves[i].z for i in idx) / q
    return idx, q, z


def _level_runs(trees_topos):
    """Run of each fork level: just enough for every branch to stay within SLOPE of vertical."""
    tan = math.tan(math.radians(SLOPE))
    runs = [0.0, 0.0, 0.0]

    def walk(t, leaves, level):
        _, _, zp = _group(t, leaves)
        for c in t:
            _, _, zc = _group(c, leaves)
            if isinstance(c, int):
                # a leaf child spans every remaining level; its slope over the last level alone is the bound
                if level == len(runs) - 1:
                    runs[level] = max(runs[level], abs(zc - zp) / tan)
            else:
                runs[level] = max(runs[level], abs(zc - zp) / tan)
                walk(c, leaves, level + 1)

    for topo, leaves in trees_topos:
        walk(topo, leaves, 0)
    return runs


@dataclass
class Design:
    A: Tree
    B: Tree
    runs: list
    h_w: float            # knife-edge height
    y_m: float            # top of the morph zone
    y_node: float         # leaf nodes (end of the forks)
    y_root: float
    y_seat: float         # inlet port seats
    y_top: float
    L_T: float            # taper length
    L_N: float            # narrow channel length
    y_te: float           # taper end
    y_out: float          # narrow channel's end (the foot of its last bend): the outlet bore starts here
    y_oseat: float        # outlet port's finished floor (the bore ends here)
    y_bot: float
    chip_hz: float        # chip half-width (z)
    model: dict
    legs: list = field(default_factory=list)    # the snake's straight legs: (y of its axis, z from, z to), top down
    bends: list = field(default_factory=list)   # its bends: (kind, z and y of the centre, radius, side), in order
    y_in: float = 0.0                           # top of the first bend (the straight entry runs down to it)
    out_thread_l: float = 0.0                   # mm of full thread printed in the outlet (its crown limits it)


def _stem_z(tree, d, y):
    """z of a stem's centreline at height y: on the tree's axis at the root, swinging to its port over L_SLEW."""
    t = (y - (d.y_root + G_STEM)) / L_SLEW
    t = np.clip(t, 0.0, 1.0)
    return tree.z_port * t * t * (3 - 2 * t)


def _stem_length(tree, d):
    y = np.linspace(d.y_root, d.y_seat, 2001)
    z = _stem_z(tree, d, y)
    return float(np.sum(np.hypot(np.diff(y), np.diff(z))))


def _build_segs(tree, topo, d):
    """Segments of a tree, parent before child; inner radii by Murray's law."""
    segs = []

    def walk(t, y, z, level, parent):
        for c in t:
            idx, q, zc = _group(c, tree.leaves)
            if isinstance(c, int):
                segs.append(Seg(y, z, d.y_node, zc, 0.0, q, leaf=c, parent=parent))
            else:
                y1 = y - d.runs[level]
                segs.append(Seg(y, z, y1, zc, tree.r0 * q ** (1 / 3), q, parent=parent))
                walk(c, y1, zc, level + 1, len(segs) - 1)

    walk(topo, d.y_root, 0.0, 0, -1)
    tree.segs = segs
    tree.stem_r = tree.r0 * sum(lf.q for lf in tree.leaves) ** (1 / 3)


def _morph_sections(lf, x_layer, r, n=24):
    """(hx, hz, cr, dy) slices through a leaf's morph zone and knife edge, top down, for its resistance."""
    out = []
    for i in range(n):
        u = _ss_scalar((i + 0.5) / n)
        hx, hz = r + (H / 2 - r) * u, r + (lf.a - r) * u
        cr = min(r + (CR - r) * u, hx, hz)
        out.append((hx, hz, cr, LM / n))
    return out


def _ss_scalar(t):
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)


def leaf_path_resistance(tree, i, r, d, dr=0.0):
    """Resistance (Pa s/m^3) of leaf i from its last fork to the channel face, at tube radius r (+dr everywhere)."""
    lf = tree.leaves[i]
    seg = next(s for s in tree.segs if s.leaf == i)
    L_seg = math.hypot(seg.y1 - seg.y0, seg.z1 - seg.z0)
    R = tube_resistance(r + dr, L_seg + L_LEAF, tree.mu)
    for hx, hz, cr, dy in _morph_sections(lf, tree.x, r):
        R += section_resistance(hx + dr, hz + dr, cr, dy, tree.mu)
    # the knife edge: the slot widens from a to b
    for j in range(8):
        hz = lf.a + (lf.b - lf.a) * (j + 0.5) / 8
        R += section_resistance(H / 2 + dr, hz + dr, CR, d.h_w / 8, tree.mu)
    return R


def _seg_resistance(tree, s, dr=0.0):
    return tube_resistance(s.r + dr, math.hypot(s.y1 - s.y0, s.z1 - s.z0), tree.mu)


def _solve_leaves(tree, d):
    """Each leaf's radius, so every port-to-channel path loses the same pressure at its design flow."""
    q_leaf = tree.q_m3s / sum(lf.q for lf in tree.leaves)

    def upstream(i):
        s = next(k for k, sg in enumerate(tree.segs) if sg.leaf == i)
        dp = 0.0
        s = tree.segs[s].parent
        while s >= 0:
            sg = tree.segs[s]
            dp += _seg_resistance(tree, sg) * sg.q * q_leaf
            s = sg.parent
        return dp

    ups = [upstream(i) for i in range(len(tree.leaves))]
    nominal = [tree.r0 * lf.q ** (1 / 3) for lf in tree.leaves]
    # the path that loses least at Murray radii sets the target; every other leaf widens to match (never narrower
    # than Murray, so never under MIN_CHANNEL)
    target = min(u + lf.q * q_leaf * leaf_path_resistance(tree, i, rn, d)
                 for i, (u, lf, rn) in enumerate(zip(ups, tree.leaves, nominal)))
    for i, lf in enumerate(tree.leaves):
        f = lambda r: ups[i] + lf.q * q_leaf * leaf_path_resistance(tree, i, r, d) - target
        lf.r = brentq(f, nominal[i] * 0.999, 3.0 * nominal[i], xtol=1e-12)
        next(s for s in tree.segs if s.leaf == i).r = lf.r
        # Lipschitz scale of its morph zone (|d/dy| of centre and half-sizes, smoothstep peak slope 1.5)
        s = 1.5 * (abs(tree.x) + abs(H / 2 - lf.r) + abs(lf.a - lf.r) + abs(CR - lf.r)) / LM
        lf.k = 1.0 / math.sqrt(1.0 + s * s)
    return ups, target


def tree_flows(tree, d, dr=0.0):
    """Leaf flows (shares of the tree's flow) from the network at one inlet pressure, every leaf into the channel
    face at one pressure; dr grows every radius (a print that over-cures)."""
    q_leaf = None
    kids = {}
    for k, s in enumerate(tree.segs):
        kids.setdefault(s.parent, []).append(k)

    def cond(k):
        """Conductance of segment k and everything below it."""
        s = tree.segs[k]
        if s.leaf >= 0:
            R = leaf_path_resistance(tree, s.leaf, s.r, d, dr)          # from the last fork, its segment included
            return 1.0 / R
        below = sum(cond(c) for c in kids[k])
        return 1.0 / (_seg_resistance(tree, s, dr) + 1.0 / below)

    flows = np.zeros(len(tree.leaves))

    def split(k, q):
        s = tree.segs[k]
        if s.leaf >= 0:
            flows[s.leaf] = q
            return
        cs = kids[k]
        g = np.array([cond(c) for c in cs])
        for c, gc in zip(cs, g):
            split(c, q * gc / g.sum())

    g = np.array([cond(c) for c in kids[-1]])
    for c, gc in zip(kids[-1], g):
        split(c, gc / g.sum())
    del q_leaf
    return flows


def _model(d):
    """Mixing, pressure and stripe numbers against the tee."""
    Q = q_total()
    D = diffusivity()
    mu_m = mix_viscosity()
    tau_req = tau_needed()

    # tau along the chip, from the channel face: d tau / dy = D H W^2 / (Q lam^2 w(y)) (stripes thin with w)
    def dtau(w_mm):
        return D * (H * 1e-3) * (W / LAM) ** 2 / (Q * w_mm * 1e-3)        # per metre

    tau_slab = dtau(W) * L_SLAB * 1e-3
    tau_taper = D * (H * 1e-3) * (W / LAM) ** 2 / Q * (d.L_T * 1e-3) / ((W - WN) * 1e-3) * math.log(W / WN)
    rest = tau_req - tau_slab - tau_taper
    L99_narrow = max(rest, 0.0) / dtau(WN) * 1e3                            # mm into the narrow channel
    L99 = L_SLAB + d.L_T + L99_narrow
    U_n = Q / (WN * H * 1e-6)
    period_end = LAM * WN / W
    # time to mix: residence in slab, taper and narrow channel up to L99
    t_slab = (W * H * 1e-6) * L_SLAB * 1e-3 / Q
    t_taper = H * 1e-3 * 0.5 * (W + WN) * 1e-3 * d.L_T * 1e-3 / Q
    t99 = t_slab + t_taper + L99_narrow * 1e-3 / U_n

    # the tee: two side-by-side streams in the 0.5 x 0.5 channel = one mirror cell of width 2 WN
    p_tee = 2 * WN * 1e-3
    L99_tee = tau_req * U_n * p_tee ** 2 / D * 1e3
    t99_tee = L99_tee * 1e-3 / U_n

    # pressure: each tree, then the mixed path (slab, taper in slices, narrow channel to L99 and to the outlet)
    dp_tree = {}
    for t in (d.A, d.B):
        q_leaf = t.q_m3s / sum(lf.q for lf in t.leaves)
        lf = t.leaves[0]
        s = next(sg for sg in t.segs if sg.leaf == 0)
        dp = q_leaf * lf.q * leaf_path_resistance(t, 0, lf.r, d)
        k = s.parent
        while k >= 0:
            sg = t.segs[k]
            dp += _seg_resistance(t, sg) * sg.q * q_leaf
            k = sg.parent
        dp += tube_resistance(t.stem_r, _stem_length(t, d), t.mu) * t.q_m3s
        dp_tree[t.name] = dp
    n = 40
    R_taper = sum(duct_resistance(WN + (W - WN) * (j + 0.5) / n, H, d.L_T / n, mu_m) for j in range(n))
    R_mix = duct_resistance(W, H, L_SLAB, mu_m) + R_taper + duct_resistance(WN, H, d.L_N, mu_m)
    dp_mix = R_mix * Q
    dp_tee = duct_resistance(WN, H, L99_tee, mu_m) * Q

    # stripe widths from the networks: nominal and printed 25 um fat
    shares = {}
    for t in (d.A, d.B):
        want = np.array([lf.q for lf in t.leaves]) / sum(lf.q for lf in t.leaves)
        shares[t.name] = {dr: float(np.max(np.abs(tree_flows(t, d, dr) / want - 1.0))) for dr in (0.0, 0.025)}

    ratio = L99_tee / L99
    # every stripe x thicker: tau needed x^2 more; the break-even x where the chip is only 2x shorter
    def l99_thick(x):
        need = tau_req * x * x
        rest = need - tau_slab - tau_taper
        if rest <= 0:
            return L_SLAB + d.L_T * 0.5
        return L_SLAB + d.L_T + rest / dtau(WN) * 1e3
    thick = brentq(lambda x: L99_tee / l99_thick(x) - 2.0, 1.0, 100.0)
    # the narrow channel the snake must hold: TARGET with every stripe STRIPE_MARGIN x thicker than modelled
    L_need = (tau_req * STRIPE_MARGIN ** 2 - tau_slab - tau_taper) / dtau(WN) * 1e3
    Re = RHO * U_n * (2 * WN * H / (WN + H)) * 1e-3 / mu_m
    # Dean number in the snake's turns (centreline radius about half the leg pitch)
    De = Re * math.sqrt(0.5 * (WN + H) / 2 / max(0.5 * _pitch(), 1e-9))
    return dict(D=D, mu_mix=mu_m, tau_req=tau_req, tau_slab=tau_slab, tau_taper=tau_taper, L99=L99,
                L99_narrow=L99_narrow, t99=t99, L99_tee=L99_tee, t99_tee=t99_tee, ratio=ratio,
                period_end_um=period_end * 1e3, period_tee_um=p_tee * 1e6, dp_tree=dp_tree, dp_mix=dp_mix,
                dp_tee=dp_tee, shares=shares, break_even_thickening=thick, Re=Re, U_narrow=U_n,
                L_need=L_need, De=De)


def _tip():
    """How far a bend's section reaches from its centreline: half its height, then the ROOF_DEG point over the
    channel's depth."""
    return WN / 2 + H / 2 * math.tan(math.radians(ROOF_DEG))


def _pitch():
    """The snake's leg pitch, the diameter of each bend: two of the bends' points, then SNAKE_WALL of resin between
    them at the bend's heart."""
    return 2 * _tip() + SNAKE_WALL


def _z_turn(chip_hz):
    """z of the snake's bend centres: the bends, points included, span SNAKE_SPAN of the chip's width, centred."""
    return min(SNAKE_SPAN * chip_hz, chip_hz - CHIP_EDGE) - _pitch() / 2 - _tip()


def _snake_length(n, X):
    """Centreline of an n-leg snake: the entry, a quarter bend into the first leg, the legs, a half bend between
    each two, a quarter bend down out of the last."""
    R = _pitch() / 2
    return G_ENTRY + 2 * (X - R) + (n - 2) * 2 * X + math.pi * R + (n - 1) * math.pi * R


def design():
    """Size everything: stripes, trees (layout and radii), channel, ports and chip."""
    A_l, B_l = _leaves()
    A = Tree("sample", MU_A, -LAYER, -Z_PORT, R0_A, A_l, q_m3s=q_total() * SHARE_A)
    B = Tree("reagent", MU_B, +LAYER, +Z_PORT, R0_B, B_l, q_m3s=q_total() * (1 - SHARE_A))
    runs = _level_runs([(TOPO_A, A_l), (TOPO_B, B_l)])
    h_w = (FIN - EDGE) / 2 / math.tan(math.radians(WEDGE_DEG))
    y_m = h_w + LM
    y_node = y_m + L_LEAF
    y_root = y_node + sum(runs)
    y_seat = y_root + G_STEM + L_SLEW + L_SEAT_RUN
    y_top = y_seat + PORT_FINISH
    L_T = (W - WN) / 2 / math.tan(math.radians(TAPER_DEG))
    y_te = -L_SLAB - L_T
    d = Design(A, B, runs, h_w, y_m, y_node, y_root, y_seat, y_top, L_T, 0.0, y_te, 0.0, 0.0, 0.0,
               max(W / 2 + CHIP_EDGE, abs(Z_PORT) + MAJOR_R + THREAD_CLR + CHIP_EDGE), {})
    _build_segs(A, TOPO_A, d)
    _build_segs(B, TOPO_B, d)
    _solve_leaves(A, d)
    _solve_leaves(B, d)
    # the narrow channel: a snake of legs across the chip's width (z) joined by half-round bends, a quarter bend
    # in from the flow axis and one out to it; as few legs as hold L_need
    d.L_N = 1.0
    m = _model(d)
    X, p = _z_turn(d.chip_hz), _pitch()
    R = p / 2
    n = 2
    while _snake_length(n, X) < m["L_need"]:
        n += 1
    d.L_N = _snake_length(n, X)
    d.y_in = d.y_te - G_ENTRY
    y0 = d.y_in - R
    ys = [y0 - k * p for k in range(n)]
    d.bends.append(("in", R, d.y_in, R, 1.0))
    for k, y in enumerate(ys):
        s = 1.0 if k % 2 == 0 else -1.0                   # the side this leg runs to
        if k == 0:
            d.legs.append((y, R, X))
        elif k < n - 1:
            d.legs.append((y, -X, X))
        else:                                             # back toward the axis from the side the last bend is on
            s = -s
            d.legs.append((y, R, X) if s > 0 else (y, -X, -R))
            d.bends.append(("out", s * R, y - R, R, s))
            break
        d.bends.append(("u", s * X, y - R, R, s))
    d.y_out = ys[-1] - R
    d.y_oseat = d.y_out - OUT_RUN
    d.y_bot = d.y_oseat - PORT_FINISH
    # the outlet's bore is crowned (its floor faces down as it prints), so its groove ends where the crown starts
    d.out_thread_l = (PORT_FINISH - THREAD_R) - (MAJOR_R - MINOR_R) * math.tan(math.radians(ROOF_DEG))
    d.model = _model(d)
    return d


# ═══════════════════════════════════════════════════════════════════════════
#  The formula: NumPy here, WGSL text below (the same steps, line for line)
# ═══════════════════════════════════════════════════════════════════════════

def _norm(*c):
    return np.sqrt(sum(v * v for v in c))


def _smin(a, b, k):
    """Cubic smooth min (a fillet over ~k); never more than min(a, b)."""
    h = np.maximum(k - np.abs(a - b), 0.0) / k
    return np.minimum(a, b) - h * h * h * k / 6.0


def _ss(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _capsule(x, y, z, a, b, r):
    """Capsule from a to b (3-tuples of scalars) of radius r."""
    bx, by, bz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
    px, py, pz = x - a[0], y - a[1], z - a[2]
    h = np.clip((px * bx + py * by + pz * bz) / (bx * bx + by * by + bz * bz), 0.0, 1.0)
    return _norm(px - bx * h, py - by * h, pz - bz * h) - r


def _rrect(u, v, hu, hv, cr):
    """Rounded rectangle in the (u, v) section: half-sizes hu, hv, corner radius cr."""
    qu = np.abs(u) - (hu - cr)
    qv = np.abs(v) - (hv - cr)
    return _norm(np.maximum(qu, 0.0), np.maximum(qv, 0.0)) + np.minimum(np.maximum(qu, qv), 0.0) - cr


def _box(x, y, z, lo, hi):
    """Exact box from lo to hi."""
    cx, cy, cz = [(lo[i] + hi[i]) / 2 for i in range(3)]
    hx, hy, hz = [(hi[i] - lo[i]) / 2 for i in range(3)]
    qx, qy, qz = np.abs(x - cx) - hx, np.abs(y - cy) - hy, np.abs(z - cz) - hz
    return _norm(np.maximum(qx, 0.0), np.maximum(qy, 0.0), np.maximum(qz, 0.0)) + \
        np.minimum(np.maximum(qx, np.maximum(qy, qz)), 0.0)


def _crowned(rad, y, r, y_tip):
    """A vertical bore of radius r (rad: distance from its axis) under a 45 deg cone whose tip is at y_tip."""
    return np.maximum(rad - r, (rad + y - y_tip) / math.sqrt(2.0))


_TAN_R = math.tan(math.radians(ROOF_DEG))
_C_R, _S_R = math.cos(math.radians(ROOF_DEG)), math.sin(math.radians(ROOF_DEG))
_C30, _S30 = math.cos(math.radians(30.0)), math.sin(math.radians(30.0))
_R_LO = MINOR_R - 0.2                                   # the thread's phase is read only outside this radius
_TK = 1.0 / math.sqrt(1.0 + (PITCH / (2.0 * math.pi * _R_LO)) ** 2)   # the helix's lead, in the groove's gradient


def _groove(a, r, th, a_full):
    """An internal 1/4-28 UNF thread's groove: the signed distance (> 0 in resin, Lipschitz 1) of the space it cuts
    beyond the bore, at depth `a` from the port's face, radius `r` and angle `th` (right-handed about the direction
    the fitting screws in, so the thread is right-hand).

    The basic UN form in (phase, r): the phase t = a - pitch th / 2 pi, folded to u in [0, pitch / 2]; the groove
    is the trapezoid of 30 deg flanks between the minor radius and the root flat (pitch / 8 wide) at the major,
    grown by THREAD_CLR. It runs from 1 mm outside the face to `a_full` at the major radius, where a ROOF_DEG cone
    ends it (in the outlet, which prints face down, that end is a ceiling)."""
    t = a - (PITCH / (2.0 * math.pi)) * th
    u = np.abs(t - PITCH * np.floor(t / PITCH + 0.5))
    flank = u * _C30 + (r - MAJOR_R) * _S30 - (PITCH / 16.0) * _C30
    d = (np.maximum(flank, r - MAJOR_R) - THREAD_CLR) * _TK
    d = np.maximum(d, _R_LO - r)
    d = np.maximum(d, (a - a_full) * _C_R + (r - (MAJOR_R + THREAD_CLR)) * _S_R)
    return np.maximum(d, -1.0 - a)


def _leg(x, y, z, yk, za, zb):
    """One leg of the snake: an H (x) x WN (y) duct along z from za to zb, its axis at y = yk, under a ROOF_DEG
    gable."""
    side = np.maximum(np.abs(x) - H / 2, (yk - WN / 2) - y)
    roof = (y - (yk + WN / 2)) * _C_R + (np.abs(x) - H / 2) * _S_R
    return np.maximum(np.maximum(side, roof), np.maximum(za - z, z - zb))


def _bend(x, y, z, b):
    """One of the snake's bends: a half (or quarter) ring in the (z, y) plane round (zc, yc), its section H (x) by
    WN (radially) and pointed at ROOF_DEG on both sides, inside and outside the bend: low on the ring each of those
    walls faces down as it prints. Cut where it meets its legs (planes) and, at the entry, under a gable."""
    kind, zc, yc, R, s = b
    rr = _norm(z - zc, y - yc) - R
    d = np.maximum(np.abs(x) - H / 2, (np.abs(rr) - WN / 2) * _C_R + (np.abs(x) - H / 2) * _S_R)
    if kind == "u":
        return np.maximum(d, s * (zc - z))
    if kind == "in":                                      # from the entry (y > yc, z = 0) round into the first leg
        return np.maximum(d, np.maximum(z - zc, (y - yc) * _C_R + (np.abs(z) - WN / 2) * _S_R))
    return np.maximum(d, np.maximum(s * (z - zc), yc - y))  # out of the last leg, down the axis


def _f(v):
    """A WGSL f32 literal."""
    return f"({float(v)!r})"


_WGSL_COMMON = """
fn PFX_smin(a: f32, c: f32, kk: f32) -> f32 {
    let h = max(kk - abs(a - c), 0.0) / kk;
    return min(a, c) - h * h * h * kk / 6.0;
}
fn PFX_ss(t: f32) -> f32 {
    let u = clamp(t, 0.0, 1.0);
    return u * u * (3.0 - 2.0 * u);
}
fn PFX_cap(p: vec3<f32>, a: vec3<f32>, c: vec3<f32>, r: f32) -> f32 {
    let ca = c - a;
    let h = clamp(dot(p - a, ca) / dot(ca, ca), 0.0, 1.0);
    return length(p - a - ca * h) - r;
}
fn PFX_rrect(u: f32, v: f32, hu: f32, hv: f32, cr: f32) -> f32 {
    let qu = abs(u) - (hu - cr);
    let qv = abs(v) - (hv - cr);
    return length(vec2<f32>(max(qu, 0.0), max(qv, 0.0))) + min(max(qu, qv), 0.0) - cr;
}
fn PFX_box(p: vec3<f32>, lo: vec3<f32>, hi: vec3<f32>) -> f32 {
    let q = abs(p - 0.5 * (lo + hi)) - 0.5 * (hi - lo);
    return length(max(q, vec3<f32>(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0);
}
fn PFX_crowned(rad: f32, y: f32, r: f32, y_tip: f32) -> f32 {
    return max(rad - r, (rad + y - y_tip) / sqrt(2.0));
}
"""
_WGSL_COMMON += f"""fn PFX_leg(p: vec3<f32>, yk: f32, za: f32, zb: f32) -> f32 {{
    let side = max(abs(p.x) - {_f(H / 2)}, (yk - {_f(WN / 2)}) - p.y);
    let roof = (p.y - (yk + {_f(WN / 2)})) * {_f(_C_R)} + (abs(p.x) - {_f(H / 2)}) * {_f(_S_R)};
    return max(max(side, roof), max(za - p.z, p.z - zb));
}}
fn PFX_ring(p: vec3<f32>, zc: f32, yc: f32, rad: f32) -> f32 {{
    let rr = length(vec2<f32>(p.z - zc, p.y - yc)) - rad;
    return max(abs(p.x) - {_f(H / 2)}, (abs(rr) - {_f(WN / 2)}) * {_f(_C_R)} + (abs(p.x) - {_f(H / 2)}) * {_f(_S_R)});
}}
fn PFX_groove(a: f32, r: f32, th: f32, a_full: f32) -> f32 {{
    let t = a - {_f(PITCH / (2.0 * math.pi))} * th;
    let u = abs(t - {_f(PITCH)} * floor(t / {_f(PITCH)} + 0.5));
    let flank = u * {_f(_C30)} + (r - {_f(MAJOR_R)}) * {_f(_S30)} - {_f(PITCH / 16.0 * _C30)};
    var d = (max(flank, r - {_f(MAJOR_R)}) - {_f(THREAD_CLR)}) * {_f(_TK)};
    d = max(d, {_f(_R_LO)} - r);
    d = max(d, (a - a_full) * {_f(_C_R)} + (r - {_f(MAJOR_R + THREAD_CLR)}) * {_f(_S_R)});
    return max(d, -1.0 - a);
}}
"""


class TreePart(CustomSDF):
    """One fluid's volume: its port stem, its tree, its leaves and their slots, in the chip frame (y up, the flow
    running down, the channel face at y = 0)."""

    LIPSCHITZ = 1.0

    def __init__(self, tree, d, **kwargs):
        super().__init__(**kwargs)
        self.t, self.d = tree, d
        s = 1.5 * abs(tree.z_port) / L_SLEW
        self.k_stem = 1.0 / math.sqrt(1.0 + s * s)
        self.k_wedge = 1.0 / math.sqrt(1.0 + ((FIN - EDGE) / 2 / d.h_w) ** 2)
        rmax = max([tree.stem_r] + [sg.r for sg in tree.segs]) * (1 + BLEND / 6) + 0.05
        zs = [lf.z for lf in tree.leaves]
        self.bounds_min = (min(tree.x, -H / 2) - rmax, -0.1,
                           min(min(zs) - max(lf.b for lf in tree.leaves), tree.z_port - tree.stem_r) - rmax)
        self.bounds_max = (max(tree.x, H / 2) + rmax, d.y_seat + 0.2,
                           max(max(zs) + max(lf.b for lf in tree.leaves), tree.z_port + tree.stem_r) + rmax)
        # fillet at each fork, scaled by how sharply the branch turns off the one it grows from: a smooth min
        # thickens two nearly coincident surfaces (a bump on the outside of a straight-on branch would overhang)
        self.seg_k = []
        for sg in tree.segs:
            u = np.array([sg.z1 - sg.z0, sg.y1 - sg.y0])
            if sg.parent < 0:
                v, r_par = np.array([0.0, -1.0]), tree.stem_r
            else:
                pa = tree.segs[sg.parent]
                v, r_par = np.array([pa.z1 - pa.z0, pa.y1 - pa.y0]), pa.r
            sin = abs(u[0] * v[1] - u[1] * v[0]) / (np.linalg.norm(u) * np.linalg.norm(v))
            self.seg_k.append(max(BLEND * r_par * sin, 0.01))
        # each fillet only inside its bend: the wedge between the parent's centreline and the branch's, on the side
        # where they make the corner. That's a concave corner, whose faces turn smoothly from one wall to the other.
        # Anywhere else a fillet this wide reaches across a tube and swells its flank, which then overhangs
        self.seg_cut = []
        for sg in tree.segs:
            if sg.parent < 0:
                pz, py = 0.0, -1.0                                  # the stem arrives straight down
            else:
                pa = tree.segs[sg.parent]
                pz, py = pa.z1 - pa.z0, pa.y1 - pa.y0
            cz, cy = sg.z1 - sg.z0, sg.y1 - sg.y0
            np_, nc = math.hypot(pz, py), math.hypot(cz, cy)
            pz, py, cz, cy = pz / np_, py / np_, cz / nc, cy / nc
            if abs(pz * cy - py * cz) < 0.05:                       # straight on: no corner, and almost no fillet
                self.seg_cut.append(None)
                continue
            n1 = (-py, pz) if (-py * cz + pz * cy) > 0 else (py, -pz)       # off the parent's line, toward the branch
            n2 = (-cy, cz) if (cy * pz - cz * py) > 0 else (cy, -cz)        # off the branch's line, back up the parent
            # and no wider (x) than the parent: a fillet bulges across the tree's plane toward the other fluid
            r_par = tree.stem_r if sg.parent < 0 else tree.segs[sg.parent].r
            self.seg_cut.append((n1, n2, r_par))
        self.HELPERS = _WGSL_COMMON + self.wgsl_fn("")
        self.WGSL = "return PFX_part(p);"

    def sdf_bounds(self):
        return self.bounds_min, self.bounds_max

    # ── NumPy ──────────────────────────────────────────────────────────────

    def sdf_xyz(self, x, y, z):
        t, d = self.t, self.d
        # the stem, swinging from its port to the tree's axis
        u = _ss((y - (d.y_root + G_STEM)) / L_SLEW)
        zc = t.z_port * u
        ds = np.maximum(self.k_stem * (_norm(x - t.x, z - zc) - t.stem_r), np.maximum(d.y_root - y, y - (d.y_seat + 0.1)))
        dd = ds
        # the forks, each filleted into the branch it grows from
        for sg, k, cut in zip(t.segs, self.seg_k, self.seg_cut):
            c = _capsule(x, y, z, (t.x, sg.y0, sg.z0), (t.x, sg.y1, sg.z1), sg.r)
            f = _smin(dd, c, k)
            if cut is not None:                                # the fillet adds only inside the bend
                (a1, b1), (a2, b2), r_par = cut
                f = np.maximum(f, -np.minimum((z - sg.z0) * a1 + (y - sg.y0) * b1, (z - sg.z0) * a2 + (y - sg.y0) * b2))
                f = np.maximum(f, np.abs(x - t.x) - r_par)
            dd = np.minimum(np.minimum(dd, c), f)
        # the leaves: straight down, then sliding into the mixing plane as they turn into slots, then knife edges
        for lf in t.leaves:
            c = _capsule(x, y, z, (t.x, d.y_node, lf.z), (t.x, d.y_m, lf.z), lf.r)
            v = _ss((d.y_m - y) / LM)
            xc = t.x * (1.0 - v)
            hx = lf.r + (H / 2 - lf.r) * v
            hz = lf.r + (lf.a - lf.r) * v
            cr = np.minimum(lf.r + (CR - lf.r) * v, np.minimum(hx, hz))
            dm = np.maximum(_rrect(x - xc, z - lf.z, hx, hz, cr), np.maximum(y - d.y_m, d.h_w - y))
            w = np.clip(y / d.h_w, 0.0, 1.0)
            hzw = lf.b + (lf.a - lf.b) * w
            dw = np.maximum(_rrect(x, z - lf.z, H / 2, hzw, CR), np.maximum(y - d.h_w, -0.05 - y))
            # the whole leaf scaled at once (its pieces meet on one scale, so no cap shows through the gradient)
            dd = np.minimum(dd, min(lf.k, self.k_wedge) * np.minimum(c, np.minimum(dm, dw)))
        return dd

    def sdf_numpy(self, p, k):
        return self.sdf_xyz(p[:, 0], p[:, 1], p[:, 2])

    # ── WGSL ───────────────────────────────────────────────────────────────

    def wgsl_fn(self, tag):
        """WGSL for `fn PFX_part<tag>(p: vec3<f32>) -> f32`, the same formula with the numbers baked in."""
        F, t, d = _f, self.t, self.d
        L = [f"fn PFX_part{tag}(p: vec3<f32>) -> f32 {{",
             f"    let u = PFX_ss((p.y - {F(d.y_root + G_STEM)}) / {F(L_SLEW)});",
             f"    let zc = {F(t.z_port)} * u;",
             f"    var dd = max({F(self.k_stem)} * (length(vec2<f32>(p.x - {F(t.x)}, p.z - zc)) - {F(t.stem_r)}), "
             f"max({F(d.y_root)} - p.y, p.y - {F(d.y_seat + 0.1)}));"]
        for sg, k, cut in zip(t.segs, self.seg_k, self.seg_cut):
            L.append("    {")
            L.append(f"        let c = PFX_cap(p, vec3<f32>({F(t.x)}, {F(sg.y0)}, {F(sg.z0)}), "
                     f"vec3<f32>({F(t.x)}, {F(sg.y1)}, {F(sg.z1)}), {F(sg.r)});")
            f = f"PFX_smin(dd, c, {F(k)})"
            if cut is not None:
                (a1, b1), (a2, b2), r_par = cut
                f = (f"max(max({f}, -min((p.z - {F(sg.z0)}) * {F(a1)} + (p.y - {F(sg.y0)}) * {F(b1)}, "
                     f"(p.z - {F(sg.z0)}) * {F(a2)} + (p.y - {F(sg.y0)}) * {F(b2)})), abs(p.x - {F(t.x)}) - {F(r_par)})")
            L.append(f"        dd = min(min(dd, c), {f});")
            L.append("    }")
        L.append(f"    let v = PFX_ss(({F(d.y_m)} - p.y) / {F(LM)});")
        L.append(f"    let xc = {F(t.x)} * (1.0 - v);")
        L.append(f"    let ycap = max(p.y - {F(d.y_m)}, {F(d.h_w)} - p.y);")
        L.append(f"    let w = clamp(p.y / {F(d.h_w)}, 0.0, 1.0);")
        L.append(f"    let ywcap = max(p.y - {F(d.h_w)}, {F(-0.05)} - p.y);")
        for lf in t.leaves:
            L.append("    {")
            L.append(f"        let c = PFX_cap(p, vec3<f32>({F(t.x)}, {F(d.y_node)}, {F(lf.z)}), "
                     f"vec3<f32>({F(t.x)}, {F(d.y_m)}, {F(lf.z)}), {F(lf.r)});")
            L.append(f"        let hx = {F(lf.r)} + {F(H / 2 - lf.r)} * v;")
            L.append(f"        let hz = {F(lf.r)} + {F(lf.a - lf.r)} * v;")
            L.append(f"        let cr = min({F(lf.r)} + {F(CR - lf.r)} * v, min(hx, hz));")
            L.append(f"        let dm = max(PFX_rrect(p.x - xc, p.z - {F(lf.z)}, hx, hz, cr), ycap);")
            L.append(f"        let hzw = {F(lf.b)} + {F(lf.a - lf.b)} * w;")
            L.append(f"        let dw = max(PFX_rrect(p.x, p.z - {F(lf.z)}, {F(H / 2)}, hzw, {F(CR)}), ywcap);")
            L.append(f"        dd = min(dd, {F(min(lf.k, self.k_wedge))} * min(c, min(dm, dw)));")
            L.append("    }")
        L.append("    return dd;")
        L.append("}")
        return "\n".join(L) + "\n"


class MixPart(CustomSDF):
    """The mixed stream: the wide channel, the taper, the narrow channel snaking across the chip's width, and
    the outlet bore on down the flow axis to its port's floor."""

    LIPSCHITZ = 1.0

    def __init__(self, d, **kwargs):
        super().__init__(**kwargs)
        self.d = d
        self.tan = math.tan(math.radians(TAPER_DEG))
        self.cos = math.cos(math.radians(TAPER_DEG))
        # the bore's crown: a 45 deg cone whose tip is OUT_BORE_R above the last leg's axis, so it meets the
        # leg at the bore's full radius and nothing faces down where the two join
        self.y_btip = d.y_out + OUT_BORE_R
        self.y_bend = d.y_oseat - 0.5                          # on into the port's crown (both open)
        xr = max(OUT_BORE_R, H / 2)
        zr = max(W / 2, max(abs(b[1]) + b[3] + _tip() for b in d.bends))
        self.bounds_min = (-xr - 0.05, self.y_bend - 0.05, -zr - 0.05)
        self.bounds_max = (xr + 0.05, 0.05, zr + 0.05)
        self.HELPERS = _WGSL_COMMON + self.wgsl_fn("")
        self.WGSL = "return PFX_part(p);"

    def sdf_bounds(self):
        return self.bounds_min, self.bounds_max

    def sdf_xyz(self, x, y, z):
        d = self.d
        slab = _box(x, y, z, (-H / 2, -L_SLAB, -W / 2), (H / 2, 0.0, W / 2))
        hw = WN / 2 + (y - d.y_te) * self.tan
        trap = np.maximum(np.maximum((np.abs(z) - hw) * self.cos, np.abs(x) - H / 2),
                          np.maximum(y - (-L_SLAB), d.y_te - y))
        narrow = _box(x, y, z, (-H / 2, d.y_in, -WN / 2), (H / 2, d.y_te, WN / 2))
        for yk, za, zb in d.legs:
            narrow = np.minimum(narrow, _leg(x, y, z, yk, za, zb))
        for b in d.bends:
            narrow = np.minimum(narrow, _bend(x, y, z, b))
        bore = np.maximum(_crowned(_norm(x, z), y, OUT_BORE_R, self.y_btip), self.y_bend - y)
        return np.minimum(np.minimum(slab, trap), np.minimum(narrow, bore))

    def sdf_numpy(self, p, k):
        return self.sdf_xyz(p[:, 0], p[:, 1], p[:, 2])

    def wgsl_fn(self, tag):
        F, d = _f, self.d
        snake = [f"    narrow = min(narrow, PFX_leg(p, {F(yk)}, {F(za)}, {F(zb)}));" for yk, za, zb in d.legs]
        for kind, zc, yc, R, s in d.bends:
            ring = f"PFX_ring(p, {F(zc)}, {F(yc)}, {F(R)})"
            if kind == "u":
                cut = f"{F(s)} * ({F(zc)} - p.z)"
            elif kind == "in":
                cut = (f"max(p.z - {F(zc)}, (p.y - {F(yc)}) * {F(_C_R)} + (abs(p.z) - {F(WN / 2)}) * {F(_S_R)})")
            else:
                cut = f"max({F(s)} * (p.z - {F(zc)}), {F(yc)} - p.y)"
            snake.append(f"    narrow = min(narrow, max({ring}, {cut}));")
        snake = "\n".join(snake)
        return f"""fn PFX_part{tag}(p: vec3<f32>) -> f32 {{
    let slab = PFX_box(p, vec3<f32>({F(-H / 2)}, {F(-L_SLAB)}, {F(-W / 2)}), vec3<f32>({F(H / 2)}, 0.0, {F(W / 2)}));
    let hw = {F(WN / 2)} + (p.y - {F(d.y_te)}) * {F(self.tan)};
    let trap = max(max((abs(p.z) - hw) * {F(self.cos)}, abs(p.x) - {F(H / 2)}), max(p.y - {F(-L_SLAB)}, {F(d.y_te)} - p.y));
    var narrow = PFX_box(p, vec3<f32>({F(-H / 2)}, {F(d.y_in)}, {F(-WN / 2)}), vec3<f32>({F(H / 2)}, {F(d.y_te)}, {F(WN / 2)}));
{snake}
    let bore = max(PFX_crowned(length(p.xz), p.y, {F(OUT_BORE_R)}, {F(self.y_btip)}), {F(self.y_bend)} - p.y);
    return min(min(slab, trap), min(narrow, bore));
}}
"""


def _ports_np(d, x, y, z):
    """The threaded ports: two down from the top face to their printed flat floors, one up from the bottom face
    (crowned: its floor prints roof-first, so its thread stops where the crown starts)."""
    out = np.full_like(x, 1e9)
    for t in (d.A, d.B):
        u, w = x - t.x, z - t.z_port                        # (x, z, -y) is right-handed: the fitting screws in -y
        r = _norm(u, w)
        out = np.minimum(out, np.minimum(np.maximum(r - THREAD_R, d.y_seat - y),
                                         _groove(d.y_top - y, r, np.arctan2(w, u), THREAD_L)))
    r = _norm(x, z)                                         # (z, x, y) is right-handed: the fitting screws in +y
    out = np.minimum(out, _crowned(r, y, THREAD_R, d.y_oseat))
    return np.minimum(out, _groove(y - d.y_bot, r, np.arctan2(x, z), d.out_thread_l))


class ChipBody(CustomSDF):
    """The printed chip: a block with rounded vertical edges, minus the fluid (and GAP) and the threaded ports."""

    LIPSCHITZ = 1.0

    def __init__(self, parts, d, **kwargs):
        super().__init__(**kwargs)
        self.pa, self.pb, self.pm = parts
        self.d = d
        self.bounds_min = (-CHIP_T, d.y_bot, -d.chip_hz)
        self.bounds_max = (CHIP_T, d.y_top, d.chip_hz)
        F = _f
        ext = [f"max(PFX_rrect(p.x, p.z, {F(CHIP_T)}, {F(d.chip_hz)}, {F(CHIP_CORNER)}), "
               f"max({F(d.y_bot)} - p.y, p.y - {F(d.y_top)}))"]
        L = ["fn PFX_ports(p: vec3<f32>) -> f32 {", "    var out = 1e9;"]
        for t in (d.A, d.B):
            L += ["    {",
                  f"        let u = p.x - {F(t.x)};",
                  f"        let w = p.z - {F(t.z_port)};",
                  "        let r = length(vec2<f32>(u, w));",
                  f"        out = min(out, min(max(r - {F(THREAD_R)}, {F(d.y_seat)} - p.y), "
                  f"PFX_groove({F(d.y_top)} - p.y, r, atan2(w, u), {F(THREAD_L)})));",
                  "    }"]
        L += ["    let r = length(p.xz);",
              f"    out = min(out, PFX_crowned(r, p.y, {F(THREAD_R)}, {F(d.y_oseat)}));",
              f"    return min(out, PFX_groove(p.y - {F(d.y_bot)}, r, atan2(p.x, p.z), {F(d.out_thread_l)}));",
              "}"]
        self.HELPERS = (_WGSL_COMMON + "\n".join(L) + "\n" + self.pa.wgsl_fn("A") + self.pb.wgsl_fn("B")
                        + self.pm.wgsl_fn("M"))
        self.WGSL = f"""
    let body = {ext[0]};
    let fluid = min(PFX_partA(p), min(PFX_partB(p), PFX_partM(p))) - {F(GAP)};
    return max(body, -min(fluid, PFX_ports(p)));"""

    def sdf_bounds(self):
        return self.bounds_min, self.bounds_max

    def cavity(self, x, y, z):
        """Everything the chip leaves open: fluid (with GAP) and the threaded ports."""
        fluid = np.minimum(self.pa.sdf_xyz(x, y, z), np.minimum(self.pb.sdf_xyz(x, y, z), self.pm.sdf_xyz(x, y, z)))
        return np.minimum(fluid - GAP, _ports_np(self.d, x, y, z))

    def sdf_numpy(self, p, k):
        x, y, z = p[:, 0], p[:, 1], p[:, 2]
        d = self.d
        body = np.maximum(_rrect(x, z, CHIP_T, d.chip_hz, CHIP_CORNER), np.maximum(d.y_bot - y, y - d.y_top))
        return np.maximum(body, -self.cavity(x, y, z))


# ═══════════════════════════════════════════════════════════════════════════
#  Report, scene, export
# ═══════════════════════════════════════════════════════════════════════════

def report(d=None):
    """Print the design against the tee; returns the model's numbers."""
    d = d or design()
    m = d.model
    print("Multilamination micromixer vs PEEK tee + 0.5 x 0.5 mm channel, at "
          f"{Q_UL_MIN:.0f} uL/min (1 : 3, {MU_A * 1e3:.1f} / {MU_B * 1e3:.1f} mPa s)")
    print(f"  mixed viscosity {m['mu_mix'] * 1e3:.2f} mPa s, D {m['D']:.2e} m^2/s, Re {m['Re']:.1f} in the narrow channel")
    print(f"  stripe period at the end      {m['period_end_um']:8.1f} um     tee {m['period_tee_um']:8.0f} um")
    print(f"  length to {100 * TARGET:.0f} % mixed          {m['L99']:8.1f} mm     tee {m['L99_tee']:8.0f} mm"
          f"   -> {m['ratio']:.0f}x shorter")
    print(f"  time to {100 * TARGET:.0f} % mixed            {m['t99']:8.2f} s      tee {m['t99_tee']:8.0f} s")
    print(f"  pressure, mixing path         {m['dp_mix']:8.0f} Pa     tee {m['dp_tee']:8.0f} Pa (to mixed)")
    print(f"  trees: {', '.join(f'{k} {v:.1f} Pa' for k, v in m['dp_tree'].items())} "
          f"(~{max(m['dp_tree'].values()) / 9.81:.1f} mm of water: pumps, not one pressure, set 1 : 3)")
    for k, v in m["shares"].items():
        print(f"  {k:8s} stripes within {100 * v[0.0]:.3f} % of their share (printed 25 um fat: {100 * v[0.025]:.2f} %)")
    print(f"  every stripe could be {m['break_even_thickening']:.1f}x thicker than modelled before the chip is only 2x "
          f"shorter")
    h_snake = d.y_te - d.y_out
    print(f"  narrow channel: a {len(d.legs)}-leg snake, {d.L_N:.1f} mm of channel in {h_snake:.1f} mm of chip, "
          f"{100 * TARGET:.0f} % mixed even with every stripe {STRIPE_MARGIN:.0f}x thicker than modelled "
          f"(needs {m['L_need']:.1f} mm)")
    print(f"  Dean number in its turns {m['De']:.1f}: at this flow the turns don't stir, the snake's gain is length "
          f"(residence) in a short chip")
    print(f"  chip {2 * CHIP_T:.0f} x {2 * d.chip_hz:.1f} x {d.y_top - d.y_bot:.1f} mm (x, z, height); ports 1/4-28 "
          f"flat-bottom, threads printed: inlets {THREAD_L:.1f} mm, outlet {d.out_thread_l:.1f} mm (check the drawing)")
    return m


def build_objects(d=None, body=True):
    d = d or design()
    sample = TreePart(d.A, d, name="Sample")
    reagent = TreePart(d.B, d, name="Reagent")
    mixed = MixPart(d, name="Mixed")

    def mat(color, emis=0.05, alpha=1.0, rough=0.1):
        m = Material(color=tuple(color), alpha=alpha, metallic=0.0, roughness=rough, ior=1.4)
        m.emissivity = emis
        m.radiance = [0.35 * float(c) for c in color]
        return m

    sample.material = mat((0.92, 0.38, 0.08))
    reagent.material = mat((0.08, 0.28, 0.92))
    mixed.material = mat((0.55, 0.32, 0.85), emis=0.04)
    objs = [sample, reagent, mixed]
    if body:
        chip = ChipBody(objs, d, name="Chip")
        chip.material = Material(color=(0.9, 0.92, 0.94), alpha=0.1, metallic=0.0, roughness=0.0, ior=1.5)
        chip.material.emissivity = 0.01
        chip.material.radiance = [0.55, 0.58, 0.62]
        objs.append(chip)
    return objs, d


def _camera(d):
    cy = 0.5 * (d.y_top + d.y_bot)
    span = d.y_top - d.y_bot
    return Camera(pos=(1.55 * span, cy + 0.3 * span, 0.85 * span), target=(0.0, cy, 0.0))


def build_scene(*, res=(1280, 720), headless=False, show_controls=False):
    objs, d = build_objects()
    return Scene(name="Multilamination Micromixer", res=res, camera=_camera(d), objects=objs,
                 show_controls=show_controls, rt_enabled=False, headless=headless)


def render(path, quick=False):
    """A headless path-traced picture of the chip, laid on its side so the
    flow runs left to right across a landscape frame: the inlets and their
    trees on the left, the snake and the outlet on the right, seen through
    the clear resin on a dark backdrop."""
    res, spp = ((800, 500), 24) if quick else ((1600, 1000), 256)
    objs, d = build_objects()
    # The chip stands 84 mm tall: laid flat (every part turned 90 deg about z,
    # all centred on the origin) its trees lie level, inlets to the left.
    for o in objs:
        o.orientation = (0.0, 0.0, math.sqrt(0.5), math.sqrt(0.5))
    cy = 0.5 * (d.y_top + d.y_bot)
    span = d.y_top - d.y_bot
    camera = Camera(pos=(-cy, 0.86 * span, 0.60 * span), target=(-cy, 0.0, 0.0))
    scene = Scene(name="Multilamination Micromixer", res=res, camera=camera, objects=objs, headless=True,
                  build_volume=None, background_color=(0.02, 0.02, 0.03), use_gradient=False)
    scene.show_bbox = False
    scene.show_floor = False
    scene.set_skylight(color=(0.8, 0.85, 0.9), intensity=0.35)
    scene.set_sun_lighting(direction=(0.6, 0.8, 0.4), color=(1.0, 0.97, 0.92), intensity=5.0)
    scene.render_mode = "full"            # glass, metal and bounced light (the window opens in "low")
    scene.save_image(path, samples=spp, bounces=6)
    print(f"  wrote {path}")


def export_stl(path, step=0.1, backend=None):
    """Mesh the chip (marching cubes at `step` mm) and write an STL."""
    import trimesh
    from skimage import measure
    objs, d = build_objects()
    chip = objs[-1]
    lo, hi = map(np.asarray, chip.sdf_bounds())
    # Two and a half steps of margin: the half step keeps the faces that sit on round coordinates off
    # the sample planes at the default step, where marching cubes would make slivers of them.
    lo, hi = lo - 2.5 * step, hi + 2.5 * step
    shape = np.ceil((hi - lo) / step).astype(int) + 1
    axes = [lo[a] + step * np.arange(shape[a]) for a in range(3)]
    if backend is None:
        try:
            from fluidform.ir import wgsl_run
            backend = "wgsl" if wgsl_run.available() else "numpy"
        except Exception:
            backend = "numpy"
    vol = np.empty(shape, np.float32)
    for i in range(shape[0]):                                # a slice at a time: the grid is large at 0.1 mm
        P = np.stack(np.meshgrid([axes[0][i]], axes[1], axes[2], indexing="ij"), -1).reshape(-1, 3)
        vol[i] = np.asarray(chip.evaluate(P, backend=backend), np.float32).reshape(shape[1], shape[2])
    vol[np.abs(vol) < 1e-6] = 1e-6       # a sample on a face is 0 on NumPy and +-1e-8 on the GPU: call both outside
    verts, faces, _, _ = measure.marching_cubes(vol, 0.0, spacing=(step,) * 3)
    mesh = trimesh.Trimesh(verts + lo, faces[:, ::-1])
    mesh.export(path)
    print(f"  wrote {path}: {len(mesh.faces):,} triangles")
    return mesh


if __name__ == "__main__":
    args = sys.argv[1:]

    def _opt(name):
        return args[args.index(name) + 1] if name in args else None

    if "--render" in args:
        report()
        render(_opt("--render"), quick="--quick" in args)
    elif "--stl" in args:
        report()
        export_stl(_opt("--stl"))
    elif "--report" in args:
        report()
    else:
        report()
        build_scene(show_controls=True).start()
