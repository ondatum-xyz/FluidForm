"""
Gyroid Counterflow Heat Exchanger
=================================
A printed liquid-to-liquid heat exchanger for a small water-cooling loop
(about 2 L/min a side: a chiller loop against a process loop, or a laser's
cooling circuit against plant water). The core is one graded gyroid: a
triply periodic minimal surface splits space into two labyrinths that never
touch, so one thickened surface gives two separate fluid networks with a
large shared wall between them.

    * Hot circuit (red)   axial: in through a G1/2 port at one end, out
                          through the other, through the `field < -t`
                          labyrinth.
    * Cold circuit (blue) tangential: a G3/8 port on top of each plenum,
                          diagonally opposite seen from above, drops into a
                          volute header (an open ring channel in a pointed
                          collar round the plenum) that feeds the `field > +t`
                          labyrinth all the way round. It runs against the
                          hot stream: counterflow.
    * Wall                the `|field| <= t` membrane between them.
    * Housing             a waisted barrel with swollen end plenums, ISO 1179
                          port bosses, and a printable cradle: a teardrop keel
                          under everything that widens into saddle feet, a rib
                          under the waist, and a mounting plate with four
                          counterbored M5 holes that bolt it down from above.

The baseline is a compact shell-and-tube exchanger with the same ports, duty
and mounting plate (`ShellAndTube`: 19 tubes of 6 mm in a 2 in 316L shell,
segmental baffles, cast end caps). At the same total pumping power the gyroid
core gives about 5x its UA per kilogram (2.3x with the gyroid's heat transfer
halved and its pressure drop doubled). Per litre of envelope it is only about
1.7x, and below 1x in that pessimistic case: the gain is in mass, not size.
The model is `thermal_report()`; run this file with --report to print it.

The geometry
------------
One scalar field drives all three core parts. The hot, cold and wall domains
are thresholds of the same field, so they tile the core exactly, whatever the
field does, and the two fluids can never mix:

    field = own(mix(gyroid(cell), gyroid(2 cell), grade) * skin)

* grade      0 in the bulk, easing to 1 round each cold header: the lattice
             doubles its cell there, a sparser zone that spreads the incoming
             cold stream across the plenum before the fine cells.
* skin       within `skin_band` of the housing the gyroid fades to wall, which
             fills the slivers of channel that clipping the lattice would seal.
* own        each port opens into its own fluid only. In each cold header and
             up each cold bore the hot labyrinth turns cold, but the gyroid's
             sheets stay, as fins, and a 0.8 mm plate (a level set of the
             distance to that zone) closes off each hot channel where it ends.
             Each hot port's end of the dome, beyond a steep plane, is all hot,
             behind the same plate.

Why not a bias that fades the field to one fluid? Sweeping a gyroid through
its levels pinches its channels into blobs, and the wall shells round those
hang in the air: islands, the print fails. Ownership that keeps the sheets
has none: a plate that is a level set of the distance to a zone with steep
faces always meets sheets that carry on below it, and the lattice only ends
on cuts with nothing hanging off them (level cuts with open space above, or
the steep plane under each hot zone).

Clipping a blended gyroid can still leave a pocket of one fluid with
no way to its port: trapped powder, and dead volume. The builder scans the
field at 0.2 mm, finds every such pocket and plugs it with wall
(`_seal_closed_cells`; the plugs are live parameters, not new code).

Every part is a `CustomSDF`. Its WGSL and NumPy are generated from one Python
formula (`_Trace` records the operations of the NumPy code as WGSL `let`s), so
the two can't drift apart; the test checks they agree anyway.

Printing
--------
The part prints the way it stands: plate on the bed, cold ports up. Outside,
every downward face is at least 50 deg from horizontal (the keels, the cold
bosses' prop cones). Inside: the hot bores have full teardrop crowns, the
cold headers' ceilings are 55 deg flanks. The port threads are printed, full
form (`_thread`): the vertical cold threads all the way round, their
downward flanks the Whitworth form's own 27.5 deg (0.86 mm of overhang a
turn, which LPBF builds, rougher); the horizontal hot threads round the
lower 260 deg, under a teardrop crown that stops 2 mm inside the face, so
the seal face is whole and the last 2 mm of thread is round, under a
19 mm arch (the test bounds its span; expect dross on its top crests).
Chase the threads with a tap. The fluids stop inside the minor diameter,
so no fluid fills a thread. The gyroid
itself has horizontal points, as any periodic surface must, but on a minimal
surface height is a harmonic function, so it has no local low point: every
horizontal point is a saddle, an arch held up on two sides. They are small
(the test bounds each patch's span), and the island scan shows nothing hangs
in the air.

Numbers and assumptions
-----------------------
    duty        water both sides, 2.0 L/min each, hot in 60 C, cold in 20 C;
                properties at the 40 C mean (rho 992, mu 0.653 mPa s,
                k 0.631 W/m K, cp 4179 J/kg K, Pr 4.32)
    gyroid side each labyrinth treated as a porous medium, with its porosity
                and wetted area per volume measured from the SDF: heat transfer
                by Wakao & Kaguei's interstitial correlation (Wakao, Kaguei &
                Funazkri, Chem. Eng. Sci. 34 (1979) 325), Nu_p = 2 +
                1.1 Re_p^0.6 Pr^(1/3) with d_p = 6 (1 - eps) / a_v; pressure by
                Ergun (Chem. Eng. Prog. 48 (1952) 89). Gyroid-specific fits
                exist (e.g. Iyer et al., Appl. Therm. Eng. 209 (2022) 118192),
                but the classical pair is used here because its constants are
                verifiable. Sensitivity: the claim holds with gyroid h halved
                and Ergun doubled (`thermal_report(h_scale=0.5, dp_scale=2)`).
                The core is taken as pure counterflow, ignoring header mixing.
    baseline    tubes: Hausen's thermally developing laminar Nu (or Gnielinski
                above Re 2300), Darcy 64/Re (Churchill otherwise); shell:
                Kern's method (h and baffle-crossing pressure drop). 316L
                stainless, 0.5 mm tube wall, 1.2 mm shell, 6 mm tubesheets,
                cast 316 end caps. Same G1/2 / G3/8 ports, same mounting plate.
    both        epsilon-NTU counterflow; port, plenum and header losses as
                1.5 velocity heads in each port (entry + exit) on both designs.
                Same metal-wall conduction model.
    material    printed AlSi10Mg, 2.67 g/cm^3, k 130 W/m K as built; gyroid
                wall about 0.6 mm (the test checks >= 0.4 mm everywhere;
                the least is about 0.47), housing 2 mm.
    ports       ISO 228-1 G threads with ISO 1179-1 spot faces: G1/2 hot (14
                tpi, thread depth 14, spot face 34), G3/8 cold (19 tpi, 12,
                28). Threads printed right-hand, Whitworth form (55 deg,
                rounded crest and root) grown 0.1 mm radially, so the minor
                dia is 0.2 over basic (ISO 228-1 allows +0.45 / +0.54);
                2 mm of full thread past the depth. Faces printed 0.5 mm
                long for facing after printing. M5 ISO 4762
                screws: 5.5 clearance (ISO 273 medium), counterbore 10 x 5.4.
                Rounded values: check the standards before cutting metal.
    rating      pressure: the wall is about 0.6 mm and unbraced only across a
                cell, so treat this as a low-pressure loop part (a few bar);
                proof-test it.

Run:
    python Examples/Advanced/example_heat_exchanger.py            # interactive
    python Examples/Advanced/example_heat_exchanger.py --report   # the comparison
    python Examples/Advanced/example_heat_exchanger.py --render out.png

`main.py` at the repo root re-exports this module.
"""

import math
import sys
from dataclasses import dataclass, fields

import numpy as np
import taichi as ti

from fluidform.custom_sdf import CustomSDF
from fluidform.geometry_object import Material
from fluidform.scene_renderer import BuildVolume, Camera, Scene

# ── Materials ────────────────────────────────────────────────────────────────
# Red and blue glass fluids either side of a copper-coated glass wall, in a
# copper housing. The IORs are low on purpose: every one of the core's
# hundreds of fluid/wall interfaces is drawn as a glass surface, and full
# glass refraction would scramble the lattice into noise.
HOT_GLASS = dict(color=(0.85, 0.08, 0.08), ior=1.33)
COLD_GLASS = dict(color=(0.08, 0.22, 0.90), ior=1.33)
WALL_GLASS = dict(color=(0.88, 0.46, 0.26), ior=1.15, metallic=0.35)
COPPER = dict(color=(0.86, 0.45, 0.28), roughness=0.3)

RHO_PRINT = 2.67e3       # kg/m^3, AlSi10Mg
K_PRINT = 130.0          # W/m K, AlSi10Mg as built
RHO_STEEL = 7.98e3       # kg/m^3, 316L
K_STEEL = 16.0           # W/m K

# ISO 228-1 G threads and ISO 1179-1 port dimensions, mm (rounded: check the
# standards before cutting metal): major dia, threads per inch, thread depth,
# spot-face dia. The minor dia follows from the Whitworth form (WHIT).
G_PORTS = {
    "G3/8": dict(major=16.662, tpi=19, depth=12.0, spot=28.0),
    "G1/2": dict(major=20.955, tpi=14, depth=14.0, spot=34.0),
}
for _g in G_PORTS.values():
    _g["pitch"] = 25.4 / _g["tpi"]
    _g["minor"] = _g["major"] - 1.280654 * _g["pitch"]
# The Whitworth form (ISO 228-1, BS 84), per unit pitch: fundamental triangle
# height H, thread depth h, crest and root radius r; flanks at 27.5 deg.
WHIT = dict(H=0.960491, h=0.640327, r=0.137329, half_angle=27.5)
THREAD_CLR = 0.1         # mm: the printed thread's form grown by this, radially
# M5 socket-head cap screw, ISO 4762: clearance (ISO 273 medium), counterbore.
M5 = dict(clear=5.5, cbore=10.0, cbore_depth=5.4)
STOCK = 0.5              # mm of machining stock on the spot faces

_HOT, _COLD, _WALL, _HOUSING, _SCAN = range(5)
_MAX_PLUGS = 32


def _glass(color, ior, metallic=0.0) -> Material:
    return Material(color=ti.Vector(list(color)), alpha=0.3, metallic=metallic,
                    roughness=0.0, ior=ior)


# ── One formula, two languages ───────────────────────────────────────────────
# The geometry below is written once against a tiny backend `m`: on NumPy it
# runs on arrays; on `_Trace` it records each operation as a WGSL `let`, which
# becomes the CustomSDF's WGSL body. Branches are `m.where` (both sides are
# evaluated; WGSL `select`), so the code has no data-dependent Python `if`.

class _NP:
    sin, cos, sqrt, abs = np.sin, np.cos, np.sqrt, np.abs
    min, max, floor, atan2 = np.minimum, np.maximum, np.floor, np.arctan2

    @staticmethod
    def where(c, a, b):
        return np.where(c, a, b)

    @staticmethod
    def clamp(x, lo, hi):
        return np.minimum(np.maximum(x, lo), hi)

    @staticmethod
    def hypot(a, b):
        return np.sqrt(a * a + b * b)

    @staticmethod
    def and_(a, b):
        return np.logical_and(a, b)


def _lit(x) -> str:
    if isinstance(x, _W):
        return x.s
    s = repr(float(x))
    if "e" not in s and "." not in s:
        s += ".0"
    return f"({s})" if s.startswith("-") else s


class _W:
    """A traced WGSL value (f32 or bool)."""

    def __init__(self, tr, s):
        self.tr, self.s = tr, s

    def _bin(self, o, op, rev=False):
        a, b = (_lit(o), self.s) if rev else (self.s, _lit(o))
        return self.tr.let(f"{a} {op} {b}")

    __add__ = lambda s, o: s._bin(o, "+")
    __radd__ = lambda s, o: s._bin(o, "+", True)
    __sub__ = lambda s, o: s._bin(o, "-")
    __rsub__ = lambda s, o: s._bin(o, "-", True)
    __mul__ = lambda s, o: s._bin(o, "*")
    __rmul__ = lambda s, o: s._bin(o, "*", True)
    __truediv__ = lambda s, o: s._bin(o, "/")
    __rtruediv__ = lambda s, o: s._bin(o, "/", True)
    __lt__ = lambda s, o: s._bin(o, "<")
    __gt__ = lambda s, o: s._bin(o, ">")
    __le__ = lambda s, o: s._bin(o, "<=")
    __ge__ = lambda s, o: s._bin(o, ">=")

    def __neg__(self):
        return self.tr.let(f"-{self.s}")


class _Trace:
    def __init__(self):
        self.lines, self.n = [], 0

    def let(self, expr):
        name = f"t{self.n}"
        self.n += 1
        self.lines.append(f"let {name} = {expr};")
        return _W(self, name)

    def _f(self, fn, *a):
        return self.let(f"{fn}({', '.join(_lit(x) for x in a)})")

    def sin(self, x): return self._f("sin", x)
    def cos(self, x): return self._f("cos", x)
    def sqrt(self, x): return self._f("sqrt", x)
    def abs(self, x): return self._f("abs", x)
    def floor(self, x): return self._f("floor", x)
    def atan2(self, y, x): return self._f("atan2", y, x)
    def min(self, a, b): return self._f("min", a, b)
    def max(self, a, b): return self._f("max", a, b)
    def clamp(self, x, lo, hi): return self._f("clamp", x, lo, hi)
    def where(self, c, a, b): return self._f("select", b, a, c)
    def hypot(self, a, b): return self.let(f"length(vec2<f32>({_lit(a)}, {_lit(b)}))")
    def and_(self, a, b): return self.let(f"{_lit(a)} && {_lit(b)}")


class _Params:
    """Named parameters: floats on NumPy, `k[i]` when tracing."""

    def __init__(self, names, values, tr=None):
        self._i = {n: i for i, n in enumerate(names)}
        self._v, self._tr = values, tr

    def __getattr__(self, name):
        i = self._i[name]
        return _W(self._tr, f"k[{i}]") if self._tr is not None else self._v[i]

    def index(self, name):
        return self._i[name]


# ── Design ───────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Design:
    """Every dimension the formulas read, in mm, local frame: flow axis = X,
    +Y up (the build direction), origin at the core's centre. The part's
    world position is local + (0, y0, 0), which stands the plate on Y = 0.
    Every field is a live parameter of the CustomSDFs."""
    half_len: float
    plenum_r: float
    waist_r: float
    xp: float             # |x| of the plenums and cold ports
    prof_k: float         # the core profile's scale: the waist's Lipschitz bound
    dome_a: float
    dome_b: float
    hot_end_r: float      # the dome flattens to this radius across the hot port
    wall: float
    header_h: float
    hcos: float           # header flank direction (sin, cos of its angle)
    hsin: float
    header_round: float
    header_blend: float
    join_round: float
    reach: float          # outer radius of the header ridges
    keel_c: float         # cos / sin of the keel faces' angle off the bottom
    keel_s: float
    flare_k: float        # 1 / tan(print angle): the cold bosses' prop cones
    # hot ports (axial)
    hot_r: float          # flow bore
    hot_thread_r: float   # printed threaded bore: the thread's minor radius + THREAD_CLR
    hot_min_r: float      # the thread's basic minor radius (D1 / 2)
    hot_pitch: float
    hot_tk: float         # the thread groove's Lipschitz scale (the helix's lead)
    hot_boss_r: float
    hot_thread_x: float   # |x| where the thread starts
    hot_land_x: float     # |x| where the crown stops: the thread is round from here out
    collar_end: float     # |x| of the printed boss face (machined face + STOCK)
    hot_pipe_end: float
    # cold ports (vertical, tangential)
    cold_r: float
    cold_thread_r: float
    cold_min_r: float
    cold_pitch: float
    cold_tk: float
    cold_boss_r: float
    cold_z: float
    cold_thread_y: float
    boss_end: float       # y of the printed boss face
    flare_y: float
    cold_pipe_end: float
    cold_blend: float
    hot_blend: float
    boss_blend: float
    # mounting
    base_top: float
    bed: float
    rib_half: float
    rib_rise: float
    foot_end: float
    bolt_x: float
    bolt_z: float
    bolt_r: float
    cbore_r: float
    cbore_floor: float
    mboss_r: float
    mboss_top: float
    plate_hx: float
    plate_hz: float
    plate_round: float
    win_hx: float         # lightening windows: |x| extent, z range, corner radius
    win_z0: float
    win_z1: float
    win_round: float
    # the field
    freq: float
    level: float
    skin_band: float
    edge_round: float
    bias: float
    grade_in: float
    grade_out: float
    own_margin: float
    cap_slope: float
    own_reach: float
    bore_own_r: float
    hz_x0: float          # the hot zone: |x|, y beyond a plane through
    hz_y0: float          # (hz_x0, hz_y0) with normal (hz_nx, hz_ny)
    hz_nx: float
    hz_ny: float
    col_top: float        # the cold bores' columns of lattice end here
    inv_lip: float
    plug_band: float
    # hot port and cold port names, cell size (for reporting only)
    cell: float

    @property
    def y0(self) -> float:
        return -self.bed

    @property
    def names(self):
        return [f.name for f in fields(self)]

    @property
    def values(self):
        return [float(getattr(self, n)) for n in self.names]


def design(length=130.0, diameter=48.0, waist_ratio=0.72, cell_size=5.0, wall_level=0.5,
           housing_wall=2.0, skin_band=1.5, edge_round=1.2, hot_port="G1/2", cold_port="G3/8",
           hot_bore=16.0, cold_bore=12.0, plate_thickness=5.0, overhang_deg=45.0) -> Design:
    """Derive every dimension (mm) from the few that matter.

    length, diameter : the core, dome tip to dome tip and at the plenums
    waist_ratio      : core diameter at the centre / at the plenums
    cell_size        : gyroid period in the heat-transfer bulk (it doubles round the
                       cold headers)
    wall_level       : wall half-thickness in gyroid level-set units (0.5 is about
                       0.57 mm at a 5 mm cell)
    hot_port, cold_port : G thread sizes (G_PORTS); hot_bore, cold_bore the flow bores
    overhang_deg     : the printer's self-supporting angle from horizontal; outside
                       faces are designed 5 deg steeper
    """
    hp, cp = G_PORTS[hot_port], G_PORTS[cold_port]
    if hot_bore >= hp["minor"] or cold_bore >= cp["minor"]:
        raise ValueError("a flow bore must be smaller than its port's thread minor diameter")
    half_len, plenum_r = length / 2.0, diameter / 2.0
    waist_r = plenum_r * waist_ratio
    xp = half_len - 0.4 * diameter      # the plenums: a fixed length from each end
    wall = housing_wall
    angle = math.radians(overhang_deg + 5.0)
    steep = math.tan(angle)
    hot_r, cold_r = hot_bore / 2.0, cold_bore / 2.0
    slope = (plenum_r - waist_r) * math.pi / (2.0 * xp)
    dome_a, dome_b = half_len - xp, plenum_r - hot_r
    # Cold headers: a rhombic ring section, flanks 10 deg steeper than the
    # overhang angle. The cold zone's fade follows these flanks into the core,
    # and the gyroid channels that end there take their slope.
    header_h = 1.25 * cold_r
    header_angle = math.radians(overhang_deg + 10.0)
    reach = plenum_r + header_h + wall / math.cos(header_angle)
    boss_blend = 0.75 * cold_r
    # Ports. A boss is the spot face plus 1.5 mm. The threads are printed:
    # the Whitworth form grown by THREAD_CLR (the minor dia comes out 0.2 mm
    # over basic, inside ISO 228-1's class tolerance; chase with a tap). The
    # horizontal hot threads keep a teardrop crown (it would be a 19 mm
    # ceiling), which stops a land short of the face so the seal face
    # stays whole.
    hot_boss_r = hp["spot"] / 2.0 + 1.5
    cold_boss_r = cp["spot"] / 2.0 + 1.5
    hot_thread_r = hp["minor"] / 2.0 + THREAD_CLR
    cold_thread_r = cp["minor"] / 2.0 + THREAD_CLR

    def lead_k(g):
        # The groove is a 2D profile in (axial phase, radius); the phase's
        # angular gradient adds pitch / (2 pi r) (r >= minor - 0.2 where the
        # profile is read), so scale by 1 / sqrt(1 + that^2).
        return 1.0 / math.sqrt(1.0 + (g["pitch"] / (2.0 * math.pi * (g["minor"] / 2.0 - 0.2))) ** 2)
    # The hot boss runs from the dome's end face for a wall, then the thread
    # depth plus 2 mm of full thread, then STOCK for facing.
    face_x = half_len + wall + hp["depth"] + 2.0
    collar_end = face_x + STOCK
    # Cold port: its axis on the core's surface (tangential), the boss face a
    # thread depth plus 2 mm above the highest point of the header under it.
    cold_z = plenum_r
    top_under = math.sqrt(max(reach ** 2 - max(cold_z - cold_boss_r, 0.0) ** 2, 0.0))
    face_y = top_under + cp["depth"] + 2.0
    boss_end = face_y + STOCK
    # Mounting: the keel is cut off two walls under the header ridges, on a
    # plate with four M5 holes far enough out that the screw heads and the
    # driver clear the body and the cold bosses from above.
    base_top = -(reach + 2.0 * wall)
    bed = base_top - plate_thickness
    bolt_r, cbore_r = M5["clear"] / 2.0, M5["cbore"] / 2.0
    mboss_r = cbore_r + 2.5
    mboss_top = base_top + 4.0
    bolt_x = xp
    bolt_z = max(reach + cbore_r + 2.5, cold_z + cold_boss_r + cbore_r + 1.5)
    corner = mboss_r + 2.0
    # The rib: under the keel's apex end to end; from the end of the plate's
    # foot it rises at the print angle to the hot boss's keel tip.
    keel_c, keel_s = math.cos(angle), math.sin(angle)
    boss_low = -hot_boss_r / keel_c
    foot_end = collar_end - (boss_low - bed) / steep
    freq = 2.0 * math.pi / cell_size
    bias = 1.6 + wall_level
    grade_in, grade_out = 0.25 * plenum_r, 0.7 * plenum_r
    # Ownership: each zone caps the field on its side, so the other fluid's
    # channels end on a plate `own_plate` thick that follows the zone's
    # surface, and only where the zone is: the cap is a ramp in the zone
    # distance, steep enough that the plate is that thick.
    own_margin, own_plate, own_reach = 0.2, 0.8, 1.0   # margin > the scan's wall growth
    cap_slope = 2.0 * wall_level / own_plate
    # The hot zone: the end of each dome beyond a steep plane from under the
    # hot port's mouth up to where the dome's ceiling is the print angle, so
    # it lies above everything it borders (the lattice ends in it on top cuts
    # only) and every bit of housing over it is steep.
    k = math.tan(angle) * dome_a / dome_b
    ex = k / math.sqrt(1.0 + k * k)
    hz_x0, hz_y0 = half_len, -(hot_r + 1.0)
    tx, ty = xp + ex * dome_a - hz_x0, hot_r + dome_b * math.sqrt(1.0 - ex * ex) - hz_y0
    hz_nx, hz_ny = ty / math.hypot(tx, ty), -tx / math.hypot(tx, ty)
    # Each cold bore's column of lattice: up from the equator past the top of
    # the header under it, where it ends on a level cut (the lattice's tops).
    col_top = math.sqrt((plenum_r + header_h) ** 2 - (cold_z - cold_r) ** 2) + 0.5
    plug_band = 2.0
    lip = max(2.0 * freq + 1.5 * 3.0 / (grade_out - grade_in)
              + 1.5 * max(1.5 / skin_band if skin_band > 0 else 0.0, 1.0 / own_reach), cap_slope)
    lip = max(lip, 1.5 * bias / plug_band)
    return Design(
        half_len=half_len, plenum_r=plenum_r, waist_r=waist_r, xp=xp,
        prof_k=min(1.0 / math.sqrt(1.0 + slope * slope), min(dome_a, dome_b) / dome_b),
        dome_a=dome_a, dome_b=dome_b, hot_end_r=hot_r,
        wall=wall, header_h=header_h, hcos=math.sin(header_angle), hsin=math.cos(header_angle),
        header_round=header_h, header_blend=1.5 * header_h, join_round=0.35 * cold_r,
        reach=reach, keel_c=keel_c, keel_s=keel_s, flare_k=1.0 / steep,
        hot_r=hot_r, hot_thread_r=hot_thread_r, hot_min_r=hp["minor"] / 2.0,
        hot_pitch=hp["pitch"], hot_tk=lead_k(hp), hot_boss_r=hot_boss_r,
        hot_thread_x=face_x - hp["depth"] - 2.0, hot_land_x=face_x - 2.0, collar_end=collar_end,
        hot_pipe_end=collar_end + 1.8 * hot_r,
        cold_r=cold_r, cold_thread_r=cold_thread_r, cold_min_r=cp["minor"] / 2.0,
        cold_pitch=cp["pitch"], cold_tk=lead_k(cp), cold_boss_r=cold_boss_r, cold_z=cold_z,
        cold_thread_y=face_y - cp["depth"] - 2.0, boss_end=boss_end,
        # The prop cone's tip: on the boss axis where it meets the header's
        # outer apex, inside the body, so the cone grows out of it (a tip
        # outside would start in mid-air).
        flare_y=-math.sqrt(max((plenum_r + header_h) ** 2 - cold_z ** 2, 0.0)),
        cold_pipe_end=boss_end + 1.5 * cold_r,
        cold_blend=0.4 * cold_r, hot_blend=0.4 * hot_r, boss_blend=boss_blend,
        base_top=base_top, bed=bed, rib_half=0.75 * wall, rib_rise=steep, foot_end=foot_end,
        bolt_x=bolt_x, bolt_z=bolt_z, bolt_r=bolt_r, cbore_r=cbore_r,
        cbore_floor=mboss_top - M5["cbore_depth"], mboss_r=mboss_r, mboss_top=mboss_top,
        plate_hx=bolt_x + corner, plate_hz=bolt_z + corner, plate_round=corner,
        win_hx=xp - 0.25 * diameter, win_z0=0.75 * wall + 3.0, win_z1=bolt_z + corner - 8.0,
        win_round=5.0,
        freq=freq, level=wall_level, skin_band=skin_band, edge_round=max(edge_round, 1e-3),
        bias=bias, grade_in=grade_in, grade_out=grade_out,
        own_margin=own_margin, cap_slope=cap_slope, own_reach=own_reach,
        bore_own_r=1.35 * cold_r,
        hz_x0=hz_x0, hz_y0=hz_y0, hz_nx=hz_nx, hz_ny=hz_ny, col_top=col_top,
        inv_lip=1.0 / lip,
        plug_band=plug_band, cell=cell_size,
    )


# ── The formulas (backend-agnostic: m is _NP or _Trace, P the parameters) ─────

def _smoothstep(m, e0, e1, x):
    t = m.clamp((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _smax(m, a, b, k):
    """Cubic smooth max: max(a, b) rounded over ~k (curvature-continuous)."""
    h = m.max(k - m.abs(a - b), 0.0) / k
    return m.max(a, b) + h * h * h * k / 6.0


def _smin(m, a, b, k):
    """Cubic smooth min: a union filleted over ~k; never above min(a, b)."""
    h = m.max(k - m.abs(a - b), 0.0) / k
    return m.min(a, b) - h * h * h * k / 6.0


def _teardrop_r(m, y, z, c, s):
    """Teardrop 'radius' in a (y, z) section: the distance from the axis
    above, and below the tangent points (at acos(c) off the bottom) the
    distance along the faces' normal, so `<= R` is a disc with a V keel of
    faces at the print angle under it. Lipschitz 1. Pass -y for a crown."""
    r = m.hypot(y, z)
    return m.where(-y > r * c, m.abs(z) * s - y * c, r)


def _capped(m, dr, da):
    """Exact SDF of a finite cylinder from its radial and axial slab distances."""
    return m.min(m.max(dr, da), 0.0) + m.hypot(m.max(dr, 0.0), m.max(da, 0.0))


def _slab(m, x, lo, hi):
    return m.abs(x - 0.5 * (lo + hi)) - 0.5 * (hi - lo)


def _header(m, P, ax, rho, smooth):
    """A cold header's rhombic section from |x| and a radius. Crisp for the
    cavity (its apex stays pointed); `smooth` rounds the ridge and the side
    corners for the outer skin (rounding only adds wall there)."""
    a = (ax - P.xp) * P.hcos
    b = (rho - P.plenum_r) * P.hsin
    if smooth:
        flanks = _smax(m, a, -a, P.header_round) - P.header_round / 6.0
        sides = _smax(m, b, -b, P.header_blend)
    else:
        flanks, sides = m.abs(a), m.abs(b)
    return flanks + sides - P.header_h * P.hsin


def _core_profile(m, P, ax, rho):
    """Conservative distance to the core's inner surface: a sin^2 waist out to
    the plenums, then a quarter-ellipse dome flattened across the hot port.
    Both pieces read (max(rho, hot_end_r) - plenum_r) * prof_k at |x| = xp,
    inside as well as on the surface, so the field is continuous there."""
    s = m.sin((0.5 * math.pi) * ax / P.xp)
    r = P.waist_r + (P.plenum_r - P.waist_r) * s * s
    ex = (ax - P.xp) / P.dome_a
    ey = m.max(rho - P.hot_end_r, 0.0) / P.dome_b
    return m.where(ax <= P.xp, (m.max(rho, P.hot_end_r) - r) * P.prof_k,
                   (m.hypot(ex, ey) - 1.0) * (P.dome_b * P.prof_k))


def _envelope(m, P, x, y, z):
    """The lattice's space: the core, the headers, and a column up each cold
    bore to col_top (so the lattice's sheets never end on a cut with open
    bore under it: that cut is level, and the open bore above)."""
    env, cav = _cold_cavity(m, P, x, y, z)
    for side in (1.0, -1.0):
        u, v, w = _cold_local(m, P, x, y, z, side)
        # The column is the cavity's own, inside the bore's radius: it stands
        # on the housing (on the blend under the bore, too), never over void.
        env = m.min(env, m.max(m.max(m.hypot(u, w) - P.cold_r, v - P.col_top), cav))
    return env


def _cold_cavity(m, P, x, y, z):
    """The core and headers, and that with the cold bores blended in (the
    housing's cavity, less the hot bores)."""
    ax, rho = m.abs(x), m.hypot(y, z)
    core = _smin(m, _core_profile(m, P, ax, rho), _header(m, P, ax, rho, False), P.join_round)
    bore = _cold_bore(m, P, x, y, z, P.cold_r, P.cold_thread_r, P.boss_end + 1.0)
    return core, _smin(m, core, bore, P.cold_blend)


def _cold_local(m, P, x, y, z, side):
    """(u, v, w) in one cold port's frame: origin on its axis at y = 0. side 1
    is the inlet (+x, +z), -1 the outlet, the inlet turned 180 deg about Y."""
    return side * x - P.xp, y, side * z - P.cold_z


def _cold_bore(m, P, x, y, z, r_flow, r_thread, top, bottom=0.0):
    """Both cold bores: the flow bore from `bottom` (the equator) up to the
    thread, the threaded bore from there to `top`."""
    d = None
    for side in (1.0, -1.0):
        u, v, w = _cold_local(m, P, x, y, z, side)
        rr = m.hypot(u, w)
        # The narrower flow bore runs 1 mm on into the thread: two capped
        # cylinders that only meet at a plane would leave a zero-thickness
        # sheet across the bore there (both distances are 0 on it).
        e = m.min(_capped(m, rr - r_flow, _slab(m, v, bottom, P.cold_thread_y + 1.0)),
                  _capped(m, rr - r_thread, _slab(m, v, P.cold_thread_y, top)))
        d = e if d is None else m.min(d, e)
    return d


def _gyroid(m, x, y, z, f):
    sx, sy, sz = x * f, y * f, z * f
    return m.sin(sx) * m.cos(sy) + m.sin(sy) * m.cos(sz) + m.sin(sz) * m.cos(sx)


def _steep_r(m, rh, y, c, s):
    """A 'radius' from horizontal and vertical offsets whose level sets are
    round round the equator and 50 deg cones (tangent, `c, s` the keel's cos
    and sin) above and below: every level set is printable, so a fade that
    follows them ends the gyroid channels in pointed caps, never flat ones.
    Lipschitz 1 (it is the distance to a point in that norm)."""
    r = m.sqrt(rh * rh + y * y)
    return m.where(m.abs(y) > r * c, rh * s + m.abs(y) * c, r)


def _cold_zone(m, P, x, y, z):
    """Distance outside the full-cold zones: each header, and each cold bore
    down to the equator with a cone under it. Crisp, and built only from
    faces at least 50 deg from horizontal, so the fade's level sets are too
    (rounding would put flat bottoms on them, and islands under those)."""
    rho = m.hypot(y, z)
    header = (m.abs((m.abs(x) - P.xp) * P.hcos) + m.abs((rho - P.plenum_r) * P.hsin)
              - P.header_h * P.hsin)
    d = header
    for side in (1.0, -1.0):
        u, v, w = _cold_local(m, P, x, y, z, side)
        e = _steep_r(m, m.hypot(u, w), m.max(-v, 0.0), P.keel_c, P.keel_s) - P.bore_own_r
        d = m.min(d, e)
    return m.max(d, 0.0)


def _hot_zone(m, P, x, y, z):
    """Distance outside the hot zones (the plane's far side, at each end)."""
    return m.max((P.hz_x0 - m.abs(x)) * P.hz_nx + (P.hz_y0 - y) * P.hz_ny, 0.0)


def _plugs_np(P, x, y, z, val):
    n = int(round(P.n_plugs))
    for i in range(n):
        o = P.index("n_plugs") + 1 + 5 * i
        cx, cy, cz, r, sg = (P._v[o + j] for j in range(5))
        d = _steep_r(_NP, np.hypot(x - cx, z - cz), y - cy, P.keel_c, P.keel_s) - r
        cap = P.level + P.bias * _smoothstep(_NP, 0.0, P.plug_band, d)
        val = sg * np.minimum(sg * val, cap)
    return val


def _plugs_wgsl(tr, P, x, y, z, val):
    """The plug loop, in WGSL: plug i caps its fluid's side of the field at the
    wall level inside a ball of the steep norm (_steep_r: round, with cones
    top and bottom, so where it cuts a neighbouring channel the cut prints),
    easing off over `plug_band` outside it."""
    n0 = P.index("n_plugs")
    name = f"t{tr.n}"
    tr.n += 1
    tr.lines += [
        f"var {name} = {_lit(val)};",
        f"for (var i = 0u; i < u32(k[{n0}] + 0.5); i++) {{",
        f"    let o = {n0 + 1}u + 5u * i;",
        f"    let q = vec3<f32>({_lit(x)}, {_lit(y)}, {_lit(z)}) - vec3<f32>(k[o], k[o + 1u], k[o + 2u]);",
        f"    let r3 = length(q);",
        f"    let d = select(r3, length(q.xz) * {_lit(P.keel_s)} + abs(q.y) * {_lit(P.keel_c)}, abs(q.y) > r3 * {_lit(P.keel_c)}) - k[o + 3u];",
        f"    let t = clamp(d / {_lit(P.plug_band)}, 0.0, 1.0);",
        f"    let sg = k[o + 4u];",
        f"    {name} = sg * min(sg * {name}, {_lit(P.level)} + {_lit(P.bias)} * t * t * (3.0 - 2.0 * t));",
        "}",
    ]
    return _W(tr, name)


def _field(m, P, x, y, z, env):
    """The partition field: < -level hot, > +level cold, else wall."""
    d_cold = _cold_zone(m, P, x, y, z)
    d_hot = _hot_zone(m, P, x, y, z)
    grade = 1.0 - _smoothstep(m, P.grade_in, P.grade_out, d_cold)
    g1 = _gyroid(m, x, y, z, P.freq)
    g2 = _gyroid(m, x, y, z, 0.5 * P.freq)
    val = g1 + (g2 - g1) * grade
    # The skin, faded out over own_reach into each zone, so a zone's fluid
    # runs right up to the housing and out through its port.
    zone = m.clamp(1.0 - m.min(d_cold, d_hot) / P.own_reach, 0.0, 1.0)
    val = val * m.max(_smoothstep(m, 0.0, P.skin_band, -env), zone)
    # Ownership. In the cold zone the hot labyrinth turns cold (|val|: the
    # gyroid's sheets stay, as fins); past it, a plate own_plate thick where
    # the hot side is wall; then the hot channels start. So each hot channel
    # ends on a plate that is a level set of the zone distance, with steep
    # faces whatever the gyroid does, and the plate's lowest edge always
    # meets a sheet that carries on down: nothing hangs. The hot zone is
    # simply all hot (no sheets) past such a plate: it lies above all it
    # borders, so the plate stands on the lattice under it.
    own = P.level + P.own_margin
    val = m.max(val, m.min(-val, own - P.cap_slope * d_cold))
    val = m.min(val, P.cap_slope * d_hot - own)
    if isinstance(m, _Trace):
        return _plugs_wgsl(m, P, x, y, z, val)
    return _plugs_np(P, x, y, z, val)


def _thread(m, a, r, th, pitch, r_min, tk, a0, a1):
    """An internal ISO 228-1 (Whitworth) thread's groove: the signed distance
    (Lipschitz 1, > 0 in metal) of the space the thread cuts beyond its
    minor radius, from axial position `a` to `a1`, at radius `r` and angle
    `th` in a right-handed frame about the axis (so the thread is right-hand).

    The form is 2D in (phase, r): the phase t = a - pitch th / 2 pi, folded
    to u = |t| in [0, pitch / 2]. The groove is a wedge round its outer tip
    (the male crest) with 27.5 deg flanks, less the housing's ridge, a wedge
    round its inner tip (each wedge is exact: the eroded wedge's distance
    less the radius), so both the root and the crest carry WHIT's radius.
    The form is grown by THREAD_CLR. Deeper in than the minor less 0.2 the
    radial distance takes over, so the phase is read only near the thread."""
    H, h, rho = WHIT["H"] * pitch, WHIT["h"] * pitch, WHIT["r"] * pitch
    b = math.radians(WHIT["half_angle"])
    cb, sb = math.cos(b), math.sin(b)
    t = a - (pitch / (2.0 * math.pi)) * th
    u = m.abs(t - pitch * m.floor(t / pitch + 0.5))
    r_maj = r_min + h
    qr = r - (r_maj - rho)                               # from the root round's centre
    groove = m.where(m.and_(qr > 0.0, u * sb <= qr * cb), m.hypot(u, qr), u * cb + qr * sb) - rho
    vu, vr = 0.5 * pitch - u, r - (r_min + rho)          # from the crest round's centre
    ridge = m.where(m.and_(vr < 0.0, vu * sb <= -vr * cb), m.hypot(vu, vr), vu * cb - vr * sb) - rho
    d = (m.max(groove, -ridge) - THREAD_CLR) * tk
    d = m.max(d, (r_min - 0.2) - r)
    return m.max(d, _slab(m, a, a0, a1))


def _hot_threads(m, P, x, y, z):
    """Both hot ports' threads, from the thread start out past the face. The
    frame (y, sign(x) z, sign(x) x) is right-handed at either end."""
    sg = m.where(x < 0.0, -1.0, 1.0)
    return _thread(m, m.abs(x), m.hypot(y, z), m.atan2(sg * z, y), P.hot_pitch, P.hot_min_r,
                   P.hot_tk, P.hot_thread_x, P.collar_end + 1.0)


def _cold_threads(m, P, x, y, z):
    d = None
    for side in (1.0, -1.0):
        u, v, w = _cold_local(m, P, x, y, z, side)     # (w, u, v) is right-handed
        e = _thread(m, v, m.hypot(u, w), m.atan2(u, w), P.cold_pitch, P.cold_min_r,
                    P.cold_tk, P.cold_thread_y, P.boss_end + 1.0)
        d = e if d is None else m.min(d, e)
    return d


def _hot_bore(m, P, x, y, z, r_flow, r_thread, end):
    """Both hot bores: the flow bore out to the thread, with a teardrop crown;
    the threaded bore (round) from there to `end`, and over it, out to the
    land, a crown at the thread's printed major radius: a wedge 50 deg either
    side of the top, with the teardrop's faces (the thread is cut away
    under it, the rest of the way round it is whole)."""
    ax = m.abs(x)
    rf = _teardrop_r(m, -y, z, P.keel_c, P.keel_s)
    r_maj = P.hot_min_r + WHIT["h"] * P.hot_pitch + THREAD_CLR
    crown = m.max(m.max(rf - r_maj, m.abs(z) * P.keel_c - y * P.keel_s),
                  _slab(m, ax, P.hot_thread_x - 1.0, P.hot_land_x))
    bore = m.min(_capped(m, rf - r_flow, _slab(m, ax, 0.0, P.hot_thread_x)),
                 _capped(m, m.hypot(y, z) - r_thread, _slab(m, ax, P.hot_thread_x - 1.0, end)))
    return m.min(bore, crown)


def _cold_boss(m, P, x, y, z):
    """Each cold boss, propped from below by a cone at the print angle that
    grows out of the plenum (the tangential boss overhangs it)."""
    d = None
    for side in (1.0, -1.0):
        u, v, w = _cold_local(m, P, x, y, z, side)
        r = m.hypot(u, w)
        cone = (r - (v - P.flare_y) * P.flare_k) / m.sqrt(1.0 + P.flare_k * P.flare_k)
        e = m.max(_smax(m, r - P.cold_boss_r, cone, P.boss_blend), v - P.boss_end)
        d = e if d is None else m.min(d, e)
    return d


def _rib(m, P, x, y, z):
    ax, az = m.abs(x), m.abs(z)
    rib = m.max(m.max(az - P.rib_half, ax - P.collar_end), _slab(m, y, P.bed, 0.0))
    return m.max(rib, (P.bed + (ax - P.foot_end) * P.rib_rise - y) / m.sqrt(1.0 + P.rib_rise * P.rib_rise))


def _plate(m, P, x, y, z):
    """The mounting plate: a rounded rectangle on the bed, top edge chamfered,
    a boss at each corner with an M5 clearance hole and counterbore."""
    ax, az = m.abs(x), m.abs(z)
    cx = m.max(ax - P.plate_hx + P.plate_round, 0.0)
    cz = m.max(az - P.plate_hz + P.plate_round, 0.0)
    plan = m.hypot(cx, cz) - P.plate_round + m.min(m.max(ax - P.plate_hx, az - P.plate_hz)
                                                  + P.plate_round, 0.0)
    plate = _capped(m, plan, _slab(m, y, P.bed, P.base_top))
    plate = m.max(plate, (plan + y - P.base_top + 1.0) * 0.70710678)
    rb = m.hypot(ax - P.bolt_x, az - P.bolt_z)
    boss = _capped(m, rb - P.mboss_r, _slab(m, y, P.bed, P.mboss_top))
    # Lightening windows each side of the rib, under the waist (the saddle
    # feet stand on the plate round the plenums, beyond them).
    r = P.win_round
    wz = m.abs(az - 0.5 * (P.win_z0 + P.win_z1)) - 0.5 * (P.win_z1 - P.win_z0)
    ex, ez = m.max(ax - P.win_hx + r, 0.0), m.max(wz + r, 0.0)
    plate = m.max(plate, r - m.hypot(ex, ez) - m.min(m.max(ax - P.win_hx, wz) + r, 0.0))
    d = m.max(_smin(m, plate, boss, P.wall), P.bed - y)
    hole = m.min(rb - P.bolt_r, m.max(rb - P.cbore_r, P.cbore_floor - y))
    return m.max(d, -hole)


def _housing(m, P, x, y, z, cutaway):
    cavity = _smin(m, _cold_cavity(m, P, x, y, z)[1],
                   _hot_bore(m, P, x, y, z, P.hot_r, P.hot_thread_r, P.collar_end + 1.0),
                   P.hot_blend)
    ax = m.abs(x)
    keel = _teardrop_r(m, y, z, P.keel_c, P.keel_s)
    rho_o = keel
    body = _smin(m, _core_profile(m, P, ax, rho_o), _header(m, P, ax, rho_o, True),
                 P.header_blend) - P.wall
    body = m.max(body, P.bed - y)
    collar = _capped(m, keel - P.hot_boss_r, _slab(m, ax, 0.0, P.collar_end))
    body = _smin(m, _smin(m, body, _cold_boss(m, P, x, y, z), P.boss_blend), collar, P.boss_blend)
    solid = m.min(body, _rib(m, P, x, y, z))
    cavity = m.min(cavity, m.min(_hot_threads(m, P, x, y, z), _cold_threads(m, P, x, y, z)))
    d = m.max(solid, -cavity)
    if cutaway:
        # Keep the -Z half; round each cold port the cut steps to the port's
        # own axis, so the inlet keeps its back half and the outlet shows its bore.
        col = P.cold_boss_r + 1.0
        lo = -P.cold_boss_r
        u, v, w = _cold_local(m, P, x, y, z, 1.0)
        front = _capped(m, m.hypot(u, w) - col, _slab(m, v, lo, P.boss_end + 1.0))
        u, v, w = _cold_local(m, P, x, y, z, -1.0)
        back = _capped(m, m.hypot(u, w) - col, _slab(m, v, lo, P.boss_end + 1.0))
        keep = m.min(z, m.max(z - P.cold_z, front))
        keep = m.max(keep, -m.max(back, -P.cold_z - z))
        d = m.max(d, keep)
    d = m.max(_smin(m, d, _plate(m, P, x, y, z), P.wall), -cavity)
    return m.max(d, P.bed - y)


def _part(m, P, x, y, z, part, cutaway=False):
    """The signed distance of one part at local (x, y, z)."""
    if part == _HOUSING:
        return _housing(m, P, x, y, z, cutaway)
    env = _envelope(m, P, x, y, z)
    v = _field(m, P, x, y, z, env)
    env_f = env + 0.02          # fluids stop a hair short of the housing
    if part == _HOT:
        d = _smax(m, (v + P.level) * P.inv_lip, env_f, P.edge_round)
        pipe = m.min(_capped(m, m.hypot(y, z) - 0.98 * P.hot_r,
                             _slab(m, m.abs(x), P.half_len, P.hot_thread_x)),
                     _capped(m, m.hypot(y, z) - (P.hot_min_r - 0.1),
                             _slab(m, m.abs(x), P.hot_thread_x - 0.5, P.hot_pipe_end)))
        return m.min(d, pipe)       # a blend would reach into the wall
    if part == _COLD:
        d = _smax(m, (P.level - v) * P.inv_lip, env_f, P.edge_round)
        # Inside the thread's minor dia: the fluid never fills the thread.
        return m.min(d, _cold_bore(m, P, x, y, z, 0.98 * P.cold_r, P.cold_min_r - 0.1,
                                   P.cold_pipe_end, P.col_top))
    if part == _WALL:
        return m.max((m.abs(v) - P.level) * P.inv_lip, env_f)
    # _SCAN: a voxel code for the closed-cell scan, not a distance: 0 wall or
    # outside (the wall grown by 0.1 field units, about 0.05 mm, so space
    # can't slip through a thin wall between voxels), 1 hot, 2 cold, +4
    # inside a port's pinned zone.
    # A port's pinned zone is where its open bore meets the envelope: fluid
    # there touches the bore, which the scan (inside the envelope) can't see.
    space = m.and_(env < -0.07, m.abs(v) - P.level > 0.1)
    near = env > -1.5
    hot_pin = _hot_zone(m, P, x, y, z) <= 0.0
    cold_pin = m.and_(near, _cold_bore(m, P, x, y, z, P.cold_r, P.cold_r, P.boss_end,
                                       P.col_top - 1.5) < -0.3)
    code = m.where(v < 0.0, 1.0 + 4.0 * m.where(hot_pin, 1.0, 0.0),
                   2.0 + 4.0 * m.where(cold_pin, 1.0, 0.0))
    return m.where(space, code, 0.0)


_PART_NAMES = {_HOT: "Hot fluid", _COLD: "Cold fluid", _WALL: "Gyroid wall",
               _HOUSING: "Housing", _SCAN: "scan"}


class HeatExchangerPart(CustomSDF):
    """One part of the exchanger (hot fluid, cold fluid, wall or housing),
    in the local frame of `Design`. Fields are Lipschitz 1 (the gyroid field
    is scaled by a bound on its gradient), not exact distances."""
    LIPSCHITZ = 1.0
    EXACT = False

    def __init__(self, part, d: Design, plugs=(), cutaway=False, **kw):
        kw.setdefault("name", _PART_NAMES[part])
        super().__init__(center=(0.0, d.y0, 0.0), **kw)
        self.part, self.design, self.cutaway = part, d, bool(cutaway)
        self.set_plugs(plugs)
        names = d.names + ["n_plugs"] + [f"plug{i}" for i in range(5 * _MAX_PLUGS)]
        self._names = names
        tr = _Trace()
        P = _Params(names, None, tr)
        out = _part(tr, P, _W(tr, "p.x"), _W(tr, "p.y"), _W(tr, "p.z"), part, self.cutaway)
        self.WGSL = "\n".join(tr.lines + [f"return {_lit(out)};"])

    def set_plugs(self, plugs):
        if len(plugs) > _MAX_PLUGS:
            raise RuntimeError(f"{len(plugs)} closed cells to plug; at most {_MAX_PLUGS}")
        self.plugs = [tuple(map(float, p)) for p in plugs]

    @property
    def y0(self):
        return self.design.y0

    def sdf_params(self):
        flat = [v for p in self.plugs for v in p]
        return tuple(self.design.values + [float(len(self.plugs))] + flat
                     + [0.0] * (5 * _MAX_PLUGS - len(flat)))

    def sdf_numpy(self, p, k):
        P = _Params(self._names, k)
        return _part(_NP, P, p[:, 0], p[:, 1], p[:, 2], self.part, self.cutaway)

    def local(self, pts):
        """This part's field at local points, on NumPy (float64)."""
        pts = np.asarray(pts, np.float64).reshape(-1, 3)
        return self.sdf_numpy(pts, self.sdf_params())

    def sdf_bounds(self):
        d = self.design
        if self.part == _HOUSING:
            rz = max(d.reach, d.plate_hz, d.cold_z + d.cold_boss_r) + 0.5
            rx = max(d.collar_end, d.plate_hx, d.xp + d.cold_boss_r) + 0.5
            return (-rx, d.bed - 0.5, -rz), (rx, d.boss_end + 0.5, rz)
        top = d.cold_pipe_end if self.part in (_COLD, _SCAN) else d.reach
        rz = d.reach + 0.5
        return (-d.hot_pipe_end - 0.5, -rz, -rz), (d.hot_pipe_end + 0.5, top + 0.5, rz)


# ── Closed cells ─────────────────────────────────────────────────────────────

def _evaluate(obj, pts, backend=None):
    """World-frame evaluation, on the GPU when there's an adapter."""
    if backend is None:
        backend = _backend()
    out = []
    for i in range(0, len(pts), 4_000_000):
        out.append(np.asarray(obj.evaluate(pts[i:i + 4_000_000], backend=backend), np.float32))
    return np.concatenate(out) if out else np.zeros(0, np.float32)


def sample_grid(obj, lo, n, h, backend=None, dtype=np.float32):
    """`obj` at the voxel centres lo + (i + 0.5) h of an (n0, n1, n2) grid in
    the part's local frame, built a slab at a time (the big grids are tens of
    millions of points)."""
    n = [int(v) for v in n]
    out = np.empty(n, dtype)
    ys = (lo[1] + (np.arange(n[1]) + 0.5) * h + obj.y0).astype(np.float32)
    zs = (lo[2] + (np.arange(n[2]) + 0.5) * h).astype(np.float32)
    Y, Z = np.meshgrid(ys, zs, indexing="ij")
    step = max(1, 3_000_000 // (n[1] * n[2]))
    for a in range(0, n[0], step):
        xs = (lo[0] + (np.arange(a, min(a + step, n[0])) + 0.5) * h).astype(np.float32)
        pts = np.empty((len(xs), n[1], n[2], 3), np.float32)
        pts[..., 0] = xs[:, None, None]
        pts[..., 1] = Y
        pts[..., 2] = Z
        out[a:a + len(xs)] = _evaluate(obj, pts.reshape(-1, 3), backend).reshape(len(xs), n[1], n[2])
    return out


_BACKEND = None


def _backend():
    global _BACKEND
    if _BACKEND is None:
        try:
            from fluidform.ir import wgsl_run
            _BACKEND = "wgsl" if wgsl_run.available() else "numpy"
        except Exception:
            _BACKEND = "numpy"
    return _BACKEND


def _seal_closed_cells(d: Design, h=0.2, rounds=3):
    """Find the pockets of either fluid that can't reach their port, and plug
    each with wall: a sphere round it inside which that fluid's side of the
    field is capped at the wall level. Re-scans after plugging, in case a plug
    cut a neighbour off. Returns the plugs as (x, y, z, r, sign)."""
    from scipy import ndimage
    if _backend() == "numpy":
        h = max(h, 0.3)      # NumPy is ~20x slower; the coarser scan still finds the pockets
    lo = np.array([-(d.half_len + 1.0), -(d.reach + 1.0), -(d.reach + 1.0)])
    n = np.ceil(-2.0 * lo / h).astype(int)
    plugs = []
    for _ in range(rounds):
        scan = HeatExchangerPart(_SCAN, d, plugs)
        grid = np.rint(sample_grid(scan, lo, n, h)).astype(np.uint8)
        fluid = grid & 3
        # Each fluid labelled on its own, so a hot and a cold voxel that touch
        # across a thin wall never join one component.
        lab_h, n_h = ndimage.label(fluid == 1, structure=np.ones((3, 3, 3)))
        lab_c, count = ndimage.label(fluid == 2, structure=np.ones((3, 3, 3)))
        lab = np.where(lab_c > 0, lab_c + n_h, lab_h).astype(np.int32)
        count += n_h
        del lab_h, lab_c
        reached = np.zeros(count + 1, bool)
        reached[np.unique(lab[(grid & 4) != 0])] = True
        found = []
        for c, box in enumerate(ndimage.find_objects(lab), start=1):
            if reached[c] or box is None:
                continue
            idx = np.argwhere(lab[box] == c) + [sl.start for sl in box]
            pts = lo + (idx + 0.5) * h
            centre = pts.mean(0)
            r = float(np.linalg.norm(pts - centre, axis=1).max()) + h
            sign = 1.0 if fluid[tuple(idx[0])] == 2 else -1.0
            found.append((*map(float, centre), r, sign))
        if not found:
            return plugs
        plugs += found
    raise RuntimeError(f"closed cells left after {rounds} rounds of sealing")


# ── Assembly ─────────────────────────────────────────────────────────────────

def build_heat_exchanger_objects(cutaway: bool = True, show_wall: bool = True,
                                 seal_closed_cells: bool = True, **params):
    """Hot fluid, cold fluid, housing and (with `show_wall`) the gyroid wall.
    Keyword arguments go to `design()`. The flow axis is world X; the part
    stands on its plate on Y = 0, cold ports up."""
    d = design(**params)
    plugs = _seal_closed_cells(d) if seal_closed_cells else []
    hot = HeatExchangerPart(_HOT, d, plugs, info={"role": "Hot circuit"})
    cold = HeatExchangerPart(_COLD, d, plugs, info={"role": "Cold circuit"})
    hot.material, cold.material = _glass(**HOT_GLASS), _glass(**COLD_GLASS)
    hot.printed = cold.printed = False
    housing = HeatExchangerPart(_HOUSING, d, plugs, cutaway=cutaway, info={"role": "Housing"})
    housing.material = Material(color=ti.Vector(list(COPPER["color"])), alpha=1.0,
                                metallic=1.0, roughness=COPPER["roughness"], ior=1.45)
    objects = [hot, cold, housing]
    if show_wall:
        wall = HeatExchangerPart(_WALL, d, plugs, info={"role": "Heat-transfer surface"})
        wall.material = _glass(**WALL_GLASS)
        objects.append(wall)
    return objects


# ── Thermal-hydraulic model ──────────────────────────────────────────────────

@dataclass(frozen=True)
class Water:
    """Water at the 40 C mean."""
    rho: float = 992.2
    mu: float = 0.653e-3
    k: float = 0.631
    cp: float = 4179.0

    @property
    def pr(self):
        return self.mu * self.cp / self.k


DUTY = dict(q_lpm=2.0, t_hot=60.0, t_cold=20.0)


def _eps_counterflow(ntu, cr):
    if abs(1.0 - cr) < 1e-9:
        return ntu / (1.0 + ntu)
    e = math.exp(-ntu * (1.0 - cr))
    return (1.0 - e) / (1.0 - cr * e)


def _churchill(re, rel_rough):
    """Darcy friction factor, all regimes (Churchill 1977)."""
    a = (2.457 * math.log(1.0 / ((7.0 / re) ** 0.9 + 0.27 * rel_rough))) ** 16
    b = (37530.0 / re) ** 16
    return 8.0 * ((8.0 / re) ** 12 + 1.0 / (a + b) ** 1.5) ** (1.0 / 12.0)


def _port_loss(q, d_port, fl):
    """Entry plus exit through one port, plenum and header: 1.5 velocity heads."""
    u = q / (math.pi * d_port ** 2 / 4.0)
    return 1.5 * 0.5 * fl.rho * u * u


def counterflow_half_length(d: Design) -> float:
    """|x| out to which the core is fine cells in pure counterflow: short of
    each cold header and the zone its ownership bias fades over."""
    return d.xp - d.header_h - 1.0


def measure_core(d: Design, h: float = 0.25, backend=None):
    """What the model needs, measured from the SDF (mm in, SI out).

    The heat-transfer section is the core between the two cold ports
    (|x| < xp): there the streams run counter to each other through fine
    cells. The domes and headers beyond are distribution, and are left out
    (conservative). In that section: each fluid's porosity, and the area of
    each fluid's wall face by the coarea formula, the volume of a thin band
    round the level set weighted by the field's gradient, over 2e. Then the
    wall's thickness (bulk wall volume over its mid-surface area) and the
    printed solid's volume (housing plus wall)."""
    P = _Params(d.names + ["n_plugs"], d.values + [0.0])
    x_cf = counterflow_half_length(d)
    lo = np.array([-x_cf, -d.plenum_r, -d.plenum_r])
    n = np.ceil(-2.0 * lo / h).astype(int)
    axes = [lo[i] + (np.arange(n[i]) + 0.5) * h for i in range(3)]
    X, Y, Z = np.meshgrid(*axes, indexing="ij")
    env = _envelope(_NP, P, X, Y, Z)
    v = _field(_NP, P, X, Y, Z, env)
    gx, gy, gz = np.gradient(v, h)
    grad = np.sqrt(gx * gx + gy * gy + gz * gz)
    sec = env < 0.0
    dv = h ** 3
    v_sec = sec.sum() * dv
    e = 0.1
    area = {}
    for side, lev in (("hot", -d.level), ("cold", d.level)):
        band = sec & (np.abs(v - lev) < e)
        area[side] = (grad[band].sum() * dv / (2.0 * e))
    wall_bulk = sec & (env < -d.skin_band) & (np.abs(v) <= d.level)
    a_bulk = 0.0
    for lev in (-d.level, d.level):
        band = sec & (env < -d.skin_band) & (np.abs(v - lev) < e)
        a_bulk += 0.5 * grad[band].sum() * dv / (2.0 * e)
    # printed solid: housing and the whole wall, on the GPU where possible
    objs = {p: HeatExchangerPart(p, d) for p in (_WALL, _HOUSING)}
    vol = {}
    for p, hs in ((_WALL, 0.25), (_HOUSING, 0.4)):
        b0, b1 = map(np.asarray, objs[p].sdf_bounds())
        ns = np.ceil((b1 - b0) / hs).astype(int)
        ax2 = [b0[i] + (np.arange(ns[i]) + 0.5) * hs for i in range(3)]
        S = np.stack(np.meshgrid(*ax2, indexing="ij"), -1).reshape(-1, 3) + np.array([0.0, d.y0, 0.0])
        vol[p] = (_evaluate(objs[p], S, backend) < 0).sum() * hs ** 3
    return dict(
        v_core=v_sec * 1e-9, length=2.0 * x_cf * 1e-3,
        eps_hot=float((sec & (v < -d.level)).sum() * dv / v_sec),
        eps_cold=float((sec & (v > d.level)).sum() * dv / v_sec),
        a_hot=area["hot"] * 1e-6, a_cold=area["cold"] * 1e-6,
        wall_t=float(wall_bulk.sum() * dv / a_bulk),
        v_wall=vol[_WALL] * 1e-9, v_housing=vol[_HOUSING] * 1e-9)


def _gyroid_side(q, eps, area, v_core, length, fl, h_scale=1.0, dp_scale=1.0):
    """h (W/m^2 K), core pressure drop (Pa) and Re_p of one labyrinth, as a
    porous medium: Wakao & Kaguei for h, Ergun for the pressure drop, with
    the equivalent particle diameter d_p = 6 (1 - eps) / a_v."""
    a_v = area / v_core                    # wetted area per volume, 1/m
    us = q / (v_core / length)             # superficial velocity
    dp_eq = 6.0 * (1.0 - eps) / a_v
    re = fl.rho * us * dp_eq / fl.mu
    nu = 2.0 + 1.1 * re ** 0.6 * fl.pr ** (1.0 / 3.0)
    h = nu * fl.k / dp_eq * h_scale
    dpl = (150.0 * fl.mu * (1 - eps) ** 2 * us / (eps ** 3 * dp_eq ** 2)
           + 1.75 * fl.rho * (1 - eps) * us * us / (eps ** 3 * dp_eq))
    return h, dpl * length * dp_scale, re


def gyroid_performance(d: Design, meas: dict, scale: float = 1.0, h_scale=1.0, dp_scale=1.0,
                       fl: Water = Water()):
    """UA, effectiveness, heat duty and pumping power of the printed core at
    `scale` x the duty flow (both sides)."""
    q = DUTY["q_lpm"] * scale / 60000.0
    v, length = meas["v_core"], meas["length"]
    hh, dph, reh = _gyroid_side(q, meas["eps_hot"], meas["a_hot"], v, length, fl, h_scale, dp_scale)
    hc, dpc, rec = _gyroid_side(q, meas["eps_cold"], meas["a_cold"], v, length, fl, h_scale, dp_scale)
    area = 0.5 * (meas["a_hot"] + meas["a_cold"])
    r_wall = meas["wall_t"] * 1e-3 / (K_PRINT * area)
    ua = 1.0 / (1.0 / (hh * meas["a_hot"]) + 1.0 / (hc * meas["a_cold"]) + r_wall)
    dph += 2.0 * _port_loss(q, 2.0 * d.hot_r * 1e-3, fl)
    dpc += 2.0 * _port_loss(q, 2.0 * d.cold_r * 1e-3, fl)
    return _rate(ua, q, fl) | dict(h_hot=hh, h_cold=hc, re_hot=reh, re_cold=rec, area=area,
                                   dp_hot=dph, dp_cold=dpc, power=q * (dph + dpc))


def _rate(ua, q, fl):
    c = q * fl.rho * fl.cp
    ntu = ua / c
    eff = _eps_counterflow(ntu, 1.0)
    return dict(ua=ua, ntu=ntu, eff=eff, duty=eff * c * (DUTY["t_hot"] - DUTY["t_cold"]))


@dataclass(frozen=True)
class ShellAndTube:
    """The conventional exchanger it replaces, same ports and length:
    2 in sch. 5 316L shell (50.8 x 1.2), 19 tubes 6.0 x 0.5 on an 8 mm
    triangular pitch, 3 segmental baffles 25% cut, 6 mm tubesheets, cast end
    caps with G1/2 ports, G3/8 shell bosses, on the same mounting plate."""
    shell_od: float = 50.8e-3
    shell_t: float = 1.2e-3
    n_tubes: int = 19
    tube_od: float = 6.0e-3
    tube_t: float = 0.5e-3
    pitch: float = 8.0e-3
    length: float = 100.0e-3
    n_baffles: int = 3
    baffle_t: float = 1.5e-3
    sheet_t: float = 6.0e-3
    cap_mass: float = 0.21            # kg each: cast 316 end cap with G1/2 boss
    boss_mass: float = 0.035          # kg each: G3/8 shell boss

    @property
    def shell_id(self):
        return self.shell_od - 2 * self.shell_t

    def mass(self, plate_mass):
        L, ro, ri = self.length, self.shell_od / 2, self.shell_id / 2
        shell = math.pi * (ro ** 2 - ri ** 2) * L
        tubes = self.n_tubes * math.pi * ((self.tube_od / 2) ** 2 - (self.tube_od / 2 - self.tube_t) ** 2) * L
        holes = self.n_tubes * math.pi * (self.tube_od / 2) ** 2
        sheets = 2 * (math.pi * ri ** 2 - holes) * self.sheet_t
        baffles = self.n_baffles * 0.75 * (math.pi * ri ** 2 - holes) * self.baffle_t
        return (RHO_STEEL * (shell + tubes + sheets + baffles) + 2 * self.cap_mass
                + 2 * self.boss_mass + plate_mass)

    def envelope_volume(self, d: Design):
        """Shell plus end caps, as long as the printed part's boss faces."""
        return math.pi * (self.shell_od / 2) ** 2 * (2 * d.collar_end * 1e-3)


def shell_and_tube_performance(s: ShellAndTube = ShellAndTube(), scale=1.0, fl: Water = Water()):
    """Tube side hot (Hausen laminar / Gnielinski), shell side cold (Kern)."""
    q = DUTY["q_lpm"] * scale / 60000.0
    di = s.tube_od - 2 * s.tube_t
    at = s.n_tubes * math.pi * di ** 2 / 4
    ut = q / at
    re_t = fl.rho * ut * di / fl.mu
    if re_t < 2300:
        gz = re_t * fl.pr * di / s.length
        nu_t = 3.66 + 0.0668 * gz / (1 + 0.04 * gz ** (2 / 3))
        f_t = 64.0 / re_t
    else:
        f_t = _churchill(re_t, 1.5e-6 / di)
        nu_t = (f_t / 8) * (re_t - 1000) * fl.pr / (1 + 12.7 * math.sqrt(f_t / 8) * (fl.pr ** (2 / 3) - 1))
    h_t = nu_t * fl.k / di
    dp_t = f_t * s.length / di * 0.5 * fl.rho * ut ** 2
    dp_t += 1.5 * 0.5 * fl.rho * ut ** 2           # tube entry and exit at the tubesheets
    # Shell side, Kern: baffle spacing, crossflow area, equivalent diameter.
    b = s.length / (s.n_baffles + 1)
    a_s = (s.pitch - s.tube_od) * s.shell_id * b / s.pitch
    us = q / a_s
    de = 1.10 / s.tube_od * (s.pitch ** 2 - 0.917 * s.tube_od ** 2)
    re_s = fl.rho * us * de / fl.mu
    h_s = 0.36 * fl.k / de * re_s ** 0.55 * fl.pr ** (1 / 3)
    f_s = math.exp(0.576 - 0.19 * math.log(re_s))
    g = fl.rho * us
    dp_s = f_s * g * g * s.shell_id * (s.n_baffles + 1) / (2 * fl.rho * de)
    a_i = s.n_tubes * math.pi * di * s.length
    a_o = s.n_tubes * math.pi * s.tube_od * s.length
    r_wall = math.log(s.tube_od / di) / (2 * math.pi * K_STEEL * s.n_tubes * s.length)
    ua = 1.0 / (1.0 / (h_t * a_i) + 1.0 / (h_s * a_o) + r_wall)
    dp_t += 2.0 * _port_loss(q, 16e-3, fl)
    dp_s += 2.0 * _port_loss(q, 12e-3, fl)
    return _rate(ua, q, fl) | dict(h_hot=h_t, h_cold=h_s, re_hot=re_t, re_cold=re_s,
                                   area=a_o, dp_hot=dp_t, dp_cold=dp_s, power=q * (dp_t + dp_s))


def _match_power(perf, target):
    """The flow scale (both sides) at which `perf(scale)` uses `target` W."""
    lo, hi = 0.05, 20.0
    for _ in range(80):
        mid = math.sqrt(lo * hi)
        if perf(mid)["power"] > target:
            hi = mid
        else:
            lo = mid
    return math.sqrt(lo * hi)


def thermal_report(d: Design | None = None, meas: dict | None = None, h_scale=1.0, dp_scale=1.0,
                   verbose=True):
    """The printed core against the shell-and-tube at the duty, and at equal
    total pumping power. Returns the numbers as a dict."""
    d = d or design()
    meas = meas or measure_core(d)
    base = ShellAndTube(length=2.0 * d.half_len * 1e-3)
    b = shell_and_tube_performance(base)
    g = gyroid_performance(d, meas, 1.0, h_scale, dp_scale)
    s_eq = _match_power(lambda s: gyroid_performance(d, meas, s, h_scale, dp_scale), b["power"])
    g_eq = gyroid_performance(d, meas, s_eq, h_scale, dp_scale)
    # At equal pumping power the gyroid runs `s_eq` x the flow; its UA there is
    # compared at the duty's capacity rate by re-rating its h (UA ~ h, h at the
    # matched flow), i.e. the conductance it buys for the same pump energy.
    m_print = RHO_PRINT * (meas["v_housing"] + meas["v_wall"])
    # The printed part carries its own mounting plate; the baseline gets the
    # same plate, as a printed part of the same volume would be.
    plate_v = 2 * d.plate_hx * 2 * (d.plate_hz) * (d.base_top - d.bed) * 1e-9
    m_base = base.mass(RHO_PRINT * plate_v)
    v_print = math.pi * d.reach ** 2 * 2 * d.collar_end * 1e-9
    v_base = base.envelope_volume(d)
    out = dict(
        gyroid=g, gyroid_eq=g_eq, base=b, flow_scale_eq=s_eq,
        mass_print=m_print, mass_base=m_base, vol_print=v_print, vol_base=v_base, meas=meas,
        ua_per_kg=(g_eq["ua"] / m_print) / (b["ua"] / m_base),
        ua_per_l=(g_eq["ua"] / v_print) / (b["ua"] / v_base),
    )
    if verbose:
        _print_report(d, out)
    return out


def _print_report(d, r):
    g, ge, b, m = r["gyroid"], r["gyroid_eq"], r["base"], r["meas"]
    print("\nGyroid counterflow exchanger vs compact shell-and-tube")
    print(f"  duty: water {DUTY['q_lpm']} L/min each side, {DUTY['t_hot']:.0f} C hot / "
          f"{DUTY['t_cold']:.0f} C cold in")
    print(f"  counterflow section: {m['v_core'] * 1e6:.0f} cm^3, {m['length'] * 1e3:.0f} mm long, porosity hot "
          f"{m['eps_hot']:.2f} / cold {m['eps_cold']:.2f}, wetted {m['a_hot'] * 1e4:.0f} / "
          f"{m['a_cold'] * 1e4:.0f} cm^2, wall {m['wall_t']:.2f} mm")
    row = "  {:<26}{:>12}{:>12}{:>14}"
    print(row.format("", "gyroid", "gyroid", "shell & tube"))
    print(row.format("", "at duty", "equal power", "at duty"))
    for label, key, fmt, k in (("flow per side (L/min)", None, "{:.2f}", None),
                               ("UA (W/K)", "ua", "{:.1f}", 1), ("effectiveness", "eff", "{:.2f}", 1),
                               ("heat duty (W)", "duty", "{:.0f}", 1),
                               ("h hot / cold (W/m2K)", "h", "{:.0f}", None),
                               ("dp hot (Pa)", "dp_hot", "{:.0f}", 1), ("dp cold (Pa)", "dp_cold", "{:.0f}", 1),
                               ("pumping power (mW)", "power", "{:.1f}", 1e3)):
        if key is None:
            vals = [DUTY["q_lpm"], DUTY["q_lpm"] * r["flow_scale_eq"], DUTY["q_lpm"]]
            print(row.format(label, *(fmt.format(v) for v in vals)))
        elif key == "h":
            print(row.format(label, *(f"{x['h_hot']:.0f}/{x['h_cold']:.0f}" for x in (g, ge, b))))
        else:
            print(row.format(label, *(fmt.format(x[key] * k) for x in (g, ge, b))))
    print(row.format("mass (kg)", f"{r['mass_print']:.3f}", "", f"{r['mass_base']:.3f}"))
    print(row.format("envelope (L)", f"{r['vol_print'] * 1e3:.3f}", "", f"{r['vol_base'] * 1e3:.3f}"))
    print(f"  at equal pumping power: {r['ua_per_kg']:.1f}x the UA per kg, "
          f"{r['ua_per_l']:.1f}x per litre of envelope")


# ── Scene ────────────────────────────────────────────────────────────────────

def build_heat_exchanger_scene(*, name="Gyroid Heat Exchanger", res=(1280, 720), theme="Classic",
                               show_controls=False, headless=False, **geometry) -> Scene:
    """The interactive example or a render. Extra keyword arguments go to
    `build_heat_exchanger_objects`."""
    objects = build_heat_exchanger_objects(**geometry)
    d = objects[0].design
    span, top = d.hot_pipe_end, d.y0 + d.cold_pipe_end
    build_volume = BuildVolume(center=[0.0, top * 0.5 + 1.0, 0.0],
                               size=[span * 2.2, top + 4.0, 2.0 * d.plate_hz + 6.0],
                               shape="box", self_supporting_angle_deg=45.0)
    camera = Camera(pos=(span * 1.12, d.y0 + span * 1.30, span * 2.08), target=(0.0, d.y0 - 10.0, 0.0))
    return Scene(name=name, res=res, camera=camera, build_volume=build_volume, theme=theme,
                 show_controls=show_controls, objects=objects, rt_enabled=False, headless=headless)


if __name__ == "__main__":
    import fluidform
    fluidform.init()
    if "--report" in sys.argv:
        thermal_report()
    elif "--render" in sys.argv:
        out = sys.argv[sys.argv.index("--render") + 1]
        scene = build_heat_exchanger_scene(headless=True)
        scene.save_image(out)
        print(f"wrote {out}")
    else:
        build_heat_exchanger_scene(show_controls=True).start()
