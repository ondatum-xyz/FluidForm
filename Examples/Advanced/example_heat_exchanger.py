"""
Gyroid Counterflow Heat Exchanger
=================================
A printed liquid-to-liquid heat exchanger for a small water-cooling loop
(about 2 L/min a side). Its core is one gyroid: a triply periodic
minimal surface splits space into two labyrinths that never touch, so one
thickened surface gives two separate fluid networks with a large shared
wall between them.

    * Hot circuit (red)   enters axially at the left, leaves axially at the
                          right, through the `field < -t` labyrinth.
    * Cold circuit (blue) enters through a tangential port on top of the
                          right-hand plenum, at the front, and leaves through
                          one on top of the left-hand plenum, at the back:
                          seen from above, the two sit diagonally opposite.
                          It uses the `field > +t` labyrinth and runs against
                          the hot stream: counterflow. Each port drops into a
                          cold header, an open channel in a pointed collar
                          round its plenum (a volute), so the cold stream
                          swirls round and feeds the core's cold channels all
                          the way round.
    * Wall (copper glass) the `|field| <= t` membrane between them: the
                          printed heat-transfer surface.
    * Housing (copper)    a waisted barrel with swollen end plenums, each
                          ringed by its header's collar, and port fittings: a
                          short boss ending in a hex nut. Underneath, a
                          printable cradle: the barrel, domes and hot collars
                          have teardrop undersides whose 50 deg keels widen
                          into saddle feet under the plenums, joined by a rib
                          under the waist.
    * Mounting plate      a frame the feet stand on: a rounded rim round two
                          lightening windows, a counterbored M5 boss at each
                          corner and a gusset rising from each boss into its
                          plenum's keel. The holes sit outside the body's
                          widest point, so it bolts down from above.

By default the housing is cut in half lengthways so the core shows (the plate
stays whole). `--render` cuts every part on its axis instead.

The geometry
------------
One scalar field drives all three core parts. The hot, cold and wall domains
are thresholds of the same field, so they tile the core exactly, whatever the
field does, and the two fluids can never mix:

    field = cap(gyroid(cell) * skin - lean)

* skin       within `skin_band` of the housing the gyroid fades to wall, which
             fills the slivers of channel that clipping the lattice would seal.
* lean       towards each hot port the field leans hot (`hot_lean`, fading out
             over `hot_own`), so the hot channels swell as they near the port
             and the dome is mostly hot: it is the hot stream's distributor.
             The lean stays small enough that no wall level set passes one of
             the gyroid's extrema, so the channels widen and nothing pinches
             off.
* cap        each port's own zone is capped. Inside each cold bore and header
             the field is held fully cold, and round each hot port's mouth
             fully hot; a wall shell `cap_t` thick closes the other fluid's
             channels where they meet the zone, a membrane joined to the
             gyroid's sheets all round. Each port opens into its own fluid
             only. The hot zone is a ball of the steep norm (round at its
             equator, cones at `hot_cone` above and below), so the ceilings it
             makes stand at the print angle; each cold header's zone dips into
             the core under it as a 60 deg V roof, so the cold channels it
             closes end in printable peaks. (A bias that sweeps the field
             through the gyroid's extrema instead pinches channels off into
             blobs of wall floating in the stream; so does doubling the cell
             round the headers, which this design used to do.)

Two passes in the builder tidy what's left, both as live parameters, not new
code:

* `_seal_closed_cells` scans the field at 0.2 mm for pockets of either fluid
  with no way to their port (trapped powder, and dead volume) and plugs each
  with wall.
* `_relieve_islands` scans the printed solid layer by layer at 0.25 mm for
  patches of wall that would start in mid-air (bigger than 2 voxels), and
  fills a steep-norm ball round each with the fluid round it, so the wall
  above ends on the ball's print-angle cone instead of hanging. It only erases
  where one fluid fills the ball, and the ball's own cap walls off anything
  beyond, so it can't join the circuits. It re-scans, since an erased tip can
  leave a smaller one higher up.

Every part is a `CustomSDF`. Its WGSL and NumPy are generated from one Python
formula (`_Trace` records the operations of the NumPy code as WGSL `let`s), so
the two can't drift apart; the test checks they agree anyway.

Printing
--------
The part prints the way it stands: plate on the bed, cold ports up. Outside,
every downward face is at least 50 deg from horizontal (the keels, the hex
nuts' keels and chamfers, the cold bosses' prop cones). The cold headers'
ceilings are their own 45 deg flanks. The hot bores are round, so their
crowns are the one unsupported ceiling: a 17 mm arch that LPBF closes rough
(dross on top); ream them after printing. Inside, the gyroid's sheets are
self-supporting; the caps' ceilings stand at the print angle, every
overhang is within 3.5 mm of its support (half a cell), nothing starts in the
air, and the wall is at least 0.4 mm thick.

Against a shell-and-tube
------------------------
The baseline is a compact shell-and-tube with the same port bores, duty and
mounting plate (`ShellAndTube`: 19 tubes of 6 mm in a 2 in 316L shell,
segmental baffles, cast end caps); `thermal_report()` compares them at the
duty, sizes a shell-and-tube to match, and compares per kilogram, per litre of
metal and at equal pumping power. Run this file with --report.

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
                Ergun (Chem. Eng. Prog. 48 (1952) 89). Sensitivity:
                `thermal_report(h_scale=0.5, dp_scale=2)`. The core is taken as
                pure counterflow, ignoring header mixing.
    CFD check   OpenFOAM on a section of the core (--openfoam, 0.125 mm wall
                cells): UA 29% above the model and pressure drop 36-46%
                above it, so the model is conservative on duty and optimistic
                on pumping power; see the manual's Flow and Thermal
                Validation page.
    baseline    tubes: Hausen's thermally developing laminar Nu (or Gnielinski
                above Re 2300), Darcy 64/Re (Churchill otherwise); shell:
                Kern's method (h and baffle-crossing pressure drop). 316L
                stainless, 0.5 mm tube wall, 1.2 mm shell, 6 mm tubesheets,
                cast 316 end caps.
    both        epsilon-NTU counterflow; port, plenum and header losses as
                1.5 velocity heads in each port (entry + exit) on both designs.
    material    printed AlSi10Mg, 2.67 g/cm^3, k 130 W/m K as built; housing
                2 mm.
    water       aluminium wants treated water: an inhibited glycol mix, or
                deionised water with an inhibitor, and no copper or brass in
                the same loop. Where the water can't be controlled, print it
                in 316L: the report gives that too.
    mounting    M5 socket-head cap screws: 5.5 clearance, counterbored flush.

Run:
    python Examples/Advanced/example_heat_exchanger.py            # interactive
    python Examples/Advanced/example_heat_exchanger.py --report   # the comparison
    python Examples/Advanced/example_heat_exchanger.py --render out.png [--quick]   # cut on its axis
    python Examples/Advanced/example_heat_exchanger.py --openfoam DIR [--run]   # CFD cases of a core section
    python Examples/Advanced/example_heat_exchanger.py --cfd-report DIR   # CFD against the model
    python Examples/Advanced/example_heat_exchanger.py --cfd-report Examples/Advanced/cfd_reference

`main.py` at the repo root re-exports this module.
"""

import math
import sys
from dataclasses import dataclass, fields

import numpy as np

from fluidform import BuildVolume, Camera, CustomSDF, Material, Scene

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

_COS30 = 0.8660254
_HOT, _COLD, _WALL, _HOUSING, _SCAN = range(5)
_MAX_PLUGS = 32


def _glass(color, ior, metallic=0.0) -> Material:
    return Material(color=tuple(color), alpha=0.3, metallic=metallic,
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
    half_len: float       # core half-length (dome tip to tip)
    plenum_r: float       # core inner radius at the plenums
    waist_r: float        # ... and at the centre waist
    xp: float             # |x| of the plenums and cold ports
    prof_k: float         # the core profile's scale (its Lipschitz bound)
    dome_a: float
    dome_b: float
    hot_r: float          # hot port bore radius
    cold_r: float         # cold port bore radius
    wall: float
    keel_c: float         # cos / sin of the print angle: the teardrop keels
    keel_s: float
    flare_k: float        # 1 / tan(print angle): the cold bosses' prop cones
    # port fittings: a boss round each bore, then a hex nut chamfered down to it
    hot_boss_r: float
    hot_nut_apothem: float
    hot_nut_half: float
    hot_nut_mid: float    # |x| of the hot nut's middle
    hot_chamfer: float    # radius gained per mm along the nut's chamfer
    nut_pad: float        # the hot nut's keel is whole this far out from its middle
    collar_end: float     # |x| of the hot nuts' outer faces
    hot_pipe_end: float   # |x| where the hot fluid's pipe stubs end
    cold_boss_r: float
    cold_nut_apothem: float
    cold_nut_half: float
    cold_nut_mid: float   # y of the cold nut's middle
    cold_chamfer: float
    cold_z: float         # |z| of the tangential cold ports
    cold_mouth_y: float   # y where a cold port's axis meets the core wall
    boss_end: float       # y of the cold nuts' top faces
    flare_y: float        # y of the apex of the cone that props each cold boss
    cold_pipe_end: float
    boss_blend: float
    cold_blend: float
    hot_blend: float
    # cold headers
    header_h: float
    hcos: float           # header flank direction (sin, cos of its angle)
    hsin: float
    header_round: float
    header_blend: float
    join_round: float
    reach: float          # outer radius of the header ridges
    # mounting
    base_top: float
    bed: float
    spine_half: float
    rib_half: float
    rib_rise: float
    foot_end: float
    bolt_x: float
    bolt_z: float
    bolt_r: float
    cbore_r: float
    mboss_r: float
    mboss_h: float
    plate_hx: float
    plate_hz: float
    plate_round: float
    gusset_t: float
    gusset_rise: float
    win_hx: float
    win_z0: float
    win_z1: float
    win_round: float
    # the field
    freq: float
    level: float
    skin_band: float
    edge_round: float
    bias: float
    bore_own_r: float
    header_dip: float
    zone_round: float
    roof_t: float         # the header zone's V roof: tan of its pitch ...
    roof_n: float         # ... and 1 / sqrt(1 + roof_t^2)
    hot_c: float          # cos / sin of the hot zone's cones' pitch
    hot_s: float
    hot_own_in: float     # full-hot zone round each hot port's mouth ...
    hot_own_out: float    # ... and where the hot lean has faded out
    hot_lean: float       # how far the field leans hot at the zone's edge
    cap_k: float          # slope of the caps' fields: shells 2 level / cap_k thick
    cap_round: float      # rounding where a cap meets the gyroid, field units
    inv_lip: float
    plug_band: float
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


def design(length=100.0, diameter=48.0, waist_ratio=0.72, hot_port_ratio=0.36, cold_port_ratio=0.24,
           cell_size=7.0, wall_level=0.32, housing_wall=2.0, edge_round=1.2, skin_band=1.5,
           bolt_hole_d=5.5, bolt_pitch=None, flange_thickness=5.0, self_supporting_deg=45.0,
           hot_own=(1.3, 2.3), hot_lean=0.6, cap_t=0.8, hot_cone=50.0) -> Design:
    """Derive every dimension (mm) from the few that matter.

    length, diameter : the core, dome tip to dome tip and at the plenums
    waist_ratio      : core diameter at the centre / at the plenums
    hot_port_ratio, cold_port_ratio : port bore diameters / `diameter`
    cell_size        : gyroid period, the same all through the core
    wall_level       : wall half-thickness in gyroid level-set units (the level
                       set spans about +-1.5; 0.32 is 0.41 mm at its thinnest
                       at a 7 mm cell)
    housing_wall     : housing wall thickness
    edge_round       : how far the fluid channels' edges round inward at the
                       core's surface (cosmetic)
    skin_band        : depth over which the gyroid fades to wall inside the core
    bolt_hole_d      : M5 clearance by default; counterbored 1.7x through a boss
    bolt_pitch       : (along X, along Z) bolt spacing; default in line with the
                       plenums' feet, the heads clear of the headers' ridges
    flange_thickness : the mounting plate
    self_supporting_deg : the printer's overhang angle from horizontal; outside
                       faces are designed 5 deg steeper
    hot_own          : the hot ownership zone, in hot bore radii from the dome's
                       tip: fully hot inside the first, the lean fading out by
                       the second
    hot_lean         : how far the field leans hot at the full-hot zone's edge,
                       in level-set units, so the hot channels widen towards the
                       port. Held under 1.3 - 2 level, so no level set of the
                       wall passes a gyroid extremum (which would leave wall
                       blobs floating in the hot stream)
    cap_t            : thickness of the wall shells that close each fluid's
                       channels where they meet the other's full zone
    hot_cone         : pitch of the full-hot zone's cones from horizontal, so
                       the ceilings its shell makes are printable
    """
    half_len, plenum_r = length / 2.0, diameter / 2.0
    waist_r = plenum_r * waist_ratio
    hot_r, cold_r = plenum_r * hot_port_ratio, plenum_r * cold_port_ratio
    wall = housing_wall
    xp = half_len * 0.62
    angle = math.radians(self_supporting_deg + 5.0)
    steep = math.tan(angle)
    keel_c, keel_s = math.cos(angle), math.sin(angle)
    slope = (plenum_r - waist_r) * math.pi / (2.0 * xp)
    dome_a, dome_b = half_len - xp, plenum_r - hot_r
    # Fittings: a short thick-walled boss out of the housing ending in a hex
    # nut whose flats stand 1.2 walls proud of the boss. The nut's inner face is
    # chamfered down to the boss as shallow as printing allows: on the hot nuts
    # (axis horizontal) the chamfer's underside is a cone generator, which needs
    # radius/axial >= tan(angle); on the cold nuts (axis vertical) the chamfer
    # is the overhang, which needs radius/axial <= 1/tan(angle).
    fit_wall = 1.6 * wall
    header_h = 1.25 * cold_r
    header_angle = math.radians(self_supporting_deg)
    reach = plenum_r + header_h + wall / math.cos(header_angle)
    boss_blend = 0.75 * cold_r
    # Tangential cold ports, the axis on the core's surface, pulled in only if
    # the boss would stand proud of the header's ridge.
    cold_z = min(plenum_r, reach - (cold_r + fit_wall) - 0.5 * boss_blend)

    def nut(port_r, slope_):
        boss_r = port_r + fit_wall
        apothem = boss_r + 1.2 * wall
        chamfer_len = (apothem / _COS30 - boss_r) / slope_
        return boss_r, apothem, 0.5 * (chamfer_len + 0.35 * port_r)

    hot_boss_r, hot_apothem, hot_half = nut(hot_r, steep)
    cold_boss_r, cold_apothem, cold_half = nut(cold_r, 1.0 / steep)
    collar_end = half_len + wall + 0.5 * hot_r + 2.0 * hot_half
    boss_top = math.sqrt(max(reach ** 2 - (cold_z - cold_r - fit_wall) ** 2, 0.0))
    boss_end = boss_top + 0.5 * cold_r + 2.0 * cold_half
    # Base: its top two walls under the header ridges; the keel is cut off
    # there into a saddle foot.
    base_top = -(reach + 2.0 * wall)
    bed = base_top - flange_thickness
    foot_half = (reach + base_top * keel_c) / keel_s
    bolt_r = bolt_hole_d / 2.0
    cbore_r = 1.7 * bolt_r
    mboss_r = cbore_r + 1.25 * wall
    if bolt_pitch is None:
        bolt_pitch = (2.0 * xp, 2.0 * (reach + cbore_r + 2.5))
    corner = mboss_r + 2.0
    bolt_x, bolt_z = bolt_pitch[0] / 2.0, bolt_pitch[1] / 2.0
    # The rib's end: its underside leaves the bed at `foot_end` and rises at the
    # print angle to the hot fitting's lowest point, at its outer end (the nut
    # keel's apex, or the collar keel's if that's lower).
    nut_apex = -(hot_apothem * keel_s + 0.5 * hot_apothem / _COS30 * keel_c) / keel_c
    fitting_low = min(-hot_boss_r / keel_c, nut_apex)
    foot_end = collar_end - (fitting_low - bed) / steep
    # The field.
    freq = 2.0 * math.pi / cell_size
    bias = 1.6 + wall_level
    hot_own_in, hot_own_out = hot_own[0] * hot_r, hot_own[1] * hot_r
    hot_lean = min(hot_lean, 1.3 - 2.0 * wall_level)
    plug_band = 2.0
    cap_k = 2.0 * wall_level / cap_t
    roof_t = math.tan(math.radians(60.0))
    hot_c, hot_s = math.cos(math.radians(hot_cone)), math.sin(math.radians(hot_cone))
    lip = (2.0 * freq
           + 1.5 * hot_lean / (hot_own_out - hot_own_in)
           + (1.5 * 1.5 / skin_band if skin_band > 0.0 else 0.0))
    lip = max(lip, 1.5 * bias / plug_band, cap_k)
    return Design(
        half_len=half_len, plenum_r=plenum_r, waist_r=waist_r, xp=xp,
        prof_k=min(1.0 / math.sqrt(1.0 + slope * slope), min(dome_a, dome_b) / dome_b),
        dome_a=dome_a, dome_b=dome_b, hot_r=hot_r, cold_r=cold_r, wall=wall,
        keel_c=keel_c, keel_s=keel_s, flare_k=1.0 / steep,
        hot_boss_r=hot_boss_r, hot_nut_apothem=hot_apothem, hot_nut_half=hot_half,
        hot_nut_mid=collar_end - hot_half, hot_chamfer=steep, nut_pad=hot_half - wall,
        collar_end=collar_end, hot_pipe_end=collar_end + 1.8 * hot_r,
        cold_boss_r=cold_boss_r, cold_nut_apothem=cold_apothem, cold_nut_half=cold_half,
        cold_nut_mid=boss_end - cold_half, cold_chamfer=1.0 / steep, cold_z=cold_z,
        cold_mouth_y=math.sqrt(max(plenum_r ** 2 - cold_z ** 2, 0.0)), boss_end=boss_end,
        # The prop cone reaches the header's ridge at the equator, so it's
        # buried in the body until the boss clears it.
        flare_y=-(reach - cold_z) * steep, cold_pipe_end=boss_end + 1.5 * cold_r,
        boss_blend=boss_blend, cold_blend=0.4 * cold_r, hot_blend=0.4 * hot_r,
        header_h=header_h, hcos=math.sin(header_angle), hsin=math.cos(header_angle),
        header_round=header_h, header_blend=1.5 * header_h, join_round=0.35 * cold_r, reach=reach,
        base_top=base_top, bed=bed, spine_half=foot_half + wall, rib_half=0.75 * wall,
        rib_rise=steep, foot_end=foot_end,
        bolt_x=bolt_x, bolt_z=bolt_z, bolt_r=bolt_r, cbore_r=cbore_r, mboss_r=mboss_r,
        mboss_h=bolt_hole_d, plate_hx=bolt_x + corner, plate_hz=bolt_z + corner, plate_round=corner,
        gusset_t=2.0 * wall, gusset_rise=steep,
        # Lightening windows each side of the rib, stopping short of the beams
        # the saddle feet stand on.
        win_hx=bolt_x - mboss_r - 4.0, win_z0=0.75 * wall + 3.0, win_z1=bolt_z + corner - 8.0,
        win_round=5.0,
        freq=freq, level=wall_level, skin_band=skin_band, edge_round=max(edge_round, 1e-3),
        bias=bias,
        bore_own_r=1.35 * cold_r, header_dip=0.6 * cold_r,
        zone_round=0.5 * cold_r, hot_own_in=hot_own_in, hot_own_out=hot_own_out,
        hot_lean=hot_lean, cap_k=cap_k, cap_round=0.15, roof_t=roof_t, roof_n=1.0 / math.sqrt(1.0 + roof_t * roof_t),
        hot_c=hot_c, hot_s=hot_s,
        inv_lip=1.0 / lip, plug_band=plug_band, cell=cell_size,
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
    """Cubic smooth min: a union filleted over ~k; never above min(a, b).
    Cubic, so on polished copper the fillet shows no kink in the reflections."""
    h = m.max(k - m.abs(a - b), 0.0) / k
    return m.min(a, b) - h * h * h * k / 6.0


def _teardrop_r(m, y, z, c, s):
    """Teardrop 'radius' in a (y, z) section: the distance from the axis
    above, and below the tangent points (at acos(c) off the bottom) the
    distance along the faces' normal, so `<= R` is a disc with a V keel of
    faces at the print angle under it. Lipschitz 1."""
    r = m.hypot(y, z)
    return m.where(-y > r * c, m.abs(z) * s - y * c, r)


def _capped(m, dr, da):
    """Exact SDF of a finite cylinder from its radial and axial slab distances."""
    return m.min(m.max(dr, da), 0.0) + m.hypot(m.max(dr, 0.0), m.max(da, 0.0))


def _slab(m, x, lo, hi):
    return m.abs(x - 0.5 * (lo + hi)) - 0.5 * (hi - lo)


def _hex_prism(m, u, v, axial, apothem, half_len):
    """A hexagonal prism (a nut) from its section coordinates (u, v), its
    axial offset from the middle, its apothem and half its length. Flats face
    +-v; corners point along +-u."""
    kx, ky, kz = -0.8660254, 0.5, 0.57735
    cx, cy = m.abs(u), m.abs(v)
    t = 2.0 * m.min(kx * cx + ky * cy, 0.0)
    cx, cy = cx - t * kx, cy - t * ky
    edge = m.clamp(cx, -kz * apothem, kz * apothem)
    dist = m.hypot(cx - edge, cy - apothem)
    d_r = m.where(cy < apothem, -dist, dist)
    return _capped(m, d_r, m.abs(axial) - half_len)


def _nut_chamfer(m, r, axial, half_len, boss_r, slope):
    """The cone that chamfers a nut's inner face (axial = -half_len) down to
    its boss: radius `boss_r` there, growing by `slope` per unit outward."""
    return (r - boss_r - (axial + half_len) * slope) / m.sqrt(1.0 + slope * slope)


def _chamfered_nut(m, u, v, axial, apothem, half_len, boss_r, slope):
    return m.max(_hex_prism(m, u, v, axial, apothem, half_len),
                 _nut_chamfer(m, m.hypot(u, v), axial, half_len, boss_r, slope))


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
    Both pieces read the same at |x| = xp, so the field is continuous there."""
    s = m.sin((0.5 * math.pi) * ax / P.xp)
    r = P.waist_r + (P.plenum_r - P.waist_r) * s * s
    ex = (ax - P.xp) / P.dome_a
    ey = m.max(rho - P.hot_r, 0.0) / P.dome_b
    return m.where(ax <= P.xp, (m.max(rho, P.hot_r) - r) * P.prof_k,
                   (m.hypot(ex, ey) - 1.0) * (P.dome_b * P.prof_k))


def _envelope(m, P, x, y, z):
    """The core and its headers, the inner join filleted (kept small: wider,
    the header's flanks would blend into the core's ceiling too flat to print)."""
    ax, rho = m.abs(x), m.hypot(y, z)
    return _smin(m, _core_profile(m, P, ax, rho), _header(m, P, ax, rho, False), P.join_round)


def _cold_local(m, P, x, y, z, side):
    """(u, v, w) in one cold port's frame: origin on its axis at y = 0. side 1
    is the inlet (+x, +z), -1 the outlet, the inlet turned 180 deg about Y."""
    return side * x - P.xp, y, side * z - P.cold_z


def _cold_port(m, P, x, y, z, radius, y_lo, y_hi):
    d = None
    for side in (1.0, -1.0):
        u, v, w = _cold_local(m, P, x, y, z, side)
        e = _capped(m, m.hypot(u, w) - radius, _slab(m, v, y_lo, y_hi))
        d = e if d is None else m.min(d, e)
    return d


def _hot_port(m, P, x, y, z, radius, x_lo, x_hi):
    """Both hot bores: round, on the axis."""
    return _capped(m, m.hypot(y, z) - radius, _slab(m, m.abs(x), x_lo, x_hi))


def _hot_nut(m, P, x, y, z):
    """The hot nuts: a corner points straight down, so under its two lower
    side corners (whose faces are only 30 deg from horizontal) each carries a
    keel of print-angle faces down to the rib. The chamfer cone trims the
    keel too, except in a pad at the outer end, where it runs whole down to
    its apex (trimmed, its bottom would be a flat arc wider than the rib)."""
    u, v, axial = y, z, m.abs(x) - P.hot_nut_mid
    a = P.hot_nut_apothem
    side_y = -0.5 * a / _COS30
    keel = m.max(m.max(m.abs(v) * P.keel_s - u * P.keel_c - (a * P.keel_s - side_y * P.keel_c), u - side_y),
                 m.abs(axial) - P.hot_nut_half)
    nut = _chamfered_nut(m, u, v, axial, a, P.hot_nut_half, P.hot_boss_r, P.hot_chamfer)
    cone = _nut_chamfer(m, m.hypot(u, v), axial, P.hot_nut_half, P.hot_boss_r, P.hot_chamfer)
    return m.min(nut, m.max(keel, m.min(cone, P.nut_pad - axial)))


def _cold_nut(m, P, x, y, z):
    d = None
    for side in (1.0, -1.0):
        u, v, w = _cold_local(m, P, x, y, z, side)
        e = _chamfered_nut(m, u, w, v - P.cold_nut_mid, P.cold_nut_apothem, P.cold_nut_half,
                           P.cold_boss_r, P.cold_chamfer)
        d = e if d is None else m.min(d, e)
    return d


def _cold_boss(m, P, x, y, z):
    """The cold bosses, each propped from below by a cone at the print angle
    that grows out of the plenum wall (the tangential boss overhangs it)."""
    d = None
    kk = m.sqrt(1.0 + P.flare_k * P.flare_k)
    for side in (1.0, -1.0):
        u, v, w = _cold_local(m, P, x, y, z, side)
        r = m.hypot(u, w)
        cone = (r - (v - P.flare_y) * P.flare_k) / kk
        e = m.max(_smax(m, r - P.cold_boss_r, cone, P.boss_blend), v - P.boss_end)
        d = e if d is None else m.min(d, e)
    return d


def _rib(m, P, x, y, z):
    """A rib under the keels end to end, carrying every keel apex above the
    base down to the plate; from `foot_end` its underside rises at the print
    angle to the hot fitting's lowest point."""
    ax, az = m.abs(x), m.abs(z)
    rib = m.max(m.max(az - P.rib_half, ax - P.collar_end), _slab(m, y, P.bed, 0.0))
    return m.max(rib, (P.bed + (ax - P.foot_end) * P.rib_rise - y) / m.sqrt(1.0 + P.rib_rise * P.rib_rise))


def _flange(m, P, x, y, z, body):
    """The mounting plate: a rounded rectangle on the bed with two lightening
    windows, a counterbored boss at each corner, and a gusset from each boss up
    into its plenum's keel, all filleted together. `body` is the housing's
    outer solid: the gussets stop a wall inside it, clear of the cavity."""
    ax, az = m.abs(x), m.abs(z)
    top = P.base_top
    cx = m.max(ax - P.plate_hx + P.plate_round, 0.0)
    cz = m.max(az - P.plate_hz + P.plate_round, 0.0)
    plan = m.hypot(cx, cz) - P.plate_round + m.min(m.max(ax - P.plate_hx, az - P.plate_hz)
                                                  + P.plate_round, 0.0)
    plate = _capped(m, plan, _slab(m, y, P.bed, top))
    plate = m.max(plate, (plan + y - top + 1.0) * 0.70710678)
    r = P.win_round
    wz = m.abs(az - 0.5 * (P.win_z0 + P.win_z1)) - 0.5 * (P.win_z1 - P.win_z0)
    ex, ez = m.max(ax - P.win_hx + r, 0.0), m.max(wz + r, 0.0)
    plate = m.max(plate, r - m.hypot(ex, ez) - m.min(m.max(ax - P.win_hx, wz) + r, 0.0))
    rb = m.hypot(ax - P.bolt_x, az - P.bolt_z)
    boss = _capped(m, rb - P.mboss_r, _slab(m, y, P.bed, top + P.mboss_h))
    z0 = P.bolt_z - P.mboss_r
    gusset = m.max(m.max(m.abs(ax - P.bolt_x) - 0.5 * P.gusset_t, az - z0 - P.wall),
                   _slab(m, y, P.bed, top + 30.0))
    gusset = m.max(gusset, (y - top - P.mboss_h - (z0 - az) * P.gusset_rise)
                   / m.sqrt(1.0 + P.gusset_rise * P.gusset_rise))
    gusset = m.max(gusset, -body - P.wall)
    d = _smin(m, _smin(m, plate, boss, P.wall), gusset, P.wall)
    d = m.max(d, P.bed - y)
    return m.max(d, -_bolt_holes(m, P, x, y, z))


def _bolt_holes(m, P, x, y, z):
    """The four clearance holes, counterbored down to the plate's top."""
    rb = m.hypot(m.abs(x) - P.bolt_x, m.abs(z) - P.bolt_z)
    return m.min(rb - P.bolt_r, m.max(rb - P.cbore_r, P.base_top - y))


def _gyroid(m, x, y, z, f):
    sx, sy, sz = x * f, y * f, z * f
    return m.sin(sx) * m.cos(sy) + m.sin(sy) * m.cos(sz) + m.sin(sz) * m.cos(sx)


def _steep_r(m, rh, y, c, s):
    """A 'radius' whose level sets are round round the equator and cones at the
    print angle above and below (the plugs' shape). Lipschitz 1."""
    r = m.sqrt(rh * rh + y * y)
    return m.where(m.abs(y) > r * c, rh * s + m.abs(y) * c, r)


def _cold_zone(m, P, x, y, z):
    """Distance outside the full-cold zones: each cold bore (down to the
    equator) and each header, dipping a little into the core under it. Every
    max / min / abs is rounded (the cold cap follows this field, so a crease
    in it would crease the cold fluid), each rounding grows the zone. Under
    each header the zone dips into the core as a V roof pitched at 60 deg, so
    the cold channels it closes end in printable peaks."""
    k = P.zone_round
    c = k / 6.0
    rho = m.hypot(y, z)
    a = (m.abs(x) - P.xp) * P.hcos
    b = (rho - P.plenum_r) * P.hsin
    header = (_smax(m, a, -a, k) - c) + (_smax(m, b, -b, k) - c) - P.header_h * P.hsin
    # Dipping header_dip into the core under a 45 deg V roof (a flat cut there
    # would be a ceiling over the header's channels at the bottom).
    roof = (P.plenum_r - P.header_dip - rho + m.abs(m.abs(x) - P.xp) * P.roof_t) * P.roof_n
    ring = _smax(m, header, roof, k) - c
    bore = None
    for side in (1.0, -1.0):
        u, v, w = _cold_local(m, P, x, y, z, side)
        e = m.hypot(m.hypot(u, w), m.max(-v, 0.0)) - P.bore_own_r
        bore = e if bore is None else _smin(m, bore, e, k)
    return m.max(_smin(m, ring, bore, k), 0.0)


def _hot_dist(m, P, x, y, z):
    """Distance from the tip of the nearer dome, on the axis."""
    return m.hypot(m.hypot(m.abs(x) - P.half_len, y), z)


def _hot_zone(m, P, x, y, z):
    """Signed distance (steep norm: cones at the print angle above and below)
    to the full-hot zone round the nearer dome's tip."""
    return _steep_r(m, m.hypot(m.abs(x) - P.half_len, z), y, P.hot_c, P.hot_s) - P.hot_own_in


def _plugs_np(P, x, y, z, val):
    n = int(round(P.n_plugs))
    for i in range(n):
        o = P.index("n_plugs") + 1 + 5 * i
        cx, cy, cz, r, sg = (P._v[o + j] for j in range(5))
        d = _steep_r(_NP, np.hypot(x - cx, z - cz), y - cy, P.keel_c, P.keel_s) - r
        if abs(sg) > 1.5:       # an eraser: its fluid fills the ball, rounded like the caps
            s = np.sign(sg)
            val = s * _smax(_NP, s * val, P.level + 0.2 - P.cap_k * d, P.cap_round)
        else:                   # a plug: wall fills the ball
            cap = P.level + P.bias * _smoothstep(_NP, 0.0, P.plug_band, d)
            val = sg * np.minimum(sg * val, cap)
    return val


def _plugs_wgsl(tr, P, x, y, z, val):
    """The plug loop, in WGSL: plug i caps its fluid's side of the field at the
    wall level inside a ball of the steep norm, easing off over `plug_band`;
    an eraser (sign +-2) fills its ball with its own fluid instead."""
    n0 = P.index("n_plugs")
    name = f"t{tr.n}"
    tr.n += 1
    tr.lines += [
        f"var {name} = {_lit(val)};",
        f"for (var i = 0u; i < u32(k[{n0}] + 0.5); i++) {{",
        f"    let o = {n0 + 1}u + 5u * i;",
        f"    let q = vec3<f32>({_lit(x)}, {_lit(y)}, {_lit(z)}) - vec3<f32>(k[o], k[o + 1u], k[o + 2u]);",
        "    let r3 = length(q);",
        f"    let d = select(r3, length(q.xz) * {_lit(P.keel_s)} + abs(q.y) * {_lit(P.keel_c)}, abs(q.y) > r3 * {_lit(P.keel_c)}) - k[o + 3u];",
        f"    let t = clamp(d / {_lit(P.plug_band)}, 0.0, 1.0);",
        "    let sg = k[o + 4u];",
        f"    let plug = sg * min(sg * {name}, {_lit(P.level)} + {_lit(P.bias)} * t * t * (3.0 - 2.0 * t));",
        "    let er_s = sign(sg);",
        f"    let er_a = er_s * {name};",
        f"    let er_b = {_lit(P.level + 0.2)} - {_lit(P.cap_k)} * d;",
        f"    let er_h = max({_lit(P.cap_round)} - abs(er_a - er_b), 0.0) / {_lit(P.cap_round)};",
        f"    let erase = er_s * (max(er_a, er_b) + er_h * er_h * er_h * {_lit(P.cap_round / 6.0)});",
        f"    {name} = select(plug, erase, abs(sg) > 1.5);",
        "}",
    ]
    return _W(tr, name)


def _field(m, P, x, y, z, env):
    """The partition field: < -level hot, > +level cold, else wall. `env` is
    the distance to the core's surface (negative inside)."""
    d_cold = _cold_zone(m, P, x, y, z)
    val = _gyroid(m, x, y, z, P.freq) * _smoothstep(m, 0.0, P.skin_band, -env)
    # The hot lean: towards each hot port the field leans hot, so the hot
    # channels widen. It stays small enough that no wall level set passes a
    # gyroid extremum: the channels widen, nothing pinches off.
    val = val - P.hot_lean * (1.0 - _smoothstep(m, P.hot_own_in, P.hot_own_out, _hot_dist(m, P, x, y, z)))
    # Ownership: each full zone is capped. Its own fluid fills it, and a wall
    # shell 2 level / cap_k thick closes the other fluid's channels where they
    # meet it, a membrane joined to the gyroid's sheets all round. (A bias
    # sweeping the field through the gyroid's extrema instead pinches channels
    # off into blobs of wall floating in the stream.) The hot zone's shell is
    # a steep-norm ball, so its ceilings stand at the print angle; the cold
    # zones are the headers' 45 deg rings and the bores.
    # The joins are rounded (cap_round, in field units): a hard max leaves
    # hair-thin films of the other fluid where the gyroid runs alongside a
    # shell, too thin to drain.
    val = _smax(m, val, P.level + 0.2 - P.cap_k * d_cold, P.cap_round)
    val = _smin(m, val, P.cap_k * _hot_zone(m, P, x, y, z) - P.level - 0.2, P.cap_round)
    if isinstance(m, _Trace):
        return _plugs_wgsl(m, P, x, y, z, val)
    return _plugs_np(P, x, y, z, val)


def _housing(m, P, x, y, z, cutaway):
    # The cavity: the core plus both ports' bores, each filleted into it. The
    # cold bores run down to the equator, where they meet the plenum wall
    # tangentially.
    env = _envelope(m, P, x, y, z)
    cavity = _smin(m, _smin(m, env, _cold_port(m, P, x, y, z, P.cold_r, 0.0, P.boss_end + 1.0), P.cold_blend),
                   _hot_port(m, P, x, y, z, P.hot_r, 0.0, P.collar_end + 1.0), P.hot_blend)
    # Barrel, domes and hot collars all get a teardrop keel; the barrel's is
    # cut off at the base, where it forms the saddle feet under the plenums.
    ax = m.abs(x)
    keel = _teardrop_r(m, y, z, P.keel_c, P.keel_s)
    body = _smin(m, _core_profile(m, P, ax, keel), _header(m, P, ax, keel, True), P.header_blend) - P.wall
    body = m.max(body, P.bed - y)
    collar = _capped(m, keel - P.hot_boss_r, _slab(m, ax, 0.0, P.collar_end))
    body = _smin(m, _smin(m, body, _cold_boss(m, P, x, y, z), P.boss_blend), collar, P.boss_blend)
    solid = m.min(m.min(body, m.min(_hot_nut(m, P, x, y, z), _cold_nut(m, P, x, y, z))), _rib(m, P, x, y, z))
    d = m.max(solid, -cavity)
    if cutaway:
        # Keep the -Z half. The cold ports sit off the cut, one each side, so
        # round each the section steps to its own axis: the front inlet keeps
        # its back half, the rear outlet shows its bore.
        col = P.cold_nut_apothem / _COS30 + 1.0
        lo, hi = P.cold_mouth_y - P.cold_boss_r - 1.0, P.boss_end + 1.0
        u, v, w = _cold_local(m, P, x, y, z, 1.0)
        front = _capped(m, m.hypot(u, w) - col, _slab(m, v, lo, hi))
        u, v, w = _cold_local(m, P, x, y, z, -1.0)
        back = _capped(m, m.hypot(u, w) - col, _slab(m, v, lo, hi))
        keep = m.min(z, m.max(z - P.cold_z, front))
        keep = m.max(keep, -m.max(back, -P.cold_z - z))
        d = m.max(d, keep)
    # The plate stays whole in the cutaway, filleted onto the body; the fillet
    # mustn't reach into the cavity, the bolt holes or under the bed.
    d = m.max(_smin(m, d, _flange(m, P, x, y, z, body), P.wall), -cavity)
    d = m.max(d, -_bolt_holes(m, P, x, y, z))
    return m.max(d, P.bed - y)


def _part(m, P, x, y, z, part, cutaway=False, section=False):
    """The signed distance of one part at local (x, y, z). `section` cuts it
    on the axial plane z = 0 for a render: the +z half is removed down to the
    header ridges' depth, so the keel and the plate stay whole below."""
    if section and part != _SCAN:
        return m.max(_part(m, P, x, y, z, part, cutaway), m.min(z, y + P.reach))
    if part == _HOUSING:
        return _housing(m, P, x, y, z, cutaway)
    env = _envelope(m, P, x, y, z)
    v = _field(m, P, x, y, z, env)
    env_f = env + 0.02          # fluids stop a hair short of the housing
    # Each fluid's pipe stub blends into the core; clipped to stay off the
    # wall, so the blend can't bridge the membrane.
    off_wall = m.min((P.level - m.abs(v)) * P.inv_lip, -env_f)
    if part == _HOT:
        # Channel edges rounded inward at the housing (cosmetic), and a round
        # pipe from the dome's end face out through the fitting.
        d = _smax(m, (v + P.level) * P.inv_lip, env_f, P.edge_round)
        pipe = _hot_port(m, P, x, y, z, 0.98 * P.hot_r, P.half_len - 0.05 * P.hot_r, P.hot_pipe_end)
        return m.max(_smin(m, d, pipe, P.hot_blend), off_wall)
    if part == _COLD:
        d = _smax(m, (P.level - v) * P.inv_lip, env_f, P.edge_round)
        d = _smin(m, d, _cold_port(m, P, x, y, z, 0.98 * P.cold_r, 0.0, P.cold_pipe_end), P.cold_blend)
        return m.max(d, off_wall)
    if part == _WALL:
        return m.max((m.abs(v) - P.level) * P.inv_lip, env_f)
    # _SCAN: a voxel code for the closed-cell scan, not a distance: 0 wall or
    # outside (the wall grown by about 0.05 mm, so space can't slip through a
    # thin wall between voxels), 1 hot, 2 cold, +4 inside the port's own zone.
    space = m.and_(env < -0.07, (m.abs(v) - P.level) * P.inv_lip > 0.05)
    hot_pin = _hot_zone(m, P, x, y, z) < 0.0
    cold_pin = _cold_zone(m, P, x, y, z) <= 0.0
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
    THREAD_SAFE = True      # sdf_numpy reads only its arguments and the part's fixed settings

    def __init__(self, part, d: Design, plugs=(), cutaway=False, section=False, **kw):
        kw.setdefault("name", _PART_NAMES[part])
        super().__init__(center=(0.0, d.y0, 0.0), **kw)
        self.part, self.design, self.cutaway, self.section = part, d, bool(cutaway), bool(section)
        self.set_plugs(plugs)
        names = d.names + ["n_plugs"] + [f"plug{i}" for i in range(5 * _MAX_PLUGS)]
        self._names = names
        tr = _Trace()
        P = _Params(names, None, tr)
        out = _part(tr, P, _W(tr, "p.x"), _W(tr, "p.y"), _W(tr, "p.z"), part, self.cutaway, self.section)
        self.WGSL = "\n".join(tr.lines + [f"return {_lit(out)};"])

    def set_plugs(self, plugs):
        if len(plugs) > _MAX_PLUGS:
            raise RuntimeError(f"{len(plugs)} plugs and erasers; at most {_MAX_PLUGS}")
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
        return _part(_NP, P, p[:, 0], p[:, 1], p[:, 2], self.part, self.cutaway, self.section)

    def local(self, pts):
        """This part's field at local points, on NumPy (float64)."""
        pts = np.asarray(pts, np.float64).reshape(-1, 3)
        return self.sdf_numpy(pts, self.sdf_params())

    def sdf_bounds(self):
        d = self.design
        if self.part == _HOUSING:
            cold_reach = d.cold_z + d.cold_nut_apothem / _COS30
            rz = max(d.reach, d.hot_nut_apothem, d.plate_hz, d.spine_half, cold_reach) + 0.5
            rx = max(d.collar_end, d.plate_hx, d.xp + d.cold_nut_apothem / _COS30) + 0.5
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
            r = float(np.linalg.norm(pts - centre, axis=1).max()) + 3.0 * h
            sign = 1.0 if fluid[tuple(idx[0])] == 2 else -1.0
            found.append((*map(float, centre), r, sign))
        if not found:
            return plugs
        plugs += found
    raise RuntimeError(f"closed cells left after {rounds} rounds of sealing")


def _relieve_islands(d: Design, plugs, h=0.25, max_tip=2, rounds=3):
    """Find the patches of wall that would start printing in mid-air (a layer
    patch with nothing under it, bigger than `max_tip` voxels), and erase each
    one that has a single fluid all round it: a ball of the steep norm round
    the patch is filled with that fluid, so the wall above it ends on the
    ball's print-angle cone instead of hanging. With one fluid on every side,
    erasing wall can't join the two circuits. Re-scans, since an erased tip
    may leave a new one higher up. Returns the erasers as (x, y, z, r, +-2)."""
    from scipy import ndimage
    lo, hi = map(np.asarray, HeatExchangerPart(_HOUSING, d).sdf_bounds())
    lo = lo - h
    n = np.ceil((hi - lo + h) / h).astype(int)
    k = np.ones((3, 3), bool)
    erasers = []
    for _ in range(rounds):
        cur_plugs = list(plugs) + erasers
        house = sample_grid(HeatExchangerPart(_HOUSING, d, cur_plugs), lo, n, h) <= 0.03
        wall = HeatExchangerPart(_WALL, d, cur_plugs)
        solid = house | (sample_grid(wall, lo, n, h) <= 0.05 * d.inv_lip)
        del house
        scan = HeatExchangerPart(_SCAN, d, cur_plugs)
        found = []
        j0 = int(np.nonzero(solid.any(axis=(0, 2)))[0][0])
        # All layers at once: each layer's 2D dilation and 2D labelling as one
        # 3D call with a structure that only links voxels within a layer.
        k3 = np.zeros((3, 3, 3), bool)
        k3[:, 1, :] = k
        dil = ndimage.binary_dilation(solid, k3)
        below = np.zeros_like(solid)
        below[:, 1:, :] = dil[:, :-1, :]
        lab3, nl3 = ndimage.label(solid, structure=k3)
        held3 = np.zeros(nl3 + 1, bool)
        held3[lab3[solid & below]] = True
        tips = []
        for c, box in enumerate(ndimage.find_objects(lab3), start=1):
            if box is None or held3[c]:
                continue
            j = box[1].start
            if j <= j0:
                continue
            idx3 = np.argwhere(lab3[box] == c) + [sl.start for sl in box]
            idx = idx3[:, [0, 2]]
            tips.append((j, tuple(idx[0]), idx))   # layer, then 2D label order (first voxel in raster order)
        tips.sort(key=lambda t: (t[0], t[1]))
        for j, _, idx in tips:
            if len(idx) <= max_tip:
                continue
            xz = lo[[0, 2]] + (idx + 0.5) * h
            cen = xz.mean(0)
            y = lo[1] + (j + 0.5) * h
            r = max(0.6, float(np.linalg.norm(xz - cen, axis=1).max()) + 2.0 * h)
            # Which fluid the eraser fills: the scan's codes through the part
            # it turns to fluid (to about 0.3 past r). Its cap's wall shell
            # closes off anything beyond, as the hot zone's shell does.
            u = np.random.default_rng(j).normal(size=(600, 3))
            u *= (r + 0.3) * np.random.default_rng(j + 1).random((600, 1)) ** (1 / 3) / np.linalg.norm(u, axis=1)[:, None]
            pts = np.array([cen[0], y, cen[1]]) + u
            code = np.rint(scan.local(pts)).astype(int) & 3
            kinds = set(code[code > 0].tolist())
            if len(kinds) != 1:
                continue    # both fluids in it (or none): leave it
            found.append((float(cen[0]), float(y), float(cen[1]), r, -2.0 if kinds == {1} else 2.0))
        if not found:
            return erasers
        erasers += found
    return erasers




# ── Assembly ─────────────────────────────────────────────────────────────────

def build_heat_exchanger_objects(cutaway: bool = True, show_wall: bool = True,
                                 seal_closed_cells: bool = True, section: bool = False, **params):
    """Hot fluid, cold fluid, housing and (with `show_wall`) the gyroid wall.
    Keyword arguments go to `design()`. The flow axis is world X; the part
    stands on its plate on Y = 0, cold ports up. `cutaway` cuts the housing in
    half lengthways (the plate stays whole); `section` cuts every part on the
    axial plane instead (the render's view)."""
    d = design(**params)
    plugs = _seal_closed_cells(d) if seal_closed_cells else []
    if seal_closed_cells:
        plugs += _relieve_islands(d, plugs)
    cutaway = cutaway and not section
    hot = HeatExchangerPart(_HOT, d, plugs, section=section, info={"role": "Hot circuit"})
    cold = HeatExchangerPart(_COLD, d, plugs, section=section, info={"role": "Cold circuit"})
    hot.material, cold.material = _glass(**HOT_GLASS), _glass(**COLD_GLASS)
    hot.printed = cold.printed = False      # not printed: left out of the overhang check
    housing = HeatExchangerPart(_HOUSING, d, plugs, cutaway=cutaway, section=section, info={"role": "Housing"})
    housing.material = Material(color=tuple(COPPER["color"]), alpha=1.0,
                                metallic=1.0, roughness=COPPER["roughness"], ior=1.45)
    objects = [hot, cold, housing]
    if show_wall:
        wall = HeatExchangerPart(_WALL, d, plugs, section=section, info={"role": "Heat-transfer surface"})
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
    each cold header and the cap round it."""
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
                       fl: Water = Water(), k_wall: float = K_PRINT):
    """UA, effectiveness, heat duty and pumping power of the printed core at
    `scale` x the duty flow (both sides)."""
    q = DUTY["q_lpm"] * scale / 60000.0
    v, length = meas["v_core"], meas["length"]
    hh, dph, reh = _gyroid_side(q, meas["eps_hot"], meas["a_hot"], v, length, fl, h_scale, dp_scale)
    hc, dpc, rec = _gyroid_side(q, meas["eps_cold"], meas["a_cold"], v, length, fl, h_scale, dp_scale)
    area = 0.5 * (meas["a_hot"] + meas["a_cold"])
    r_wall = meas["wall_t"] * 1e-3 / (k_wall * area)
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
    caps and shell bosses with the same port bores, on the same mounting plate."""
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
    cap_mass: float = 0.21            # kg each: cast 316 end cap with its port boss
    boss_mass: float = 0.035          # kg each: shell port boss
    port_hot: float = 16e-3           # port bores, as the printed part's
    port_cold: float = 12e-3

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

    def solid_volume(self):
        """Metal in the exchanger itself (m^3), without the mounting plate."""
        return self.mass(0.0) / RHO_STEEL

    def envelope_volume(self, d: Design):
        """Shell plus end caps: the caps reach as far past the tubes as the
        printed part's boss faces reach past its core."""
        caps = 2.0 * (d.collar_end - d.half_len) * 1e-3
        return math.pi * (self.shell_od / 2) ** 2 * (self.length + caps)


# Tube bundles that fill a shell: full hexagonal rings of 6 mm tubes on an 8 mm
# pitch (2, 3 and 4 rings) in the smallest standard 316L tube shell they fit.
BUNDLES = ((19, 50.8e-3, 1.2e-3), (37, 63.5e-3, 1.6e-3), (61, 76.2e-3, 1.6e-3))


def sized_shell_and_tube(target_ua: float, fl: Water = Water(), max_length: float = 2.0,
                         ports=(16e-3, 12e-3)):
    """The lightest shell-and-tube from `BUNDLES` whose UA at the duty is
    `target_ua`: each bundle stretched (baffles at the same spacing, end caps
    scaled with the shell) until it reaches it. None if none does by
    `max_length` m."""
    best = None
    for n, od, t in BUNDLES:
        def make(length):
            k = (od / BUNDLES[0][1]) ** 2
            spacing = 0.65 * (od - 2 * t)
            return ShellAndTube(shell_od=od, shell_t=t, n_tubes=n, length=length,
                                n_baffles=max(1, round(length / spacing) - 1),
                                cap_mass=ShellAndTube.cap_mass * k, boss_mass=ShellAndTube.boss_mass,
                                port_hot=ports[0], port_cold=ports[1])
        if shell_and_tube_performance(make(max_length), fl=fl)["ua"] < target_ua:
            continue
        lo, hi = 0.01, max_length
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if shell_and_tube_performance(make(mid), fl=fl)["ua"] < target_ua else (lo, mid)
        cand = make(hi)
        if best is None or cand.mass(0.0) < best.mass(0.0):
            best = cand
    return best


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
    dp_t += 2.0 * _port_loss(q, s.port_hot, fl)
    dp_s += 2.0 * _port_loss(q, s.port_cold, fl)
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
    ports = (2.0 * d.hot_r * 1e-3, 2.0 * d.cold_r * 1e-3)
    base = ShellAndTube(length=2.0 * d.half_len * 1e-3, port_hot=ports[0], port_cold=ports[1])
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
    plate_v = 2 * d.plate_hx * 2 * d.plate_hz * (d.base_top - d.bed) * 1e-9
    m_base = base.mass(RHO_PRINT * plate_v)
    v_print = math.pi * d.reach ** 2 * 2 * d.collar_end * 1e-9
    v_base = base.envelope_volume(d)
    # Material-neutral: UA per litre of metal (the mounting plate left out of both).
    solid_print = meas["v_housing"] + meas["v_wall"] - plate_v
    # A shell-and-tube sized to do what the printed one does at the duty.
    sized = sized_shell_and_tube(g["ua"], ports=ports)
    sb = shell_and_tube_performance(sized) if sized else None
    # The same part printed in 316L, for water that aluminium shouldn't see.
    g316 = gyroid_performance(d, meas, 1.0, h_scale, dp_scale, k_wall=K_STEEL)
    out = dict(
        gyroid=g, gyroid_eq=g_eq, base=b, flow_scale_eq=s_eq,
        mass_print=m_print, mass_base=m_base, vol_print=v_print, vol_base=v_base, meas=meas,
        ua_at_duty=g["ua"] / b["ua"], duty_ratio=g["duty"] / b["duty"],
        ua_per_kg=(g_eq["ua"] / m_print) / (b["ua"] / m_base),
        ua_per_l=(g_eq["ua"] / v_print) / (b["ua"] / v_base),
        ua_per_metal=(g["ua"] / solid_print) / (b["ua"] / base.solid_volume()),
        sized=sized, sized_perf=sb,
        sized_mass=sized.mass(RHO_PRINT * plate_v) if sized else math.inf,
        sized_vol=sized.envelope_volume(d) if sized else math.inf,
        g316=g316, mass_316=m_print * RHO_STEEL / RHO_PRINT,
    )
    out["sized_mass_ratio"] = out["sized_mass"] / m_print
    out["sized_vol_ratio"] = out["sized_vol"] / v_print
    if verbose:
        _print_report(d, out)
    return out


def _print_report(d, r):
    g, ge, b, m = r["gyroid"], r["gyroid_eq"], r["base"], r["meas"]
    print("\nGyroid counterflow exchanger vs compact shell-and-tube")
    print(f"  duty: water {DUTY['q_lpm']} L/min each side, {DUTY['t_hot']:.0f} C hot / "
          f"{DUTY['t_cold']:.0f} C cold in")
    print(f"  At the duty: {r['ua_at_duty']:.1f}x the UA and {r['duty_ratio']:.1f}x the heat moved "
          f"({g['duty']:.0f} W against {b['duty']:.0f} W), same port bores and mounting plate")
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
    z, zp = r["sized"], r["sized_perf"]
    if z is not None:
        print(f"  a shell-and-tube sized for that duty ({z.n_tubes} tubes in a {z.shell_od * 1e3:.1f} mm shell, "
              f"{z.length * 1e3:.0f} mm long, UA {zp['ua']:.1f} W/K, {zp['power'] * 1e3:.1f} mW): "
              f"{r['sized_mass']:.2f} kg and {r['sized_vol'] * 1e3:.2f} L, "
              f"{r['sized_mass_ratio']:.1f}x the printed part's mass and {r['sized_vol_ratio']:.1f}x its envelope")
    else:
        print("  no shell-and-tube in the catalogue reaches that duty")
    print(f"  material-neutral: {r['ua_per_metal']:.1f}x the UA per litre of metal at the duty")
    print(f"  printed in 316L instead: {r['mass_316']:.2f} kg, UA {r['g316']['ua']:.1f} W/K "
          f"({r['g316']['ua'] / b['ua']:.1f}x the baseline's)")
    print(f"  at equal pumping power: {r['ua_per_kg']:.1f}x the UA per kg, "
          f"{r['ua_per_l']:.1f}x per litre of envelope")


# ── CFD validation (OpenFOAM) ────────────────────────────────────────────────
# The porous-medium model above rests on two correlations. These cases check
# them against flow solutions of a piece of the core: the counterflow
# section's gyroid (same cell, same wall level), 2 x 2 cells across, its side
# faces slip (a cut through a larger lattice). Two cases, written by
# fluidform.openfoam:
#
#   flow  the hot labyrinth alone, 3 cells long between open plenums, walls
#         isothermal, temperature a passive scalar (simpleFoam): checks Ergun's
#         pressure drop and Wakao-Kaguei's h on their own;
#   cht   both labyrinths and the wall between them, 4 cells long, hot in at
#         one end and cold at the other (chtMultiRegionSimpleFoam): checks the
#         UA the model builds from them, wall conduction included.
#
# Both run at the duty's superficial velocity. Stations half a cell (flow) or
# one cell (cht) in from each end leave the entry and exit out of the
# comparison, and span a whole number of cells.

CFD_CELLS_ACROSS = 2
CFD_FLOW_CELLS = 3
CFD_CHT_CELLS = 4
CFD_PLENUM = 5.0          # mm, the flow case's open plenums


def _section_field(d: Design):
    """The section's partition field, f(points mm) -> gyroid value."""
    return lambda p: _gyroid(np, p[:, 0], p[:, 1], p[:, 2], d.freq)


def _section_sdf(d: Design, side: str):
    """A distance-like function (mm) of one region of the section, negative
    inside it: ``hot`` (field < -level), ``cold`` (field > level) or
    ``solid`` (everything but the hot labyrinth). The field's gradient is at
    most about 1.5 x freq near the level sets, so dividing by that keeps it
    from overstating the distance."""
    g, t, k = _section_field(d), d.level, 1.0 / (1.5 * d.freq)
    if side == "hot":
        return lambda p: (g(p) + t) * k
    if side == "cold":
        return lambda p: (t - g(p)) * k
    if side == "solid":
        return lambda p: (-t - g(p)) * k
    raise ValueError(side)


def section_geometry(d: Design | None = None, h: float = 0.05):
    """Porosity, wetted area per volume (1/m) of each labyrinth, and the
    wall's thickness (mm), measured on one cell of the section's field as
    `measure_core` measures the core (coarea for the areas)."""
    d = d or design()
    ax = (np.arange(int(round(d.cell / h))) + 0.5) * h
    X, Y, Z = np.meshgrid(ax, ax, ax, indexing="ij")
    v = _gyroid(np, X, Y, Z, d.freq)
    grad = np.sqrt(sum(g * g for g in np.gradient(v, h)))
    vol, e = v.size * h ** 3, 0.02
    area = {s: grad[np.abs(v - lev) < e].sum() * h ** 3 / (2 * e) for s, lev in (("hot", -d.level), ("cold", d.level))}
    wall = (np.abs(v) <= d.level).sum() * h ** 3
    return dict(eps_hot=float((v < -d.level).mean()), eps_cold=float((v > d.level).mean()),
                av_hot=area["hot"] / vol * 1e3, av_cold=area["cold"] / vol * 1e3,
                wall_t=float(wall / (0.5 * (area["hot"] + area["cold"]))))


def _duty_velocity(d: Design, meas=None):
    """The hot side's superficial velocity at the duty, m/s."""
    meas = meas or measure_core(d)
    return DUTY["q_lpm"] / 60000.0 / (meas["v_core"] / meas["length"])


def export_cfd(directory, d: Design | None = None, processors=8, velocity=None, refine=2):
    """Write the two OpenFOAM cases into ``directory``/flow and /cht.
    Returns their paths."""
    from pathlib import Path
    from fluidform import openfoam as of
    d = d or design()
    us = velocity or _duty_velocity(d)
    w = CFD_CELLS_ACROSS * d.cell
    fl = Water()
    fluid = of.Fluid("water", fl.rho, fl.mu, fl.k, fl.cp)
    root = Path(directory)
    x0 = CFD_PLENUM
    x1 = x0 + CFD_FLOW_CELLS * d.cell
    flow_solid = _section_sdf(d, "solid")
    solid = lambda p: np.maximum(flow_solid(p), np.maximum(x0 - p[:, 0], p[:, 0] - x1))
    note = dict(example="example_heat_exchanger", cell=d.cell, level=d.level)
    flow = of.export_flow_case(root / "flow", solid, ((0, 0, 0), (x1 + CFD_PLENUM, w, w)), us,
                               fluid=fluid, cell=0.5, refine=refine, planes=(x0 + 0.5 * d.cell, x1 - 0.5 * d.cell),
                               processors=processors, notes=note | dict(section=[x0, x1]))
    length = CFD_CHT_CELLS * d.cell
    cht = of.export_cht_case(root / "cht", _section_sdf(d, "hot"), _section_sdf(d, "cold"),
                             ((0, 0, 0), (length, w, w)), us, t_hot=DUTY["t_hot"], t_cold=DUTY["t_cold"],
                             fluid=fluid, wall=of.Solid("AlSi10Mg", RHO_PRINT, K_PRINT, 900.0),
                             cell=0.5, refine=refine, planes=(d.cell, length - d.cell),
                             processors=processors, notes=note)
    return flow, cht


def cfd_report(directory, d: Design | None = None, verbose=True):
    """The solved cases against the model's correlations, on the section's
    own porosity and area. Returns a dict of (cfd, model) pairs."""
    from pathlib import Path
    from fluidform import openfoam as of
    d = d or design()
    root = Path(directory)
    geo = section_geometry(d)
    fl = Water()
    out = {}
    fr = of.read_flow_results(root / "flow")
    meta = __import__("json").loads((root / "flow" / "fluidform_case.json").read_text())
    us = meta["velocity"]
    s = fr["stretches"][0]
    length = (s["x1"] - s["x0"]) * 1e-3
    cross = (CFD_CELLS_ACROSS * d.cell * 1e-3) ** 2
    v_core = cross * length
    h_m, dp_m, re_p = _gyroid_side(us * cross, geo["eps_hot"], geo["av_hot"] * v_core, v_core, length, fl)
    m_cp = fl.rho * us * cross * fl.cp
    h_cfd = m_cp * s["ntu"] / (geo["av_hot"] * v_core)
    out["flow"] = dict(re_p=re_p, dp=(s["dp"], dp_m), h=(h_cfd, h_m), ntu=(s["ntu"], h_m * geo["av_hot"] * v_core / m_cp),
                       dp_sd=fr["planes"][0]["p_sd"], iterations=fr["iterations"])
    if (root / "cht" / "postProcessing").is_dir():
        cr = of.read_cht_results(root / "cht")
        st = cr["stretches"][0]
        length = (st["x1"] - st["x0"]) * 1e-3
        v_core = cross * length
        hh, dph, _ = _gyroid_side(us * cross, geo["eps_hot"], geo["av_hot"] * v_core, v_core, length, fl)
        hc, dpc, _ = _gyroid_side(us * cross, geo["eps_cold"], geo["av_cold"] * v_core, v_core, length, fl)
        a_h, a_c = geo["av_hot"] * v_core, geo["av_cold"] * v_core
        r_wall = geo["wall_t"] * 1e-3 / (K_PRINT * 0.5 * (a_h + a_c))
        ua_m = 1.0 / (1.0 / (hh * a_h) + 1.0 / (hc * a_c) + r_wall)
        out["cht"] = dict(ua=(st["ua"], ua_m), q=(st["q"], None), q_balance=(st["q_hot"], st["q_cold"]),
                          dp_hot=(st["dp_hot"], dph), dp_cold=(st["dp_cold"], dpc),
                          r_wall_share=r_wall * ua_m, iterations=cr["iterations"])
        if "h_mean" in cr["hot"] and "h_mean" in cr["cold"]:
            # Each side's own h against its wetted wall (whole length, wall at
            # its mean temperature): with the wall carrying heat to another
            # flow rather than held at one temperature, it falls below the
            # isothermal-wall h of the flow case, and that is the UA gap.
            out["cht"]["h_hot"] = (cr["hot"]["h_mean"], hh)
            out["cht"]["h_cold"] = (cr["cold"]["h_mean"], hc)
    if verbose:
        _print_cfd(d, geo, out)
    return out


def _print_cfd(d, geo, r):
    f = r["flow"]
    print("\nCFD (OpenFOAM) against the porous-medium model, on a section of the core")
    print(f"  section: gyroid cell {d.cell:g} mm, wall level {d.level:g}; porosity {geo['eps_hot']:.3f}, "
          f"a_v {geo['av_hot']:.0f} 1/m, wall {geo['wall_t']:.2f} mm; Re_p {f['re_p']:.0f}")
    row = lambda name, pair, unit, fmt: print(
        f"  {name:<34}{pair[0]:>{9}{fmt}} {pair[1]:>{9}{fmt}} {unit:<6}{100 * (pair[0] / pair[1] - 1):+6.0f}%")
    print(f"  {'':<34}{'CFD':>9} {'model':>9}")
    row("hot side alone: pressure drop", f["dp"], "Pa", ".1f")
    row("hot side alone: h (Wakao-Kaguei)", f["h"], "W/m2K", ".0f")
    if "cht" in r:
        c = r["cht"]
        row("both sides: UA over two cells", c["ua"], "W/K", ".3f")
        if "h_hot" in c:
            row("both sides: hot h, conjugate wall", c["h_hot"], "W/m2K", ".0f")
            row("both sides: cold h, conjugate wall", c["h_cold"], "W/m2K", ".0f")
        row("both sides: hot pressure drop", c["dp_hot"], "Pa", ".1f")
        row("both sides: cold pressure drop", c["dp_cold"], "Pa", ".1f")
        qh, qc = c["q_balance"]
        print(f"  heat balance: hot gives {qh:.2f} W, cold takes {qc:.2f} W; wall "
              f"{100 * c['r_wall_share']:.0f}% of the model's resistance")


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
                 show_controls=show_controls, objects=objects, headless=headless)


def render(path, quick=False):
    """A headless path-traced picture: every part cut in half on its axis
    down to the mount, so the two labyrinths fill the frame above the plate."""
    res, spp = ((800, 500), 24) if quick else ((1600, 1000), 256)
    objects = build_heat_exchanger_objects(section=True)
    d = objects[0].design
    cy = d.y0 + 2.0
    camera = Camera(pos=(-0.75 * d.hot_pipe_end, cy + 1.45 * d.hot_pipe_end, 1.75 * d.hot_pipe_end),
                    target=(0.0, cy - 6.0, -6.0))
    scene = Scene(name="Gyroid Heat Exchanger", res=res, camera=camera, objects=objects, headless=True,
                  build_volume=None, background_color=(0.02, 0.02, 0.03), use_gradient=False)
    scene.show_bbox = False
    scene.show_floor = False
    scene.set_skylight(color=(0.8, 0.85, 0.9), intensity=0.35)
    scene.set_sun_lighting(direction=(-0.3, 0.7, 0.65), color=(1.0, 0.97, 0.92), intensity=3.0)
    scene.render_mode = "full"            # glass, metal and bounced light (the window opens in "low")
    scene.save_image(path, samples=spp, bounces=6)
    print(f"  wrote {path}")


if __name__ == "__main__":
    if "--report" in sys.argv:
        thermal_report()
    elif "--openfoam" in sys.argv:
        cases = export_cfd(sys.argv[sys.argv.index("--openfoam") + 1])
        for case in cases:
            print(f"  wrote {case}")
        if "--run" in sys.argv:
            from fluidform import openfoam
            for case in cases:
                print(f"  running {case} in Docker ({openfoam.IMAGE})")
                openfoam.run_case(case)
            cfd_report(sys.argv[sys.argv.index("--openfoam") + 1])
    elif "--cfd-report" in sys.argv:
        cfd_report(sys.argv[sys.argv.index("--cfd-report") + 1])
    elif "--render" in sys.argv:
        render(sys.argv[sys.argv.index("--render") + 1], quick="--quick" in sys.argv)
    else:
        build_heat_exchanger_scene(show_controls=True).start()
