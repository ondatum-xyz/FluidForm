"""Coral injector: a 64-point fuel-gas injector and premix head for a duct burner.

A printed head that bolts into a DN80 combustion-air line and hands a fully
fuelled stream to a rectangular burner. Air comes in through the round end
and leaves through the rectangular one; fuel gas comes in through a
threaded side port and leaves through 64 small tips spread evenly across the
rectangular outlet. Along the axis, from the bottom:

    1. A single fuel channel (amber) comes in through the side, turns up
       into a trunk on the axis and buds, again and again, into 64 channels
       laid out to fill the circle (`DiscSplittingSection`: equal-area
       cells of the disc).
    2. The 64 channels glide sideways, each in a straight line, to the sites
       of a rectangular grid (`SplittingSection`'s layout), while the
       housing morphs from the circle to a rounded rectangle
       (`TransitionSection`).
    3. The head ends in a face of 64 fuel tips on a 10.6 x 7.5 mm grid, with
       the air flowing out between them.

The air (blue) fills the duct round the fuel channels from the round inlet
to the rectangular outlet. The fuel channels can't merge again (a merge
is a split upside down, which needs support), so the fuel circuit runs one
way, from one inlet to 64 outlets. That is exactly what an injector does.

Against a conventional drilled "spider" injector (four drilled radial arms
with sixteen holes, in the same DN80 duct, fed the same way), the coral
head mixes about 2.3x faster: measured from the inlet flange, the fuel/air
mixture is even to 5% after 42 cm instead of 95 cm. (The head itself is
27.6 cm long, and fuel and air stay apart all the way along it; from its
tips the mixture is even after 14 cm.) Every tip also gets the same flow to
within a fraction of a percent, against 4.5% for the drilled spider, and
the fuel side loses about a third of the spider's pressure. The price is on
the air side: the long core costs more air pressure than the spider's
arms. `compare()` runs the model below and prints the report against the
spider.

Flashback
---------
Nothing inside the head can burn: fuel and air run in separate channels
until the tips, so the first flammable mixture is downstream of the tip
face. The head hands the burner that mixture at 3.0 m/s, about 12 times
methane's laminar burning velocity at lambda 1.3 (about 0.25 m/s), which
keeps a flame in the core flow from travelling back. That margin is for the
core flow only. Turbulent and boundary-layer flashback depend on the burner
downstream (its flame holder, quench gaps or arrestor), which this example
doesn't model. A flame that did reach the tip face would sit on it as 64
small diffusion flames and overheat the head, so the burner has to keep it
off. The report prints the core-flow margin.

Interfaces
----------
    round end    EN 1092-1 DN80 PN16 plate flange (type 01): OD 200,
                 8 x 18 mm holes (M16) on a 160 mm PCD, 20 mm thick; the
                 bore (78 mm) matches DN80 Sch 40 pipe (77.9 mm)
    fuel port    G1/4 (ISO 228-1) on a side boss: printed as a 6.9 mm
                 teardrop whose crown stays 0.5 mm inside the 11.8 mm tap
                 drill, so drilling clears it; then tapped 12 mm deep. A
                 20 mm flat face takes a bonded seal (ISO 1179-1 style)
    outlet       a rectangular frame, 10 mm wide and 8 mm thick, with
                 8 x M5 tapped holes: printed at 3.7 mm, drilled to 4.2 mm
                 and tapped 10 mm deep; the face is printed 0.5 mm proud
                 and face-milled flat for a gasket
    All the values are rounded from the standards' tables: check the
    standard before cutting metal.

Printing
--------
Axis-up in AlSi10Mg, with no support anywhere. The DN80 flange sits on the
plate. The fuel boss is a hexagonal prism pointed above and below, so its
flanks lean at 50° and its keel stands on the flange. Its bore is a
teardrop with a 50° crown, small enough for the tap drill to take all of it. The side pipe is a pointed hexagon too, carried
on a web down to the bed. The trunk's foot is a 50° cone. The budding
splits are 2-way with pointed crotches, and every wall of the core leans
at most ~34° from the axis. The outlet frame sits on a 45° chamfer. No
pocket is sealed: every void is open to a port, so the powder drains.

Numbers and assumptions
-----------------------
    firing      40 kW of natural gas (taken as methane: LHV 50.0 MJ/kg,
                rho 0.668 kg/m^3, mu 1.10e-5 Pa s at 15 °C) at 1.3 times
                stoichiometric air (air/fuel 17.2 by mass), air rho 1.204
                kg/m^3, mu 1.81e-5 Pa s: 1.20 L/s fuel, 14.9 L/s air, about
                3 m/s in the duct
    mixing      plug flow carrying a passive scalar that spreads by eddy
                diffusion. The eddy viscosity is the log law's cross-section
                mean kappa u* R / 6 (kappa 0.41; Pope 2000, sec. 7.3), with
                u* = U sqrt(f / 8) from Churchill's friction factor; the
                turbulent Schmidt number is 0.7 (Tominaga & Stathopoulos
                2007). Each section is solved on a grid with no-flux walls
                (explicit finite differences) until the area-weighted
                coefficient of variation of the fuel fraction falls under
                5%: that distance is the mixing length.
                The spider's holes are fast jets: for free, they are credited
                with spreading as round jets (Pope 2000, Table 5.1: centreline
                decay B = 5.8, half-width growth 0.094 per unit length)
                until their excess velocity is gone, and that distance is
                added to their length. The coral tips run at the air's
                speed, so they get no jet credit. Neither gets credit for
                the turbulence its own wakes add. The spider is sized
                for the DN80 firing: 8 x 1 mm arms and 2.1 mm holes, twice
                the area of a DN50 spider's 1.5 mm holes.
    fuel flow   friction is Churchill (1977), with roughness 15 um as printed
                and 3 um drilled; fittings are Darby's 3-K (each printed split
                is a long-radius tee used as an elbow; the spider's arms meet
                the hub as stub-in tees). Hole discharge coefficient 0.61.
                In the spider's arms the static pressure regains (2 - beta)
                rho dV^2 / 2 at each hole, with beta = 1 (Bajura & Jones
                1976). The tree's leaf flows are iterated until every
                path loses the same pressure.
    air flow    Churchill friction on each section's hydraulic diameter,
                plus a Borda-Carnot loss where the core opens into the outlet
                duct. The spider costs a drag coefficient of 1.2 on its
                frontal area, with a blockage correction.
    geometry    walls 0.7 mm, skin 1.6 mm, a 11.8 mm trunk, 64 tips of
                2.95 mm bore; the core 276 mm long.

Run:
    python Examples/Advanced/example_coral_vent.py               # the head, with the report
    python Examples/Advanced/example_coral_vent.py --sections    # + a filmstrip of the sections
    python Examples/Advanced/example_coral_vent.py --render coral_injector.png [--quick] [--samples N]

Slice 0 cuts the head lengthwise, through the row of tips nearest the axis
(an 8 x 8 grid has no row on z = 0). Drag slice 1 (Slicing tab) up and down
the axis to watch the section turn from round to rectangular.

The parts are `CustomSDF`s, with no Taichi form. Each of fuel, body and air
is the library's section solid above the inlet zone, joined to the inlet
zone's own formula (WGSL and NumPy) below it. The flange and the frame are
formulas of their own.
"""

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "Basic"))   # example_coral_cores
import example_coral_cores as cc  # noqa: E402

from fluidform import (  # noqa: E402
    BuildVolume, Camera, CustomSDF, DiscSplittingSection, EvolvingSection,
    GeometryObject, Material, Scene, SectionStrip, SplittingSection,
    TransitionSection,
)

# ── Layout along the axis (mm) ───────────────────────────────────────────────
Y_BUD0 = 54.0           # the budding starts (the inlet zone, with the side port, sits in the trunk below)
Y_BUD1 = 181.0          # ... and ends; the glide to the rectangular grid starts
Y_MORPH1 = 256.0        # the glide ends; straight rectangular channels from here up
LENGTH = 276.0          # the outlet face (including FACE_STOCK)
BUD = (Y_BUD0 / LENGTH, Y_BUD1 / LENGTH)
MORPH = (Y_BUD1 / LENGTH, Y_MORPH1 / LENGTH)
WALL = 0.7
SKIN = 1.6
# ── The core's size: a DN80 duct ─────────────────────────────────────────────
DISC_R = 41.3           # the budding's disc (the round bore comes out at ~78 mm, DN80 Sch 40 pipe is 77.9 mm)
RECT_W = 74.0           # the rectangular grid's width
START_D = 11.8          # the trunk's diameter; six 2-way levels take it to 64 tips of START_D / 4

# ── Interfaces (rounded from the standards: check before cutting metal) ──────
# EN 1092-1 DN80 PN16 plate flange (type 01)
FL_OD = 200.0
FL_PCD = 160.0
FL_HOLE = 18.0          # for M16 bolts
FL_N = 8
FL_T = 20.0
# G1/4 (ISO 228-1) fuel port on the side boss
G14_TAP_DRILL = 11.8
STOCK_D = 1.0           # printed undersize on diameter, for the drill to clean up
# The bore is printed as a teardrop lying wholly inside the tap drill: its crown
# reaches BORE_APEX, half a millimetre inside the drill, so drilling clears it
# and leaves the seal face whole (BORE_R, its round part, is set below).
BORE_APEX = 0.5 * (G14_TAP_DRILL - STOCK_D)
THREAD_L = 12.0         # depth of the threaded bore
BOSS_R = 10.0           # half-width across the boss's flats (a 20 mm seal face)
BOSS_LEN = 16.0         # how far the boss stands out past the skin
# The outlet frame: M5 tapped holes
FRAME_W = 10.0          # beyond the skin
FRAME_T = 8.0
FRAME_N = 8
M5_TAP_DRILL = 4.2
TAP_R = 0.5 * (M5_TAP_DRILL - 0.5)      # printed at 3.7 mm
TAP_DEPTH = 10.0
FACE_STOCK = 0.5        # the frame face is printed this far proud, then face-milled

# The fuel pipe from the boss turns up into the trunk along a smooth arc.
# Every downward face is at least SIDE_DEG from horizontal (house limit 45°
# + 5°), so none of it needs support: the pipe's and the boss's sections are
# hexagons with a pointed roof and keel, and the bore a teardrop.
SIDE_DEG = 50.0
_SIN_A, _COS_A, _TAN_A = (f(math.radians(SIDE_DEG)) for f in (math.sin, math.cos, math.tan))
BORE_R = BORE_APEX * _COS_A     # the teardrop's round part: 6.9 mm, crown to 5.4 mm above the axis
PIPE_R = 3.2            # fuel pipe half-width (its points reach PIPE_R / cos 50° = 5.0 mm, inside the 5.9 mm trunk
                        # and under the 5.4 mm shoulder at the bottom of the thread)
BEND_R = 9.0            # radius of the turn, on the pipe's axis
COLLAR_R = 5.5          # the pipe's wall flares to this where it meets the skin
RIB_W = 2.0 * WALL      # the web under the pipe, down to the bed
# The web starts where the bend's outer keel turns past 45° from the vertical: below
# that the keel faces down, so the web carries it (it reaches 2-3 mm past the axis).
X_WEB = BEND_R - (BEND_R + (PIPE_R + WALL) / _COS_A) * math.sqrt(0.5) - 0.5
PORT_Y = FL_T + BOSS_R / _COS_A - 0.5   # the port's axis: the boss's keel sits 0.5 mm into the flange's top
ZONE_TOP = max(PORT_Y + BEND_R + 4.0, PORT_Y + BOSS_R / _COS_A + 1.0)   # below this the inlet zone's formula takes over
SEAM = 1.0              # the two overlap this far each side of ZONE_TOP, where both are the plain trunk

# ── Materials ────────────────────────────────────────────────────────────────
FUEL = dict(color=(0.95, 0.55, 0.08), ior=1.33)
AIR = dict(color=(0.10, 0.30, 0.90), ior=1.33)


def _alloy() -> Material:
    return Material(color=(0.74, 0.75, 0.78), alpha=1.0, metallic=1.0, roughness=0.35, ior=1.45)


def vent_section(radius=DISC_R, rect_width=RECT_W, levels=6, bud=BUD, morph=MORPH,
                 start_diameter=START_D) -> TransitionSection:
    """Budding in a disc of `radius`, then the channels move to the sites of
    a rectangular grid `rect_width` mm across."""
    disc = DiscSplittingSection(levels=levels, radius=radius, start_diameter=start_diameter,
                                s_start=bud[0], s_end=bud[1])
    rect = SplittingSection(levels=levels, start_diameter=start_diameter, width=rect_width)
    return TransitionSection(disc, rect, morph_start=morph[0], morph_end=morph[1])


def _f(v):
    """A WGSL f32 literal."""
    return f"({float(v)!r})"


def _backend():
    """'wgsl' when a GPU adapter is there, else 'numpy'."""
    try:
        from fluidform.ir import wgsl_run
        return "wgsl" if wgsl_run.available() else "numpy"
    except Exception:
        return "numpy"


# The inlet zone's formula, in WGSL; the NumPy twin is VentPart._lower_numpy.
_MANIFOLD_WGSL = """
// A hexagon: vertical sides, then flanks at SIDE_DEG up to a point above and below.
fn PFX_hex(u: f32, v: f32, r: f32) -> f32 {
    let au = abs(u);
    return max(au - r, au * PFX_SIN + abs(v) * PFX_COS - r);
}
// A teardrop: a circle with a crown whose flanks lean at SIDE_DEG.
fn PFX_tear(u: f32, v: f32, r: f32) -> f32 {
    let crown = max(abs(u) * PFX_SIN + v * PFX_COS - r, r * PFX_COS - v);
    return min(length(vec2<f32>(u, v)) - r, crown);
}
// The pipe grown by `grow` (0 fuel, the wall's outer face), its trunk's cone foot at `apex`.
fn PFX_manifold(q: vec3<f32>, grow: f32, apex: f32) -> f32 {
    let rho = length(q.xz);
    let cone = (apex + rho * PFX_TAN - q.y) * PFX_COS;
    let d = max(rho - PFX_TRUNK_R - grow, cone);
    var r = PFX_PIPE_R + grow;
    if (grow > 0.0) {
        r = min(PFX_COLLAR_R, r + 0.5 * max(q.x - PFX_X_RAMP, 0.0));
    }
    let run = max(PFX_hex(q.z, q.y - PFX_Y_M, r), max(PFX_BEND_R - 0.5 - q.x, q.x - PFX_X_END));
    let cx = q.x - PFX_BEND_R;
    let cy = q.y - PFX_Y_C;
    let arc = max(PFX_hex(q.z, PFX_BEND_R - sqrt(cx * cx + cy * cy), r), max(cx, cy));
    let stub = max(PFX_hex(q.z, q.x, r), max(-cy - 0.5, cy - 2.5));
    return min(d, 0.85 * min(run, min(arc, stub)));
}
// The threaded bore, from THREAD_L inside the boss's face out to the face.
fn PFX_bore(q: vec3<f32>) -> f32 {
    return max(PFX_tear(q.z, q.y - PFX_Y_M, PFX_BORE_R), max(PFX_X_BORE - q.x, q.x - PFX_X_END));
}
// The boss: a pointed hexagonal prism along x, outside the duct (env > 0), out to the face.
fn PFX_boss(q: vec3<f32>, env: f32) -> f32 {
    return max(max(PFX_hex(q.z, q.y - PFX_Y_M, PFX_BOSS_R), -env), max(10.0 - q.x, q.x - PFX_X_END));
}
// The web under the pipe, from the bed up to its axis line (under the bend:
// outside the bend's circle), less the flange's footprint outside the skin.
fn PFX_web(q: vec3<f32>) -> f32 {
    var top = q.y - PFX_Y_M;
    if (q.x < PFX_BEND_R) {
        top = max(q.y - PFX_Y_C, PFX_BEND_R - length(vec2<f32>(q.x - PFX_BEND_R, q.y - PFX_Y_C)));
    }
    let cut = max(PFX_SKIN_R - 0.5 - q.x, q.y - PFX_FLANGE_T);
    return max(max(max(abs(q.z) - 0.5 * PFX_RIB_W, top), max(-1.0 - q.y, max(PFX_X_WEB - q.x, q.x - PFX_X_END))), -cut);
}
"""


class VentPart(CustomSDF):
    """One of the head's three parts (kind 0 fuel, 1 body: wall, skin and
    boss, 2 air) with the fuel inlet built in.

    Above `ZONE_TOP` it is the plain `EvolvingSection` part. Below, where
    the section is one straight channel of radius `trunk_r` and the
    envelope a circle, the geometry is analytic: a G1/4 bore in a boss on the
    +x side at `PORT_Y` feeds a pipe that crosses the air annulus, turns up
    along an arc of radius `BEND_R` and ends in the trunk, whose foot is a
    cone. The pipe's and the boss's sections are hexagons, pointed above
    and below (`SIDE_DEG`), and the bore is a teardrop, so no face looks
    down at less than that angle. The cone does the same where the round trunk
    takes over. The wall is the fuel shape grown by `wall`, with a web
    under the pipe down to the bed. The air is whatever else is inside the
    skin, so the bottom face is air only and the pipe crosses the air
    annulus sealed in its wall. Fuel, body and air partition space exactly
    as the section's parts do.

    In the IR it is the section solid cut off below `ZONE_TOP`, unioned
    with the inlet zone's formula (a `Custom` node) cut off above it.
    The two overlap by `SEAM` each side, where both are the same straight
    trunk, so no seam shows at the cut.
    """

    LOWER_LIPSCHITZ = 1.0       # the inlet zone's formula (min/max of 1-Lipschitz terms, the pipe terms scaled 0.85)

    def __init__(self, base: EvolvingSection, kind: int, wall: float, skin: float, trunk_r: float, r_env: float,
                 **kwargs):
        super().__init__(center=tuple(float(c) for c in base.center), **kwargs)
        self.base = base
        self.kind = kind
        self.wall = wall
        self.skin = skin
        self.trunk_r = trunk_r
        self.r_env = r_env                                      # the round envelope below ZONE_TOP
        self.y_m = PORT_Y                                       # pipe axis height
        self.y_c = PORT_Y + BEND_R                              # where the bend ends and the pipe runs up
        # The trunk's cone foot: the outer cone is as wide as the grown pipe where the bend ends.
        self.y_co = self.y_c - (PIPE_R + wall) * _TAN_A
        self.skin_r = r_env + self.skin
        self.x_end = self.skin_r + BOSS_LEN                     # the boss's face
        self.x_bore = self.x_end - THREAD_L                     # the bottom of the threaded bore
        self.x_ramp = self.skin_r - 0.5                         # where the wall starts to flare (at ~27°)
        self.bounds_min = base.bounds_min
        self.bounds_max = (max(base.bounds_max[0], self.x_end + 1.0), base.bounds_max[1], base.bounds_max[2])

    def sdf_bounds(self):
        return self.bounds_min, self.bounds_max

    # ── NumPy ──────────────────────────────────────────────────────────────

    @staticmethod
    def _hex(u, v, r):
        au = np.abs(u)
        return np.maximum(au - r, au * _SIN_A + np.abs(v) * _COS_A - r)

    @staticmethod
    def _tear(u, v, r):
        crown = np.maximum(np.abs(u) * _SIN_A + v * _COS_A - r, r * _COS_A - v)
        return np.minimum(np.hypot(u, v) - r, crown)

    def _manifold(self, x, y, z, grow):
        rho = np.hypot(x, z)
        apex = self.y_co + (self.wall / _COS_A if grow == 0.0 else 0.0)
        cone = (apex + rho * _TAN_A - y) * _COS_A
        d = np.maximum(rho - self.trunk_r - grow, cone)
        r = PIPE_R + grow
        if grow > 0.0:
            r = np.minimum(COLLAR_R, r + 0.5 * np.maximum(x - self.x_ramp, 0.0))
        run = np.maximum(self._hex(z, y - self.y_m, r), np.maximum(BEND_R - 0.5 - x, x - self.x_end))
        cx, cy = x - BEND_R, y - self.y_c
        arc = np.maximum(self._hex(z, BEND_R - np.sqrt(cx * cx + cy * cy), r), np.maximum(cx, cy))
        stub = np.maximum(self._hex(z, x, r), np.maximum(-cy - 0.5, cy - 2.5))
        return np.minimum(d, 0.85 * np.minimum(run, np.minimum(arc, stub)))

    def _bore(self, x, y, z):
        return np.maximum(self._tear(z, y - self.y_m, BORE_R), np.maximum(self.x_bore - x, x - self.x_end))

    def _boss(self, x, y, z, env):
        return np.maximum(np.maximum(self._hex(z, y - self.y_m, BOSS_R), -env), np.maximum(10.0 - x, x - self.x_end))

    def _web(self, x, y, z):
        top = np.where(x < BEND_R, np.maximum(y - self.y_c, BEND_R - np.hypot(x - BEND_R, y - self.y_c)), y - self.y_m)
        cut = np.maximum(self.skin_r - 0.5 - x, y - FL_T)
        return np.maximum(np.maximum(np.maximum(np.abs(z) - 0.5 * RIB_W, top),
                                     np.maximum(-1.0 - y, np.maximum(X_WEB - x, x - self.x_end))), -cut)

    def _lower_numpy(self, p, k=()):
        """The inlet zone (y < ZONE_TOP), in the local frame."""
        x, y, z = p[:, 0], p[:, 1], p[:, 2]
        env = np.hypot(x, z) - self.r_env
        hot = np.minimum(self._manifold(x, y, z, 0.0), self._bore(x, y, z))
        if self.kind == 0:
            d = hot
        else:
            out = np.minimum(np.minimum(self._manifold(x, y, z, self.wall), self._web(x, y, z)),
                             self._boss(x, y, z, env))
            if self.kind == 1:
                d = np.maximum(np.minimum(out, np.maximum(env - self.skin, -env)), -hot)
            else:
                d = np.maximum(env, -out)
        return np.maximum(np.maximum(d, -y), y - (ZONE_TOP + SEAM))

    # ── WGSL ───────────────────────────────────────────────────────────────

    def _lower_wgsl(self):
        consts = dict(SIN=_SIN_A, COS=_COS_A, TAN=_TAN_A, TRUNK_R=self.trunk_r, PIPE_R=PIPE_R, COLLAR_R=COLLAR_R,
                      X_RAMP=self.x_ramp, Y_M=self.y_m, Y_C=self.y_c, BEND_R=BEND_R, X_END=self.x_end,
                      X_BORE=self.x_bore, BORE_R=BORE_R, BOSS_R=BOSS_R, SKIN_R=self.skin_r, FLANGE_T=FL_T,
                      RIB_W=RIB_W, X_WEB=X_WEB)
        helpers = "".join(f"const PFX_{k}: f32 = {float(v)!r};\n" for k, v in consts.items()) + _MANIFOLD_WGSL
        F = _f
        if self.kind == 0:
            d = "hot"
        else:
            out = f"min(min(PFX_manifold(p, {F(self.wall)}, {F(self.y_co)}), PFX_web(p)), PFX_boss(p, env))"
            d = (f"max(min({out}, max(env - {F(self.skin)}, -env)), -hot)" if self.kind == 1
                 else f"max(env, -({out}))")
        body = f"""
    let env = length(p.xz) - {F(self.r_env)};
    let hot = min(PFX_manifold(p, 0.0, {F(self.y_co + self.wall / _COS_A)}), PFX_bore(p));
    let d = {d};
    return max(max(d, -p.y), p.y - {F(ZONE_TOP + SEAM)});"""
        return body, helpers

    # ── The IR ─────────────────────────────────────────────────────────────

    def custom_ir(self):
        from fluidform.ir import nodes as n
        from fluidform.ir.sections import spec_for
        lo, hi = self.bounds_min, self.bounds_max
        upper = n.Intersect(n.SectionSolid(spec_for(self.base)),
                            n.Custom(f"return {_f(ZONE_TOP - SEAM)} - p.y;", lambda p, k: (ZONE_TOP - SEAM) - p[:, 1],
                                     exact=True, lipschitz=1.0))
        body, helpers = self._lower_wgsl()
        lower = n.Custom(body, self._lower_numpy, (), helpers,
                         ((lo[0], -0.5, lo[2]), (hi[0], ZONE_TOP + SEAM + 0.5, hi[2])), self.LOWER_LIPSCHITZ)
        return n.Union(upper, lower)


class RoundFlange(CustomSDF):
    """The EN 1092-1 DN80 PN16 plate flange at the round end: a disc of
    `FL_OD` from the skin out, `FL_T` thick on the bed, with `FL_N` bolt
    holes on the `FL_PCD` circle (between the axes, clear of the fuel
    boss on +x)."""

    EXACT = False
    LIPSCHITZ = 1.0

    def __init__(self, section: TransitionSection, **kwargs):
        super().__init__(**kwargs)
        self.section = section
        self.r_in = section.R_disc + SKIN - 0.5                 # overlaps the skin by half a mm (no seam)
        self.holes = flange_holes(section, top=False)
        R = 0.5 * FL_OD + 0.5
        self.bounds_min = (-R, -0.5, -R)
        self.bounds_max = (R, FL_T + 0.5, R)
        F = _f
        holes = "".join(f"\n    d = max(d, {F(0.5 * FL_HOLE)} - length(p.xz - vec2<f32>({F(hx)}, {F(hz)})));"
                        for hx, hz in self.holes)
        self.WGSL = f"""
    let r = length(p.xz);
    var d = max(max(r - {F(0.5 * FL_OD)}, {F(self.r_in)} - r), abs(p.y - {F(0.5 * FL_T)}) - {F(0.5 * FL_T)});{holes}
    return d;"""

    def sdf_bounds(self):
        return self.bounds_min, self.bounds_max

    def sdf_numpy(self, p, k):
        x, y, z = p[:, 0], p[:, 1], p[:, 2]
        r = np.hypot(x, z)
        d = np.maximum(np.maximum(r - 0.5 * FL_OD, self.r_in - r), np.abs(y - 0.5 * FL_T) - 0.5 * FL_T)
        for hx, hz in self.holes:
            d = np.maximum(d, 0.5 * FL_HOLE - np.hypot(x - hx, z - hz))
        return d


class TopFrame(CustomSDF):
    """The bolted frame round the rectangular outlet: the band of the outlet
    section's envelope from the skin out to `FRAME_W` beyond it, `FRAME_T`
    thick, standing on a 45° chamfer down to the skin, with `FRAME_N`
    blind tapped holes from the face."""

    EXACT = False
    LIPSCHITZ = 1.0

    def __init__(self, section: TransitionSection, length: float = LENGTH, **kwargs):
        super().__init__(**kwargs)
        self.section = section
        self.length = float(length)
        self.y0 = self.length - FRAME_T - FRAME_W              # where the chamfer leaves the skin
        self.delta = float(section._delta_np[-1])
        self.holes = flange_holes(section, top=True)
        s = section
        R = math.hypot(s.hx, s.hz) + self.delta + SKIN + FRAME_W + 1.0
        self.bounds_min = (-R, self.y0 - 0.5, -R)
        self.bounds_max = (R, self.length + 0.5, R)
        F = _f
        holes = "".join(f"\n    d = max(d, min({F(TAP_R)} - length(p.xz - vec2<f32>({F(hx)}, {F(hz)})), "
                        f"p.y - {F(self.length - TAP_DEPTH)}));" for hx, hz in self.holes)
        self.WGSL = f"""
    let qe = abs(p.xz) - vec2<f32>({F(s.hx - s.corner)}, {F(s.hz - s.corner)});
    let env = length(max(qe, vec2<f32>(0.0))) + min(max(qe.x, qe.y), 0.0) - {F(s.corner)} - {F(self.delta)};
    let outer = max(env - {F(SKIN + FRAME_W)}, (env - {F(SKIN)} - (p.y - {F(self.y0)})) * 0.70710678);
    var d = max(max(outer, {F(SKIN - 0.5)} - env), max({F(self.y0)} - p.y, p.y - {F(self.length)}));{holes}
    return d;"""

    def sdf_bounds(self):
        return self.bounds_min, self.bounds_max

    def env_numpy(self, x, z):
        s = self.section
        qx, qz = np.abs(x) - (s.hx - s.corner), np.abs(z) - (s.hz - s.corner)
        return np.hypot(np.maximum(qx, 0.0), np.maximum(qz, 0.0)) + np.minimum(np.maximum(qx, qz), 0.0) \
            - s.corner - self.delta

    def sdf_numpy(self, p, k):
        x, y, z = p[:, 0], p[:, 1], p[:, 2]
        env = self.env_numpy(x, z)
        outer = np.maximum(env - (SKIN + FRAME_W), (env - SKIN - (y - self.y0)) * 0.70710678)
        d = np.maximum(np.maximum(outer, SKIN - 0.5 - env), np.maximum(self.y0 - y, y - self.length))
        for hx, hz in self.holes:
            d = np.maximum(d, np.minimum(TAP_R - np.hypot(x - hx, z - hz), y - (self.length - TAP_DEPTH)))
        return d


def flange_holes(section: TransitionSection, top: bool):
    """Bolt positions. Round end: `FL_N` on the `FL_PCD` circle, between the
    axes. Rectangular end: `FRAME_N` on the frame's centre line, four at the
    rounded corners and four at the middles of the sides."""
    if not top:
        r = 0.5 * FL_PCD
        return [(r * math.cos(a), r * math.sin(a)) for a in np.linspace(0.0, 2 * math.pi, FL_N, endpoint=False) + math.pi / FL_N]
    mid = SKIN + 0.5 * FRAME_W
    delta = float(section._delta_np[-1])
    rc = section.corner + delta
    cx, cz = section.hx - section.corner, section.hz - section.corner
    r = rc + mid
    c45 = math.cos(math.pi / 4)
    corners = [(sx * (cx + r * c45), sz * (cz + r * c45)) for sx in (1, -1) for sz in (1, -1)]
    sides = [(section.hx + delta + mid, 0.0), (-(section.hx + delta + mid), 0.0),
             (0.0, section.hz + delta + mid), (0.0, -(section.hz + delta + mid))]
    return corners + sides


def build_vent_objects(sections=False, report=True, length=LENGTH, wall=WALL, skin=SKIN, **params):
    """Fuel, body (wall, skin and boss), air, the round flange and the outlet
    frame (and, with `sections`, a filmstrip of the section turning from
    round to rectangular). Keyword arguments go to `vent_section`."""
    sec = vent_section(**params)
    base, band = cc.core_parts(sec, length, wall, skin, False, 0.0)
    parts = []
    names = ("Fuel", "Body", "Air")
    mats = (cc._glass(**FUEL), _alloy(), cc._glass(**AIR))
    for kind, b in enumerate(base):
        o = VentPart(b, kind, wall, skin, sec.disc.r0, sec.R_disc, name=names[kind])
        o.material = mats[kind]
        if hasattr(b, "printed"):
            o.printed = b.printed
        o.info["core"] = "Coral injector"
        parts.append(o)
    flange = RoundFlange(sec, name="DN80 flange", info={"role": "EN 1092-1 DN80 PN16 flange"})
    frame = TopFrame(sec, length, name="Outlet frame", info={"role": "Bolted outlet frame, 8 x M5"})
    flange.material, frame.material = _alloy(), _alloy()
    objs = parts + [flange, frame]
    if sections:
        strip = SectionStrip(sec, count=6, s_first=0.0, s_last=1.0, thickness=1.2, scale=0.4, band=band,
                             skin=skin, center=(0.0, 0.6, 140.0), name="Sections")
        strip.material = _alloy()
        objs.append(strip)
    if report:
        rows = cc.section_report(sec, band, length, resolution=cc.REPORT_RESOLUTION)
        cc.print_report("Coral injector: the section from round to rectangular", rows, length)
        worst_lean = max(r["lean"] for r in rows)
        blocked, at = manifold_blockage(parts[2], sec.R_disc)
        print(f"  length {length:g} mm, steepest wall {worst_lean:.0f}° from the axis (limit 40°: 45° + 5°); "
              f"G1/4 fuel port on the +x side at y = {PORT_Y:.1f} mm, turning up on a {BEND_R:g} mm radius; "
              f"its pipe, wall and web take at most {blocked * 100:.1f}% of the round inlet's area (at y = {at:.0f} mm)")
        gap = min(sec.min_gap_py(s) for s in np.linspace(sec.morph_start, 1.0, 101))
        print(f"  {sec.leaf_count} channels move up to {sec.max_move:.1f} mm each, never closer than "
              f"{gap:.2f} mm wall to wall on the way; "
              f"round bore {2 * sec.R_disc:.1f} mm, rectangular outlet "
              f"{2 * (sec.hx + sec._inflation(1.0)):.0f} x {2 * (sec.hz + sec._inflation(1.0)):.0f} mm")
        print_report(compare(sec, cold=parts[2]))
    return objs, sec


def manifold_blockage(cold: GeometryObject, radius: float, h: float = 0.4, steps: int = 40):
    """The share of the round inlet's area (a disc of `radius`) that is not
    air, at its worst height below `ZONE_TOP`: the fuel pipe, its wall
    and the web under it. Returns (share, height)."""
    n = int(2.0 * radius / h)
    xs = (np.arange(n) + 0.5) * h - radius
    X, Z = np.meshgrid(xs, xs, indexing="ij")
    disc = X * X + Z * Z < radius * radius
    total = math.pi * radius * radius / (h * h)
    ys = np.linspace(0.3, ZONE_TOP, steps)
    m = int(disc.sum())
    P = np.column_stack([np.tile(X[disc], steps), np.repeat(ys, m), np.tile(Z[disc], steps)])
    free = (np.asarray(cold.evaluate(P, backend=_backend())) < 0.0).reshape(steps, m).sum(axis=1)
    share = 1.0 - free / total
    i = int(np.argmax(share))
    return float(share[i]), float(ys[i])


# ═════════════════════════════════════════════════════════════════════════════
# The reduced-order model: the coral head against a drilled spider injector
# ═════════════════════════════════════════════════════════════════════════════

POWER = 40e3            # W (about 3 m/s of air in the DN80 bore)
LHV = 50.0e6            # J/kg, methane
AFR = 17.2              # stoichiometric air/fuel, by mass
LAMBDA = 1.3            # excess-air ratio
RHO_F, MU_F = 0.668, 1.10e-5        # methane, 15 °C
RHO_A, MU_A = 1.204, 1.81e-5        # air, 20 °C
ROUGH_PRINTED = 15e-3   # mm
ROUGH_DRILLED = 3e-3    # mm
KAPPA = 0.41
SC_T = 0.7
JET_B = 5.8             # round jet centreline decay (Pope 2000)
JET_S = 0.094           # round jet half-width spreading rate (Pope 2000)
CD_HOLE = 0.61
S_L_MIX = 0.25          # m/s, methane-air laminar burning velocity at lambda 1.3 (about; 1 atm, 15-25 C)
TARGET_COV = 0.05       # "fully mixed": area-weighted CoV of the fuel fraction under 5%

# Darby 3-K fittings (K1, Ki, Kd); K = K1/Re + Ki (1 + Kd / D_in^0.3)
K_BEND_90 = (800.0, 0.056, 3.9)     # long-radius elbow, 90°
K_TEE_LR = (800.0, 0.14, 4.0)       # long-radius tee used as an elbow: a printed split, per branch
K_MITRE = (1000.0, 0.27, 4.0)       # mitred 90°: a drilled corner
K_STUB_BRANCH = (1000.0, 0.34, 4.0)  # stub-in tee through the branch
K_STUB_RUN = (100.0, 0.0, 0.0)       # stub-in tee straight through

# The spider: four drilled arms of 8 x 1 mm tube from a hub on the axis; four
# holes per arm, facing downstream, at the radii of equal-area rings. Fed
# from the side wall through one of the arms (as the coral head is).
SPIDER_ARMS = 4
SPIDER_HOLES = 4
SPIDER_BORE = 6.0       # mm (8 x 1 tube)
SPIDER_OD = 8.0
SPIDER_HOLE_D = 2.1     # twice the DN50 spider's 1.5 mm holes in area, for twice the fuel
SPIDER_HUB_R = 6.0


def flows():
    """(fuel L/s, air L/s) at the design point."""
    mf = POWER / LHV
    return mf / RHO_F * 1e3, mf * AFR * LAMBDA / RHO_A * 1e3


def churchill(re, rel_rough):
    """Darcy friction factor, all regimes (Churchill 1977)."""
    re = np.maximum(np.asarray(re, float), 1e-6)
    a = (2.457 * np.log(1.0 / ((7.0 / re) ** 0.9 + 0.27 * rel_rough))) ** 16
    b = (37530.0 / re) ** 16
    return 8.0 * ((8.0 / re) ** 12 + (a + b) ** -1.5) ** (1.0 / 12.0)


def darby(k, re, d_mm):
    k1, ki, kd = k
    return k1 / max(re, 1e-6) + ki * (1.0 + kd / (d_mm / 25.4) ** 0.3)


def hex_area(r):
    """Area of the pointed hexagon of half-width r (mm^2)."""
    return 2.0 * r * r * (2.0 - _SIN_A) / _COS_A


def hex_perimeter(r):
    side = r * (1.0 - _SIN_A) / _COS_A          # half the vertical side
    flank = math.hypot(r, r / _COS_A - side)
    return 4.0 * side + 4.0 * flank


def _dp_pipe(q, d_mm, l_mm, rho, mu, rough):
    """Friction loss (Pa) of flow q (m^3/s) along l mm of a d mm bore."""
    a = math.pi * (0.5e-3 * d_mm) ** 2
    v = q / a
    re = rho * v * d_mm * 1e-3 / mu
    return float(churchill(re, rough / d_mm) * l_mm / d_mm * 0.5 * rho * v * v)


def tree_hydraulics(sec: TransitionSection, q_fuel=None, length=LENGTH, stations=500, iters=40):
    """The coral head's fuel side: the bore, the side pipe and its bend, the
    trunk, and the tree of channels to the 64 tips. Leaf flows are iterated
    until every path from the port to a tip loses the same pressure.
    Returns dict(q: (64,) m^3/s per tip, dp: Pa port to tip, parts: Pa by part)."""
    q_tot = (flows()[0] if q_fuel is None else q_fuel) * 1e-3
    rho, mu, ks = RHO_F, MU_F, ROUGH_PRINTED
    # The inlet: threaded bore, contraction into the hex pipe, the run, the bend, expansion into the trunk.
    a_bore = math.pi * (0.5 * G14_TAP_DRILL) ** 2              # as drilled
    a_pipe, dh_pipe = hex_area(PIPE_R), 4.0 * hex_area(PIPE_R) / hex_perimeter(PIPE_R)
    a_trunk = math.pi * sec.disc.r0 ** 2
    v_pipe = q_tot / (a_pipe * 1e-6)
    re_pipe = rho * v_pipe * dh_pipe * 1e-3 / mu
    dyn = 0.5 * rho * v_pipe ** 2
    run_l = (sec.R_disc + SKIN + BOSS_LEN - THREAD_L) - BEND_R
    parts = {
        "inlet contraction": 0.42 * (1.0 - a_pipe / a_bore) * dyn,
        "side pipe": float(churchill(re_pipe, ks / dh_pipe)) * (run_l + 0.5 * math.pi * BEND_R) / dh_pipe * dyn,
        "bend": darby(K_BEND_90, re_pipe, dh_pipe) * dyn,
        "expansion into the trunk": (1.0 - a_pipe / a_trunk) ** 2 * dyn,
    }
    # The tree, from the end of the bend to the outlet face.
    s0 = (PORT_Y + BEND_R) / length
    ss = np.linspace(s0, 1.0, stations)
    C = np.array([sec.centers_py(float(s)) for s in ss])              # (stations, 64, 2)
    n = C.shape[1]
    dy = np.diff(ss) * length
    dc = np.linalg.norm(np.diff(C, axis=0), axis=-1)                   # (stations-1, 64)
    dl = np.sqrt(dy[:, None] ** 2 + dc ** 2)
    mids = 0.5 * (C[1:] + C[:-1])
    D = np.array([2.0 * sec.radius_py(0.5 * (a + b)) for a, b in zip(ss[:-1], ss[1:])])
    groups = []
    for k in range(len(dy)):
        _, g = np.unique(np.round(mids[k], 3), axis=0, return_inverse=True)
        groups.append(g.ravel())
    levels = int(round(math.log2(n)))
    q = np.full(n, q_tot / n)
    for _ in range(iters):
        dp = np.zeros(n)
        for k in range(len(dy)):
            g = groups[k]
            qg = np.bincount(g, weights=q)[g]                          # each leaf's channel flow
            a = math.pi * (0.5e-3 * D[k]) ** 2
            v = qg / a
            re = rho * v * D[k] * 1e-3 / mu
            dp += churchill(re, ks / D[k]) * dl[k] / D[k] * 0.5 * rho * v * v
        # The splits: each a long-radius tee used as an elbow, on the branch's flow, and the exit at the tip.
        for lev in range(1, levels + 1):
            qb = q * 2 ** (levels - lev)                              # (symmetric tree: the branch's share)
            db = 2.0 * sec.disc.r0 * 2.0 ** (-lev / 3.0)
            vb = qb / (math.pi * (0.5e-3 * db) ** 2)
            dp += np.array([darby(K_TEE_LR, rho * v * db * 1e-3 / mu, db) for v in vb]) * 0.5 * rho * vb * vb
        vt = q / (math.pi * (0.5e-3 * D[-1]) ** 2)
        dp += 0.5 * rho * vt * vt                                      # exit loss
        q *= (dp.mean() / dp) ** 0.5
        q *= q_tot / q.sum()
    parts["tree, splits and exit"] = float(dp.mean())
    return dict(q=q, dp=float(sum(parts.values())), parts=parts, tips=C[-1], tip_d=float(D[-1]),
                path_spread=float(dl.sum(axis=0).max() / dl.sum(axis=0).min() - 1.0))


def spider_hydraulics(r_duct, q_fuel=None):
    """The drilled spider's fuel side: feed arm from the wall to the hub,
    three arms out from it, four holes on each. Static regain at each hole
    (Bajura & Jones), Darby tees at the hub, orifice holes. Returns
    dict(q: (16,), xz: (16, 2) hole positions, dp: Pa supply to duct)."""
    q_tot = (flows()[0] if q_fuel is None else q_fuel) * 1e-3
    rho, mu = RHO_F, MU_F
    A = math.pi * (0.5e-3 * SPIDER_BORE) ** 2
    a_h = math.pi * (0.5e-3 * SPIDER_HOLE_D) ** 2
    radii = r_duct * np.sqrt((np.arange(SPIDER_HOLES) + 0.5) / SPIDER_HOLES)
    r_tip = r_duct - 0.5
    kr = 1.0                                    # (2 - beta), beta = 1

    def fric(qq, l_mm):
        return _dp_pipe(abs(qq), SPIDER_BORE, l_mm, rho, mu, ROUGH_DRILLED)

    def hole(p):
        return CD_HOLE * a_h * math.sqrt(2.0 * max(p, 0.0) / rho)

    def arm_out(p_tip):
        """An outgoing arm, marched from its closed tip back to the hub: (Q, p_root, hole flows outward-first)."""
        Q, p, r_prev, qs = 0.0, p_tip, r_tip, []
        for r in radii[::-1]:
            p += fric(Q, r_prev - r)
            qh = hole(p)
            v_after, v_before = Q / A, (Q + qh) / A
            p -= kr * 0.5 * rho * (v_before ** 2 - v_after ** 2)       # upstream of the hole the static is lower
            Q += qh
            qs.append(qh)
            r_prev = r
        p += fric(Q, r_prev - SPIDER_HUB_R)
        return Q, p, qs[::-1]

    def arm_at_hub(p_hub, k):
        """Solve an outgoing arm whose root, after the hub tee loss k, is at p_hub."""
        lo, hi = 0.0, p_hub
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            Q, p_root, qs = arm_out(mid)
            v = Q / A
            loss = darby(k, rho * v * SPIDER_BORE * 1e-3 / mu, SPIDER_BORE) * 0.5 * rho * v * v
            if p_root + loss > p_hub:
                hi = mid
            else:
                lo = mid
        return arm_out(0.5 * (lo + hi))

    def total(p_hub):
        arms = [arm_at_hub(p_hub, k) for k in (K_STUB_BRANCH, K_STUB_RUN, K_STUB_BRANCH)]
        Q = sum(a[0] for a in arms)
        # The feed arm, from the hub out to the wall (upstream), its holes discharging on the way in.
        p, r_prev, qs = p_hub, SPIDER_HUB_R, []
        for r in radii:
            p += fric(Q, r - r_prev)
            qh = hole(p)
            v_after, v_before = Q / A, (Q + qh) / A
            p -= kr * 0.5 * rho * (v_before ** 2 - v_after ** 2)
            Q += qh
            qs.append(qh)
            r_prev = r
        p += fric(Q, r_duct - r_prev)
        v = Q / A
        p += darby(K_MITRE, rho * v * SPIDER_BORE * 1e-3 / mu, SPIDER_BORE) * 0.5 * rho * v * v
        return Q, p, [qs] + [a[2] for a in arms]

    lo, hi = 1.0, 1e6
    for _ in range(80):
        mid = math.sqrt(lo * hi)
        if total(mid)[0] > q_tot:
            hi = mid
        else:
            lo = mid
    Q, p_supply, arm_q = total(math.sqrt(lo * hi))
    q, xz = [], []
    for i, qs in enumerate(arm_q):          # arm 0 (the feed) on +x, then +z, -x, -z
        ang = 0.5 * math.pi * i
        for r, qh in zip(radii, qs):
            q.append(qh)
            xz.append((r * math.cos(ang), r * math.sin(ang)))
    return dict(q=np.array(q), xz=np.array(xz), dp=float(p_supply))


def eddy_diffusivity(u, dh_mm):
    """Turbulent diffusivity (mm^2/s) of the fuel fraction in a duct of
    hydraulic diameter dh at mean speed u (m/s): the log law's cross-section
    mean eddy viscosity kappa u* R / 6 over Sc_t."""
    re = RHO_A * u * dh_mm * 1e-3 / MU_A
    u_star = u * math.sqrt(float(churchill(re, ROUGH_DRILLED / dh_mm)) / 8.0)
    return KAPPA * u_star * 1e3 * (0.5 * dh_mm) / 6.0 / SC_T


def mixing_length(inside, h, sources, u, dh_mm, max_len=3000.0):
    """Distance downstream (mm) at which the area-weighted CoV of the fuel
    fraction falls under TARGET_COV. `inside` is the duct's section on a grid
    of pitch h (mm, axis 0 = x, axis 1 = z, origin at the grid's centre);
    `sources` rows are (x, z, q, d_tip, u_jet) per injection point.
    Returns (L, x_jet, curve of (distance, CoV))."""
    D = eddy_diffusivity(u, dh_mm)
    n0, n1 = inside.shape
    xs = (np.arange(n0) - 0.5 * (n0 - 1)) * h
    zs = (np.arange(n1) - 0.5 * (n1 - 1)) * h
    X, Z = np.meshgrid(xs, zs, indexing="ij")
    c = np.zeros_like(X)
    x_jets = []
    for x, z, q, d_tip, u_jet in sources:
        x_jet = JET_B * d_tip * max(u_jet / u - 1.0, 0.0)              # until the jet's excess speed is spent
        sigma = max(0.5 * d_tip / math.sqrt(2.0), JET_S * x_jet / 1.177, 0.6 * h)
        c += q * np.exp(-((X - x) ** 2 + (Z - z) ** 2) / (2.0 * sigma ** 2))
        x_jets.append(x_jet)
    x_jet = float(np.average(x_jets, weights=[s[2] for s in sources]))
    m = inside.astype(float)
    c *= m
    # no-flux walls: only links between two inside cells carry flux
    lx = m[1:, :] * m[:-1, :]
    lz = m[:, 1:] * m[:, :-1]
    dx_step = 0.2 * h * h * u * 1e3 / D            # mm of travel per explicit step (stable under 0.25)
    k = D * dx_step / (u * 1e3) / (h * h)
    cells = m > 0
    dist, curve = 0.0, []
    while dist < max_len:
        v = c[cells]
        cov = float(v.std() / v.mean())
        curve.append((dist, cov))
        if cov < TARGET_COV:
            return x_jet + dist, x_jet, curve
        fx = (c[1:, :] - c[:-1, :]) * lx
        fz = (c[:, 1:] - c[:, :-1]) * lz
        dc = np.zeros_like(c)
        dc[:-1, :] += fx
        dc[1:, :] -= fx
        dc[:, :-1] += fz
        dc[:, 1:] -= fz
        c += k * dc
        dist += dx_step
    return math.inf, x_jet, curve


def _section_grid(dist_fn, half, h):
    n = int(math.ceil(2.0 * half / h)) + 2
    xs = (np.arange(n) - 0.5 * (n - 1)) * h
    X, Z = np.meshgrid(xs, xs, indexing="ij")
    return dist_fn(np.column_stack([X.ravel(), Z.ravel()])).reshape(n, n) < 0.0


def air_side_dp(cold: GeometryObject, sec: TransitionSection, length=LENGTH, stations=36, h=0.3, q_air=None):
    """The coral head's air-side loss (Pa): Churchill friction on each
    station's hydraulic diameter (area and wetted perimeter sampled from the
    air part), plus a Borda-Carnot loss where the core opens into the outlet duct."""
    q = (flows()[1] if q_air is None else q_air) * 1e-3
    R = sec.max_radius
    n = int(2.0 * R / h)
    xs = (np.arange(n) + 0.5) * h - R
    X, Z = np.meshgrid(xs, xs, indexing="ij")
    ys = np.linspace(1.0, length - 1.0, stations)
    P = np.column_stack([np.tile(X.ravel(), stations), np.repeat(ys, X.size), np.tile(Z.ravel(), stations)])
    air = (np.asarray(cold.evaluate(P, backend=_backend())) < 0.0).reshape(stations, n, n)
    dp, last = 0.0, None
    for j in range(stations):
        a = air[j].sum() * h * h
        edges = (np.count_nonzero(air[j][1:] != air[j][:-1]) + np.count_nonzero(air[j][:, 1:] != air[j][:, :-1]))
        per = edges * h * math.pi / 4.0                 # staircase length, corrected for random orientation
        dh = 4.0 * a / per
        v = q / (a * 1e-6)
        re = RHO_A * v * dh * 1e-3 / MU_A
        dp += float(churchill(re, ROUGH_PRINTED / dh)) * (length / stations) / dh * 0.5 * RHO_A * v * v
        last = (a, v)
    a_duct = float((sec.envelope_dist_py(np.column_stack([X.ravel(), Z.ravel()]), 1.0) < 0.0).sum()) * h * h
    dp += (1.0 - last[0] / a_duct) ** 2 * 0.5 * RHO_A * last[1] ** 2
    return dp


def compare(sec: TransitionSection = None, cold: GeometryObject = None, h_coral=0.25, h_spider=0.5):
    """The coral head against the drilled spider, at the design point.
    Returns a dict of the numbers the report prints (and the tests check)."""
    sec = sec or vent_section()
    q_f, q_a = flows()
    # The coral head: its tips on the outlet grid, into the rectangular duct downstream.
    tree = tree_hydraulics(sec)
    tip_a = math.pi * (0.5e-3 * tree["tip_d"]) ** 2
    rect = _section_grid(lambda P: sec.envelope_dist_py(P, 1.0), sec.max_radius, h_coral)
    a_rect = rect.sum() * h_coral ** 2
    per_rect = (np.count_nonzero(rect[1:] != rect[:-1]) + np.count_nonzero(rect[:, 1:] != rect[:, :-1])) * h_coral * math.pi / 4
    dh_rect = 4.0 * a_rect / per_rect
    u_rect = q_a * 1e-3 / (a_rect * 1e-6)
    src = [(x, z, q, tree["tip_d"], q / tip_a) for (x, z), q in zip(tree["tips"], tree["q"])]
    L_coral, xj_coral, curve_coral = mixing_length(rect, h_coral, src, u_rect, dh_rect)
    # The spider: in the DN80 bore, its holes facing downstream.
    R = sec.R_disc
    spider = spider_hydraulics(R)
    disc = _section_grid(lambda P: np.linalg.norm(P, axis=1) - R, R, h_spider)
    a_disc = disc.sum() * h_spider ** 2
    u_disc = q_a * 1e-3 / (a_disc * 1e-6)
    a_hole = math.pi * (0.5e-3 * SPIDER_HOLE_D) ** 2
    src = [(x, z, q, SPIDER_HOLE_D, q / a_hole) for (x, z), q in zip(spider["xz"], spider["q"])]
    L_spider, xj_spider, curve_spider = mixing_length(disc, h_spider, src, u_disc, 2.0 * R)
    # Air side
    frontal = SPIDER_ARMS * SPIDER_OD * (R - SPIDER_HUB_R) + math.pi * SPIDER_HUB_R ** 2
    blk = frontal / (math.pi * R * R)
    dp_air_spider = 1.2 * blk / (1.0 - blk) ** 2 * 0.5 * RHO_A * u_disc ** 2
    dp_air_coral = air_side_dp(cold, sec) if cold is not None else float("nan")

    def cov(q):
        return float(np.std(q) / np.mean(q))

    return dict(
        fuel_l_s=q_f, air_l_s=q_a, u_rect=u_rect, u_disc=u_disc,
        L_coral=L_coral, L_spider=L_spider, xjet_spider=xj_spider, xjet_coral=xj_coral,
        # Fuel and air stay apart for the head's whole length, while the
        # spider's arms take a few millimetres of duct: so both are measured
        # from the inlet flange, where the spider sits.
        L_coral_flange=LENGTH + L_coral, mix_ratio=L_spider / (LENGTH + L_coral), mix_ratio_tips=L_spider / L_coral,
        cov_coral=cov(tree["q"]), cov_spider=cov(spider["q"]),
        flow_ratio=cov(spider["q"]) / max(cov(tree["q"]), 1e-12),
        dp_fuel_coral=tree["dp"], dp_fuel_spider=spider["dp"], dp_parts=tree["parts"],
        dp_air_coral=dp_air_coral, dp_air_spider=dp_air_spider,
        D_rect=eddy_diffusivity(u_rect, dh_rect), D_disc=eddy_diffusivity(u_disc, 2.0 * R),
        tree=tree, spider=spider, curve_coral=curve_coral, curve_spider=curve_spider,
        path_spread=tree["path_spread"], tip_v=float(np.mean(tree["q"]) / tip_a))


def print_report(c: dict) -> None:
    print(f"\n  Against a drilled 4-arm spider (16 holes of {SPIDER_HOLE_D:g} mm) in the same DN80 duct, "
          f"{POWER / 1e3:.0f} kW of natural gas at lambda {LAMBDA}:")
    print(f"    fuel {c['fuel_l_s']:.2f} L/s, air {c['air_l_s']:.1f} L/s "
          f"({c['u_disc']:.1f} m/s in the DN80 bore, {c['u_rect']:.1f} m/s at the outlet); "
          f"tips leave at {c['tip_v']:.1f} m/s")
    print(f"    to CoV < {TARGET_COV:.0%}, from the inlet flange: spider {c['L_spider']:.0f} mm "
          f"(incl. {c['xjet_spider']:.0f} mm of jet)  ->  coral {c['L_coral_flange']:.0f} mm   ({c['mix_ratio']:.1f}x shorter)")
    print(f"      (the coral head's {LENGTH:.0f} mm, where fuel and air are still apart, then {c['L_coral']:.0f} mm "
          f"from its tips: {c['mix_ratio_tips']:.1f}x shorter from the tips alone)")
    print(f"    flow per outlet, CoV:              spider {c['cov_spider'] * 100:.1f}%  ->  coral "
          f"{c['cov_coral'] * 100:.2f}%   ({c['flow_ratio']:.0f}x more even)")
    print(f"    fuel-side pressure drop:           spider {c['dp_fuel_spider']:.0f} Pa  ->  coral "
          f"{c['dp_fuel_coral']:.0f} Pa  (" + ", ".join(f"{k} {v:.0f}" for k, v in c["dp_parts"].items()) + ")")
    print(f"    flashback, core flow:              {c['u_rect']:.1f} m/s at the outlet against a laminar burning "
          f"velocity of about {S_L_MIX:g} m/s ({c['u_rect'] / S_L_MIX:.0f}x); boundary-layer flashback is the burner's")
    if np.isfinite(c["dp_air_coral"]):
        print(f"    air-side pressure drop:            spider {c['dp_air_spider']:.1f} Pa  ->  coral "
              f"{c['dp_air_coral']:.1f} Pa  (the price of the long core)")


def section_z(sec) -> float:
    """z of the lengthwise section: the row of channels nearest the axis.

    Not z = 0: the outlet grid has an even number of rows, so z = 0 runs
    between two of them and a cut there shows almost no fuel channels.
    """
    return -float(np.abs(sec.cb[:, 1]).min())


def build_vent_scene(*, res=(1280, 720), show_controls=False, headless=False, theme="Classic",
                     sections=False, section_height=None, report=True, **params) -> Scene:
    objs, sec = build_vent_objects(sections=sections, report=report, **params)
    R = 0.5 * FL_OD
    build_volume = BuildVolume(center=[0.0, 0.5 * LENGTH, 40.0 if sections else 0.0],
                               size=[2 * R + 10.0, LENGTH + 4.0, 2 * R + (140.0 if sections else 10.0)],
                               shape="box", self_supporting_angle_deg=45.0)
    # Three-quarter view from above the outlet, so the face of 64 tips shows
    # as well as the lengthwise section below it.
    camera = Camera(pos=(0.95 * LENGTH, 1.35 * LENGTH, 1.5 * LENGTH), target=(0.0, 0.42 * LENGTH, 0.0))
    scene = Scene(name="Coral Injector", res=res, camera=camera, build_volume=build_volume, theme=theme,
                  show_controls=show_controls, objects=objs, rt_enabled=False, headless=headless)
    if not sections:
        scene.slices[0].data = (0.0, 0.0, 1.0, section_z(sec))   # keep z <= the channel row
        scene.slices[0].state = 1
        scene.slices[0].visuals = 0
    if section_height is not None:
        scene.slices[1].data = (0.0, 1.0, 0.0, float(section_height))   # keep y <= h
        scene.slices[1].state = 1
        scene.slices[1].visuals = 0
    return scene


TILT_DEG = 50.0       # the render lays the head along the frame's diagonal


def render(path, quick=False, samples=None):
    """A headless path-traced picture: the head cut lengthwise through the
    row of tips nearest the axis, the fuel in amber and the air in blue
    inside the cut alloy, laid across the frame from the flange (lower left)
    to the face of 64 tips (upper right), on a dark backdrop."""
    res, spp = ((800, 500), 24) if quick else ((1600, 1000), 256)
    objs, sec = build_vent_objects(report=True)
    # The head is 276 mm long and 200 mm across the flange: upright it fills
    # half a landscape frame, so the whole assembly is turned 50 deg about z
    # (every part is centred on the origin) to lie along the diagonal. The
    # cut keeps z <= the channel row, so its face, and the camera, look +z.
    a = math.radians(-TILT_DEG)
    for o in objs:
        o.orientation = (0.0, 0.0, math.sin(0.5 * a), math.cos(0.5 * a))
    cy = 0.5 * LENGTH
    c = (-cy * math.sin(a), cy * math.cos(a), 0.0)
    camera = Camera(pos=(c[0] + 0.64 * LENGTH, c[1] + 0.47 * LENGTH, 1.32 * LENGTH), target=c)
    scene = Scene(name="Coral Injector", res=res, camera=camera, objects=objs, headless=True,
                  build_volume=None, background_color=(0.02, 0.02, 0.03), use_gradient=False, rt_enabled=False)
    scene.show_bbox = False
    scene.show_floor = False
    scene.slices[0].data = (0.0, 0.0, 1.0, section_z(sec))   # keep z <= the channel row
    scene.slices[0].state = 1
    scene.slices[0].visuals = 0
    scene.set_skylight(color=(0.8, 0.85, 0.9), intensity=0.35)
    scene.set_sun_lighting(direction=(0.4, 0.7, 0.6), color=(1.0, 0.97, 0.92), intensity=3.0)
    scene.render_mode = "full"            # glass, metal and bounced light (the window opens in "low")
    scene.save_image(path, samples=samples or spp, bounces=6)
    print(f"  wrote {path}")
    return scene


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--render" in args:
        samples = int(args[args.index("--samples") + 1]) if "--samples" in args else None
        render(args[args.index("--render") + 1], quick="--quick" in args, samples=samples)
    else:
        build_vent_scene(show_controls=True, sections="--sections" in args).start()
