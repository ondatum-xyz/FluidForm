"""Interactive FluidForm scramjet: an axisymmetric, hydrogen-precooled engine
that prints as it stands (a mock-up).

A round scramjet printed with its axis along the build direction (Y): the
nozzle exit sits on the bed and the inlet spike points up. Top to bottom,
the way the air goes:

    * Inlet: a 12° conical spike and a cowl whose lip sits on the spike's
      conical shock at the design Mach number (Taylor-Maccoll, solved at
      build time). The annulus contracts to a throat just behind the lip.
    * Precooler: behind the throat the centre-body narrows and the annulus
      widens to a straight one. A gyroid lattice fills it, a slanted slab
      with its two faces cones 63° from horizontal: the air goes down
      through one side of the lattice and the hydrogen up through the
      other, a thin copper wall between. Air and hydrogen are the two
      sides of ONE gyroid field, thresholded into three parts (as in
      example_heat_exchanger.py). Hydrogen enters through a ring header (a
      diamond in section) at the slab's bottom inner corner and leaves
      through one at its top outer corner, so it runs against the air. The
      lattice is finer at the hot top face than at the cold bottom one, and
      the air's passages are wider than the hydrogen's where the air enters
      (the wall is shifted towards the hydrogen, easing off over 8 mm), so
      the air meets no sudden contraction there.
    * Isolator and combustor: an annulus round the centre-body. Four swept
      injector struts cross it, 90° apart, each with a PlanarFractal tree of
      four leaves inside it that open on its trailing edge.
    * Nozzle: the outer wall flares out at 15° about a straight plug (the
      centre-body), cut off at the bed. A bolted mounting flange rings its
      exit: eight bosses with vertical holes, and two threaded fittings (the
      fuel inlet and a pressure tap into layer B's foot).
    * Walls: the spike, the cowl, the combustor and the nozzle are cooled by
      wall jackets: a layer of coolant behind a 0.8 mm skin, with a gyroid
      sheet inside it (3.2 mm period) that is thin along the isolator and
      thicker where the heat flux peaks (the lip, the throat and the
      injector station). The cowl is 11.5 mm thick: a skin, layer A, a
      0.8 mm septum, layer B and an outer skin.

Hydrogen cools both the inlet's walls and the air, and then it burns.
All 12 paths are identical, so the flow splits evenly by symmetry:

    1. In through a threaded fitting on a flange at the nozzle exit (a
       vertical stub with a helical thread; the bore down to the bed), then
       a conduit rising 55° through the casing and across the nozzle in a
       swept pylon (a thin plate whose lowest point is on the casing) to
       the axis, up the plug's bore to a 12-way star inside the spike.
    2. Spike: the star lands in a jacket under the spike's skin, which the
       hydrogen runs down, over the shoulder and down the centre-body
       (regenerative cooling of the spike, the hottest wall), into the inner
       header.
    3. Precooler: the inner header's ring opens into the lattice's
       hydrogen side, which it climbs through, against the air (cooling
       it), to the outer header.
    4. Cowl: from the outer header up layer A to a hairpin just behind the
       lip (the septum ends; a pointed chamber under the lip joins the two
       layers), then down layer B, the whole length of the cowl, the
       combustor and the nozzle (regenerative cooling of the cowl and lip).
    5. Nozzle exit: 12 crossover tubes (63° from horizontal) carry the
       hydrogen from B's foot to the nozzle's layer A.
    6. Fuel: up layer A, cooling the nozzle and combustor walls, to the
       injector station. A feed leaves it for each of the four struts,
       running down the strut at 63° to a fractal tree: it forks twice
       across the span into four vertical leaves (Murray's law radii), which
       open on the strut's trailing edge.

    * Airflow (pale; `--air`) — capture lip to nozzle exit.
    * Hydrogen (cyan)       — bore, star, the jackets, both headers, the
                              lattice's hydrogen, the crossovers and the
                              orifices.
    * Structure (copper)    — the printed engine, one piece. A quarter is
                              cut away (inside the SDFs) through two
                              channels' mid-planes, so the channels and the
                              lattice show in section.

Printing
--------
Why nozzle-down: in that orientation nothing hangs. With the inlet down,
the cowl lip would be a ring with nothing under it. With the nozzle down,
the only thing that could hang is the spike's tail cone, so the centre-body
runs the full length instead (an annular combustor and a truncated plug
nozzle) and stands on the bed itself. Going up, each surface either narrows
or widens at no more than 40° from vertical: the cowl's outer belt, the
flare above the throat, the centre-body's taper under the shoulder (30°
from vertical) and the combustor and nozzle walls. Every channel segment
is at least 50° from horizontal (`self_supporting_deg + 5° = 50°` is the
house minimum), so there are no horizontal bores. The bore's top, the
hairpin chamber's apex, the spike layer's arch, the nozzle layer's roof
and both headers' roofs are pointed. A septum can only turn the coolant at
its TOP (a wall that ends in a free edge pointing down hangs in the air),
which is why the nozzle exit turns through crossover tubes into a
separate layer A, not round the septum's foot. The same rule shapes the
injector struts. A strut across the combustor with a level trailing edge
would bridge its span, and a pointed one is a knife edge, so its trailing
edge rises at 55° from the centre-body outwards: its lowest point is on the
wall and every layer of it grows from there. The leaves stay vertical (a
leaf perpendicular to a 55° edge would be 35° from horizontal), so the edge
cuts them at different heights and they pass different shares of the fuel
(printed at startup). The inlet conduit crosses the nozzle the same way (55°,
in a pylon that rises from the casing), and the threads are helical with a
lower flank 55° from horizontal.

The lattice is the hard part to print. A gyroid is self-supporting in the
bulk, but cut by a face that looks down it ends in knife edges with nothing
under them, so the slab's bottom face can't be a lattice cut open. It is a
cone (63°) that the lattice runs into: over its last 3 mm the air's side of
the wall thickens (`AIR_CHOKE`), squeezing the air into small holes in a
solid cone, and the hydrogen is capped to wall 0.8 mm short of both faces.
The headers are rings of diamond section whose pockets in the duct have a
0.7 mm wall round them and open into the lattice's hydrogen only in a band
at their widest. Closed cells (pockets of one fluid the field leaves with
no way out) are found at build time by a scan of the core and plugged
(`_seal_closed_cells`, about a second). `Tests/test_scramjet_injector.py`
checks all of this layer by layer, that the print has no sealed pockets
(none can form: every space opens to the bore's port on the bed face, the
lip or the nozzle exit) and that the wall between the fluids is at least
0.4 mm thick.

The estimate printed at startup (`precool_estimate`) is first order. It
assumes a stated flight condition, wall heat flux and material, with
Dittus-Boelter (or laminar) on both sides of the lattice and no shocks or
combustion in the duct. It shows how much the precooler can cool the air,
what that costs in air-side pressure (the lattice would choke this duct: it
is printable, not flightworthy) and whether the hydrogen's heat sink is the
right order of magnitude for the load. The geometry is generic: none of it
is a performance claim.

Run:
    python3 Examples/Advanced/example_scramjet_injector.py
    python3 Examples/Advanced/example_scramjet_injector.py --air    # show the airflow

Startup (Apple M-series, Direct mode): see the table in Examples/README.md.
"""

import functools
import math
import sys
from dataclasses import dataclass

import numpy as np
import taichi as ti

from fluidform.fractal_manifold import PlanarFractal
from fluidform.geometry_object import GeometryObject, Material
from fluidform.scene_renderer import BuildVolume, Camera, Scene

# ── Parameters (mm, degrees) ─────────────────────────────────────────────────
MACH = 6.0                   # design Mach number (puts the lip on the shock)
R_LIP = 26.0                 # cowl lip radius; capture area is pi * R_LIP²
CONE_DEG = 12.0              # spike half-angle
R_SHOULDER = 21.0            # centre-body's widest point, just behind the lip
COWL_DEG = 12.0              # cowl's internal contraction, to the axis
R_CB = 9.0                   # centre-body radius behind the taper (and the plug)
TAPER_DEG = 30.0             # centre-body taper under the shoulder, from vertical
R_DUCT = 18.0                # outer radius of the precooler and isolator
ISOLATOR_END = 100.0         # depth below the lip where the combustor starts
COMBUSTOR_LEN = 30.0
R_COMBUSTOR_EXIT = 21.0
NOZZLE_LEN = 55.0
NOZZLE_DEG = 15.0
WALL_T = 11.5                # cowl / casing wall: a skin, two coolant layers with a septum between, and an outer skin
LIP_FLARE_DEG = 10.0         # cowl's outer surface behind the lip
LIP_FLAT = 0.5               # blunt lip (a flat facing up)
N_CHANNELS = 12              # spike channels = cowl hairpins = injectors
CHANNEL_R = 0.6              # the star's arms, the crossover tubes and the injectors
LAYER_T = 4.0                # a wall jacket's coolant layer
SEPTUM_T = 0.8               # wall between the cowl's two layers
SKIN_T = 0.8                 # wall between the air and the first layer
SKIN_OUT = 1.4               # wall between the last layer and the outside
N_STRUTS = 4                 # injector struts across the combustor, one every 90°
STRUT_T = 3.4                # a strut's thickness (round the tree: trunk 0.71 mm + skins)
STRUT_R_M = 13.5             # radius of the tree's centreline: the middle of the centre-body-to-cowl span
STRUT_FEED_Y = 90.0          # where the feed leaves layer A, inside the cowl wall
STRUT_TREE = dict(levels=2, width=4.8, leaf_radius=0.35, branch_angle_deg=35.0, stem_length=2.0)
STRUT_TOP = 3.0              # the strut's top edge runs this far above its feed
STRUT_SWEEP_DEG = 55.0       # the trailing edge, from horizontal: it rises from the centre-body outwards, so the strut's lowest
                             # point is on the wall and every layer of it grows from there (a level edge would bridge the span)
INLET_DEG = 55.0             # the fuel inlet's conduit, from horizontal: in from the fitting, up and across the nozzle
INLET_R = 1.6                # its radius
INLET_THETA = 228.0          # its azimuth (°): between two struts and two crossover tubes
TAP_THETA = 139.0            # the second threaded fitting, a pressure tap into layer B's foot, at this azimuth
PYLON_SKIN = 0.8             # wall round the conduit across the nozzle
R_FLANGE = 56.0              # the mounting flange's outer radius
FLANGE_R_IN = 43.0           # ... and where it starts (inside the casing wall)
FLANGE_T = 5.5               # ... and its thickness, on the bed
N_BOLTS = 8                  # bolt bosses round it
R_BOLT, R_BOSS, BOSS_H, R_HOLE = 51.0, 4.4, 9.5, 1.7
STUB_R, STUB_TOP = 3.0, 26.0 # the fuel fitting: a stub standing on the flange
THREAD_D, THREAD_PITCH, THREAD_Y = 0.7, 1.5, (10.0, 24.0)   # a self-supporting thread: its lower flank is atan(0.667 * pitch / depth) = 55°
COLLAR_R, COLLAR_H = 5.0, 2.0
STRUT_Y0 = 56.0              # the trailing edge's height at the centre-body
CROSS_FLOOR = 1.6            # the nozzle's layer A starts this far under the crossover tube's end
CROSS_DEG = 63.0             # the crossover tubes, from horizontal
JACKET_CELL = 3.2            # gyroid period in the wall jackets
JACKET_SHEET = (0.45, 0.65)  # the sheet's thickness (mm): thin, and where the heat flux peaks (lip, throat, injectors)
BORE_R = 1.8                 # axial supply bore
CORE_DEG = 63.0              # precooler core's faces (and header sides), from horizontal
CORE_T = 48.0                # core thickness, measured vertically
CORE_CLEAR = 4.0             # core's inner top corner, below the end of the taper
HEADER_R = 1.8               # header diamond's half-width
HEADER_IN_SHIFT = 0.8        # the inner header's centre is this far inside the centre-body's surface, so its apex is no further out than
                             # the spike jacket's outer wall (else a wedge of wall would hang between them)
HEADER_INSET = 4.8           # header centre's distance from the core face, vertically
CELL_HOT, CELL_COLD = 3.0, 4.0   # gyroid period at the core's hot (top) face and its cold (bottom) face
SHEET_T = 0.55               # separating wall's thickness (mm)
CORE_CAP = 0.8               # hydrogen stops this far (normal) short of each face
CORE_CAP_BAND = 1.6          # the caps ease off over this far
CORE_SKIN = 0.8              # wall against the duct's walls
AIR_CHOKE = 0.6              # at the bottom face the air's side of the wall thickens by this (field units) ...
AIR_OPEN = 0.42             # at the top face (the air's inlet) the wall shifts this far (field units) towards the hydrogen: wide air passages, narrow hydrogen ...
OPEN_BAND = 8.0              # ... easing off over this far below it, so the air meets no sudden contraction
INLET_THIN = 0.18            # ... and its wall this much thinner (field units), over the same depth: more flow area where the air enters, no stall at the face
CHOKE_BAND = 3.0             # ... easing off over this far above it (so the face is a solid cone with small holes)
HEADER_WALL = 0.7            # wall between a header's pocket in the duct and the lattice round it ...
HEADER_MOUTH = 0.3           # ... except for a band this far above and below its centre, where the hydrogen lattice opens in
INJECT_DEG = 60.0            # injectors, from horizontal (30° to the axis)
SELF_SUPPORTING_DEG = 45.0   # printer's overhang limit, from horizontal
OVERHANG_MARGIN_DEG = 5.0

# ── Materials ────────────────────────────────────────────────────────────────
HYDROGEN_GLASS = dict(color=(0.04, 0.50, 1.00), ior=1.33, alpha=0.45)           # saturated blue: cold fuel
AIR_GLASS = dict(color=(0.85, 0.92, 1.00), ior=1.0, alpha=0.05)               # the airflow without a temperature
STEEL = dict(color=(0.60, 0.63, 0.68), roughness=0.38)                         # the printed engine: cool grey metal, so the
                                                                               # blue fuel and the hot air stand out of it
JACKET_COOL, JACKET_BL = 0.35, 4.0       # the wall jackets pre-cool the air at the walls: by this share of the core's drop, within this depth (mm)
AIR_ALPHA, AIR_GLOW = 0.30, 0.0          # the airflow's glass: how opaque, and how much it glows with its temperature colour
T_COMBUSTION = 2400.0        # K, the air after injection (schematic: dissociation caps it far below the adiabatic value)
# Colour of the airflow against its temperature (K), a flame ramp: dull red, orange, yellow, white-yellow.
FLAME = ((1300.0, (0.55, 0.05, 0.04)), (1500.0, (0.90, 0.20, 0.05)), (1650.0, (1.00, 0.50, 0.10)),
         (1900.0, (1.00, 0.75, 0.20)), (2400.0, (1.00, 0.95, 0.70)))


def _glass(color, ior, alpha=0.3, glow=0.0) -> Material:
    return Material(color=ti.Vector(list(color)), alpha=alpha, metallic=0.0, roughness=0.0, ior=ior, emissivity=glow,
                    radiance=ti.Vector(list(color)))


def flame_color(temp: float) -> tuple:
    """The airflow's colour at `temp` kelvin."""
    ts = [t for t, _ in FLAME]
    return tuple(float(np.interp(temp, ts, [c[i] for _, c in FLAME])) for i in range(3))


# ── Conical shock (Taylor-Maccoll) ───────────────────────────────────────────

def cone_shock_angle(mach: float, cone_deg: float, gamma: float = 1.4) -> float:
    """Shock angle (degrees) of a sharp cone at zero incidence: bisect on the
    shock angle, integrating the Taylor-Maccoll equation (RK4) from the
    shock in to the cone surface, where the normal velocity vanishes."""
    cone = math.radians(cone_deg)

    def surface(beta):
        mn = mach * math.sin(beta)
        dfl = math.atan(2.0 / math.tan(beta) * (mn * mn - 1.0) / (mach * mach * (gamma + math.cos(2 * beta)) + 2.0))
        mn2 = math.sqrt((1 + 0.5 * (gamma - 1) * mn * mn) / (gamma * mn * mn - 0.5 * (gamma - 1)))
        m2 = mn2 / math.sin(beta - dfl)
        v = (2.0 / ((gamma - 1) * m2 * m2) + 1.0) ** -0.5
        vr, vt, th, h = v * math.cos(beta - dfl), -v * math.sin(beta - dfl), beta, -2e-4

        def f(t, a, b):
            c = 0.5 * (gamma - 1) * (1 - a * a - b * b)
            return b, (a * b * b - c * (2 * a + b / math.tan(t))) / (c - b * b)

        while vt < 0.0:
            k1 = f(th, vr, vt)
            k2 = f(th + h / 2, vr + h / 2 * k1[0], vt + h / 2 * k1[1])
            k3 = f(th + h / 2, vr + h / 2 * k2[0], vt + h / 2 * k2[1])
            k4 = f(th + h, vr + h * k3[0], vt + h * k3[1])
            vr += h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
            vt += h / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
            th += h
        return th

    lo, hi = math.asin(1.0 / mach) + 1e-6, math.radians(60.0)
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if surface(mid) < cone else (lo, mid)
    return math.degrees(0.5 * (lo + hi))


# ── Design ───────────────────────────────────────────────────────────────────

def _offset(pts, dist):
    """Offset an open 2D polyline by `dist` to the left of its direction,
    with mitred corners."""
    pts = np.asarray(pts, float)
    t = np.diff(pts, axis=0)
    t /= np.linalg.norm(t, axis=1)[:, None]
    n = np.column_stack([-t[:, 1], t[:, 0]])
    out = [pts[0] + dist * n[0]]
    for i in range(1, len(pts) - 1):
        m = n[i - 1] + n[i]
        out.append(pts[i] + dist * m / m.dot(n[i]))
    out.append(pts[-1] + dist * n[-1])
    return np.array(out)


def _intersect(a0, a1, b0, b1):
    """Intersection of the lines a0-a1 and b0-b1."""
    da, db = np.subtract(a1, a0), np.subtract(b1, b0)
    s = np.cross(np.subtract(b0, a0), db) / np.cross(da, db)
    return np.asarray(a0) + s * da


def _interp_r(profile, y):
    """Radius of a profile [(r, y)] (y monotonic along it) at height y."""
    p = np.asarray(profile)
    order = np.argsort(p[:, 1])
    return float(np.interp(y, p[order, 1], p[order, 0]))


@dataclass
class CoreSpec:
    """The precooler core, in the meridional plane (r, y): a slab of gyroid
    lattice filling the straight annulus, its top and bottom faces cones
    CORE_DEG from horizontal (so the underside is self-supporting and the
    hydrogen network is capped by a sloping wall, not a flat one). Air and
    hydrogen are the two sides of one gyroid field; the two headers are
    axisymmetric rings of diamond section (the sides 55° from horizontal, so
    their ceilings are self-supporting) at the core's bottom-inner and
    top-outer corners: the hydrogen climbs through the core against the air."""
    r_in: float
    r_out: float
    y_top_out: float     # top face's height at r_out
    t_vert: float
    slope: float         # tan(CORE_DEG)
    hdr_in: tuple        # (r, y) of the inner header's centre
    hdr_out: tuple
    hdr_a: tuple         # (half-width, half-height) of a header's diamond

    def y_top(self, r: float) -> float:
        return self.y_top_out + (self.r_out - r) * self.slope

    def y_bot(self, r: float) -> float:
        return self.y_top(r) - self.t_vert

    def diamond(self, centre) -> list:
        (r0, y0), (ar, ay) = centre, self.hdr_a
        return [(r0 - ar, y0), (r0, y0 + ay), (r0 + ar, y0), (r0, y0 - ay)]


@dataclass
class StrutSpec:
    """The injector struts, N_STRUTS of them 90° apart: a thin plate (STRUT_T)
    across the combustor in the meridional plane, swept: its top edge slopes
    like its feed and its trailing edge rises at STRUT_SWEEP_DEG from the
    centre-body outwards (a level edge would bridge the span; a pointed one
    is a knife edge). A feed channel leaves layer A in the cowl wall and runs
    down the strut to the root of a `PlanarFractal`: a tree that forks twice
    across the span into four vertical leaves, which open on the trailing
    edge. The leaves are the same length from the fork but the sloped edge
    cuts them at different heights, so their paths differ (reported)."""
    n: int
    outline: list        # (u, y): the plate's profile
    feed: list           # (u, y): the feed channel's centreline
    r_feed: float
    r_m: float           # the tree's centreline radius
    y_root: float
    y_tip: float         # the trailing edge's lowest point (at the centre-body)
    half_t: float
    tree: dict           # the PlanarFractal's arguments, leaf_length included
    leaf_u: list         # the four leaves' radii
    leaf_exit_y: list    # the heights at which they open on the trailing edge


@dataclass
class InletSpec:
    """The side fuel inlet: a threaded stub on the flange at the nozzle exit,
    its bore running down to the bed, then a conduit rising INLET_DEG inwards
    through the casing wall and across the nozzle inside a swept pylon (a thin
    plate whose lowest point is on the casing) to the axis, where the bore
    begins. Everything is in the plane at azimuth `theta` (u along the
    radius)."""
    theta: float         # radians
    stub: tuple          # (u, y_bottom, y_top) of the stub's bore (vertical)
    conduit: list        # (u, y): from the stub bore's foot to the axis
    r_c: float
    pylon: list          # (u, y): the pylon plate's outline
    half_t: float        # the pylon's lateral half thickness
    tap_theta: float     # the second threaded fitting: a tap into layer B's foot
    tap: list            # (u, y): its conduit, from the stub bore's foot into layer B


@dataclass
class ScramjetDesign:
    """Every dimension (mm), in the meridional plane (r, y): y up from the
    bed, r from the engine's axis. Profiles are polylines of (r, y)."""
    shock_deg: float
    y_lip: float
    y_tip: float
    inner: list          # centre-body: plug base -> taper -> shoulder -> spike tip
    outer: list          # flowpath's outer wall: lip -> nozzle exit
    casing: list         # outside: nozzle exit -> lip
    air: list            # the air's meridional polygon
    body: list           # everything's meridional polygon (half; mirrored at r = 0)
    bore: list           # supply bore's polygon (half; mirrored)
    coolant: dict        # the wall jackets' cavities, as polygons of revolution (r, y):
                         #   spike, cowl_a, chamber, cowl_b, nozzle_a
    sheet_zones: dict    # where in them the gyroid sheet runs: the uniform layers, not their roofs or the chamber
    tubes: dict          # the discrete channels, one per sector, as polylines (u, y):
                         #   arm (bore's star -> spike jacket), crossover (cowl_b -> nozzle_a)
    core: CoreSpec
    strut: StrutSpec
    inlet: InletSpec
    stations: dict       # named (r, y) points, for checks
    n: int


def _slice(poly, y_lo, y_hi):
    """The part of a polyline (y monotonic along it) between two heights,
    with interpolated ends."""
    p = np.asarray(poly, float)
    pts = []
    for a, b in zip(p[:-1], p[1:]):
        dy = b[1] - a[1]
        if dy == 0.0:
            continue
        t0, t1 = sorted(((y_lo - a[1]) / dy, (y_hi - a[1]) / dy))
        t0, t1 = max(t0, 0.0), min(t1, 1.0)
        if t1 <= t0:
            continue
        s0, s1 = a + t0 * (b - a), a + t1 * (b - a)
        if not pts or np.linalg.norm(pts[-1] - s0) > 1e-9:
            pts.append(s0)
        pts.append(s1)
    return pts


def _band(line_a, line_b, a_lo, a_hi, b_lo, b_hi):
    """The polygon between two parallel offset lines of one wall (both run the
    same way), each cut to its own heights: unequal ends make a sloped
    closure."""
    a, b = _slice(line_a, a_lo, a_hi), _slice(line_b, b_lo, b_hi)
    return [(float(x), float(y)) for x, y in a] + [(float(x), float(y)) for x, y in b[::-1]]


def design(mach: float = MACH, r_lip: float = R_LIP, cone_deg: float = CONE_DEG, n: int = N_CHANNELS,
           wall_t: float = WALL_T) -> ScramjetDesign:
    beta = cone_shock_angle(mach, cone_deg)
    tc, tw = math.tan(math.radians(cone_deg)), math.tan(math.radians(COWL_DEG))
    spike_len = r_lip / math.tan(math.radians(beta))          # tip to lip, along the axis
    d_shoulder = R_SHOULDER / tc - spike_len                   # depth of the shoulder below the lip
    d_taper = d_shoulder + (R_SHOULDER - R_CB) / math.tan(math.radians(TAPER_DEG))
    d_duct = (r_lip - R_DUCT) / tw
    d_comb = ISOLATOR_END + COMBUSTOR_LEN
    y_lip = d_comb + NOZZLE_LEN
    y_tip = y_lip + spike_len
    r_exit = R_COMBUSTOR_EXIT + NOZZLE_LEN * math.tan(math.radians(NOZZLE_DEG))

    def y(d):
        return y_lip - d

    inner = [(R_CB, 0.0), (R_CB, y(d_taper)), (R_SHOULDER, y(d_shoulder)), (0.0, y_tip)]
    outer = [(r_lip, y_lip), (R_DUCT, y(d_duct)), (R_DUCT, y(ISOLATOR_END)), (R_COMBUSTOR_EXIT, y(d_comb)),
             (r_exit, 0.0)]
    # Outside: the flowpath plus the wall, and a 10° flare behind the blunt
    # lip; they meet at the cowl's belt.
    tf = math.tan(math.radians(LIP_FLARE_DEG))
    r_top = r_lip + LIP_FLAT
    d_belt = (r_lip + wall_t - r_top) / (tf + tw)
    casing = [(r_exit + wall_t, 0.0), (R_COMBUSTOR_EXIT + wall_t, y(d_comb)), (R_DUCT + wall_t, y(ISOLATOR_END)),
              (R_DUCT + wall_t, y(d_duct)), (r_top + d_belt * tf, y(d_belt)), (r_top, y_lip)]
    r_spike_lip = spike_len * tc
    body = [(0.0, 0.0)] + casing + [(r_spike_lip, y_lip), (0.0, y_tip)]
    # The air reaches half a millimetre above the lip, so the structure's
    # top face there isn't a shared boundary.
    top = y_lip + 0.5
    air = [(R_CB, 0.0), (R_CB, y(d_taper)), (R_SHOULDER, y(d_shoulder)), ((y_tip - top) * tc, top),
           (r_lip, top)] + outer

    # The precooler core: in the straight annulus, its inner top corner
    # CORE_CLEAR under the end of the centre-body's taper.
    sv = math.tan(math.radians(CORE_DEG))
    y_top_out = y(d_taper) - CORE_CLEAR - (R_DUCT - R_CB) * sv
    core = CoreSpec(r_in=R_CB, r_out=R_DUCT, y_top_out=y_top_out, t_vert=CORE_T, slope=sv, hdr_in=(0.0, 0.0),
                    hdr_out=(0.0, 0.0), hdr_a=(HEADER_R, HEADER_R * sv))
    core.hdr_in = (R_CB - HEADER_IN_SHIFT, core.y_bot(R_CB) + HEADER_INSET)
    core.hdr_out = (R_DUCT, core.y_top(R_DUCT) - HEADER_INSET)

    # ── The wall jackets ────────────────────────────────────────────────────
    # Each is a layer of coolant behind a skin, offset from the flowpath wall:
    # layer A (SKIN_T to SKIN_T + LAYER_T), a septum, layer B beyond it, and
    # an outer skin. All are cavities, polygons of revolution; the lattice
    # (a gyroid sheet) is put inside them by the part's SDF.
    a0, a1 = SKIN_T, SKIN_T + LAYER_T
    b0, b1 = a1 + SEPTUM_T, a1 + SEPTUM_T + LAYER_T
    if b1 + SKIN_OUT > wall_t * math.cos(math.radians(NOZZLE_DEG)) + 1e-9:
        raise ValueError(f"wall_t {wall_t:g} mm is too thin for two layers of {LAYER_T:g} mm with their skins and septum "
                         f"(needs {(b1 + SKIN_OUT) / math.cos(math.radians(NOZZLE_DEG)):.1f} mm)")
    flow_a, flow_b = _offset(outer, a0), _offset(outer, a1)          # lip -> nozzle exit, into the wall
    sep_a, sep_b = _offset(outer, b0), _offset(outer, b1)
    cow_in = _offset(casing[::-1], -SKIN_OUT)                         # the outer skin's inner face, lip -> exit
    # Spike layer, inside the centre-body: from just under the star to the inner header.
    shell_a, shell_b = _offset(inner[::-1], -a0), _offset(inner[::-1], -a1)      # tip -> plug
    y_arm = y_tip - 7.5 / tc                                          # where the star's arms land
    r_a, r_b = _interp_r(shell_a, y_arm), _interp_r(shell_b, y_arm)
    e_arm = (0.5 * (r_a + r_b), y_arm)
    y_roof = y_arm + 0.5 * (r_a - r_b) * sv                           # the layer's roof: an arch at CORE_DEG
    y_floor_s = core.hdr_in[1] - 2.5
    spike = [(0.5 * (r_a + r_b), y_roof)] + [(float(x), float(yy)) for x, yy in _slice(shell_a, y_floor_s, y_arm)] \
        + [(float(x), float(yy)) for x, yy in _slice(shell_b, y_floor_s, y_arm)[::-1]]
    # Cowl: layer A from the outer header up; layer B all the way down; the
    # chamber joins them above the septum, pointed at the lip.
    y_sep = y(d_belt) - 3.0                                           # the septum's top: the cowl is full thickness below it
    y_a_lo = core.hdr_out[1] - 1.0
    y_b_lo = 3.0                                                      # layer B's floor, above the bed
    apex = _intersect(flow_a[0], flow_a[1], cow_in[0], cow_in[1])
    cowl_a = _band(flow_a, flow_b, y_a_lo, y_sep + 0.5, y_a_lo, y_sep + 0.5)
    cowl_b = _band(sep_a, sep_b, y_b_lo, y_sep + 0.5, y_b_lo, y_sep + 0.5)
    chamber = [(float(_interp_r(flow_a, y_sep)), y_sep), (float(apex[0]), float(apex[1])),
               (float(_interp_r(cow_in, y_sep)), y_sep)]
    # Combustor and nozzle: layer A again, from above the crossover tubes up
    # to a roof, fed by them from layer B's foot.
    mid_b, mid_a = _offset(outer, 0.5 * (b0 + b1)), _offset(outer, 0.5 * (a0 + a1))
    st = math.tan(math.radians(CROSS_DEG))
    y_x0 = y_b_lo + 0.8
    r_x0 = _interp_r(mid_b, y_x0)
    y_x1 = y_x0
    for _ in range(60):
        y_x1 = y_x0 + (r_x0 - _interp_r(mid_a, y_x1)) * st
    cross = [(float(r_x0), float(y_x0)), (float(_interp_r(mid_a, y_x1)), float(y_x1))]
    y_inj_roof = y(ISOLATOR_END) + 2.5                                # the roof's low side, just above the combustor's start
    roof_rise = (_interp_r(flow_b, y_inj_roof) - _interp_r(flow_a, y_inj_roof)) * sv
    nozzle_a = _band(flow_a, flow_b, y_x1 - CROSS_FLOOR, y_inj_roof, y_x1 - CROSS_FLOOR, y_inj_roof + roof_rise)
    # Injector struts. The feed leaves layer A's middle and runs inwards and down
    # at CROSS_DEG to the tree's stem, down the strut's middle.
    sf = math.tan(math.radians(CROSS_DEG))
    tr = STRUT_TREE
    k_lv = tr["levels"]
    dv = [tr["width"] / 2.0 ** (k + 2) for k in range(k_lv)]
    fork = sum(v / math.tan(math.radians(tr["branch_angle_deg"])) for v in dv)
    pitch = tr["width"] / 2.0 ** k_lv
    leaf_u = [STRUT_R_M + (i - 0.5 * (2 ** k_lv - 1)) * pitch for i in range(2 ** k_lv)]
    r_f0 = _interp_r(mid_a, STRUT_FEED_Y)
    y_stem = STRUT_FEED_Y - (r_f0 - STRUT_R_M) * sf
    y_root = y_stem - tr["stem_length"]
    t_sw = math.tan(math.radians(STRUT_SWEEP_DEG))
    r_trunk = tr["leaf_radius"] * 2.0 ** (k_lv / 3.0)
    u_lo, u_hi = R_CB - 1.0, _interp_r(flow_b, STRUT_Y0) + 2.0

    def te_y(u):                                                      # the trailing edge
        return STRUT_Y0 + (u - R_CB) * t_sw

    def top_y(u):                                                     # the top edge, parallel to the feed
        return y_stem + (u - STRUT_R_M) * sf + STRUT_TOP

    leaf_exit = [te_y(u) for u in leaf_u]
    leaf_len = (y_root - fork) - min(leaf_exit) + 0.6                 # the longest leaf's length, a little through the edge
    if y_root - fork - max(leaf_exit) < 1.5:
        raise ValueError("the strut's trailing edge is too high for its tree: the shortest leaf is under 1.5 mm")
    strut = StrutSpec(
        n=N_STRUTS, outline=[(u_lo, te_y(u_lo)), (u_hi, te_y(u_hi)), (u_hi, top_y(u_hi)), (u_lo, top_y(u_lo))],
        feed=[(float(r_f0), STRUT_FEED_Y), (STRUT_R_M, float(y_stem))], r_feed=float(r_trunk), r_m=STRUT_R_M,
        y_root=float(y_root), y_tip=float(te_y(R_CB)), half_t=0.5 * STRUT_T, tree=dict(tr, leaf_length=float(leaf_len)),
        leaf_u=[float(u) for u in leaf_u], leaf_exit_y=[float(y) for y in leaf_exit])
    # Side inlet: the stub's bore stands at the radius where the conduit, rising
    # at INLET_DEG, meets the casing as it leaves the flange's top.
    ti_ = math.tan(math.radians(INLET_DEG))
    y_foot = 2.0
    u_stub = _interp_r(casing[::-1], FLANGE_T) + (FLANGE_T - y_foot) / ti_ + 0.3
    y_axis = y_foot + u_stub * ti_
    hv = (INLET_R + PYLON_SKIN) / math.cos(math.radians(INLET_DEG))      # the pylon's vertical half height
    y_c = lambda u: y_foot + (u_stub - u) * ti_
    u_p0, u_p1 = 7.5, u_stub
    pylon = [(u_p0, y_c(u_p0) - hv), (u_p1, y_c(u_p1) - hv), (u_p1, y_c(u_p1) + hv), (u_p0, y_c(u_p0) + hv)]
    y_t = y_foot + 6.0                                # the tap's conduit rises INLET_DEG until it is in layer B
    tap_b = _offset(outer, b0 + 1.0)                  # the tap ends in layer B's inner part: its boss's dome stays inside the casing
    for _ in range(80):
        y_t = y_foot + (u_stub - _interp_r(tap_b, y_t)) * ti_
    inlet = InletSpec(theta=math.radians(INLET_THETA), stub=(float(u_stub), y_foot, STUB_TOP),
                      conduit=[(float(u_stub), y_foot), (0.0, float(y_axis))], r_c=INLET_R,
                      pylon=[(float(a), float(b)) for a, b in pylon], half_t=INLET_R + PYLON_SKIN,
                      tap_theta=math.radians(TAP_THETA),
                      tap=[(float(u_stub), y_foot), (float(_interp_r(tap_b, y_t)), float(y_t))])
    # Star: arms leave the bore's top and land in the spike layer.
    hub = (0.0, y_arm + e_arm[0] * sv)
    arm = [hub, e_arm]
    tip_bore = BORE_R * sv
    y_bore0 = y_axis - 2.0 * BORE_R * sv           # the bore's pointed foot, a little under where the conduit arrives
    bore = [(0.0, y_bore0), (BORE_R, y_bore0 + BORE_R * sv), (BORE_R, hub[1]), (0.0, hub[1] + tip_bore)]
    zones = {"spike": [(float(x), float(yy)) for x, yy in _slice(shell_a, y_floor_s, y_arm - 1.0)]
             + [(float(x), float(yy)) for x, yy in _slice(shell_b, y_floor_s, y_arm - 1.0)[::-1]],
             "cowl_a": _band(flow_a, flow_b, y_a_lo, y_sep, y_a_lo, y_sep),
             "cowl_b": _band(sep_a, sep_b, y_b_lo, y_sep, y_b_lo, y_sep),
             "nozzle_a": _band(flow_a, flow_b, y_x1 - CROSS_FLOOR, y_inj_roof - 0.5, y_x1 - CROSS_FLOOR, y_inj_roof - 0.5)}
    tubes = {"arm": arm, "crossover": cross}
    coolant = {"spike": spike, "cowl_a": cowl_a, "chamber": chamber, "cowl_b": cowl_b, "nozzle_a": nozzle_a}
    ys = np.linspace(core.y_top(core.r_out), y_lip, 400)
    y_throat = float(ys[int(np.argmin([_interp_r(outer, yy) ** 2 - _interp_r(inner, yy) ** 2 for yy in ys]))])
    stations = dict(throat=(float(_interp_r(outer, y_throat)), y_throat), hub=hub, arm=e_arm, apex=(float(apex[0]), float(apex[1])), sep=(float(_interp_r(flow_a, y_sep)), y_sep),
                    x0=cross[0], x1=cross[1], i0=(float(r_f0), STRUT_FEED_Y), orifice=(float(leaf_u[0]), float(leaf_exit[0])),
                    roof=(float(_interp_r(flow_a, y_inj_roof)), y_inj_roof), hin=core.hdr_in, hout=core.hdr_out)
    return ScramjetDesign(
        shock_deg=beta, y_lip=y_lip, y_tip=y_tip, inner=inner, outer=outer, casing=casing, air=air, body=body,
        bore=bore, coolant=coolant, sheet_zones=zones, tubes={k: [(float(a), float(b)) for a, b in v] for k, v in tubes.items()}, core=core,
        strut=strut, inlet=inlet,
        stations={k: (float(v[0]), float(v[1])) for k, v in stations.items()}, n=n)


def _mirror(half):
    """Close a half-polygon that starts and ends on the axis by mirroring it
    across r = 0, so the revolved SDF has no false boundary on the axis."""
    return [tuple(p) for p in half] + [(-r, y) for r, y in reversed(half[1:-1])]


def _frustum_area(profile, y_lo, y_hi):
    """Lateral area (mm²) of a revolved profile [(r, y)] between two heights."""
    a = 0.0
    for (r0, y0), (r1, y1) in zip(profile[:-1], profile[1:]):
        lo, hi = max(min(y0, y1), y_lo), min(max(y0, y1), y_hi)
        if hi <= lo:
            continue
        ra, rb = np.interp([lo, hi], sorted([y0, y1]), [r0, r1] if y0 < y1 else [r1, r0])
        a += math.pi * (ra + rb) * math.hypot(rb - ra, hi - lo)
    return a


# ── First-order estimate ─────────────────────────────────────────────────────
H2_STOICH_FA = 0.0292        # stoichiometric hydrogen-air fuel/air mass ratio
CP_H2 = 14.3e3               # J/kg/K, about constant over 50-900 K
CP_AIR_HOT = 1200.0          # J/kg/K, air near 1700 K
PR_AIR, PR_H2 = 0.72, 0.70
K_WALL = 300.0               # W/m/K, GRCop-42-like copper alloy
CORE_FILL = 0.85             # share of the core's volume that is lattice (the rest: caps, skins, headers)
CORE_P_RATIO = 20.0          # static pressure in the core over free stream (a Mach 6 inlet's compression)
CORE_TORTUOSITY = 1.3        # a particle's path through the lattice over the core's thickness
GYROID_WALL_K = 1.53         # mean |grad G| on the gyroid's zero set, per unit k = 2 pi / period
LEVEL_PER_T = math.pi * GYROID_WALL_K   # gyroid level L = LEVEL_PER_T * sheet / period


def lattice_level(cell: float, sheet: float | None = None) -> float:
    """The gyroid level (half-thickness of the wall in field units, |G| < L)
    that makes a `sheet`-mm wall (SHEET_T by default) in a lattice of period `cell`."""
    return LEVEL_PER_T * (SHEET_T if sheet is None else sheet) / cell


@functools.lru_cache(maxsize=None)
def _gyroid_stats(level_h2: float, level_air: float) -> tuple:
    """(area_h2, phi_h2, area_air, phi_air) of the gyroid with hydrogen
    where G > level_h2 and air where G < -level_air, found by sampling one
    period: `area` is one fluid's wetted area per unit volume in units of k
    (so area * k per mm, k = 2 pi / period), `phi` its volume fraction."""
    n = 96
    x = (np.arange(n) + 0.5) * 2.0 * math.pi / n
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    g = np.sin(X) * np.cos(Y) + np.sin(Y) * np.cos(Z) + np.sin(Z) * np.cos(X)
    gx = np.cos(X) * np.cos(Y) - np.sin(Z) * np.sin(X)
    gy = -np.sin(X) * np.sin(Y) + np.cos(Y) * np.cos(Z)
    gz = -np.sin(Y) * np.sin(Z) + np.cos(Z) * np.cos(X)
    mag = np.sqrt(gx * gx + gy * gy + gz * gz)
    eps = 0.08
    area_h = float((mag * (np.abs(g - level_h2) < eps)).mean() / (2.0 * eps))
    area_a = float((mag * (np.abs(g + level_air) < eps)).mean() / (2.0 * eps))
    return area_h, float((g > level_h2).mean()), area_a, float((g < -level_air).mean())


def grade_weight(s):
    """How fine the lattice is at a fraction `s` of the way down the core
    (0 the hot top face, 1 the cold bottom face): 1 fine, 0 coarse."""
    t = np.clip((np.asarray(s, float) - 0.15) / 0.7, 0.0, 1.0)
    return 1.0 - t * t * (3.0 - 2.0 * t)


def core_layers(core: CoreSpec, n_layers: int = 12) -> list:
    """The core cut into equal-volume layers from the hot face down, each
    with the lattice it has there: dict(cell, level, area_h / area_a (each
    fluid's wetted area per mm³), phi_h / phi_a (each fluid's fraction), vol
    (mm³)). The air's side of the wall thickens towards the bottom face."""
    vol = math.pi * (core.r_out ** 2 - core.r_in ** 2) * core.t_vert * CORE_FILL
    t_perp = core.t_vert / math.sqrt(1.0 + core.slope ** 2)
    out = []
    for i in range(n_layers):
        s = (i + 0.5) / n_layers
        g = float(grade_weight(s))
        k = 2.0 * math.pi * (g / CELL_HOT + (1.0 - g) / CELL_COLD)       # the field's blended wavenumber
        lvl = g * lattice_level(CELL_HOT) + (1.0 - g) * lattice_level(CELL_COLD)
        t = min(max((1.0 - s) * t_perp / CHOKE_BAND, 0.0), 1.0)           # height above the bottom face
        u = min(max(s * t_perp / OPEN_BAND, 0.0), 1.0)                    # depth under the top face
        opened = AIR_OPEN * (1.0 - u * u * (3.0 - 2.0 * u))
        lvl_air = lvl - opened + AIR_CHOKE * (1.0 - t * t * (3.0 - 2.0 * t))
        area_h, phi_h, area_a, phi_a = _gyroid_stats(round(lvl + opened, 2), round(lvl_air, 2))
        out.append(dict(cell=2.0 * math.pi / k, level=lvl, area_h=area_h * k, phi_h=phi_h, area_a=area_a * k,
                        phi_a=phi_a, vol=vol / n_layers))
    return out


def strut_flow_split(geo: ScramjetDesign) -> list:
    """The share of a strut's hydrogen each of its leaves passes. The tree is
    symmetric to the fork, so the shares differ only by the leaves' lengths
    (the sloped trailing edge cuts them at different heights): laminar
    Poiseuille flow in equal bores, so a leaf's share goes as 1 / length."""
    st = geo.strut
    tr = st.tree
    fork = sum(tr["width"] / 2.0 ** (k + 2) / math.tan(math.radians(tr["branch_angle_deg"])) for k in range(tr["levels"]))
    lengths = np.array([st.y_root - fork - y for y in st.leaf_exit_y])
    w = 1.0 / lengths
    return [float(x) for x in w / w.sum()]


def _mu_air(T):
    return 1.716e-5 * (T / 273.15) ** 1.5 * (273.15 + 110.4) / (T + 110.4)


def _mu_h2(T):
    return 8.9e-6 * (T / 300.0) ** 0.68


def _choke_mach(phi: float, gamma: float = 1.4) -> float:
    """The duct Mach number (subsonic) at which a passage of `phi` times the
    duct's area is choked: isentropic area ratio A/A* = 1 / phi."""
    lo, hi = 1e-6, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        ratio = (1.0 / mid) * ((2.0 + (gamma - 1.0) * mid * mid) / (gamma + 1.0)) ** ((gamma + 1.0) / (2.0 * (gamma - 1.0)))
        lo, hi = (mid, hi) if ratio > 1.0 / phi else (lo, mid)
    return 0.5 * (lo + hi)


def _nusselt(re, pr, heating_exp):
    """Dittus-Boelter when turbulent, 4.36 (constant flux) when laminar,
    blended between Re 2300 and 4000."""
    turb = 0.023 * re ** 0.8 * pr ** heating_exp
    t = min(max((re - 2300.0) / 1700.0, 0.0), 1.0)
    return (1.0 - t) * 4.36 + t * turb


def precool_estimate(geo: ScramjetDesign, mach: float = MACH, altitude_m: float = 25000.0,
                     equivalence: float = 1.0, t_h2_in: float = 100.0, wall_flux_mw_m2: float = 1.0,
                     t_limit: float = 1000.0, comb_flux_mw_m2: float = 0.8) -> dict:
    """First-order heat balance (not a CFD result). Every assumption:

    * Standard atmosphere at `altitude_m` (isothermal 216.65 K above 11 km),
      flight at `mach`. Full capture: the lip is on the shock, so the inlet
      swallows the free-stream tube of radius R_LIP.
    * The air reaching the precooler is at its adiabatic-wall (recovery)
      temperature, T (1 + r (gamma-1)/2 M²) with r = Pr^(1/3): the inlet
      slows it but doesn't change its stagnation enthalpy.
    * Hydrogen at the equivalence ratio, entering at `t_h2_in`; cp constant.
    * The spike and the cowl's internal wall, lip to the core, take
      `wall_flux_mw_m2` uniformly (regenerative load); the wall below the
      core (isolator, combustor, nozzle) takes `comb_flux_mw_m2`, through
      the jackets the hydrogen runs last (cowl layer B down, the crossover
      tubes, then layer A up to the injectors).
    * Precooler: the gyroid core. It is cut into equal-volume layers from
      the hot face to the cold one (the grade), each with its own cell,
      wall, wetted area per volume and fluid fractions, found by sampling
      the gyroid (`_gyroid_stats`); CORE_FILL of the core is lattice. The
      air passes through one labyrinth at the free-flow area of the layer
      (the annulus times its air fraction); Nusselt is Dittus-Boelter
      (Pr^0.3, cooling) when turbulent and 4.36 when laminar, on the
      hydraulic diameter 4 phi / area. The hydrogen goes through the other
      labyrinth, across a stream tube of 2 pi r_mean times the core's
      normal thickness times its fraction (Pr^0.4, heating). The wall (one
      sheet, `SHEET_T`, in copper) is a thin fin of a quarter period either
      side, and adds its conduction resistance. Effectiveness from NTU for
      cross-flow with both streams unmixed (the real arrangement is nearer
      counter-flow, so this is conservative).
    * Pressure drop (air side): Darcy-Weisbach on each layer with Blasius
      friction (laminar 64/Re), over CORE_TORTUOSITY times the layer's
      thickness, plus a sudden contraction and expansion at the faces,
      where the free area is smallest (the exit face is a solid cone with
      small holes, for printing). Added up as a loss coefficient K in duct
      dynamic heads, then turned into a pressure with the duct's own
      dynamic pressure: the static pressure in the core is CORE_P_RATIO
      times the free stream's, the air is at its recovery temperature, and
      continuity fixes its velocity. It is an incompressible estimate, so
      it also reports the Mach number in the labyrinth and the duct Mach at
      which its narrowest layer chokes: it shows when the estimate stops
      being fair.
    * Order: spike, then precooler, then cowl, then combustor and nozzle, then injection.
    """
    T = 216.65
    p = 22632.1 * math.exp(-9.80665 * (altitude_m - 11000.0) / (287.05 * T))
    rho = p / (287.05 * T)
    V = mach * math.sqrt(1.4 * 287.05 * T)
    a_cap = math.pi * (R_LIP * 1e-3) ** 2
    m_air = rho * V * a_cap
    m_h2 = equivalence * H2_STOICH_FA * m_air
    t0 = T * (1 + 0.2 * mach * mach)
    t_aw = T * (1 + PR_AIR ** (1 / 3) * 0.2 * mach * mach)
    c_air, c_h2 = m_air * CP_AIR_HOT, m_h2 * CP_H2
    # Regenerative loads.
    core = geo.core
    q = wall_flux_mw_m2 * 1e6
    a_spike = _frustum_area(geo.inner, core.y_top(core.r_in), geo.y_tip) * 1e-6
    a_cowl = _frustum_area(geo.outer, core.y_top(core.r_out), geo.y_lip) * 1e-6
    a_comb = _frustum_area(geo.outer, 0.0, core.y_bot(core.r_out)) * 1e-6
    q_spike, q_cowl, q_comb = q * a_spike, q * a_cowl, comb_flux_mw_m2 * 1e6 * a_comb
    t1 = t_h2_in + q_spike / c_h2
    # Precooler.
    layers = core_layers(core)
    a_duct = math.pi * ((core.r_out * 1e-3) ** 2 - (core.r_in * 1e-3) ** 2)
    r_mean = 0.5 * (core.r_out + core.r_in) * 1e-3
    t_norm = core.t_vert * math.cos(math.radians(CORE_DEG)) * 1e-3
    mu_a, mu_h = _mu_air(t_aw), _mu_h2(t1 + 150.0)
    k_a = mu_a * CP_AIR_HOT / PR_AIR
    k_h = mu_h * CP_H2 / PR_H2
    rho_core = CORE_P_RATIO * p / (287.05 * t_aw)
    ua = area_tot = k_loss = 0.0
    rows = []
    for ly in layers:
        v_l = ly["vol"] * 1e-9
        a_air, a_h2 = ly["area_a"] * 1e3 * v_l, ly["area_h"] * 1e3 * v_l     # each side's wetted area (m²)
        area = 0.5 * (a_air + a_h2)                        # the wall between them
        dh_a = 4.0 * ly["phi_a"] / (ly["area_a"] * 1e3)
        dh_h = 4.0 * ly["phi_h"] / (ly["area_h"] * 1e3)
        re_a = (m_air / (a_duct * ly["phi_a"])) * dh_a / mu_a
        h_a = _nusselt(re_a, PR_AIR, 0.3) * k_a / dh_a
        a_flow_h = 2.0 * math.pi * r_mean * t_norm * ly["phi_h"]
        re_h = (m_h2 / a_flow_h) * dh_h / mu_h
        h_h = _nusselt(re_h, PR_H2, 0.4) * k_h / dh_h
        l_fin = 0.25 * ly["cell"] * 1e-3
        t_w = SHEET_T * 1e-3
        etas = []
        for h in (h_a, h_h):
            m = math.sqrt(2.0 * h / (K_WALL * t_w))
            etas.append(math.tanh(m * l_fin) / (m * l_fin))
        ua += area / (1.0 / (etas[0] * h_a) + t_w / K_WALL + 1.0 / (etas[1] * h_h))
        area_tot += area
        rows.append((h_a, h_h, re_a, re_h, dh_a))
        # Pressure drop through the layer, in duct dynamic heads (the
        # velocity in the layer is the duct's over its air fraction).
        f = 64.0 / re_a if re_a < 2300.0 else 0.316 * re_a ** -0.25
        length = CORE_TORTUOSITY * (core.t_vert / len(layers)) * 1e-3
        k_loss += f * length / dh_a / ly["phi_a"] ** 2

    phi_in, phi_out = layers[0]["phi_a"], layers[-1]["phi_a"]
    k_loss += 0.5 * (1.0 - phi_in) / phi_in ** 2 + (1.0 - phi_out) ** 2 / phi_out ** 2
    phi_mean = float(np.mean([ly["phi_a"] for ly in layers]))
    phi_min = min(ly["phi_a"] for ly in layers)
    v_duct = m_air / (rho_core * a_duct)
    q_duct = 0.5 * rho_core * v_duct ** 2
    dp = k_loss * q_duct
    v_core = v_duct / phi_mean
    c_min, c_max = min(c_air, c_h2), max(c_air, c_h2)
    cr, ntu = c_min / c_max, ua / c_min
    eff = 1.0 - math.exp((1.0 / cr) * ntu ** 0.22 * (math.exp(-cr * ntu ** 0.78) - 1.0))
    q_pc = eff * c_min * (t_aw - t1)
    t2 = t1 + q_pc / c_h2
    t3 = t2 + q_cowl / c_h2
    t4 = t3 + q_comb / c_h2
    load = q_spike + q_pc + q_cowl + q_comb
    sink = c_h2 * (t_limit - t_h2_in)
    p_core = rho_core * 287.05 * t_aw
    return dict(rho=rho, V=V, p=p, m_air=m_air, m_h2=m_h2, t0=t0, t_aw=t_aw, a_cap_mm2=a_cap * 1e6,
                q_spike_kw=q_spike / 1e3, q_cowl_kw=q_cowl / 1e3, q_comb_kw=q_comb / 1e3, q_pc_kw=q_pc / 1e3, load_kw=load / 1e3,
                sink_kw=sink / 1e3, margin=sink / load, dT_air=q_pc / c_air, dT_h2_pc=q_pc / c_h2,
                t_h2=(t_h2_in, t1, t2, t3, t4), h_air=float(np.mean([r[0] for r in rows])),
                h_h2=float(np.mean([r[1] for r in rows])), re_air=rows[0][2], re_h2=rows[0][3],
                d_h_mm=float(np.mean([r[4] for r in rows])) * 1e3, ntu=ntu, eff=eff, ua=ua,
                area_air_cm2=area_tot * 1e4, area_h2_cm2=area_tot * 1e4, max_air_drop=sink / c_air,
                per_channel_g_s=m_h2 / geo.n * 1e3, dp_air_kpa=dp / 1e3, p_core_kpa=p_core / 1e3,
                dp_frac=dp / p_core, k_loss=k_loss, v_core=v_core, mach_duct=v_duct / math.sqrt(1.4 * 287.05 * t_aw),
                mach_core=v_core / math.sqrt(1.4 * 287.05 * t_aw), mach_choke=_choke_mach(phi_min),
                phi_air=phi_mean, phi_min=phi_min, layers=layers)


# ── Geometry ─────────────────────────────────────────────────────────────────

def _np_polygon(px, py, verts):
    """Signed distance (numpy, vectorised) to a closed polygon."""
    v = np.asarray(verts, float)
    d = (px - v[0, 0]) ** 2 + (py - v[0, 1]) ** 2
    s = np.ones_like(px)
    for i in range(len(v)):
        vi, vj = v[i], v[i - 1]
        ex, ey = vj - vi
        wx, wy = px - vi[0], py - vi[1]
        t = np.clip((wx * ex + wy * ey) / (ex * ex + ey * ey), 0.0, 1.0)
        d = np.minimum(d, (wx - ex * t) ** 2 + (wy - ey * t) ** 2)
        c1, c2, c3 = py >= vi[1], py < vj[1], ex * wy > ey * wx
        s = np.where((c1 & c2 & c3) | (~c1 & ~c2 & ~c3), -s, s)
    return s * np.sqrt(d)


def _np_polygon_near(px, py, verts, h, pad=3.0):
    """`_np_polygon`, computed only on the polygon's bounding box and `pad` mm
    round it; beyond, pad plus the distance to that window, which is a lower
    bound on the true distance. (px, py are the grid's meshgrid, spacing h.)"""
    v = np.asarray(verts, float)
    x0, x1 = v[:, 0].min() - pad, v[:, 0].max() + pad
    y0, y1 = v[:, 1].min() - pad, v[:, 1].max() + pad
    xs, ys = px[:, 0], py[0, :]
    i0, i1 = np.searchsorted(xs, x0), np.searchsorted(xs, x1)
    j0, j1 = np.searchsorted(ys, y0), np.searchsorted(ys, y1)
    dx = np.maximum(np.maximum(x0 - xs, xs - x1), 0.0)[:, None]
    dy = np.maximum(np.maximum(y0 - ys, ys - y1), 0.0)[None, :]
    out = pad + np.hypot(dx, dy) + 0.0 * px
    out[i0:i1, j0:j1] = _np_polygon(px[i0:i1, j0:j1], py[i0:i1, j0:j1], verts)
    return out


def _np_polyline(px, py, verts):
    """Distance (numpy, vectorised) to an open polyline."""
    v = np.asarray(verts, float)
    d = np.full_like(px, np.inf)
    for a, b in zip(v[:-1], v[1:]):
        ex, ey = b - a
        wx, wy = px - a[0], py - a[1]
        t = np.clip((wx * ex + wy * ey) / (ex * ex + ey * ey), 0.0, 1.0)
        d = np.minimum(d, (wx - ex * t) ** 2 + (wy - ey * t) ** 2)
    return np.sqrt(d)


@ti.func
def _smoothstep(e0: ti.f32, e1: ti.f32, x: ti.f32) -> ti.f32:
    t = ti.math.clamp((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


@ti.func
def _gyroid(s: ti.math.vec3) -> ti.f32:
    return ti.sin(s.x) * ti.cos(s.y) + ti.sin(s.y) * ti.cos(s.z) + ti.sin(s.z) * ti.cos(s.x)


# The lattice core's constants, shared by the parts, the seal and the scan.
CORE_LEVEL_HOT = lattice_level(CELL_HOT)
CORE_LEVEL_COLD = lattice_level(CELL_COLD)
CORE_BIAS = 1.6 + max(CORE_LEVEL_HOT, CORE_LEVEL_COLD)      # > max|G| + level: what the caps and plugs ease off to
CORE_GUARD = 1.0             # the lattice is evaluated this far outside the core (and its duct)


@ti.data_oriented
class _Seal:
    """Plugs that fill the core's closed cells with wall.

    A gyroid clipped to an annulus, capped at its faces and meeting two
    headers can leave a pocket of one fluid with no way out: trapped
    unfused powder, and dead volume to the flow. Which pockets appear
    depends on every dimension, so they're found at build time
    (`_seal_closed_cells`) and each is plugged: inside a sphere round it,
    that fluid's side of the field is capped at 0 (mid-wall), easing off
    over `band` outside it. The other fluid is untouched. (The same idea as
    `_Seal` in example_heat_exchanger.py.)

    The plugs are runtime data (a small Taichi field), so the scan can
    re-check the sealed field without recompiling.
    """

    MAX = 400

    def __init__(self, bias: float, band: float = 1.5):
        self.bias, self.band = bias, band
        self.sphere = ti.Vector.field(4, ti.f32, shape=self.MAX)   # centre, radius
        self.sign = ti.field(ti.f32, shape=self.MAX)               # +1 a hydrogen pocket, -1 an air one
        self.count = ti.field(ti.i32, shape=())
        self.plugs: list = []

    def set(self, plugs):
        if len(plugs) > self.MAX:
            raise RuntimeError(f"{len(plugs)} sealed cells to plug; at most {self.MAX}")
        self.plugs = list(plugs)
        sph = np.zeros((self.MAX, 4), np.float32)
        sgn = np.zeros(self.MAX, np.float32)
        for i, (x, y, z, r, sign) in enumerate(self.plugs):
            sph[i], sgn[i] = (x, y, z, r), sign
        self.sphere.from_numpy(sph)
        self.sign.from_numpy(sgn)
        self.count[None] = len(self.plugs)

    def lipschitz(self) -> float:
        return 1.5 * self.bias / self.band

    @ti.func
    def apply(self, q: ti.math.vec3, val: ti.f32) -> ti.f32:
        for i in range(self.count[None]):
            c = self.sphere[i]
            d = (q - ti.Vector([c.x, c.y, c.z])).norm() - c.w
            # sign +1: min(val, cap); sign -1: max(val, -cap). Branch-free,
            # since this is inlined wherever the field is.
            sg = self.sign[i]
            val = sg * ti.min(sg * val, self.bias * _smoothstep(0.0, self.band, d))
        return val


@ti.data_oriented
class Meridian:
    """The design's 2D fields, baked once on a grid in the meridional plane
    (h = 0.1 mm) and read back bilinearly: `rad` holds, over (r, y), signed
    distances to polygons of revolution: the body, the air, the axisymmetric
    hydrogen (bore and both headers), each header's diamond alone, the wall
    jackets' cavities and the zones of them the gyroid sheet runs in; `sec` holds, over (u, y), a sector's mid-plane,
    the distance to the discrete channels' centrelines (star arms and
    crossovers); `sec_strut` holds, over (u, y), a strut's mid-plane (its
    outline's signed distance and its feed's centreline distance),
    `sec_inlet` the inlet's (its pylon's outline and the centreline distance of
    its bore and conduit) and `sec_tap` the tap's centreline distance. A few loads replace about a hundred unrolled
    polygon edges per part, which is what kept the kernel's compile time
    down."""

    def __init__(self, geo: ScramjetDesign, h: float = 0.1):
        self.h = h
        self.y0 = -2.0
        r_max = max(r for r, _ in geo.casing) + 2.0
        self.nx = int(math.ceil(r_max / h)) + 1
        self.ny = int(math.ceil((geo.y_tip + 2.0 - self.y0) / h)) + 1
        self.rad = ti.Vector.field(7, ti.f32, shape=(self.nx, self.ny))
        self.sec = ti.field(ti.f32, shape=(self.nx, self.ny))
        self.sec_strut = ti.Vector.field(2, ti.f32, shape=(self.nx, self.ny))
        self.sec_inlet = ti.Vector.field(2, ti.f32, shape=(self.nx, self.ny))
        self.sec_tap = ti.field(ti.f32, shape=(self.nx, self.ny))
        self.axes = ti.Vector.field(2, ti.f32, shape=2)           # the two fittings' axes (x, z)
        # Every field is allocated before the first write: one SNode tree. (The
        # strut's tree writes its levels when it is built, so it is built
        # here, after the allocations and before the writes.)
        self.seal = _Seal(CORE_BIAS)
        self.fractal = PlanarFractal(**geo.strut.tree)
        r = np.arange(self.nx) * h
        y = self.y0 + np.arange(self.ny) * h
        R, Y = np.meshgrid(r, y, indexing="ij")
        d_in = _np_polygon(R, Y, geo.core.diamond(geo.core.hdr_in))
        d_out = _np_polygon(R, Y, geo.core.diamond(geo.core.hdr_out))
        hydrogen = np.minimum(np.minimum(_np_polygon(R, Y, _mirror(geo.bore)), d_in), d_out)
        cool = np.minimum.reduce([_np_polygon_near(R, Y, p, h) for p in geo.coolant.values()])
        zone = np.minimum.reduce([_np_polygon_near(R, Y, p, h) for p in geo.sheet_zones.values()])
        rad = np.stack([_np_polygon(R, Y, _mirror(geo.body)), _np_polygon(R, Y, geo.air), hydrogen, d_in, d_out, cool,
                        zone], axis=-1)
        sec = np.minimum.reduce([_np_polyline(R, Y, c) for c in geo.tubes.values()])
        il = geo.inlet
        stub = [(il.stub[0], il.stub[1]), (il.stub[0], STUB_TOP + 1.0)]
        self.sec_strut.from_numpy(np.stack([_np_polygon_near(R, Y, geo.strut.outline, h),
                                            _np_polyline(R, Y, geo.strut.feed)], axis=-1).astype(np.float32))
        self.sec_inlet.from_numpy(np.stack([_np_polygon_near(R, Y, il.pylon, h),
                                            np.minimum(_np_polyline(R, Y, stub), _np_polyline(R, Y, il.conduit))],
                                           axis=-1).astype(np.float32))
        self.sec_tap.from_numpy(np.minimum(_np_polyline(R, Y, stub), _np_polyline(R, Y, il.tap)).astype(np.float32))
        self.axes.from_numpy(np.array([[il.stub[0] * math.cos(il.theta), il.stub[0] * math.sin(il.theta)],
                                       [il.stub[0] * math.cos(il.tap_theta), il.stub[0] * math.sin(il.tap_theta)]], np.float32))
        self.rad.from_numpy(rad.astype(np.float32))
        self.sec.from_numpy(sec.astype(np.float32))

    @ti.func
    def _at(self, f: ti.template(), x: ti.f32, y: ti.f32):
        """Bilinear sample of f at (x, y); outside the grid, the clamped
        sample plus the distance to the grid (every shape lies at least
        2 mm inside it, so this stays a lower bound)."""
        gx = x / self.h
        gy = (y - self.y0) / self.h
        cx = ti.math.clamp(gx, 0.0, self.nx - 1.001)
        cy = ti.math.clamp(gy, 0.0, self.ny - 1.001)
        i, j = ti.i32(cx), ti.i32(cy)
        fx, fy = cx - i, cy - j
        v = (f[i, j] * (1.0 - fx) + f[i + 1, j] * fx) * (1.0 - fy) + (f[i, j + 1] * (1.0 - fx) + f[i + 1, j + 1] * fx) * fy
        return v + ti.Vector([gx - cx, gy - cy]).norm() * self.h


_AIR, _HYDROGEN, _STRUCTURE = range(3)
_CUTS = {None: 0, "quarter": 1, "half": 2}


@ti.data_oriented
class ScramjetPart(GeometryObject):
    """One of the three parts, all read off the same fields so that they
    tile space without overlapping. The air is the flowpath less the
    lattice's walls and hydrogen; the hydrogen is the channels, headers and
    bore plus the lattice's other side, less the air, inside the body; the
    structure is the body less both."""

    direct_sdf = True

    def __init__(self, part: int, geo: ScramjetDesign, meridian: Meridian, cut="quarter", **kwargs):
        super().__init__(**kwargs)
        if cut not in _CUTS:
            raise ValueError(f"cut must be one of {sorted(map(str, _CUTS))}")
        self.part, self.geo, self.cut = part, geo, _CUTS[cut]
        self.meridian = meridian
        self.center = ti.Vector([0.0, 0.0, 0.0])
        self.ch_r = CHANNEL_R
        self.sector = 2.0 * math.pi / geo.n
        # The lattice core.
        c = geo.core
        self.slope = c.slope
        self.cs = 1.0 / math.sqrt(1.0 + c.slope * c.slope)          # cos of the faces' angle
        self.y_top_out, self.r_out, self.t_vert = c.y_top_out, c.r_out, c.t_vert
        self.t_perp = c.t_vert * self.cs
        self.k_hot, self.k_cold = 2.0 * math.pi / CELL_HOT, 2.0 * math.pi / CELL_COLD
        self.lv_hot, self.lv_cold = CORE_LEVEL_HOT, CORE_LEVEL_COLD
        self.bias = CORE_BIAS
        self.hdr_y = (c.hdr_in[1], c.hdr_out[1])
        self.seal = meridian.seal
        # A bound on |grad v|: the gyroid (|grad G| <= 1.73), through the
        # grade's warp of the coordinates (k varies by dk a mm, at most 36 mm
        # from the origin), the skin's ramp on |G| <= 1.5, the caps.
        self.q0 = ti.Vector([0.0, 0.5 * (c.y_top(c.r_in) + c.y_bot(c.r_out)), 0.0])    # the lattice's origin
        dk = (self.k_hot - self.k_cold) * 1.5 / (0.7 * self.t_perp)
        self.inv_lip = 1.0 / (1.73 * (self.k_hot + 36.0 * dk) + 1.5 * 1.5 / CORE_SKIN
                              + 1.5 * self.bias / CORE_CAP_BAND + 1.5 * AIR_CHOKE / CHOKE_BAND
                              + self.seal.lipschitz())
        # The wall jackets: a gyroid sheet in each cavity, thicker where the
        # heat flux peaks (the lip, the throat and the injector station).
        st = geo.strut
        self.st = (st.r_m, st.y_root, st.half_t, st.r_feed)
        # Boxes the expensive features sit in. Outside them a feature is replaced by its distance to
        # the box (a lower bound), so the code is skipped, not the geometry.
        self.g_strut = (st.y_tip - 2.0, max(y for _, y in st.outline) + 1.0, max(u for u, _ in st.outline) + 1.0)
        self.g_inlet = max(geo.inlet.conduit[1][1] + 8.0, STUB_TOP + 6.0)
        self.g_ext = (FLANGE_R_IN - 3.0, STUB_TOP + 3.0)
        self.g_chan = (geo.stations["arm"][1] - 4.0, geo.stations["hub"][1] + 3.0, -1.0, geo.stations["x1"][1] + 3.0)
        il = geo.inlet
        self.inl = (math.cos(il.theta), math.sin(il.theta), il.r_c, il.half_t, math.cos(il.tap_theta), math.sin(il.tap_theta), il.stub[0])
        self.k_jacket = 2.0 * math.pi / JACKET_CELL
        self.lv_thin, self.lv_thick = (lattice_level(JACKET_CELL, t) for t in JACKET_SHEET)
        self.hot = ((geo.y_lip - 3.0, 10.0), (geo.stations["throat"][1], 12.0), (geo.stations["i0"][1], 12.0))
        self.inv_lip_j = 1.0 / (1.73 * self.k_jacket + 0.1)
        # The airflow's temperature, for its colour: hot at the inlet, cooled across the core, hot again under the struts.
        e_ = precool_estimate(geo)
        c_ = geo.core
        self.temps = (e_["t_aw"], e_["t_aw"] - e_["dT_air"], T_COMBUSTION)
        self.t_ys = (c_.y_top(c_.r_in), c_.y_bot(c_.r_out), geo.strut.y_tip + 2.0)
        self.y_jacket = (geo.y_lip, c_.y_top(c_.r_in))      # the jackets' run: the lip to the core's top
        self.dT_wall = JACKET_COOL * e_["dT_air"]
        if part == _AIR:
            R, y0, y1 = max(r for r, _ in geo.air), -0.5, geo.y_lip + 1.0
        elif part == _HYDROGEN:
            R, y0, y1 = max(max(r for r, _ in geo.casing), geo.inlet.stub[0] + STUB_R), -0.5, geo.bore[-1][1] + 0.5
        else:
            R, y0, y1 = max(R_FLANGE, max(r for r, _ in geo.casing)), -0.5, geo.y_tip + 0.5
        self.bounds_min = (-R - 0.5, y0, -R - 0.5)
        self.bounds_max = (R + 0.5, y1, R + 0.5)

    def aabb_hint(self):
        return self.bounds_min, self.bounds_max

    @ti.func
    def _core_field(self, q: ti.math.vec3, r: ti.f32, rad):
        """(v, level, kv, level_air) at q: the lattice's partition field
        (v < -level_air is air, v > level hydrogen, else wall), the wall's
        half-thickness on the hydrogen's side and on the air's, and the
        signed distance to the core's faces (< 0 inside).

        One gyroid, graded: its coordinates are scaled by a wavenumber that
        goes from fine at the hot top face to coarse at the cold bottom one
        (a smooth warp, so no pockets form where the grade changes the way
        they do when two lattices are blended). It fades to wall against
        the duct's walls (`CORE_SKIN`); the hydrogen is capped to wall
        `CORE_CAP` short of each face, so it can't open into the duct; and towards the bottom face the air's side of the wall
        thickens (`AIR_CHOKE`), squeezing the air into thin tubes that open
        in the face. That matters for printing: a thin sheet cut off by a
        face that looks down ends in a knife edge with nothing under it, so
        the face has to be a solid cone with small holes in it, not a lattice
        cut open.
        """
        top = self.y_top_out + (self.r_out - r) * self.slope
        kv_top = (q.y - top) * self.cs
        kv = ti.max(kv_top, (top - self.t_vert - q.y) * self.cs)
        v = 0.0
        level = 1.0
        level_air = 1.0
        if kv < CORE_GUARD and rad[1] < CORE_GUARD:
            s = ti.math.clamp(-kv_top / self.t_perp, 0.0, 1.0)
            fine = 1.0 - _smoothstep(0.15, 0.85, s)
            g = _gyroid((q - self.q0) * ti.math.mix(self.k_cold, self.k_hot, fine))
            level = ti.math.mix(self.lv_cold, self.lv_hot, fine)
            # Shift the wall at the top face towards the hydrogen: the air's
            # passages open wide where it enters, and the wall thins a little there (`INLET_THIN`).
            opened = AIR_OPEN * (1.0 - _smoothstep(0.0, OPEN_BAND, -kv_top))
            level = level + opened - INLET_THIN * (1.0 - _smoothstep(0.0, OPEN_BAND, -kv_top))
            level_air = level - 2.0 * opened + AIR_CHOKE * (1.0 - _smoothstep(0.0, CHOKE_BAND, (q.y - (top - self.t_vert)) * self.cs))
            v = g * _smoothstep(0.0, CORE_SKIN, -rad[1])
            v = ti.min(v, self.bias * _smoothstep(CORE_CAP, CORE_CAP + CORE_CAP_BAND, -kv))
            v = self.seal.apply(q, v)
        return ti.Vector([v, level, kv, level_air])

    @ti.func
    def _jacket_level(self, y: ti.f32) -> ti.f32:
        """The jackets' sheet, in gyroid level units, at height y."""
        w = 0.0
        for i in ti.static(range(len(self.hot))):
            u = (y - self.hot[i][0]) / self.hot[i][1]
            w = ti.max(w, 1.0 / (1.0 + u * u + u * u * u * u))      # a bump near 1 at the hot spot, falling as 1/u^4
        return self.lv_thin + (self.lv_thick - self.lv_thin) * w

    @ti.func
    def _jacket(self, q: ti.math.vec3, rad, sleeve: ti.f32):
        """Signed distance to the hydrogen in the wall jackets: a cavity
        (rad[5]) less the gyroid sheet inside it (where rad[6], the sheet's
        zone, allows: the uniform layers, so no pockets form at the roofs
        and in the thin chamber)."""
        cj = rad[5]
        d = cj
        if cj < CORE_GUARD:
            g = _gyroid(q * self.k_jacket)
            sheet = ti.max((ti.abs(g) - self._jacket_level(q.y)) * self.inv_lip_j, rad[6])
            d = ti.max(cj, -sheet)
        return ti.max(d, -sleeve)                 # not through the inlet conduit's sleeve

    @ti.func
    def get_material(self, p: ti.math.vec3) -> Material:
        """The airflow is coloured by its temperature (`FLAME`): the recovery temperature at
        the inlet, cooled across the precooler core, then hot again under the struts, where
        the fuel has burnt (T_COMBUSTION, schematic). The other parts have one material."""
        mat = self.material
        if ti.static(self.part == _AIR):
            t_cool = _smoothstep(self.t_ys[0], self.t_ys[1], p.y)             # 0 above the core, 1 under it
            t_burn = _smoothstep(self.t_ys[2], self.t_ys[1] - 4.0, p.y)       # 1 above the struts, 0 under them
            kelvin = ti.math.mix(self.temps[0], self.temps[1], t_cool)
            # The inner and outer jackets pre-condition the air: it is cooler at the walls from the lip down, before the core.
            rad = self.meridian._at(self.meridian.rad, ti.sqrt(p.x * p.x + p.z * p.z), p.y)
            near_wall = 1.0 - _smoothstep(0.0, JACKET_BL, -rad[1])
            along = _smoothstep(self.y_jacket[0], self.y_jacket[1], p.y)
            kelvin = kelvin - self.dT_wall * near_wall * along * (1.0 - t_cool)
            kelvin = ti.math.mix(self.temps[2], kelvin, t_burn)
            col = ti.Vector([FLAME[0][1][0], FLAME[0][1][1], FLAME[0][1][2]])
            for i in ti.static(range(len(FLAME) - 1)):
                f = ti.math.clamp((kelvin - FLAME[i][0]) / (FLAME[i + 1][0] - FLAME[i][0]), 0.0, 1.0)
                col = ti.math.mix(col if i == 0 else col, ti.Vector(list(FLAME[i + 1][1])), f) if i == 0 else \
                    ti.math.mix(col, ti.Vector(list(FLAME[i + 1][1])), f)
            mat = Material(color=col, alpha=AIR_ALPHA, metallic=0.0, roughness=0.0, ior=1.0, emissivity=AIR_GLOW, radiance=col)
        return mat

    @ti.func
    def _capsule(self, p: ti.math.vec3, a: ti.math.vec3, b: ti.math.vec3, r: ti.f32) -> ti.f32:
        """Signed distance to a capsule: the segment a-b, thickened by r."""
        pa, ba = p - a, b - a
        h = ti.math.clamp(pa.dot(ba) / ba.dot(ba), 0.0, 1.0)
        return (pa - ba * h).norm() - r

    @ti.func
    def _inlet(self, q: ti.math.vec3):
        """(hydrogen, sleeve, pylon, pipe) at q: the two fittings' bores and conduits, the
        sleeve round the inlet's conduit that keeps the jackets' coolant out of it, the
        pylon's plate (the pylon stands in the nozzle's air) and the boss round the
        conduits outside the casing. Distances to the conduits' centrelines are baked
        (`sec4`); only the sideways distance is worked out here."""
        gate = q.y - self.g_inlet
        h2 = gate
        sleeve = gate
        pylon = gate
        pipe = gate
        if gate < CORE_GUARD:
            c, s_ = self.inl[0], self.inl[1]
            u = q.x * c + q.z * s_
            v = -q.x * s_ + q.z * c
            s4 = self.meridian._at(self.meridian.sec_inlet, u, q.y)
            e = ti.Vector([s4[0], ti.abs(v) - self.inl[3]])
            pylon = ti.min(ti.max(e.x, e.y), 0.0) + ti.Vector([ti.max(e.x, 0.0), ti.max(e.y, 0.0)]).norm()
            if ti.static(self.part != _AIR):                   # the air needs only the pylon's plate
                d1 = ti.sqrt(s4[1] * s4[1] + v * v)
                c2, s2 = self.inl[4], self.inl[5]
                u2 = q.x * c2 + q.z * s2
                v2 = -q.x * s2 + q.z * c2
                t2 = self.meridian._at(self.meridian.sec_tap, u2, q.y)
                d2 = ti.sqrt(t2 * t2 + v2 * v2)
                # Above the stubs' bore ends the bores run straight up: open at the top, with no roof.
                ext = ti.max(ti.min(ti.sqrt((u - self.inl[6]) ** 2 + v * v), ti.sqrt((u2 - self.inl[6]) ** 2 + v2 * v2)) - self.inl[2],
                             ti.max(q.y - (STUB_TOP + 4.0), (STUB_TOP - 1.0) - q.y))
                h2 = ti.min(ti.min(d1, d2) - self.inl[2], ext)
                sleeve = d1 - (self.inl[2] + PYLON_SKIN)
                pipe = ti.min(d1, d2) - (self.inl[2] + PYLON_SKIN)
        return ti.Vector([h2, sleeve, pylon, pipe])

    @ti.func
    def _fitting(self, q: ti.math.vec3, ax: ti.f32, az: ti.f32) -> ti.f32:
        """A threaded fitting standing on the flange, its axis vertical through (ax, az): a
        collar and a stub with a helical thread. The thread is self-supporting: its lower
        flank rises `THREAD_D` over 0.667 pitch (55° from horizontal), its upper one over
        the rest."""
        sx, sz = q.x - ax, q.z - az
        rs = ti.sqrt(sx * sx + sz * sz)
        t = (q.y - THREAD_PITCH * ti.atan2(sz, sx) / (2.0 * math.pi)) / THREAD_PITCH
        f = t - ti.floor(t)
        ramp = f / 0.667
        if f >= 0.667:
            ramp = (1.0 - f) / 0.333
        win = 0.0
        if q.y > THREAD_Y[0] and q.y < THREAD_Y[1]:
            win = 1.0
        r_stub = STUB_R - ti.max(q.y - (STUB_TOP - 0.6), 0.0) + THREAD_D * ramp * win      # core with a chamfered top, and the thread
        stub = ti.max((rs - r_stub) * 0.8, ti.max(q.y - STUB_TOP, -q.y))
        collar = ti.max(ti.max(rs - (COLLAR_R - ti.max(q.y - (FLANGE_T + COLLAR_H - 1.0), 0.0)),
                               q.y - (FLANGE_T + COLLAR_H)), -q.y)
        return ti.min(stub, collar)

    @ti.func
    def _external(self, q: ti.math.vec3, r: ti.f32, pipe: ti.f32):
        """(solid, holes) of what stands outside the engine's body: the mounting flange
        on the bed round the nozzle exit, its bolt bosses, the two threaded fittings
        (the fuel inlet and a pressure tap) with the boss round each one's conduit
        (`pipe`, from `_inlet`), and the holes through the bosses."""
        fl = ti.max(ti.max(r - R_FLANGE, FLANGE_R_IN - r), ti.max(q.y - FLANGE_T, -q.y))
        w = 2.0 * math.pi / N_BOLTS
        th = ti.atan2(q.z, q.x)
        ph = th - w * (ti.floor(th / w) + 0.5)                   # round the nearest boss
        rho = ti.Vector([r * ti.cos(ph) - R_BOLT, r * ti.sin(ph)]).norm()
        boss = ti.max(rho - R_BOSS, ti.max(q.y - BOSS_H, -q.y))
        hole = ti.max(rho - R_HOLE, ti.abs(q.y - 0.5 * BOSS_H) - 0.5 * BOSS_H - 1.0)
        fit = 1e3
        for i in range(2):                                        # one body, run for each fitting
            ax = self.meridian.axes[i]
            fit = ti.min(fit, self._fitting(q, ax.x, ax.y))
        return ti.min(ti.min(ti.min(fl, boss), fit), ti.max(pipe, -q.y)), hole

    @ti.func
    def _strut(self, q: ti.math.vec3, r: ti.f32):
        """(solid, hydrogen) at q: the signed distance to the nearest injector
        strut's plate (< 0 inside) and to its hydrogen: the feed channel and
        the fractal tree."""
        gate = ti.max(ti.max(self.g_strut[0] - q.y, q.y - self.g_strut[1]), r - self.g_strut[2])
        solid = gate
        h2 = gate
        if gate < CORE_GUARD:
            # The struts are on the axes: fold onto the nearer one with no trig (u along it, v across).
            u, v = ti.abs(q.x), q.z
            if ti.abs(q.z) > ti.abs(q.x):
                u, v = ti.abs(q.z), q.x
            s4 = self.meridian._at(self.meridian.sec_strut, u, q.y)
            e = ti.Vector([s4[0], ti.abs(v) - self.st[2]])
            solid = ti.min(ti.max(e.x, e.y), 0.0) + ti.Vector([ti.max(e.x, 0.0), ti.max(e.y, 0.0)]).norm()
            h2 = solid + 1.0
            if ti.static(self.part != _AIR) and solid < CORE_GUARD:
                f = self.meridian.fractal.channel(ti.Vector([self.st[1] - q.y, u - self.st[0], v]))
                feed = ti.sqrt(s4[1] * s4[1] + v * v) - self.st[3]
                h2 = ti.min(f, feed)
        return ti.Vector([solid, h2])

    @ti.func
    def _fields(self, q: ti.math.vec3):
        """(body, air, hydrogen) at q: signed distances (<0 inside) to the
        body, to the air, and to all the hydrogen but what the air displaces:
        the channels, headers, bore, the core's lattice and the wall jackets.
        Each feature runs only near where it is (a box, outside which it
        returns its distance to the box), and the airflow zones read only
        the features their heights reach."""
        r = ti.sqrt(q.x * q.x + q.z * q.z)
        rad = self.meridian._at(self.meridian.rad, r, q.y)
        air = rad[1]
        h2_core = 1e3
        if True:
            c = self._core_field(q, r, rad)
            kv = c.z
            la = 1e3                                  # outside the core: no lattice, all air
            lh = -1e3
            if kv < CORE_GUARD and rad[1] < CORE_GUARD:
                la = (c.x + c.w) * self.inv_lip
                lh = (c.y - c.x) * self.inv_lip
                # No lattice within HEADER_WALL of a header's diamond: the wall
                # round its pocket in the duct, whose roof and floor then keep the
                # diamond's own slope (a hydrogen channel merging with the pocket
                # up there would make a wide void with a flat, unsupported roof).
                # The hydrogen lattice is let meet the pocket in a band at its
                # widest, which is how the hydrogen gets in.
                near = ti.min(rad[3], rad[4])
                la = ti.max(la, HEADER_WALL - near)
                dy = ti.min(ti.abs(q.y - self.hdr_y[0]), ti.abs(q.y - self.hdr_y[1]))
                lh = ti.max(lh, ti.min(HEADER_WALL - near, dy - HEADER_MOUTH))
            # Air: the duct, less the lattice's walls and hydrogen inside the core.
            air = ti.max(rad[1], ti.min(-kv, la))
            h2_core = ti.max(ti.max(rad[1], kv), lh)
        sh = self._strut(q, r)
        il = self._inlet(q)
        air = ti.max(air, -ti.min(sh[0], il[2]))  # the struts and the pylon stand in the air
        body = rad[0]
        h2 = 1e3
        if ti.static(self.part != _AIR):          # the airflow is only the air: nothing below is read for it
            chan = rad[2]
            g_ch = ti.min(ti.max(self.g_chan[0] - q.y, q.y - self.g_chan[1]), ti.max(self.g_chan[2] - q.y, q.y - self.g_chan[3]))
            if g_ch < CORE_GUARD:
                # The channels' sector: fold the angle onto the nearest one's mid-plane.
                th = ti.atan2(q.z, q.x)
                dth = th - self.sector * ti.round(th / self.sector)
                u, v = r * ti.cos(dth), r * ti.sin(dth)
                sec = self.meridian._at(self.meridian.sec, u, q.y)
                chan = ti.min(chan, ti.sqrt(sec * sec + v * v) - self.ch_r)
            else:
                chan = ti.min(chan, g_ch)
            g_ext = ti.max(self.g_ext[0] - r, q.y - self.g_ext[1])
            ext = g_ext
            hole = 1e3
            if g_ext < CORE_GUARD:
                ext, hole = self._external(q, r, il[3])
            body = ti.max(ti.min(rad[0], ext), -hole)
            h2 = ti.min(ti.min(ti.min(chan, h2_core), self._jacket(q, rad, il[1])), ti.min(sh[1], il[0]))
        return body, air, h2

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        q = p - self.center
        body, air, h2 = self._fields(q)
        d = 0.0
        if ti.static(self.part == _AIR):
            d = air
        elif ti.static(self.part == _HYDROGEN):
            d = ti.max(ti.max(h2, -air), body)
        else:
            d = ti.max(body, -ti.min(air, h2))
        if ti.static(self.cut == 1):
            d = ti.max(d, ti.min(q.x, q.z))      # a quarter off, through two channels' mid-planes
        elif ti.static(self.cut == 2):
            d = ti.max(d, q.z)                   # the front half off
        return d


@ti.kernel
def _scan_core(part: ti.template(), nx: int, ny: int, nz: int, x0: float, y0: float, z0: float, h: float,
               out: ti.types.ndarray(dtype=ti.u8, ndim=3)):
    """Classify voxel centres of the core's space: bit 1 hydrogen, bit 2
    air, bit 4 where that fluid has its way out (hydrogen near a header,
    air at a face of the core). 0 is wall, or outside the lattice. The wall
    is grown by 0.05 mm, as in the tests' closed-cell check, so space can't
    slip through a thin stretch of wall between voxels."""
    grow = 0.05
    for i, j, k in ti.ndrange(nx, ny, nz):
        q = ti.Vector([x0 + (i + 0.5) * h, y0 + (j + 0.5) * h, z0 + (k + 0.5) * h])
        r = ti.sqrt(q.x * q.x + q.z * q.z)
        rad = part.meridian._at(part.meridian.rad, r, q.y)
        code = ti.u8(0)
        if rad[1] < -grow:
            c = part._core_field(q, r, rad)
            if c.z < -grow:
                near = ti.min(rad[3], rad[4])         # distance to a header's diamond
                if near < -grow:
                    code = ti.u8(5)                   # its pocket in the duct: hydrogen, and it is a way out
                elif c.x > c.y + grow * part.k_hot:
                    code = ti.u8(1)
                    if near < 0.25:
                        code |= ti.u8(4)
                elif c.x < -c.w - grow * part.k_hot and near > HEADER_WALL + grow:
                    code = ti.u8(2)
                    if -c.z < 0.5:
                        code |= ti.u8(4)
        out[i, j, k] = code


def _seal_closed_cells(part: ScramjetPart, h: float = 0.2, rounds: int = 3) -> list:
    """Find the core's sealed cells and plug them (see _Seal). A pocket of
    one fluid is sealed if no path through that fluid (26-connected)
    reaches its way out. Re-scans after plugging, in case a plug cut a
    pocket off a neighbour. Returns the plugs, as (x, y, z, radius, sign)."""
    from scipy import ndimage
    geo, seal = part.geo, part.meridian.seal
    c = geo.core
    lo = np.array([-(c.r_out + 0.6), c.y_bot(c.r_out) - 1.5, -(c.r_out + 0.6)])
    hi = np.array([c.r_out + 0.6, c.y_top(c.r_in) + 1.5, c.r_out + 0.6])
    n = np.ceil((hi - lo) / h).astype(int)
    grid = np.zeros(n, np.uint8)
    plugs: list = []
    for _ in range(rounds):
        _scan_core(part, int(n[0]), int(n[1]), int(n[2]), *map(float, lo), h, grid)
        # One labelling for both fluids: grown apart by the wall, hydrogen
        # and air voxels never touch, so every region is one fluid.
        fluid = grid & 3
        lab, count = ndimage.label(fluid, structure=np.ones((3, 3, 3)))
        reached = np.zeros(count + 1, bool)
        reached[np.unique(lab[(grid & 4) != 0])] = True
        found = []
        for cid, box in enumerate(ndimage.find_objects(lab), start=1):
            if reached[cid] or box is None:
                continue
            idx = np.argwhere(lab[box] == cid) + [sl.start for sl in box]
            pts = lo + (idx + 0.5) * h
            centre = pts.mean(0)
            r = float(np.linalg.norm(pts - centre, axis=1).max()) + h
            sign = 1.0 if fluid[tuple(idx[0])] == 1 else -1.0
            found.append((*map(float, centre), r, sign))
        if not found:
            return plugs
        plugs += found
        seal.set(plugs)
    raise RuntimeError(f"closed cells left after {rounds} rounds of sealing")


# ── Assembly ─────────────────────────────────────────────────────────────────

def build_scramjet_objects(cut="quarter", show_air: bool = True, seal: bool = True, **params):
    """Hydrogen, structure and (optionally) the airflow. ``cut`` is the
    section: "quarter" (x > 0, z > 0 removed), "half" (z > 0 removed) or
    None (as printed). ``seal`` plugs the lattice's closed cells (a scan of
    the core, about a second). The airflow is coloured by its temperature
    (`ScramjetPart.get_material`). Other keyword arguments go to `design()`."""
    geo = design(**params)
    mer = Meridian(geo)
    h2 = ScramjetPart(_HYDROGEN, geo, mer, cut, name="Hydrogen",
                      info={"role": "Bore, star, jackets, the lattice core's other side, cowl hairpin, struts' trees, inlet"})
    struct = ScramjetPart(_STRUCTURE, geo, mer, cut, name="Structure", info={"role": "Printed engine, one piece"})
    air = ScramjetPart(_AIR, geo, mer, cut, name="Airflow", info={"role": "Lip to nozzle exit, coloured by temperature (schematic)"})
    if seal:
        _seal_closed_cells(struct)
    h2.material = _glass(**HYDROGEN_GLASS)
    air.material = _glass(**AIR_GLASS)
    struct.material = Material(color=ti.Vector(list(STEEL["color"])), alpha=1.0, metallic=1.0,
                               roughness=STEEL["roughness"], ior=1.45)
    h2.printed = air.printed = False
    return [h2, struct] + ([air] if show_air else []), geo


def print_design(geo: ScramjetDesign) -> None:
    e = precool_estimate(geo)
    r_exit = geo.outer[-1][0]
    a_thr = min(math.pi * (_interp_r(geo.outer, y) ** 2 - _interp_r(geo.inner, y) ** 2)
                for y in np.linspace(geo.core.y_top(geo.core.r_out), geo.y_lip, 400))
    th = e["t_h2"]
    print(f"Axisymmetric scramjet mock-up: {geo.y_tip:.0f} mm tall, nozzle down, exit diameter {2 * r_exit:.0f} mm; "
          f"lip on the Mach {MACH:g} cone shock ({CONE_DEG:g}° cone, shock {geo.shock_deg:.1f}°), "
          f"capture {e['a_cap_mm2']:.0f} mm², throat {a_thr:.0f} mm² (contraction {e['a_cap_mm2'] / a_thr:.1f})")
    split = strut_flow_split(geo)
    print(f"  Hydrogen: bore -> star -> spike jacket -> inner header -> gyroid core -> outer header -> cowl layer A up "
          f"-> hairpin at the lip -> layer B down the whole wall -> {geo.n} crossover tubes at the nozzle exit -> "
          f"nozzle and combustor layer A up -> {geo.strut.n} swept injector struts, each a fractal tree of "
          f"{len(split)} leaves (jackets: {LAYER_T:g} mm layers of {JACKET_CELL:g} mm gyroid, "
          f"{JACKET_SHEET[0]:g}-{JACKET_SHEET[1]:g} mm sheets)\n"
          f"    strut orifices: the sloped trailing edge cuts the leaves at different heights, so each leaf passes "
          f"{' / '.join(f'{100 * x:.0f}%' for x in split)} of a strut's fuel (equal bores)")
    print(f"  First-order precooler estimate, Mach {MACH:g} at 25 km, phi = 1, 1 MW/m² on the inlet walls:\n"
          f"    air {e['m_air'] * 1e3:.0f} g/s at T0 {e['t0']:.0f} K (recovery {e['t_aw']:.0f} K); "
          f"hydrogen {e['m_h2'] * 1e3:.2f} g/s ({e['per_channel_g_s']:.2f} g/s a channel)\n"
          f"    precooler: gyroid core, {CELL_HOT:g} -> {CELL_COLD:g} mm cells, {SHEET_T:g} mm walls, "
          f"{e['area_air_cm2']:.0f} cm² each side, d_h {e['d_h_mm']:.1f} mm; h air {e['h_air']:.0f} / H2 "
          f"{e['h_h2']:.0f} W/m²K, NTU {e['ntu']:.2f}, eff. {e['eff']:.2f} "
          f"-> {e['q_pc_kw']:.1f} kW: air down {e['dT_air']:.0f} K, hydrogen up {e['dT_h2_pc']:.0f} K\n"
          f"    air-side loss {e['k_loss']:.0f} duct dynamic heads: {e['dp_air_kpa']:.0f} kPa against {e['p_core_kpa']:.0f} kPa "
          f"in the core at duct Mach {e['mach_duct']:.1f}. That is far past choking: the labyrinth ({100 * e['phi_air']:.0f}% "
          f"free area, {100 * e['phi_min']:.0f}% at the exit face) would be at Mach {e['mach_core']:.1f}, and it passes "
          f"this air only below duct Mach {e['mach_choke']:.2f}. Printable, not flightworthy: the price of the "
          f"lattice's exit face\n"
          f"    hydrogen {th[0]:.0f} -> {th[1]:.0f} K (spike, {e['q_spike_kw']:.1f} kW) -> {th[2]:.0f} K (precooler) "
          f"-> {th[3]:.0f} K (cowl, {e['q_cowl_kw']:.1f} kW) -> {th[4]:.0f} K (combustor and nozzle, "
          f"{e['q_comb_kw']:.1f} kW) at injection\n"
          f"    heat sink to 1000 K: {e['sink_kw']:.0f} kW against {e['load_kw']:.0f} kW -> margin {e['margin']:.1f}x; "
          f"all of it would cool the air only {e['max_air_drop']:.0f} K (fuel-limited)")


def build_scramjet_scene(*, res=(1280, 720), show_controls=False, headless=False, theme="Classic",
                         show_air=False, cut="quarter", overview=False, **params) -> Scene:
    # The airflow is glass with a glow; the default Direct render draws glass
    # almost opaque, so a visible airflow hides the lattice. Off unless asked
    # (`--air`), and best seen in Ray Trace (`--rt`).
    objects, geo = build_scramjet_objects(cut=cut, show_air=show_air, **params)
    print_design(geo)
    R = max(R_FLANGE, max(r for r, _ in geo.casing))
    build_volume = BuildVolume(center=[0.0, 0.5 * geo.y_tip, 0.0], size=[2 * R + 20.0, geo.y_tip + 10.0, 2 * R + 20.0],
                               shape="box", self_supporting_angle_deg=90.0 - SELF_SUPPORTING_DEG)
    return Scene(name="Axisymmetric Scramjet", res=res, camera=cutaway_camera(geo, overview), build_volume=build_volume,
                 theme=theme, show_controls=show_controls, objects=objects, rt_enabled=False, headless=headless)


def cutaway_camera(geo: ScramjetDesign, overview: bool = False) -> Camera:
    """Into the cut quadrant, a little off the diagonal and from above the lip. By
    default close in on the precooler core and the injector struts (the heart of
    the engine, where both section faces cut through channels, the lattice and
    two struts); `overview` frames the whole engine."""
    if overview:
        H = geo.y_tip
        return Camera(pos=(1.05 * H, 0.92 * H, 0.66 * H), target=(0.0, 0.52 * H, 0.0))
    y_c = 0.5 * (geo.core.y_top(geo.core.r_in) + geo.strut.y_tip)
    d = 142.0
    return Camera(pos=(0.62 * d, y_c + 0.42 * d, 0.64 * d), target=(0.0, y_c, 0.0))


if __name__ == "__main__":
    import fluidform
    fluidform.init()   # this module's Taichi fields are made before any FluidForm object
    scene = build_scramjet_scene(show_controls=True, show_air="--air" in sys.argv or "--rt" in sys.argv,
                                 overview="--overview" in sys.argv)
    if "--rt" in sys.argv:
        scene.set_render_tier(1)
    scene.start()
