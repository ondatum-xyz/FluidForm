"""
Regeneratively Cooled Thrust Chamber
====================================
A small regeneratively cooled rocket chamber and nozzle, printed in one piece
in GRCop-42 (laser powder bed fusion, nozzle down on the plate): 5 kN at sea
level, 20 bar, ethanol / LOX at O/F 1.5. All the ethanol runs through 100
channels in the wall before it reaches the injector: in at a volute beside the
nozzle exit, down the contour against the gas, out into a ring under the
injector face, and up through 12 feed holes. The injector bolts to the face
(12 M8, tapped into the flange); it is not part of this part.

What this example does NOT show (read this first)
-------------------------------------------------
The Advanced rule is a 2x win on a modelled metric. Nothing physical reaches
2x here, and the example says so instead of tuning to get there. The honest
baseline is the way such chambers are built today: a milled liner (wrought
GRCop-42 or CuCrZr) with constant-width, variable-depth slots, the same 100
channels and the same flow area at every station, an electroformed nickel
closeout bonded to every land, and separately made manifold rings, inlet boss
and injector flange welded on. Against it (`report()` prints all of this):
    * cooling: parity. Throat hot wall 717 K printed against 716 K milled,
      coolant-side wall 676 K both, 183 K under GRCop-42's 900 K limit.
      Milling sets the depth freely, so it matches the printed section
      where the heat flux is; the milled channels are smoother and lose
      less pressure (5.2 bar against 9.7 bar).
    * mass: printing LOSES, 7.00 kg against 4.85 kg (1.44x heavier).
      GRCop-42 is about half as strong as electroformed nickel, so the
      printed jacket is about twice as thick, and the solid printed flange
      with its 50 deg under-cone, and the solid collar over the inlet, are
      heavier than a flat welded ring and a tube torus. The integral
      manifolds win back less than that costs.
    * joints: the only 2x, and it is a count, not physics. The milled
      build has 6 parts and 107 bonded or welded joints (100 closeout
      lands, 28.8 m of them, uninspectable once closed); the printed part
      has none. Fewer leak paths and inspections matter, but the example
      does not model their reliability and does not claim it does.

How it is sized
---------------
1. Engine     isentropic: c* = eta sqrt(R T) / Gamma, Cf with the sea-level
              pressure term, both with efficiencies; the throat from the
              thrust, the chamber from the contraction ratio and L*, the exit
              area ratio for 1 bar at the exit (sea-level optimum).
2. Contour    a cylinder, a 1.0 Rc fillet, a 30 deg cone, 1.5 Rt and 0.382 Rt
              throat arcs, then an 80 % Rao bell (a quadratic Bezier from
              theta_n 21 deg to theta_e 14 deg).
3. Gas side   Bartz with the sigma correction, recovery factor Pr^1/3, the
              gas properties from gamma, M and T alone (cp from gamma, Eucken
              Pr, Bartz's viscosity fit).
4. Coolant    a 1D counterflow march from the exit to the injector: wall
              conduction, Gnielinski for h (with the smooth-tube f, which
              underestimates h in a rough channel, so conservative),
              Churchill with roughness for the pressure drop, and fin
              efficiency on the ribs.
5. Channels   printed: as wide as the pitch allows less a 0.7 mm rib, capped
              at W_MAX = 1.6 mm (a wider span would bend the hot wall too far
              under the coolant's pressure), 0.6 deep at the throat and exit,
              0.8 in the chamber. Milled: one cutter width (the throat's)
              everywhere, the depth solved for the same flow area.
6. Pressure   the coolant wall runs at up to about 680 K, far above ethanol's
              critical temperature (514 K), so a subcritical jacket would
              film-boil. The jacket runs supercritical instead: at least
              1.1 x the critical pressure (61.4 bar) at the outlet, so 67.5
              bar, and with the channels' and ports' drops a MEOP of 80 bar.
              Every pressure wall (both builds) is sized for MEOP with proof
              1.5 on yield and burst 2.0 on ultimate in hoop tension.
7. Mass       printed: Monte Carlo of the part's own field (fixed seed, 8e6
              samples, about 0.2 %). Milled: liner, lands and closeout
              integrated along the same contour; rings, boss and flange as
              simple solids sized by the same pressure rule.

Assumptions and uncertain inputs (state them, check them)
---------------------------------------------------------
    * Combustion values are estimates, not an equilibrium run: T_c 3250 K,
      gamma 1.21, M 23 kg/kmol at O/F 1.5 with neat (anhydrous)
      fuel. A CEA run would move h_g by perhaps 10 %.
    * Bartz is a correlation for large engines; in small chambers it
      commonly over-predicts the throat flux by 20 - 50 % (and the
      injector's mixture ratio near the wall, film cooling or streaking
      can move it either way). Both builds share the error, so the parity
      holds; the absolute temperatures don't.
    * Radiation from the gas is ignored (a few % of the convective flux at
      20 bar for these products).
    * Ethanol properties are a short table through 520 K at about 70 bar;
      the deterioration of heat transfer near the pseudocritical point
      (about 530 K at this pressure) is not modelled. The coolant leaves at
      about 456 K, below it, but the wall film is above it.
    * 1D, steady, axisymmetric: no circumferential streaks, no start-up or
      shut-down transients, no low-cycle fatigue (the life-limiting failure
      of real chamber liners), no creep.
    * Printed channels: 20 um roughness, as-built; milled: 2 um. GRCop-42
      at 320 W/m K, 8.79 g/cm3, 160 / 300 MPa yield / ultimate (as built,
      warm); electroformed Ni 300 / 450 MPa (it varies 250 - 450 with
      the bath); 316L / 304L 140 / 450 MPa.
    * The injector drops about 48 bar from the jacket outlet to the
      chamber: this is a pump-fed design. A pressure-fed engine would need
      a subcritical jacket and a wall kept below ethanol's saturation
      temperature, which this flux does not allow.
    * The joint count counts the brazed, welded or electroformed joints;
      the bolted injector face is common to both builds and not counted.

How it prints
-------------
Nozzle down on the plate, axis vertical (+y up). Every downward-facing
surface the field draws is at PRINT_ANGLE (50 deg) from horizontal or
steeper, against a 45 deg limit:
    * the contour itself is never shallower than the 30 deg converging cone
      measured from the axis (60 deg from horizontal);
    * each manifold's section is a circle with a pointed crown at 50 deg
      (a teardrop), and the inlet bore's too;
    * at the inlet, the slots between the ribs run out to the volute's
      crest under one roof with its crown's outer face, falling outward at
      50 deg, so the roof has no low point to start in mid-air; a solid
      collar under the same slope closes it. At the top, the channels and
      the slots into the ring share one ceiling rising outward at 50 deg;
    * the flange sits on a 50 deg cone, not a flat ledge;
    * the feed holes and bolt holes are vertical.
Everything wet runs to the inlet port or a feed hole, so powder drains and the
part can be flushed; there are no sealed pockets. The inlet port is printed
as a plain bore to be finished as an ISO 6149-1 M22 x 1.5 port, and the bolt
holes undersize to be drilled and tapped.

The geometry is one CustomSDF written once (the `_coolant` and `_metal`
formulas below) and run on NumPy or traced into WGSL, as in
example_heat_exchanger.py. The contour tables (gas wall, channel floor,
channel ceiling, jacket outside) are parameters, read with a run-time
index.

Usage
-----
    python Examples/Advanced/example_thrust_chamber.py                 # viewer
    python Examples/Advanced/example_thrust_chamber.py --report        # axial table, comparison
    python Examples/Advanced/example_thrust_chamber.py --render out.png [--quick]
    python Examples/Advanced/example_thrust_chamber.py --stl out.stl   # 0.2 mm cells for the channels: a large file
"""

import math
import sys
from dataclasses import dataclass, field

import numpy as np

from fluidform import Camera, CustomSDF, Material, Scene

# ═══════════════════════════════════════════════════════════════════════════
#  Inputs
# ═══════════════════════════════════════════════════════════════════════════

G0 = 9.80665
R_UNIV = 8314.46

# ── Engine: ethanol / LOX, sea level ─────────────────────────────────────────
THRUST = 5000.0          # N, at sea level
PC = 20e5                # Pa, chamber pressure
P_AMB = 1.01325e5        # Pa, the nozzle expands to this
OF = 1.5                 # oxidiser : fuel by mass (stoichiometric is 2.08: fuel-rich, cooler gas)
# Combustion gas, estimated for ethanol / LOX at O/F 1.5 and 20 bar (rounded from published
# CEA runs; not computed here). Treated as one frozen gas from chamber to exit.
T_CHAMBER = 3250.0       # K
GAMMA = 1.21
MOLAR_MASS = 23.0        # kg/kmol
ETA_CSTAR = 0.95         # combustion efficiency (small engines: 0.93 - 0.97)
ETA_CF = 0.98            # nozzle efficiency (divergence, boundary layer)
CONTRACTION = 7.0        # chamber / throat area (a short, fat chamber: less wall to cool)
L_STAR = 1.0             # m, characteristic length (ethanol / LOX: 1.0 - 1.5)
CONV_HALF_ANGLE = 30.0   # deg, the convergent cone (also its print angle: 60 deg from horizontal)
R_UP, R_DOWN = 1.5, 0.382    # throat arcs, x the throat radius (upstream, downstream)
R_FILLET = 1.0           # chamber-to-cone fillet, x the throat radius
BELL = 0.8               # Rao bell, as a fraction of the 15 deg cone's length
THETA_N, THETA_E = 21.0, 14.0   # deg, bell entry and exit angles for this area ratio (Rao's charts)

# ── Coolant: ethanol, supercritical in the jacket ────────────────────────────
T_FUEL_IN = 293.0        # K
P_CRIT_ETHANOL = 61.4e5  # Pa (514 K): above it the coolant can't boil
P_OUT_MIN = 1.1 * P_CRIT_ETHANOL   # the jacket's outlet stays 10 % above it
# Compressed-liquid ethanol near 70 - 80 bar, rounded (check against NIST before use):
_ETH_T = np.array([290.0, 350.0, 400.0, 450.0, 480.0, 520.0])
_ETH_RHO = np.array([795.0, 745.0, 695.0, 630.0, 580.0, 500.0])
_ETH_CP = np.array([2.40, 2.85, 3.25, 3.90, 4.60, 6.00]) * 1e3
_ETH_MU = np.array([1.15, 0.50, 0.28, 0.17, 0.13, 0.09]) * 1e-3
_ETH_K = np.array([0.168, 0.155, 0.140, 0.125, 0.115, 0.100])

# ── Material and process (LPBF GRCop-42, printed nozzle down, HIP'd) ─────────
K_WALL = 320.0           # W/m K, GRCop-42 (and wrought GRCop or CuCrZr: within 5 %)
RHO_GRCOP = 8.79e3       # kg/m^3
T_LIMIT_GRCOP = 900.0    # K, hot-wall design limit for GRCop-42 (CuCrZr overages above ~750 K)
SIGMA_Y_GRCOP = 160e6    # Pa, yield, printed + HIP, at the jacket's ~450 K
SIGMA_U_GRCOP = 300e6    # Pa, ultimate, same
ROUGH_PRINTED = 20e-6    # m, equivalent sand roughness of an as-printed channel
ROUGH_MILLED = 2e-6      # m, a milled channel
MIN_WALL = 0.7           # mm, thinnest leak-tight GRCop-42 wall (the hot wall, the ribs)
MIN_CHANNEL = 0.6        # mm, narrowest channel the powder can be blown out of
OVERHANG = 45.0          # deg from horizontal: the flattest downward face that prints
PRINT_ANGLE = 50.0       # deg: every designed downward face (5 deg margin)

# ── Pressure design (the same rule for both builds) ──────────────────────────
PROOF = 1.5              # x MEOP, below yield
BURST = 2.0              # x MEOP, below ultimate

# ── Channels ─────────────────────────────────────────────────────────────────
N_CHANNELS = 100
T_HOT = 0.7              # mm, hot wall (gas side to channel floor)
T_RIB = 0.7              # mm, rib between channels at the throat (both builds)
W_MAX = 1.6              # mm, widest printed channel: past it the ribs widen instead, so the hot
                         # wall's unsupported span stays short under the coolant pressure
DEPTH_THROAT = 0.6       # mm, channel depth at the throat ...
DEPTH_CHAMBER = 0.8      # mm, ... in the chamber ...
DEPTH_EXIT = 0.6         # mm, ... and at the nozzle exit

# ═══════════════════════════════════════════════════════════════════════════
#  The engine and its contour
# ═══════════════════════════════════════════════════════════════════════════


def _gamma_fn(g):
    return math.sqrt(g) * (2.0 / (g + 1.0)) ** ((g + 1.0) / (2.0 * (g - 1.0)))


def area_ratio(mach, g=GAMMA):
    """A / A* of isentropic flow at `mach`."""
    return (1.0 / mach) * ((2.0 / (g + 1.0)) * (1.0 + 0.5 * (g - 1.0) * mach * mach)) ** ((g + 1.0) / (2.0 * (g - 1.0)))


def mach_from_area(ar, supersonic, g=GAMMA):
    lo, hi = (1.0, 8.0) if supersonic else (1e-4, 1.0)
    for _ in range(80):
        m = 0.5 * (lo + hi)
        big = area_ratio(m, g) > ar
        if supersonic:
            lo, hi = (lo, m) if big else (m, hi)
        else:
            lo, hi = (m, hi) if big else (lo, m)
    return 0.5 * (lo + hi)


@dataclass
class Engine:
    """Sizes (SI) and the gas-side contour, sampled along the wall."""
    cstar: float
    cf: float
    isp: float
    mdot: float
    mdot_fuel: float
    eps: float
    rt: float
    rc: float
    re: float
    l_cyl: float
    length: float          # injector face to exit plane
    # along the wall, from the injector face (s = 0) to the exit: arc length, axial
    # position above the exit plane, radius, wall angle (rad, + where the radius grows
    # towards the exit) and the gas Mach number
    s: np.ndarray = field(repr=False)
    y: np.ndarray = field(repr=False)
    r: np.ndarray = field(repr=False)
    theta: np.ndarray = field(repr=False)
    mach: np.ndarray = field(repr=False)

    @property
    def i_throat(self):
        return int(np.argmin(self.r))

    @property
    def at(self):
        return math.pi * self.rt ** 2


def _contour_points(rt, rc, l_cyl, eps):
    """(z, r) along the gas side, z from the throat (+ downstream), as a dense polyline."""
    th_c = math.radians(CONV_HALF_ANGLE)
    r1, r2, rf = R_UP * rt, R_DOWN * rt, R_FILLET * rt
    z_a, r_a = -r1 * math.sin(th_c), rt + r1 * (1.0 - math.cos(th_c))          # upstream arc meets the cone
    r_b = rc - rf * (1.0 - math.cos(th_c))                                       # fillet meets the cone
    z_b = z_a - (r_b - r_a) / math.tan(th_c)
    z_f = z_b - rf * math.sin(th_c)                                              # cylinder ends, fillet starts
    pts = [(z, rc) for z in np.linspace(z_f - l_cyl, z_f, 80)]
    pts += [(z_f + rf * math.sin(a), rc - rf + rf * math.cos(a)) for a in np.linspace(0.0, th_c, 40)[1:]]
    pts += [(z, r_b - (z - z_b) * math.tan(th_c)) for z in np.linspace(z_b, z_a, 40)[1:]]
    pts += [(-r1 * math.sin(a), rt + r1 * (1.0 - math.cos(a))) for a in np.linspace(th_c, 0.0, 60)[1:]]
    th_n, th_e = math.radians(THETA_N), math.radians(THETA_E)
    pts += [(r2 * math.sin(a), rt + r2 * (1.0 - math.cos(a))) for a in np.linspace(0.0, th_n, 30)[1:]]
    zn, rn = pts[-1]
    re = rt * math.sqrt(eps)
    ze = BELL * (re - rt) / math.tan(math.radians(15.0))
    # quadratic Bezier bell (Rao's parabola approximation), tangent at both ends
    m1, m2 = math.tan(th_n), math.tan(th_e)
    zq = ((re - m2 * ze) - (rn - m1 * zn)) / (m1 - m2)
    rq = m1 * zq + rn - m1 * zn
    for t in np.linspace(0.0, 1.0, 120)[1:]:
        pts.append(((1 - t) ** 2 * zn + 2 * t * (1 - t) * zq + t * t * ze,
                    (1 - t) ** 2 * rn + 2 * t * (1 - t) * rq + t * t * re))
    return np.array(pts), z_f


def engine(n=500) -> Engine:
    """Size the engine for THRUST at PC and draw its contour."""
    g = GAMMA
    r_gas = R_UNIV / MOLAR_MASS
    cstar = ETA_CSTAR * math.sqrt(r_gas * T_CHAMBER) / _gamma_fn(g)
    pr = P_AMB / PC
    me = math.sqrt(2.0 / (g - 1.0) * (pr ** (-(g - 1.0) / g) - 1.0))
    eps = area_ratio(me)
    cf = ETA_CF * _gamma_fn(g) * math.sqrt(2.0 * g / (g - 1.0) * (1.0 - pr ** ((g - 1.0) / g)))
    at = THRUST / (cf * PC)
    rt = math.sqrt(at / math.pi)
    rc = rt * math.sqrt(CONTRACTION)
    mdot = PC * at / cstar
    # the cylinder is as long as L* needs, after the convergent's own volume
    pts, z_f = _contour_points(rt, rc, 0.0, eps)
    conv = pts[pts[:, 0] >= z_f - 1e-12]
    conv = conv[conv[:, 0] <= 0.0]
    v_conv = float(np.sum(np.diff(conv[:, 0]) * math.pi * 0.5 * (conv[1:, 1] ** 2 + conv[:-1, 1] ** 2)))
    l_cyl = (L_STAR * at - v_conv) / (math.pi * rc * rc)
    pts, _ = _contour_points(rt, rc, l_cyl, eps)
    seg = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))
    keep = np.concatenate([[True], seg > 1e-12])
    pts = pts[keep]
    s0 = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1])))])
    s = np.linspace(0.0, s0[-1], n)
    z = np.interp(s, s0, pts[:, 0])
    r = np.interp(s, s0, pts[:, 1])
    theta = np.arctan2(np.gradient(r), np.gradient(z))
    it = int(np.argmin(r))
    mach = np.array([mach_from_area((ri / rt) ** 2, i > it) for i, ri in enumerate(r)])
    mach[it] = 1.0
    ze = z[-1]
    return Engine(cstar=cstar, cf=cf, isp=THRUST / mdot / G0, mdot=mdot, mdot_fuel=mdot / (1.0 + OF), eps=eps,
                  rt=rt, rc=rc, re=r[-1], l_cyl=l_cyl, length=ze - z[0], s=s, y=ze - z, r=r, theta=theta, mach=mach)


# ═══════════════════════════════════════════════════════════════════════════
#  Heat transfer: Bartz on the gas side, a 1D march along the channels
# ═══════════════════════════════════════════════════════════════════════════

def gas_properties():
    """cp, Prandtl number and viscosity of the chamber gas: cp from gamma, Pr by
    Eucken's estimate 4 g / (9 g - 5), mu by Bartz's own fit
    mu = 46.6e-10 M^0.5 T^0.6 (lb/in s, T in R)."""
    cp = GAMMA * R_UNIV / MOLAR_MASS / (GAMMA - 1.0)
    pr = 4.0 * GAMMA / (9.0 * GAMMA - 5.0)
    mu = 46.6e-10 * MOLAR_MASS ** 0.5 * (1.8 * T_CHAMBER) ** 0.6 * 17.858
    return cp, pr, mu


def adiabatic_wall_temperature(e: Engine):
    _, pr, _ = gas_properties()
    m2 = 0.5 * (GAMMA - 1.0) * e.mach ** 2
    return T_CHAMBER * (1.0 + pr ** (1.0 / 3.0) * m2) / (1.0 + m2)


def bartz(e: Engine, i, t_wall):
    """Gas-side film coefficient (W/m^2 K) at station i for hot-wall temperature
    t_wall: Bartz (Jet Propulsion 27, 1957), with his sigma property correction
    (w = 0.6) and the throat's mean radius of curvature."""
    cp, pr, mu = gas_properties()
    m2 = 0.5 * (GAMMA - 1.0) * e.mach[i] ** 2
    sigma = 1.0 / ((0.5 * t_wall / T_CHAMBER * (1.0 + m2) + 0.5) ** 0.68 * (1.0 + m2) ** 0.12)
    dt = 2.0 * e.rt
    r_curv = 0.5 * (R_UP + R_DOWN) * e.rt
    return (0.026 / dt ** 0.2 * mu ** 0.2 * cp / pr ** 0.6 * (PC / e.cstar) ** 0.8 * (dt / r_curv) ** 0.1
            * (e.at / (math.pi * e.r[i] ** 2)) ** 0.9 * sigma)


def ethanol(t):
    """rho, cp, mu, k of the coolant at bulk temperature t (K)."""
    return (float(np.interp(t, _ETH_T, _ETH_RHO)), float(np.interp(t, _ETH_T, _ETH_CP)),
            float(np.exp(np.interp(t, _ETH_T, np.log(_ETH_MU)))), float(np.interp(t, _ETH_T, _ETH_K)))


def churchill(re, rel_rough):
    """Darcy friction factor, all regimes (Churchill 1977)."""
    a = (2.457 * math.log(1.0 / ((7.0 / re) ** 0.9 + 0.27 * rel_rough))) ** 16
    b = (37530.0 / re) ** 16
    return 8.0 * ((8.0 / re) ** 12 + 1.0 / (a + b) ** 1.5) ** (1.0 / 12.0)


def gnielinski(re, pr, f):
    """Nusselt number, turbulent, 3000 < Re < 5e6 (Gnielinski 1976)."""
    return (f / 8.0) * (re - 1000.0) * pr / (1.0 + 12.7 * math.sqrt(f / 8.0) * (pr ** (2.0 / 3.0) - 1.0))


@dataclass
class Channels:
    """One build's channels along the wall: width at the floor, depth, rib (land)
    width at the floor, all in m, per station of the engine's contour."""
    name: str
    width: np.ndarray
    depth: np.ndarray
    rib: np.ndarray
    rough: float
    n: int = N_CHANNELS

    def area(self):
        """Flow area of one channel (its walls are radial planes, so it widens by
        2 pi d / N between floor and ceiling)."""
        return self.depth * (self.width + math.pi * self.depth / self.n)


def depth_profile(e: Engine):
    """The printed channel's depth (m) along the wall: DEPTH_THROAT at the throat,
    growing with the radius to DEPTH_CHAMBER and DEPTH_EXIT."""
    it = e.i_throat
    a = np.clip((e.r - e.rt) / (e.rc - e.rt), 0.0, 1.0)
    b = np.clip((e.r - e.rt) / (e.re - e.rt), 0.0, 1.0)
    up = DEPTH_THROAT + (DEPTH_CHAMBER - DEPTH_THROAT) * np.sqrt(a)
    down = DEPTH_THROAT + (DEPTH_EXIT - DEPTH_THROAT) * np.sqrt(b)
    return np.where(np.arange(len(e.r)) <= it, up, down) * 1e-3


def printed_channels(e: Engine) -> Channels:
    """Ribs T_RIB wide, so the channels narrow with the circumference through the
    throat (up to W_MAX wide elsewhere, the ribs taking the rest), and get
    shallower there too."""
    pitch = 2.0 * math.pi * (e.r + T_HOT * 1e-3) / N_CHANNELS
    w = np.minimum(pitch - T_RIB * 1e-3, W_MAX * 1e-3)
    return Channels("printed", w, depth_profile(e), pitch - w, ROUGH_PRINTED)


def milled_channels(e: Engine) -> Channels:
    """The milled liner: one cutter, so one width all the way, set by the throat
    (where the pitch is least) to leave a T_RIB land; the depth is free (the CNC
    path), set to give each channel the printed one's flow area. The lands widen
    with the circumference away from the throat."""
    p = printed_channels(e)
    pitch = 2.0 * math.pi * (e.r + T_HOT * 1e-3) / N_CHANNELS
    w = float(pitch.min()) - T_RIB * 1e-3
    a = p.area()
    # depth with the same flow area: d (w + pi d / N) = a
    k = math.pi / N_CHANNELS
    d = (-w + np.sqrt(w * w + 4.0 * k * a)) / (2.0 * k)
    return Channels("milled", np.full_like(e.r, w), d, pitch - w, ROUGH_MILLED)


def march(e: Engine, ch: Channels, p_out=None):
    """Coolant from the nozzle exit up to the injector (counterflow), station by
    station: gas -> hot wall -> channel (fin-corrected) in series, the coolant
    heated and its pressure dropped on the way. Returns per-station arrays (hot-
    wall and coolant-side wall temperature, coolant temperature, pressure,
    velocity, heat flux) and the totals. The pressure is set so the outlet sits at
    p_out (default P_OUT_MIN)."""
    p_out = P_OUT_MIN if p_out is None else p_out
    taw = adiabatic_wall_temperature(e)
    n = len(e.s)
    out = {k: np.zeros(n) for k in ("t_hot", "t_cold_wall", "t_coolant", "dp", "u", "q", "h_gas", "h_cool", "re")}
    m = e.mdot_fuel / ch.n
    tc, dp_acc, heat = T_FUEL_IN, 0.0, 0.0
    tw = 700.0
    for i in range(n - 1, -1, -1):
        rho, cp, mu, kc = ethanol(tc)
        w, d, tr = ch.width[i], ch.depth[i], ch.rib[i]
        a = ch.area()[i]
        u = m / (rho * a)
        dh = 4.0 * a / (2.0 * (w + d) + 2.0 * math.pi * d / ch.n)
        re = rho * u * dh / mu
        pr = mu * cp / kc
        h_c = gnielinski(re, pr, churchill(re, 0.0)) * kc / dh       # smooth-tube f: no credit for roughness
        mf = math.sqrt(2.0 * h_c / (K_WALL * tr))
        eta = math.tanh(mf * d) / (mf * d)
        pitch = 2.0 * math.pi * e.r[i] / ch.n
        r_c = 1.0 / (h_c * (w + 2.0 * eta * d))
        r_w = T_HOT * 1e-3 / (K_WALL * pitch)
        for _ in range(50):
            h_g = bartz(e, i, tw)
            r_g = 1.0 / (h_g * pitch)
            q = (taw[i] - tc) / (r_g + r_w + r_c)       # W per metre of wall, per channel
            new = taw[i] - q * r_g
            if abs(new - tw) < 1e-3:
                break
            tw = 0.5 * (tw + new)
        out["t_hot"][i], out["t_cold_wall"][i] = taw[i] - q * r_g, tc + q * r_c
        out["t_coolant"][i], out["dp"][i], out["u"][i] = tc, dp_acc, u
        out["q"][i], out["h_gas"][i], out["h_cool"][i], out["re"][i] = q / pitch, h_g, h_c, re
        if i > 0:
            ds = e.s[i] - e.s[i - 1]
            tc += q * ds / (m * cp)
            heat += q * ds * ch.n
            dp_acc += churchill(re, ch.rough / dh) * ds / dh * 0.5 * rho * u * u
    out["p"] = p_out + dp_acc - out["dp"]
    out["heat"] = heat
    out["dp_total"] = dp_acc
    out["t_out"] = tc
    return out


# ═══════════════════════════════════════════════════════════════════════════
#  Pressure design: the coolant is supercritical, the jacket sized for it
# ═══════════════════════════════════════════════════════════════════════════

def port_loss(e: Engine, d_port, rho=790.0, k=1.5):
    """Port, manifold and slot losses at one end: k velocity heads in the port."""
    u = e.mdot_fuel / rho / (math.pi * d_port ** 2 / 4.0)
    return k * 0.5 * rho * u * u


def meop(e: Engine, thermal=None) -> float:
    """Maximum expected operating pressure in the jacket (Pa): the inlet
    pressure that leaves P_OUT_MIN at the outlet, rounded up to 5 bar."""
    t = thermal or march(e, printed_channels(e))
    p_in = P_OUT_MIN + t["dp_total"] + 2.0 * port_loss(e, 2.0 * PORT_R * 1e-3)
    return 5e5 * math.ceil(p_in / 5e5)


def wall_for(p, radius, sigma_y, sigma_u, t_min):
    """Thin-shell wall (same units as radius) for pressure p: PROOF x p below yield and
    BURST x p below ultimate, in hoop tension; no thinner than t_min."""
    return max(t_min, radius * p * max(PROOF / sigma_y, BURST / sigma_u))


# ═══════════════════════════════════════════════════════════════════════════
#  Geometry: dimensions (mm)
# ═══════════════════════════════════════════════════════════════════════════

PORT_R = 6.0             # mm, inlet bore radius (finished as an ISO 6149-1 M22 x 1.5 port)
PORT_ANGLE = -60.0       # deg about the axis (from +x towards +z)
BOSS_R = 13.0            # mm, the inlet boss
INLET_A = (3.5, 7.0)     # mm, inlet volute's section radius, far side .. at the port
OUTLET_A = 7.0           # mm, outlet manifold's section radius (constant: 12 holes collect evenly)
FLOOR = 2.5              # mm, metal under the inlet manifold, above the exit plane
N_FEED = 12              # feed holes from the outlet manifold up through the injector face
FEED_R = 2.5             # mm
FLANGE_R = 98.0          # mm, injector flange outer radius
FLANGE_T = 12.0          # mm
N_BOLTS = 12             # M8, tapped from the face
BOLT_CIRCLE = 88.0       # mm, radius
BOLT_HOLE_R = 3.0        # mm, printed undersize: drilled 6.8 and tapped M8 x 16
BOLT_DEPTH = 16.0        # mm
MIN_MANIFOLD_WALL = 1.5  # mm
N_TAB = 640              # samples in each contour table


@dataclass
class Design:
    """Everything the geometry reads (mm), in the part's frame: y up along the
    axis, the nozzle exit plane at y = 0 (the build plate), the injector face at
    y_top."""
    e: Engine
    meop: float                       # Pa
    k_jacket: float                   # jacket thickness / its radius (the pressure rule)
    y_top: float
    tab_y0: float
    tab_dy: float
    gas: np.ndarray                   # radius of each layer at tab_y0 + i tab_dy
    floor: np.ndarray                 # channel floor (the hot wall's outside)
    ceil: np.ndarray                  # channel ceiling (the jacket's inside)
    outer: np.ndarray                 # the jacket's outside
    r_edge: float                     # inlet volute: inner edge (its section grows outward and up from it)
    t_in: float                       # its wall
    y_s0: float                       # inlet slots' floor
    u_face: float                     # inlet port face, along the port's axis
    r_out: float                      # outlet ring: centre radius and height
    y_out: float
    slot_out: float                   # outlet slots: outer end, floor, and the ceiling's height there
    y_t0: float
    y_tc: float

    def table(self, name):
        return getattr(self, name)

    def scale(self, name):
        """1 / the table's Lipschitz bound in y, so (r - R(y)) * scale is 1-Lipschitz."""
        t = self.table(name)
        return 1.0 / math.sqrt(1.0 + float(np.abs(np.diff(t)).max() / self.tab_dy) ** 2)

    def at(self, name, y):
        return np.interp(y, self.tab_y0 + self.tab_dy * np.arange(N_TAB), self.table(name))


def _offset_layer(e: Engine, off_mm, y_grid):
    """The wall offset `off_mm` (per station) along its outward normal, as a
    radius at each y of the grid (mm). Outside the contour it carries on level."""
    y = e.y * 1e3 + off_mm * np.sin(e.theta)
    r = e.r * 1e3 + off_mm * np.cos(e.theta)
    order = np.argsort(y)
    return np.interp(y_grid, y[order], r[order])


def design() -> Design:
    e = engine()
    p = meop(e)
    k_j = p * max(PROOF / SIGMA_Y_GRCOP, BURST / SIGMA_U_GRCOP)
    y_top = e.length * 1e3
    y0, y1 = -2.0, y_top + 2.0
    dy = (y1 - y0) / (N_TAB - 1)
    yg = y0 + dy * np.arange(N_TAB)
    ch = printed_channels(e)
    depth = ch.depth * 1e3
    t_jacket = np.maximum(1.0, k_j * (e.r * 1e3 + T_HOT + depth))
    gas = _offset_layer(e, np.zeros_like(depth), yg)
    floor = _offset_layer(e, np.full_like(depth, T_HOT), yg)
    ceil = _offset_layer(e, T_HOT + depth, yg)
    outer = _offset_layer(e, T_HOT + depth + t_jacket, yg)
    tan_p = math.tan(math.radians(PRINT_ANGLE))
    # Inlet: a crowned volute on the plate beside the nozzle's exit. Its inner
    # edge stands 1 mm of jacket clear of the channels; its section grows out
    # and up from that edge towards the port. Between each pair of ribs a slot
    # runs out from the channel to the volute's crest under one ceiling with
    # the crown's outer face (falling outward at the print angle), so the roof
    # over the inlet has no low point to print in mid-air; a collar of metal
    # under that same slope, t_in thick, closes it over.
    a_lo, a_hi = INLET_A
    near = (yg >= 0.0) & (yg <= FLOOR + 3.0 * a_hi)
    r_edge = float(ceil[near].max()) + MIN_WALL + 1.0
    t_in = wall_for(p, a_hi, SIGMA_Y_GRCOP, SIGMA_U_GRCOP, MIN_MANIFOLD_WALL)
    y_s0 = FLOOR + 1.0
    u_face = r_edge + 2.0 * a_hi + t_in + 22.0
    # Outlet: a crowned ring under the injector face, inside the flange, fed the
    # same way (the channels' tops and the slots share one ceiling, rising outward
    # at the print angle); feed holes up from its crown through the face.
    a_o = OUTLET_A
    r_out = float(outer[-1]) + a_o - 1.0
    t_o = wall_for(p, a_o, SIGMA_Y_GRCOP, SIGMA_U_GRCOP, MIN_MANIFOLD_WALL)
    y_out = y_top - 4.0 - (a_o + t_o) / math.cos(math.radians(PRINT_ANGLE))
    slot_out = r_out - a_o + 1.5
    y_tc = y_out + 2.0
    y_t0 = y_tc - (slot_out - float(floor[-1])) * tan_p - 2.5
    return Design(e=e, meop=p, k_jacket=k_j, y_top=y_top, tab_y0=y0, tab_dy=dy, gas=gas, floor=floor, ceil=ceil,
                  outer=outer, r_edge=r_edge, t_in=t_in, y_s0=y_s0, u_face=u_face,
                  r_out=r_out, y_out=y_out, slot_out=slot_out, y_t0=y_t0, y_tc=y_tc)


# ═══════════════════════════════════════════════════════════════════════════
#  One formula, two languages
# ═══════════════════════════════════════════════════════════════════════════
# The part's distance is written once below, against a tiny backend `m`: on
# NumPy it runs on arrays; on `_Trace` it records each operation as a WGSL
# `let`, which becomes the CustomSDF's body (as in example_heat_exchanger.py).
# The contour tables are parameters; a lookup reads them with a run-time index.

class _NP:
    sqrt, abs, floor, atan2, sin, cos = np.sqrt, np.abs, np.floor, np.arctan2, np.sin, np.cos
    min, max = np.minimum, np.maximum

    @staticmethod
    def where(c, a, b):
        return np.where(c, a, b)

    @staticmethod
    def clamp(x, lo, hi):
        return np.minimum(np.maximum(x, lo), hi)

    @staticmethod
    def hypot(a, b):
        return np.sqrt(a * a + b * b)


def _lit(x) -> str:
    if isinstance(x, _W):
        return x.s
    s = repr(float(x))
    if "e" not in s and "." not in s:
        s += ".0"
    return f"({s})" if s.startswith("-") else s


class _W:
    """A traced WGSL value."""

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
    __gt__ = lambda s, o: s._bin(o, ">")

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

    def sqrt(self, x): return self._f("sqrt", x)
    def abs(self, x): return self._f("abs", x)
    def floor(self, x): return self._f("floor", x)
    def sin(self, x): return self._f("sin", x)
    def cos(self, x): return self._f("cos", x)
    def atan2(self, y, x): return self._f("atan2", y, x)
    def min(self, a, b): return self._f("min", a, b)
    def max(self, a, b): return self._f("max", a, b)
    def clamp(self, x, lo, hi): return self._f("clamp", x, lo, hi)
    def where(self, c, a, b): return self._f("select", b, a, c)
    def hypot(self, a, b): return self.let(f"length(vec2<f32>({_lit(a)}, {_lit(b)}))")


_TABLES = ("gas", "floor", "ceil", "outer")


class _Params:
    """Named parameters (floats on NumPy, `k[i]` when tracing) and the contour
    tables after them."""

    def __init__(self, names, values, tr=None):
        self._i = {n: i for i, n in enumerate(names)}
        self._v, self._tr = values, tr
        self._base = {t: len(names) + j * N_TAB for j, t in enumerate(_TABLES)}

    def __getattr__(self, name):
        i = self._i[name]
        return _W(self._tr, f"k[{i}]") if self._tr is not None else self._v[i]

    def lut(self, m, table, y):
        """Linear interpolation in a table at y (clamped to its ends)."""
        u = m.clamp((y - self.tab_y0) * self.tab_inv_dy, 0.0, N_TAB - 1.0001)
        f = m.floor(u)
        b = self._base[table]
        if self._tr is not None:
            i = self._tr.let(f"u32({f.s})")
            lo = self._tr.let(f"k[{b}u + {i.s}]")
            hi = self._tr.let(f"k[{b + 1}u + {i.s}]")
        else:
            i = f.astype(np.int64) + b
            lo, hi = self._v[i], self._v[i + 1]
        return lo + (hi - lo) * (u - f)


def _scalars(d: Design):
    """The scalar parameters, by name."""
    c, s = math.cos(math.radians(PRINT_ANGLE)), math.sin(math.radians(PRINT_ANGLE))
    a_lo, a_hi = INLET_A
    amp = 0.5 * (a_hi - a_lo) / (d.r_edge + a_hi)
    phi = math.radians(PORT_ANGLE)
    return dict(
        tab_y0=d.tab_y0, tab_inv_dy=1.0 / d.tab_dy,
        c_gas=d.scale("gas"), c_floor=d.scale("floor"), c_ceil=d.scale("ceil"), c_outer=d.scale("outer"),
        y_top=d.y_top, dphi=2.0 * math.pi / N_CHANNELS, rib_half=0.5 * T_RIB, w_max=W_MAX,
        c_rib=1.0 / math.sqrt(1.0 + (math.pi / N_CHANNELS) ** 2),
        c50=c, s50=s,
        r_edge=d.r_edge, y_floor=FLOOR, a_mid=0.5 * (a_lo + a_hi), a_amp=amp, c_vol=1.0 / (1.0 + 3.0 * amp),
        t_in=d.t_in, r_port=d.r_edge + a_hi, y_port=FLOOR + a_hi,
        y_s0=d.y_s0,
        port_c=math.cos(phi), port_s=math.sin(phi), port_r=PORT_R, boss_r=BOSS_R, u_face=d.u_face,
        r_out=d.r_out, y_out=d.y_out, a_out=OUTLET_A, slot_out=d.slot_out, y_t0=d.y_t0, y_tc=d.y_tc,
        dphi_feed=2.0 * math.pi / N_FEED, feed_r=FEED_R,
        flange_r=FLANGE_R, flange_t=FLANGE_T, bolt_c=BOLT_CIRCLE, bolt_r=BOLT_HOLE_R, bolt_depth=BOLT_DEPTH,
    )


def _crowned(m, P, u, w):
    """A round section's 'radius' with a crown: the distance from the axis, and
    above the tangent points the distance along two faces at PRINT_ANGLE, so
    `<= a` is a disc with a pointed roof. Lipschitz 1."""
    h = m.hypot(u, w)
    return m.where(w > h * P.c50, m.abs(u) * P.s50 + w * P.c50, h)


def _fold(m, phi, period, offset=0.0):
    """phi folded into (-period / 2, period / 2] about the nearest offset + k period."""
    q = phi - offset
    return q - period * m.floor(q / period + 0.5)


def _inlet_roof(m, P, r, y, a):
    """The inlet's roof: the line of the volute crown's outer face (falling
    outward at PRINT_ANGLE, tangent to its circle), carried in over the slots."""
    return ((y - P.y_floor - a) * P.c50 + (r - P.r_edge - a) * P.s50 - a) * P.c_vol


def _coolant(m, P, x, y, z, r, phi):
    """The coolant's distance: channels, both manifolds and their slots, the
    inlet bore and the feed holes."""
    floor = P.lut(m, "floor", y)
    ang = _fold(m, phi, P.dphi, 0.5 * P.dphi)                   # ribs at (k + 1/2) dphi, channels at k dphi
    rib_half = m.max(P.rib_half, 0.5 * (P.dphi * floor - P.w_max))
    in_slot = (rib_half - m.abs(r * m.sin(ang))) * P.c_rib     # < 0 between two ribs
    below_floor = (floor - r) * P.c_floor
    top_roof = (y - P.y_tc) * P.c50 - (r - P.slot_out) * P.s50   # the channels' and outlet slots' ceiling
    channels = m.max(m.max(in_slot, below_floor), m.max((r - P.lut(m, "ceil", y)) * P.c_ceil, P.y_s0 - y))
    channels = m.max(channels, top_roof)
    # inlet: slots out through the jacket into a volute (its section shrinks away from the port)
    u = x * P.port_c + z * P.port_s
    v = z * P.port_c - x * P.port_s
    a = P.a_mid + P.a_amp * u
    roof = _inlet_roof(m, P, r, y, a)
    slots_in = m.max(m.max(in_slot, below_floor), m.max((r - P.r_edge - a) * P.c_vol, P.y_s0 - y))
    slots_in = m.max(slots_in, roof)
    volute = (_crowned(m, P, r - P.r_edge - a, y - P.y_floor - a) - a) * P.c_vol
    bore = m.max(_crowned(m, P, v, y - P.y_port) - P.port_r, m.max(P.r_port - u, u - P.u_face))
    # outlet: slots out into a constant ring, feed holes up through the face
    slots_out = m.max(m.max(in_slot, below_floor), m.max(r - P.slot_out, P.y_t0 - y))
    slots_out = m.max(slots_out, top_roof)
    ring = _crowned(m, P, r - P.r_out, y - P.y_out) - P.a_out
    fa = _fold(m, phi, P.dphi_feed)
    feed = m.max(m.hypot(r * m.cos(fa) - P.r_out, r * m.sin(fa)) - P.feed_r, P.y_out - y)
    d = m.min(m.min(channels, slots_in), m.min(volute, bore))
    return m.min(d, m.min(m.min(slots_out, ring), feed))


def _metal(m, P, x, y, z, r, phi, coolant):
    """The printed part: jacket, inlet manifold and boss, flange; minus the gas,
    the coolant and the bolt holes."""
    jacket = (r - P.lut(m, "outer", y)) * P.c_outer
    u = x * P.port_c + z * P.port_s
    v = z * P.port_c - x * P.port_s
    a = P.a_mid + P.a_amp * u
    shell = m.min(_crowned(m, P, r - P.r_edge - a, y - P.y_floor - a) - a - P.t_in,
                  m.max(r - P.r_edge - 2.0 * a - P.t_in, y - P.y_floor - a)) * P.c_vol   # on a skirt to the plate
    collar = m.max(_inlet_roof(m, P, r, y, a) - P.t_in * P.c_vol, (r - P.r_edge - a) * P.c_vol)
    shell = m.min(shell, collar)
    w = y - P.y_port
    boss = m.min(m.hypot(v, w) - P.boss_r, m.max(m.abs(v) - P.boss_r, w))
    boss = m.max(boss, m.max(P.r_edge - u, u - P.u_face))
    flange = m.max(r - P.flange_r, (P.y_top - P.flange_t - y) * P.c50 - (P.flange_r - r) * P.s50)
    outer = m.min(m.min(jacket, shell), m.min(boss, flange))
    outer = m.max(outer, m.max(-y, y - P.y_top))
    ba = _fold(m, phi, P.dphi_feed, 0.5 * P.dphi_feed)
    bolt = m.max(m.hypot(r * m.cos(ba) - P.bolt_c, r * m.sin(ba)) - P.bolt_r, P.y_top - P.bolt_depth - y)
    gas = (r - P.lut(m, "gas", y)) * P.c_gas
    return m.max(m.max(outer, -gas), m.max(-coolant, -bolt))


_METAL, _COOLANT = 0, 1


def _part(m, P, x, y, z, part, section):
    r = m.hypot(x, z)
    phi = m.atan2(z, x)
    c = _coolant(m, P, x, y, z, r, phi)
    if part == _METAL:
        d = _metal(m, P, x, y, z, r, phi, c)
    else:
        d = m.max(c, m.max(-y, y - P.y_top))
    if section:                       # the quarter facing +x, +z removed
        d = m.max(d, m.min(x, z))
    return d


class ChamberPart(CustomSDF):
    """The printed chamber (metal) or its coolant, in the part's frame: y up the
    axis, the exit plane on y = 0. Fields are 1-Lipschitz, not exact."""
    LIPSCHITZ = 1.0
    EXACT = False

    def __init__(self, part, d: Design, section=False, **kw):
        kw.setdefault("name", {_METAL: "Chamber", _COOLANT: "Coolant"}[part])
        super().__init__(**kw)
        self.part, self.design, self.section = part, d, bool(section)
        sc = _scalars(d)
        self._names = list(sc)
        self._values = np.array(list(sc.values()) + [v for t in _TABLES for v in d.table(t)], np.float64)
        tr = _Trace()
        P = _Params(self._names, None, tr)
        out = _part(tr, P, _W(tr, "p.x"), _W(tr, "p.y"), _W(tr, "p.z"), part, self.section)
        self.WGSL = "\n".join(tr.lines + [f"return {_lit(out)};"])

    def sdf_params(self):
        return tuple(float(v) for v in self._values)

    def sdf_numpy(self, p, k):
        P = _Params(self._names, np.asarray(k, np.float64))
        return _part(_NP, P, p[:, 0], p[:, 1], p[:, 2], self.part, self.section)

    def sdf_bounds(self):
        d = self.design
        rr = max(FLANGE_R, d.u_face) + 0.5
        return (-rr, -0.5, -rr), (rr, d.y_top + 0.5, rr)

    def local(self, pts):
        """The field at points (N, 3), on NumPy, float64."""
        pts = np.asarray(pts, np.float64).reshape(-1, 3)
        return self.sdf_numpy(pts, self.sdf_params())


# ═══════════════════════════════════════════════════════════════════════════
#  What printing gives: the assembly's mass and its joints, against the
#  milled liner with an electroformed closeout and welded-on parts
# ═══════════════════════════════════════════════════════════════════════════

RHO_NI = 8.9e3           # kg/m^3, electroformed nickel (the closeout)
SIGMA_Y_NI = 300e6       # Pa, electroformed nickel (process-dependent: 250 - 450)
SIGMA_U_NI = 450e6
RHO_STEEL = 8.0e3        # kg/m^3, 316L / 304L (manifold rings, port boss, flange)
SIGMA_Y_STEEL = 140e6    # Pa, 316L at ~450 K
SIGMA_U_STEEL = 450e6
MIN_WELDED_WALL = 1.5    # mm, a ring wall that takes a fusion weld


def build_objects(section=False, d: Design | None = None):
    """The chamber (printed metal) and its coolant (not printed), in the part's
    frame: axis up, the exit plane on the plate."""
    d = d or design()
    metal = ChamberPart(_METAL, d, section=section, info={"role": "Thrust chamber, GRCop-42"})
    coolant = ChamberPart(_COOLANT, d, section=section, info={"role": "Ethanol, supercritical"})
    metal.material = Material(color=COPPER, alpha=1.0, metallic=1.0, roughness=0.28, ior=1.45)
    coolant.material = Material(color=COOLANT, alpha=0.3, metallic=0.0, roughness=0.0, ior=1.33)
    coolant.printed = False
    return [metal, coolant], d


def measure_printed(d: Design, n=8_000_000, seed=11, backend="numpy"):
    """The printed part's metal volume (m^3), by Monte Carlo in its bounds
    (fixed seed; about 0.2 % standard error at the default n)."""
    metal = ChamberPart(_METAL, d)
    lo, hi = map(np.asarray, metal.sdf_bounds())
    rng = np.random.default_rng(seed)
    inside = 0
    for i in range(0, n, 1_000_000):
        P = lo + rng.random((min(1_000_000, n - i), 3)) * (hi - lo)
        inside += int((np.asarray(metal.evaluate(P, backend=backend)) < 0.0).sum())
    return inside / n * float(np.prod(hi - lo)) * 1e-9


def _along(e: Engine, f):
    """Integral of f (per metre of wall, an array per station) along the wall (m)."""
    return float(np.sum(0.5 * (f[1:] + f[:-1]) * np.diff(e.s)))


def conventional_build(d: Design):
    """The milled build, part by part: (mass kg, joints, joint length m) per item.
    Same contour, channel count and flow area, same MEOP and pressure rule."""
    e, p = d.e, d.meop
    ml = milled_channels(e)
    t_h = T_HOT * 1e-3
    r_ceil = e.r + t_h + ml.depth
    liner = RHO_GRCOP * _along(e, 2.0 * math.pi * (e.r + 0.5 * t_h) * t_h + ml.n * ml.rib * ml.depth)
    t_ni = np.array([wall_for(p, rc, SIGMA_Y_NI, SIGMA_U_NI, 1.0e-3) for rc in r_ceil])
    closeout = RHO_NI * _along(e, 2.0 * math.pi * (r_ceil + 0.5 * t_ni) * t_ni)
    # channel length under the closeout: the whole wall, inlet ring to outlet ring
    bond = ml.n * float(e.s[-1] - e.s[0])

    def ring(a_mm, r_mm):
        a, r = a_mm * 1e-3, r_mm * 1e-3
        t = wall_for(p, a, SIGMA_Y_STEEL, SIGMA_U_STEEL, MIN_WELDED_WALL * 1e-3)
        return RHO_STEEL * 2.0 * math.pi * r * 2.0 * math.pi * (a + 0.5 * t) * t, 2, 2 * 2.0 * math.pi * r

    a_hi = INLET_A[1]
    inlet = ring(a_hi, d.r_edge + a_hi)            # constant section: the volute's largest
    outlet = ring(OUTLET_A, d.r_out)
    r_bore = float(d.outer[-1]) * 1e-3
    flange = RHO_STEEL * math.pi * ((FLANGE_R * 1e-3) ** 2 - r_bore ** 2) * FLANGE_T * 1e-3
    boss_len = (d.u_face - (d.r_edge + 2.0 * a_hi)) * 1e-3
    boss = RHO_STEEL * math.pi * ((BOSS_R * 1e-3) ** 2 - (PORT_R * 1e-3) ** 2) * boss_len
    return {
        "liner (wrought GRCop-42, milled)": (liner, 0, 0.0),
        "closeout (electroformed Ni) on every land": (closeout, ml.n, bond),
        "inlet manifold ring (316L), 2 fillet welds": inlet,
        "outlet manifold ring (316L), 2 fillet welds": outlet,
        "injector flange (304L), welded to liner and closeout": (flange, 2, 2 * 2.0 * math.pi * r_bore),
        "inlet boss (316L), welded to the ring": (boss, 1, 2.0 * math.pi * BOSS_R * 1e-3),
    }


def compare(d: Design | None = None, measure_n=8_000_000):
    """Everything the report prints, as a dict."""
    d = d or design()
    e = d.e
    pr, ml = printed_channels(e), milled_channels(e)
    tp, tm = march(e, pr), march(e, ml)
    it = e.i_throat
    v_print = measure_printed(d, n=measure_n)
    conv = conventional_build(d)
    m_conv = sum(v[0] for v in conv.values())
    # the jackets alone, to show where the mass goes
    rc_p = e.r + (T_HOT * 1e-3) + pr.depth
    rc_m = e.r + (T_HOT * 1e-3) + ml.depth
    t_gr = np.array([wall_for(d.meop, r, SIGMA_Y_GRCOP, SIGMA_U_GRCOP, 1e-3) for r in rc_p])
    t_ni = np.array([wall_for(d.meop, r, SIGMA_Y_NI, SIGMA_U_NI, 1e-3) for r in rc_m])
    # hot-wall bending between ribs under the coolant-to-gas difference (a plate fixed at both ribs)
    p_gas = PC * np.where(np.arange(len(e.r)) <= it, 1.0, 0.0) + PC * (np.arange(len(e.r)) > it) * (
        (1.0 + 0.5 * (GAMMA - 1.0) * e.mach ** 2) ** (-GAMMA / (GAMMA - 1.0)))
    span = {}
    for ch, t in ((pr, tp), (ml, tm)):
        dp = t["p"] - p_gas
        sig = 0.5 * dp * (ch.width / (T_HOT * 1e-3)) ** 2
        span[ch.name] = (float(sig.max()), float(ch.width[int(np.argmax(sig))]))
    # the inlet ring: its velocity head against the channels' drop (what can unbalance the split)
    a_hi = INLET_A[1] * 1e-3
    q = e.mdot_fuel / ethanol(T_FUEL_IN)[0]
    head = 0.5 * ethanol(T_FUEL_IN)[0] * (0.5 * q / (math.pi * a_hi * a_hi)) ** 2
    joints = sum(v[1] for v in conv.values())
    length = sum(v[2] for v in conv.values())
    return dict(d=d, e=e, printed=pr, milled=ml, tp=tp, tm=tm, it=it,
                mass_printed=v_print * RHO_GRCOP, mass_conv=m_conv, conv=conv,
                jacket_printed=RHO_GRCOP * _along(e, 2.0 * math.pi * (rc_p + 0.5 * t_gr) * t_gr),
                jacket_conv=RHO_NI * _along(e, 2.0 * math.pi * (rc_m + 0.5 * t_ni) * t_ni),
                t_jacket=(t_gr, t_ni), span=span, ring_head=head,
                joints_conv=joints, joint_length_conv=length, parts_conv=len(conv))


def report(c=None):
    """Print the axial table and the comparison; returns compare()'s dict."""
    c = c or compare()
    d, e, tp, tm, it = c["d"], c["e"], c["tp"], c["tm"], c["it"]
    pr, ml = c["printed"], c["milled"]
    print("\nRegeneratively cooled thrust chamber: ethanol / LOX, printed in GRCop-42")
    print(f"  engine: {THRUST / 1e3:.0f} kN at sea level, {PC / 1e5:.0f} bar, O/F {OF}, Isp {e.isp:.0f} s, "
          f"{e.mdot:.2f} kg/s ({e.mdot_fuel:.3f} kg/s ethanol, all of it through the jacket)")
    print(f"  contour: throat {2e3 * e.rt:.1f} mm, chamber {2e3 * e.rc:.1f} mm (contraction {CONTRACTION:.0f}), "
          f"exit {2e3 * e.re:.1f} mm (expansion {e.eps:.2f}), cylinder {1e3 * e.l_cyl:.0f} mm, "
          f"injector face to exit {1e3 * e.length:.0f} mm; c* {e.cstar:.0f} m/s, Cf {e.cf:.3f}")
    print(f"  channels: {N_CHANNELS}, hot wall {T_HOT} mm, ribs {T_RIB} mm at the throat")
    print("\n  Along the wall (printed channels; coolant flows exit -> injector)")
    hdr = ("  {:>6} {:>6} {:>5} {:>6} {:>5} {:>6} {:>6} {:>6} {:>6} {:>5} {:>5} {:>5}")
    print(hdr.format("y mm", "R mm", "Mach", "hg", "q", "T hot", "T cw", "T cool", "p bar", "u m/s", "w mm", "d mm"))
    print(hdr.format("", "", "", "W/m2K", "MW/m2", "K", "K", "K", "", "", "", ""))
    stations = sorted(set(np.linspace(0, len(e.s) - 1, 13).astype(int).tolist() + [it]))
    for i in stations:
        mark = " <- throat" if i == it else ""
        print(hdr.format(f"{1e3 * e.y[i]:.0f}", f"{1e3 * e.r[i]:.1f}", f"{e.mach[i]:.2f}", f"{tp['h_gas'][i]:.0f}",
                         f"{tp['q'][i] / 1e6:.1f}", f"{tp['t_hot'][i]:.0f}", f"{tp['t_cold_wall'][i]:.0f}",
                         f"{tp['t_coolant'][i]:.0f}", f"{tp['p'][i] / 1e5:.1f}", f"{tp['u'][i]:.1f}",
                         f"{1e3 * pr.width[i]:.2f}", f"{1e3 * pr.depth[i]:.2f}") + mark)
    print("\n  Thermal: printed channels against the milled liner (same alloy, count, flow area)")
    row = "  {:<40}{:>12}{:>12}"
    print(row.format("", "printed", "milled"))
    for label, f in (("channel at the throat, w x d (mm)", lambda ch, t: f"{1e3 * ch.width[it]:.2f}x{1e3 * ch.depth[it]:.2f}"),
                     ("channel in the chamber, w x d (mm)", lambda ch, t: f"{1e3 * ch.width[0]:.2f}x{1e3 * ch.depth[0]:.2f}"),
                     ("hot wall at the throat (K)", lambda ch, t: f"{t['t_hot'][it]:.0f}"),
                     ("hottest hot wall (K)", lambda ch, t: f"{t['t_hot'].max():.0f}"),
                     ("coolant-side wall at the throat (K)", lambda ch, t: f"{t['t_cold_wall'][it]:.0f}"),
                     ("heat into the coolant (kW)", lambda ch, t: f"{t['heat'] / 1e3:.0f}"),
                     ("coolant in -> out (K)", lambda ch, t: f"{T_FUEL_IN:.0f}->{t['t_out']:.0f}"),
                     ("channel pressure drop (bar)", lambda ch, t: f"{t['dp_total'] / 1e5:.2f}")):
        print(row.format(label, f(pr, tp), f(ml, tm)))
    print(f"  -> parity at the throat: {tp['t_hot'][it]:.0f} K against {tm['t_hot'][it]:.0f} K, "
          f"{T_LIMIT_GRCOP - tp['t_hot'][it]:.0f} K under the {T_LIMIT_GRCOP:.0f} K GRCop-42 limit either way. "
          f"Milling sets the depth freely, so it\n     can match any section the printed channel has where it matters; "
          f"its smoother channels cost less pressure.")
    print(f"\n  Pressure: the jacket runs above ethanol's critical pressure ({P_CRIT_ETHANOL / 1e5:.1f} bar), so the "
          f"coolant can't boil though its wall reaches {tp['t_cold_wall'].max():.0f} K")
    print(f"    outlet {P_OUT_MIN / 1e5:.1f} bar, inlet {tp['p'][-1] / 1e5:.1f} bar + port losses: MEOP {d.meop / 1e5:.0f} bar "
          f"(the injector then drops {P_OUT_MIN / 1e5 - PC / 1e5:.0f} bar: a pump-fed engine)")
    t_gr, t_ni = c["t_jacket"]
    print(f"    jacket for MEOP (proof {PROOF} x on yield, burst {BURST} x on ultimate): GRCop-42 "
          f"{1e3 * t_gr[0]:.1f} / {1e3 * t_gr[it]:.1f} / {1e3 * t_gr[-1]:.1f} mm, electroformed Ni "
          f"{1e3 * t_ni[0]:.1f} / {1e3 * t_ni[it]:.1f} / {1e3 * t_ni[-1]:.1f} mm (chamber / throat / exit)")
    for name, (sig, w) in c["span"].items():
        print(f"    hot wall bending between ribs, {name}: {sig / 1e6:.0f} MPa at its widest channel ({1e3 * w:.2f} mm)")
    print(f"    inlet volute: velocity head {c['ring_head'] / 1e3:.1f} kPa at the port against {tp['dp_total'] / 1e5:.1f} bar "
          f"down the channels: the split is even either way; the taper saves metal, not flow")
    print("\n  The assembly: one printed part against the milled build")
    for k, (m, n, length) in c["conv"].items():
        print(f"    {k:<56}{m:6.2f} kg  {n:4d} joint(s) {length:6.2f} m")
    mp, mc = c["mass_printed"], c["mass_conv"]
    print(row.format("", "printed", "milled"))
    print(row.format("mass of the cooled assembly (kg)", f"{mp:.2f}", f"{mc:.2f}"))
    print(row.format("  of which the jacket / closeout (kg)", f"{c['jacket_printed']:.2f}", f"{c['jacket_conv']:.2f}"))
    print(row.format("parts", "1", f"{c['parts_conv']}"))
    print(row.format("brazed, welded or electroformed joints", "0", f"{c['joints_conv']}"))
    print(row.format("length of those joints (m)", "0", f"{c['joint_length_conv']:.1f}"))
    print(f"  -> mass: the printed part is {mp / mc:.2f}x the milled build's. GRCop-42 is weaker than electroformed "
          f"nickel, so its jacket is thicker; the\n     integral manifolds and flange win back less than that costs. "
          f"Nothing physical clears 2x here.")
    print(f"  -> what printing removes is the joints: {c['joints_conv']} bonded or welded joints, "
          f"{c['joint_length_conv']:.0f} m of them, {N_CHANNELS} hidden under the closeout, to none. "
          f"That is a count of leak paths\n     and inspections, not physics.")
    return c


# ═══════════════════════════════════════════════════════════════════════════
#  Scene, render, export
# ═══════════════════════════════════════════════════════════════════════════

COPPER = (0.86, 0.45, 0.28)       # GRCop-42 is a copper alloy
COOLANT = (0.10, 0.30, 0.95)


def build_scene(*, res=(1280, 720), headless=False, show_controls=False, section=True) -> Scene:
    """The interactive example: the chamber standing as it prints, nozzle down,
    a quarter cut away."""
    objs, d = build_objects(section=section)
    h = d.y_top
    camera = Camera(pos=(1.6 * h, 0.95 * h, 1.6 * h), target=(0.0, 0.45 * h, 0.0))
    return Scene(name="Regen Thrust Chamber", res=res, camera=camera, objects=objs,
                 show_controls=show_controls, rt_enabled=False, headless=headless)


def render(path, quick=False):
    """A headless path-traced picture: the chamber laid on its side, nozzle to
    the right, the upper front quarter cut away so the channels show along the
    whole contour, the coolant in blue glass."""
    res, spp = ((800, 500), 24) if quick else ((1600, 1000), 256)
    objs, d = build_objects(section=True)
    for o in objs:                                     # local y (the axis) to world -x, centred
        o.orientation = (0.0, 0.0, math.sqrt(0.5), math.sqrt(0.5))
        o.center = (0.5 * d.y_top, 0.0, 0.0)
    h = d.y_top
    camera = Camera(pos=(-0.2 * h, 0.8 * h, 1.45 * h), target=(0.0, -0.04 * h, 0.0))
    scene = Scene(name="Regen Thrust Chamber", res=res, camera=camera, objects=objs, headless=True,
                  build_volume=None, background_color=(0.02, 0.02, 0.03), use_gradient=False)
    scene.show_bbox = False
    scene.show_floor = False
    scene.set_skylight(color=(0.8, 0.85, 0.9), intensity=0.35)
    scene.set_sun_lighting(direction=(-0.35, 0.75, 0.55), color=(1.0, 0.97, 0.92), intensity=3.0)
    scene.render_mode = "full"            # glass, metal and bounced light (the window opens in "low")
    scene.save_image(path, samples=spp, bounces=6)
    print(f"  wrote {path}")


def export_stl(path, voxel=0.2):
    """The printed part (no coolant), meshed in blocks at `voxel` mm, with a build record."""
    from fluidform import MarchingCubes
    objs, _ = build_objects()
    scene = Scene(headless=True, objects=objs, name="Regen Thrust Chamber")
    return MarchingCubes.export_sdf_to_stl(scene, path, voxel=voxel, printed_only=True, record=True)


if __name__ == "__main__":
    args = sys.argv[1:]

    def _opt(name):
        return args[args.index(name) + 1] if name in args else None

    if "--report" in args:
        report()
    elif "--render" in args:
        render(_opt("--render"), quick="--quick" in args)
    elif "--stl" in args:
        export_stl(_opt("--stl"))
    else:
        build_scene(show_controls=True).start()
