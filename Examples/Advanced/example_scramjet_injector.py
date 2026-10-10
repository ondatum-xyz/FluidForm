"""Interactive FluidForm scramjet: an axisymmetric, hydrogen-precooled engine
that prints as it stands (a mock-up).

A round scramjet printed with its axis along the build direction (Y): the
nozzle exit sits on the bed and the inlet spike points up. Top to bottom,
the way the air goes:

    * Inlet: a 12° conical spike and a cowl whose lip sits on the spike's
      conical shock at the design Mach number (Taylor-Maccoll, solved at
      build time). The annulus contracts to a throat just behind the lip.
    * Precooler: behind the throat the centre-body narrows and the annulus
      widens; 12 hollow vanes cross it, each with one hydrogen channel
      running down through it from the centre-body to the cowl.
    * Isolator and combustor: an annulus round the centre-body. The 12
      injectors come in through the cowl wall at 30° to the axis.
    * Nozzle: the outer wall flares out at 15° about a straight plug (the
      centre-body), cut off at the bed.

Hydrogen cools both the inlet's walls and the air, and then it burns.
All 12 paths are identical, so the flow splits evenly by symmetry:

    1. In through a bore up the plug's axis (the port is on the bed face)
       to a 12-way star inside the spike.
    2. Spike: 12 channels down under the spike's skin, over the shoulder
       and down the centre-body (regenerative cooling of the spike, the
       hottest wall).
    3. Precooler: each channel crosses the air inside its vane, outwards and
       down at 55°, into the cowl. The air is cooled here.
    4. Cowl: up the cowl's inner layer to a pointed hairpin just behind the
       lip, then down its outer layer (regenerative cooling of the cowl
       and lip).
    5. Fuel: down the outer layer to the combustor, then inwards and down
       to its orifice in the combustor wall.

    * Airflow (pale; `--air`) — capture lip to nozzle exit.
    * Hydrogen (cyan)       — bore, star, the 12 channels and orifices.
    * Structure (copper)    — the printed engine, one piece. A quarter is
                              cut away (inside the SDFs) through two vanes'
                              mid-planes, so the channels show in section.

Printing
--------
Why nozzle-down: in that orientation nothing hangs. With the inlet down,
the cowl lip would be a ring with nothing under it. With the nozzle down,
the only thing that could hang is the spike's tail cone, so the centre-body
runs the full length instead (an annular combustor and a truncated plug
nozzle) and stands on the bed itself. Going up, each surface either narrows
or widens at no more than 40° from vertical: the cowl's outer belt, the
flare above the throat, the centre-body's taper under the shoulder (30°
from vertical) and the combustor and nozzle walls. The underside of each
vane slopes at 55°, parallel to its channel, from the cowl up to the
centre-body. Every channel segment is at least 55° from horizontal
(`self_supporting_deg + 5° = 50°` is the house minimum), so there are no
horizontal bores. The bore's top and the hairpin's apex are pointed.
`Tests/test_scramjet_injector.py` checks this layer by layer and checks
that the print has no sealed pockets (none can form: every space opens to
the bore's port on the bed, the lip or the nozzle exit).

The estimate printed at startup (`precool_estimate`) is first order. It
assumes a stated flight condition, wall heat flux and material, with
Dittus-Boelter on both sides of the precooler and no shocks or combustion
in the duct. It shows how much the precooler can cool the air and whether
the hydrogen's heat sink is the right order of magnitude for the load.
The geometry is generic: none of it is a performance claim.

Run:
    python3 Examples/Advanced/example_scramjet_injector.py
    python3 Examples/Advanced/example_scramjet_injector.py --air    # show the airflow

Startup (Apple M-series, Direct mode): about 4.3 s on a cold kernel cache
(the old rectangular mock-up took 5.8 s) and about 1.2 s once cached, a
third of a second of it baking the meridional grid; about 20 ms a frame at
1280x720.
"""

import math
import sys
from dataclasses import dataclass

import numpy as np
import taichi as ti

from fluidform.GeometryObject import GeometryObject, Material
from fluidform.SceneRenderer import BuildVolume, Camera, Scene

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
WALL_T = 6.0                 # cowl / casing wall, room for two channel layers
NOZZLE_EXIT_T = 3.0          # wall at the nozzle exit (tapers from WALL_T)
LIP_FLARE_DEG = 10.0         # cowl's outer surface behind the lip
LIP_FLAT = 0.5               # blunt lip (a flat facing up)
N_CHANNELS = 12              # vanes = spike channels = cowl hairpins = injectors
CHANNEL_R = 0.6
CHANNEL_WALL = 0.8           # skin over every channel
BORE_R = 1.8                 # axial supply bore
VANE_SLOPE_DEG = 55.0        # vane channel and vane underside, from horizontal
VANE_SKIN = 0.6              # vane wall either side of its channel
VANE_FIN = 12.0              # vane depth below its channel (fin area)
INJECT_DEG = 60.0            # injectors, from horizontal (30° to the axis)
SELF_SUPPORTING_DEG = 45.0   # printer's overhang limit, from horizontal
OVERHANG_MARGIN_DEG = 5.0

# ── Materials ────────────────────────────────────────────────────────────────
HYDROGEN_GLASS = dict(color=(0.10, 0.70, 0.95), ior=1.33)
AIR_GLASS = dict(color=(0.85, 0.92, 1.00), ior=1.0, alpha=0.05)
COPPER = dict(color=(0.86, 0.45, 0.28), roughness=0.3)   # GRCop-42-like copper alloy


def _glass(color, ior, alpha=0.3) -> Material:
    return Material(color=ti.Vector(list(color)), alpha=alpha, metallic=0.0, roughness=0.0, ior=ior)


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
    channel: list        # one hydrogen channel: hub -> ... -> orifice (u, y)
    vane: list           # one vane's polygon (u, y)
    vane_t: float
    y_vane_top: float
    stations: dict       # named (r, y) points along the channel, for checks
    n: int


def design(mach: float = MACH, r_lip: float = R_LIP, cone_deg: float = CONE_DEG, n: int = N_CHANNELS,
           channel_r: float = CHANNEL_R, wall_t: float = WALL_T) -> ScramjetDesign:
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
    # Outside: the flowpath plus the wall (tapering to the nozzle exit), and
    # a 10° flare behind the blunt lip; they meet at the cowl's belt.
    tf = math.tan(math.radians(LIP_FLARE_DEG))
    r_top = r_lip + LIP_FLAT
    d_belt = (r_lip + wall_t - r_top) / (tf + tw)
    casing = [(r_exit + NOZZLE_EXIT_T, 0.0), (R_COMBUSTOR_EXIT + wall_t, y(d_comb)), (R_DUCT + wall_t, y(ISOLATOR_END)),
              (R_DUCT + wall_t, y(d_duct)), (r_top + d_belt * tf, y(d_belt)), (r_top, y_lip)]
    r_spike_lip = spike_len * tc
    body = [(0.0, 0.0)] + casing + [(r_spike_lip, y_lip), (0.0, y_tip)]
    # The air reaches half a millimetre above the lip, so the structure's
    # top face there isn't a shared boundary.
    top = y_lip + 0.5
    air = [(R_CB, 0.0), (R_CB, y(d_taper)), (R_SHOULDER, y(d_shoulder)), ((y_tip - top) * tc, top),
           (r_lip, top)] + outer

    # The hydrogen channel, one polyline in a vane's mid-plane. Layers sit
    # a skin plus a channel radius in from each wall.
    w = CHANNEL_WALL + channel_r
    shell = _offset(inner[::-1], -w)                      # tip -> plug, offset inwards
    cowl_in = _offset(outer[:3], w)                        # lip -> isolator, offset outwards
    cowl_out = _offset(casing[::-1], -w)                   # lip -> nozzle exit, offset inwards
    sv = math.tan(math.radians(VANE_SLOPE_DEG))
    # Star: arms leave the bore's top and land on the spike layer where the
    # spike is 7.5 mm in radius (12 channels at a 2.9 mm pitch).
    y_arm = y_tip - 7.5 / tc
    r_arm = _interp_r(shell[:2], y_arm)
    hub = (0.0, y_arm + r_arm * sv)
    y_vane_top = y(d_duct + 0.5)
    e1 = (R_CB - w, y_vane_top - 2.0)
    e2 = (R_DUCT + w, e1[1] - (R_DUCT + w - e1[0]) * sv)
    apex = _intersect(cowl_in[0], cowl_in[1], cowl_out[0], cowl_out[1])
    # Injector: from the outer layer just inside the combustor, inwards and
    # down at INJECT_DEG until it's 0.8 mm into the air.
    si = math.tan(math.radians(INJECT_DEG))
    y_i0 = y(ISOLATOR_END + 1.0)
    r_i0 = _interp_r(cowl_out, y_i0)
    yy = y_i0
    for _ in range(60):                                    # fixed point: ro(y) at the orifice
        r_i1 = _interp_r(outer, yy) - 0.8
        yy = y_i0 - (r_i0 - r_i1) * si
    i1 = (r_i1, yy)
    shell_mid = [tuple(p) for p in shell[1:] if p[1] > e1[1]]       # the shoulder and taper corners
    out_mid = [tuple(p) for p in cowl_out[1:] if p[1] > y_i0]       # belt, foot of the belt
    channel = ([hub, (r_arm, y_arm)] + shell_mid + [e1, e2, tuple(cowl_in[1]), tuple(apex)] + out_mid
               + [(r_i0, y_i0), i1])
    channel = [(float(a), float(b)) for a, b in channel]
    # The vane: a plate from the centre-body to the cowl, its top level with
    # the end of the contraction, its underside parallel to the channel and
    # VANE_FIN below it (fin area, short enough to stay near the channel's
    # temperature in copper).
    off = w / math.cos(math.radians(VANE_SLOPE_DEG)) + VANE_FIN

    def yb(u):
        return e1[1] - (u - e1[0]) * sv - off

    # The outline runs 3 mm into each wall so that max(air, -vane) stays a
    # close bound on the distance where the vane meets them.
    u0, u1 = R_CB - 3.0, R_DUCT + 3.0
    vane = [(u0, y_vane_top), (u1, y_vane_top), (u1, yb(u1)), (u0, yb(u0))]
    tip_bore = BORE_R * math.tan(math.radians(VANE_SLOPE_DEG))
    bore = [(0.0, -1.0), (BORE_R, -1.0), (BORE_R, hub[1]), (0.0, hub[1] + tip_bore)]
    stations = dict(hub=hub, arm=(r_arm, y_arm), e1=e1, e2=e2, apex=tuple(apex), i0=(r_i0, y_i0), orifice=i1)
    return ScramjetDesign(
        shock_deg=beta, y_lip=y_lip, y_tip=y_tip, inner=inner, outer=outer, casing=casing, air=air, body=body,
        bore=bore, channel=channel, vane=[(float(a), float(b)) for a, b in vane], vane_t=2.0 * (channel_r + VANE_SKIN),
        y_vane_top=y_vane_top, stations={k: (float(v[0]), float(v[1])) for k, v in stations.items()}, n=n)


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


def _mu_air(T):
    return 1.716e-5 * (T / 273.15) ** 1.5 * (273.15 + 110.4) / (T + 110.4)


def _mu_h2(T):
    return 8.9e-6 * (T / 300.0) ** 0.68


def precool_estimate(geo: ScramjetDesign, mach: float = MACH, altitude_m: float = 25000.0,
                     equivalence: float = 1.0, t_h2_in: float = 100.0, wall_flux_mw_m2: float = 1.0,
                     t_limit: float = 1000.0) -> dict:
    """First-order heat balance (not a CFD result). Every assumption:

    * Standard atmosphere at `altitude_m` (isothermal 216.65 K above 11 km),
      flight at `mach`. Full capture: the lip is on the shock, so the inlet
      swallows the free-stream tube of radius R_LIP.
    * The air reaching the precooler is at its adiabatic-wall (recovery)
      temperature, T (1 + r (gamma-1)/2 M²) with r = Pr^(1/3): the inlet
      slows it but doesn't change its stagnation enthalpy.
    * Hydrogen at the equivalence ratio, entering at `t_h2_in`; cp constant.
    * The spike and the cowl's internal wall, lip to vanes, take
      `wall_flux_mw_m2` uniformly (regenerative load).
    * Precooler: the vanes' faces only (the duct walls are left out).
      Dittus-Boelter on the air side (Nu = 0.023 Re^0.8 Pr^0.3, cooling) in
      the passages between vanes, and on the hydrogen side (Pr^0.4,
      heating) in the 12 vane channels. Each vane is a fin of half its mean
      height, in a copper alloy (`K_WALL`). The wall's own conduction
      resistance is ignored. Effectiveness from NTU for cross-flow with
      both streams unmixed.
    * Order: spike, then precooler, then cowl, then injection.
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
    q = wall_flux_mw_m2 * 1e6
    a_spike = _frustum_area(geo.inner, geo.y_vane_top, geo.y_tip) * 1e-6
    a_cowl = _frustum_area(geo.outer, geo.y_vane_top, geo.y_lip) * 1e-6
    q_spike, q_cowl = q * a_spike, q * a_cowl
    t1 = t_h2_in + q_spike / c_h2
    # Precooler, air side.
    ri, ro, n, tv = R_CB * 1e-3, R_DUCT * 1e-3, geo.n, geo.vane_t * 1e-3
    a_ff = math.pi * (ro ** 2 - ri ** 2) - n * tv * (ro - ri)
    perim = 2 * math.pi * (ro + ri) + 2 * n * (ro - ri)
    dh = 4 * a_ff / perim
    re_a = (m_air / a_ff) * dh / _mu_air(t_aw)
    k_a = _mu_air(t_aw) * CP_AIR_HOT / PR_AIR
    h_a = 0.023 * re_a ** 0.8 * PR_AIR ** 0.3 * k_a / dh
    vane = np.array(geo.vane)                      # top edge, then the underside from the cowl in
    us = np.linspace(R_CB, R_DUCT, 200)
    height = geo.y_vane_top - np.interp(us, vane[[3, 2], 0], vane[[3, 2], 1])
    face = float(np.sum(0.5 * (height[1:] + height[:-1]) * np.diff(us))) * 1e-6
    a_air = 2 * n * face
    l_fin = 0.5 * face / (ro - ri)
    m_fin = math.sqrt(2 * h_a / (K_WALL * tv))
    eta = math.tanh(m_fin * l_fin) / (m_fin * l_fin)
    # Hydrogen side.
    e1, e2 = np.array(geo.stations["e1"]), np.array(geo.stations["e2"])
    l_ch, d_ch = np.linalg.norm(e2 - e1) * 1e-3, 2 * CHANNEL_R * 1e-3
    t_mean = t1 + 150.0
    re_h = 4 * (m_h2 / n) / (math.pi * d_ch * _mu_h2(t_mean))
    k_h = _mu_h2(t_mean) * CP_H2 / PR_H2
    h_h = 0.023 * re_h ** 0.8 * PR_H2 ** 0.4 * k_h / d_ch
    a_h2 = n * math.pi * d_ch * l_ch
    ua = 1.0 / (1.0 / (eta * h_a * a_air) + 1.0 / (h_h * a_h2))
    c_min, c_max = min(c_air, c_h2), max(c_air, c_h2)
    cr, ntu = c_min / c_max, ua / c_min
    eff = 1.0 - math.exp((1.0 / cr) * ntu ** 0.22 * (math.exp(-cr * ntu ** 0.78) - 1.0))
    q_pc = eff * c_min * (t_aw - t1)
    t2 = t1 + q_pc / c_h2
    t3 = t2 + q_cowl / c_h2
    load = q_spike + q_pc + q_cowl
    sink = c_h2 * (t_limit - t_h2_in)
    return dict(rho=rho, V=V, p=p, m_air=m_air, m_h2=m_h2, t0=t0, t_aw=t_aw, a_cap_mm2=a_cap * 1e6,
                q_spike_kw=q_spike / 1e3, q_cowl_kw=q_cowl / 1e3, q_pc_kw=q_pc / 1e3, load_kw=load / 1e3,
                sink_kw=sink / 1e3, margin=sink / load, dT_air=q_pc / c_air, dT_h2_pc=q_pc / c_h2,
                t_h2=(t_h2_in, t1, t2, t3), h_air=h_a, h_h2=h_h, re_air=re_a, re_h2=re_h, eta_fin=eta,
                ntu=ntu, eff=eff, ua=ua, area_air_cm2=a_air * 1e4, area_h2_cm2=a_h2 * 1e4,
                max_air_drop=sink / c_air, per_channel_g_s=m_h2 / n * 1e3)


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


@ti.data_oriented
class Meridian:
    """The design's 2D fields, baked once on a grid in the meridional plane
    (h = 0.1 mm) and read back bilinearly: `rad` holds (body, air, bore)
    over (r, y), signed distances to their polygons of revolution; `sec`
    holds (channel, vane) over (u, y), a vane's mid-plane: the distance to
    the hydrogen channel's centreline and the signed distance to the vane's
    outline. A few loads replace about fifty unrolled polygon edges per
    part, which is what kept the kernel's compile time down."""

    def __init__(self, geo: ScramjetDesign, h: float = 0.1):
        self.h = h
        self.y0 = -2.0
        r_max = max(r for r, _ in geo.casing) + 2.0
        self.nx = int(math.ceil(r_max / h)) + 1
        self.ny = int(math.ceil((geo.y_tip + 2.0 - self.y0) / h)) + 1
        r = np.arange(self.nx) * h
        y = self.y0 + np.arange(self.ny) * h
        R, Y = np.meshgrid(r, y, indexing="ij")
        rad = np.stack([_np_polygon(R, Y, _mirror(geo.body)), _np_polygon(R, Y, geo.air),
                        _np_polygon(R, Y, _mirror(geo.bore))], axis=-1)
        sec = np.stack([_np_polyline(R, Y, geo.channel), _np_polygon(R, Y, geo.vane)], axis=-1)
        self.rad = ti.Vector.field(3, ti.f32, shape=(self.nx, self.ny))
        self.sec = ti.Vector.field(2, ti.f32, shape=(self.nx, self.ny))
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
    tile space without overlapping. The air is the flowpath less the vanes;
    the hydrogen is the channels and bore less the air, inside the body;
    the structure is the body less both."""

    direct_sdf = True

    def __init__(self, part: int, geo: ScramjetDesign, meridian: Meridian, cut="quarter", **kwargs):
        super().__init__(**kwargs)
        if cut not in _CUTS:
            raise ValueError(f"cut must be one of {sorted(map(str, _CUTS))}")
        self.part, self.geo, self.cut = part, geo, _CUTS[cut]
        self.meridian = meridian
        self.center = ti.Vector([0.0, 0.0, 0.0])
        self.half_t = 0.5 * geo.vane_t
        self.ch_r = CHANNEL_R
        self.sector = 2.0 * math.pi / geo.n
        if part == _AIR:
            R, y0, y1 = max(r for r, _ in geo.air), -0.5, geo.y_lip + 1.0
        elif part == _HYDROGEN:
            R, y0, y1 = max(r for r, _ in geo.channel) + CHANNEL_R, -0.5, geo.bore[-1][1] + 0.5
        else:
            R, y0, y1 = max(r for r, _ in geo.casing), -0.5, geo.y_tip + 0.5
        self.bounds_min = (-R - 0.5, y0, -R - 0.5)
        self.bounds_max = (R + 0.5, y1, R + 0.5)

    def aabb_hint(self):
        return self.bounds_min, self.bounds_max

    @ti.func
    def _fields(self, q: ti.math.vec3):
        """(body, air, hydrogen) at q."""
        r = ti.sqrt(q.x * q.x + q.z * q.z)
        # The vanes' sector: fold the angle onto the nearest vane's mid-plane.
        th = ti.atan2(q.z, q.x)
        dth = th - self.sector * ti.round(th / self.sector)
        u, v = r * ti.cos(dth), r * ti.sin(dth)
        rad = self.meridian._at(self.meridian.rad, r, q.y)
        sec = self.meridian._at(self.meridian.sec, u, q.y)
        e = ti.Vector([sec[1], ti.abs(v) - self.half_t])
        vane = ti.min(ti.max(e.x, e.y), 0.0) + ti.Vector([ti.max(e.x, 0.0), ti.max(e.y, 0.0)]).norm()
        air = ti.max(rad[1], -vane)
        ch = ti.min(ti.sqrt(sec[0] * sec[0] + v * v) - self.ch_r, rad[2])
        return rad[0], air, ch

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        q = p - self.center
        body, air, ch = self._fields(q)
        d = 0.0
        if ti.static(self.part == _AIR):
            d = air
        elif ti.static(self.part == _HYDROGEN):
            d = ti.max(ti.max(ch, -air), body)
        else:
            d = ti.max(body, -ti.min(air, ch))
        if ti.static(self.cut == 1):
            d = ti.max(d, ti.min(q.x, q.z))      # a quarter off, through two vanes' mid-planes
        elif ti.static(self.cut == 2):
            d = ti.max(d, q.z)                   # the front half off
        return d


# ── Assembly ─────────────────────────────────────────────────────────────────

def build_scramjet_objects(cut="quarter", show_air: bool = True, **params):
    """Hydrogen, structure and (optionally) the airflow. ``cut`` is the
    section: "quarter" (x > 0, z > 0 removed), "half" (z > 0 removed) or
    None (as printed). Other keyword arguments go to `design()`."""
    geo = design(**params)
    mer = Meridian(geo)
    h2 = ScramjetPart(_HYDROGEN, geo, mer, cut, name="Hydrogen",
                      info={"role": "Bore, star, 12 channels: spike, precooler vanes, cowl hairpins, injectors"})
    struct = ScramjetPart(_STRUCTURE, geo, mer, cut, name="Structure", info={"role": "Printed engine, one piece"})
    air = ScramjetPart(_AIR, geo, mer, cut, name="Airflow", info={"role": "Lip to nozzle exit"})
    h2.material = _glass(**HYDROGEN_GLASS)
    air.material = _glass(**AIR_GLASS)
    struct.material = Material(color=ti.Vector(list(COPPER["color"])), alpha=1.0, metallic=1.0,
                               roughness=COPPER["roughness"], ior=1.45)
    h2.printed = air.printed = False
    return [h2, struct] + ([air] if show_air else []), geo


def print_design(geo: ScramjetDesign) -> None:
    e = precool_estimate(geo)
    r_exit = geo.outer[-1][0]
    a_thr = min(math.pi * (_interp_r(geo.outer, y) ** 2 - _interp_r(geo.inner, y) ** 2)
                for y in np.linspace(geo.y_vane_top, geo.y_lip, 400))
    th = e["t_h2"]
    print(f"Axisymmetric scramjet mock-up: {geo.y_tip:.0f} mm tall, nozzle down, exit diameter {2 * r_exit:.0f} mm; "
          f"lip on the Mach {MACH:g} cone shock ({CONE_DEG:g}° cone, shock {geo.shock_deg:.1f}°), "
          f"capture {e['a_cap_mm2']:.0f} mm², throat {a_thr:.0f} mm² (contraction {e['a_cap_mm2'] / a_thr:.1f})")
    print(f"  Hydrogen: {geo.n} identical paths, {2 * CHANNEL_R:.1f} mm bore: spike -> precooler vane -> "
          f"cowl hairpin -> injector at {90 - INJECT_DEG:g}° to the axis")
    print(f"  First-order precooler estimate, Mach {MACH:g} at 25 km, phi = 1, 1 MW/m² on the inlet walls:\n"
          f"    air {e['m_air'] * 1e3:.0f} g/s at T0 {e['t0']:.0f} K (recovery {e['t_aw']:.0f} K); "
          f"hydrogen {e['m_h2'] * 1e3:.2f} g/s ({e['per_channel_g_s']:.2f} g/s a channel)\n"
          f"    precooler: h air {e['h_air']:.0f} / H2 {e['h_h2']:.0f} W/m²K over {e['area_air_cm2']:.0f} / "
          f"{e['area_h2_cm2']:.1f} cm², fin eff. {e['eta_fin']:.2f}, NTU {e['ntu']:.2f}, eff. {e['eff']:.2f} "
          f"-> {e['q_pc_kw']:.1f} kW: air down {e['dT_air']:.0f} K, hydrogen up {e['dT_h2_pc']:.0f} K\n"
          f"    hydrogen {th[0]:.0f} -> {th[1]:.0f} K (spike, {e['q_spike_kw']:.1f} kW) -> {th[2]:.0f} K (precooler) "
          f"-> {th[3]:.0f} K (cowl, {e['q_cowl_kw']:.1f} kW) at injection\n"
          f"    heat sink to 1000 K: {e['sink_kw']:.0f} kW against {e['load_kw']:.0f} kW -> margin {e['margin']:.1f}x; "
          f"all of it would cool the air only {e['max_air_drop']:.0f} K (fuel-limited)")


def build_scramjet_scene(*, res=(1280, 720), show_controls=False, headless=False, theme="Classic",
                         show_air=False, cut="quarter", **params) -> Scene:
    # The airflow is near-clear glass; the default Direct render draws glass
    # almost opaque, so a visible airflow hides the vanes. Off unless asked.
    objects, geo = build_scramjet_objects(cut=cut, show_air=show_air, **params)
    print_design(geo)
    R = max(r for r, _ in geo.casing)
    build_volume = BuildVolume(center=[0.0, 0.5 * geo.y_tip, 0.0], size=[2 * R + 20.0, geo.y_tip + 10.0, 2 * R + 20.0],
                               shape="box", self_supporting_angle_deg=90.0 - SELF_SUPPORTING_DEG)
    return Scene(name="Axisymmetric Scramjet", res=res, camera=cutaway_camera(geo), build_volume=build_volume,
                 theme=theme, show_controls=show_controls, objects=objects, rt_enabled=False, headless=headless)


def cutaway_camera(geo: ScramjetDesign) -> Camera:
    """Into the cut quadrant, a little off the diagonal and from above the
    lip: both section faces, each through a vane, its channel and the
    spike and cowl channels either side."""
    H = geo.y_tip
    return Camera(pos=(1.05 * H, 0.92 * H, 0.66 * H), target=(0.0, 0.52 * H, 0.0))


if __name__ == "__main__":
    build_scramjet_scene(show_controls=True, show_air="--air" in sys.argv).start()
