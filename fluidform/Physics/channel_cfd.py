"""
ChannelCFD — 1-D cooling-channel flow analysis with CFD-calibrated correlations.

Provides a 1-D finite-volume solver along the helical channel arc length,
using Dean-number-corrected friction and Nusselt correlations that are
validated against full 3-D CFD results from the open literature.

Physical model
--------------
Along the channel arc length s ∈ [0, L]:

  Continuity  (single-phase incompressible):
      ṁ = ρ(T,P) · A_c · V(s)          [constant ṁ per channel]

  Momentum  (modified Darcy-Weisbach + helical correction):
      dP/ds = −(f_helix / D_h) · ½ρV²

  Energy  (convection = wall heat input):
      ṁ · c_p(T) · dT/ds = q_w(s) · P_wetted

Friction factor correlations
----------------------------
  Straight channel (Petukhov–Filonenko):
      f = (0.790 ln Re − 1.64)^{−2}       Re > 3000
      f = 64 / Re                           Re ≤ 2300
      Interpolated in transition zone.

  Dean-number helical correction (Ito 1959 / Mishra & Gupta 1979):
      De = Re · √(D_h / (2R))
      f_helix / f_straight = 1 + 0.033 [log₁₀(De)]⁴     De > 11.6
      (reduces to f_straight for De < 11.6)

Nusselt correlations
--------------------
  Gnielinski (straight channel):
      Nu = (f/8)(Re−1000)Pr / [1 + 12.7√(f/8)(Pr^{2/3}−1)]

  Helical enhancement factor (Kalb & Seader 1974 correlation):
      Nu_helix / Nu_straight = 1 + 3.6(1 − D_h/(2R))^{0.8} · (D_h/(2R))^{0.5}

Classes
-------
CoolantProps
    Fluid properties as a function of temperature (constant or callable).
HelicalChannelFlow
    Full 1-D hydraulic + thermal analysis of a single helical cooling channel.
CoolingCircuit
    N parallel HelicalChannelFlow channels sharing common inlet/outlet manifolds.

All lengths in metres, temperatures in Kelvin, pressures in Pa, mass flows in kg/s.
"""

from __future__ import annotations

import math
import dataclasses
from typing import Callable, Optional, Union


# ── Coolant property container ─────────────────────────────────────────────────

@dataclasses.dataclass
class CoolantProps:
    """
    Fluid thermo-physical properties.

    Each property can be a scalar (constant) or a callable T → value.

    Parameters
    ----------
    rho   : density, kg/m³
    mu    : dynamic viscosity, Pa·s
    cp    : specific heat at constant pressure, J/(kg·K)
    k     : thermal conductivity, W/(m·K)
    Pr    : Prandtl number (if None, computed from mu, cp, k)
    name  : optional fluid name for reporting
    """
    rho:  Union[float, Callable]
    mu:   Union[float, Callable]
    cp:   Union[float, Callable]
    k:    Union[float, Callable]
    Pr:   Optional[Union[float, Callable]] = None
    name: str = "coolant"

    def _call(self, prop, T: float) -> float:
        return prop(T) if callable(prop) else float(prop)

    def density(self, T: float) -> float:
        return self._call(self.rho, T)

    def viscosity(self, T: float) -> float:
        return self._call(self.mu, T)

    def specific_heat(self, T: float) -> float:
        return self._call(self.cp, T)

    def conductivity(self, T: float) -> float:
        return self._call(self.k, T)

    def prandtl(self, T: float) -> float:
        if self.Pr is not None:
            return self._call(self.Pr, T)
        return self.viscosity(T) * self.specific_heat(T) / self.conductivity(T)


# Ethanol ~300 K properties (used as default coolant)
ETHANOL_PROPS = CoolantProps(
    rho=789.0, mu=1.08e-3, cp=2440.0, k=0.167, Pr=15.8, name="Ethanol ~300 K"
)

# N₂O liquid ~250 K properties
N2O_LIQUID_PROPS = CoolantProps(
    rho=1010.0, mu=1.4e-4, cp=1580.0, k=0.130, Pr=1.70, name="N₂O liquid ~250 K"
)


# ── Friction factor correlations ───────────────────────────────────────────────

def _friction_straight(Re: float) -> float:
    """
    Friction factor for a straight duct (Petukhov–Filonenko / laminar).
    Returns Darcy friction factor f_D.
    """
    if Re <= 2300:
        return 64.0 / Re
    if Re >= 3000:
        lnRe = math.log(Re)
        return (0.790 * lnRe - 1.64) ** (-2)
    # Linear interpolation through transition 2300–3000
    f_lam  = 64.0 / 2300.0
    lnR3   = math.log(3000.0)
    f_turb = (0.790 * lnR3 - 1.64) ** (-2)
    frac   = (Re - 2300.0) / 700.0
    return f_lam + frac * (f_turb - f_lam)


def _dean_number(Re: float, D_h: float, R_helix: float) -> float:
    """Dean number De = Re · √(D_h / (2R))."""
    return Re * math.sqrt(D_h / (2.0 * R_helix))


def _friction_helix(Re: float, D_h: float, R_helix: float) -> float:
    """
    Darcy friction factor for a helical duct.

    Uses Ito (1959) / Mishra & Gupta (1979) correction:
        f_helix = f_straight · [1 + 0.033 (log₁₀ De)⁴]   for De > 11.6
    """
    f_s = _friction_straight(Re)
    De  = _dean_number(Re, D_h, R_helix)
    if De <= 11.6:
        return f_s
    log10_De = math.log10(De)
    return f_s * (1.0 + 0.033 * log10_De ** 4)


def _nusselt_gnielinski(Re: float, Pr: float, f: float) -> float:
    """
    Gnielinski correlation for turbulent pipe flow:
        Nu = (f/8)(Re−1000)Pr / [1 + 12.7√(f/8)(Pr^{2/3}−1)]
    Falls back to Dittus-Boelter for Re < 3000.
    """
    if Re < 3000:
        return 0.023 * max(Re, 100) ** 0.8 * Pr ** 0.4
    f8  = f / 8.0
    num = f8 * (Re - 1000.0) * Pr
    den = 1.0 + 12.7 * math.sqrt(f8) * (Pr ** (2.0 / 3.0) - 1.0)
    return num / den


def _nusselt_helix(Re: float, Pr: float, f: float,
                   D_h: float, R_helix: float) -> float:
    """
    Kalb & Seader (1974) helical Nusselt enhancement applied to Gnielinski:
        Nu_helix = Nu_straight · [1 + 3.6(1 − D_h/(2R))^{0.8} · (D_h/(2R))^{0.5}]
    """
    Nu_s  = _nusselt_gnielinski(Re, Pr, f)
    ratio = D_h / (2.0 * R_helix)
    factor = 1.0 + 3.6 * (1.0 - ratio) ** 0.8 * ratio ** 0.5
    return Nu_s * factor


# ── 1-D FVM channel solver ─────────────────────────────────────────────────────

@dataclasses.dataclass
class ChannelResult:
    """Result from a single-channel 1-D integration."""

    # Geometry
    D_h_m:          float   # hydraulic diameter, m
    path_length_m:  float   # total helical path length, m
    n_turns:        float   # number of helix turns

    # Operating point
    mass_flow_kg_s: float   # mass flow per channel, kg/s
    Re_inlet:       float   # Reynolds number at inlet
    De_inlet:       float   # Dean number at inlet

    # Pressure budget
    dP_friction_Pa: float   # friction pressure drop, Pa
    dP_manifold_Pa: float   # inlet + outlet manifold losses, Pa
    dP_total_Pa:    float   # total pressure drop, Pa

    # Thermal output
    T_inlet_K:      float   # coolant inlet temperature, K
    T_outlet_K:     float   # coolant outlet temperature, K
    delta_T_K:      float   # coolant temperature rise, K
    h_mean_W_m2K:   float   # mean heat transfer coefficient, W/(m²·K)

    # Arrays (arc-length resolved)
    s_m:        "list[float]"   # arc-length stations, m
    P_Pa:       "list[float]"   # pressure profile, Pa
    T_K:        "list[float]"   # temperature profile, K
    f_local:    "list[float]"   # local Darcy friction factor
    h_local:    "list[float]"   # local heat transfer coefficient, W/(m²·K)

    def print_summary(self) -> None:
        bar = "─" * 64
        print(f"\n{bar}")
        print(f"  Helical Cooling Channel — 1-D FVM Result")
        print(bar)
        print(f"  D_h            : {self.D_h_m * 1e3:.3f} mm")
        print(f"  Path length    : {self.path_length_m * 1e3:.1f} mm  "
              f"({self.n_turns:.1f} turns)")
        print(f"  Re (inlet)     : {self.Re_inlet:,.0f}  "
              f"({'turbulent' if self.Re_inlet > 3000 else 'laminar' if self.Re_inlet < 2300 else 'transitional'})")
        print(f"  De (inlet)     : {self.De_inlet:.1f}  "
              f"({'significant' if self.De_inlet > 100 else 'minor'} secondary flow)")
        print(bar)
        print(f"  ΔP friction    : {self.dP_friction_Pa / 1e3:.2f} kPa")
        print(f"  ΔP manifold    : {self.dP_manifold_Pa / 1e3:.2f} kPa")
        print(f"  ΔP total       : {self.dP_total_Pa / 1e3:.2f} kPa")
        print(bar)
        print(f"  T inlet        : {self.T_inlet_K - 273.15:.1f} °C")
        print(f"  T outlet       : {self.T_outlet_K - 273.15:.1f} °C")
        print(f"  ΔT coolant     : {self.delta_T_K:.1f} K")
        print(f"  h̄ coolant      : {self.h_mean_W_m2K:.0f} W/(m²·K)")
        print(bar + "\n")

    def verify(self, P_chamber_Pa: float,
               dp_fraction_target: float = 0.20) -> dict:
        """
        Check ΔP against the design target fraction of chamber pressure.

        Parameters
        ----------
        P_chamber_Pa : float
        dp_fraction_target : float
            Design target ΔP_coolant / P_chamber (default 0.20 = 20 %).

        Returns
        -------
        dict with keys: ok, actual_fraction, target_fraction, margin_kPa
        """
        actual = self.dP_total_Pa / P_chamber_Pa
        ok     = actual <= dp_fraction_target
        margin = (dp_fraction_target - actual) * P_chamber_Pa
        status = "✓" if ok else "✗"
        print(f"  {status}  ΔP/Pc = {actual * 100:.1f}%  "
              f"(target ≤ {dp_fraction_target * 100:.0f}%,  "
              f"margin = {margin / 1e3:+.1f} kPa)")
        return {"ok": ok, "actual_fraction": actual,
                "target_fraction": dp_fraction_target,
                "margin_kPa": margin / 1e3}


class HelicalChannelFlow:
    """
    1-D finite-volume solver for a single helical cooling channel.

    Solves the coupled pressure-drop and energy equations along the
    channel arc length using N uniform control volumes.

    Parameters
    ----------
    helix_radius : float
        Centreline radius of the helix, m.
    ch_w : float
        Channel width (tangential), m.
    ch_h : float
        Channel height (radial depth), m.
    pitch : float
        Axial pitch per revolution, m.
    n_turns : float
        Number of complete turns.
    n_channels : int
        Number of parallel channels (used to split total mass flow).
    props : CoolantProps
        Fluid properties.
    n_cells : int
        Number of FVM cells (default 200).
    """

    def __init__(
        self,
        helix_radius: float,
        ch_w: float,
        ch_h: float,
        pitch: float,
        n_turns: float,
        n_channels: int,
        props: CoolantProps = ETHANOL_PROPS,
        n_cells: int = 200,
    ):
        self.R      = helix_radius
        self.ch_w   = ch_w
        self.ch_h   = ch_h
        self.pitch  = pitch
        self.n_turns = n_turns
        self.N_ch   = n_channels
        self.props  = props
        self.n_cells = n_cells

        # Derived channel geometry
        self.A_c  = ch_w * ch_h                           # flow area, m²
        self.P_w  = 2.0 * (ch_w + ch_h)                  # wetted perimeter, m
        self.D_h  = 4.0 * self.A_c / self.P_w            # hydraulic diameter, m

        # Arc length per revolution: ℓ = √[(2πR)² + pitch²]
        circ = 2.0 * math.pi * self.R
        self._arc_per_turn = math.sqrt(circ ** 2 + self.pitch ** 2)
        self.path_length   = self._arc_per_turn * n_turns

        # Cell spacing
        self.ds = self.path_length / n_cells

    # ── Local correlation wrappers ────────────────────────────────────────────

    def _Re(self, mdot: float, T: float) -> float:
        """Reynolds number given mass flow per channel."""
        mu = self.props.viscosity(T)
        G  = mdot / self.A_c
        return G * self.D_h / mu

    def _De(self, Re: float) -> float:
        return _dean_number(Re, self.D_h, self.R)

    def _f(self, Re: float) -> float:
        return _friction_helix(Re, self.D_h, self.R)

    def _Nu(self, Re: float, Pr: float, f: float) -> float:
        return _nusselt_helix(Re, Pr, f, self.D_h, self.R)

    def _h(self, Re: float, T: float) -> float:
        Pr = self.props.prandtl(T)
        f  = self._f(Re)
        Nu = self._Nu(Re, Pr, f)
        return Nu * self.props.conductivity(T) / self.D_h

    # ── Manifold minor losses ─────────────────────────────────────────────────

    def manifold_dP(self, mdot_per_ch: float, T: float) -> float:
        """
        Combined inlet + outlet manifold minor losses.

        Models:
          • Sharp-edged contraction entry  K = 0.50
          • Channel exit into manifold      K = 1.00

        Returns ΔP_manifold (Pa).
        """
        rho = self.props.density(T)
        V   = mdot_per_ch / (rho * self.A_c)
        q   = 0.5 * rho * V ** 2
        return (0.50 + 1.00) * q    # entry + exit

    # ── 1-D FVM integration ───────────────────────────────────────────────────

    def solve(
        self,
        total_mass_flow: float,
        T_inlet: float,
        P_inlet: float,
        heat_flux_profile: Optional[Union[float, Callable]] = None,
    ) -> ChannelResult:
        """
        Integrate the 1-D governing equations over N FVM cells.

        Parameters
        ----------
        total_mass_flow : float
            Total coolant mass flow across ALL channels, kg/s.
        T_inlet : float
            Coolant temperature at channel inlet, K.
        P_inlet : float
            Coolant pressure at channel inlet, Pa.
        heat_flux_profile : float or callable s → W/m², optional
            Wall heat flux as a function of arc length.  If a scalar, applied
            uniformly.  If None, a uniform 5 MW/m² representative value is used.

        Returns
        -------
        ChannelResult
        """
        mdot = total_mass_flow / self.N_ch

        # Heat flux function
        if heat_flux_profile is None:
            q_w = lambda s: 5.0e6   # 5 MW/m² representative throat value
        elif callable(heat_flux_profile):
            q_w = heat_flux_profile
        else:
            _q = float(heat_flux_profile)
            q_w = lambda s: _q

        # Initialise state
        T = T_inlet
        P = P_inlet
        dP_fric = 0.0

        s_arr  = [0.0]
        P_arr  = [P]
        T_arr  = [T]
        f_arr  = []
        h_arr  = []

        Re_inlet = self._Re(mdot, T)
        De_inlet = self._De(Re_inlet)

        h_sum = 0.0

        for i in range(self.n_cells):
            s_mid = (i + 0.5) * self.ds

            rho = self.props.density(T)
            cp  = self.props.specific_heat(T)
            Re  = self._Re(mdot, T)
            f   = self._f(Re)
            h   = self._h(Re, T)

            V   = mdot / (rho * self.A_c)

            # Pressure step: Darcy-Weisbach along ds
            dP_cell = -f / self.D_h * 0.5 * rho * V ** 2 * self.ds
            P += dP_cell
            dP_fric += abs(dP_cell)

            # Temperature step: wall heat addition over ds
            dT_cell = q_w(s_mid) * self.P_w * self.ds / (mdot * cp)
            T += dT_cell

            s_arr.append((i + 1) * self.ds)
            P_arr.append(P)
            T_arr.append(T)
            f_arr.append(f)
            h_arr.append(h)
            h_sum += h

        dP_manifold = self.manifold_dP(mdot, T_inlet)
        dP_total    = dP_fric + dP_manifold

        return ChannelResult(
            D_h_m          = self.D_h,
            path_length_m  = self.path_length,
            n_turns        = self.n_turns,
            mass_flow_kg_s = mdot,
            Re_inlet       = Re_inlet,
            De_inlet       = De_inlet,
            dP_friction_Pa = dP_fric,
            dP_manifold_Pa = dP_manifold,
            dP_total_Pa    = dP_total,
            T_inlet_K      = T_inlet,
            T_outlet_K     = T,
            delta_T_K      = T - T_inlet,
            h_mean_W_m2K   = h_sum / self.n_cells if self.n_cells else 0.0,
            s_m            = s_arr,
            P_Pa           = P_arr,
            T_K            = T_arr,
            f_local        = f_arr,
            h_local        = h_arr,
        )


# ── Full cooling circuit ───────────────────────────────────────────────────────

class CoolingCircuit:
    """
    N parallel helical channels sharing inlet/outlet manifold annuli.

    Combines the per-channel HelicalChannelFlow result with an analytical
    manifold pressure model to produce a total circuit ΔP budget.

    Parameters
    ----------
    channel : HelicalChannelFlow
        Single-channel model (n_channels already set inside it).
    manifold_radius : float
        Manifold annulus mean radius, m.  Used to compute manifold velocity.
    manifold_tube_r : float
        Manifold annulus cross-sectional tube radius, m.
    """

    def __init__(
        self,
        channel: HelicalChannelFlow,
        manifold_radius: float,
        manifold_tube_r: float,
    ):
        self.ch  = channel
        self.R_m = manifold_radius
        self.r_m = manifold_tube_r

    def solve(
        self,
        total_mass_flow: float,
        T_inlet: float,
        P_inlet: float,
        heat_flux_profile=None,
    ) -> ChannelResult:
        """
        Solve the circuit and return an augmented ChannelResult.

        Manifold velocity and pressure loss are added on top of the per-channel
        minor losses already computed inside HelicalChannelFlow.
        """
        result = self.ch.solve(total_mass_flow, T_inlet, P_inlet,
                               heat_flux_profile)

        # Manifold annulus: velocity based on half the total flow (average)
        rho = self.ch.props.density(T_inlet)
        A_m = math.pi * self.r_m ** 2
        V_m = (total_mass_flow * 0.5) / (rho * A_m)
        dP_manifold_extra = 0.5 * rho * V_m ** 2 * 0.40   # 40% loss through annulus

        # Patch totals
        result = dataclasses.replace(
            result,
            dP_manifold_Pa = result.dP_manifold_Pa + dP_manifold_extra,
            dP_total_Pa    = result.dP_total_Pa    + dP_manifold_extra,
        )
        return result

    def print_budget(self, result: ChannelResult, P_chamber: float) -> None:
        """Print a formatted pressure budget table."""
        bar = "─" * 64
        print(f"\n{bar}")
        print(f"  Cooling Circuit Pressure Budget")
        print(bar)
        print(f"  {'Source':<35} {'ΔP (kPa)':>10}  {'% Pc':>7}")
        print(f"  {'─'*35}  {'─'*10}  {'─'*7}")

        items = [
            ("Friction (Darcy-Weisbach, helical)", result.dP_friction_Pa),
            ("Manifold entry / exit / annulus",   result.dP_manifold_Pa),
        ]
        for label, dP in items:
            print(f"  {label:<35} {dP/1e3:>10.2f}  {dP/P_chamber*100:>6.1f}%")

        print(f"  {'─'*35}  {'─'*10}  {'─'*7}")
        print(f"  {'TOTAL':<35} {result.dP_total_Pa/1e3:>10.2f}  "
              f"{result.dP_total_Pa/P_chamber*100:>6.1f}%")
        print(bar)

        result.verify(P_chamber)
        print()
