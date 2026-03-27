"""
Heat transfer models for rocket engine thermal analysis.

Classes
-------
BartzCorrelation
    Hot-gas convective heat transfer coefficient in a rocket nozzle
    (Bartz 1957 approximation).
CoolingChannel
    Coolant-side convection via Dittus-Boelter correlation.
WallConductionStack
    1-D thermal resistance model through a multi-layer wall.
AxialHeatProfile
    Integrates Bartz + cooling along the nozzle contour to give
    q(z) and T_wall(z) profiles.

Material properties database
-----------------------------
WALL_MATERIALS  — dict of {name: WallMaterial}
"""

from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Optional


# ---------------------------------------------------------------------------
# Wall material database
# ---------------------------------------------------------------------------

@dataclass
class WallMaterial:
    """Structural/thermal properties for a wall layer."""
    name: str
    k: float            # Thermal conductivity, W/(m·K)
    rho: float          # Density, kg/m³
    T_max: float        # Maximum service temperature, K (long-duration)
    sigma_yield: float  # Yield strength at room temperature, MPa


WALL_MATERIALS: dict[str, WallMaterial] = {
    # --- Copper alloys (regeneratively-cooled chamber standard) ---
    "CuCrZr": WallMaterial(
        # Chromium-Zirconium copper (C18150) — industry standard for regen chambers
        # High conductivity, good creep resistance to ~500 °C
        name="CuCrZr", k=320.0, rho=8900.0, T_max=773.0, sigma_yield=380.0,
    ),
    "copper_alloy": WallMaterial(
        # Generic oxygen-free copper alloy
        name="copper_alloy", k=380.0, rho=8900.0, T_max=700.0, sigma_yield=250.0,
    ),
    # --- Aluminium alloys ---
    "Al6061_T6": WallMaterial(
        # Aluminium 6061-T6 — lightweight, anneals above ~175 °C (448 K)
        # Only viable with very aggressive cooling; thin walls required
        name="Al6061_T6", k=167.0, rho=2700.0, T_max=448.0, sigma_yield=276.0,
    ),
    "Al7075_T6": WallMaterial(
        # Aluminium 7075-T6 — higher strength, worse thermal stability
        # Service ceiling ~150 °C (423 K) for sustained loads
        name="Al7075_T6", k=130.0, rho=2810.0, T_max=423.0, sigma_yield=503.0,
    ),
    # --- Nickel superalloys ---
    "Inconel_625": WallMaterial(
        name="Inconel_625", k=12.5, rho=8440.0, T_max=1200.0, sigma_yield=414.0,
    ),
    "Inconel_718": WallMaterial(
        name="Inconel_718", k=11.4, rho=8190.0, T_max=1200.0, sigma_yield=1035.0,
    ),
    # --- Stainless / refractory ---
    "stainless_316": WallMaterial(
        name="stainless_316", k=16.2, rho=8000.0, T_max=1000.0, sigma_yield=290.0,
    ),
    "C103_niobium": WallMaterial(
        name="C103_niobium", k=52.0, rho=8850.0, T_max=1700.0, sigma_yield=275.0,
    ),
    "ablative_EPDM": WallMaterial(
        name="ablative_EPDM", k=0.25, rho=1500.0, T_max=3500.0, sigma_yield=10.0,
    ),
}


# ---------------------------------------------------------------------------
# Bartz correlation — hot-gas side
# ---------------------------------------------------------------------------

class BartzCorrelation:
    """
    Bartz (1957) correlation for rocket nozzle convective heat transfer.

    h_g = (0.026 / D_t^0.2) · (μ^0.2 · Cp / Pr^0.6) · (P0·g / c*)^0.8 · (D_t / r_c)^0.1 · (A_t/A)^0.9 · σ

    where σ is the Bartz correction factor that accounts for variable
    properties in the boundary layer:

        σ = [0.5 · (T_w/T0) · (1 + (γ-1)/2 · M²) + 0.5]^(-0.68) · (1 + (γ-1)/2 · M²)^(-0.12)

    Parameters
    ----------
    gas_gamma : float
        Combustion-gas ratio of specific heats γ (dimensionless).
    mu_gas : float
        Dynamic viscosity of combustion gas, Pa·s.
        Use Sutherland's law or a table value at flame conditions.
    Pr_gas : float
        Prandtl number of combustion gas (≈ 0.5–0.7 for combustion products).
    Cp_gas : float
        Isobaric specific heat of combustion gas, J/(kg·K).
    c_star : float
        Characteristic velocity c*, m/s.
    P0 : float
        Chamber stagnation pressure, Pa.
    r_c : float
        Radius of curvature of the throat, m.
    r_throat : float
        Throat radius r*, m.

    Examples
    --------
    >>> bartz = BartzCorrelation(
    ...     gas_gamma=1.25, mu_gas=8e-5, Pr_gas=0.55,
    ...     Cp_gas=2200.0, c_star=1750.0,
    ...     P0=3e6, r_c=0.02, r_throat=0.016
    ... )
    >>> h_g = bartz.h_g(local_radius=0.016, local_mach=1.0, T0=3300.0, T_wall=700.0)
    """

    def __init__(self,
                 gas_gamma: float,
                 mu_gas: float,
                 Pr_gas: float,
                 Cp_gas: float,
                 c_star: float,
                 P0: float,
                 r_c: float,
                 r_throat: float):
        self.gamma = gas_gamma
        self.mu = mu_gas
        self.Pr = Pr_gas
        self.Cp = Cp_gas
        self.c_star = c_star
        self.P0 = P0
        self.r_c = r_c
        self.r_throat = r_throat
        self.D_t = 2.0 * r_throat

        # Constant pre-factor (does not depend on local geometry)
        self._prefactor = (
            0.026 / self.D_t**0.2
            * (mu_gas**0.2 * Cp_gas / Pr_gas**0.6)
            * (P0 / c_star) ** 0.8
            * (self.D_t / r_c) ** 0.1
        )

    def sigma(self, local_mach: float, T_wall: float, T0: float) -> float:
        """
        Bartz correction factor σ for variable gas properties.

        σ = [0.5 · (T_w/T0) · (1 + (γ-1)/2·M²) + 0.5]^(-0.68) · (1 + (γ-1)/2·M²)^(-0.12)
        """
        factor = 1.0 + 0.5 * (self.gamma - 1.0) * local_mach**2
        base = 0.5 * (T_wall / T0) * factor + 0.5
        return base ** (-0.68) * factor ** (-0.12)

    def h_g(self, local_radius: float, local_mach: float,
             T0: float, T_wall: float) -> float:
        """
        Local hot-gas convective coefficient h_g, W/(m²·K).

        Parameters
        ----------
        local_radius : float
            Local flow passage radius r(z), m.
        local_mach : float
            Local Mach number M(z).
        T0 : float
            Stagnation temperature, K.
        T_wall : float
            Wall (inner surface) temperature, K.
        """
        A_ratio = (self.r_throat / local_radius) ** 2  # A*/A at this station
        sig = self.sigma(local_mach, T_wall, T0)
        return self._prefactor * A_ratio**0.9 * sig

    def adiabatic_wall_temperature(self, T0: float, local_mach: float,
                                    recovery_factor: Optional[float] = None) -> float:
        """
        Adiabatic wall temperature T_aw (K).

        T_aw = T_static · (1 + r · (γ-1)/2 · M²)

        where r ≈ Pr^0.33 (turbulent boundary layer).
        """
        if recovery_factor is None:
            recovery_factor = self.Pr ** (1.0 / 3.0)
        T_static = T0 / (1.0 + 0.5 * (self.gamma - 1.0) * local_mach**2)
        return T_static * (1.0 + recovery_factor * 0.5 * (self.gamma - 1.0) * local_mach**2)

    def heat_flux(self, local_radius: float, local_mach: float,
                   T0: float, T_wall: float) -> float:
        """
        Local heat flux q (W/m²).

        q = h_g · (T_aw - T_wall)
        """
        T_aw = self.adiabatic_wall_temperature(T0, local_mach)
        h = self.h_g(local_radius, local_mach, T0, T_wall)
        return h * (T_aw - T_wall)

    def __repr__(self) -> str:
        return (f"BartzCorrelation(P0={self.P0/1e6:.2f} MPa, "
                f"r*={self.r_throat*1000:.1f} mm)")


# ---------------------------------------------------------------------------
# Coolant-side — Dittus-Boelter
# ---------------------------------------------------------------------------

class CoolingChannel:
    """
    Regenerative cooling channel — coolant-side heat transfer via
    the Dittus-Boelter correlation.

        Nu = 0.023 · Re^0.8 · Pr^n

    where n = 0.4 (heating), n = 0.3 (cooling).

    Parameters
    ----------
    hydraulic_diameter : float
        Hydraulic diameter D_h of the channel cross-section, m.
    channel_area : float
        Cross-sectional flow area A_c, m².
    n_channels : int
        Number of parallel cooling channels.

    Examples
    --------
    >>> cc = CoolingChannel(hydraulic_diameter=0.002, channel_area=3e-6, n_channels=16)
    >>> h_c = cc.h_coolant(mass_flow=0.4, T_bulk=180.0, fluid_props=ethanol_props)
    """

    def __init__(self,
                 hydraulic_diameter: float,
                 channel_area: float,
                 n_channels: int = 1):
        self.D_h = hydraulic_diameter
        self.A_c = channel_area
        self.n_channels = n_channels

    def reynolds(self, mass_flow_total: float,
                 mu: float) -> float:
        """
        Reynolds number in each channel.

        Re = (ṁ/N) · D_h / (μ · A_c)
        """
        mdot_per_channel = mass_flow_total / self.n_channels
        velocity = mdot_per_channel / (self._density_placeholder() * self.A_c)
        # Re from mass-flux formulation (avoids needing density explicitly):
        # Re = G · D_h / μ   where G = ṁ/(N·A_c)
        G = mdot_per_channel / self.A_c
        return G * self.D_h / mu

    def _density_placeholder(self) -> float:
        return 1.0  # not used when Re is computed from mass-flux form

    def nusselt(self, Re: float, Pr: float, heating: bool = True) -> float:
        """Dittus-Boelter Nusselt number."""
        n = 0.4 if heating else 0.3
        return 0.023 * Re**0.8 * Pr**n

    def h_coolant(self,
                  mass_flow_total: float,
                  mu: float,
                  Pr: float,
                  k_fluid: float,
                  heating: bool = True) -> float:
        """
        Coolant-side convective coefficient h_c, W/(m²·K).

        Parameters
        ----------
        mass_flow_total : float
            Total coolant mass flow, kg/s (split across N channels).
        mu : float
            Coolant dynamic viscosity, Pa·s.
        Pr : float
            Coolant Prandtl number.
        k_fluid : float
            Coolant thermal conductivity, W/(m·K).
        heating : bool
            True if coolant is being heated (n=0.4 in DB), else n=0.3.
        """
        Re = self.reynolds(mass_flow_total, mu)
        Nu = self.nusselt(Re, Pr, heating)
        return Nu * k_fluid / self.D_h

    def pressure_drop(self, mass_flow_total: float, length: float,
                       mu: float, rho: float,
                       roughness: float = 1e-6) -> float:
        """
        Darcy-Weisbach pressure drop along each channel, Pa.
        Friction factor via Haaland approximation (see pipe_hydraulics.py).

        Parameters
        ----------
        mass_flow_total : float
            Total mass flow, kg/s.
        length : float
            Channel length, m.
        mu : float
            Dynamic viscosity, Pa·s.
        rho : float
            Coolant density, kg/m³.
        roughness : float
            Absolute wall roughness ε, m.
        """
        mdot_per = mass_flow_total / self.n_channels
        G = mdot_per / self.A_c  # mass flux, kg/(m²·s)
        Re = G * self.D_h / mu
        f = _haaland(Re, roughness, self.D_h)
        V = G / rho
        return f * (length / self.D_h) * 0.5 * rho * V**2

    def __repr__(self) -> str:
        return (f"CoolingChannel(D_h={self.D_h*1000:.2f} mm, "
                f"A_c={self.A_c*1e6:.2f} mm², N={self.n_channels})")


# ---------------------------------------------------------------------------
# Wall conduction stack (1-D resistance)
# ---------------------------------------------------------------------------

class WallConductionStack:
    """
    1-D plane-wall thermal resistance model.

    The total resistance per unit area is:
        R_total = Σ (t_i / k_i)   [m²·K/W]

    Then:
        T_outer = T_inner + q · R_total

    Layers are ordered from hot gas side inward → coolant side outward.

    Examples
    --------
    >>> stack = WallConductionStack()
    >>> stack.add_layer("inner_wall", thickness=0.0015, k=380.0)  # copper
    >>> stack.add_layer("bond_coat", thickness=0.0002, k=10.0)
    >>> T_outer = stack.outer_temperature(T_inner=900.0, heat_flux=5e6)
    """

    def __init__(self):
        self.layers: list[dict] = []

    def add_layer(self, name: str, thickness: float, k: float) -> "WallConductionStack":
        """
        Add a wall layer.

        Parameters
        ----------
        name : str
            Label for the layer.
        thickness : float
            Layer thickness, m.
        k : float
            Thermal conductivity, W/(m·K).
        """
        self.layers.append({"name": name, "t": thickness, "k": k})
        return self

    def add_material(self, name: str, thickness: float) -> "WallConductionStack":
        """Add a layer using a named material from WALL_MATERIALS."""
        mat = WALL_MATERIALS[name]
        return self.add_layer(name, thickness, mat.k)

    def total_resistance(self) -> float:
        """Total thermal resistance per unit area, m²·K/W."""
        return sum(L["t"] / L["k"] for L in self.layers)

    def outer_temperature(self, T_inner: float, heat_flux: float) -> float:
        """
        Temperature at the coolant-side wall surface, K.

        Parameters
        ----------
        T_inner : float
            Hot-gas-side wall surface temperature, K.
        heat_flux : float
            Heat flux through the wall, W/m².
        """
        return T_inner + heat_flux * self.total_resistance()

    def inner_temperature(self, T_outer: float, heat_flux: float) -> float:
        """Hot-gas-side wall temperature from the coolant-side temperature."""
        return T_outer + heat_flux * self.total_resistance()

    def layer_temperatures(self, T_inner: float,
                            heat_flux: float) -> list[dict]:
        """
        Temperature at each layer interface.

        Returns
        -------
        List of dicts with keys "name", "T_in", "T_out".
        """
        result = []
        T = T_inner
        for L in self.layers:
            dT = heat_flux * L["t"] / L["k"]
            result.append({"name": L["name"], "T_in": T, "T_out": T + dT})
            T += dT
        return result

    def __repr__(self) -> str:
        layers = ", ".join(f'{L["name"]}({L["t"]*1000:.1f}mm)' for L in self.layers)
        return f"WallConductionStack([{layers}])"


# ---------------------------------------------------------------------------
# Axial heat profile integrator
# ---------------------------------------------------------------------------

class AxialHeatProfile:
    """
    Integrates Bartz heat transfer along a nozzle contour.

    Given a list of (r, z, M) stations along the nozzle, computes:
        q(z)       — heat flux profile, W/m²
        T_wall(z)  — hot-gas-side wall temperature profile, K

    Requires the hot-gas-side and coolant-side coefficients at each station.
    For a quick estimate, h_coolant can be treated as constant.

    Parameters
    ----------
    bartz : BartzCorrelation
        Hot-gas convection model.
    wall : WallConductionStack
        Wall conduction resistance model.
    h_coolant : float
        Coolant-side coefficient, W/(m²·K) (constant approximation).
    T_coolant : float
        Bulk coolant temperature, K.

    Examples
    --------
    >>> profile = AxialHeatProfile(bartz, wall, h_coolant=1.5e4, T_coolant=200.0)
    >>> stations = [(r, z, M) for r, z, M in nozzle.full_profile_with_mach()]
    >>> q_profile, T_wall_profile = profile.compute(stations, T0=3300.0)
    """

    def __init__(self,
                 bartz: BartzCorrelation,
                 wall: WallConductionStack,
                 h_coolant: float,
                 T_coolant: float):
        self.bartz = bartz
        self.wall = wall
        self.h_coolant = h_coolant
        self.T_coolant = T_coolant

    def compute(self, stations: list[tuple[float, float, float]],
                T0: float) -> tuple[list[float], list[float]]:
        """
        Compute axial heat flux and wall temperature profiles.

        Parameters
        ----------
        stations : list of (r, z, M) tuples
            Axial stations along the nozzle contour.
        T0 : float
            Stagnation temperature, K.

        Returns
        -------
        q_list : list[float]
            Heat flux at each station, W/m².
        T_wall_list : list[float]
            Hot-gas-side wall temperature at each station, K.
        """
        q_list = []
        T_wall_list = []
        R_wall = self.wall.total_resistance()

        for r, z, M in stations:
            T_aw = self.bartz.adiabatic_wall_temperature(T0, M)

            # Coupled system:
            #   q = h_g · (T_aw - T_w_inner)
            #   q = (T_w_inner - T_coolant) / (R_wall + 1/h_coolant)
            # Solve for T_w_inner:
            #   T_w_inner = (h_g · T_aw + T_coolant / (R_wall + 1/h_c)) /
            #               (h_g + 1/(R_wall + 1/h_c))

            # Approximate h_g by assuming T_wall = T_aw first, then iterate once
            h_g_est = self.bartz.h_g(r, M, T0, T_aw * 0.8)

            R_cool = 1.0 / self.h_coolant
            R_total = R_wall + R_cool
            T_w = (h_g_est * T_aw + self.T_coolant / R_total) / (h_g_est + 1.0 / R_total)

            # Refine h_g with better T_wall estimate
            h_g = self.bartz.h_g(r, M, T0, T_w)
            T_w = (h_g * T_aw + self.T_coolant / R_total) / (h_g + 1.0 / R_total)

            q = h_g * (T_aw - T_w)
            q_list.append(q)
            T_wall_list.append(T_w)

        return q_list, T_wall_list

    def peak_heat_flux(self, stations, T0: float) -> float:
        """Peak heat flux along the nozzle contour, W/m²."""
        q_list, _ = self.compute(stations, T0)
        return max(q_list)

    def __repr__(self) -> str:
        return f"AxialHeatProfile(T_coolant={self.T_coolant} K)"


# ---------------------------------------------------------------------------
# Haaland friction factor (also used in CoolingChannel.pressure_drop)
# ---------------------------------------------------------------------------

def _haaland(Re: float, roughness: float, D: float) -> float:
    """Haaland explicit friction factor approximation."""
    if Re < 2300:
        return 64.0 / Re  # laminar
    eps_D = roughness / D
    inner = (eps_D / 3.7) ** 1.11 + 6.9 / Re
    f_inv = -1.8 * math.log10(inner)
    return 1.0 / f_inv**2
