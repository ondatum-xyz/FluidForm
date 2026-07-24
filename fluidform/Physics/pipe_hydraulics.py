"""
Pipe and orifice hydraulics for rocket propulsion feed systems.

Functions / Classes
-------------------
friction_factor(Re, roughness, D)
    Explicit Haaland approximation to the Colebrook-White equation.
PipeLine
    Darcy-Weisbach pressure drop through a pipe run with minor losses.
Orifice
    Compressible sharp-edged orifice — choked and unchoked regimes.
ShowerheadInjector
    Sizing of a showerhead (multiple-orifice) injector plate:
    computes hole diameter and pressure drop for a given Cd and ΔP.
SwirlInjector
    Simplex swirl-atomizer element sizing (geometric characteristic,
    discharge coefficient, tangential port sizing) -- the building block
    for a coaxial-swirl injector element.
"""

from __future__ import annotations
import math
from typing import Optional


# ---------------------------------------------------------------------------
# Friction factor
# ---------------------------------------------------------------------------

def friction_factor(Re: float, roughness: float = 0.0, D: float = 1.0) -> float:
    """
    Darcy friction factor f.

    Parameters
    ----------
    Re : float
        Reynolds number.
    roughness : float
        Absolute pipe roughness ε, m.
    D : float
        Pipe (hydraulic) diameter, m.

    Returns
    -------
    float
        Darcy friction factor (dimensionless).

    Notes
    -----
    Laminar  (Re < 2300) : f = 64/Re
    Turbulent (Re ≥ 4000) : Haaland (1983) explicit approximation:
        1/√f = −1.8 log10[(ε/D/3.7)^1.11 + 6.9/Re]
    Transitional (2300–4000) : linear interpolation.
    """
    if Re <= 0:
        raise ValueError(f"Re must be positive; got {Re}")
    if Re < 2300:
        return 64.0 / Re
    eps_D = roughness / D if D > 0 else 0.0
    f_turb = _haaland_turb(Re, eps_D)
    if Re >= 4000:
        return f_turb
    # Transitional: interpolate between laminar and turbulent
    f_lam = 64.0 / 2300.0
    alpha = (Re - 2300.0) / (4000.0 - 2300.0)
    return (1.0 - alpha) * f_lam + alpha * f_turb


def _haaland_turb(Re: float, eps_D: float) -> float:
    """Haaland turbulent friction factor."""
    inner = (eps_D / 3.7) ** 1.11 + 6.9 / Re
    f_inv = -1.8 * math.log10(inner)
    return 1.0 / f_inv**2


# ---------------------------------------------------------------------------
# PipeLine — Darcy-Weisbach with minor losses
# ---------------------------------------------------------------------------

class PipeLine:
    """
    Pressure drop model for a pipe run.

    ΔP = (f · L/D + Σ K_i) · ½ρV²

    Parameters
    ----------
    diameter : float
        Internal pipe diameter, m.
    length : float
        Total pipe length, m.
    roughness : float
        Absolute wall roughness ε, m.

    Examples
    --------
    >>> pipe = PipeLine(diameter=0.012, length=0.5, roughness=4.5e-5)
    >>> pipe.add_minor_loss("elbow_90", K=0.9)
    >>> dP = pipe.pressure_drop(mass_flow=0.3, rho=700.0, mu=5e-4)
    """

    # Common minor-loss coefficients (dimensionless)
    K_TABLE = {
        "elbow_90":         0.90,
        "elbow_45":         0.42,
        "tee_branch":       1.00,
        "tee_through":      0.40,
        "gate_valve_open":  0.15,
        "ball_valve_open":  0.05,
        "entrance_sharp":   0.50,
        "exit":             1.00,
        "contraction_0.5":  0.38,
        "expansion_2":      0.56,
    }

    def __init__(self, diameter: float, length: float,
                 roughness: float = 4.5e-5):
        self.D = diameter
        self.L = length
        self.eps = roughness
        self.A = math.pi * (diameter / 2.0) ** 2
        self._minor_K: float = 0.0

    def add_minor_loss(self, fitting: str, K: Optional[float] = None,
                       count: int = 1) -> "PipeLine":
        """
        Add a minor loss.

        Parameters
        ----------
        fitting : str
            Key from K_TABLE, or any label if K is supplied directly.
        K : float, optional
            Loss coefficient. If None, looks up K_TABLE[fitting].
        count : int
            Number of identical fittings.
        """
        if K is None:
            K = self.K_TABLE[fitting]
        self._minor_K += K * count
        return self

    def velocity(self, mass_flow: float, rho: float) -> float:
        """Mean flow velocity, m/s."""
        return mass_flow / (rho * self.A)

    def reynolds_number(self, mass_flow: float, mu: float) -> float:
        """Reynolds number."""
        G = mass_flow / self.A  # mass flux, kg/(m²·s)
        return G * self.D / mu

    def pressure_drop(self, mass_flow: float, rho: float, mu: float) -> float:
        """
        Darcy-Weisbach pressure drop ΔP (Pa).

        Parameters
        ----------
        mass_flow : float
            Mass flow rate, kg/s.
        rho : float
            Fluid density, kg/m³.
        mu : float
            Dynamic viscosity, Pa·s.
        """
        Re = self.reynolds_number(mass_flow, mu)
        f = friction_factor(Re, self.eps, self.D)
        V = self.velocity(mass_flow, rho)
        return (f * self.L / self.D + self._minor_K) * 0.5 * rho * V**2

    def max_mass_flow(self, dP_max: float, rho: float, mu: float,
                      tol: float = 1e-6) -> float:
        """
        Mass flow that produces a given pressure drop dP_max.
        Solved iteratively.
        """
        mdot = math.sqrt(2.0 * dP_max * rho * self.A**2 / (self.L / self.D + self._minor_K + 1e-9))
        for _ in range(50):
            dP = self.pressure_drop(mdot, rho, mu)
            if dP <= 0:
                break
            mdot *= math.sqrt(dP_max / dP)
            if abs(dP / dP_max - 1.0) < tol:
                break
        return mdot

    def __repr__(self) -> str:
        return (f"PipeLine(D={self.D*1000:.1f} mm, L={self.L:.3f} m, "
                f"ε={self.eps*1e6:.1f} µm)")


# ---------------------------------------------------------------------------
# Orifice — choked / unchoked
# ---------------------------------------------------------------------------

class Orifice:
    """
    Sharp-edged orifice flow model for both compressible and incompressible flow.

    Incompressible (low ΔP/P):
        ṁ = Cd · A · √(2ρ·ΔP)

    Compressible choked (ΔP/P > critical):
        ṁ = Cd · A · P0 · Γ(γ) / √(R·T0)

    Parameters
    ----------
    diameter : float
        Orifice hole diameter, m.
    Cd : float
        Discharge coefficient (0.6–0.8 typical).
    gamma : float, optional
        Ratio of specific heats for compressible flow.  Defaults to 1.4.

    Examples
    --------
    >>> orif = Orifice(diameter=0.003, Cd=0.72, gamma=1.4)
    >>> mdot = orif.mass_flow_incompressible(dP=5e5, rho=800.0)
    >>> mdot = orif.mass_flow_compressible(P0=3e6, T0=300.0, P_down=1e5, R=300.0)
    """

    def __init__(self, diameter: float, Cd: float = 0.72,
                 gamma: float = 1.4):
        self.D = diameter
        self.Cd = Cd
        self.gamma = gamma
        self.A = math.pi * (diameter / 2.0) ** 2

    def _critical_pressure_ratio(self) -> float:
        """P_critical / P0 below which flow is choked."""
        g = self.gamma
        return (2.0 / (g + 1.0)) ** (g / (g - 1.0))

    def is_choked(self, P_upstream: float, P_downstream: float) -> bool:
        """Return True if the pressure ratio drives choked flow."""
        return P_downstream / P_upstream <= self._critical_pressure_ratio()

    def mass_flow_incompressible(self, dP: float, rho: float) -> float:
        """
        Incompressible orifice mass flow, kg/s.

        ṁ = Cd · A · √(2 · ρ · ΔP)
        """
        return self.Cd * self.A * math.sqrt(2.0 * rho * dP)

    def mass_flow_compressible(self, P0: float, T0: float,
                                P_down: float, R: float) -> float:
        """
        Compressible orifice mass flow, kg/s.

        Handles both choked (P_down ≤ P_crit) and unchoked cases.

        Parameters
        ----------
        P0 : float
            Upstream stagnation pressure, Pa.
        T0 : float
            Upstream stagnation temperature, K.
        P_down : float
            Downstream static pressure, Pa.
        R : float
            Specific gas constant, J/(kg·K).
        """
        g = self.gamma
        P_crit = P0 * self._critical_pressure_ratio()

        if P_down <= P_crit:
            # Choked: ṁ = Cd · A · P0 · √(γ/(RT0)) · (2/(γ+1))^((γ+1)/(2(γ-1)))
            Gamma = math.sqrt(g) * (2.0 / (g + 1.0)) ** ((g + 1.0) / (2.0 * (g - 1.0)))
            return self.Cd * self.A * P0 * Gamma / math.sqrt(R * T0)
        else:
            # Unchoked (subsonic compressible)
            ratio = P_down / P0
            term = ratio ** (2.0 / g) - ratio ** ((g + 1.0) / g)
            coeff = math.sqrt(2.0 * g / (g - 1.0) * term)
            rho0 = P0 / (R * T0)
            return self.Cd * self.A * math.sqrt(2.0 * rho0 * P0) * coeff

    def pressure_drop_incompressible(self, mass_flow: float, rho: float) -> float:
        """Inverse: ΔP from mass flow (incompressible)."""
        V = mass_flow / (rho * self.A * self.Cd)
        return 0.5 * rho * V**2

    def __repr__(self) -> str:
        return f"Orifice(D={self.D*1000:.2f} mm, Cd={self.Cd:.2f})"


# ---------------------------------------------------------------------------
# ShowerheadInjector
# ---------------------------------------------------------------------------

class ShowerheadInjector:
    """
    Showerhead (impinging-jet / multiple-orifice) injector sizing.

    For a desired pressure drop ΔP and total mass flow ṁ, computes
    the number and diameter of injection holes.

    The sizing relation (incompressible):
        A_total = ṁ / (Cd · √(2ρΔP))
        d_hole  = √(4 · A_total / (π · N))

    Parameters
    ----------
    n_holes : int
        Number of injection holes.
    Cd : float
        Discharge coefficient per hole (0.65–0.72 typical).

    Examples
    --------
    >>> inj = ShowerheadInjector(n_holes=60, Cd=0.70)
    >>> d = inj.hole_diameter(mass_flow=0.35, dP=0.2e6, rho=800.0)
    >>> dP = inj.pressure_drop(mass_flow=0.35, hole_diameter=d, rho=800.0)
    """

    def __init__(self, n_holes: int, Cd: float = 0.70):
        self.N = n_holes
        self.Cd = Cd

    def total_area(self, mass_flow: float, dP: float, rho: float) -> float:
        """
        Total injector orifice area A_total (m²).

        A_total = ṁ / (Cd · √(2ρΔP))
        """
        return mass_flow / (self.Cd * math.sqrt(2.0 * rho * dP))

    def hole_diameter(self, mass_flow: float, dP: float, rho: float) -> float:
        """
        Individual hole diameter d (m) for given ṁ, ΔP, ρ.
        """
        A_total = self.total_area(mass_flow, dP, rho)
        A_hole = A_total / self.N
        return math.sqrt(4.0 * A_hole / math.pi)

    def pressure_drop(self, mass_flow: float, hole_diameter: float,
                       rho: float) -> float:
        """
        Pressure drop across the injector, Pa.

        ΔP = (ṁ / (Cd · A_total))² / (2ρ)
        """
        A_hole = math.pi * (hole_diameter / 2.0) ** 2
        A_total = A_hole * self.N
        V = mass_flow / (self.Cd * A_total * rho)
        return 0.5 * rho * V**2

    def injector_summary(self, mass_flow: float, dP: float,
                          rho: float) -> dict:
        """
        Return a summary dict of injector design parameters.
        """
        d = self.hole_diameter(mass_flow, dP, rho)
        A_hole = math.pi * (d / 2.0) ** 2
        V_inj = mass_flow / (self.Cd * A_hole * self.N * rho)
        return {
            "n_holes": self.N,
            "Cd": self.Cd,
            "hole_diameter_mm": d * 1000.0,
            "hole_area_mm2": A_hole * 1e6,
            "injection_velocity_m_s": V_inj,
            "pressure_drop_kPa": dP / 1000.0,
            "total_area_mm2": A_hole * self.N * 1e6,
        }

    def oxidiser_fuel_ratio_check(self,
                                   mdot_ox: float, dP_ox: float, rho_ox: float,
                                   mdot_fu: float, dP_fu: float, rho_fu: float,
                                   n_ox: Optional[int] = None,
                                   n_fu: Optional[int] = None) -> dict:
        """
        Cross-check both propellant circuits.

        Returns hole diameters and momentum flux ratio J = ρ_ox·V_ox² / ρ_fu·V_fu²
        (impingement efficiency criterion).
        """
        n_ox = n_ox or self.N // 2
        n_fu = n_fu or self.N - n_ox
        inj_ox = ShowerheadInjector(n_ox, self.Cd)
        inj_fu = ShowerheadInjector(n_fu, self.Cd)
        d_ox = inj_ox.hole_diameter(mdot_ox, dP_ox, rho_ox)
        d_fu = inj_fu.hole_diameter(mdot_fu, dP_fu, rho_fu)
        A_ox = math.pi * (d_ox / 2.0) ** 2
        A_fu = math.pi * (d_fu / 2.0) ** 2
        V_ox = mdot_ox / (self.Cd * A_ox * n_ox * rho_ox)
        V_fu = mdot_fu / (self.Cd * A_fu * n_fu * rho_fu)
        J = rho_ox * V_ox**2 / (rho_fu * V_fu**2)
        return {
            "d_ox_mm": d_ox * 1000.0,
            "d_fu_mm": d_fu * 1000.0,
            "V_ox_m_s": V_ox,
            "V_fu_m_s": V_fu,
            "momentum_flux_ratio_J": J,
        }

    def __repr__(self) -> str:
        return f"ShowerheadInjector(N={self.N}, Cd={self.Cd:.2f})"


# ---------------------------------------------------------------------------
# Swirl injector — simplex atomizer element (coaxial-swirl building block)
# ---------------------------------------------------------------------------

class SwirlInjector:
    """
    Simplex swirl-atomizer injector element (single propellant stream).

    A swirl injector feeds ``n_ports`` tangential inlet ports into a
    central swirl chamber; the resulting angular momentum produces a
    conical hollow spray with a free gas/vapour core, giving finer
    atomization than a plain orifice at the same pressure drop -- at the
    cost of a lower discharge coefficient. Pairing an oxidiser-side swirl
    element with a surrounding fuel-side swirl annulus (each independently
    sized by this class) gives the classic "coaxial swirl" injector element
    used on many LOx/hydrocarbon and LOx/alcohol engines.

    Geometric characteristic
    -------------------------
        A = (R_in * R_exit) / (n_ports * r_port**2)

    R_in    : radius from the injector axis to the tangential port
              centreline, m
    R_exit  : swirl chamber / exit orifice radius, m
    n_ports : number of tangential inlet ports
    r_port  : radius of each tangential inlet port, m

    Discharge coefficient approximation
    -------------------------------------
        Cd ~= 1 / sqrt(A)

    This is a first-order engineering approximation to the classical ideal
    (inviscid) swirl-atomizer theory (Bazarov; see Yang, Habiballah & Popp,
    "Liquid Rocket Thrust Chambers", AIAA, ch. on injectors), reasonably
    accurate over the A ~ 1.5-4 range typical of rocket propellant
    injectors. It is NOT a replacement for cold-flow test data, the full
    transcendental swirl-flow solution, or CFD -- use for preliminary
    sizing only.

    Examples
    --------
    >>> inj, Cd = SwirlInjector.design_for_mass_flow(
    ...     mass_flow=0.2, dP=4e5, rho=1141.0, n_ports=3, swirl_number=2.5)
    >>> inj.mass_flow(rho=1141.0, dP=4e5)   # should recover ~0.2 kg/s
    """

    def __init__(self, R_in: float, R_exit: float, n_ports: int, r_port: float):
        self.R_in = R_in
        self.R_exit = R_exit
        self.n_ports = n_ports
        self.r_port = r_port
        self.A = (R_in * R_exit) / (n_ports * r_port ** 2)
        self.Cd = 1.0 / math.sqrt(self.A)

    def exit_area(self) -> float:
        """Exit orifice area, m^2."""
        return math.pi * self.R_exit ** 2

    def mass_flow(self, rho: float, dP: float) -> float:
        """
        Mass flow through the swirl element, kg/s.

        ṁ = Cd . A_exit . sqrt(2 . rho . dP)
        """
        return self.Cd * self.exit_area() * math.sqrt(2.0 * rho * dP)

    @classmethod
    def design_for_mass_flow(cls, mass_flow: float, dP: float, rho: float,
                              n_ports: int = 3, swirl_number: float = 2.5,
                              R_in_to_R_exit: float = 1.6) -> tuple["SwirlInjector", float]:
        """
        Size a swirl injector element for a target mass flow and pressure drop.

        Parameters
        ----------
        mass_flow : float
            Target mass flow through this element, kg/s.
        dP : float
            Injector pressure drop, Pa.
        rho : float
            Propellant density, kg/m^3.
        n_ports : int
            Number of tangential inlet ports (typically 2-6).
        swirl_number : float
            Target geometric characteristic A (~1.5-4 typical; higher =
            finer atomization, lower Cd, more dP for a given flow).
        R_in_to_R_exit : float
            Ratio of tangential-port centreline radius to exit radius
            (typical range 1.2-2.0).

        Returns
        -------
        (SwirlInjector, Cd) : the sized element and its discharge coefficient.
        """
        Cd = 1.0 / math.sqrt(swirl_number)
        A_exit = mass_flow / (Cd * math.sqrt(2.0 * rho * dP))
        R_exit = math.sqrt(A_exit / math.pi)
        R_in = R_exit * R_in_to_R_exit
        r_port = math.sqrt(R_in * R_exit / (n_ports * swirl_number))
        return cls(R_in, R_exit, n_ports, r_port), Cd

    def __repr__(self) -> str:
        return (f"SwirlInjector(A={self.A:.2f}, Cd={self.Cd:.2f}, "
                f"R_exit={self.R_exit*1000:.2f} mm, n_ports={self.n_ports})")
