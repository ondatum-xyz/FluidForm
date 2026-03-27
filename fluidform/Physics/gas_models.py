"""
Gas thermodynamic models for compressible flow calculations.

Classes:
    CaloricallyPerfectGas  — constant γ, R (ideal gas with fixed specific heats)
    VanDerWaals            — Van der Waals real-gas EOS
    PengRobinson           — Peng-Robinson cubic EOS (best for cryogenics)

Propellant species data accessible via:
    SPECIES  — dict of {name: GasSpecies} with molecular/critical properties
"""

from __future__ import annotations
import math
from dataclasses import dataclass, field
from typing import Optional


# ---------------------------------------------------------------------------
# Species database
# ---------------------------------------------------------------------------

@dataclass
class GasSpecies:
    """Molecular and critical-point properties for a single species."""
    name: str
    M_mol: float          # Molar mass, kg/mol
    gamma: float          # Ratio of specific heats (calorically perfect approx.)
    T_crit: float         # Critical temperature, K
    P_crit: float         # Critical pressure, Pa
    omega: float          # Acentric factor (Peng-Robinson)
    # Enthalpy of formation at 298 K, J/mol (for combustion energy balance)
    h_form: float = 0.0


SPECIES: dict[str, GasSpecies] = {
    # Oxidisers
    "LOx": GasSpecies(
        name="LOx", M_mol=0.032, gamma=1.40,
        T_crit=154.6, P_crit=5.043e6, omega=0.022,
        h_form=0.0,
    ),
    "H2O2": GasSpecies(
        name="H2O2", M_mol=0.034, gamma=1.30,
        T_crit=728.0, P_crit=22.0e6, omega=0.363,
        h_form=-187900.0,
    ),
    "N2O4": GasSpecies(
        name="N2O4", M_mol=0.092, gamma=1.27,
        T_crit=431.1, P_crit=10.13e6, omega=0.851,
        h_form=9160.0,
    ),
    "N2O": GasSpecies(
        name="N2O", M_mol=0.044, gamma=1.30,
        T_crit=309.6, P_crit=7.245e6, omega=0.165,
        h_form=82050.0,
    ),
    # Fuels
    "LH2": GasSpecies(
        name="LH2", M_mol=0.002, gamma=1.41,
        T_crit=33.2, P_crit=1.297e6, omega=-0.216,
        h_form=0.0,
    ),
    "Ethanol": GasSpecies(
        name="Ethanol", M_mol=0.046, gamma=1.13,
        T_crit=514.0, P_crit=6.137e6, omega=0.645,
        h_form=-277700.0,
    ),
    "Methane": GasSpecies(
        name="Methane", M_mol=0.016, gamma=1.32,
        T_crit=190.4, P_crit=4.599e6, omega=0.011,
        h_form=-74900.0,
    ),
    "Kerosene": GasSpecies(
        # Approximate as C12H24 (RP-1 surrogate)
        name="Kerosene", M_mol=0.168, gamma=1.05,
        T_crit=650.0, P_crit=2.0e6, omega=0.490,
        h_form=-290800.0,
    ),
    "MMH": GasSpecies(
        name="MMH", M_mol=0.046, gamma=1.20,
        T_crit=585.0, P_crit=7.7e6, omega=0.318,
        h_form=53600.0,
    ),
    # Combustion products (approximate, for downstream calculations)
    "H2O": GasSpecies(
        name="H2O", M_mol=0.018, gamma=1.33,
        T_crit=647.1, P_crit=22.064e6, omega=0.345,
        h_form=-241800.0,
    ),
    "CO2": GasSpecies(
        name="CO2", M_mol=0.044, gamma=1.29,
        T_crit=304.1, P_crit=7.377e6, omega=0.239,
        h_form=-393500.0,
    ),
    "CO": GasSpecies(
        name="CO", M_mol=0.028, gamma=1.40,
        T_crit=132.9, P_crit=3.499e6, omega=0.066,
        h_form=-110500.0,
    ),
    "N2": GasSpecies(
        name="N2", M_mol=0.028, gamma=1.40,
        T_crit=126.2, P_crit=3.390e6, omega=0.039,
        h_form=0.0,
    ),
}

# Universal gas constant, J/(mol·K)
R_UNIVERSAL = 8.314462618


# ---------------------------------------------------------------------------
# Calorically Perfect Gas (ideal gas, constant γ)
# ---------------------------------------------------------------------------

class CaloricallyPerfectGas:
    """
    Ideal gas with constant ratio of specific heats γ.

    Parameters
    ----------
    gamma : float
        Ratio of specific heats Cp/Cv.
    M_mol : float
        Molar mass, kg/mol.  Alternatively supply R_specific directly.
    R_specific : float, optional
        Specific gas constant, J/(kg·K).  Computed from M_mol if not given.
    species : str, optional
        Look up γ and M_mol from the SPECIES table.

    Examples
    --------
    >>> gas = CaloricallyPerfectGas.from_species("Ethanol")
    >>> gas = CaloricallyPerfectGas(gamma=1.25, M_mol=0.022)
    """

    def __init__(self,
                 gamma: float,
                 M_mol: Optional[float] = None,
                 R_specific: Optional[float] = None):
        self.gamma = gamma
        if R_specific is not None:
            self.R = R_specific
            self.M_mol = R_UNIVERSAL / R_specific
        elif M_mol is not None:
            self.M_mol = M_mol
            self.R = R_UNIVERSAL / M_mol
        else:
            raise ValueError("Supply either M_mol or R_specific.")
        self.Cp = self.gamma * self.R / (self.gamma - 1.0)
        self.Cv = self.R / (self.gamma - 1.0)

    @classmethod
    def from_species(cls, name: str) -> "CaloricallyPerfectGas":
        """Construct from the built-in species table."""
        sp = SPECIES[name]
        return cls(gamma=sp.gamma, M_mol=sp.M_mol)

    # --- Thermodynamic state --------------------------------------------------

    def speed_of_sound(self, T: float) -> float:
        """Isentropic speed of sound, m/s."""
        return math.sqrt(self.gamma * self.R * T)

    def density(self, T: float, P: float) -> float:
        """Density from ideal gas law, kg/m³."""
        return P / (self.R * T)

    def enthalpy(self, T: float, T_ref: float = 298.15) -> float:
        """Specific enthalpy relative to T_ref, J/kg."""
        return self.Cp * (T - T_ref)

    def internal_energy(self, T: float, T_ref: float = 298.15) -> float:
        """Specific internal energy relative to T_ref, J/kg."""
        return self.Cv * (T - T_ref)

    # --- Stagnation (total) quantities ----------------------------------------

    def stagnation_temperature(self, T: float, mach: float) -> float:
        """Total temperature T0 from static T and Mach number."""
        return T * (1.0 + 0.5 * (self.gamma - 1.0) * mach**2)

    def stagnation_pressure(self, P: float, mach: float) -> float:
        """Total pressure P0 from static P and Mach number."""
        exp = self.gamma / (self.gamma - 1.0)
        return P * (1.0 + 0.5 * (self.gamma - 1.0) * mach**2) ** exp

    def static_temperature(self, T0: float, mach: float) -> float:
        """Static temperature from stagnation T0 and Mach number."""
        return T0 / (1.0 + 0.5 * (self.gamma - 1.0) * mach**2)

    def static_pressure(self, P0: float, mach: float) -> float:
        """Static pressure from stagnation P0 and Mach number."""
        exp = self.gamma / (self.gamma - 1.0)
        return P0 / (1.0 + 0.5 * (self.gamma - 1.0) * mach**2) ** exp

    def mach_from_velocity(self, v: float, T: float) -> float:
        """Mach number from velocity v (m/s) and static temperature T (K)."""
        return v / self.speed_of_sound(T)

    def vandenkerckhove(self) -> float:
        """
        Vandenkerckhove function Γ(γ) — appears in choked mass-flow relations.

        Γ = √γ · (2/(γ+1))^((γ+1)/(2(γ-1)))
        """
        g = self.gamma
        return math.sqrt(g) * (2.0 / (g + 1.0)) ** ((g + 1.0) / (2.0 * (g - 1.0)))

    def __repr__(self) -> str:
        return (f"CaloricallyPerfectGas(γ={self.gamma:.3f}, "
                f"M={self.M_mol*1000:.1f} g/mol, R={self.R:.1f} J/kg/K)")


# ---------------------------------------------------------------------------
# Van der Waals EOS
# ---------------------------------------------------------------------------

class VanDerWaals:
    """
    Van der Waals real-gas equation of state.

        (P + a/v²)(v - b) = RT       [v = molar volume, m³/mol]

    Parameters are derived from critical-point properties:
        a = 27 R² T_c² / (64 P_c)
        b = R T_c / (8 P_c)

    This model is less accurate than Peng-Robinson but algebraically simpler.
    """

    def __init__(self, species: str):
        sp = SPECIES[species]
        self.M_mol = sp.M_mol
        self.R_mol = R_UNIVERSAL          # J/(mol·K)
        self.R_sp = R_UNIVERSAL / sp.M_mol  # J/(kg·K)
        Tc, Pc = sp.T_crit, sp.P_crit
        self.a = 27.0 * self.R_mol**2 * Tc**2 / (64.0 * Pc)  # Pa·m⁶/mol²
        self.b = self.R_mol * Tc / (8.0 * Pc)                  # m³/mol

    def pressure(self, T: float, rho: float) -> float:
        """Pressure from temperature T (K) and density rho (kg/m³)."""
        v = self.M_mol / rho             # molar volume, m³/mol
        return self.R_mol * T / (v - self.b) - self.a / v**2

    def compressibility(self, T: float, P: float,
                        rho_guess: Optional[float] = None) -> float:
        """
        Compressibility factor Z = Pv/(RT) solved iteratively.
        Returns Z (dimensionless).
        """
        v = self._molar_volume(T, P, rho_guess)
        return P * v / (self.R_mol * T)

    def density(self, T: float, P: float,
                rho_guess: Optional[float] = None) -> float:
        """Density, kg/m³, from T and P."""
        v = self._molar_volume(T, P, rho_guess)
        return self.M_mol / v

    def _molar_volume(self, T: float, P: float,
                      rho_guess: Optional[float]) -> float:
        """Solve cubic Van der Waals equation for molar volume."""
        # VdW cubic: Pv³ - (Pb + RT)v² + av - ab = 0
        # Coefficients for numpy or manual cubic solve
        # Use successive substitution from ideal-gas seed
        v = rho_guess and (self.M_mol / rho_guess) or (self.R_mol * T / P)
        for _ in range(200):
            v_new = self.b + self.R_mol * T / (P + self.a / v**2)
            if abs(v_new - v) < 1e-10 * v:
                break
            v = v_new
        return v

    def __repr__(self) -> str:
        return f"VanDerWaals(a={self.a:.4g}, b={self.b:.4g})"


# ---------------------------------------------------------------------------
# Peng-Robinson EOS
# ---------------------------------------------------------------------------

class PengRobinson:
    """
    Peng-Robinson cubic equation of state (1976).

        P = RT/(v-b) - a·α(T) / (v(v+b) + b(v-b))

    More accurate than Van der Waals, especially for liquids and cryogens.

    Parameters are derived from critical-point properties and acentric factor ω:
        a  = 0.45724 R² Tc² / Pc
        b  = 0.07780 R  Tc  / Pc
        κ  = 0.37464 + 1.54226 ω - 0.26992 ω²
        α(T) = (1 + κ(1 - √(T/Tc)))²

    Usage
    -----
    >>> pr = PengRobinson("LOx")
    >>> rho = pr.density(90.0, 2e6)   # liquid oxygen at 90 K, 2 MPa
    >>> Z   = pr.compressibility(300.0, 1e5)
    """

    def __init__(self, species: str):
        sp = SPECIES[species]
        self.species_name = species
        self.M_mol = sp.M_mol
        self.R_mol = R_UNIVERSAL
        self.R_sp = R_UNIVERSAL / sp.M_mol
        Tc, Pc, omega = sp.T_crit, sp.P_crit, sp.omega
        self.Tc = Tc
        self.Pc = Pc
        self.a = 0.45724 * self.R_mol**2 * Tc**2 / Pc
        self.b = 0.07780 * self.R_mol * Tc / Pc
        self.kappa = 0.37464 + 1.54226 * omega - 0.26992 * omega**2

    def _alpha(self, T: float) -> float:
        """Temperature-dependent α(T) function."""
        return (1.0 + self.kappa * (1.0 - math.sqrt(T / self.Tc))) ** 2

    def pressure(self, T: float, rho: float) -> float:
        """Pressure from T (K) and density rho (kg/m³)."""
        v = self.M_mol / rho
        a_eff = self.a * self._alpha(T)
        return (self.R_mol * T / (v - self.b)
                - a_eff / (v * (v + self.b) + self.b * (v - self.b)))

    def density(self, T: float, P: float,
                phase: str = "auto",
                rho_guess: Optional[float] = None) -> float:
        """
        Density from T (K) and P (Pa).

        Parameters
        ----------
        phase : "liquid" | "gas" | "auto"
            Which root of the cubic to return. "auto" selects the
            thermodynamically stable root (highest Z for gas, lowest for liquid).
        """
        Z_roots = self._solve_Z(T, P)
        Z_real = [z for z in Z_roots if z > 0]
        if not Z_real:
            raise ValueError(f"No positive Z root for T={T}, P={P}")
        if len(Z_real) == 1 or phase == "gas":
            Z = max(Z_real)
        elif phase == "liquid":
            Z = min(Z_real)
        else:  # auto — pick root with lower Gibbs energy
            Z = max(Z_real) if T > self.Tc else min(Z_real)
        v = Z * self.R_mol * T / P
        return self.M_mol / v

    def compressibility(self, T: float, P: float,
                        phase: str = "auto") -> float:
        """Compressibility factor Z (dimensionless)."""
        rho = self.density(T, P, phase)
        v = self.M_mol / rho
        return P * v / (self.R_mol * T)

    def _solve_Z(self, T: float, P: float) -> list[float]:
        """
        Solve the PR cubic in Z form:
            Z³ - (1-B)Z² + (A-3B²-2B)Z - (AB-B²-B³) = 0

        Returns up to 3 real roots.
        """
        alpha = self._alpha(T)
        A = self.a * alpha * P / (self.R_mol * T) ** 2
        B = self.b * P / (self.R_mol * T)

        # Coefficients of Z³ + p·Z² + q·Z + r = 0
        p = -(1.0 - B)
        q = A - 3.0 * B**2 - 2.0 * B
        r = -(A * B - B**2 - B**3)

        return _cubic_real_roots(p, q, r)

    def speed_of_sound(self, T: float, P: float, phase: str = "gas") -> float:
        """
        Speed of sound via numerical derivative of P w.r.t. density
        at constant entropy (approximated here as constant T for simplicity).

        For precise isentropic calculation use dP/dρ|s = (∂P/∂ρ)T + T(∂P/∂T)²_ρ / ρ²Cv.
        This simplified version is adequate for gas-phase engineering use.
        """
        rho = self.density(T, P, phase)
        eps = rho * 1e-4
        dP = self.pressure(T, rho + eps) - self.pressure(T, rho - eps)
        drho = 2.0 * eps
        return math.sqrt(abs(dP / drho))

    def __repr__(self) -> str:
        return (f"PengRobinson({self.species_name}, "
                f"Tc={self.Tc} K, Pc={self.Pc/1e6:.2f} MPa)")


# ---------------------------------------------------------------------------
# Helper: analytical cubic root solver
# ---------------------------------------------------------------------------

def _cubic_real_roots(p: float, q: float, r: float) -> list[float]:
    """
    Solve x³ + p·x² + q·x + r = 0, returning all real roots.
    Uses the trigonometric method for the three-real-root case.
    """
    # Depress the cubic: substitute x = t - p/3
    a = q - p**2 / 3.0
    b = r + 2.0 * p**3 / 27.0 - p * q / 3.0

    discriminant = -(4.0 * a**3 + 27.0 * b**2)

    shift = -p / 3.0

    if discriminant > 0:
        # Three distinct real roots — trigonometric method
        m = 2.0 * math.sqrt(-a / 3.0)
        theta = math.acos(3.0 * b / (a * m)) / 3.0
        roots = [
            m * math.cos(theta - 2.0 * math.pi * k / 3.0) + shift
            for k in range(3)
        ]
    else:
        # One real root (and two complex conjugates)
        A3 = -b / 2.0 + math.sqrt(max(b**2 / 4.0 + a**3 / 27.0, 0.0))
        B3 = -b / 2.0 - math.sqrt(max(b**2 / 4.0 + a**3 / 27.0, 0.0))
        A = math.copysign(abs(A3) ** (1.0 / 3.0), A3)
        B = math.copysign(abs(B3) ** (1.0 / 3.0), B3)
        roots = [A + B + shift]

    return roots
