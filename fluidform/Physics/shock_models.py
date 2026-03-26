"""
Compressible flow shock and expansion models.

Classes
-------
NormalShock
    Rankine-Hugoniot relations across a normal shock.
ObliqueShock
    θ-β-M relation for an oblique shock.  Solves for shock angle β
    given deflection angle θ and upstream Mach M1.
PrandtlMeyerExpansion
    Supersonic expansion fan via the Prandtl-Meyer function ν(M).

All classes require a CaloricallyPerfectGas (or gamma value directly).
"""

from __future__ import annotations
import math
from typing import Optional
from .gas_models import CaloricallyPerfectGas

try:
    from scipy.optimize import brentq as _brentq
    _SCIPY = True
except ImportError:
    _SCIPY = False


# ---------------------------------------------------------------------------
# Normal shock
# ---------------------------------------------------------------------------

class NormalShock:
    """
    Normal shock relations (Rankine-Hugoniot).

    Subscript 1 = upstream (supersonic), subscript 2 = downstream.

    Parameters
    ----------
    gas : CaloricallyPerfectGas | float
        Gas model, or raw γ value.

    Examples
    --------
    >>> ns = NormalShock(gamma=1.4)
    >>> ns.M2(2.5)          # downstream Mach
    >>> ns.P_ratio(2.5)     # P2/P1
    >>> ns.T_ratio(2.5)     # T2/T1
    """

    def __init__(self, gas=None, *, gamma: Optional[float] = None):
        if gamma is not None:
            self.gamma = gamma
        elif isinstance(gas, CaloricallyPerfectGas):
            self.gamma = gas.gamma
        elif isinstance(gas, (int, float)):
            self.gamma = float(gas)
        else:
            raise TypeError("Provide gas (CaloricallyPerfectGas) or gamma=.")

    def M2(self, M1: float) -> float:
        """Downstream Mach number."""
        g = self.gamma
        return math.sqrt((M1**2 + 2.0 / (g - 1.0)) /
                         (2.0 * g / (g - 1.0) * M1**2 - 1.0))

    def P_ratio(self, M1: float) -> float:
        """Static pressure ratio P2/P1."""
        g = self.gamma
        return (2.0 * g * M1**2 - (g - 1.0)) / (g + 1.0)

    def T_ratio(self, M1: float) -> float:
        """Static temperature ratio T2/T1."""
        g = self.gamma
        num = (2.0 * g * M1**2 - (g - 1.0)) * (2.0 + (g - 1.0) * M1**2)
        den = (g + 1.0)**2 * M1**2
        return num / den

    def rho_ratio(self, M1: float) -> float:
        """Density ratio ρ2/ρ1."""
        g = self.gamma
        return (g + 1.0) * M1**2 / (2.0 + (g - 1.0) * M1**2)

    def P0_ratio(self, M1: float) -> float:
        """
        Stagnation pressure ratio P02/P01 (total pressure recovery).
        Always ≤ 1.0.
        """
        g = self.gamma
        # Rayleigh Pitot formula
        term1 = ((g + 1.0) / 2.0 * M1**2) ** (g / (g - 1.0))
        term2 = ((g + 1.0) / (2.0 * g * M1**2 - (g - 1.0))) ** (1.0 / (g - 1.0))
        return term1 * term2

    def downstream_state(self, M1: float, T1: float, P1: float) -> dict:
        """
        Convenience: return full downstream state given upstream M1, T1, P1.

        Returns
        -------
        dict with keys M2, T2, P2, rho2_over_rho1, P02_over_P01.
        """
        return {
            "M2": self.M2(M1),
            "T2": T1 * self.T_ratio(M1),
            "P2": P1 * self.P_ratio(M1),
            "rho_ratio": self.rho_ratio(M1),
            "P0_ratio": self.P0_ratio(M1),
        }

    def M1_from_P_ratio(self, P2_P1: float) -> float:
        """Invert P2/P1 → M1 (upstream Mach number)."""
        g = self.gamma
        M1_sq = (P2_P1 * (g + 1.0) + (g - 1.0)) / (2.0 * g)
        return math.sqrt(M1_sq)

    def entropy_rise(self, M1: float, R: float) -> float:
        """
        Specific entropy increase across the shock, J/(kg·K).

        Δs = -R · ln(P02/P01)
        """
        return -R * math.log(self.P0_ratio(M1))

    def __repr__(self) -> str:
        return f"NormalShock(γ={self.gamma})"


# ---------------------------------------------------------------------------
# Oblique shock
# ---------------------------------------------------------------------------

class ObliqueShock:
    """
    Oblique shock wave — θ-β-M relation.

    θ (deflection angle) is the flow turning angle (radians or degrees).
    β (shock angle)      is measured from the upstream flow direction.

    For a given M1 and θ, two shock solutions exist:
        - "weak" shock: lower β, smaller pressure rise (common in practice)
        - "strong" shock: higher β, M2 may be subsonic

    Parameters
    ----------
    gas : CaloricallyPerfectGas | float
        Gas model or γ.

    Examples
    --------
    >>> os = ObliqueShock(gamma=1.4)
    >>> beta_rad = os.shock_angle(M1=3.0, theta_deg=15.0)
    >>> state = os.downstream_state(M1=3.0, theta_deg=15.0, T1=300, P1=1e5)
    """

    def __init__(self, gas=None, *, gamma: Optional[float] = None):
        if gamma is not None:
            self.gamma = gamma
        elif isinstance(gas, CaloricallyPerfectGas):
            self.gamma = gas.gamma
        elif isinstance(gas, (int, float)):
            self.gamma = float(gas)
        else:
            raise TypeError("Provide gas (CaloricallyPerfectGas) or gamma=.")

    def _theta_beta_M(self, M1: float, beta_rad: float) -> float:
        """θ from M1 and β — the θ-β-M relation."""
        g = self.gamma
        num = 2.0 * (M1**2 * math.sin(beta_rad)**2 - 1.0)
        den = math.tan(beta_rad) * (M1**2 * (g + math.cos(2.0 * beta_rad)) + 2.0)
        return math.atan2(num, den)  # radians

    def shock_angle(self, M1: float,
                    theta_deg: float,
                    weak: bool = True,
                    tol: float = 1e-9) -> float:
        """
        Shock angle β (radians) for a given upstream Mach M1 and
        flow deflection θ (degrees).

        Parameters
        ----------
        M1 : float
            Upstream Mach number (>1).
        theta_deg : float
            Flow deflection angle, degrees.
        weak : bool
            True → weak shock solution (typical). False → strong shock.
        tol : float
            Convergence tolerance, radians.

        Raises
        ------
        ValueError
            If θ exceeds the maximum deflection angle for M1 (detached shock).
        """
        theta_rad = math.radians(theta_deg)
        mu = math.asin(1.0 / M1)  # Mach angle — lower bound for β

        # Maximum deflection angle check
        theta_max_rad = self._max_deflection(M1)
        if theta_rad > theta_max_rad:
            raise ValueError(
                f"Deflection {theta_deg:.2f}° exceeds max {math.degrees(theta_max_rad):.2f}° "
                f"for M={M1:.3f} — shock is detached."
            )

        f = lambda beta: self._theta_beta_M(M1, beta) - theta_rad

        if _SCIPY:
            if weak:
                beta = _brentq(f, mu + 1e-9, math.pi / 2.0 - 1e-9, xtol=tol)
            else:
                beta = _brentq(f, math.pi / 2.0 + 1e-9, math.pi - 1e-9, xtol=tol)
        else:
            from .isentropic_flow import _bisect
            if weak:
                beta = _bisect(f, (mu + 1e-9, math.pi / 2.0 - 1e-9), tol)
            else:
                beta = _bisect(f, (math.pi / 2.0 + 1e-9, math.pi - 1e-9), tol)

        return beta

    def _max_deflection(self, M1: float) -> float:
        """Maximum flow deflection angle before shock detaches (radians)."""
        # Find β that maximises θ(β) numerically
        mu = math.asin(1.0 / M1)
        betas = [mu + (math.pi / 2.0 - mu) * i / 200 for i in range(1, 200)]
        thetas = [self._theta_beta_M(M1, b) for b in betas]
        return max(thetas)

    def M1n(self, M1: float, beta_rad: float) -> float:
        """Normal component of upstream Mach number."""
        return M1 * math.sin(beta_rad)

    def M2(self, M1: float, theta_deg: float, weak: bool = True) -> float:
        """Downstream Mach number."""
        beta = self.shock_angle(M1, theta_deg, weak)
        g = self.gamma
        M1n = self.M1n(M1, beta)
        theta_rad = math.radians(theta_deg)
        M2n_sq = (M1n**2 + 2.0 / (g - 1.0)) / (2.0 * g / (g - 1.0) * M1n**2 - 1.0)
        M2n = math.sqrt(M2n_sq)
        return M2n / math.sin(beta - theta_rad)

    def P_ratio(self, M1: float, theta_deg: float, weak: bool = True) -> float:
        """Static pressure ratio P2/P1 across the oblique shock."""
        beta = self.shock_angle(M1, theta_deg, weak)
        g = self.gamma
        M1n = self.M1n(M1, beta)
        return (2.0 * g * M1n**2 - (g - 1.0)) / (g + 1.0)

    def T_ratio(self, M1: float, theta_deg: float, weak: bool = True) -> float:
        """Static temperature ratio T2/T1."""
        beta = self.shock_angle(M1, theta_deg, weak)
        g = self.gamma
        M1n = self.M1n(M1, beta)
        num = (2.0 * g * M1n**2 - (g - 1.0)) * (2.0 + (g - 1.0) * M1n**2)
        den = (g + 1.0)**2 * M1n**2
        return num / den

    def downstream_state(self, M1: float, theta_deg: float,
                         T1: float, P1: float,
                         weak: bool = True) -> dict:
        """Full downstream state after an oblique shock."""
        beta = self.shock_angle(M1, theta_deg, weak)
        return {
            "beta_deg": math.degrees(beta),
            "M2": self.M2(M1, theta_deg, weak),
            "P2": P1 * self.P_ratio(M1, theta_deg, weak),
            "T2": T1 * self.T_ratio(M1, theta_deg, weak),
        }

    def __repr__(self) -> str:
        return f"ObliqueShock(γ={self.gamma})"


# ---------------------------------------------------------------------------
# Prandtl-Meyer expansion fan
# ---------------------------------------------------------------------------

class PrandtlMeyerExpansion:
    """
    Isentropic expansion of supersonic flow around a convex corner.

    The Prandtl-Meyer function ν(M) gives the turning angle required to
    accelerate from M=1 to Mach M:

        ν(M) = √((γ+1)/(γ-1)) · arctan(√((γ-1)/(γ+1)·(M²-1))) − arctan(√(M²-1))

    For a corner of deflection angle θ:
        ν2 = ν1 + θ  (expansion, flow turns away from normal)

    Downstream quantities are obtained from isentropic relations using M2.

    Parameters
    ----------
    gas : CaloricallyPerfectGas | float
        Gas model or γ.

    Examples
    --------
    >>> pm = PrandtlMeyerExpansion(gamma=1.4)
    >>> nu1 = pm.nu(2.0)              # ν at M=2
    >>> M2  = pm.M_from_nu(nu1 + math.radians(10.0))  # after 10° expansion
    """

    def __init__(self, gas=None, *, gamma: Optional[float] = None):
        if gamma is not None:
            self.gamma = gamma
        elif isinstance(gas, CaloricallyPerfectGas):
            self.gamma = gas.gamma
        elif isinstance(gas, (int, float)):
            self.gamma = float(gas)
        else:
            raise TypeError("Provide gas (CaloricallyPerfectGas) or gamma=.")

    def nu(self, M: float) -> float:
        """
        Prandtl-Meyer function ν(M), radians.
        M must be ≥ 1.
        """
        if M < 1.0:
            raise ValueError(f"M must be ≥ 1 for PM expansion; got M={M}")
        g = self.gamma
        ratio = math.sqrt((g - 1.0) / (g + 1.0))
        return (math.sqrt((g + 1.0) / (g - 1.0)) *
                math.atan(ratio * math.sqrt(M**2 - 1.0)) -
                math.atan(math.sqrt(M**2 - 1.0)))

    def nu_deg(self, M: float) -> float:
        """Prandtl-Meyer function ν(M), degrees."""
        return math.degrees(self.nu(M))

    def M_from_nu(self, nu_rad: float, tol: float = 1e-9) -> float:
        """
        Invert ν → M.  Uses bracketed root-finding.

        Parameters
        ----------
        nu_rad : float
            Target Prandtl-Meyer angle, radians.
        tol : float
            Convergence tolerance.
        """
        nu_max = self.nu(1000.0)  # practical upper limit
        if nu_rad < 0 or nu_rad > nu_max:
            raise ValueError(
                f"ν={math.degrees(nu_rad):.2f}° out of range [0, {math.degrees(nu_max):.1f}°]"
            )
        f = lambda M: self.nu(M) - nu_rad
        if _SCIPY:
            return _brentq(f, 1.0 + 1e-9, 200.0, xtol=tol)
        else:
            from .isentropic_flow import _bisect
            return _bisect(f, (1.0 + 1e-9, 200.0), tol)

    def expand(self, M1: float, theta_deg: float,
               T0: float, P0: float) -> dict:
        """
        Compute state after expanding flow through deflection angle θ.

        Stagnation conditions T0, P0 are conserved across the isentropic fan.

        Parameters
        ----------
        M1 : float
            Upstream Mach number (≥ 1).
        theta_deg : float
            Deflection (turning) angle, degrees. Positive = expansion.
        T0 : float
            Upstream stagnation temperature, K.
        P0 : float
            Upstream stagnation pressure, Pa.

        Returns
        -------
        dict with keys M2, T2, P2, nu1_deg, nu2_deg.
        """
        theta_rad = math.radians(theta_deg)
        nu1 = self.nu(M1)
        nu2 = nu1 + theta_rad
        M2 = self.M_from_nu(nu2)

        # Isentropic from stagnation (T0, P0 conserved)
        g = self.gamma
        T2 = T0 / (1.0 + 0.5 * (g - 1.0) * M2**2)
        P2 = P0 / (1.0 + 0.5 * (g - 1.0) * M2**2) ** (g / (g - 1.0))

        return {
            "M2": M2,
            "T2": T2,
            "P2": P2,
            "nu1_deg": math.degrees(nu1),
            "nu2_deg": math.degrees(nu2),
        }

    def nozzle_over_expansion_regime(self, M_design: float,
                                      P_exit: float, P_ambient: float,
                                      gamma: Optional[float] = None) -> str:
        """
        Classify the nozzle flow regime.

        Returns one of:
            "perfectly_expanded"
            "over_expanded" — oblique shocks outside nozzle
            "highly_over_expanded" — normal shock inside nozzle
            "under_expanded" — expansion fans outside nozzle
        """
        if abs(P_exit - P_ambient) / P_ambient < 0.01:
            return "perfectly_expanded"
        elif P_exit < P_ambient:
            return "over_expanded"
        else:
            return "under_expanded"

    def __repr__(self) -> str:
        return f"PrandtlMeyerExpansion(γ={self.gamma})"
