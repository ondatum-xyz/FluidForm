"""
Isentropic compressible-flow relations for a calorically perfect gas.

All relations assume adiabatic, frictionless, 1-D flow.

Class
-----
IsentropicFlow
    Constructed from a CaloricallyPerfectGas.  All ratio methods return
    dimensionless quantities referenced to stagnation (total) conditions.

Key relations
-------------
    T/T0 = (1 + (γ-1)/2 · M²)⁻¹
    P/P0 = (T/T0)^(γ/(γ-1))
    ρ/ρ0 = (T/T0)^(1/(γ-1))
    A/A* = (1/M) · [(2/(γ+1)) · (1 + (γ-1)/2 · M²)]^((γ+1)/(2(γ-1)))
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
# Isentropic flow class
# ---------------------------------------------------------------------------

class IsentropicFlow:
    """
    Isentropic compressible flow relations.

    Parameters
    ----------
    gas : CaloricallyPerfectGas
        Thermodynamic model for the working fluid.

    Examples
    --------
    >>> from fluidform.Physics.gas_models import CaloricallyPerfectGas
    >>> gas = CaloricallyPerfectGas(gamma=1.25, M_mol=0.022)
    >>> iso = IsentropicFlow(gas)
    >>> iso.T_ratio(2.0)          # T/T0 at Mach 2
    >>> iso.mach_from_area_ratio(5.0, supersonic=True)
    """

    def __init__(self, gas: CaloricallyPerfectGas):
        self.gas = gas
        self.gamma = gas.gamma

    # --- Static / stagnation ratios ------------------------------------------

    def T_ratio(self, mach: float) -> float:
        """T/T0 — static-to-total temperature ratio."""
        return 1.0 / (1.0 + 0.5 * (self.gamma - 1.0) * mach**2)

    def P_ratio(self, mach: float) -> float:
        """P/P0 — static-to-total pressure ratio."""
        return self.T_ratio(mach) ** (self.gamma / (self.gamma - 1.0))

    def rho_ratio(self, mach: float) -> float:
        """ρ/ρ0 — static-to-total density ratio."""
        return self.T_ratio(mach) ** (1.0 / (self.gamma - 1.0))

    def velocity_coefficient(self, mach: float) -> float:
        """V/a0 — velocity normalised by stagnation speed of sound."""
        return mach * math.sqrt(self.T_ratio(mach))

    # --- Area ratio -----------------------------------------------------------

    def area_ratio(self, mach: float) -> float:
        """
        A/A* — area ratio relative to the sonic throat.

        Valid for both subsonic (M<1) and supersonic (M>1) branches.
        Returns ≥ 1.0 for all M ≠ 1.
        """
        g = self.gamma
        t = (2.0 / (g + 1.0)) * (1.0 + 0.5 * (g - 1.0) * mach**2)
        exp = (g + 1.0) / (2.0 * (g - 1.0))
        return (1.0 / mach) * t ** exp

    def mach_from_area_ratio(self, area_ratio: float,
                              supersonic: bool = True,
                              tol: float = 1e-9) -> float:
        """
        Invert A/A* → Mach number.

        Parameters
        ----------
        area_ratio : float
            A/A* ≥ 1.0.
        supersonic : bool
            True → return the supersonic root (M > 1).
            False → return the subsonic root (0 < M < 1).
        tol : float
            Convergence tolerance.

        Returns
        -------
        float
            Mach number.
        """
        if area_ratio < 1.0:
            raise ValueError(f"area_ratio must be ≥ 1, got {area_ratio:.4f}")
        if abs(area_ratio - 1.0) < 1e-10:
            return 1.0

        f = lambda M: self.area_ratio(M) - area_ratio

        if _SCIPY:
            if supersonic:
                return _brentq(f, 1.0 + 1e-9, 50.0, xtol=tol)
            else:
                return _brentq(f, 1e-9, 1.0 - 1e-9, xtol=tol)
        else:
            return _bisect(f,
                           (1.0 + 1e-9, 50.0) if supersonic else (1e-9, 1.0 - 1e-9),
                           tol)

    # --- Choked throat sizing -------------------------------------------------

    def throat_area(self, mass_flow: float, T0: float, P0: float) -> float:
        """
        Throat area A* for choked flow (m²).

        A* = ṁ √(T0) / (P0 · Γ(γ) / √R)

        Parameters
        ----------
        mass_flow : float
            Mass flow rate, kg/s.
        T0 : float
            Chamber total temperature, K.
        P0 : float
            Chamber total pressure, Pa.
        """
        gamma_func = self.gas.vandenkerckhove()   # Γ(γ)
        return mass_flow * math.sqrt(self.gas.R * T0) / (P0 * gamma_func)

    def throat_radius(self, mass_flow: float, T0: float, P0: float) -> float:
        """Throat radius r* (m) for choked flow."""
        return math.sqrt(self.throat_area(mass_flow, T0, P0) / math.pi)

    def mass_flow(self, A_star: float, T0: float, P0: float) -> float:
        """
        Mass flow rate through a choked throat of area A* (m²).

        ṁ = P0 · A* · Γ(γ) / √(R · T0)
        """
        gamma_func = self.gas.vandenkerckhove()
        return P0 * A_star * gamma_func / math.sqrt(self.gas.R * T0)

    # --- Nozzle performance ---------------------------------------------------

    def exit_mach(self, expansion_ratio: float) -> float:
        """Supersonic exit Mach number from nozzle expansion ratio A_exit/A*."""
        return self.mach_from_area_ratio(expansion_ratio, supersonic=True)

    def exit_velocity(self, T0: float, mach_exit: float) -> float:
        """
        Nozzle exit velocity (m/s).

        V_e = M_e · √(γ · R · T_e)
        """
        T_e = T0 * self.T_ratio(mach_exit)
        return mach_exit * self.gas.speed_of_sound(T_e)

    def thrust_coefficient(self, P0: float, P_exit: float,
                            P_ambient: float,
                            expansion_ratio: float,
                            mach_exit: Optional[float] = None) -> float:
        """
        Thrust coefficient CF (dimensionless).

        CF = Γ(γ) √(2γ²/(γ-1) · [1-(Pe/P0)^((γ-1)/γ)]) + (Pe-Pa)/P0 · ε

        where ε = A_e / A* = expansion_ratio.

        Parameters
        ----------
        P0 : float
            Chamber total pressure, Pa.
        P_exit : float
            Nozzle exit static pressure, Pa.
        P_ambient : float
            Ambient pressure, Pa.
        expansion_ratio : float
            A_e / A*.
        mach_exit : float, optional
            Exit Mach number (computed from expansion_ratio if not supplied).
        """
        g = self.gamma
        gamma_func = self.gas.vandenkerckhove()

        # Velocity term
        Pe_P0 = P_exit / P0
        vel_term = math.sqrt(
            2.0 * g**2 / (g - 1.0) * (1.0 - Pe_P0 ** ((g - 1.0) / g))
        )
        CF = gamma_func * vel_term + (P_exit - P_ambient) / P0 * expansion_ratio
        return CF

    def specific_impulse(self, thrust_coeff: float, T0: float,
                          P0: Optional[float] = None,
                          g0: float = 9.80665) -> float:
        """
        Specific impulse Isp (s).

        Isp = CF · c* / g0

        where c* = √(R·T0) / Γ(γ)  (characteristic velocity, m/s).

        Parameters
        ----------
        thrust_coeff : float
            CF (dimensionless).
        T0 : float
            Chamber total temperature, K.
        P0 : float, optional
            Not used directly; retained for API symmetry.
        g0 : float
            Standard gravity, m/s² (default 9.80665).
        """
        c_star = self.characteristic_velocity(T0)
        return thrust_coeff * c_star / g0

    def characteristic_velocity(self, T0: float) -> float:
        """
        Characteristic velocity c* (m/s).

        c* = √(R·T0) / Γ(γ)

        This is a chamber efficiency metric independent of nozzle geometry.
        """
        gamma_func = self.gas.vandenkerckhove()
        return math.sqrt(self.gas.R * T0) / gamma_func

    def effective_exhaust_velocity(self, T0: float, mach_exit: float,
                                    P_exit: float, P_ambient: float,
                                    A_star: float, A_exit: float) -> float:
        """
        Effective exhaust velocity V_eff = F / ṁ  (m/s).

        V_eff = V_e + (P_e - P_a) · A_e / ṁ
        """
        T_e = T0 * self.T_ratio(mach_exit)
        V_e = mach_exit * self.gas.speed_of_sound(T_e)
        # Estimate mass flow from choked conditions
        mdot_est = self.mass_flow(A_star, T0, None)  # needs P0 — use shape only
        return V_e + (P_exit - P_ambient) * A_exit / mdot_est if mdot_est else V_e

    # --- Expansion to ambient -------------------------------------------------

    def nozzle_exit_pressure(self, T0: float, P0: float,
                              expansion_ratio: float) -> float:
        """Static pressure at nozzle exit given expansion ratio A_e/A*."""
        M_e = self.exit_mach(expansion_ratio)
        return P0 * self.P_ratio(M_e)

    def design_expansion_ratio(self, P0: float, P_ambient: float) -> float:
        """
        Compute the expansion ratio that gives P_exit = P_ambient
        (perfectly expanded nozzle) — iterative.
        """
        g = self.gamma
        Pe_P0 = P_ambient / P0
        # Exit Mach from isentropic pressure ratio
        M_e = math.sqrt((Pe_P0 ** (-(g - 1.0) / g) - 1.0) * 2.0 / (g - 1.0))
        return self.area_ratio(M_e)

    def __repr__(self) -> str:
        return f"IsentropicFlow(gas={self.gas!r})"


# ---------------------------------------------------------------------------
# Internal bisection fallback (no scipy)
# ---------------------------------------------------------------------------

def _bisect(f, bracket: tuple, tol: float, max_iter: int = 200) -> float:
    a, b = bracket
    fa, fb = f(a), f(b)
    if fa * fb > 0:
        raise ValueError("Root not bracketed.")
    for _ in range(max_iter):
        mid = 0.5 * (a + b)
        fm = f(mid)
        if abs(fm) < tol or (b - a) < tol:
            return mid
        if fa * fm < 0:
            b, fb = mid, fm
        else:
            a, fa = mid, fm
    return 0.5 * (a + b)
