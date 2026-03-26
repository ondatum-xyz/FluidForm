"""
Combustion thermochemistry for rocket propellants.

Frozen-equilibrium energy balance: given propellant pair, O/F ratio,
and chamber pressure, compute:
    - Adiabatic flame temperature T_c
    - Effective γ and molecular mass M_mol of combustion products
    - Characteristic velocity c*
    - Isp (vacuum and sea-level)
    - O/F sweep for performance optimisation

Propellant library: LOx, LH2, Ethanol, Methane, Kerosene, H2O2, MMH, N2O4

Optional NASA CEA backend (requires rocketcea package):
    from fluidform.Physics.combustion import CombustionCEA

Classes
-------
PropellantThermo     — frozen-equilibrium model (no external deps)
CombustionCEA        — high-fidelity wrapper around NASA CEA via rocketcea
"""

from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Optional

from .gas_models import SPECIES, CaloricallyPerfectGas, R_UNIVERSAL


# ---------------------------------------------------------------------------
# Propellant pair database (frozen-equilibrium approximations)
# ---------------------------------------------------------------------------

@dataclass
class PropellantPair:
    """
    Approximate thermochemical properties for a propellant combination
    at a reference O/F ratio.  Used as seed values for the energy balance.
    """
    name: str
    oxidiser: str        # SPECIES key
    fuel: str            # SPECIES key
    of_stoich: float     # Stoichiometric O/F by mass
    # Approximate products at stoichiometric O/F
    # Listed as {species_key: mole_fraction}
    products: dict       # e.g. {"H2O": 0.6, "CO2": 0.2, "CO": 0.1, "N2": 0.1}
    # Calibrated (CEA-matched) reference flame temperature and operating point.
    # T_c_ref is matched to published/CEA data at of_ref.  The model derives
    # an effective Cp from these and scales to other O/F ratios via energy balance.
    # This approach avoids the large over-estimate from naive LHV/Cp with constant γ
    # (real combustion at >2500 K has significant dissociation that absorbs energy).
    T_c_ref: float       # K  — calibrated T_c at of_ref (CEA / published)
    of_ref: float        # O/F ratio at which T_c_ref applies
    LHV_fuel: float      # J/kg_fuel — fuel lower heating value (for energy scaling)


PROPELLANT_PAIRS: dict[str, PropellantPair] = {
    "LOx_Ethanol": PropellantPair(
        name="LOx/Ethanol",
        oxidiser="LOx", fuel="Ethanol",
        of_stoich=2.09,
        products={"H2O": 0.55, "CO2": 0.20, "CO": 0.15, "N2": 0.10},
        T_c_ref=3300.0, of_ref=2.4,   # CEA: 3320 K at OF=2.4, Pc=30 bar
        LHV_fuel=26.8e6,
    ),
    "LOx_LH2": PropellantPair(
        name="LOx/LH2",
        oxidiser="LOx", fuel="LH2",
        of_stoich=8.0,
        products={"H2O": 0.90, "H2": 0.05, "N2": 0.05},
        T_c_ref=3560.0, of_ref=6.0,   # CEA: ~3560 K at OF=6
        LHV_fuel=120.0e6,
    ),
    "LOx_Methane": PropellantPair(
        name="LOx/Methane",
        oxidiser="LOx", fuel="Methane",
        of_stoich=4.0,
        products={"H2O": 0.50, "CO2": 0.25, "CO": 0.15, "N2": 0.10},
        T_c_ref=3530.0, of_ref=3.5,   # CEA: ~3530 K at OF=3.5
        LHV_fuel=50.0e6,
    ),
    "LOx_Kerosene": PropellantPair(
        name="LOx/Kerosene (RP-1)",
        oxidiser="LOx", fuel="Kerosene",
        of_stoich=3.4,
        products={"H2O": 0.42, "CO2": 0.30, "CO": 0.18, "N2": 0.10},
        T_c_ref=3670.0, of_ref=2.77,  # CEA: ~3670 K at OF=2.77
        LHV_fuel=43.2e6,
    ),
    "H2O2_Ethanol": PropellantPair(
        name="H2O2/Ethanol",
        oxidiser="H2O2", fuel="Ethanol",
        of_stoich=3.5,
        products={"H2O": 0.60, "CO2": 0.20, "CO": 0.10, "N2": 0.10},
        T_c_ref=2700.0, of_ref=5.0,   # ~2700 K at OF=5.0 (90% H2O2)
        LHV_fuel=26.8e6,
    ),
    "N2O4_MMH": PropellantPair(
        name="NTO/MMH (hypergolic)",
        oxidiser="N2O4", fuel="MMH",
        of_stoich=2.16,
        products={"H2O": 0.35, "CO2": 0.10, "CO": 0.05, "N2": 0.50},
        T_c_ref=3400.0, of_ref=1.65,  # CEA: ~3400 K at OF=1.65
        LHV_fuel=19.5e6,
    ),
    "N2O_Ethanol": PropellantPair(
        # Nitrous oxide + ethanol — popular hybrid/bipropellant for small engines.
        # N2O self-decomposes exothermically (82 kJ/mol), boosting T_c above
        # the pure combustion value.
        # Stoich: C2H6O + 3N2O → 2CO2 + 3H2O + 3N2  (OF = 3*44/46 = 2.87)
        name="N2O/Ethanol",
        oxidiser="N2O", fuel="Ethanol",
        of_stoich=2.87,
        products={"H2O": 0.42, "CO2": 0.18, "CO": 0.12, "N2": 0.28},
        T_c_ref=2935.0, of_ref=3.5,   # CEA: ~2935 K at OF=3.5, Pc=30 bar
        LHV_fuel=26.8e6,
    ),
}


# ---------------------------------------------------------------------------
# Frozen-equilibrium energy balance
# ---------------------------------------------------------------------------

class PropellantThermo:
    """
    Frozen-equilibrium combustion model.

    Computes adiabatic flame temperature and effective product gas
    properties using a simple energy balance:

        Q_released = Cp_products · T_c · ṁ_total

    where Q_released is approximated from the fuel lower heating value
    and an oxidiser correction term.

    This is a first-principles approximation; for high-fidelity results
    use the NASA CEA backend (CombustionCEA).

    Parameters
    ----------
    pair_key : str
        Key from PROPELLANT_PAIRS (e.g. "LOx_Ethanol").
    of_ratio : float
        Oxidiser-to-fuel mass ratio (O/F).
    P_chamber : float
        Chamber pressure, Pa (affects equilibrium composition in full CEA;
        not used in frozen equilibrium but stored for reference).

    Examples
    --------
    >>> thermo = PropellantThermo("LOx_Ethanol", of_ratio=2.4, P_chamber=3e6)
    >>> thermo.T_chamber()      # adiabatic flame temperature, K
    >>> thermo.c_star()         # characteristic velocity, m/s
    >>> thermo.isp_vacuum(expansion_ratio=60.0)
    """

    def __init__(self, pair_key: str,
                 of_ratio: float,
                 P_chamber: float = 3.0e6):
        if pair_key not in PROPELLANT_PAIRS:
            raise KeyError(f"Unknown propellant pair '{pair_key}'. "
                           f"Available: {list(PROPELLANT_PAIRS.keys())}")
        self.pair = PROPELLANT_PAIRS[pair_key]
        self.of_ratio = of_ratio
        self.P_chamber = P_chamber

        # Effective product gas properties from species data
        self._eff_gamma, self._eff_M_mol = self._effective_product_props()
        self._T_c = self._adiabatic_flame_temp()

    # --- Core thermochemistry ------------------------------------------------

    def _effective_product_props(self) -> tuple[float, float]:
        """
        Compute mole-fraction-weighted γ and M_mol for combustion products.
        """
        products = self.pair.products
        # Normalise mole fractions
        total = sum(products.values())
        fracs = {k: v / total for k, v in products.items()}

        M_mol_mix = sum(fracs[sp] * SPECIES[sp].M_mol for sp in fracs if sp in SPECIES)
        gamma_mix = sum(fracs[sp] * SPECIES[sp].gamma for sp in fracs if sp in SPECIES)
        return gamma_mix, M_mol_mix

    def _adiabatic_flame_temp(self) -> float:
        """
        Calibrated adiabatic flame temperature (K).

        Method
        ------
        Derives an effective Cp (including dissociation losses) from the
        CEA-calibrated reference point (T_c_ref, of_ref), then applies the
        same Cp to compute T_c at the target O/F via energy balance.

        This avoids the ~2× overestimate from naive LHV/Cp because real
        combustion gases above ~2500 K absorb significant energy through
        dissociation — an effect not captured by constant-γ ideal-gas Cp.
        """
        T_ref = 298.15

        # --- Derive effective Cp from the calibrated reference point ---
        of_ref = self.pair.of_ref
        f_fuel_ref = 1.0 / (1.0 + of_ref)
        # Combustion completeness at reference (fuel-limited below stoich)
        completeness_ref = min(1.0, of_ref / self.pair.of_stoich)
        Q_ref = f_fuel_ref * self.pair.LHV_fuel * completeness_ref
        Cp_eff = Q_ref / (self.pair.T_c_ref - T_ref)   # effective J/(kg·K)

        # --- Energy release at target O/F ---
        f_fuel = 1.0 / (1.0 + self.of_ratio)
        completeness = min(1.0, self.of_ratio / self.pair.of_stoich)
        Q_mix = f_fuel * self.pair.LHV_fuel * completeness

        T_c = T_ref + Q_mix / Cp_eff

        # Oxidiser-rich penalty: excess oxidiser raises mass denominator but
        # does not increase heat; the completeness=1 branch already captures
        # this via the 1/(1+OF) fuel fraction.  Apply a small additional
        # absorption correction for large excess (>50% above stoichiometric).
        phi = self.of_ratio / self.pair.of_stoich
        if phi > 1.5:
            T_c *= (1.0 - 0.08 * (phi - 1.5))

        return max(T_c, 500.0)

    def T_chamber(self) -> float:
        """Adiabatic flame (chamber) temperature, K."""
        return self._T_c

    def effective_gamma(self) -> float:
        """Effective ratio of specific heats γ for combustion products."""
        return self._eff_gamma

    def effective_M_mol(self) -> float:
        """Effective molar mass of combustion products, kg/mol."""
        return self._eff_M_mol

    def gas_model(self) -> CaloricallyPerfectGas:
        """Return a CaloricallyPerfectGas for the product mixture."""
        return CaloricallyPerfectGas(gamma=self._eff_gamma, M_mol=self._eff_M_mol)

    def c_star(self) -> float:
        """
        Characteristic velocity c*, m/s.

        c* = √(R_prod · T_c) / Γ(γ)
        """
        from .isentropic_flow import IsentropicFlow
        gas = self.gas_model()
        iso = IsentropicFlow(gas)
        return iso.characteristic_velocity(self._T_c)

    def thrust_coefficient(self, expansion_ratio: float,
                            P_exit: float,
                            P_ambient: float) -> float:
        """
        Thrust coefficient CF.  Requires expansion ratio and exit pressure.
        """
        from .isentropic_flow import IsentropicFlow
        gas = self.gas_model()
        iso = IsentropicFlow(gas)
        M_exit = iso.exit_mach(expansion_ratio)
        P_exit_iso = self.P_chamber * iso.P_ratio(M_exit)
        return iso.thrust_coefficient(self.P_chamber, P_exit_iso,
                                       P_ambient, expansion_ratio)

    def isp_vacuum(self, expansion_ratio: float,
                    g0: float = 9.80665) -> float:
        """
        Vacuum specific impulse Isp_vac (s).

        Isp_vac = CF_vac · c* / g0

        Parameters
        ----------
        expansion_ratio : float
            A_exit / A_throat.
        """
        from .isentropic_flow import IsentropicFlow
        gas = self.gas_model()
        iso = IsentropicFlow(gas)
        M_exit = iso.exit_mach(expansion_ratio)
        P_exit = self.P_chamber * iso.P_ratio(M_exit)
        CF_vac = iso.thrust_coefficient(self.P_chamber, P_exit, 0.0, expansion_ratio)
        return iso.specific_impulse(CF_vac, self._T_c, g0=g0)

    def isp_sea_level(self, expansion_ratio: float,
                       P_ambient: float = 101325.0,
                       g0: float = 9.80665) -> float:
        """
        Sea-level specific impulse Isp_sl (s).
        """
        from .isentropic_flow import IsentropicFlow
        gas = self.gas_model()
        iso = IsentropicFlow(gas)
        M_exit = iso.exit_mach(expansion_ratio)
        P_exit = self.P_chamber * iso.P_ratio(M_exit)
        CF_sl = iso.thrust_coefficient(self.P_chamber, P_exit, P_ambient, expansion_ratio)
        return iso.specific_impulse(CF_sl, self._T_c, g0=g0)

    # --- O/F sweep -----------------------------------------------------------

    def of_sweep(self, of_range: Optional[tuple] = None,
                  n_points: int = 30,
                  expansion_ratio: float = 60.0,
                  P_ambient: float = 0.0) -> list[dict]:
        """
        Sweep O/F ratio and compute performance at each point.

        Parameters
        ----------
        of_range : (of_min, of_max), optional
            O/F range to sweep. Defaults to (0.5·of_stoich, 2.0·of_stoich).
        n_points : int
            Number of evaluation points.
        expansion_ratio : float
            Nozzle expansion ratio A_e/A*.
        P_ambient : float
            Ambient pressure, Pa. 0 = vacuum.

        Returns
        -------
        list of dicts with keys: of, T_c, c_star, isp, gamma, M_mol.
        """
        if of_range is None:
            of_stoich = self.pair.of_stoich
            of_range = (0.5 * of_stoich, 2.0 * of_stoich)

        of_min, of_max = of_range
        results = []
        for i in range(n_points):
            of = of_min + (of_max - of_min) * i / (n_points - 1)
            thermo = PropellantThermo(
                list(PROPELLANT_PAIRS.keys())[
                    list(PROPELLANT_PAIRS.values()).index(self.pair)
                ],
                of_ratio=of, P_chamber=self.P_chamber
            )
            isp = (thermo.isp_vacuum(expansion_ratio) if P_ambient == 0.0
                   else thermo.isp_sea_level(expansion_ratio, P_ambient))
            results.append({
                "of": of,
                "T_c_K": thermo.T_chamber(),
                "c_star_m_s": thermo.c_star(),
                "isp_s": isp,
                "gamma": thermo.effective_gamma(),
                "M_mol_g_mol": thermo.effective_M_mol() * 1000.0,
            })
        return results

    def summary(self, expansion_ratio: float = 60.0,
                 P_ambient: float = 0.0) -> dict:
        """Return a design summary dict for the current O/F and chamber conditions."""
        return {
            "propellant_pair": self.pair.name,
            "of_ratio": self.of_ratio,
            "P_chamber_MPa": self.P_chamber / 1e6,
            "T_chamber_K": self._T_c,
            "gamma": self._eff_gamma,
            "M_mol_g_mol": self._eff_M_mol * 1000.0,
            "R_prod_J_kg_K": R_UNIVERSAL / self._eff_M_mol,
            "c_star_m_s": self.c_star(),
            "isp_vac_s": self.isp_vacuum(expansion_ratio),
            "isp_sl_s": self.isp_sea_level(expansion_ratio, P_ambient) if P_ambient > 0 else None,
        }

    def __repr__(self) -> str:
        return (f"PropellantThermo({self.pair.name}, O/F={self.of_ratio:.2f}, "
                f"Pc={self.P_chamber/1e6:.2f} MPa)")


# ---------------------------------------------------------------------------
# Optional NASA CEA backend
# ---------------------------------------------------------------------------

class CombustionCEA:
    """
    High-fidelity combustion wrapper using NASA CEA via the rocketcea package.

    Requires: pip install rocketcea

    If rocketcea is not installed, raises ImportError with install instructions.

    Parameters
    ----------
    oxidiser : str
        CEA propellant name (e.g. "LOX", "N2O4").
    fuel : str
        CEA propellant name (e.g. "C2H5OH", "CH4", "RP1").
    of_ratio : float
        Oxidiser-to-fuel mass ratio.
    P_chamber_bar : float
        Chamber pressure in bar (CEA convention).

    Examples
    --------
    >>> cea = CombustionCEA("LOX", "C2H5OH", of_ratio=2.4, P_chamber_bar=30.0)
    >>> print(cea.T_chamber())
    >>> print(cea.isp_vacuum(expansion_ratio=60.0))
    """

    def __init__(self, oxidiser: str, fuel: str,
                 of_ratio: float, P_chamber_bar: float):
        try:
            from rocketcea.cea_obj import CEA_Obj  # type: ignore
        except ImportError:
            raise ImportError(
                "rocketcea is not installed.  "
                "Install with: pip install rocketcea\n"
                "Fall back to PropellantThermo for frozen-equilibrium estimates."
            )
        self._cea = CEA_Obj(oxName=oxidiser, fuelName=fuel)
        self.of_ratio = of_ratio
        self.Pc_bar = P_chamber_bar

    def T_chamber(self) -> float:
        """Adiabatic flame temperature from CEA, K."""
        return self._cea.get_Tcomb(Pc=self.Pc_bar, MR=self.of_ratio)

    def isp_vacuum(self, expansion_ratio: float) -> float:
        """Vacuum Isp from CEA, s."""
        return self._cea.get_Isp(Pc=self.Pc_bar, MR=self.of_ratio,
                                   eps=expansion_ratio)

    def c_star(self) -> float:
        """Characteristic velocity from CEA, m/s."""
        return self._cea.get_Cstar(Pc=self.Pc_bar, MR=self.of_ratio) * 0.3048  # ft/s → m/s

    def gamma(self) -> float:
        """Gamma at throat from CEA."""
        return self._cea.get_Chamber_MolWt_gamma(Pc=self.Pc_bar, MR=self.of_ratio)[1]

    def of_sweep(self, of_range: tuple, n_points: int = 30,
                  expansion_ratio: float = 60.0) -> list[dict]:
        """O/F sweep using CEA for each point."""
        results = []
        of_min, of_max = of_range
        for i in range(n_points):
            of = of_min + (of_max - of_min) * i / (n_points - 1)
            self.of_ratio = of
            results.append({
                "of": of,
                "T_c_K": self.T_chamber(),
                "c_star_m_s": self.c_star(),
                "isp_s": self.isp_vacuum(expansion_ratio),
                "gamma": self.gamma(),
            })
        return results

    def __repr__(self) -> str:
        return f"CombustionCEA(O/F={self.of_ratio:.2f}, Pc={self.Pc_bar:.1f} bar)"
