"""
Chemical-equilibrium combustion and nozzle expansion, on Cantera.

Replaces the NASA CEA program (once reached through rocketcea) with the same
calculation done here: Gibbs-energy equilibrium of the combustion products at
the chamber (constant enthalpy and pressure), then an isentropic expansion
through the throat to a given area ratio, with the composition either
shifting with the flow (equilibrium) or held at the chamber's (frozen).

Cantera supplies the thermodynamics (the NASA 9-coefficient polynomials of
its ``nasa_gas.yaml``) and the equilibrium solver. What it does not have is
the propellants: they are cryogenic or liquid, and its database holds gas
species only. Their enthalpies are tabulated below (``REACTANTS``) and fix
the chamber's energy.

Requires Cantera: ``pip install cantera`` (or ``pip install fluidform[combustion]``).

Classes
-------
EquilibriumCombustion   — chamber state, c*, Isp, expansion, O/F sweep
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from typing import Optional

G0 = 9.80665  # m/s^2

# Combustion products modelled. The elements are C, H, N and O, which covers
# every propellant below. Solid carbon is not modelled: a mixture rich enough
# to precipitate soot (roughly O/F below the point where CO runs out of
# oxygen) is rejected rather than quietly solved without it.
_PRODUCTS = ("H2O", "CO2", "CO", "H2", "O2", "N2", "OH", "H", "O", "NO", "N",
             "NH3", "HO2", "H2O2", "CH4", "NO2", "N2O")
# Species the starting mixture is built from; any element-conserving mix
# will do, the solver moves it to equilibrium.
_SEED = ("CO2", "CO", "H2O", "H2", "O2", "N2", "CH4")
_ELEMENTS = ("C", "H", "N", "O")


# ---------------------------------------------------------------------------
# Propellant data
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Reactant:
    """A propellant as loaded into the chamber.

    ``components`` are (mass fraction, {element: atoms per formula unit},
    h in J/mol) for each substance in it; h is the absolute molar enthalpy at
    ``T`` including the heat of formation, as in CEA's propellant library,
    so liquids carry their (negative) heat of vaporisation already.
    """
    name: str
    components: tuple
    T: float          # K, the temperature h is given at
    note: str = ""


# Absolute enthalpies of the liquids at their storage temperatures, J/mol.
# Standard heats of formation from the NIST WebBook / CEA thermo.inp
# (liquid phase), moved to T with the liquid heat capacity where T is not
# 298.15 K. Each is good to a few hundred J/mol, which is well under 0.1 %
# of the energy a kilogram of propellant releases.
REACTANTS: dict[str, Reactant] = {
    "LOX": Reactant("Liquid oxygen", ((1.0, {"O": 2}, -12979.0),), 90.17,
                    "boiling point at 1 atm"),
    "LH2": Reactant("Liquid hydrogen", ((1.0, {"H": 2}, -9012.0),), 20.27,
                    "boiling point at 1 atm"),
    "CH4": Reactant("Liquid methane", ((1.0, {"C": 1, "H": 4}, -89233.0),), 111.66,
                    "boiling point at 1 atm"),
    "ETHANOL": Reactant("Ethanol", ((1.0, {"C": 2, "H": 6, "O": 1}, -277690.0),), 298.15),
    "RP1": Reactant("RP-1 kerosene", ((1.0, {"C": 1, "H": 1.9423}, -24717.0),), 298.15,
                    "CEA's surrogate formula CH1.9423, per mole of that formula"),
    "N2O4": Reactant("Nitrogen tetroxide", ((1.0, {"N": 2, "O": 4}, -19564.0),), 298.15),
    "MMH": Reactant("Monomethylhydrazine", ((1.0, {"C": 1, "H": 6, "N": 2}, 54200.0),), 298.15),
    "N2O": Reactant("Nitrous oxide", ((1.0, {"N": 2, "O": 1}, 75800.0),), 298.15,
                    "saturated liquid at 25 C: +82.05 kJ/mol as a gas less about 6.2 kJ/mol "
                    "latent heat, which is small and uncertain this near the critical point"),
    "H2O2": Reactant("Hydrogen peroxide, 90 wt%",
                     ((0.90, {"H": 2, "O": 2}, -187780.0), (0.10, {"H": 2, "O": 1}, -285830.0)),
                     298.15, "balance water"),
}

# Names accepted for a propellant: CEA's (as rocketcea took them), FluidForm's
# own (Physics.combustion.PROPELLANT_PAIRS), and the common ones. Compared
# upper-case with spaces, hyphens and underscores removed.
_ALIASES = {
    "LOX": "LOX", "LO2": "LOX", "O2": "LOX", "OXYGEN": "LOX",
    "LH2": "LH2", "H2": "LH2", "HYDROGEN": "LH2",
    "CH4": "CH4", "LCH4": "CH4", "METHANE": "CH4",
    "C2H5OH": "ETHANOL", "ETHANOL": "ETHANOL", "ETOH": "ETHANOL",
    "RP1": "RP1", "KEROSENE": "RP1",
    "N2O4": "N2O4", "NTO": "N2O4",
    "MMH": "MMH",
    "N2O": "N2O", "NITROUS": "N2O",
    "H2O2": "H2O2", "PEROXIDE": "H2O2",
}


def resolve_reactant(name: str) -> str:
    """The REACTANTS key for a propellant name; KeyError if unknown."""
    key = "".join(c for c in name.upper() if c not in " -_")
    try:
        return _ALIASES[key]
    except KeyError:
        raise KeyError(f"Unknown propellant '{name}'. Available: {sorted(REACTANTS)} "
                       f"(also CEA-style names such as 'C2H5OH', 'RP-1', 'LOX').") from None


# ---------------------------------------------------------------------------
# Cantera access
# ---------------------------------------------------------------------------

def _cantera():
    try:
        import cantera
    except ImportError:
        raise ImportError(
            "Cantera is not installed. Install with: pip install cantera "
            "(or pip install fluidform[combustion]).\n"
            "PropellantThermo needs no extra packages and gives calibrated "
            "frozen-equilibrium estimates."
        ) from None
    return cantera


@functools.lru_cache(maxsize=1)
def _product_species():
    ct = _cantera()
    found = {s.name: s for s in ct.Species.list_from_file("nasa_gas.yaml") if s.name in _PRODUCTS}
    missing = set(_PRODUCTS) - set(found)
    if missing:
        raise RuntimeError(f"Cantera's nasa_gas.yaml lacks species {sorted(missing)}")
    return tuple(found[n] for n in _PRODUCTS)


@functools.lru_cache(maxsize=None)
def _atomic_weight(element: str) -> float:
    return _cantera().Element(element).weight


def _formula_mass(atoms: dict) -> float:
    return sum(n * _atomic_weight(e) for e, n in atoms.items())


# ---------------------------------------------------------------------------
# The model
# ---------------------------------------------------------------------------

class EquilibriumCombustion:
    """
    Equilibrium combustion and nozzle performance for a propellant pair.

    Parameters
    ----------
    oxidiser, fuel : str
        Propellant names: "LOX", "N2O4", "N2O", "H2O2" (90 wt%) for the
        oxidiser; "ETHANOL" (or "C2H5OH"), "CH4", "LH2", "RP1" (or "RP-1"),
        "MMH" for the fuel. See ``REACTANTS``.
    of_ratio : float
        Oxidiser-to-fuel mass ratio.
    P_chamber_bar : float
        Chamber pressure, bar.

    Notes
    -----
    Chamber pressure is the stagnation pressure at the nozzle entrance (the
    infinite-area chamber of CEA's default), so ``c_star`` and ``isp_*``
    compare directly with CEA's. Nothing is cached across changes to
    ``of_ratio`` or ``P_chamber_bar``: set them and call again, which is
    what ``of_sweep`` does.

    Examples
    --------
    >>> m = EquilibriumCombustion("LOX", "ethanol", of_ratio=2.4, P_chamber_bar=30.0)
    >>> m.T_chamber(), m.c_star()
    >>> m.isp_vacuum(expansion_ratio=60.0)
    >>> m.isp_vacuum(60.0, frozen=True)     # composition frozen at the chamber's
    """

    def __init__(self, oxidiser: str, fuel: str, of_ratio: float, P_chamber_bar: float):
        self.oxidiser_key = resolve_reactant(oxidiser)
        self.fuel_key = resolve_reactant(fuel)
        self.of_ratio = of_ratio
        self.Pc_bar = P_chamber_bar
        self._gas = None
        self._chamber_key = None
        self._chamber = None

    @classmethod
    def from_pair(cls, pair_key: str, of_ratio: float, P_chamber: float = 3.0e6):
        """Build from a ``PROPELLANT_PAIRS`` key, with the chamber pressure in
        Pa as ``PropellantThermo`` takes it."""
        from .combustion import PROPELLANT_PAIRS
        if pair_key not in PROPELLANT_PAIRS:
            raise KeyError(f"Unknown propellant pair '{pair_key}'. Available: {list(PROPELLANT_PAIRS)}")
        pair = PROPELLANT_PAIRS[pair_key]
        return cls(pair.oxidiser, pair.fuel, of_ratio, P_chamber / 1e5)

    # --- Chamber ---------------------------------------------------------

    def _phase(self):
        if self._gas is None:
            self._gas = _cantera().Solution(thermo="ideal-gas", species=list(_product_species()))
        return self._gas

    def _reactant_balance(self):
        """Per kilogram of propellant: the moles of each element and the
        enthalpy, J/kg."""
        if self.of_ratio <= 0:
            raise ValueError(f"of_ratio must be positive, got {self.of_ratio}")
        elements = dict.fromkeys(_ELEMENTS, 0.0)
        h = 0.0
        for key, mass in ((self.oxidiser_key, self.of_ratio / (1.0 + self.of_ratio)),
                          (self.fuel_key, 1.0 / (1.0 + self.of_ratio))):
            for frac, atoms, h_mol in REACTANTS[key].components:
                moles = mass * frac * 1000.0 / _formula_mass(atoms)
                h += moles * h_mol
                for e, n in atoms.items():
                    elements[e] += moles * n
        return elements, h

    def _seed(self, elements: dict) -> dict:
        """Moles of ``_SEED`` species holding exactly these elements."""
        import numpy as np
        from scipy.optimize import nnls
        sp = {s.name: s for s in _product_species()}
        A = np.array([[sp[s].composition.get(e, 0.0) for s in _SEED] for e in _ELEMENTS])
        b = np.array([elements[e] for e in _ELEMENTS])
        x, resid = nnls(A, b)
        if resid > 1e-8 * max(1.0, float(np.abs(b).max())):
            raise ValueError(
                f"O/F {self.of_ratio:g} is too fuel-rich for {self.oxidiser_key}/{self.fuel_key}: "
                "the products would include solid carbon, which is not modelled.")
        return {s: float(v) for s, v in zip(_SEED, x) if v > 0.0}

    def _solve_chamber(self):
        key = (self.oxidiser_key, self.fuel_key, self.of_ratio, self.Pc_bar)
        if key == self._chamber_key:
            return self._chamber
        gas = self._phase()
        P = self.Pc_bar * 1e5
        elements, h_total = self._reactant_balance()
        seed = self._seed(elements)
        gas.TPX = 300.0, P, seed
        mass = gas.mean_molecular_weight * sum(seed.values()) / 1000.0  # kg, = 1 up to atomic weights
        h_target = h_total / mass

        def h_equilibrium(T):
            # Equilibrium at fixed T and P from the same starting mixture each time, so
            # the answer depends on T alone. Its enthalpy rises with T: a bracketed
            # root-find always has an answer, where Cantera's HP setter, started from
            # this seed, can need a temperature below zero for cold liquid propellants.
            gas.TPX = T, P, seed
            gas.equilibrate("TP")
            return gas.enthalpy_mass - h_target

        T_lo, T_hi = 300.0, 5500.0  # NASA polynomials are good to 6000 K
        try:
            if h_equilibrium(T_lo) > 0.0 or h_equilibrium(T_hi) < 0.0:
                raise ValueError("the propellants' energy puts the flame outside "
                                 f"{T_lo:g}-{T_hi:g} K")
            from scipy.optimize import brentq
            h_equilibrium(brentq(h_equilibrium, T_lo, T_hi, xtol=1e-4))  # leave the gas at the root
        except Exception as exc:  # Cantera raises its own CanteraError
            raise RuntimeError(f"Equilibrium failed for {self.oxidiser_key}/{self.fuel_key} "
                               f"at O/F {self.of_ratio:g}, {self.Pc_bar:g} bar: {exc}") from exc
        self._chamber = dict(state=gas.state.copy(), h0=gas.enthalpy_mass, s0=gas.entropy_mass,
                             P=P, T=gas.T, mw=gas.mean_molecular_weight,
                             gamma=gas.cp_mass / gas.cv_mass,
                             X={n: float(x) for n, x in zip(gas.species_names, gas.X) if x > 1e-4})
        self._chamber_key = key
        return self._chamber

    def T_chamber(self) -> float:
        """Adiabatic flame temperature, K."""
        return self._solve_chamber()["T"]

    def molecular_weight(self) -> float:
        """Mean molar mass of the chamber products, g/mol."""
        return self._solve_chamber()["mw"]

    def gamma(self) -> float:
        """cp/cv of the chamber products at their equilibrium composition
        (composition held fixed: the frozen ratio of specific heats)."""
        return self._solve_chamber()["gamma"]

    def composition(self) -> dict:
        """Mole fractions of the chamber products above 0.01 %."""
        return dict(self._solve_chamber()["X"])

    # --- Expansion -------------------------------------------------------

    def _at(self, P: float, frozen: bool):
        """Isentropic state at pressure P: (density, velocity, T, h)."""
        c = self._solve_chamber()
        gas = self._gas
        gas.state = c["state"]
        gas.SP = c["s0"], P
        if not frozen:
            gas.equilibrate("SP")
        u2 = 2.0 * (c["h0"] - gas.enthalpy_mass)
        return gas.density, math.sqrt(max(u2, 0.0)), gas.T, gas.enthalpy_mass

    def _flux(self, P: float, frozen: bool) -> float:
        rho, u, _, _ = self._at(P, frozen)
        return rho * u

    def expand(self, expansion_ratio: float, P_ambient: float = 0.0, frozen: bool = False) -> dict:
        """
        Expand the chamber gas isentropically to an area ratio.

        Parameters
        ----------
        expansion_ratio : float
            Exit-to-throat area ratio, greater than 1.
        P_ambient : float
            Ambient pressure, Pa (0 for vacuum).
        frozen : bool
            Hold the chamber composition fixed through the nozzle instead of
            letting it re-equilibrate. Always gives the lower Isp.

        Returns
        -------
        dict with c_star_m_s, isp_s, cf, T_throat_K, P_throat_Pa, u_throat_m_s,
        a_throat_m_s (the frozen speed of sound there), T_exit_K, P_exit_Pa,
        u_exit_m_s.
        """
        if expansion_ratio <= 1.0:
            raise ValueError(f"expansion_ratio must be greater than 1, got {expansion_ratio}")
        from scipy.optimize import brentq, minimize_scalar
        c = self._solve_chamber()
        Pc = c["P"]

        # Throat: the pressure where mass flux per area is greatest.
        res = minimize_scalar(lambda lp: -self._flux(math.exp(lp), frozen),
                              bounds=(math.log(0.30 * Pc), math.log(0.95 * Pc)),
                              method="bounded", options={"xatol": 1e-7})
        P_t = math.exp(res.x)
        rho_t, u_t, T_t, _ = self._at(P_t, frozen)
        a_t = self._gas.sound_speed
        G_t = rho_t * u_t

        # Exit: the supersonic pressure where flux has fallen to G_t / eps.
        def miss(lp):
            return G_t / self._flux(math.exp(lp), frozen) - expansion_ratio
        lo = math.log(P_t)
        hi = lo
        for _ in range(30):                      # step down until past the target
            hi -= 1.0
            if miss(hi) > 0:
                break
        else:
            raise RuntimeError(f"No exit pressure found for area ratio {expansion_ratio:g}")
        P_e = math.exp(brentq(miss, hi, lo, xtol=1e-9))
        _, u_e, T_e, _ = self._at(P_e, frozen)

        c_star = Pc / G_t
        thrust_per_mdot = u_e + (P_e - P_ambient) * expansion_ratio / G_t
        return dict(c_star_m_s=c_star, isp_s=thrust_per_mdot / G0, cf=thrust_per_mdot / c_star,
                    T_throat_K=T_t, P_throat_Pa=P_t, u_throat_m_s=u_t, a_throat_m_s=a_t,
                    T_exit_K=T_e, P_exit_Pa=P_e, u_exit_m_s=u_e)

    def c_star(self, frozen: bool = False) -> float:
        """Characteristic velocity c*, m/s."""
        return self.expand(2.0, frozen=frozen)["c_star_m_s"]

    def isp_vacuum(self, expansion_ratio: float, frozen: bool = False) -> float:
        """Vacuum specific impulse, s."""
        return self.expand(expansion_ratio, 0.0, frozen)["isp_s"]

    def isp_sea_level(self, expansion_ratio: float, P_ambient: float = 101325.0,
                      frozen: bool = False) -> float:
        """Specific impulse at the ambient pressure (Pa), s."""
        return self.expand(expansion_ratio, P_ambient, frozen)["isp_s"]

    def of_sweep(self, of_range: Optional[tuple] = None, n_points: int = 30,
                 expansion_ratio: float = 60.0, frozen: bool = False) -> list[dict]:
        """
        Performance across a range of O/F ratios; leaves ``of_ratio`` as it was.

        Returns a list of dicts with keys of, T_c_K, c_star_m_s, isp_s,
        gamma, M_mol_g_mol (the keys ``PropellantThermo.of_sweep`` uses).
        ``of_range`` is required.
        """
        if of_range is None:
            raise ValueError("of_range=(of_min, of_max) is required")
        of_min, of_max = of_range
        keep = self.of_ratio
        results = []
        try:
            for i in range(n_points):
                self.of_ratio = of_min + (of_max - of_min) * i / max(n_points - 1, 1)
                out = self.expand(expansion_ratio, 0.0, frozen)
                results.append({
                    "of": self.of_ratio,
                    "T_c_K": self.T_chamber(),
                    "c_star_m_s": out["c_star_m_s"],
                    "isp_s": out["isp_s"],
                    "gamma": self.gamma(),
                    "M_mol_g_mol": self.molecular_weight(),
                })
        finally:
            self.of_ratio = keep
        return results

    def __repr__(self) -> str:
        return (f"EquilibriumCombustion({self.oxidiser_key}/{self.fuel_key}, "
                f"O/F={self.of_ratio:.2f}, Pc={self.Pc_bar:.1f} bar)")
