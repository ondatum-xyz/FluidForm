"""
Multi-variable optimization for regeneratively-cooled rocket engine design.

The optimizer wraps the full physics chain (combustion → isentropic sizing →
Bartz heat transfer → Dittus-Boelter cooling → Darcy-Weisbach ΔP) and exposes
it to scipy optimization routines.

Quick start
-----------
>>> from fluidform.Physics.optimization import EngineOptimizer, VARIABLES
>>> opt = EngineOptimizer(
...     thrust=1000.0,
...     propellant_key="N2O_Ethanol",
...     wall_material_key="CuCrZr",
...     coolant_props=ETHANOL_COOLANT,
... )
>>> result = opt.optimize()
>>> opt.print_result(result)
>>> pareto = opt.pareto_front("thermal_safety", "neg_isp", n_grid=15)

Design variables
----------------
    n_channels        int   [8, 64]      number of cooling channels
    channel_width_mm  float [0.5, 6.0]   channel width (arc direction), mm
    channel_height_mm float [0.5, 10.0]  channel depth (radial), mm
    wall_thick_mm     float [0.3, 3.0]   hot-wall thickness (inner), mm
    of_ratio          float [pair-dep.]  O/F mass ratio
    P_chamber_MPa     float [1.0, 6.0]   chamber pressure, MPa

Objectives (all expressed as minimisation targets)
---------------------------------------------------
    thermal_safety    T_wall_peak / T_max_material  → must be < 1.0
    dP_ratio          ΔP_cooling / P_chamber        → want < 0.2
    neg_isp           −Isp / Isp_ref                → minimise negative Isp
    wall_mass_kg      total inner-wall mass, kg      → minimise mass
"""

from __future__ import annotations
import math
from dataclasses import dataclass, field
from typing import Optional, Callable

try:
    import numpy as np
    from scipy.optimize import minimize, differential_evolution
    _SCIPY = True
except ImportError:
    _SCIPY = False


from .combustion import PropellantThermo
from .nozzle_design import NozzleDesign
from .heat_transfer import BartzCorrelation, CoolingChannel, WallConductionStack, \
    AxialHeatProfile, WALL_MATERIALS
from .pipe_hydraulics import friction_factor


# ---------------------------------------------------------------------------
# Coolant fluid properties dataclass
# ---------------------------------------------------------------------------

@dataclass
class CoolantProps:
    """Bulk thermophysical properties for the cooling fluid."""
    name: str
    rho: float    # Density, kg/m³
    mu: float     # Dynamic viscosity, Pa·s
    Pr: float     # Prandtl number
    k: float      # Thermal conductivity, W/(m·K)
    T_inlet: float  # Coolant inlet temperature, K


# Common pre-defined coolant fluids
ETHANOL_COOLANT = CoolantProps(
    # Ethanol assumed subcooled liquid at ~250 K (slightly above cryo for ethanol bp=-114 °C)
    # Typical for a fuel-cooled engine drawing from a cold propellant tank.
    name="Ethanol (cryogenic, 250 K)",
    rho=800.0, mu=4.0e-4, Pr=6.0, k=0.17, T_inlet=250.0,
)

ETHANOL_AMBIENT_COOLANT = CoolantProps(
    # Ethanol at ambient temperature — warm test-stand or near-stoichiometric engines.
    name="Ethanol (ambient, 293 K)",
    rho=789.0, mu=1.1e-3, Pr=16.0, k=0.167, T_inlet=293.0,
)

N2O_COOLANT = CoolantProps(
    # N2O liquid, self-pressurising tank at 20 °C.
    # Vapour pressure ≈ 50 bar at 20 °C → works as oxidiser-cooled circuit
    # without a pump for moderate Pc.
    # Caution: N2O decomposes above ~650 °C — keep wall T < 900 K.
    # Properties at 20 °C (293 K): rho≈770, mu≈1.5e-4, k≈0.088, Pr≈2.8
    name="N2O (liquid, 293 K)",
    rho=770.0, mu=1.5e-4, Pr=2.8, k=0.088, T_inlet=293.0,
)

N2O_COLD_COOLANT = CoolantProps(
    # N2O liquid at -40 °C (233 K) — cold soak or pre-cooled feed.
    # Higher density and viscosity improve Re but raise feed complexity.
    # Properties at 233 K: rho≈1060, mu≈2.8e-4, k≈0.115, Pr≈4.8
    name="N2O (cold, 233 K)",
    rho=1060.0, mu=2.8e-4, Pr=4.8, k=0.115, T_inlet=233.0,
)

WATER_COOLANT = CoolantProps(
    name="Water (ambient)",
    rho=998.0, mu=1.0e-3, Pr=6.9, k=0.60, T_inlet=293.0,
)


# ---------------------------------------------------------------------------
# Design point result
# ---------------------------------------------------------------------------

@dataclass
class DesignPoint:
    """
    Complete evaluation result for one set of design variables.

    All physical quantities are in SI unless the attribute name indicates
    a different unit (e.g. *_mm, *_MPa, *_kPa, *_s).
    """
    # --- Inputs (design variables) ---
    n_channels: int = 16
    channel_width_mm: float = 3.0
    channel_height_mm: float = 4.0
    wall_thick_mm: float = 1.5
    of_ratio: float = 3.5
    P_chamber_MPa: float = 3.0

    # --- Thermodynamic outputs ---
    T_c_K: float = 0.0
    gamma: float = 0.0
    M_mol_g_mol: float = 0.0
    c_star_m_s: float = 0.0

    # --- Nozzle sizing ---
    r_throat_mm: float = 0.0
    r_exit_mm: float = 0.0
    mass_flow_kg_s: float = 0.0
    CF: float = 0.0
    Isp_s: float = 0.0

    # --- Thermal ---
    q_peak_MW_m2: float = 0.0
    T_wall_peak_K: float = 0.0
    h_coolant_W_m2K: float = 0.0
    Re_channel: float = 0.0

    # --- Hydraulic ---
    dP_cooling_kPa: float = 0.0
    channel_length_m: float = 0.0

    # --- Wall mass ---
    wall_mass_kg: float = 0.0

    # --- Configuration (for comparison reports) ---
    coolant_species: str = "fuel"
    film_eta: float = 0.0
    coolant_name: str = ""

    # --- Objective values (minimisation) ---
    thermal_safety: float = 9.9   # T_wall_peak / T_max  [want < 1]
    dP_ratio: float = 9.9         # ΔP / Pc              [want < 0.2]
    neg_isp: float = 0.0          # -Isp / Isp_ref
    wall_mass_obj: float = 9.9    # wall_mass / ref_mass

    # --- Feasibility ---
    feasible: bool = False
    violation: float = 9.9        # sum of active constraint violations


# ---------------------------------------------------------------------------
# Default variable bounds
# ---------------------------------------------------------------------------

@dataclass
class VariableBounds:
    lo: float
    hi: float
    is_integer: bool = False


_DEFAULT_BOUNDS = {
    "n_channels":        VariableBounds(8,    64,   is_integer=True),
    "channel_width_mm":  VariableBounds(0.5,  6.0),
    "channel_height_mm": VariableBounds(0.5,  10.0),
    "wall_thick_mm":     VariableBounds(0.3,  3.0),
    "of_ratio":          VariableBounds(2.0,  6.0),
    "P_chamber_MPa":     VariableBounds(1.0,  6.0),
}


# ---------------------------------------------------------------------------
# Engine optimizer
# ---------------------------------------------------------------------------

class EngineOptimizer:
    """
    Multi-variable optimizer for regeneratively-cooled engine design.

    Parameters
    ----------
    thrust : float
        Required vacuum thrust, N.
    propellant_key : str
        Key from PROPELLANT_PAIRS (e.g. "N2O_Ethanol").
    wall_material_key : str
        Key from WALL_MATERIALS (e.g. "CuCrZr", "Al6061_T6").
    coolant_props : CoolantProps
        Bulk coolant fluid properties.
    expansion_ratio : float
        Nozzle expansion ratio A_e / A*. Default 40.
    fixed_vars : dict, optional
        Variables to hold constant (not optimised). E.g. {"P_chamber_MPa": 3.0}.
    bounds : dict, optional
        Override default variable bounds.
    gas_mu : float
        Hot-gas dynamic viscosity (Pa·s). Default 8e-5.
    gas_Pr : float
        Hot-gas Prandtl number. Default 0.55.
    isp_ref : float
        Reference Isp for normalisation in the neg_isp objective. Auto-computed
        from a baseline design if not provided.

    Examples
    --------
    >>> opt = EngineOptimizer(thrust=1000, propellant_key="N2O_Ethanol",
    ...                       wall_material_key="CuCrZr",
    ...                       coolant_props=ETHANOL_COOLANT)
    >>> result = opt.optimize()
    >>> opt.print_result(result)
    """

    def __init__(self,
                 thrust: float,
                 propellant_key: str,
                 wall_material_key: str,
                 coolant_props: CoolantProps,
                 expansion_ratio: float = 40.0,
                 fixed_vars: Optional[dict] = None,
                 bounds: Optional[dict] = None,
                 gas_mu: float = 8.0e-5,
                 gas_Pr: float = 0.55,
                 film_cooling_fraction: float = 0.0,
                 coolant_species: str = "fuel",
                 isp_ref: Optional[float] = None):
        """
        Parameters
        ----------
        film_cooling_fraction : float
            Fraction of the *coolant species* mass flow injected as film
            coolant along the chamber walls.  Reduces effective T_aw as
            T_aw_eff = (1−η_f)·T_aw + η_f·T_coolant.
            0 = pure regenerative, 0.15 = 15% film, 1.0 = pure film (no regen).
        coolant_species : str
            Which propellant is routed through the cooling channels.
            "fuel"     — fuel mass flow (ṁ/(1+O/F)).
                         Lower flow rate but typically better thermal properties
                         (e.g. cryogenic ethanol: k=0.17 W/m·K).
            "oxidiser" — oxidiser mass flow (ṁ·O/F/(1+O/F)).
                         Higher flow rate at O/F=3.5 (3.5× more than fuel).
                         For N2O: lower k (0.088 W/m·K) but higher Re.
                         Caution: hot N2O above ~650 °C can decompose.
        """
        self.thrust = thrust
        self.propellant_key = propellant_key
        self.material = WALL_MATERIALS[wall_material_key]
        self.coolant = coolant_props
        self.film_eta = max(0.0, min(film_cooling_fraction, 1.0))
        self.coolant_species = coolant_species
        self.epsilon = expansion_ratio
        self.fixed = fixed_vars or {}
        self.gas_mu = gas_mu
        self.gas_Pr = gas_Pr

        # Build active variable bounds (accept VariableBounds or plain dicts)
        self._bounds = dict(_DEFAULT_BOUNDS)
        if bounds:
            normalised = {}
            for k, v in bounds.items():
                if isinstance(v, VariableBounds):
                    normalised[k] = v
                elif isinstance(v, dict):
                    normalised[k] = VariableBounds(**v)
                else:
                    normalised[k] = v
            self._bounds.update(normalised)

        # Narrow O/F range to propellant pair limits
        from .combustion import PROPELLANT_PAIRS
        pair = PROPELLANT_PAIRS[propellant_key]
        of_lo = max(0.5 * pair.of_stoich, self._bounds["of_ratio"].lo)
        of_hi = min(2.5 * pair.of_stoich, self._bounds["of_ratio"].hi)
        self._bounds["of_ratio"] = VariableBounds(of_lo, of_hi)

        # Active (non-fixed) variable names in a stable order
        self._active = [k for k in _DEFAULT_BOUNDS if k not in self.fixed]

        # Normalised reference Isp (for neg_isp objective)
        self._isp_ref = isp_ref or self._estimate_isp_ref()

    # --- Variable packing / unpacking ----------------------------------------

    def _pack(self, variables: dict) -> list[float]:
        """Dict → normalised [0,1] vector for the optimiser."""
        x = []
        for k in self._active:
            b = self._bounds[k]
            v = variables.get(k, (b.lo + b.hi) / 2.0)
            x.append((v - b.lo) / (b.hi - b.lo))
        return x

    def _unpack(self, x: list[float]) -> dict:
        """Normalised [0,1] vector → design variable dict."""
        variables = dict(self.fixed)
        for i, k in enumerate(self._active):
            b = self._bounds[k]
            v = b.lo + float(x[i]) * (b.hi - b.lo)
            if b.is_integer:
                v = round(v)
            variables[k] = v
        return variables

    def _default_variables(self) -> dict:
        """Mid-range starting point."""
        v = dict(self.fixed)
        for k in self._active:
            b = self._bounds[k]
            mid = (b.lo + b.hi) / 2.0
            v[k] = round(mid) if b.is_integer else mid
        return v

    # --- Physics evaluation --------------------------------------------------

    def evaluate(self, variables: dict) -> DesignPoint:
        """
        Run the full physics chain for a given set of design variables.

        Returns a DesignPoint with all intermediate and objective values.
        """
        dp = DesignPoint(
            n_channels=int(round(variables.get("n_channels", 16))),
            channel_width_mm=variables.get("channel_width_mm", 3.0),
            channel_height_mm=variables.get("channel_height_mm", 4.0),
            wall_thick_mm=variables.get("wall_thick_mm", 1.5),
            of_ratio=variables.get("of_ratio", 3.5),
            P_chamber_MPa=variables.get("P_chamber_MPa", 3.0),
        )

        P_c = dp.P_chamber_MPa * 1e6

        # 1. Combustion
        try:
            thermo = PropellantThermo(self.propellant_key, dp.of_ratio, P_c)
        except Exception:
            return dp   # infeasible

        T_c = thermo.T_chamber()
        gas = thermo.gas_model()
        dp.T_c_K = T_c
        dp.gamma = gas.gamma
        dp.M_mol_g_mol = gas.M_mol * 1000.0
        dp.c_star_m_s = thermo.c_star()

        # 2. Nozzle sizing
        try:
            nd = NozzleDesign(
                gas=gas, T_chamber=T_c, P_chamber=P_c,
                thrust=self.thrust, expansion_ratio=self.epsilon,
                nozzle_type="rao", n_points=80,
            )
        except Exception:
            return dp

        dp.r_throat_mm = nd.r_throat * 1000.0
        dp.r_exit_mm   = nd.r_exit   * 1000.0
        dp.mass_flow_kg_s = nd.mass_flow
        dp.CF  = nd.CF
        dp.Isp_s = nd.Isp

        # 3. Cooling channel geometry
        cw = dp.channel_width_mm * 1e-3
        ch = dp.channel_height_mm * 1e-3
        t_wall = dp.wall_thick_mm * 1e-3
        n_ch = dp.n_channels

        A_c = cw * ch
        perim = 2.0 * (cw + ch)
        D_h = 4.0 * A_c / perim

        # Channel length = convergent length + cylindrical chamber length
        profile = nd.full_profile()
        z_inlet = profile[0][1]   # most-negative z (chamber inlet)
        dp.channel_length_m = max(0.05, abs(z_inlet) * 1.5)   # approx. chamber + convergent

        # Coolant mass flow (fuel or oxidiser circuit)
        if self.coolant_species == "oxidiser":
            mdot_coolant_total = nd.mass_flow * dp.of_ratio / (1.0 + dp.of_ratio)
        else:  # "fuel"
            mdot_coolant_total = nd.mass_flow / (1.0 + dp.of_ratio)
        # Film fraction is diverted from the regen circuit (reduces channel flow)
        mdot_regen = mdot_coolant_total * (1.0 - self.film_eta)
        G = mdot_regen / (n_ch * A_c)   # mass flux per channel, kg/(m²·s)
        Re = G * D_h / self.coolant.mu
        dp.Re_channel = Re

        Nu = 0.023 * max(Re, 1.0) ** 0.8 * self.coolant.Pr ** 0.4
        h_c = Nu * self.coolant.k / D_h
        dp.h_coolant_W_m2K = h_c

        # 4. Bartz heat transfer
        bartz = BartzCorrelation(
            gas_gamma=gas.gamma,
            mu_gas=self.gas_mu,
            Pr_gas=self.gas_Pr,
            Cp_gas=gas.Cp,
            c_star=dp.c_star_m_s,
            P0=P_c,
            r_c=0.382 * nd.r_throat,
            r_throat=nd.r_throat,
        )
        wall_stack = WallConductionStack()
        wall_stack.add_layer("inner", t_wall, self.material.k)

        # Film cooling reduces effective T_aw towards coolant temperature
        # Model: T_aw_eff = (1 - η_f)·T_aw + η_f·T_coolant
        # Implemented by scaling coolant inlet temperature upward such that
        # the axial integrator sees the correct driving temperature difference.
        # T_aw_eff acts as if the gas boundary condition is cooler.
        # We pass a modified Bartz with an effective T_aw scaling if eta > 0.
        film_coolant_T = self.coolant.T_inlet
        if self.film_eta > 0:
            # Raise the "apparent" coolant temperature to reduce T_wall driving force
            # This is equivalent to reducing the effective T_aw by (1-eta)
            film_coolant_T = self.coolant.T_inlet  # real coolant side unchanged
            # Instead: pass an effective Bartz wrapper by monkey-patching T_aw
            # Store film_eta for the axial profile to apply
            _film_eta = self.film_eta
            _T_cool = self.coolant.T_inlet

            # Wrap bartz.adiabatic_wall_temperature to apply film reduction
            _orig_taw = bartz.adiabatic_wall_temperature
            def _film_taw(T0, M, rf=None):
                T_aw_orig = _orig_taw(T0, M, rf)
                return (1.0 - _film_eta) * T_aw_orig + _film_eta * _T_cool
            bartz.adiabatic_wall_temperature = _film_taw

        axial = AxialHeatProfile(bartz, wall_stack, h_c, film_coolant_T)
        stations = nd.full_profile_with_mach()
        q_profile, T_wall_profile = axial.compute(stations, T_c)

        dp.q_peak_MW_m2 = max(q_profile) / 1e6
        dp.T_wall_peak_K = max(T_wall_profile)

        # 5. Coolant pressure drop (Darcy-Weisbach through channel)
        f_fric = friction_factor(Re, roughness=1e-6, D=D_h)
        V_c = G / self.coolant.rho
        dP = f_fric * (dp.channel_length_m / D_h) * 0.5 * self.coolant.rho * V_c ** 2
        dp.dP_cooling_kPa = dP / 1000.0

        # 6. Wall mass estimate (inner cylindrical shell)
        r_inner = nd.r_chamber
        area_wall = 2.0 * math.pi * r_inner * dp.channel_length_m
        dp.wall_mass_kg = area_wall * t_wall * self.material.rho

        # 7. Objectives (all normalised for minimisation)
        dp.thermal_safety = dp.T_wall_peak_K / self.material.T_max
        dp.dP_ratio       = dP / P_c
        dp.neg_isp        = -dp.Isp_s / self._isp_ref
        dp.wall_mass_obj  = dp.wall_mass_kg / 1.0   # kg direct

        # 8. Feasibility
        violations = []
        if dp.thermal_safety >= 1.0:
            violations.append(dp.thermal_safety - 1.0)
        if dp.dP_ratio > 0.25:
            violations.append(dp.dP_ratio - 0.25)
        if Re < 2300:
            violations.append((2300.0 - Re) / 2300.0)
        if dp.r_throat_mm < 2.0:
            violations.append((2.0 - dp.r_throat_mm) / 2.0)

        dp.violation = sum(violations)
        dp.feasible = len(violations) == 0

        # Stamp configuration for comparison reports
        dp.coolant_species = self.coolant_species
        dp.film_eta = self.film_eta
        dp.coolant_name = self.coolant.name

        return dp

    # --- Objective scalar (for single-objective optimisation) ----------------

    def _scalar_objective(self, x: list[float],
                           weights: dict) -> float:
        """
        Penalty-function scalar for scipy.

        weights : dict mapping objective name → weight.
            E.g. {"thermal_safety": 2.0, "dP_ratio": 0.5, "neg_isp": 1.0}
        """
        variables = self._unpack(x)
        dp = self.evaluate(variables)

        obj = sum(weights.get(k, 0.0) * getattr(dp, k)
                  for k in ("thermal_safety", "dP_ratio", "neg_isp", "wall_mass_obj"))

        # Large penalty for infeasibility
        obj += 100.0 * dp.violation

        return obj

    # --- Optimisation methods ------------------------------------------------

    def optimize(self,
                 weights: Optional[dict] = None,
                 method: str = "differential_evolution",
                 n_restarts: int = 5,
                 popsize: int = 20,
                 maxiter: int = 300,
                 seed: int = 42) -> DesignPoint:
        """
        Single-objective optimisation with weighted objectives.

        Parameters
        ----------
        weights : dict, optional
            Objective weights. Defaults to focus on thermal safety and Isp.
            Keys: "thermal_safety", "dP_ratio", "neg_isp", "wall_mass_obj".
        method : str
            "differential_evolution" (global, recommended) or
            "nelder_mead" (local, fast) or
            "slsqp" (gradient-based, fastest).
        n_restarts : int
            Number of random restarts for local methods.
        popsize : int
            Population size for differential_evolution.
        maxiter : int
            Maximum iterations.
        seed : int
            Random seed for reproducibility.

        Returns
        -------
        DesignPoint
            Best feasible design point found.
        """
        if not _SCIPY:
            raise ImportError("scipy is required for optimisation: pip install scipy")

        if weights is None:
            weights = {
                "thermal_safety": 3.0,   # strong priority on not melting
                "dP_ratio": 0.5,
                "neg_isp": 1.0,
                "wall_mass_obj": 0.0,
            }

        n = len(self._active)
        bounds_01 = [(0.0, 1.0)] * n
        f = lambda x: self._scalar_objective(x, weights)

        best_result = None
        best_val = float("inf")

        if method == "differential_evolution":
            res = differential_evolution(
                f, bounds_01, seed=seed,
                popsize=popsize, maxiter=maxiter,
                tol=1e-4, polish=True,
            )
            variables = self._unpack(res.x)
            dp = self.evaluate(variables)
            return dp

        # Local methods with restarts
        import random
        rng = random.Random(seed)
        for _ in range(n_restarts):
            x0 = [rng.uniform(0.0, 1.0) for _ in range(n)]
            if method == "slsqp":
                res = minimize(f, x0, method="SLSQP",
                               bounds=bounds_01,
                               options={"maxiter": maxiter, "ftol": 1e-6})
            else:  # nelder_mead
                res = minimize(f, x0, method="Nelder-Mead",
                               options={"maxiter": maxiter * 100, "xatol": 1e-5})
            if res.fun < best_val:
                best_val = res.fun
                best_result = res

        variables = self._unpack(best_result.x)
        return self.evaluate(variables)

    # --- Sensitivity analysis ------------------------------------------------

    def sensitivity(self, variable: str,
                    n_points: int = 25,
                    base_vars: Optional[dict] = None) -> list[DesignPoint]:
        """
        Sweep one variable across its full range, holding others fixed.

        Parameters
        ----------
        variable : str
            Variable name to sweep.
        n_points : int
            Number of evaluation points.
        base_vars : dict, optional
            Base design; defaults to mid-range if not provided.

        Returns
        -------
        list of DesignPoint, ordered from lo to hi.
        """
        base = base_vars or self._default_variables()
        b = self._bounds[variable]
        results = []
        for i in range(n_points):
            t = i / (n_points - 1)
            v = b.lo + t * (b.hi - b.lo)
            if b.is_integer:
                v = round(v)
            vars_i = dict(base)
            vars_i[variable] = v
            results.append(self.evaluate(vars_i))
        return results

    # --- Pareto front --------------------------------------------------------

    def pareto_front(self,
                     obj_x: str = "thermal_safety",
                     obj_y: str = "neg_isp",
                     n_grid: int = 12,
                     seed: int = 42) -> list[DesignPoint]:
        """
        Approximate the Pareto front between two objectives using the
        weighted-sum scalarisation method.

        For each weight combination (w1, 1-w1), runs a full optimisation and
        collects the result.  Non-dominated points form the Pareto front.

        Parameters
        ----------
        obj_x, obj_y : str
            Objective names (minimisation).
        n_grid : int
            Number of weight combinations to try (linearly spaced 0→1).
        seed : int
            Random seed for reproducibility.

        Returns
        -------
        list of non-dominated DesignPoint objects.
        """
        if not _SCIPY:
            raise ImportError("scipy required: pip install scipy")

        points = []
        for i in range(n_grid):
            w1 = i / (n_grid - 1)
            w2 = 1.0 - w1
            weights = {obj_x: w1, obj_y: w2}
            dp = self.optimize(weights=weights, method="differential_evolution",
                               popsize=15, maxiter=200, seed=seed + i)
            points.append(dp)

        return self._non_dominated(points, obj_x, obj_y)

    def _non_dominated(self, points: list[DesignPoint],
                        obj_x: str, obj_y: str) -> list[DesignPoint]:
        """Filter to non-dominated (Pareto-optimal) points."""
        def dominates(a, b):
            ax, ay = getattr(a, obj_x), getattr(a, obj_y)
            bx, by = getattr(b, obj_x), getattr(b, obj_y)
            return ax <= bx and ay <= by and (ax < bx or ay < by)

        pareto = []
        for p in points:
            if not any(dominates(q, p) for q in points if q is not p):
                pareto.append(p)
        return sorted(pareto, key=lambda dp: getattr(dp, obj_x))

    # --- Parameter sweep over two variables ---------------------------------

    def grid_sweep(self,
                   var_x: str, var_y: str,
                   n_x: int = 12, n_y: int = 12,
                   base_vars: Optional[dict] = None) -> list[list[DesignPoint]]:
        """
        2D grid sweep of two variables.

        Returns
        -------
        grid[ix][iy] = DesignPoint  (row = var_x, col = var_y)
        """
        base = base_vars or self._default_variables()
        bx = self._bounds[var_x]
        by = self._bounds[var_y]

        grid = []
        for ix in range(n_x):
            row = []
            vx = bx.lo + (bx.hi - bx.lo) * ix / (n_x - 1)
            if bx.is_integer:
                vx = round(vx)
            for iy in range(n_y):
                vy = by.lo + (by.hi - by.lo) * iy / (n_y - 1)
                if by.is_integer:
                    vy = round(vy)
                vars_i = dict(base)
                vars_i[var_x] = vx
                vars_i[var_y] = vy
                row.append(self.evaluate(vars_i))
            grid.append(row)
        return grid

    # --- Feasibility boundary finder ----------------------------------------

    def find_feasible_boundary(self,
                                variable: str,
                                base_vars: Optional[dict] = None,
                                tol: float = 0.01) -> Optional[float]:
        """
        Binary search for the minimum value of `variable` that gives
        thermal_safety < 1.0 (wall does not exceed T_max).

        Useful for answering: "what is the minimum channel count / width / etc.
        to keep the wall alive?"
        """
        base = base_vars or self._default_variables()
        b = self._bounds[variable]

        def feasible_at(v):
            vars_i = dict(base)
            vars_i[variable] = round(v) if b.is_integer else v
            return self.evaluate(vars_i).thermal_safety < 1.0

        # Check extremes
        if feasible_at(b.lo):
            return b.lo
        if not feasible_at(b.hi):
            return None  # infeasible across full range

        lo, hi = b.lo, b.hi
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            if feasible_at(mid):
                hi = mid
            else:
                lo = mid
            if hi - lo < tol:
                break
        return hi

    # --- Latin Hypercube sampling -------------------------------------------

    def sample(self, n: int = 100, seed: int = 0) -> list[DesignPoint]:
        """
        Evaluate `n` random design points (Latin Hypercube Sampling).

        Useful for understanding the design space before running an optimisation.
        """
        import random
        rng = random.Random(seed)
        k = len(self._active)
        # LHS: divide [0,1] into n bins, one sample per bin per variable
        bins = [[rng.random() / n + i / n for i in range(n)] for _ in range(k)]
        for row in bins:
            rng.shuffle(row)
        points = []
        for j in range(n):
            x = [bins[i][j] for i in range(k)]
            variables = self._unpack(x)
            points.append(self.evaluate(variables))
        return points

    # --- Reporting -----------------------------------------------------------

    def print_result(self, dp: DesignPoint, title: str = "Design Point"):
        """Pretty-print a DesignPoint to stdout."""
        bar = "=" * 60
        status = "FEASIBLE ✓" if dp.feasible else f"INFEASIBLE (violation={dp.violation:.3f})"
        mat = self.material.name
        print(f"\n{bar}")
        print(f"  {title}  [{mat}]  {status}")
        print(bar)
        print(f"  Propellant        : {self.propellant_key}")
        print(f"  O/F ratio         : {dp.of_ratio:.2f}")
        print(f"  Chamber pressure  : {dp.P_chamber_MPa:.2f} MPa")
        print(f"  T_chamber         : {dp.T_c_K:.0f} K")
        print(f"  c*                : {dp.c_star_m_s:.0f} m/s")
        print(f"  Isp (vacuum)      : {dp.Isp_s:.1f} s")
        print(f"  CF                : {dp.CF:.3f}")
        print(f"  Throat radius r*  : {dp.r_throat_mm:.2f} mm")
        print(f"  Mass flow         : {dp.mass_flow_kg_s:.4f} kg/s")
        print()
        print(f"  --- Cooling design ---")
        print(f"  N channels        : {dp.n_channels}")
        print(f"  Channel W × H     : {dp.channel_width_mm:.2f} × "
              f"{dp.channel_height_mm:.2f} mm")
        print(f"  Wall thickness    : {dp.wall_thick_mm:.2f} mm  "
              f"[{mat}, k={self.material.k:.0f} W/mK]")
        print(f"  Re per channel    : {dp.Re_channel:.0f}  "
              f"({'turbulent' if dp.Re_channel >= 4000 else 'transitional' if dp.Re_channel >= 2300 else 'LAMINAR'})")
        print(f"  h_coolant         : {dp.h_coolant_W_m2K:.0f} W/(m²·K)")
        print()
        print(f"  --- Thermal margins ---")
        print(f"  Peak heat flux    : {dp.q_peak_MW_m2:.2f} MW/m²")
        print(f"  Peak T_wall (hot) : {dp.T_wall_peak_K:.0f} K  "
              f"[T_max = {self.material.T_max:.0f} K]")
        sf = self.material.T_max / dp.T_wall_peak_K if dp.T_wall_peak_K > 0 else 0
        print(f"  Thermal safety    : {dp.thermal_safety:.3f}  "
              f"(margin = {(1-dp.thermal_safety)*100:.1f}%,  "
              f"T_max/T_wall = {sf:.2f})")
        print(f"  Cooling ΔP        : {dp.dP_cooling_kPa:.1f} kPa  "
              f"({dp.dP_ratio*100:.1f}% of Pc)")
        print(f"  Wall mass         : {dp.wall_mass_kg*1000:.1f} g")
        print(bar + "\n")

    def print_sensitivity_table(self, results: list[DesignPoint],
                                  variable: str):
        """Print a formatted sensitivity table."""
        b = self._bounds[variable]
        n = len(results)
        fmt = "{:>6.2f}  {:>8.0f}K  {:>7.2f}  {:>7.3f}  {:>7.1f}%  {:>7.1f}s"
        print(f"\nSensitivity: {variable}  [{b.lo} → {b.hi}]")
        print(f"{'value':>6}  {'T_wall':>8}  {'q_MW/m2':>7}  {'safety':>7}  "
              f"{'dP/Pc':>7}  {'Isp':>7}")
        print("-" * 55)
        for dp in results:
            v = getattr(dp, variable, "?")
            print(fmt.format(float(v) if v != "?" else 0,
                             dp.T_wall_peak_K, dp.q_peak_MW_m2,
                             dp.thermal_safety, dp.dP_ratio * 100,
                             dp.Isp_s))

    # --- Helpers -------------------------------------------------------------

    def _estimate_isp_ref(self) -> float:
        """Quick mid-range Isp estimate for objective normalisation."""
        try:
            mid = self._default_variables()
            dp = self.evaluate(mid)
            return max(dp.Isp_s, 1.0)
        except Exception:
            return 250.0


# ---------------------------------------------------------------------------
# Coolant comparison study
# ---------------------------------------------------------------------------

@dataclass
class CoolantScenario:
    """One scenario in a coolant comparison study."""
    label: str                   # short name for tables
    coolant_props: "CoolantProps"
    coolant_species: str         # "fuel" | "oxidiser"
    film_eta: float = 0.0        # fraction used as film coolant
    description: str = ""


def compare_coolants(
    thrust: float,
    propellant_key: str,
    wall_material_key: str,
    scenarios: "list[CoolantScenario]",
    design_vars: dict,
    expansion_ratio: float = 40.0,
    bounds: Optional[dict] = None,
    run_optimizer: bool = False,
    opt_kwargs: Optional[dict] = None,
) -> "list[DesignPoint]":
    """
    Evaluate or optimise multiple coolant scenarios and return results.

    Parameters
    ----------
    thrust : float
        Required thrust, N.
    propellant_key : str
        PROPELLANT_PAIRS key.
    wall_material_key : str
        WALL_MATERIALS key.
    scenarios : list[CoolantScenario]
        Each scenario specifies a coolant fluid, species (fuel/oxidiser),
        and optional film-cooling fraction.
    design_vars : dict
        Design variable values used for a fixed-point evaluation when
        run_optimizer=False.
    expansion_ratio : float
        Nozzle A_e / A*.
    bounds : dict, optional
        Optimiser variable bounds (shared across all scenarios).
    run_optimizer : bool
        If True, run differential-evolution for each scenario.
        If False, evaluate each scenario at `design_vars`.
    opt_kwargs : dict, optional
        Keyword args forwarded to EngineOptimizer.optimize().

    Returns
    -------
    list of DesignPoint, one per scenario (in same order as `scenarios`).
    """
    results = []
    for sc in scenarios:
        opt = EngineOptimizer(
            thrust=thrust,
            propellant_key=propellant_key,
            wall_material_key=wall_material_key,
            coolant_props=sc.coolant_props,
            expansion_ratio=expansion_ratio,
            bounds=bounds,
            film_cooling_fraction=sc.film_eta,
            coolant_species=sc.coolant_species,
        )
        if run_optimizer:
            kw = {"method": "differential_evolution", "popsize": 12,
                  "maxiter": 200, "seed": 42}
            if opt_kwargs:
                kw.update(opt_kwargs)
            dp = opt.optimize(**kw)
        else:
            dp = opt.evaluate(design_vars)
        results.append(dp)
    return results


def print_comparison_table(
    scenarios: "list[CoolantScenario]",
    results: "list[DesignPoint]",
    wall_material_key: str,
    title: str = "Coolant Comparison",
):
    """
    Print a formatted side-by-side comparison table.

    Columns: scenario label | coolant | Pc | T_wall | safety | h_c | Re | ΔP | Isp | feasible
    """
    mat = WALL_MATERIALS[wall_material_key]
    bar = "=" * 110
    print(f"\n{bar}")
    print(f"  {title}   [wall: {wall_material_key}, T_max = {mat.T_max:.0f} K]")
    print(bar)
    hdr = (f"{'Scenario':<26} {'Coolant':<28} {'Pc':>5}"
           f" {'T_wall':>7} {'Safety':>7} {'h_c':>7}"
           f" {'Re':>6} {'ΔP/Pc':>6} {'Isp':>6}  Status")
    print(hdr)
    print("-" * 110)
    for sc, dp in zip(scenarios, results):
        status = "✓ OK" if dp.feasible else f"✗ viol={dp.violation:.2f}"
        film_str = f" +film{dp.film_eta:.0%}" if dp.film_eta > 0 else ""
        coolant_label = f"{dp.coolant_name[:20]}{film_str}"
        row = (f"{sc.label:<26} {coolant_label:<28}"
               f" {dp.P_chamber_MPa:>5.2f}"
               f" {dp.T_wall_peak_K:>7.0f}"
               f" {dp.thermal_safety:>7.3f}"
               f" {dp.h_coolant_W_m2K:>7.0f}"
               f" {dp.Re_channel:>6.0f}"
               f" {dp.dP_ratio*100:>6.1f}%"
               f" {dp.Isp_s:>6.1f}"
               f"  {status}")
        print(row)
    print(bar)

    # Summary: find best feasible scenario
    feasible = [(sc, dp) for sc, dp in zip(scenarios, results) if dp.feasible]
    if feasible:
        best_sc, best_dp = min(feasible, key=lambda x: x[1].thermal_safety)
        print(f"\n  Best feasible: [{best_sc.label}]"
              f"  T_wall={best_dp.T_wall_peak_K:.0f} K"
              f"  ({(1-best_dp.thermal_safety)*100:.1f}% margin)"
              f"  Isp={best_dp.Isp_s:.1f} s")
    else:
        print(f"\n  No feasible scenario found at these design variables.")
        best_dp = min(zip(scenarios, results), key=lambda x: x[1].thermal_safety)
        print(f"  Closest: [{best_dp[0].label}]"
              f"  T_wall={best_dp[1].T_wall_peak_K:.0f} K"
              f"  (need {(best_dp[1].thermal_safety-1)*100:.1f}% more margin)")

    # Explain the key trade-offs
    print(f"\n  Key trade-offs:")
    print(f"    Fuel coolant   — lower ṁ (÷{1+results[0].of_ratio:.1f} of total),"
          f" typically better k, lower T_inlet.")
    print(f"    Oxid. coolant  — higher ṁ (×{results[0].of_ratio:.1f} fuel flow),"
          f" lower k for N2O, higher Re.")
    print(f"    Film cooling   — reduces T_aw_eff at cost of Isp (~0.3 s per 1% film).")
    print(bar + "\n")


# Pre-built scenario sets for common comparisons
def standard_n2o_ethanol_scenarios(
    film_etas: "list[float]" = None,
) -> "list[CoolantScenario]":
    """
    Returns the standard set of N2O/Ethanol coolant scenarios:
    - Fuel regen (no film)
    - Oxidiser regen (no film)
    - Fuel regen + film (each η in film_etas)
    - Oxidiser regen + film (each η in film_etas)
    - Pure film (film only, no regen) using fuel
    """
    if film_etas is None:
        film_etas = [0.10, 0.20]

    scenarios = [
        CoolantScenario("Fuel regen (no film)",
                        ETHANOL_COOLANT, "fuel", 0.0,
                        "Ethanol through regen channels, no film injection"),
        CoolantScenario("Oxidiser regen (no film)",
                        N2O_COOLANT, "oxidiser", 0.0,
                        "N2O through regen channels, no film injection"),
    ]
    for eta in film_etas:
        scenarios += [
            CoolantScenario(f"Fuel regen + {eta:.0%} film",
                            ETHANOL_COOLANT, "fuel", eta,
                            f"Ethanol regen + {eta:.0%} fuel film coolant"),
            CoolantScenario(f"Oxidiser regen + {eta:.0%} film",
                            N2O_COOLANT, "oxidiser", eta,
                            f"N2O regen + {eta:.0%} oxidiser film coolant"),
        ]
    scenarios.append(
        CoolantScenario("Pure film (30% fuel)",
                        ETHANOL_COOLANT, "fuel", 0.30,
                        "30% fuel as film only — no regen channels"),
    )
    return scenarios
