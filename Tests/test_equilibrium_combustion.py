#!/usr/bin/env python3
"""
test_equilibrium_combustion.py — Physics.equilibrium (Cantera) replaces the
rocketcea-backed CombustionCEA
==========================================================================
E1  Importing the Physics package needs neither Cantera nor rocketcea
E2  Propellant names: CEA-style aliases resolve; an unknown one raises
E3  LOX/ethanol at O/F 2.4, 30 bar reproduces the CEA flame temperature
    already recorded in PROPELLANT_PAIRS (3320 K) to 15 K
E4  Frozen flow is sonic at its throat: velocity equals the frozen speed of
    sound (an independent check of the throat solver, in every pair)
E5  Equilibrium beats frozen (Isp and c*), and Isp rises with area ratio
E6  The flame is hottest near stoichiometric and c* peaks in the same region;
    of_sweep leaves of_ratio as it was
E7  Sea-level Isp is below vacuum Isp by about (Pa * eps / (mdot g0))
E8  Too fuel-rich a mixture is refused (no soot model), as are bad inputs
E9  CombustionCEA still works under its old name, with CEA-style names

Skipped (exit 0) when Cantera isn't installed.

Run:
    python Tests/run_tests.py equilibrium_combustion
    python Tests/test_equilibrium_combustion.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

PASS = "\033[32mPASS\033[0m"
FAIL = "\033[31mFAIL\033[0m"
_failures: list[str] = []


def _assert(cond: bool, name: str, detail: str = "") -> None:
    if cond:
        print(f"  {PASS}  {name}")
    else:
        msg = f"{name}: {detail}" if detail else name
        print(f"  {FAIL}  {msg}")
        _failures.append(msg)


def test_e1_imports_without_cantera():
    print("\n[E1 import without Cantera]")
    import subprocess
    code = ("import sys; sys.modules['cantera'] = None; sys.modules['rocketcea'] = None; "
            "import fluidform.Physics.combustion as c; "
            "assert c.CombustionCEA and c.EquilibriumCombustion; "
            "c.PropellantThermo('LOx_Ethanol', 2.4).T_chamber()")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                       cwd=os.path.join(os.path.dirname(__file__), ".."))
    _assert(r.returncode == 0, "combustion imports, and PropellantThermo runs, with both packages absent",
            r.stderr[-300:])
    code = ("import sys; sys.modules['cantera'] = None; "
            "from fluidform.Physics.equilibrium import EquilibriumCombustion as E; "
            "E('LOX', 'ethanol', 2.4, 30).T_chamber()")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                       cwd=os.path.join(os.path.dirname(__file__), ".."))
    _assert(r.returncode != 0 and "pip install cantera" in r.stderr,
            "using the equilibrium model without Cantera says how to install it", r.stderr[-300:])


def test_e2_names(E):
    print("\n[E2 propellant names]")
    from fluidform.Physics.equilibrium import resolve_reactant
    for name, want in (("LOX", "LOX"), ("lox", "LOX"), ("C2H5OH", "ETHANOL"), ("Ethanol", "ETHANOL"),
                       ("RP-1", "RP1"), ("rp1", "RP1"), ("LOx", "LOX"), ("N2O4", "N2O4"), ("Kerosene", "RP1")):
        _assert(resolve_reactant(name) == want, f"{name!r} -> {want}", resolve_reactant(name))
    try:
        resolve_reactant("unobtainium")
        _assert(False, "an unknown name raises KeyError")
    except KeyError as exc:
        _assert("unobtainium" in str(exc), "an unknown name raises KeyError naming it")


def test_e3_ethanol_matches_cea(E):
    print("\n[E3 LOX/ethanol vs recorded CEA]")
    m = E("LOX", "ethanol", 2.4, 30.0)
    _assert(abs(m.T_chamber() - 3320.0) < 15.0, "flame temperature within 15 K of CEA's 3320 K",
            f"{m.T_chamber():.0f} K")
    comp = m.composition()
    _assert(set(comp) >= {"H2O", "CO2", "CO"} and abs(sum(comp.values()) - 1.0) < 0.01,
            "products are the expected ones and the mole fractions sum to one", f"{comp}")
    _assert(20.0 < m.molecular_weight() < 30.0, "mean molar mass is about 25 g/mol", f"{m.molecular_weight():.1f}")


def test_e4_frozen_throat_is_sonic(E):
    print("\n[E4 frozen throat is sonic]")
    from fluidform.Physics.combustion import PROPELLANT_PAIRS
    for key, pair in PROPELLANT_PAIRS.items():
        m = E.from_pair(key, pair.of_ref, 3.0e6)
        out = m.expand(20.0, frozen=True)
        ratio = out["u_throat_m_s"] / out["a_throat_m_s"]
        _assert(abs(ratio - 1.0) < 2e-3, f"{key}: throat velocity / sound speed = 1", f"{ratio:.5f}")


def test_e5_equilibrium_vs_frozen(E):
    print("\n[E5 equilibrium vs frozen]")
    m = E("LOX", "ethanol", 2.4, 30.0)
    isp = [m.isp_vacuum(eps) for eps in (5.0, 20.0, 60.0, 120.0)]
    _assert(all(b > a for a, b in zip(isp, isp[1:])), "vacuum Isp rises with area ratio",
            " < ".join(f"{v:.1f}" for v in isp))
    eq, fr = m.isp_vacuum(60.0), m.isp_vacuum(60.0, frozen=True)
    _assert(eq > fr + 10.0, "equilibrium Isp exceeds frozen by over 10 s (recombination heat)",
            f"{eq:.1f} vs {fr:.1f}")
    _assert(300.0 < eq < 380.0, "LOX/ethanol vacuum Isp at area ratio 60 is in the 300-380 s range", f"{eq:.1f}")
    cs = m.c_star()
    _assert(1500.0 < cs < 1800.0, "c* is in the 1500-1800 m/s range", f"{cs:.0f}")
    cs_f = m.c_star(frozen=True)
    _assert(0.95 * cs < cs_f < cs, "frozen c* is below equilibrium c*, by under 5 % (throat recombination)",
            f"{cs_f:.0f} vs {cs:.0f}")
    out = m.expand(60.0)
    _assert(abs(out["cf"] * out["c_star_m_s"] / 9.80665 - out["isp_s"]) < 1e-6, "Isp = CF * c* / g0")
    _assert(out["P_exit_Pa"] < out["P_throat_Pa"] < 3.0e6 and out["T_exit_K"] < out["T_throat_K"] < m.T_chamber(),
            "pressure and temperature fall chamber > throat > exit")


def test_e6_sweep(E):
    print("\n[E6 O/F sweep]")
    m = E("LOX", "ethanol", 2.4, 30.0)
    rows = m.of_sweep((1.0, 4.0), n_points=7, expansion_ratio=40.0)
    _assert(len(rows) == 7 and m.of_ratio == 2.4, "seven rows, and of_ratio is left at 2.4")
    hottest = max(rows, key=lambda r: r["T_c_K"])
    _assert(1.8 < hottest["of"] < 3.0, "the flame is hottest near stoichiometric (2.09)", f"{hottest['of']:.2f}")
    best = max(rows, key=lambda r: r["isp_s"])
    _assert(1.2 < best["of"] < 3.0, "Isp peaks on the fuel-rich side of the hottest flame or near it",
            f"{best['of']:.2f}")
    _assert(all(set(r) == {"of", "T_c_K", "c_star_m_s", "isp_s", "gamma", "M_mol_g_mol"} for r in rows),
            "rows use the keys PropellantThermo.of_sweep uses")
    try:
        m.of_sweep(None)
        _assert(False, "of_range is required")
    except ValueError:
        _assert(True, "of_range is required")


def test_e7_ambient(E):
    print("\n[E7 sea level vs vacuum]")
    m = E("LOX", "ethanol", 2.4, 30.0)
    out = m.expand(30.0)
    sl = m.isp_sea_level(30.0, 101325.0)
    drop = out["isp_s"] - sl
    want = 101325.0 * 30.0 * out["c_star_m_s"] / 3.0e6 / 9.80665  # Pa * eps / G_throat / g0, G_throat = Pc / c*
    _assert(abs(drop - want) < 0.05, "sea-level loss is Pa * eps * c* / (Pc * g0)", f"{drop:.2f} vs {want:.2f} s")
    _assert(out["isp_s"] > sl > 0.0, "sea-level Isp is positive and below vacuum", f"{sl:.1f}")


def test_e8_refusals(E):
    print("\n[E8 refusals]")
    for label, build in (
        ("far too rich (soot)", lambda: E("LOX", "RP1", 0.3, 30.0).T_chamber()),
        ("non-positive O/F", lambda: E("LOX", "ethanol", 0.0, 30.0).T_chamber()),
        ("area ratio of 1", lambda: E("LOX", "ethanol", 2.4, 30.0).expand(1.0)),
    ):
        try:
            build()
            _assert(False, f"{label} raises")
        except ValueError as exc:
            _assert(True, f"{label} raises ValueError: {str(exc)[:60]}")


def test_e9_old_name(E):
    print("\n[E9 CombustionCEA alias]")
    from fluidform.Physics.combustion import CombustionCEA
    m = CombustionCEA("LOX", "C2H5OH", of_ratio=2.4, P_chamber_bar=30.0)
    ref = E("LOX", "ethanol", 2.4, 30.0)
    _assert(abs(m.T_chamber() - ref.T_chamber()) < 1e-6, "same flame temperature as EquilibriumCombustion")
    _assert(abs(m.isp_vacuum(60.0) - ref.isp_vacuum(60.0)) < 1e-6, "same Isp")
    _assert(1.1 < m.gamma() < 1.3, "gamma is a gas's", f"{m.gamma():.3f}")
    rows = m.of_sweep((2.0, 3.0), 3, 60.0)
    _assert(len(rows) == 3 and "isp_s" in rows[0], "of_sweep((min, max), n, eps) works as it did")


if __name__ == "__main__":
    print("=" * 60)
    print("Physics.equilibrium: Cantera-backed combustion")
    print("=" * 60)
    try:
        import cantera  # noqa: F401
    except ImportError:
        print("Cantera is not installed: skipping")
        sys.exit(0)
    from fluidform.Physics.equilibrium import EquilibriumCombustion as E
    test_e1_imports_without_cantera()
    test_e2_names(E)
    test_e3_ethanol_matches_cea(E)
    test_e4_frozen_throat_is_sonic(E)
    test_e5_equilibrium_vs_frozen(E)
    test_e6_sweep(E)
    test_e7_ambient(E)
    test_e8_refusals(E)
    test_e9_old_name(E)
    print()
    if _failures:
        print(f"FAILED  {len(_failures)} test(s):")
        for f in _failures:
            print(f"  - {f}")
        sys.exit(1)
    print("All equilibrium combustion tests passed.")
    sys.exit(0)
