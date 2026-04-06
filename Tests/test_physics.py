"""
test_physics.py — Pure-Python unit tests for the Physics modules.

No ti.init required — all Physics modules are pure NumPy / math.

Run directly:  python Tests/test_physics.py
Or via runner: python Tests/run_tests.py physics
"""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

# Ensure repo root is on the path when run directly.
_REPO = Path(__file__).resolve().parent.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from fluidform.Physics.gas_models import CaloricallyPerfectGas, VanDerWaals
from fluidform.Physics.isentropic_flow import IsentropicFlow
from fluidform.Physics.shock_models import NormalShock, PrandtlMeyerExpansion
from fluidform.Physics.pipe_hydraulics import friction_factor, Orifice
from fluidform.Physics.nozzle_design import NozzleDesign
from fluidform.Physics.heat_transfer import BartzCorrelation


# ---------------------------------------------------------------------------
# isentropic_flow
# ---------------------------------------------------------------------------

class TestIsentropicFlow(unittest.TestCase):

    def setUp(self):
        # Air: gamma=1.4, M_mol=0.029 kg/mol
        self.gas = CaloricallyPerfectGas(gamma=1.4, M_mol=0.029)
        self.iso = IsentropicFlow(self.gas)

    def test_area_ratio_at_throat(self):
        """A/A* = 1.0 at M = 1 (sonic throat condition)."""
        result = self.iso.area_ratio(1.0)
        self.assertAlmostEqual(result, 1.0, places=10,
                               msg="area_ratio(M=1) must equal 1.0")

    def test_pressure_ratio_mach2(self):
        """P/P0 at M=2, gamma=1.4 ≈ 0.1278 (Anderson Table A.1)."""
        result = self.iso.P_ratio(2.0)
        # Analytic: (1 + 0.2*4)^(-3.5) = 1.8^(-3.5)
        expected = 1.8 ** (-3.5)
        self.assertAlmostEqual(result, expected, places=10,
                               msg="P/P0 at M=2 should match 1.8^-3.5")
        # Cross-check against published value
        self.assertAlmostEqual(result, 0.1278, delta=0.0001,
                               msg="P/P0 at M=2 should be ≈ 0.1278 (Anderson)")


# ---------------------------------------------------------------------------
# shock_models
# ---------------------------------------------------------------------------

class TestNormalShock(unittest.TestCase):

    def setUp(self):
        self.ns = NormalShock(gamma=1.4)

    def test_downstream_mach_m2(self):
        """Normal shock at M=2.0: downstream M2 ≈ 1/√3 ≈ 0.5774 (NACA TN 1428)."""
        m2 = self.ns.M2(2.0)
        expected = 1.0 / math.sqrt(3.0)
        self.assertAlmostEqual(m2, expected, places=4,
                               msg=f"Normal shock M2(2.0) expected {expected:.4f}, got {m2:.4f}")

    def test_pressure_ratio_m2(self):
        """Normal shock at M=2.0: P2/P1 ≈ 4.5 (NACA TN 1428)."""
        p_ratio = self.ns.P_ratio(2.0)
        self.assertAlmostEqual(p_ratio, 4.5, places=10,
                               msg=f"Normal shock P2/P1(2.0) expected 4.5, got {p_ratio:.6f}")


class TestPrandtlMeyerExpansion(unittest.TestCase):

    def test_prandtl_meyer_angle_mach2(self):
        """ν(M=2, gamma=1.4) ≈ 26.38° (standard expansion-wave tables)."""
        pm = PrandtlMeyerExpansion(gamma=1.4)
        nu_deg = pm.nu_deg(2.0)
        self.assertAlmostEqual(nu_deg, 26.38, delta=0.01,
                               msg=f"Prandtl-Meyer ν(M=2) expected ≈ 26.38°, got {nu_deg:.3f}°")


# ---------------------------------------------------------------------------
# gas_models
# ---------------------------------------------------------------------------

class TestCaloricallyPerfectGas(unittest.TestCase):

    def test_speed_of_sound_air_300k(self):
        """Speed of sound for air (γ=1.4, R≈287) at 300 K ≈ 347 m/s."""
        # Air: R = 8314.46 / 28.97 ≈ 287 J/(kg·K)
        gas = CaloricallyPerfectGas(gamma=1.4, M_mol=0.02897)
        a = gas.speed_of_sound(300.0)
        # Reference: √(1.4 × 287 × 300) ≈ 347.2 m/s
        self.assertAlmostEqual(a, 347.2, delta=1.0,
                               msg=f"Speed of sound at 300 K expected ≈ 347 m/s, got {a:.1f} m/s")


class TestVanDerWaals(unittest.TestCase):

    def test_pressure_exceeds_ideal_at_high_density(self):
        """VdW pressure > ideal gas pressure at high density (repulsion dominates)."""
        vdw = VanDerWaals("N2")
        T = 300.0      # K
        # High density — molar volume close to co-volume b
        # At rho_high the RT/(v-b) term dominates over a/v^2
        rho_high = 400.0    # kg/m³  (much denser than STP ≈ 1.16 kg/m³)
        rho_low  =   1.0    # kg/m³  (near-ideal, STP-ish)

        P_vdw_high  = vdw.pressure(T, rho_high)
        # Ideal pressure at same conditions: P = (R_universal/M_mol) * T * rho
        R_sp = 8.314462618 / vdw.M_mol
        P_ideal_high = R_sp * T * rho_high

        self.assertGreater(P_vdw_high, P_ideal_high,
                           msg="VdW pressure should exceed ideal at high density "
                               "(repulsive co-volume term dominates)")

        # At low density, VdW and ideal should agree within a few percent
        P_vdw_low   = vdw.pressure(T, rho_low)
        P_ideal_low = R_sp * T * rho_low
        self.assertAlmostEqual(P_vdw_low / P_ideal_low, 1.0, delta=0.05,
                               msg="VdW should approach ideal gas at low density")


# ---------------------------------------------------------------------------
# pipe_hydraulics
# ---------------------------------------------------------------------------

class TestFrictionFactor(unittest.TestCase):

    def test_laminar_exact(self):
        """Darcy friction factor in laminar flow: f = 64/Re (exact, Re=1000)."""
        f = friction_factor(Re=1000.0)
        self.assertAlmostEqual(f, 64.0 / 1000.0, places=10,
                               msg="Laminar friction factor must equal 64/Re exactly")

    def test_laminar_range(self):
        """Laminar f = 64/Re holds for all Re < 2300."""
        for re in [100, 500, 1000, 2000, 2299]:
            f = friction_factor(Re=float(re))
            self.assertAlmostEqual(f, 64.0 / re, places=10,
                                   msg=f"Laminar 64/Re failed at Re={re}")


class TestOrificeChokedMonotone(unittest.TestCase):

    def test_choked_mass_flow_monotone_in_upstream_pressure(self):
        """
        Choked orifice mass flow increases monotonically with upstream pressure.

        When P_down << P_up (always choked), ṁ ∝ P0, so a sweep of upstream
        pressures should yield strictly increasing mass flows.
        """
        orif = Orifice(diameter=0.003, Cd=0.72, gamma=1.4)
        T0 = 300.0
        R  = 287.0   # air
        P_down = 1e4  # 10 kPa — well below any choked critical pressure in sweep

        upstream_pressures = [1e5, 2e5, 5e5, 1e6, 2e6]
        mass_flows = [
            orif.mass_flow_compressible(P0=P, T0=T0, P_down=P_down, R=R)
            for P in upstream_pressures
        ]

        for i in range(len(mass_flows) - 1):
            self.assertLess(mass_flows[i], mass_flows[i + 1],
                            msg=f"Choked ṁ should increase with P0: "
                                f"ṁ({upstream_pressures[i]:.0f}) = {mass_flows[i]:.4g} "
                                f"≥ ṁ({upstream_pressures[i+1]:.0f}) = {mass_flows[i+1]:.4g}")


# ---------------------------------------------------------------------------
# nozzle_design
# ---------------------------------------------------------------------------

class TestNozzleDesign(unittest.TestCase):

    def setUp(self):
        gas = CaloricallyPerfectGas(gamma=1.25, M_mol=0.022)
        self.nd = NozzleDesign(
            gas=gas,
            T_chamber=3300.0,
            P_chamber=3e6,
            thrust=1000.0,
            expansion_ratio=10.0,
            nozzle_type="rao",
        )

    def test_rao_profile_starts_at_throat(self):
        """Rao contour first point (divergent section) must be at the throat (z≈0, r≈r*)."""
        profile = self.nd.full_profile()
        # Find the throat — minimum r in the profile (or z closest to 0)
        # The divergent starts at (r_throat, 0.0) per _rao_divergent()
        r_throat = self.nd.r_throat
        # Search for the throat point
        throat_point = min(profile, key=lambda p: abs(p[1]))  # z closest to 0
        r, z = throat_point
        self.assertAlmostEqual(z, 0.0, delta=1e-6,
                               msg=f"Throat z should be ≈ 0; got {z:.6f}")
        self.assertAlmostEqual(r, r_throat, delta=r_throat * 0.01,
                               msg=f"Throat r should be ≈ r* = {r_throat:.4f}; got {r:.4f}")

    def test_rao_profile_ends_at_exit(self):
        """Rao contour last point must be at the nozzle exit radius."""
        profile = self.nd.full_profile()
        r_last, z_last = profile[-1]
        r_exit = self.nd.r_exit
        self.assertAlmostEqual(r_last, r_exit, delta=r_exit * 0.01,
                               msg=f"Exit r should be ≈ r_exit = {r_exit:.4f}; got {r_last:.4f}")
        self.assertGreater(z_last, 0.0,
                           msg="Last profile point should have z > 0 (divergent section)")


# ---------------------------------------------------------------------------
# heat_transfer
# ---------------------------------------------------------------------------

class TestBartzCorrelation(unittest.TestCase):

    def _make_bartz(self, P0: float) -> BartzCorrelation:
        return BartzCorrelation(
            gas_gamma=1.25,
            mu_gas=8e-5,
            Pr_gas=0.55,
            Cp_gas=2200.0,
            c_star=1750.0,
            P0=P0,
            r_c=0.02,
            r_throat=0.016,
        )

    def test_h_g_increases_with_chamber_pressure(self):
        """Bartz h_g ∝ P0^0.8 — higher chamber pressure → higher heat transfer coefficient."""
        pressures = [1e6, 2e6, 5e6, 10e6]
        h_values = [
            self._make_bartz(P0).h_g(
                local_radius=0.016,   # at throat
                local_mach=1.0,
                T0=3300.0,
                T_wall=700.0,
            )
            for P0 in pressures
        ]

        for i in range(len(h_values) - 1):
            self.assertLess(h_values[i], h_values[i + 1],
                            msg=f"h_g should increase with P0: "
                                f"h({pressures[i]:.0f}) = {h_values[i]:.2f} "
                                f"≥ h({pressures[i+1]:.0f}) = {h_values[i+1]:.2f}")

    def test_h_g_power_law_exponent(self):
        """Bartz h_g scales as P0^0.8 to within 0.5%."""
        bartz_1 = self._make_bartz(1e6)
        bartz_2 = self._make_bartz(2e6)
        kwargs = dict(local_radius=0.016, local_mach=1.0, T0=3300.0, T_wall=700.0)
        h1 = bartz_1.h_g(**kwargs)
        h2 = bartz_2.h_g(**kwargs)
        # Expected ratio: (2e6/1e6)^0.8 = 2^0.8
        expected_ratio = 2.0 ** 0.8
        actual_ratio = h2 / h1
        self.assertAlmostEqual(actual_ratio, expected_ratio, delta=expected_ratio * 0.005,
                               msg=f"h_g ratio should be ≈ 2^0.8={expected_ratio:.4f}, "
                                   f"got {actual_ratio:.4f}")


# ---------------------------------------------------------------------------

if __name__ == "__main__":
    unittest.main(verbosity=2)
