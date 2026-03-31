"""
Unit tests for fluidform.InjectorPlate and fluidform.EngineGeometry.

Tests are organised into three groups:
  1. CircularHolePattern  — SDF geometry correctness (straight & tilted)
  2. make_injector_plate  — assembly correctness and printability bounds
  3. EngineGeometry       — derived dimension calculations

Run:
  python -m pytest Tests/test_injector_plate.py -v
  # or directly:
  python Tests/test_injector_plate.py
"""

import math
import sys
import os

# Allow running from repo root without installing the package
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import taichi as ti
ti.init(arch=ti.cpu, log_level=ti.WARN)

import numpy as np
import pytest

from fluidform.InjectorPlate import CircularHolePattern, make_injector_plate
from fluidform.EngineGeometry import EngineGeometry, MIN_WALL_FDM, MIN_WALL_SLA


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def eval_sdf(obj, x, y, z):
    """Evaluate obj.SDF at a single world point and return a Python float."""
    result = ti.field(dtype=ti.f32, shape=())

    @ti.kernel
    def _eval():
        result[None] = obj.SDF(ti.Vector([x, y, z]))

    _eval()
    return float(result[None])


# ─────────────────────────────────────────────────────────────────────────────
# 1. CircularHolePattern — straight holes (tilt_deg = 0)
# ─────────────────────────────────────────────────────────────────────────────

class TestCircularHolePatternStraight:

    def setup_method(self):
        """Single hole centred at (5, 0, 0) with r=1, h=10."""
        self.pat = CircularHolePattern(
            ring_radius=5.0,
            hole_radius=1.0,
            hole_height=10.0,
            n_holes=1,
            tilt_deg=0.0,
            center=ti.Vector([0.0, 0.0, 0.0]),
        )

    def test_inside_hole_is_negative(self):
        """A point at the hole centre should have SDF < 0."""
        d = eval_sdf(self.pat, 5.0, 0.0, 0.0)
        assert d < 0.0, f"Expected negative SDF inside hole, got {d}"

    def test_sdf_at_hole_centre_approx_minus_radius(self):
        """SDF at hole centre ≈ –hole_radius."""
        d = eval_sdf(self.pat, 5.0, 0.0, 0.0)
        assert abs(d - (-1.0)) < 0.05, f"Expected ≈ -1.0 at hole centre, got {d}"

    def test_outside_all_holes_is_positive(self):
        """A point far from the pattern should have SDF > 0."""
        d = eval_sdf(self.pat, 0.0, 50.0, 0.0)
        assert d > 0.0, f"Expected positive SDF outside pattern, got {d}"

    def test_n1_equals_single_centred_hole(self):
        """N=1 pattern: hole is at ring_radius on +X, away from origin."""
        d_at_hole   = eval_sdf(self.pat, 5.0, 0.0, 0.0)
        d_away      = eval_sdf(self.pat, 0.0, 0.0, 0.0)
        assert d_at_hole < 0.0
        assert d_away > 0.0

    def test_holes_repeat_correctly_for_n4(self):
        """N=4 pattern: holes at (+r,0,0), (0,0,+r), (−r,0,0), (0,0,−r)."""
        pat4 = CircularHolePattern(
            ring_radius=5.0,
            hole_radius=1.0,
            hole_height=10.0,
            n_holes=4,
            tilt_deg=0.0,
            center=ti.Vector([0.0, 0.0, 0.0]),
        )
        for x, z in [(5, 0), (0, 5), (-5, 0), (0, -5)]:
            d = eval_sdf(pat4, float(x), 0.0, float(z))
            assert d < 0.0, (
                f"Expected hole at ({x},0,{z}), SDF={d:.3f}"
            )

    def test_sdf_between_holes_is_positive_n4(self):
        """Points between holes (at 45° offsets) should be outside."""
        pat4 = CircularHolePattern(
            ring_radius=5.0,
            hole_radius=0.5,
            hole_height=10.0,
            n_holes=4,
            tilt_deg=0.0,
            center=ti.Vector([0.0, 0.0, 0.0]),
        )
        r = 5.0
        for ang_deg in [45, 135, 225, 315]:
            ang = math.radians(ang_deg)
            d = eval_sdf(pat4, r * math.cos(ang), 0.0, r * math.sin(ang))
            assert d > 0.0, (
                f"Expected outside at {ang_deg}°, SDF={d:.3f}"
            )


# ─────────────────────────────────────────────────────────────────────────────
# 2. CircularHolePattern — tilted holes
# ─────────────────────────────────────────────────────────────────────────────

class TestCircularHolePatternTilted:

    def test_tilted_hole_entry_inside(self):
        """
        A tilted hole (tilt_deg=20, outward) should have its entry point
        (bottom of the hole, on the plate face) inside the SDF.
        """
        tilt = 20.0
        ring_r = 5.0
        h = 12.0
        pat = CircularHolePattern(
            ring_radius=ring_r,
            hole_radius=1.0,
            hole_height=h,
            n_holes=1,
            tilt_deg=tilt,
            center=ti.Vector([0.0, 0.0, 0.0]),
        )
        # Entry point: bottom of tilted hole.
        # Axis direction: [sin(tilt), cos(tilt), 0]; entry is at −h/2 along axis.
        t = math.radians(tilt)
        ax, ay = math.sin(t), math.cos(t)
        # World position: ring_r + axis × (−h/2), centred at y=0
        wx = ring_r + ax * (-h / 2.0)
        wy = ay * (-h / 2.0)
        d = eval_sdf(pat, wx, wy, 0.0)
        # Should be near zero (on the end-cap), allow small tolerance
        assert d < 0.5, f"Expected near-zero SDF at tilted hole entry, got {d:.3f}"

    def test_tilt_sin_cos_precomputed_correctly(self):
        """Verify tilt_sin and tilt_cos match math.sin/cos(tilt_rad)."""
        for tilt in [0.0, 15.0, 20.0, 30.0, 45.0]:
            pat = CircularHolePattern(
                ring_radius=5.0, hole_radius=1.0, hole_height=10.0,
                n_holes=4, tilt_deg=tilt,
            )
            assert abs(pat.tilt_sin - math.sin(math.radians(tilt))) < 1e-9
            assert abs(pat.tilt_cos - math.cos(math.radians(tilt))) < 1e-9

    def test_zero_tilt_matches_straight(self):
        """tilt_deg=0.0 should produce the same SDF as a straight pattern."""
        straight = CircularHolePattern(
            ring_radius=5.0, hole_radius=1.0, hole_height=10.0,
            n_holes=4, tilt_deg=0.0,
        )
        tilted0 = CircularHolePattern(
            ring_radius=5.0, hole_radius=1.0, hole_height=10.0,
            n_holes=4, tilt_deg=1e-8,
        )
        # Central point should be similar
        d_s = eval_sdf(straight, 5.0, 0.0, 0.0)
        d_t = eval_sdf(tilted0,  5.0, 0.0, 0.0)
        assert abs(d_s - d_t) < 0.02, (
            f"Straight vs near-zero-tilt mismatch: {d_s:.4f} vs {d_t:.4f}"
        )


# ─────────────────────────────────────────────────────────────────────────────
# 3. make_injector_plate
# ─────────────────────────────────────────────────────────────────────────────

class TestMakeInjectorPlate:

    def test_returns_object_and_impingement_height(self):
        plate, h_imp = make_injector_plate(
            center_y=0.0, r_chamber_mm=15.0, wall_mm=1.0,
            d_ox_mm=0.8, n_ox=12, d_fuel_mm=0.6, n_fuel=12,
        )
        assert plate is not None
        assert h_imp > 0.0

    def test_impingement_height_formula(self):
        """h_imp = (r_fuel − r_ox) / tan(impinge_angle)."""
        r_ch = 15.0
        ang  = 20.0
        _, h_imp = make_injector_plate(
            center_y=0.0, r_chamber_mm=r_ch, wall_mm=1.0,
            d_ox_mm=0.8, n_ox=12, d_fuel_mm=0.6, n_fuel=12,
            impinge_angle_deg=ang,
        )
        r_ox   = r_ch * 0.38
        r_fuel = r_ch * 0.68
        expected = (r_fuel - r_ox) / math.tan(math.radians(ang))
        assert abs(h_imp - expected) < 0.01, (
            f"h_imp {h_imp:.3f} != expected {expected:.3f}"
        )

    def test_plate_centre_inside(self):
        """The igniter bore at the plate centre should be inside the plate body."""
        plate, _ = make_injector_plate(
            center_y=0.0, r_chamber_mm=20.0, wall_mm=1.5,
            d_ox_mm=1.0, n_ox=12, d_fuel_mm=0.8, n_fuel=12,
        )
        # Central igniter bore: SDF should be negative (we're inside the bore void)
        d = eval_sdf(plate, 0.0, 0.0, 0.0)
        assert d < 0.0, f"Expected SDF < 0 at plate centre (igniter bore), got {d}"

    def test_outer_rim_is_solid(self):
        """A point just inside the outer rim (no bolt hole) should be solid."""
        r_ch = 20.0
        wall = 1.5
        plate_r = r_ch + wall + 4.0
        plate, _ = make_injector_plate(
            center_y=0.0, r_chamber_mm=r_ch, wall_mm=wall,
            d_ox_mm=1.0, n_ox=4, d_fuel_mm=0.8, n_fuel=4,
            n_bolts=4,
        )
        # Point halfway between two bolt holes on the rim
        # Bolt holes at 0°, 90°, 180°, 270° → midpoints at 45°, 135°, …
        ang = math.radians(45.0)
        r_test = plate_r * 0.80   # inside bolt-circle radius (0.87 × plate_r)
        d = eval_sdf(plate, r_test * math.cos(ang), 0.0, r_test * math.sin(ang))
        assert d < 0.0, (
            f"Expected solid material between bolt holes at rim, SDF={d:.3f}"
        )

    def test_zero_impinge_angle_gives_straight_holes(self):
        """impinge_angle_deg=0 → both hole patterns have tilt_deg=0."""
        from fluidform.InjectorPlate import make_injector_plate as mip
        # Smoke test: should not raise
        plate, h_imp = mip(
            center_y=0.0, r_chamber_mm=15.0, wall_mm=1.0,
            d_ox_mm=0.8, n_ox=8, d_fuel_mm=0.6, n_fuel=8,
            impinge_angle_deg=0.0,
        )
        assert math.isinf(h_imp), "Zero impinge angle should give infinite h_imp"


# ─────────────────────────────────────────────────────────────────────────────
# 4. EngineGeometry
# ─────────────────────────────────────────────────────────────────────────────

class TestEngineGeometry:
    """Tests for EngineGeometry helper without a full physics run."""

    def _make_eg(self, land_width_mm=1.5):
        """Build a minimal EngineGeometry by direct construction."""
        return EngineGeometry(
            r_ch_mm=15.0, r_throat_mm=8.0, r_exit_mm=50.0,
            z_min_mm=-40.0, z_max_mm=120.0,
            wall_mm=1.0, ch_w_mm=1.2, ch_h_mm=2.0, n_channels=16,
            jacket_or=19.0, channel_r=17.0, channel_pitch=6.25,
            channel_tube=0.54, land_width_mm=land_width_mm,
            d_ox_mm=0.9, d_fuel_mm=0.7, n_ox=30, n_fuel=30,
            THROAT_Y=80.0, chamber_h_mm=32.0, chamber_cy=46.0,
            jacket_top_y=61.04, jacket_bot_y=30.96,
            PLATE_THICK=12.0, inj_plate_y=22.5, inj_flange_y=30.0,
            exit_y=200.0, exit_flange_r=58.0,
            inlet_tube_r=4.0, ox_port_y=54.0, fuel_port_y=38.0,
            inj_flange_r=23.0,
        )

    def test_wall_check_ok_fdm(self):
        eg = self._make_eg(land_width_mm=1.5)
        result = eg.check_wall_thickness("FDM")
        assert result["ok"] is True
        assert result["land_mm"] == pytest.approx(1.5)

    def test_wall_check_fail_fdm_pass_sla(self):
        eg = self._make_eg(land_width_mm=0.25)
        fdm = eg.check_wall_thickness("FDM")
        sla = eg.check_wall_thickness("SLA")
        assert fdm["ok"] is False
        assert sla["ok"] is True

    def test_wall_check_fail_both(self):
        eg = self._make_eg(land_width_mm=0.10)
        fdm = eg.check_wall_thickness("FDM")
        sla = eg.check_wall_thickness("SLA")
        assert fdm["ok"] is False
        assert sla["ok"] is False

    def test_feature_sizes_all_present(self):
        eg = self._make_eg()
        features = eg.check_feature_sizes()
        names = [f["name"] for f in features]
        assert "Throat radius"          in names
        assert "Cooling channel tube Ø" in names
        assert "Ox orifice Ø"           in names
        assert "Fuel orifice Ø"         in names
        assert "Land between channels"  in names

    def test_feature_printable_flags(self):
        eg = self._make_eg(land_width_mm=0.5)
        for f in eg.check_feature_sizes():
            assert isinstance(f["printable_fdm"], bool)
            assert isinstance(f["printable_sla"], bool)
            # SLA threshold is lower → sla should be >= fdm
            assert f["printable_sla"] >= f["printable_fdm"]


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import pytest as _pt
    _pt.main([__file__, "-v"])
