"""
gimbal_design.py — Physics-based thrust-vector-control gimbal mount design.

A 2-axis gimbal allows the engine to pivot ±α_max about two perpendicular
transverse axes, providing pitch and yaw control.  This module sizes all
structural components from the thrust load and geometric constraints.

Universal-joint arrangement
---------------------------

             Z trunnion (roll-moment axis)
                 │
    ┌────────────┼────────────┐
    │   gimbal   │            │
    │    ring    │ engine     │  ← lug at 45° (actuator 1)
    │            ╬────────────╫──── X trunnion (pitch axis)
    │            │            │
    │            │            │  ← lug at 315° (actuator 2)
    └────────────┼────────────┘
                 │

Inner trunnions (X and Z, part of engine):
  – Engine pivots about these in its bearing saddles in the outer ring.

Outer trunnions (X+90° and Z+90° = –Z and X, part of ring):
  – Ring pivots about these relative to vehicle frame.

Actuator lugs (at ±90° from each inner trunnion, i.e. at 45°, 135°, 225°, 315°):
  – Servo/actuator push-rods connect here to drive angular deflection.

Component sizing
----------------
1. Inner trunnion pin (double shear):
     τ_allow = σ_y_bolt / (√3 × SF)
     d_pin ≥ sqrt(2 × F_thrust / (π × τ_allow))

2. Trunnion boss outer diameter:
     d_boss ≥ max(2.5 × d_pin, jacket_OD + 2 × min_wall_mm)
     Boss height (axial, Y): h_boss = max(1.5 × d_pin, 8.0)
     Boss reach (radial): h_reach = 0.5 × (d_boss − jacket_OD) + 4.0 mm

3. Actuator force (moment balance about inner trunnion):
     Moment = F_thrust × sin(α_max) × L_cm
       where L_cm ≈ distance from gimbal plane to nozzle exit thrust application point
     F_act = Moment / r_lug
       where r_lug = jacket_or + lug_reach + lug_d/2

4. Actuator lug pin (single shear):
     d_lug ≥ sqrt(F_act / (π/4 × τ_allow))
     Lug boss: diameter ≥ 2.5 × d_lug, reach ≥ d_lug

5. Outer gimbal ring:
     ID = jacket_OD + clearance (2 mm)
     Bearing-seat recess Ø = d_pin + 0.05 mm (slip fit)
     Wall thickness = max(3 × d_pin, 6 mm)
     Height = boss height + 4 mm

Classes
-------
GimbalSpec
    Complete specification for the gimbal mount assembly.
GimbalMountDesign
    Stateless designer; call .design() to return a GimbalSpec.
"""

from __future__ import annotations

import math
import dataclasses
from typing import Optional

# Yield strengths for trunnion/pin materials (Pa)
_PIN_MATERIAL_SY = {
    "A2-70":      450e6,
    "A4-80":      600e6,
    "8.8":        660e6,
    "17-4PH":     1170e6,
    "Inconel718": 1034e6,
}

# Flange / housing material yield strength
_HOUSING_MATERIAL_SY = {
    "CuCrZr":      517e6,
    "Al6061_T6":   276e6,
    "Al7075_T6":   503e6,
    "Inconel_625": 517e6,
}
_HOUSING_SY_DEFAULT = 300e6

# Minimum standard pin diameters (mm) — snap to one of these
_STANDARD_PIN_D = [2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0]


def _next_standard_pin(d_min_mm: float) -> float:
    """Round up to nearest standard pin diameter."""
    for d in _STANDARD_PIN_D:
        if d >= d_min_mm:
            return d
    return _STANDARD_PIN_D[-1]


# ─────────────────────────────────────────────────────────────────────────────
# GimbalSpec — all geometry and load data in one dataclass
# ─────────────────────────────────────────────────────────────────────────────

@dataclasses.dataclass
class GimbalSpec:
    """Complete specification for a universal-joint gimbal mount."""

    # Position
    gimbal_y_mm: float          # world-Y of gimbal pivot plane
    gimbal_angle_max_deg: float # maximum gimbal half-angle, °

    # Inner trunnion (part of engine, on X and Z axes)
    trunnion_pin_d_mm:   float  # pivot pin diameter
    trunnion_pin_l_mm:   float  # pin length across gimbal ring (bearing span)
    trunnion_boss_od_mm: float  # boss outer diameter
    trunnion_boss_h_mm:  float  # boss axial height (Y-direction), mm
    trunnion_reach_mm:   float  # radial reach = distance from jacket OD to boss outer face

    # Actuator attachment lugs (×4, at 45°/135°/225°/315°)
    lug_d_mm:      float  # lug cylinder outer diameter
    lug_pin_d_mm:  float  # actuator attachment pin bore diameter
    lug_reach_mm:  float  # radial reach from jacket OD to lug centre
    lug_y_offset_mm: float  # axial offset from gimbal plane (can be 0)

    # Outer gimbal ring
    ring_id_mm:          float  # inner diameter (clears engine jacket)
    ring_od_mm:          float  # outer diameter
    ring_h_mm:           float  # axial height
    ring_wall_mm:        float  # radial wall thickness
    outer_trunnion_d_mm: float  # outer trunnion diameter (ring → vehicle attachment)

    # Loads
    F_thrust_N:      float  # design thrust
    F_actuator_N:    float  # required actuator force (single actuator, each axis)
    moment_arm_mm:   float  # actuator moment arm from pivot centre to lug pin
    L_cm_mm:         float  # gimbal-plane-to-nozzle-exit distance

    # Safety factors achieved
    SF_trunnion: float  # inner trunnion pin in double shear
    SF_lug:      float  # actuator lug pin in single shear


# ─────────────────────────────────────────────────────────────────────────────
# GimbalMountDesign — stateless designer
# ─────────────────────────────────────────────────────────────────────────────

class GimbalMountDesign:
    """
    Size a universal-joint gimbal mount from thrust and geometry.

    Parameters
    ----------
    jacket_or_mm : float
        Engine outer radius (cooling jacket OD / 2), mm.
    thrust_N : float
        Maximum design thrust, N.
    gimbal_angle_deg : float
        Maximum gimbal half-angle, degrees.  Default 7.5°.
    gimbal_y_mm : float
        World-Y position of the gimbal pivot plane.  Default: 0.0 (caller
        should override with eg.chamber_cy or similar).
    engine_cg_to_exit_mm : float
        Axial distance from the gimbal plane to the nozzle exit (where
        the thrust vector is effectively applied), mm.  Used to compute
        the actuator force.  Default 200 mm.
    pin_material : str
        Trunnion / lug pin material.  Default "A4-80" stainless.
    housing_material : str
        Gimbal ring and boss material key.  Default "CuCrZr".
    SF_target : float
        Required safety factor against pin yield.  Default 3.0.
    min_wall_mm : float
        Minimum wall / boss thickness (printability floor), mm.  Default 1.5.
    """

    def __init__(
        self,
        jacket_or_mm:          float,
        thrust_N:              float,
        gimbal_angle_deg:      float = 7.5,
        gimbal_y_mm:           float = 0.0,
        engine_cg_to_exit_mm:  float = 200.0,
        pin_material:          str   = "A4-80",
        housing_material:      str   = "CuCrZr",
        SF_target:             float = 3.0,
        min_wall_mm:           float = 1.5,
    ):
        self.jacket_or    = jacket_or_mm
        self.thrust       = thrust_N
        self.alpha        = gimbal_angle_deg
        self.gimbal_y     = gimbal_y_mm
        self.L_cm         = engine_cg_to_exit_mm
        self.sigma_pin    = _PIN_MATERIAL_SY.get(pin_material, 600e6)
        self.sigma_hs     = _HOUSING_MATERIAL_SY.get(housing_material, _HOUSING_SY_DEFAULT)
        self.SF           = SF_target
        self.min_wall     = min_wall_mm

    # ── Main design method ────────────────────────────────────────────────────

    def design(self) -> GimbalSpec:
        """Return a fully-sized GimbalSpec."""

        F_T   = self.thrust
        alpha = math.radians(self.alpha)

        # ── 1 · Inner trunnion pin (double shear) ─────────────────────────────
        # τ_yield (Von Mises): σ_y / √3
        tau_yield     = self.sigma_pin / math.sqrt(3.0)
        tau_allow     = tau_yield / self.SF    # design allowable (includes SF)
        # Double shear: F = 2 × A × τ_allow
        A_min_shear   = F_T / (2.0 * tau_allow)   # one shear plane at allowable
        d_pin_min     = math.sqrt(4.0 * A_min_shear / math.pi) * 1e3   # mm
        d_pin         = _next_standard_pin(d_pin_min)

        # Achieved safety factor: SF = τ_yield / τ_applied
        A_actual      = math.pi / 4.0 * (d_pin * 1e-3) ** 2
        tau_applied   = F_T / (2.0 * A_actual)
        SF_trun       = tau_yield / tau_applied

        # ── 2 · Trunnion boss geometry ────────────────────────────────────────
        # The boss is a radial cylinder (axis ⊥ engine axis) with a bore for
        # the pin.  boss_od is the OUTER diameter of that cylinder.
        # Wall thickness around pin = (boss_od - d_pin) / 2 ≥ min_wall
        boss_od       = max(3.0 * d_pin, d_pin + 2 * self.min_wall * 3)
        boss_od       = max(boss_od, 8.0)           # 8 mm absolute minimum

        # boss_h: axial collar thickness along engine Y-axis (gives shear bearing depth)
        boss_h        = max(1.5 * d_pin, 8.0)       # mm

        # boss_reach: how far the boss cylinder extends beyond the jacket OD on each side
        trun_reach    = max(boss_od, 10.0)           # at least one boss-diameter protrusion

        # Pin length = jacket OD + reaches on both sides  (spans whole engine + protrusion)
        pin_length    = self.jacket_or * 2.0 + 2.0 * trun_reach + 4.0   # mm

        # ── 3 · Actuator force (moment balance) ──────────────────────────────
        # Moment about trunnion pin = F_T × sin(α) × L_cm
        M_gimbal      = F_T * math.sin(alpha) * (self.L_cm * 1e-3)   # N·m
        # Lug moment arm from trunnion axis (jacket OD + lug reach + lug_d/2)
        # Initial estimate: lug_reach ≈ d_pin * 1.5
        lug_reach_est = max(d_pin * 1.5, 8.0)      # mm
        lug_d_est     = max(d_pin * 2.0, 8.0)      # mm
        r_lug_est     = (self.jacket_or + lug_reach_est + lug_d_est * 0.5) * 1e-3   # m
        F_act         = M_gimbal / r_lug_est
        # Add safety factor for acceleration and dynamic loads
        F_act_design  = F_act * 1.5

        # ── 4 · Actuator lug pin (single shear) ──────────────────────────────
        A_lug_min     = F_act_design / tau_allow
        d_lug_min     = math.sqrt(4.0 * A_lug_min / math.pi) * 1e3   # mm
        d_lug_pin     = _next_standard_pin(d_lug_min)
        A_lug_actual  = math.pi / 4.0 * (d_lug_pin * 1e-3) ** 2
        tau_lug_appl  = F_act_design / A_lug_actual
        SF_lug        = tau_yield / tau_lug_appl

        # Lug cylinder geometry: outer Ø ≥ 2.5× lug pin diameter
        lug_d         = max(2.5 * d_lug_pin, 8.0)   # mm
        lug_reach     = max(d_lug_pin * 1.5, 6.0)    # mm radial reach from jacket OD

        # Refined actuator moment arm with actual lug geometry
        r_lug_actual  = (self.jacket_or + lug_reach + lug_d * 0.5) * 1e-3   # m
        F_act_refined = M_gimbal / r_lug_actual
        moment_arm    = r_lug_actual * 1e3            # mm

        # ── 5 · Outer gimbal ring ──────────────────────────────────────────────
        ring_clearance  = 2.0                         # mm gap between jacket and ring ID
        ring_id         = self.jacket_or * 2.0 + ring_clearance * 2
        ring_wall       = max(3.0 * d_pin, 6.0)       # mm
        outer_trun_d    = _next_standard_pin(d_pin)   # same as inner (symmetric load)
        ring_od         = ring_id + 2.0 * ring_wall + outer_trun_d
        ring_h          = boss_h + 4.0                 # mm (clears boss + 2mm each side)

        return GimbalSpec(
            gimbal_y_mm          = self.gimbal_y,
            gimbal_angle_max_deg = self.alpha,
            trunnion_pin_d_mm    = d_pin,
            trunnion_pin_l_mm    = pin_length,
            trunnion_boss_od_mm  = boss_od,
            trunnion_boss_h_mm   = boss_h,
            trunnion_reach_mm    = trun_reach,
            lug_d_mm             = lug_d,
            lug_pin_d_mm         = d_lug_pin,
            lug_reach_mm         = lug_reach,
            lug_y_offset_mm      = 0.0,
            ring_id_mm           = ring_id,
            ring_od_mm           = ring_od,
            ring_h_mm            = ring_h,
            ring_wall_mm         = ring_wall,
            outer_trunnion_d_mm  = outer_trun_d,
            F_thrust_N           = F_T,
            F_actuator_N         = F_act_refined,
            moment_arm_mm        = moment_arm,
            L_cm_mm              = self.L_cm,
            SF_trunnion          = SF_trun,
            SF_lug               = SF_lug,
        )

    # ── Reporting ──────────────────────────────────────────────────────────────

    @staticmethod
    def print_summary(spec: GimbalSpec) -> None:
        """Print a formatted gimbal mount design summary."""
        bar = "─" * 72
        print(f"\n{bar}")
        print(f"  Gimbal Mount Design  (±{spec.gimbal_angle_max_deg:.1f}°)")
        print(bar)
        print(f"  Gimbal plane          : Y = {spec.gimbal_y_mm:.1f} mm")
        print(f"  Thrust                : {spec.F_thrust_N:.0f} N")
        print(f"  Actuator force        : {spec.F_actuator_N:.0f} N  "
              f"(moment arm {spec.moment_arm_mm:.1f} mm, "
              f"L_cm = {spec.L_cm_mm:.0f} mm)")
        print(f"")
        print(f"  Inner trunnion pin    : Ø{spec.trunnion_pin_d_mm:.1f} mm  "
              f"(double shear, SF = {spec.SF_trunnion:.1f}×  "
              f"{'✓' if spec.SF_trunnion >= 3.0 else '⚠ < 3×'})")
        print(f"  Trunnion boss         : Ø{spec.trunnion_boss_od_mm:.1f} mm  "
              f"h = {spec.trunnion_boss_h_mm:.1f} mm  "
              f"reach = {spec.trunnion_reach_mm:.1f} mm beyond jacket OD")
        print(f"  Pin length            : {spec.trunnion_pin_l_mm:.1f} mm")
        print(f"")
        print(f"  Actuator lug pin      : Ø{spec.lug_pin_d_mm:.1f} mm  "
              f"(single shear, SF = {spec.SF_lug:.1f}×  "
              f"{'✓' if spec.SF_lug >= 3.0 else '⚠ < 3×'})")
        print(f"  Lug boss              : Ø{spec.lug_d_mm:.1f} mm  "
              f"reach = {spec.lug_reach_mm:.1f} mm beyond jacket OD  "
              f"(×4 at ±45° from trunnions)")
        print(f"")
        print(f"  Gimbal ring (outer)   : ID = {spec.ring_id_mm:.1f} mm  "
              f"OD = {spec.ring_od_mm:.1f} mm  "
              f"h = {spec.ring_h_mm:.1f} mm")
        print(f"  Outer trunnion pins   : Ø{spec.outer_trunnion_d_mm:.1f} mm  "
              f"(×2, orthogonal to inner trunnions)")
        print(bar)
