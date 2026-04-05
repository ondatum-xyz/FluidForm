"""
flange_design.py — Physics-based bolted-flange design for rocket engine joints.

Given a bore radius and chamber pressure the module sizes:

  1. Pressure end force
       F_end = P_c × π × r_bore²

  2. Bolt specification (metric M-series, ISO 898)
       Minimum bolt size that achieves the required safety factor:
           SF = σ_y × A_minor × N_bolts × η_joint / F_end   ≥   SF_target
       where η_joint = 0.75 accounts for preload scatter and tightening losses.

  3. Number of bolts
       N_bolts = max(4, ceil(360 / max_bolt_pitch_deg)), rounded to multiple of 4.

  4. Bolt-circle radius
       r_bc = r_bore + oring_groove_r_offset + edge_clearance + d_bolt/2
       ensuring the O-ring groove and bolts do not interfere.

  5. Flange outer diameter
       OD = r_bc + d_bolt + edge_margin   (both sides symmetric)

  6. Flange thickness  (simplified ring-plate bending check)
       t ≥ max(
             3 × d_bolt,                                    # rule-of-thumb
             sqrt(6×F_end×(r_bc−r_bore) / (π×(r_bc+r_bore)×σ_allow))
           )

  7. O-ring groove (AS568 static face-seal geometry)
       Cross-section diameter CS chosen by bore size:
           bore Ø ≤ 50 mm  → CS = 1.78 mm
           bore Ø ≤ 100 mm → CS = 2.62 mm
           bore Ø ≤ 200 mm → CS = 3.53 mm
           bore Ø >  200 mm → CS = 5.33 mm
       Groove depth  = 0.74 × CS  (25 % squeeze for static seal)
       Groove width  = 1.55 × CS  (nominal ~1.5× per AS568 table)
       Groove radius = r_bore + CS × 0.5 + 0.3 mm clearance

  8. Counterbore for bolt head (ISO 6580 cap-screw head dimensions)
       Counterbore Ø = head_across_flats × 1.08
       Counterbore depth = head_height + 0.5 mm

Classes
-------
BoltSeries
    Named tuple holding one metric bolt's dimensions.
FlangeSpec
    Dataclass with all computed flange parameters (geometry + loads).
BoltedFlangeDesign
    Stateless helper; call .design() to get a FlangeSpec.
"""

from __future__ import annotations

import math
import dataclasses
from typing import Optional


# ─────────────────────────────────────────────────────────────────────────────
# Metric bolt data (ISO 898 coarse-thread series)
# (label, nominal_d_mm, minor_d_mm, head_across_flats_mm, head_height_mm)
# ─────────────────────────────────────────────────────────────────────────────

_METRIC_BOLTS = [
    ("M2",    2.0,  1.567,  3.2,  2.0),
    ("M2.5",  2.5,  2.013,  4.0,  2.5),
    ("M3",    3.0,  2.459,  5.5,  3.0),
    ("M4",    4.0,  3.382,  7.0,  4.0),
    ("M5",    5.0,  4.334,  8.5,  5.0),
    ("M6",    6.0,  5.117, 10.0,  6.0),
    ("M8",    8.0,  6.647, 13.0,  8.0),
    ("M10",  10.0,  8.376, 16.0, 10.0),
    ("M12",  12.0, 10.106, 18.0, 12.0),
]

# Bolt material yield strengths, Pa
_BOLT_MATERIAL_SY = {
    "A2-70":      450e6,   # ISO 3506 A2-70 stainless (standard)
    "A4-80":      600e6,   # ISO 3506 A4-80 stainless (high-strength)
    "8.8":        660e6,   # ISO 898 class 8.8 carbon steel
    "Inconel718": 1034e6,  # Inconel 718 (extreme temperature)
}

# Flange material yield strength (for bending check); keyed to WALL_MATERIAL
_FLANGE_MATERIAL_SY = {
    "CuCrZr":      517e6,   # CuCrZr aged
    "Al6061_T6":   276e6,
    "Al7075_T6":   503e6,
    "Inconel_625": 517e6,
}
_FLANGE_MATERIAL_SY_DEFAULT = 300e6   # conservative fall-back


# ─────────────────────────────────────────────────────────────────────────────
# O-ring cross-section table (AS568 / ISO 3601 face-seal)
# (max_bore_od_mm, cs_mm)  — select first entry where bore_od ≤ max_bore_od
# ─────────────────────────────────────────────────────────────────────────────
_ORING_CS = [
    (50.0,  1.78),
    (100.0, 2.62),
    (200.0, 3.53),
    (1e9,   5.33),
]


# ─────────────────────────────────────────────────────────────────────────────
# FlangeSpec  — all geometry + load bookkeeping in one dataclass
# ─────────────────────────────────────────────────────────────────────────────

@dataclasses.dataclass
class FlangeSpec:
    """Complete specification for one bolted flange joint."""

    label: str

    # Sealing interface
    bore_r_mm:         float   # bore radius being sealed, mm
    P_seal_Pa:         float   # sealed pressure, Pa

    # Bolt pattern
    N_bolts:           int     # number of bolts
    bolt_label:        str     # "M3", "M4", …
    bolt_d_mm:         float   # nominal bolt diameter, mm
    bolt_minor_d_mm:   float   # minor (stress) diameter, mm
    bolt_circle_r_mm:  float   # bolt-circle radius, mm

    # Counterbore for bolt head (cap-screw)
    counterbore_d_mm:     float   # counterbore diameter, mm
    counterbore_depth_mm: float   # counterbore depth, mm

    # Flange body
    flange_t_mm:       float   # flange thickness, mm
    flange_od_mm:      float   # flange outer diameter (= 2 × r_outer), mm

    # Alignment pins (at 45° offset from bolt circle, half count)
    N_pins:            int     # number of alignment pins
    pin_d_mm:          float   # pin diameter, mm

    # O-ring groove (face seal)
    oring_cs_mm:          float  # cross-section diameter, mm
    oring_groove_r_mm:    float  # groove centreline radius, mm
    oring_groove_d_mm:    float  # groove depth, mm
    oring_groove_w_mm:    float  # groove width, mm

    # Load verification
    F_end_kN:          float   # pressure end force, kN
    F_bolt_req_kN:     float   # required force per bolt (F_end×SF/N), kN
    SF_achieved:       float   # actual bolt safety factor
    flange_t_bending_mm: float # minimum thickness from bending check, mm


# ─────────────────────────────────────────────────────────────────────────────
# BoltedFlangeDesign  — stateless designer
# ─────────────────────────────────────────────────────────────────────────────

class BoltedFlangeDesign:
    """
    Size a bolted flange joint from pressure and geometry.

    Parameters
    ----------
    bore_r_mm : float
        Radius of the bore being sealed (inner edge of flange), mm.
    P_seal_Pa : float
        Sealed (internal) pressure, Pa.
    label : str
        Human-readable name for reporting (e.g. "injector-end").
    bolt_material : str
        Key into _BOLT_MATERIAL_SY.  Default "A2-70" (304 SS stainless).
    flange_material : str
        Key into _FLANGE_MATERIAL_SY.  Default fall-back if key not found.
    SF_target : float
        Required bolt safety factor against yield.  Default 3.0.
    max_bolt_pitch_deg : float
        Maximum arc spacing between adjacent bolts, degrees.  Default 60°
        (ensures sealing load is well distributed).
    min_bolts : int
        Absolute minimum number of bolts.  Default 4.
    """

    def __init__(
        self,
        bore_r_mm:          float,
        P_seal_Pa:          float,
        label:              str   = "flange",
        bolt_material:      str   = "A2-70",
        flange_material:    str   = "CuCrZr",
        SF_target:          float = 3.0,
        max_bolt_pitch_deg: float = 60.0,
        min_bolts:          int   = 4,
        F_external_N:       float = 0.0,
    ):
        self.bore_r       = bore_r_mm
        self.P_seal       = P_seal_Pa
        self.label        = label
        self.sigma_bolt   = _BOLT_MATERIAL_SY.get(bolt_material, 450e6)
        self.sigma_flange = _FLANGE_MATERIAL_SY.get(
            flange_material, _FLANGE_MATERIAL_SY_DEFAULT
        )
        self.SF_target    = SF_target
        self.max_pitch    = max_bolt_pitch_deg
        self.min_bolts    = min_bolts
        self.F_external   = F_external_N   # additional axial load (thrust, mounting)

    # ── Primary design entry point ─────────────────────────────────────────

    def design(self) -> FlangeSpec:
        """Compute and return a fully-sized FlangeSpec."""

        bore_r   = self.bore_r        # mm
        bore_d   = 2.0 * bore_r

        # 1 · Total axial load: pressure end force + any external load (thrust, etc.)
        F_pressure_N = self.P_seal * math.pi * (bore_r * 1e-3) ** 2
        F_end_N      = F_pressure_N + self.F_external
        F_end_kN     = F_end_N * 1e-3

        # 2 · Number of bolts (round to multiple of 4, ≥ min_bolts)
        n_min    = math.ceil(360.0 / self.max_pitch)
        n_raw    = max(self.min_bolts, n_min)
        N_bolts  = int(math.ceil(n_raw / 4.0)) * 4   # round up to multiple of 4

        # 3 · Choose smallest metric bolt achieving SF ≥ SF_target
        eta_joint = 0.75   # preload efficiency (accounts for tightening scatter)
        chosen_bolt = None
        for row in _METRIC_BOLTS:
            label_b, d_nom, d_minor, head_af, head_h = row
            A_minor = math.pi / 4.0 * (d_minor * 1e-3) ** 2
            SF = (self.sigma_bolt * A_minor * N_bolts * eta_joint) / max(F_end_N, 1.0)
            if SF >= self.SF_target:
                chosen_bolt = row
                SF_achieved = SF
                break
        # Fall back to largest available if nothing fits
        if chosen_bolt is None:
            chosen_bolt = _METRIC_BOLTS[-1]
            label_b, d_nom, d_minor, head_af, head_h = chosen_bolt
            A_minor     = math.pi / 4.0 * (d_minor * 1e-3) ** 2
            SF_achieved = (self.sigma_bolt * A_minor * N_bolts * eta_joint) / max(F_end_N, 1.0)
        else:
            label_b, d_nom, d_minor, head_af, head_h = chosen_bolt

        # Required per-bolt force
        F_bolt_req_kN = F_end_kN * self.SF_target / N_bolts

        # 4 · O-ring groove (face-seal, AS568)
        cs_mm = next(cs for max_d, cs in _ORING_CS if bore_d <= max_d)
        groove_d_mm = 0.74  * cs_mm   # groove depth  (25% squeeze)
        groove_w_mm = 1.55  * cs_mm   # groove width
        # Groove centreline just outside the bore, with a small land
        groove_r_mm = bore_r + 0.4 + cs_mm * 0.5

        # 5 · Bolt-circle radius
        #     Must clear: o-ring groove OD + edge_to_oring + bolt clearance
        oring_od_r   = groove_r_mm + cs_mm * 0.5 + 0.5   # outer edge of groove
        r_bc         = oring_od_r + d_nom * 1.5            # 1.5×d_bolt clearance
        r_bc         = max(r_bc, bore_r + d_nom * 3.0)     # sanity floor

        # 6 · Flange outer radius
        edge_margin  = max(d_nom, 3.0)     # wall thickness outside bolt circle
        r_outer      = r_bc + d_nom * 0.5 + edge_margin
        flange_od_mm = 2.0 * r_outer

        # 7 · Flange thickness
        #     (a) empirical rule: 3× bolt diameter
        t_empirical = 3.0 * d_nom
        #     (b) ring-plate bending under bolt clamping load
        #         simplified: treat as cantilever ring loaded at bolt circle
        sigma_allow = self.sigma_flange / 2.5   # allowable bending stress
        moment_arm  = max(r_bc - bore_r, 1.0) * 1e-3   # m
        ring_perim  = math.pi * (r_bc + bore_r) * 1e-3  # m (average circumference)
        t_bending_m = math.sqrt(
            6.0 * F_end_N * moment_arm / max(ring_perim * sigma_allow, 1.0)
        )
        t_bending   = t_bending_m * 1e3   # → mm
        flange_t    = max(t_empirical, t_bending, 4.0)   # 4mm absolute minimum

        # 8 · Counterbore (ISO 6580 cap-screw head)
        cb_d     = head_af * 1.08         # 8% clearance around head
        cb_depth = head_h + 0.5           # +0.5mm clearance below head face

        # 9 · Alignment pins (N/2 pins at 45° offset from bolts, Ø 1.5 mm or bolt/3)
        N_pins  = max(2, N_bolts // 4)
        pin_d   = max(1.5, round(d_nom / 3.0 * 2) / 2)   # nearest 0.5 mm

        return FlangeSpec(
            label               = self.label,
            bore_r_mm           = bore_r,
            P_seal_Pa           = self.P_seal,
            N_bolts             = N_bolts,
            bolt_label          = label_b,
            bolt_d_mm           = d_nom,
            bolt_minor_d_mm     = d_minor,
            bolt_circle_r_mm    = r_bc,
            counterbore_d_mm    = cb_d,
            counterbore_depth_mm = cb_depth,
            flange_t_mm         = flange_t,
            flange_od_mm        = flange_od_mm,
            N_pins              = N_pins,
            pin_d_mm            = pin_d,
            oring_cs_mm         = cs_mm,
            oring_groove_r_mm   = groove_r_mm,
            oring_groove_d_mm   = groove_d_mm,
            oring_groove_w_mm   = groove_w_mm,
            F_end_kN            = F_end_kN,
            F_bolt_req_kN       = F_bolt_req_kN,
            SF_achieved         = SF_achieved,
            flange_t_bending_mm = t_bending,
        )

    # ── Reporting ──────────────────────────────────────────────────────────

    @staticmethod
    def print_summary(spec: FlangeSpec) -> None:
        """Print a human-readable design summary for one FlangeSpec."""
        bar = "─" * 72
        print(f"\n{bar}")
        print(f"  Flange Design — {spec.label}")
        print(bar)
        print(f"  Bore Ø              : {spec.bore_r_mm * 2:.1f} mm")
        print(f"  Sealed pressure     : {spec.P_seal_Pa / 1e6:.2f} MPa")
        print(f"  Pressure end force  : {spec.F_end_kN:.2f} kN")
        print(f"")
        print(f"  Bolt pattern        : {spec.N_bolts}× {spec.bolt_label}  "
              f"(Ø{spec.bolt_d_mm:.1f} nom, Ø{spec.bolt_minor_d_mm:.3f} minor)")
        print(f"  Bolt circle radius  : {spec.bolt_circle_r_mm:.1f} mm")
        print(f"  Per-bolt force req  : {spec.F_bolt_req_kN:.2f} kN")
        print(f"  Safety factor       : {spec.SF_achieved:.1f}×  "
              f"{'✓' if spec.SF_achieved >= 3.0 else '⚠ < 3×'}")
        print(f"  Counterbore         : Ø{spec.counterbore_d_mm:.1f} mm  "
              f"× {spec.counterbore_depth_mm:.1f} mm deep")
        print(f"")
        print(f"  Alignment pins      : {spec.N_pins}× Ø{spec.pin_d_mm:.1f} mm")
        print(f"")
        print(f"  O-ring groove       : CS = {spec.oring_cs_mm:.2f} mm  "
              f"(r = {spec.oring_groove_r_mm:.1f} mm, "
              f"d = {spec.oring_groove_d_mm:.2f} mm deep, "
              f"w = {spec.oring_groove_w_mm:.2f} mm wide)")
        print(f"")
        print(f"  Flange OD           : {spec.flange_od_mm:.1f} mm")
        print(f"  Flange thickness    : {spec.flange_t_mm:.1f} mm  "
              f"(bending: {spec.flange_t_bending_mm:.1f} mm, "
              f"empirical: {3.0 * spec.bolt_d_mm:.1f} mm)")
        print(bar)
