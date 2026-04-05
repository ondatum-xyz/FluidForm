"""
EngineGeometry — derived dimensional data for the rocket engine assembly.

``EngineGeometry.from_physics()`` converts raw physics outputs (NozzleDesign,
optimised design variables, injector diameters) into all mm-scale dimensions
consumed by the geometry builders, plus printability pre-checks.
"""

from __future__ import annotations
import math
import dataclasses
from typing import Optional, Any


# Printability thresholds (mm) for common technologies
MIN_WALL_FDM  = 0.4   # FDM / FFF extrusion
MIN_WALL_SLA  = 0.2   # SLA / MSLA resin
MIN_WALL_SLM  = 0.3   # Selective laser melting (metal)


@dataclasses.dataclass
class EngineGeometry:
    """
    All derived geometry dimensions for the 1 kN engine assembly (mm).

    Attributes are split into three groups:
    • Bore / nozzle  — radii and axial extents from the physics profile
    • Wall / jacket  — structural and channel dimensions
    • Assembly       — chamber position, flanges, inlets, plate
    """

    # ── Bore & nozzle ─────────────────────────────────────────────────────────
    r_ch_mm:      float   # combustion-chamber bore radius
    r_throat_mm:  float   # nozzle throat radius
    r_exit_mm:    float   # nozzle exit radius
    z_min_mm:     float   # most-upstream profile z (< 0, chamber-end side)
    z_max_mm:     float   # most-downstream profile z (> 0, exit-plane side)

    # ── Wall & cooling jacket ─────────────────────────────────────────────────
    wall_mm:        float   # structural wall thickness (inner liner)
    ch_w_mm:        float   # cooling-channel width
    ch_h_mm:        float   # cooling-channel height (radial depth)
    n_channels:     int     # number of helical cooling channels
    jacket_or:      float   # jacket outer radius = r_ch + wall + ch_h + wall
    channel_r:      float   # channel centreline radius
    channel_pitch:  float   # helix axial pitch
    channel_tube:   float   # helix tube radius (≈ ½ smaller channel dim)
    land_width_mm:  float   # circumferential land between adjacent channels

    # ── Injector orifices ─────────────────────────────────────────────────────
    d_ox_mm:   float   # oxidiser orifice diameter
    d_fuel_mm: float   # fuel orifice diameter
    n_ox:      int     # number of oxidiser orifices
    n_fuel:    int     # number of fuel orifices

    # ── Assembly positions ────────────────────────────────────────────────────
    THROAT_Y:     float   # world-Y of throat (fixed scene reference)
    chamber_h_mm: float   # cylindrical chamber section height
    chamber_cy:   float   # chamber section centre Y
    jacket_top_y: float   # Y of top of cooling jacket
    jacket_bot_y: float   # Y of bottom of cooling jacket

    # Injector plate
    PLATE_THICK:  float   # injector plate thickness
    inj_plate_y:  float   # injector plate centre Y
    inj_flange_y: float   # chamber-injector flange face Y

    # Nozzle-exit flange
    exit_y:        float   # nozzle exit plane Y
    exit_flange_r: float   # exit flange outer radius

    # Propellant inlet ports
    inlet_tube_r: float   # port bore radius
    ox_port_y:    float   # oxidiser port axial centre Y
    fuel_port_y:  float   # fuel port axial centre Y

    # Flanges
    inj_flange_r: float   # injector-end flange outer radius
    INFL_THICK:   float = 8.0
    EXFL_THICK:   float = 8.0

    # ── Flange design specs (optional — set by from_physics when P_chamber available) ─
    inj_flange_spec:  Optional[Any] = None   # FlangeSpec for chamber-injector joint
    exit_flange_spec: Optional[Any] = None   # FlangeSpec for nozzle-exit joint

    # ── Build-direction adaptation ─────────────────────────────────────────────
    build_plate:             Optional[Any] = None   # BuildPlate instance, if provided
    use_axial_channels:      bool          = False  # True → use AxialChannelPattern
    channel_n_turns:         float         = 1.0    # helix turns per channel
    channel_pitch_angle_deg: float         = 0.0   # helix pitch angle from horizontal
    channel_adjustment_note: str           = ""    # human-readable optimisation note

    # ── Factory ───────────────────────────────────────────────────────────────

    @classmethod
    def from_physics(
        cls,
        nd,                    # NozzleDesign instance
        design,                # OptimisationResult
        d_ox: float,           # oxidiser orifice diameter, m
        d_fuel: float,         # fuel orifice diameter, m
        n_ox: int = 30,
        n_fuel: int = 30,
        THROAT_Y: float = 80.0,
        PLATE_THICK: float = 12.0,
        INFL_THICK: float = 8.0,
        EXFL_THICK: float = 8.0,
        build_plate=None,      # optional BuildPlate for cooling-channel optimisation
        thrust_N: float = 0.0, # design thrust (N) — used for exit-flange sizing
        wall_material: str = "CuCrZr",  # flange material key for flange_design
    ) -> "EngineGeometry":
        S = 1000.0   # m → mm

        # Bore
        r_ch_mm     = nd.r_chamber * S
        r_throat_mm = nd.r_throat  * S
        r_exit_mm   = nd.r_exit    * S

        bore_profile = nd.full_profile()
        z_min_mm = min(z for _, z in bore_profile) * S
        z_max_mm = max(z for _, z in bore_profile) * S

        # Wall / jacket
        wall_mm   = design.wall_thick_mm
        ch_w_mm   = design.channel_width_mm
        ch_h_mm   = design.channel_height_mm
        n_ch      = int(design.n_channels)

        jacket_or     = r_ch_mm + wall_mm + ch_h_mm + wall_mm
        channel_r     = r_ch_mm + wall_mm + ch_h_mm * 0.5
        channel_pitch_turns = max(1, n_ch // 4)

        # Assembly
        chamber_h_mm  = abs(z_min_mm) * 0.80
        chamber_cy    = THROAT_Y + z_min_mm - chamber_h_mm * 0.5
        channel_pitch = chamber_h_mm / channel_pitch_turns
        channel_tube  = min(ch_w_mm, ch_h_mm) * 0.45

        # ── Build-direction cooling-channel optimisation ──────────────────────
        use_axial_channels      = False
        channel_n_turns         = float(channel_pitch_turns)
        channel_pitch_angle_deg = math.degrees(
            math.atan2(channel_pitch, 2.0 * math.pi * (r_ch_mm + wall_mm + ch_h_mm * 0.5))
        )
        channel_adjustment_note = ""

        if build_plate is not None:
            _bp = build_plate.optimal_channel_params(
                channel_radius  = r_ch_mm + wall_mm + ch_h_mm * 0.5,
                chamber_height  = chamber_h_mm,
                n_channels      = n_ch,
            )
            channel_pitch           = _bp["pitch"]
            channel_n_turns         = _bp["n_turns"]
            channel_pitch_angle_deg = _bp["pitch_angle_deg"]
            use_axial_channels      = _bp["use_axial"]
            channel_adjustment_note = _bp["adjustment_note"]

        # Land width (circumferential gap between adjacent channel tubes)
        land_width_mm = (2.0 * math.pi * channel_r / n_ch) - (channel_tube * 2.0)

        # Jacket axial extents
        jacket_top_y = chamber_cy + chamber_h_mm * 0.47
        jacket_bot_y = chamber_cy - chamber_h_mm * 0.47

        # Injector plate
        inj_plate_y  = chamber_cy - chamber_h_mm * 0.5 - PLATE_THICK * 0.5 - 1.5
        inj_flange_y = chamber_cy - chamber_h_mm * 0.5

        # Nozzle exit
        exit_y        = z_max_mm + THROAT_Y
        exit_flange_r = r_exit_mm + (r_exit_mm - r_throat_mm) * 0.35 + 6.0

        # Inlet ports — bore radius scales with sqrt(mass flow)
        inlet_tube_r = max(5.0, math.sqrt(nd.mass_flow) * 18.0) / 2.0
        ox_port_y    = chamber_cy + chamber_h_mm * 0.25
        fuel_port_y  = chamber_cy - chamber_h_mm * 0.25

        inj_flange_r = jacket_or + 4.0   # fallback; overridden by flange_design below

        # ── Physics-based flange sizing ───────────────────────────────────────
        _inj_flange_spec  = None
        _exit_flange_spec = None
        try:
            from fluidform.Physics.flange_design import BoltedFlangeDesign
            P_c = design.P_chamber_MPa * 1e6

            _inj_fd = BoltedFlangeDesign(
                bore_r_mm       = r_ch_mm,
                P_seal_Pa       = P_c,
                label           = "injector-end",
                flange_material = wall_material,
            )
            _inj_flange_spec = _inj_fd.design()
            inj_flange_r = _inj_flange_spec.flange_od_mm * 0.5
            INFL_THICK   = _inj_flange_spec.flange_t_mm

            # Exit flange: exit pressure ≈ 1 atm (sea-level nozzle), plus thrust
            _exit_fd = BoltedFlangeDesign(
                bore_r_mm       = r_exit_mm,
                P_seal_Pa       = 101325.0,
                label           = "nozzle-exit",
                flange_material = wall_material,
                F_external_N    = thrust_N,
            )
            _exit_flange_spec  = _exit_fd.design()
            exit_flange_r      = _exit_flange_spec.flange_od_mm * 0.5
            EXFL_THICK         = _exit_flange_spec.flange_t_mm
        except Exception:
            pass   # fall back to hardcoded values if Physics not available

        return cls(
            r_ch_mm=r_ch_mm, r_throat_mm=r_throat_mm, r_exit_mm=r_exit_mm,
            z_min_mm=z_min_mm, z_max_mm=z_max_mm,
            wall_mm=wall_mm, ch_w_mm=ch_w_mm, ch_h_mm=ch_h_mm,
            n_channels=n_ch, jacket_or=jacket_or,
            channel_r=channel_r, channel_pitch=channel_pitch,
            channel_tube=channel_tube, land_width_mm=land_width_mm,
            d_ox_mm=d_ox * 1000.0, d_fuel_mm=d_fuel * 1000.0,
            n_ox=n_ox, n_fuel=n_fuel,
            THROAT_Y=THROAT_Y, chamber_h_mm=chamber_h_mm, chamber_cy=chamber_cy,
            jacket_top_y=jacket_top_y, jacket_bot_y=jacket_bot_y,
            PLATE_THICK=PLATE_THICK, inj_plate_y=inj_plate_y,
            inj_flange_y=inj_flange_y,
            exit_y=exit_y, exit_flange_r=exit_flange_r,
            inlet_tube_r=inlet_tube_r, ox_port_y=ox_port_y,
            fuel_port_y=fuel_port_y, inj_flange_r=inj_flange_r,
            INFL_THICK=INFL_THICK, EXFL_THICK=EXFL_THICK,
            inj_flange_spec=_inj_flange_spec,
            exit_flange_spec=_exit_flange_spec,
            build_plate=build_plate,
            use_axial_channels=use_axial_channels,
            channel_n_turns=channel_n_turns,
            channel_pitch_angle_deg=channel_pitch_angle_deg,
            channel_adjustment_note=channel_adjustment_note,
        )

    # ── Printability pre-checks ───────────────────────────────────────────────

    def check_wall_thickness(self, technology: str = "FDM") -> dict:
        """
        Evaluate whether the land width between cooling channels meets the
        minimum printable wall thickness for the chosen technology.

        Parameters
        ----------
        technology : str
            "FDM", "SLA", or "SLM".

        Returns
        -------
        dict with keys: land_mm, threshold_mm, ok, recommendation
        """
        thresholds = {"FDM": MIN_WALL_FDM, "SLA": MIN_WALL_SLA, "SLM": MIN_WALL_SLM}
        threshold = thresholds.get(technology.upper(), MIN_WALL_FDM)
        ok = self.land_width_mm >= threshold

        if ok:
            rec = f"✓  {self.land_width_mm:.2f} mm land ≥ {threshold} mm ({technology} ok)"
        elif self.land_width_mm >= MIN_WALL_SLA:
            rec = (f"⚠  {self.land_width_mm:.2f} mm land < {MIN_WALL_FDM} mm FDM limit "
                   f"— use SLA/resin (min {MIN_WALL_SLA} mm)")
        else:
            rec = (f"✗  {self.land_width_mm:.2f} mm land < {MIN_WALL_SLA} mm "
                   f"— reduce N_ch or increase wall_mm")

        return {"land_mm": self.land_width_mm, "threshold_mm": threshold,
                "ok": ok, "recommendation": rec}

    def check_feature_sizes(self) -> list[dict]:
        """
        Return a list of feature-size checks (throat, channels, orifices).
        Each entry has: name, size_mm, printable_fdm, printable_sla.
        """
        features = [
            ("Throat radius",         self.r_throat_mm),
            ("Cooling channel tube Ø", self.channel_tube * 2.0),
            ("Ox orifice Ø",          self.d_ox_mm),
            ("Fuel orifice Ø",        self.d_fuel_mm),
            ("Land between channels", self.land_width_mm),
        ]
        results = []
        for name, size in features:
            results.append({
                "name":          name,
                "size_mm":       size,
                "printable_fdm": size >= MIN_WALL_FDM,
                "printable_sla": size >= MIN_WALL_SLA,
            })
        return results

    def print_feature_summary(self) -> None:
        """Print a formatted feature-size summary table."""
        print("\n  Feature-size summary:")
        print(f"  {'Feature':<30} {'Size':>8}  FDM   SLA")
        print(f"  {'─'*30}  {'─'*6}  {'─'*5} {'─'*5}")
        for f in self.check_feature_sizes():
            fdm = "  ✓ " if f["printable_fdm"] else "  ✗ "
            sla = "  ✓" if f["printable_sla"] else "  ✗"
            print(f"  {f['name']:<30} {f['size_mm']:>7.2f}  {fdm}  {sla}")
        wt = self.check_wall_thickness()
        print(f"\n  {wt['recommendation']}")
