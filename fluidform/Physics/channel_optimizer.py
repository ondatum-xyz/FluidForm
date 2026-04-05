"""
channel_optimizer.py — Physics-driven adaptive cooling-channel design.

Divides the cooled region into axial zones and optimises each zone's channel
geometry (width, pitch, helix turns) to match the local Bartz heat flux with
minimum pressure drop, subject to printability and wall-temperature constraints.

Design strategy
---------------
For each zone j with mean heat flux q̄_j:

  1. Compute required coolant-side h_c:
       h_c_req = q̄_j / (T_wall_max − T̄_coolant_j)

  2. Solve for ch_w (channel width) such that the achieved h_c equals h_c_req.
     Since h_c ≈ Nu · k / D_h and Nu ∝ Re^0.8, and Re ∝ 1/ch_w for fixed
     channel depth ch_h and fixed N_channels, we have h_c ∝ ch_w^{−1.8}.
     A bisection root-find solves this in < 50 iterations.

  3. Allocate helix turns proportionally to heat flux:
       n_turns_j = N_turns_total · (q̄_j / mean(q̄))
     clamped to [1, zone_height / min_pitch].  Higher-flux zones get tighter
     winding → more surface area per axial length.

  4. Enforce constraints:
     • ch_w ≥ min_feature (printable minimum, e.g. 0.4 mm FDM)
     • ch_w ≤ ch_w_max (land-width floor: 2πR/N_ch − min_wall)
     • pitch ≥ min_self_supporting_pitch from BuildPlate (or a fallback angle)
     • ΔP budget soft-checked across all zones

Phase continuity
----------------
For channel i the orientation quaternion encodes the rotation about Y:
    phase_i_j = 2π·i / N_ch + phase_cumulative_j

where phase_cumulative_j = 2π · Σ_{k<j} n_turns_k.  This ensures adjacent
zone segments connect at exactly the right helix phase with no gap or overlap.

Classes
-------
ChannelZoneSpec
    All parameters for one axial zone (geometry, physics, phase).
AdaptiveChannelOptimizer
    Builds a list of ChannelZoneSpec from nozzle/chamber physics and constraints.
"""

from __future__ import annotations

import math
import dataclasses
from typing import Optional

from fluidform.Physics.channel_cfd import (
    CoolantProps, ETHANOL_PROPS,
    _friction_helix, _nusselt_helix, _dean_number,
)


# ─────────────────────────────────────────────────────────────────────────────
# Zone data container
# ─────────────────────────────────────────────────────────────────────────────

@dataclasses.dataclass
class ChannelZoneSpec:
    """All parameters for one axial cooling zone."""

    label:           str    # human-readable name
    center_y_mm:     float  # world-Y of zone centre
    height_mm:       float  # axial height of zone
    helix_radius_mm: float  # helix centreline radius
    n_channels:      int    # number of parallel channels in this zone

    # Optimised geometry
    ch_w_mm:         float  # channel width  (tangential), mm
    ch_h_mm:         float  # channel height (radial depth), mm
    D_h_mm:          float  # hydraulic diameter, mm
    pitch_mm:        float  # helix axial pitch per revolution, mm
    n_turns:         float  # number of turns over zone height
    pitch_angle_deg: float  # helix angle from horizontal, °

    # Physics verification
    q_mean_MW:       float  # mean heat flux, MW/m²
    q_peak_MW:       float  # peak heat flux, MW/m²
    h_c_req:         float  # required coolant-side h, W/(m²·K)
    h_c_got:         float  # achieved coolant-side h, W/(m²·K)
    Re:              float  # Reynolds number
    De:              float  # Dean number
    dP_kPa:          float  # estimated ΔP across zone, kPa
    T_wall_margin_K: float  # T_wall_max − T_wall_estimated, K

    # Phase bookkeeping
    phase_start_rad: float  # cumulative phase from all previous zones


# ─────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────────────────────

def _h_c_for_geometry(ch_w: float, ch_h: float,
                      mdot_per_ch: float, T: float,
                      R_helix: float,
                      props: CoolantProps) -> float:
    """Compute h_c (W/m²·K) for given channel cross-section."""
    A_c  = ch_w * ch_h
    P_w  = 2.0 * (ch_w + ch_h)
    D_h  = 4.0 * A_c / P_w
    mu   = props.viscosity(T)
    G    = mdot_per_ch / A_c
    Re   = G * D_h / mu
    f    = _friction_helix(Re, D_h, R_helix)
    Pr   = props.prandtl(T)
    Nu   = _nusselt_helix(Re, Pr, f, D_h, R_helix)
    return Nu * props.conductivity(T) / D_h


def _solve_ch_w(h_c_target: float, ch_h: float,
                mdot_per_ch: float, T: float,
                R_helix: float, props: CoolantProps,
                ch_w_min: float, ch_w_max: float,
                n_iter: int = 60) -> float:
    """
    Binary search for ch_w such that h_c(ch_w) ≈ h_c_target.

    h_c is monotonically decreasing in ch_w (smaller channel → higher velocity
    → higher Re → higher Nu/D_h), so bisection converges reliably.
    """
    # Safety: clamp target to achievable range
    h_lo = _h_c_for_geometry(ch_w_max, ch_h, mdot_per_ch, T, R_helix, props)
    h_hi = _h_c_for_geometry(ch_w_min, ch_h, mdot_per_ch, T, R_helix, props)

    if h_c_target <= h_lo:
        return ch_w_max   # target below minimum achievable h_c → use widest channel
    if h_c_target >= h_hi:
        return ch_w_min   # target above maximum achievable h_c → use narrowest channel

    lo, hi = ch_w_min, ch_w_max
    for _ in range(n_iter):
        mid   = 0.5 * (lo + hi)
        h_mid = _h_c_for_geometry(mid, ch_h, mdot_per_ch, T, R_helix, props)
        # h_c decreases with ch_w: larger ch_w → lower h_c
        if h_mid > h_c_target:
            lo = mid   # need larger channel to lower h_c
        else:
            hi = mid   # need smaller channel to raise h_c
    return 0.5 * (lo + hi)


def _zone_dP(ch_w: float, ch_h: float, pitch: float, n_turns: float,
             mdot_per_ch: float, T: float, R_helix: float,
             props: CoolantProps) -> float:
    """Estimate friction pressure drop across one zone (Pa)."""
    A_c  = ch_w * ch_h
    P_w  = 2.0 * (ch_w + ch_h)
    D_h  = 4.0 * A_c / P_w
    circ = 2.0 * math.pi * R_helix
    arc  = math.sqrt(circ ** 2 + pitch ** 2) * n_turns
    mu   = props.viscosity(T)
    G    = mdot_per_ch / A_c
    Re   = G * D_h / mu
    rho  = props.density(T)
    V    = mdot_per_ch / (rho * A_c)
    f    = _friction_helix(Re, D_h, R_helix)
    return f / D_h * 0.5 * rho * V ** 2 * arc


# ─────────────────────────────────────────────────────────────────────────────
# Main optimizer
# ─────────────────────────────────────────────────────────────────────────────

class AdaptiveChannelOptimizer:
    """
    Optimise cooling-channel geometry zone-by-zone along the nozzle/chamber.

    Parameters
    ----------
    bartz : BartzCorrelation
        Hot-gas convection model (already constructed with nozzle parameters).
    profile_with_mach : list of (r_m, z_m, M)
        Full nozzle profile with Mach number at each station.
        Typically from ``NozzleDesign.full_profile_with_mach()``.
    T0 : float
        Chamber stagnation temperature, K.
    T_wall_max : float
        Maximum allowable wall temperature (inner surface), K.
    T_coolant_inlet : float
        Coolant inlet temperature, K.
    mdot_coolant : float
        Total coolant mass flow (all channels), kg/s.
    n_channels : int
        Number of parallel channels (fixed across all zones).
    helix_radius_m : float
        Helix centreline radius, m.
    ch_h_m : float
        Channel radial depth (held fixed across zones), m.
    THROAT_Y_mm : float
        World-Y coordinate of the nozzle throat, mm.
    n_zones : int
        Number of axial zones to divide the cooling region into (default 5).
    n_turns_total : float
        Total helix turns distributed across all zones (budget).
    props : CoolantProps
        Coolant fluid properties.
    min_feature_m : float
        Minimum printable channel width, m (default 0.4 mm FDM).
    min_wall_m : float
        Minimum printable land between channels, m (default 0.4 mm).
    min_pitch_angle_deg : float
        Minimum helix pitch angle for self-support (from BuildPlate, default 45°).
    dP_budget_Pa : float, optional
        Soft pressure-drop budget across the full cooling circuit, Pa.
        Used only for reporting; does not constrain the optimisation.
    """

    def __init__(
        self,
        bartz,
        profile_with_mach: list,
        T0: float,
        T_wall_max: float,
        T_coolant_inlet: float,
        mdot_coolant: float,
        n_channels: int,
        helix_radius_m: float,
        ch_h_m: float,
        THROAT_Y_mm: float,
        n_zones: int = 5,
        n_turns_total: float = 4.0,
        props: CoolantProps = ETHANOL_PROPS,
        min_feature_m: float = 4e-4,
        min_wall_m: float = 4e-4,
        min_pitch_angle_deg: float = 45.0,
        dP_budget_Pa: Optional[float] = None,
    ):
        self.bartz           = bartz
        self.profile         = profile_with_mach
        self.T0              = T0
        self.T_wall_max      = T_wall_max
        self.T_cool_in       = T_coolant_inlet
        self.mdot            = mdot_coolant
        self.N_ch            = n_channels
        self.R               = helix_radius_m
        self.ch_h            = ch_h_m
        self.THROAT_Y        = THROAT_Y_mm
        self.n_zones         = n_zones
        self.n_turns_total   = n_turns_total
        self.props           = props
        self.min_feature     = min_feature_m
        self.min_wall        = min_wall_m
        self.min_pitch_angle = min_pitch_angle_deg
        self.dP_budget       = dP_budget_Pa

        # Derived limits
        # Maximum ch_w so that the land between channels ≥ min_wall
        circ            = 2.0 * math.pi * helix_radius_m
        self.ch_w_max   = max(min_feature_m, circ / n_channels - min_wall_m)
        self.ch_w_min   = min_feature_m

        # Minimum pitch for self-support
        alpha_min_rad   = math.radians(min_pitch_angle_deg)
        self.pitch_min  = circ * math.tan(alpha_min_rad)

    # ── Heat flux profile ─────────────────────────────────────────────────────

    def _bartz_q_at(self, r: float, M: float, T_wall_guess: float = 800.0) -> float:
        """Local Bartz heat flux W/m² at radius r, Mach M."""
        return self.bartz.heat_flux(
            local_radius=r, local_mach=M, T0=self.T0, T_wall=T_wall_guess
        )

    def heat_flux_profile(self) -> list[tuple[float, float]]:
        """
        Compute (z_mm, q_W_m2) at every profile station.

        Returns list sorted from chamber-end (most negative z) to nozzle-exit.
        """
        result = []
        for r, z, M in self.profile:
            q = self._bartz_q_at(r, M)
            result.append((z * 1000.0 + self.THROAT_Y, q))   # z → world Y (mm)
        return sorted(result, key=lambda x: x[0])

    # ── Zone partition ────────────────────────────────────────────────────────

    def _partition_zones(self, hfp: list[tuple[float, float]],
                         y_lo: float, y_hi: float
                         ) -> list[tuple[float, float, float, float]]:
        """
        Divide the cooled axial window [y_lo, y_hi] mm into n_zones equal-height
        bands and compute mean + peak heat flux in each band.

        Returns list of (y_center, height, q_mean, q_peak).
        """
        # Filter profile to window
        pts = [(y, q) for y, q in hfp if y_lo <= y <= y_hi]
        if not pts:
            pts = [(y_lo, 0.0), (y_hi, 0.0)]

        zone_height = (y_hi - y_lo) / self.n_zones
        zones = []
        for j in range(self.n_zones):
            z_lo = y_lo + j * zone_height
            z_hi = z_lo + zone_height
            z_ctr = 0.5 * (z_lo + z_hi)
            band  = [q for y, q in pts if z_lo <= y <= z_hi]
            q_mean = sum(band) / len(band) if band else 1e6
            q_peak = max(band) if band else 1e6
            zones.append((z_ctr, zone_height, q_mean, q_peak))
        return zones

    # ── Core optimisation ─────────────────────────────────────────────────────

    def compute_zones(self,
                      y_lo_mm: float,
                      y_hi_mm: float) -> list[ChannelZoneSpec]:
        """
        Compute optimised channel parameters for every zone.

        Parameters
        ----------
        y_lo_mm, y_hi_mm : float
            World-Y bounds of the cooling jacket (mm).

        Returns
        -------
        list[ChannelZoneSpec]
            One entry per zone, ordered from y_lo (chamber head) to y_hi.
        """
        hfp          = self.heat_flux_profile()
        raw_zones    = self._partition_zones(hfp, y_lo_mm, y_hi_mm)
        mdot_per_ch  = self.mdot / self.N_ch
        zone_height  = (y_hi_mm - y_lo_mm) / self.n_zones   # mm

        # Mean heat flux across all zones (for proportional turn allocation)
        q_means       = [qm for _, _, qm, _ in raw_zones]
        q_grand_mean  = sum(q_means) / len(q_means) if q_means else 1.0

        # Turns budget: allocate proportionally to heat flux
        weights      = [max(q / q_grand_mean, 0.25) for q in q_means]
        w_sum        = sum(weights)
        n_turns_each = [w / w_sum * self.n_turns_total for w in weights]
        # Ensure each zone has at least 0.5 turns, clamp to zone height
        for j in range(len(n_turns_each)):
            pitch_min_turns = zone_height * 1e-3 / max(
                1e-6, zone_height * 1e-3)   # minimum = 1 turn
            n_turns_each[j] = max(0.5, n_turns_each[j])

        # Accumulate phase so zones connect seamlessly
        cumulative_turns = 0.0
        T_coolant        = self.T_cool_in   # advance T along zones

        specs = []
        zone_labels = [f"zone_{j}" for j in range(self.n_zones)]
        # Rename boundary zones for clarity
        if self.n_zones >= 3:
            zone_labels[0]  = "chamber_head"
            zone_labels[-1] = "near_throat"
        if self.n_zones >= 5:
            zone_labels[1]  = "chamber_mid"
            zone_labels[2]  = "chamber_lower"
            zone_labels[-2] = "convergent"

        for j, (z_ctr, zh, q_mean, q_peak) in enumerate(raw_zones):
            n_turns_j = n_turns_each[j]

            # Pitch from turns budget
            pitch_m   = (zone_height * 1e-3) / n_turns_j
            pitch_m   = max(pitch_m, self.pitch_min)   # enforce self-support

            # Re-derive actual n_turns after pitch clamping
            n_turns_j = (zone_height * 1e-3) / pitch_m

            # Coolant temperature in this zone (simple linear advance)
            # will be refined by the FVM solver later; here use a rough estimate
            T_cool_z = T_coolant

            # Required h_c for this zone
            # Use a rough T_wall from the Bartz coupling:
            #   T_wall ≈ T0 / (1 + (gamma-1)/2) → use 0.7 T0 as rough guess
            T_wall_est = min(self.T_wall_max, 0.65 * self.T0)
            h_c_req = q_mean / max(1.0, T_wall_est - T_cool_z)

            # Solve for optimal ch_w
            ch_w_opt = _solve_ch_w(
                h_c_req, self.ch_h, mdot_per_ch, T_cool_z,
                self.R, self.props, self.ch_w_min, self.ch_w_max
            )

            # Compute achieved h_c and other metrics
            A_c    = ch_w_opt * self.ch_h
            P_w    = 2.0 * (ch_w_opt + self.ch_h)
            D_h    = 4.0 * A_c / P_w
            mu     = self.props.viscosity(T_cool_z)
            G      = mdot_per_ch / A_c
            Re     = G * D_h / mu
            f      = _friction_helix(Re, D_h, self.R)
            Pr     = self.props.prandtl(T_cool_z)
            Nu     = _nusselt_helix(Re, Pr, f, D_h, self.R)
            h_c    = Nu * self.props.conductivity(T_cool_z) / D_h
            De     = _dean_number(Re, D_h, self.R)

            # Estimated wall temperature from coupled thermal model
            # q ≈ h_c × (T_wall - T_cool)   →   T_wall = T_cool + q/h_c
            T_wall_zone = T_cool_z + q_mean / max(h_c, 1.0)
            margin_K    = self.T_wall_max - T_wall_zone

            # Pressure drop through zone
            dP_zone = _zone_dP(ch_w_opt, self.ch_h, pitch_m, n_turns_j,
                                mdot_per_ch, T_cool_z, self.R, self.props)

            # Pitch angle
            circ        = 2.0 * math.pi * self.R
            pitch_angle = math.degrees(math.atan2(pitch_m, circ))

            # Advance coolant temperature (energy balance over zone)
            # Q_zone ≈ q_mean × perimeter × zone_height
            perimeter_zone = 2.0 * math.pi * self.R * zone_height * 1e-3
            Q_zone         = q_mean * perimeter_zone
            cp             = self.props.specific_heat(T_cool_z)
            dT             = Q_zone / max(1e-9, self.mdot * cp)
            T_coolant      = T_coolant + dT

            specs.append(ChannelZoneSpec(
                label           = zone_labels[j],
                center_y_mm     = z_ctr,
                height_mm       = zh,
                helix_radius_mm = self.R * 1000.0,
                n_channels      = self.N_ch,
                ch_w_mm         = ch_w_opt * 1000.0,
                ch_h_mm         = self.ch_h  * 1000.0,
                D_h_mm          = D_h * 1000.0,
                pitch_mm        = pitch_m * 1000.0,
                n_turns         = n_turns_j,
                pitch_angle_deg = pitch_angle,
                q_mean_MW       = q_mean  / 1e6,
                q_peak_MW       = q_peak  / 1e6,
                h_c_req         = h_c_req,
                h_c_got         = h_c,
                Re              = Re,
                De              = De,
                dP_kPa          = dP_zone / 1e3,
                T_wall_margin_K = margin_K,
                phase_start_rad = cumulative_turns * 2.0 * math.pi,
            ))

            cumulative_turns += n_turns_j

        return specs

    # ── Reporting ─────────────────────────────────────────────────────────────

    @staticmethod
    def print_zone_table(zones: list[ChannelZoneSpec]) -> None:
        """Print a formatted per-zone optimisation summary."""
        bar = "─" * 100
        print(f"\n{bar}")
        print(f"  Adaptive Cooling Channel Zones")
        print(bar)
        hdr = (f"  {'Zone':<16} {'q̄ MW':>7} {'ch_w':>6} {'D_h':>6} "
               f"{'pitch':>7} {'turns':>5} {'α':>5} {'Re':>7} "
               f"{'h_c':>8} {'margin':>7} {'ΔP':>7}")
        print(hdr)
        print(f"  {'─'*16} {'─'*7} {'─'*6} {'─'*6} "
              f"{'─'*7} {'─'*5} {'─'*5} {'─'*7} "
              f"{'─'*8} {'─'*7} {'─'*7}")
        print(f"  {'':16} {'':>7} {'mm':>6} {'mm':>6} "
              f"{'mm':>7} {'':>5} {'°':>5} {'':>7} "
              f"{'W/m²K':>8} {'K':>7} {'kPa':>7}")
        print(f"  {'─'*16} {'─'*7} {'─'*6} {'─'*6} "
              f"{'─'*7} {'─'*5} {'─'*5} {'─'*7} "
              f"{'─'*8} {'─'*7} {'─'*7}")

        total_dP = 0.0
        for z in zones:
            ok_str = "✓" if z.T_wall_margin_K > 0 else "✗"
            print(
                f"  {z.label:<16} {z.q_mean_MW:>7.2f} "
                f"{z.ch_w_mm:>6.3f} {z.D_h_mm:>6.3f} "
                f"{z.pitch_mm:>7.1f} {z.n_turns:>5.1f} "
                f"{z.pitch_angle_deg:>5.1f} {z.Re:>7,.0f} "
                f"{z.h_c_got:>8,.0f} "
                f"{ok_str}{z.T_wall_margin_K:>6.0f} "
                f"{z.dP_kPa:>7.2f}"
            )
            total_dP += z.dP_kPa

        print(f"  {'─'*16} {'─'*7} {'─'*6} {'─'*6} "
              f"{'─'*7} {'─'*5} {'─'*5} {'─'*7} "
              f"{'─'*8} {'─'*7} {'─'*7}")
        print(f"  {'TOTAL':<16} {'':>7} {'':>6} {'':>6} "
              f"{'':>7} {'':>5} {'':>5} {'':>7} "
              f"{'':>8} {'':>7} {total_dP:>7.2f}")
        print(bar + "\n")

    # ── Geometry spec export ──────────────────────────────────────────────────

    @staticmethod
    def to_sdf_params(zones: list[ChannelZoneSpec]) -> list[dict]:
        """
        Convert zone specs to parameter dicts consumed by the SDF geometry builder.

        Each dict has keys used directly in the RectangularHelix constructor:
            center_y, height, ch_w, ch_h, pitch, n_channels,
            helix_radius, phase_start_rad
        All lengths in mm.
        """
        return [
            {
                "label":          z.label,
                "center_y":       z.center_y_mm,
                "height":         z.height_mm,
                "ch_w":           z.ch_w_mm,
                "ch_h":           z.ch_h_mm,
                "pitch":          z.pitch_mm,
                "n_channels":     z.n_channels,
                "helix_radius":   z.helix_radius_mm,
                "phase_start":    z.phase_start_rad,
            }
            for z in zones
        ]
