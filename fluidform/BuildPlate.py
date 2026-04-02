"""
BuildPlate — build-direction-aware geometry optimisation helpers.

``BuildPlate`` extends ``BuildVolume`` with analytical methods that let
geometry builders (cooling channels, overhangs, supports) orient and adapt
themselves to the chosen print direction.

Key physics
-----------
For a helical cooling channel wound around the engine Y-axis with pitch
angle α (measured from horizontal) and a build direction d at angle β from
Y, the condition for a self-supporting tube surface is:

    |sin(α − β)| ≥ cos(θ_support)

where θ_support is the self-supporting angle threshold (45° for FDM).
Rearranging gives the minimum pitch angle:

    α_min = β + arcsin(cos(θ_support)) = β + (90° − θ_support)

And the minimum axial pitch per revolution:

    p_min = 2π · R · tan(α_min)

If α_min ≥ 90° (build direction perpendicular to engine axis) no helical
pitch can guarantee self-support — ``optimal_channel_params`` switches to
axial (straight) channels in that case.
"""

from __future__ import annotations
import math
from typing import Any

from fluidform.SceneRenderer import BuildVolume


# ── Technology presets ────────────────────────────────────────────────────────
TECHNOLOGY_PRESETS: dict[str, dict[str, float]] = {
    "FDM":  {"self_supporting_angle_deg": 45.0, "layer_height": 0.20},
    "SLA":  {"self_supporting_angle_deg": 65.0, "layer_height": 0.05},
    "SLM":  {"self_supporting_angle_deg": 50.0, "layer_height": 0.03},
    "SLS":  {"self_supporting_angle_deg": 55.0, "layer_height": 0.10},
}


class BuildPlate(BuildVolume):
    """
    Extends ``BuildVolume`` with analytical helpers for build-direction-aware
    geometry optimisation.

    Parameters
    ----------
    center, size, shape, layer_height
        Forwarded to ``BuildVolume``.
    build_direction : sequence of 3 floats
        Unit vector pointing in the layer-stacking direction.
        Default ``(0, 1, 0)`` — upward along world Y.
    self_supporting_angle_deg : float
        Maximum overhang angle from horizontal that the printer can produce
        without supports (45° FDM, 65° SLA, 50° SLM).
    technology : str, optional
        Preset key from TECHNOLOGY_PRESETS (``"FDM"``, ``"SLA"``, ``"SLM"``,
        ``"SLS"``).  When given, ``self_supporting_angle_deg`` and
        ``layer_height`` are read from the preset (individual keyword
        arguments still override preset values).
    engine_axis : sequence of 3 floats
        Unit vector along the engine's principal axis (the axis that cooling
        channels wind around).  Default ``(0, 1, 0)`` — world Y.
    """

    def __init__(
        self,
        center,
        size,
        shape: str = "box",
        build_direction=(0, 1, 0),
        self_supporting_angle_deg: float = 45.0,
        layer_height: float = 0.20,
        technology: str | None = None,
        engine_axis=(0, 1, 0),
    ):
        # Apply preset defaults first, then let explicit kwargs override
        if technology is not None:
            preset = TECHNOLOGY_PRESETS.get(technology.upper(), {})
            self_supporting_angle_deg = preset.get(
                "self_supporting_angle_deg", self_supporting_angle_deg
            )
            layer_height = preset.get("layer_height", layer_height)

        super().__init__(
            center=center,
            size=size,
            shape=shape,
            build_direction=build_direction,
            self_supporting_angle_deg=self_supporting_angle_deg,
            layer_height=layer_height,
        )

        # Engine axis (normalised)
        ea = list(engine_axis)
        mag = math.sqrt(sum(x * x for x in ea)) or 1.0
        self._engine_axis: tuple[float, float, float] = tuple(x / mag for x in ea)

        # Python-space copies for arithmetic
        self._bd_py: tuple[float, float, float] = (
            float(self.build_direction[0]),
            float(self.build_direction[1]),
            float(self.build_direction[2]),
        )
        self._theta_support_rad: float = self.self_supporting_angle

    # ── Geometry helpers ──────────────────────────────────────────────────────

    def angle_to_engine_axis_deg(self) -> float:
        """
        Angle β (degrees) between the build direction and the engine axis.

        β = 0°  → building along the engine axis (typical rocket orientation).
        β = 90° → building perpendicular to the engine axis (lying on side).
        """
        dot = sum(b * e for b, e in zip(self._bd_py, self._engine_axis))
        dot = max(-1.0, min(1.0, abs(dot)))   # clamp for acos safety
        return math.degrees(math.acos(dot))

    def helix_min_pitch_angle_deg(self) -> float:
        """
        Minimum helix pitch angle α (degrees from horizontal) such that
        every point on the helix tube surface is self-supporting.

        Derived from  |sin(α − β)| ≥ cos(θ_support):
            α_min = β + (90° − θ_support)

        Returns a value > 90° when the build direction is nearly perpendicular
        to the engine axis — in that case no helical pitch can achieve full
        self-support.
        """
        beta_deg  = self.angle_to_engine_axis_deg()
        alpha_min = beta_deg + (90.0 - math.degrees(self._theta_support_rad))
        return alpha_min

    def helix_min_pitch(self, channel_radius: float) -> float:
        """
        Minimum axial pitch per revolution (mm) for self-supporting helical
        cooling channels with the given centreline radius.

        Returns ``math.inf`` when self-supporting helices are geometrically
        impossible for this build direction.

        Parameters
        ----------
        channel_radius : float
            Helix centreline radius, mm.
        """
        alpha_deg = self.helix_min_pitch_angle_deg()
        if alpha_deg >= 90.0:
            return math.inf
        return 2.0 * math.pi * channel_radius * math.tan(math.radians(alpha_deg))

    def helix_is_self_supporting(self, channel_radius: float, pitch: float) -> bool:
        """
        Return ``True`` if a helix with the given radius and axial pitch is
        fully self-supporting in this build direction.
        """
        return pitch >= self.helix_min_pitch(channel_radius)

    def helix_pitch_angle_deg(self, channel_radius: float, pitch: float) -> float:
        """
        Actual helix pitch angle (degrees from horizontal) for a given
        channel radius and axial pitch.
        """
        return math.degrees(math.atan2(pitch, 2.0 * math.pi * channel_radius))

    # ── High-level optimisation ───────────────────────────────────────────────

    def optimal_channel_params(
        self,
        channel_radius: float,
        chamber_height: float,
        n_channels: int,
    ) -> dict[str, Any]:
        """
        Compute optimal cooling-channel helix parameters for this build
        direction, adjusting pitch upward when needed and falling back to
        axial (straight) channels when helical channels are impossible.

        Parameters
        ----------
        channel_radius : float
            Helix centreline radius, mm.
        chamber_height : float
            Axial height of the cooling jacket, mm.
        n_channels : int
            Number of parallel cooling channels.

        Returns
        -------
        dict with keys:

        pitch : float
            Recommended axial pitch per revolution (mm).
        n_turns : float
            Number of turns each channel makes over ``chamber_height``.
        pitch_angle_deg : float
            Resulting helix angle from horizontal (degrees).
        self_supporting : bool
            Whether the chosen pitch satisfies the self-supporting criterion.
        use_axial : bool
            ``True`` → use straight axial channels instead of helical ones.
        adjustment_note : str
            Human-readable summary of any change made.
        """
        p_min = self.helix_min_pitch(channel_radius)
        alpha_min = self.helix_min_pitch_angle_deg()

        # ── Build direction perpendicular to engine axis ──────────────────────
        if math.isinf(p_min):
            return {
                "pitch":            chamber_height,
                "n_turns":          1.0,
                "pitch_angle_deg":  90.0,
                "self_supporting":  False,
                "use_axial":        True,
                "adjustment_note": (
                    f"Build direction is {self.angle_to_engine_axis_deg():.0f}° "
                    f"from engine axis — helical channels cannot be made fully "
                    f"self-supporting. Switching to axial (straight) channels."
                ),
            }

        # ── Default pitch from physics design ────────────────────────────────
        default_n_turns = max(1, n_channels // 4)
        default_pitch   = chamber_height / default_n_turns
        default_angle   = self.helix_pitch_angle_deg(channel_radius, default_pitch)

        if default_pitch >= p_min:
            return {
                "pitch":            default_pitch,
                "n_turns":          float(default_n_turns),
                "pitch_angle_deg":  default_angle,
                "self_supporting":  True,
                "use_axial":        False,
                "adjustment_note": (
                    f"Default pitch {default_pitch:.1f} mm  "
                    f"(α = {default_angle:.1f}°) already satisfies min "
                    f"{p_min:.1f} mm (α_min = {alpha_min:.1f}°) — no change."
                ),
            }

        # ── Pitch must be increased for self-support ──────────────────────────
        # Fit as many complete turns as possible at p_min
        n_turns_float = chamber_height / p_min
        n_turns       = max(1.0, math.floor(n_turns_float))
        adj_pitch     = chamber_height / n_turns
        adj_angle     = self.helix_pitch_angle_deg(channel_radius, adj_pitch)

        return {
            "pitch":            adj_pitch,
            "n_turns":          n_turns,
            "pitch_angle_deg":  adj_angle,
            "self_supporting":  adj_pitch >= p_min,
            "use_axial":        False,
            "adjustment_note": (
                f"Pitch adjusted from {default_pitch:.1f} mm (α={default_angle:.1f}°) "
                f"→ {adj_pitch:.1f} mm (α={adj_angle:.1f}°, {n_turns:.0f} turns) "
                f"to satisfy self-supporting threshold "
                f"(min {p_min:.1f} mm, α_min={alpha_min:.1f}°)."
            ),
        }

    def summary(self) -> str:
        """Return a one-line human-readable description."""
        beta = self.angle_to_engine_axis_deg()
        alpha_min = self.helix_min_pitch_angle_deg()
        theta_deg = math.degrees(self._theta_support_rad)
        if alpha_min < 90.0:
            feasible = f"min helix α = {alpha_min:.1f}°"
        else:
            feasible = "axial channels required"
        return (
            f"BuildPlate | build dir β={beta:.1f}° from engine axis | "
            f"θ_support={theta_deg:.0f}° | {feasible}"
        )
