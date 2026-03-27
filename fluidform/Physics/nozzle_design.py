"""
Rocket nozzle contour design.

Classes
-------
NozzleDesign
    Computes nozzle geometry from chamber thermodynamics and thrust requirements.
    Generates full axial [(r, z)] contour profiles ready for RevolutionSolid.

Supported nozzle types
----------------------
"rao"       — Rao parabolic bell (80 % length, industry standard for small engines)
"conical"   — Simple cone with half-angle α
"ideal"     — Ideal contour (kernel + characteristics, not yet implemented)

Key reference
-------------
Rao, G.V.R. (1958) "Exhaust Nozzle Contour for Optimum Thrust",
Jet Propulsion, 28(6), pp. 377-382.
"""

from __future__ import annotations
import math
from typing import Optional
from .gas_models import CaloricallyPerfectGas
from .isentropic_flow import IsentropicFlow


# ---------------------------------------------------------------------------
# Rao parabolic bell lookup tables
# ---------------------------------------------------------------------------

# θ_n (initial wall angle at throat) and θ_e (exit angle) in degrees
# as a function of expansion ratio ε = A_e/A* and fractional length L_f = 0.80
# Source: Huzel & Huang, "Modern Engineering for Design of Liquid-Propellant
# Rocket Engines", AIAA, Table 4-1 (interpolated).

_RAO_TABLE: list[tuple[float, float, float]] = [
    # (epsilon,  theta_n_deg,  theta_e_deg)
    (  2.0,   27.0,   13.5),
    (  3.0,   29.0,   11.5),
    (  4.0,   30.5,   10.0),
    (  5.0,   31.5,    9.5),
    (  6.0,   32.0,    8.5),
    (  8.0,   33.5,    7.5),
    ( 10.0,   34.5,    7.0),
    ( 15.0,   36.0,    6.5),
    ( 20.0,   37.0,    6.0),
    ( 30.0,   38.5,    5.5),
    ( 40.0,   39.5,    5.0),
    ( 60.0,   40.5,    4.5),
    (100.0,   41.0,    4.0),
]


def _rao_angles(epsilon: float) -> tuple[float, float]:
    """
    Interpolate θ_n and θ_e from the Rao table.

    Returns angles in radians.
    """
    table = _RAO_TABLE
    if epsilon <= table[0][0]:
        return math.radians(table[0][1]), math.radians(table[0][2])
    if epsilon >= table[-1][0]:
        return math.radians(table[-1][1]), math.radians(table[-1][2])
    for i in range(len(table) - 1):
        e0, tn0, te0 = table[i]
        e1, tn1, te1 = table[i + 1]
        if e0 <= epsilon <= e1:
            t = (epsilon - e0) / (e1 - e0)
            return (math.radians(tn0 + t * (tn1 - tn0)),
                    math.radians(te0 + t * (te1 - te0)))
    raise RuntimeError("Interpolation failure")


# ---------------------------------------------------------------------------
# NozzleDesign
# ---------------------------------------------------------------------------

class NozzleDesign:
    """
    Complete nozzle geometry design from first principles.

    Parameters
    ----------
    gas : CaloricallyPerfectGas
        Product gas thermodynamic model (typically from PropellantThermo.gas_model()).
    T_chamber : float
        Adiabatic chamber temperature, K.
    P_chamber : float
        Chamber stagnation pressure, Pa.
    thrust : float
        Required vacuum thrust, N.
    expansion_ratio : float
        Nozzle area ratio A_exit / A_throat.
    P_ambient : float
        Ambient pressure for sea-level performance, Pa. (0 = vacuum design)
    nozzle_type : str
        "rao" | "conical".  Default "rao".
    half_angle_deg : float
        Cone half-angle for "conical" type (degrees). Default 15°.
    convergent_half_angle_deg : float
        Convergent section half-angle (degrees). Default 30°.
    contraction_ratio : float
        Chamber-area-to-throat area ratio A_c / A*. Default 8.
    throat_radius_of_curvature_ratio : float
        r_c / r* ratio. Default 0.382 (standard).
    n_points : int
        Number of axial stations in the generated profile.

    Examples
    --------
    >>> from fluidform.Physics.gas_models import CaloricallyPerfectGas
    >>> from fluidform.Physics.nozzle_design import NozzleDesign
    >>> gas = CaloricallyPerfectGas(gamma=1.25, M_mol=0.022)
    >>> nd = NozzleDesign(gas=gas, T_chamber=3300.0, P_chamber=3e6,
    ...                   thrust=1000.0, expansion_ratio=60.0)
    >>> profile = nd.full_profile()   # list of (r, z) tuples in metres
    >>> print(f"Throat radius: {nd.r_throat*1000:.1f} mm")
    """

    def __init__(self,
                 gas: CaloricallyPerfectGas,
                 T_chamber: float,
                 P_chamber: float,
                 thrust: float,
                 expansion_ratio: float,
                 P_ambient: float = 0.0,
                 nozzle_type: str = "rao",
                 half_angle_deg: float = 15.0,
                 convergent_half_angle_deg: float = 30.0,
                 contraction_ratio: float = 8.0,
                 throat_radius_of_curvature_ratio: float = 0.382,
                 n_points: int = 200):
        self.gas = gas
        self.T_c = T_chamber
        self.P_c = P_chamber
        self.thrust = thrust
        self.epsilon = expansion_ratio
        self.P_ambient = P_ambient
        self.nozzle_type = nozzle_type
        self.alpha = math.radians(half_angle_deg)
        self.alpha_c = math.radians(convergent_half_angle_deg)
        self.contraction_ratio = contraction_ratio
        self.Rrc = throat_radius_of_curvature_ratio
        self.n_points = n_points

        self._iso = IsentropicFlow(gas)
        self._compute_sizing()

    # --- Primary sizing ------------------------------------------------------

    def _compute_sizing(self):
        """Compute throat, exit, and chamber dimensions from thrust and gas state."""
        # Exit Mach number
        self.M_exit = self._iso.exit_mach(self.epsilon)

        # Thrust coefficient
        P_exit = self.P_c * self._iso.P_ratio(self.M_exit)
        self.CF = self._iso.thrust_coefficient(
            self.P_c, P_exit, self.P_ambient, self.epsilon
        )
        self.c_star = self._iso.characteristic_velocity(self.T_c)

        # Mass flow from thrust: F = CF · P_c · A*
        self.A_throat = self.thrust / (self.CF * self.P_c)
        self.r_throat = math.sqrt(self.A_throat / math.pi)

        # Exit and chamber
        self.A_exit = self.A_throat * self.epsilon
        self.r_exit = math.sqrt(self.A_exit / math.pi)
        self.A_chamber = self.A_throat * self.contraction_ratio
        self.r_chamber = math.sqrt(self.A_chamber / math.pi)

        # Throat radius of curvature
        self.r_curve = self.Rrc * self.r_throat

        # Mass flow
        self.mass_flow = self._iso.mass_flow(self.A_throat, self.T_c, self.P_c)

        # Specific impulse
        Gamma_func = self.gas.vandenkerckhove()
        self.Isp = self.CF * self.c_star / 9.80665

    # --- Profile generation --------------------------------------------------

    def full_profile(self) -> list[tuple[float, float]]:
        """
        Generate the complete axial nozzle contour as [(r, z)] tuples, metres.

        The coordinate system has z=0 at the throat, z<0 in the convergent
        section, z>0 in the divergent section.

        Returns
        -------
        list of (r, z) tuples, ordered from chamber inlet to nozzle exit.
        """
        convergent = self._convergent_profile()
        divergent = self._divergent_profile()
        return convergent + divergent

    def full_profile_with_mach(self) -> list[tuple[float, float, float]]:
        """
        Full profile with Mach number at each station: [(r, z, M)].

        Useful for Bartz heat transfer integration.
        """
        profile = self.full_profile()
        result = []
        for r, z in profile:
            if z <= 0:
                # Convergent — subsonic
                A = math.pi * r**2
                area_ratio = A / self.A_throat
                try:
                    M = self._iso.mach_from_area_ratio(area_ratio, supersonic=False)
                except Exception:
                    M = 0.01
            else:
                # Divergent — supersonic
                A = math.pi * r**2
                area_ratio = A / self.A_throat
                try:
                    M = self._iso.mach_from_area_ratio(area_ratio, supersonic=True)
                except Exception:
                    M = self.M_exit
            result.append((r, z, M))
        return result

    def _convergent_profile(self) -> list[tuple[float, float]]:
        """
        Convergent section: circular arc from chamber to throat.

        z goes from z_chamber (most negative) to 0 (throat).
        """
        n = self.n_points // 4
        points = []

        # Chamber inlet (flat entry)
        z_chamber = -(self.r_chamber - self.r_throat) / math.tan(self.alpha_c) - self.r_curve
        r_arc_centre = self.r_throat + self.r_curve  # centre of arc above throat

        # Straight convergent from chamber to where arc starts
        # Arc: tangent to the cone from above and tangent to the throat arc below
        # Simplified: straight line to the tangent point of the throat arc
        theta_tangent = self.alpha_c  # angle where convergent meets throat arc
        z_tangent = -self.r_curve * math.sin(theta_tangent)
        r_tangent = self.r_throat + self.r_curve * (1.0 - math.cos(theta_tangent))

        # Chamber flat section → cone
        n_straight = n // 2
        for i in range(n_straight + 1):
            t = i / n_straight
            z = z_chamber + t * (z_tangent - z_chamber)
            r = self.r_chamber + t * (r_tangent - self.r_chamber)
            points.append((r, z))

        # Throat arc (from tangent point to throat at z=0)
        n_arc = n - n_straight
        for i in range(1, n_arc + 1):
            theta = theta_tangent * (1.0 - i / n_arc)
            z = -self.r_curve * math.sin(theta)
            r = self.r_throat + self.r_curve * (1.0 - math.cos(theta))
            points.append((r, z))

        return points

    def _divergent_profile(self) -> list[tuple[float, float]]:
        """
        Divergent section from throat (z=0) to nozzle exit.
        """
        if self.nozzle_type == "rao":
            return self._rao_divergent()
        elif self.nozzle_type == "conical":
            return self._conical_divergent()
        else:
            raise ValueError(f"Unknown nozzle_type '{self.nozzle_type}'")

    def _rao_divergent(self) -> list[tuple[float, float]]:
        """
        Rao 80% parabolic bell nozzle.

        Geometry:
          1. Short exit-plane arc from throat (radius R_n = 0.382 r*)
             to initial wall angle θ_n.
          2. Parabolic segment from θ_n to θ_e at the exit plane.
        """
        theta_n, theta_e = _rao_angles(self.epsilon)
        n = self.n_points

        # Nozzle length (80% of equivalent cone length)
        # L_cone = (r_exit - r_throat) / tan(alpha_15deg)
        alpha_ref = math.radians(15.0)  # reference half-angle
        L_cone = (self.r_exit - self.r_throat) / math.tan(alpha_ref)
        L_nozzle = 0.80 * L_cone

        # Point N: where the initial arc meets the parabola
        R_n = 0.382 * self.r_throat  # radius of curvature of entry arc
        z_N = R_n * math.sin(theta_n)
        r_N = self.r_throat + R_n * (1.0 - math.cos(theta_n))

        # Point E: nozzle exit
        z_E = L_nozzle
        r_E = self.r_exit

        # Fit parabola r = a·z² + b·z + c through (z_N, r_N) and (z_E, r_E)
        # with dr/dz = tan(theta_n) at N and dr/dz = tan(theta_e) at E
        # Bézier cubic from N to E with control points set by tangent angles
        tan_n = math.tan(theta_n)
        tan_e = math.tan(theta_e)

        # Hermite cubic in z: r(t) for t in [0,1]
        dz = z_E - z_N
        dr_n_dz = tan_n * dz
        dr_e_dz = tan_e * dz

        points = [(self.r_throat, 0.0)]  # throat

        # Initial arc from throat to point N
        n_arc = max(5, n // 10)
        for i in range(1, n_arc + 1):
            theta = theta_n * i / n_arc
            z = R_n * math.sin(theta)
            r = self.r_throat + R_n * (1.0 - math.cos(theta))
            points.append((r, z))

        # Parabolic (Hermite) segment from N to E
        n_para = n - n_arc
        for i in range(1, n_para + 1):
            t = i / n_para
            # Cubic Hermite basis
            h00 = 2*t**3 - 3*t**2 + 1
            h10 = t**3 - 2*t**2 + t
            h01 = -2*t**3 + 3*t**2
            h11 = t**3 - t**2
            z = z_N + dz * t
            r = h00 * r_N + h10 * dr_n_dz + h01 * r_E + h11 * dr_e_dz
            points.append((r, z))

        return points

    def _conical_divergent(self) -> list[tuple[float, float]]:
        """Simple conical divergent section."""
        n = self.n_points
        L_nozzle = (self.r_exit - self.r_throat) / math.tan(self.alpha)
        points = [(self.r_throat, 0.0)]
        for i in range(1, n + 1):
            t = i / n
            z = L_nozzle * t
            r = self.r_throat + (self.r_exit - self.r_throat) * t
            points.append((r, z))
        return points

    # --- Summary and reporting -----------------------------------------------

    def summary(self) -> dict:
        """Return a design summary dict."""
        return {
            "nozzle_type": self.nozzle_type,
            "thrust_N": self.thrust,
            "mass_flow_kg_s": self.mass_flow,
            "expansion_ratio": self.epsilon,
            "M_exit": self.M_exit,
            "CF": self.CF,
            "Isp_s": self.Isp,
            "c_star_m_s": self.c_star,
            "r_throat_mm": self.r_throat * 1000.0,
            "r_exit_mm": self.r_exit * 1000.0,
            "r_chamber_mm": self.r_chamber * 1000.0,
            "A_throat_cm2": self.A_throat * 1e4,
        }

    def print_summary(self):
        """Print a formatted design summary table."""
        s = self.summary()
        print("\n" + "=" * 50)
        print(f"  Nozzle Design Summary  [{s['nozzle_type'].upper()} bell]")
        print("=" * 50)
        print(f"  Thrust          : {s['thrust_N']:.0f} N")
        print(f"  Mass flow       : {s['mass_flow_kg_s']:.4f} kg/s")
        print(f"  O/F (external)  : (set in PropellantThermo)")
        print(f"  Expansion ratio : {s['expansion_ratio']:.1f}")
        print(f"  Exit Mach       : {s['M_exit']:.2f}")
        print(f"  CF              : {s['CF']:.3f}")
        print(f"  Isp             : {s['Isp_s']:.1f} s")
        print(f"  c*              : {s['c_star_m_s']:.1f} m/s")
        print(f"  Throat radius   : {s['r_throat_mm']:.2f} mm")
        print(f"  Exit radius     : {s['r_exit_mm']:.2f} mm")
        print(f"  Chamber radius  : {s['r_chamber_mm']:.2f} mm")
        print(f"  Throat area     : {s['A_throat_cm2']:.3f} cm²")
        print("=" * 50 + "\n")

    def __repr__(self) -> str:
        return (f"NozzleDesign(type={self.nozzle_type}, F={self.thrust:.0f} N, "
                f"r*={self.r_throat*1000:.2f} mm, ε={self.epsilon:.1f})")
