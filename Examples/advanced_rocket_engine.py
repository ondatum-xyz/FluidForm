"""
1 kN N2O/Ethanol Rocket Engine — Comprehensive Printable FluidForm Example
===========================================================================

Demonstrates the full physics-driven design workflow with multi-variable
optimisation, producing a **3D-printable** engine assembly complete with:

  • Regeneratively cooled chamber  (helical channels cut into the wall)
  • Physics-sized injector plate   (doublet orifice pattern + manifolds)
  • Chamber-injector flange        (bolt holes)
  • Nozzle-exit flange             (bolt holes)
  • Propellant inlet ports         (oxidiser + fuel)
  • STL mesh export via Marching Cubes
  • Printability report (overhang analysis)

Key insight revealed by the optimizer
--------------------------------------
At Pc = 3 MPa, the Bartz heat flux at the throat is 10–15 MW/m².
  - CuCrZr (T_max 773 K) becomes feasible around Pc ≈ 0.5 MPa with
    small (0.7 × 1.3 mm) channels — trades Isp for wall survival.
  - Al6061-T6 (T_max 448 K) requires Pc ≈ 0.3 MPa with micro-channels
    (< 0.5 mm) and film cooling — extreme but physically achievable.
  - Inconel-625 (T_max 1200 K) is feasible at full 3 MPa with moderate
    channels — the practical choice for this thrust class.

Physics chain
-------------
  1. N2O/Ethanol combustion     → T_c, γ, c*
  2. Isentropic nozzle sizing   → r*, r_e, ṁ, Isp, CF
  3. Rao parabolic bell contour → [(r,z)] profile
  4. Multi-variable optimisation:
       variables:  n_channels, channel_width, channel_height,
                   wall_thickness, of_ratio, P_chamber
       objectives: thermal_safety (×3), ΔP/Pc (×0.5), Isp (×1)
       constraints: T_wall < T_max, Re > 2300, r* > 2 mm
  5. Bartz heat transfer        → q(z), T_wall(z) profiles
  6. Showerhead injector sizing → d_hole, ΔP

Run:
  python Examples/advanced_rocket_engine.py [--no-export] [--no-render]

Edit SETTINGS below to switch materials, disable the optimizer, or
skip the STL export step.
"""

import math
import sys
import taichi as ti

# --- FluidForm ---------------------------------------------------------------
from fluidform.Primitives import Box, Cylinder, Helix, RectangularHelix, Pipe, RevolutionSolid
from fluidform.SceneRenderer import Scene, BuildVolume
from fluidform.GeometryObject import Material
from fluidform.InjectorPlate import CircularHolePattern, AxialChannelPattern, make_injector_plate
from fluidform.EngineGeometry import EngineGeometry
from fluidform.BuildPlate import BuildPlate
from fluidform.MarchingCubes import MarchingCubes
from fluidform.Printability import PrintabilityAnalyser

# --- Physics -----------------------------------------------------------------
from fluidform.Physics.combustion import PropellantThermo
from fluidform.Physics.nozzle_design import NozzleDesign
from fluidform.Physics.heat_transfer import WALL_MATERIALS, BartzCorrelation
from fluidform.Physics.pipe_hydraulics import ShowerheadInjector
from fluidform.Physics.optimization import (
    EngineOptimizer, ETHANOL_COOLANT,
    compare_coolants, print_comparison_table, standard_n2o_ethanol_scenarios,
)
from fluidform.Physics.channel_cfd import (
    HelicalChannelFlow, CoolingCircuit, ETHANOL_PROPS, CoolantProps,
)
from fluidform.Physics.openfoam_export import OpenFOAMExport
from fluidform.Physics.channel_optimizer import AdaptiveChannelOptimizer
from fluidform.Physics.flange_design import BoltedFlangeDesign, FlangeSpec
from fluidform.Physics.gimbal_design import GimbalMountDesign, GimbalSpec


# ============================================================================
#  SETTINGS
# ============================================================================

WALL_MATERIAL      = "CuCrZr"   # "CuCrZr" | "Al6061_T6" | "Al7075_T6" | "Inconel_625"
FILM_COOLING_ETA   = 0.0         # 0.0 = no film cooling; 0.10 = 10% of fuel mass flow
RUN_OPTIMIZER      = True        # False = use fixed default vars (faster start)
SHOW_SENSITIVITY   = True
THRUST             = 1000.0      # N
EXPANSION_RATIO    = 40.0        # A_e / A*
PRINT_TECHNOLOGY   = "FDM"       # "FDM" | "SLA" | "SLM" | "SLS"
BUILD_DIRECTION    = [0, 1, 0]   # [0,1,0] = nozzle-exit up; [0,-1,0] = injector up
CHANNEL_SHAPE      = "rectangular"  # "circular" = original Helix; "rectangular" = RectangularHelix
ADAPTIVE_CHANNELS  = True        # True → vary channel width/pitch/turns per axial zone (physics-driven)
SPLIT_BODY         = True        # True → export Part A (nozzle) + Part B (chamber) separately
GIMBAL_MOUNT       = True        # True → add TVC gimbal trunnions, lugs and outer ring
GIMBAL_ANGLE_DEG   = 7.5         # max gimbal half-angle, degrees
RUN_CFD            = True        # True → run 1-D channel CFD + pressure-drop verification
EXPORT_OPENFOAM    = True        # True → write OpenFOAM case dir for 3-D CFD validation

EXPORT_STL         = "--no-export" not in sys.argv   # export rocket_engine_1kN.stl
SHOW_RENDER        = "--no-render" not in sys.argv   # open the interactive viewer


# ============================================================================
#  BOUNDS — N2O can self-pressurise up to ~3.5 MPa
# ============================================================================

BOUNDS = {
    "n_channels":        {"lo": 8,    "hi": 48,  "is_integer": True},
    "channel_width_mm":  {"lo": 0.4,  "hi": 5.0, "is_integer": False},
    "channel_height_mm": {"lo": 0.4,  "hi": 8.0, "is_integer": False},
    "wall_thick_mm":     {"lo": 0.3,  "hi": 2.5, "is_integer": False},
    "of_ratio":          {"lo": 2.5,  "hi": 5.5, "is_integer": False},
    "P_chamber_MPa":     {"lo": 0.3,  "hi": 3.5, "is_integer": False},
}

# Default (fallback) design if optimizer is skipped
DEFAULT_VARS = {
    "n_channels": 24, "channel_width_mm": 0.8, "channel_height_mm": 1.5,
    "wall_thick_mm": 0.5, "of_ratio": 3.5, "P_chamber_MPa": 0.5,
}

mat = WALL_MATERIALS[WALL_MATERIAL]

# ============================================================================
#  CREATE OPTIMIZER
# ============================================================================

opt = EngineOptimizer(
    thrust=THRUST,
    propellant_key="N2O_Ethanol",
    wall_material_key=WALL_MATERIAL,
    coolant_props=ETHANOL_COOLANT,
    expansion_ratio=EXPANSION_RATIO,
    bounds=BOUNDS,
    film_cooling_fraction=FILM_COOLING_ETA,
)

# ============================================================================
#  SENSITIVITY SWEEPS (fast — always run)
# ============================================================================

print("\n" + "=" * 64)
print(f"  N2O/Ethanol 1 kN Engine   Material: {WALL_MATERIAL}")
print(f"  T_max = {mat.T_max:.0f} K  |  k = {mat.k:.0f} W/(m·K)  |"
      f"  σ_y = {mat.sigma_yield:.0f} MPa")
if FILM_COOLING_ETA > 0:
    print(f"  Film cooling η_f = {FILM_COOLING_ETA:.0%}")
print("=" * 64)

if SHOW_SENSITIVITY:
    # Chamber pressure vs thermal safety
    print("\nSensitivity: P_chamber_MPa (0.8×1.5mm channels, N=24, wall 0.5mm)")
    sens_p = opt.sensitivity("P_chamber_MPa", n_points=10,
                              base_vars=DEFAULT_VARS)
    opt.print_sensitivity_table(sens_p, "P_chamber_MPa")

    # Channel height sensitivity at Pc=0.5 MPa
    base_05 = dict(DEFAULT_VARS, P_chamber_MPa=0.5)
    print("\nSensitivity: channel_height_mm (N=24, width 0.8mm, Pc=0.5 MPa)")
    sens_h = opt.sensitivity("channel_height_mm", n_points=10, base_vars=base_05)
    opt.print_sensitivity_table(sens_h, "channel_height_mm")

    # Feasibility boundary
    min_pc = opt.find_feasible_boundary("P_chamber_MPa",
                                         base_vars=DEFAULT_VARS, tol=0.02)
    if min_pc is not None:
        print(f"\n  Max Pc for T_wall < T_max ({WALL_MATERIAL}): {min_pc:.2f} MPa "
              f"(at default channel geometry)")
    else:
        print(f"\n  NOTE: {WALL_MATERIAL} infeasible across full Pc range "
              f"at default channel geometry — optimizer will search smaller channels.")

    min_n = opt.find_feasible_boundary("n_channels", base_vars=base_05, tol=1.0)
    if min_n:
        print(f"  Minimum channels at Pc=0.5 MPa: {int(min_n)}")

# ============================================================================
#  OPTIMISATION
# ============================================================================

if RUN_OPTIMIZER:
    print("\n  Running differential-evolution optimiser...")
    print(f"  Objectives: thermal_safety×3  |  ΔP/Pc×0.5  |  -Isp×1")
    result = opt.optimize(
        weights={"thermal_safety": 3.0, "dP_ratio": 0.5, "neg_isp": 1.0},
        method="differential_evolution",
        popsize=15, maxiter=300, seed=42,
    )
else:
    result = opt.evaluate(DEFAULT_VARS)

opt.print_result(result, title="Optimised Design")

if not result.feasible:
    print("  *** Design is infeasible — suggestions:")
    if result.thermal_safety >= 1.0:
        print(f"      → Reduce Pc, or switch to higher T_max material (Inconel-625)")
        print(f"      → Enable film cooling (FILM_COOLING_ETA = 0.10–0.15)")
    if result.Re_channel < 2300:
        print("      → Reduce channel cross-section to increase Re")

DESIGN = result

# ============================================================================
#  REBUILD FULL PHYSICS CHAIN AT OPTIMISED POINT
# ============================================================================

P_C   = DESIGN.P_chamber_MPa * 1e6
OF    = DESIGN.of_ratio
N_CH  = DESIGN.n_channels
CW_M  = DESIGN.channel_width_mm  * 1e-3
CH_M  = DESIGN.channel_height_mm * 1e-3
TW_M  = DESIGN.wall_thick_mm     * 1e-3

thermo = PropellantThermo("N2O_Ethanol", OF, P_C)
gas    = thermo.gas_model()
T_c    = thermo.T_chamber()

nd = NozzleDesign(
    gas=gas, T_chamber=T_c, P_chamber=P_C,
    thrust=THRUST, expansion_ratio=EXPANSION_RATIO,
    nozzle_type="rao", n_points=200,
)

bore_profile   = nd.full_profile()
outer_profile  = [(r + TW_M, z) for r, z in bore_profile]
closed_profile = bore_profile + list(reversed(outer_profile))

# Injector sizing
DP_INJ    = 0.20 * P_C
mdot_ox   = nd.mass_flow * OF / (1.0 + OF)
mdot_fuel = nd.mass_flow / (1.0 + OF)
d_ox   = ShowerheadInjector(30, 0.70).hole_diameter(mdot_ox,   DP_INJ, 1220.0)
d_fuel = ShowerheadInjector(30, 0.70).hole_diameter(mdot_fuel, DP_INJ, 800.0)

print(f"\n  Final geometry:")
print(f"  T_c = {T_c:.0f} K  |  Isp = {nd.Isp:.1f} s  |  ṁ = {nd.mass_flow:.4f} kg/s")
print(f"  r*  = {nd.r_throat*1000:.2f} mm  |  r_e = {nd.r_exit*1000:.1f} mm  |"
      f"  Pc = {P_C/1e6:.2f} MPa")
print(f"  N2O holes: Ø{d_ox*1000:.2f} mm × 30  |"
      f"  Ethanol holes: Ø{d_fuel*1000:.2f} mm × 30")


# ============================================================================
#  COOLANT COMPARISON  (fuel vs oxidiser vs film cooling)
# ============================================================================

print("\n  Running coolant comparison study...")
_scenarios = standard_n2o_ethanol_scenarios(film_etas=[0.10, 0.20])
_cmp_vars = {
    "n_channels":        DESIGN.n_channels,
    "channel_width_mm":  DESIGN.channel_width_mm,
    "channel_height_mm": DESIGN.channel_height_mm,
    "wall_thick_mm":     DESIGN.wall_thick_mm,
    "of_ratio":          DESIGN.of_ratio,
    "P_chamber_MPa":     DESIGN.P_chamber_MPa,
}
_cmp_results = compare_coolants(
    thrust=THRUST,
    propellant_key="N2O_Ethanol",
    wall_material_key=WALL_MATERIAL,
    scenarios=_scenarios,
    design_vars=_cmp_vars,
    expansion_ratio=EXPANSION_RATIO,
    bounds=BOUNDS,
    run_optimizer=False,
)
print_comparison_table(_scenarios, _cmp_results, WALL_MATERIAL,
                       title="N2O/Ethanol Coolant Strategy Comparison")


# ============================================================================
#  BARTZ + COOLANT SETUP  — shared by adaptive channels AND 1-D CFD
# ============================================================================
#  These are constructed here (outside the RUN_CFD guard) so that
#  AdaptiveChannelOptimizer can reference them during geometry build.

_GAS_MU      = 8.0e-5   # Pa·s  combustion-product dynamic viscosity
_GAS_PR      = 0.55      # Prandtl number at combustion conditions
mdot_coolant = mdot_fuel  # ethanol fuel-cooled circuit

_bartz = BartzCorrelation(
    gas_gamma = gas.gamma,
    mu_gas    = _GAS_MU,
    Pr_gas    = _GAS_PR,
    Cp_gas    = gas.Cp,
    c_star    = nd.c_star,
    P0        = P_C,
    r_c       = 0.382 * nd.r_throat,
    r_throat  = nd.r_throat,
)

_T_inlet = 293.15          # 20 °C coolant inlet
_P_inlet = P_C * 1.25      # coolant supply pressure

# ── Gimbal mount design ───────────────────────────────────────────────────────
#   Computed before geometry so gimbal_y and trunnion dimensions are available
#   when building the chamber wall SDF.  The gimbal plane is placed at the
#   upper chamber (≈ engine CG), and L_cm uses the full engine axial extent.
_gimbal_spec = None   # will be set after eg is defined (needs eg.jacket_or)

# ============================================================================
#  SCENE GEOMETRY  — comprehensive printable engine assembly
# ============================================================================

S        = 1000.0   # m → mm scale factor
THROAT_Y = 80.0     # world-Y of nozzle throat (mm)

# ── Build plate — drives cooling-channel geometry optimisation ────────────────
#   The engine is nominally 300 mm tall; build volume sized generously.
build_plate = BuildPlate(
    center          = [0.0, THROAT_Y, 0.0],
    size            = [300.0, 400.0, 300.0],
    build_direction = BUILD_DIRECTION,
    technology      = PRINT_TECHNOLOGY,
    engine_axis     = [0.0, 1.0, 0.0],
)
print(f"\n  Print setup     : {build_plate.summary()}")

# ── Derived geometry dataclass ────────────────────────────────────────────────
eg = EngineGeometry.from_physics(
    nd, DESIGN, d_ox, d_fuel, THROAT_Y=THROAT_Y, build_plate=build_plate,
    thrust_N=THRUST, wall_material=WALL_MATERIAL,
)

# Gimbal spec — needs eg.jacket_or and geometry extents
if GIMBAL_MOUNT:
    _gimbal_y_mm  = eg.chamber_cy + eg.chamber_h_mm * 0.25  # upper chamber (~CG)
    _L_cm_mm      = abs(eg.exit_y - _gimbal_y_mm)           # pivot-to-nozzle-exit
    _gimbal_spec  = GimbalMountDesign(
        jacket_or_mm         = eg.jacket_or,
        thrust_N             = THRUST,
        gimbal_angle_deg     = GIMBAL_ANGLE_DEG,
        gimbal_y_mm          = _gimbal_y_mm,
        engine_cg_to_exit_mm = _L_cm_mm,
        housing_material     = WALL_MATERIAL,
    ).design()
    GimbalMountDesign.print_summary(_gimbal_spec)

def to_scene(profile):
    """Convert (r, z) physics profile [m] to scene (r_mm, y_mm)."""
    return [(r * S, z * S + THROAT_Y) for r, z in profile]

# ── Material colours ──────────────────────────────────────────────────────────
_MAT_COLOUR = {
    "CuCrZr":      ti.Vector([0.72, 0.46, 0.22]),
    "Al6061_T6":   ti.Vector([0.84, 0.87, 0.90]),
    "Al7075_T6":   ti.Vector([0.79, 0.83, 0.87]),
    "Inconel_625": ti.Vector([0.75, 0.72, 0.70]),
}
wall_col    = _MAT_COLOUR.get(WALL_MATERIAL, ti.Vector([0.7, 0.7, 0.7]))
wall_rough  = 0.12 if "Al" in WALL_MATERIAL else 0.28
wall_mat    = Material(color=wall_col, roughness=wall_rough, metallic=0.95)
flange_mat  = Material(color=wall_col * 0.88, roughness=0.18, metallic=0.90)
inj_mat     = Material(color=ti.Vector([0.58, 0.58, 0.63]),
                       roughness=0.06, metallic=0.98)
channel_mat = Material(color=wall_col * 1.15, roughness=0.08, metallic=1.0)

# ── 1. NOZZLE WALL (convergent + divergent bell) ──────────────────────────────
#   RevolutionSolid of closed bore+outer profile → hollow nozzle wall.
bore_scene   = to_scene(bore_profile)
outer_scene  = to_scene(outer_profile)
closed_scene = bore_scene + list(reversed(outer_scene))

nozzle_wall = RevolutionSolid(
    profile=closed_scene,
    center=ti.Vector([0.0, 0.0, 0.0]),
    grid_res=80,
)
nozzle_wall.material = wall_mat

# ── 1b. NOZZLE CONVERGENT COOLING CHANNELS ───────────────────────────────────
#   Helical channels subtracted from the nozzle wall in the convergent section
#   (throat + ~70 % of the convergent length).  Fewer channels than the chamber
#   jacket because the convergent wall is thinner.
n_nozzle_ch   = max(4, eg.n_channels // 3)
nozzle_ch_r   = eg.r_throat_mm + eg.wall_mm + eg.ch_h_mm * 0.5
nozzle_ch_h   = abs(eg.z_min_mm) * 0.70   # 70 % of convergent height
nozzle_ch_pit = nozzle_ch_h / max(1, n_nozzle_ch // 3)
nozzle_ch_t   = eg.channel_tube * 0.80    # slightly smaller tube for thinner wall

for i in range(n_nozzle_ch):
    ao   = 2.0 * math.pi * i / n_nozzle_ch
    quat = ti.Vector([0.0, math.sin(ao / 2.0), 0.0, math.cos(ao / 2.0)])
    nch  = Helix(
        radius=nozzle_ch_r,
        height=nozzle_ch_h,
        pitch=nozzle_ch_pit,
        thickness=nozzle_ch_t,
        center=ti.Vector([0.0, THROAT_Y + eg.z_min_mm * 0.35, 0.0]),
        orientation=quat,
    )
    nozzle_wall = nozzle_wall.subtraction(nch)

nozzle_wall.material = wall_mat

# ── 1c. THROAT LINER ──────────────────────────────────────────────────────────
#   A high-conductivity insert seated at the throat to absorb the peak Bartz
#   heat flux.  Sized as a thin sleeve: liner_t_mm on the hot-gas side only.
#   The liner extends ±liner_half_h mm from the throat (THROAT_Y).
#   It is a separate geometry object so slicers can assign a different material
#   (e.g. copper alloy in a metal AM context).
#
#   Outer radius = r_throat_mm (mates with nozzle-wall bore)
#   Inner radius = r_throat_mm − liner_t_mm (exposed to hot gas)
liner_t_mm    = max(0.6, eg.wall_mm * 0.8)          # liner wall thickness
liner_half_h  = eg.r_throat_mm * 1.4                # axial half-length
liner_mat     = Material(
    color     = ti.Vector([0.85, 0.72, 0.35]),       # gold/copper tint
    roughness = 0.08,
    metallic  = 1.0,
)

throat_liner_outer = Cylinder(
    radius = eg.r_throat_mm,
    height = liner_half_h * 2.0,
    center = ti.Vector([0.0, THROAT_Y, 0.0]),
)
throat_liner_bore = Cylinder(
    radius = eg.r_throat_mm - liner_t_mm,
    height = liner_half_h * 2.0 + 2.0,
    center = ti.Vector([0.0, THROAT_Y, 0.0]),
)
throat_liner = throat_liner_outer.subtraction(throat_liner_bore)
throat_liner.material = liner_mat

# ── 2. REGENERATIVELY COOLED CHAMBER WALL ────────────────────────────────────
#   Thick-walled Cylinder with helical channels subtracted from the jacket.
#
#   Radial cross-section:
#     inner bore  : 0               → r_ch_mm
#     structural  : r_ch_mm         → r_ch_mm + wall_mm
#     channels    : r_ch_mm+wall_mm → jacket_or - wall_mm
#     outer jacket: jacket_or-wall_mm → jacket_or
#
chamber_outer = Cylinder(
    radius=eg.jacket_or,
    height=eg.chamber_h_mm,
    center=ti.Vector([0.0, eg.chamber_cy, 0.0]),
)
chamber_bore = Cylinder(
    radius=eg.r_ch_mm - 0.1,
    height=eg.chamber_h_mm + 2.0,
    center=ti.Vector([0.0, eg.chamber_cy, 0.0]),
)
chamber_wall = chamber_outer.subtraction(chamber_bore)
chamber_wall.material = wall_mat

# Cooling channels — helical (default) or axial (build-direction fallback).
# CHANNEL_SHAPE selects circular (Helix) or rectangular (RectangularHelix) cross-section.
# ADAPTIVE_CHANNELS uses physics-driven per-zone geometry optimisation.
if eg.use_axial_channels:
    # Build direction makes helices unprintable → straight axial channels
    axial_ch = AxialChannelPattern(
        ring_radius    = eg.channel_r,
        channel_radius = eg.channel_tube,
        channel_height = eg.chamber_h_mm * 0.88,
        n_channels     = eg.n_channels,
        center         = ti.Vector([0.0, eg.chamber_cy, 0.0]),
    )
    chamber_wall = chamber_wall.subtraction(axial_ch)

elif ADAPTIVE_CHANNELS:
    # ── Physics-driven adaptive channels ─────────────────────────────────────
    #   Vary channel width, pitch angle and turns-per-zone to match the local
    #   Bartz heat flux in each axial band.  Zones nearer the throat get
    #   narrower channels (higher h_c) and tighter winding.
    _optimizer = AdaptiveChannelOptimizer(
        bartz             = _bartz,
        profile_with_mach = nd.full_profile_with_mach(),
        T0                = T_c,
        T_wall_max        = mat.T_max,
        T_coolant_inlet   = _T_inlet,
        mdot_coolant      = mdot_coolant,
        n_channels        = eg.n_channels,
        helix_radius_m    = eg.channel_r * 1e-3,
        ch_h_m            = eg.ch_h_mm  * 1e-3,
        THROAT_Y_mm       = THROAT_Y,
        n_zones           = 5,
        n_turns_total     = eg.channel_n_turns,
        props             = ETHANOL_PROPS,
        min_feature_m     = 4e-4,
        min_wall_m        = 4e-4,
        min_pitch_angle_deg = build_plate.helix_min_pitch_angle_deg(),
    )
    _zones     = _optimizer.compute_zones(eg.jacket_bot_y, eg.jacket_top_y)
    AdaptiveChannelOptimizer.print_zone_table(_zones)
    _zone_params = AdaptiveChannelOptimizer.to_sdf_params(_zones)

    # Build one RectangularHelix per channel per zone.
    # Phase offset for channel i in zone j:
    #   ao = 2π·i/N_ch + phase_start_rad_j
    # This ensures adjacent-zone segments connect seamlessly.
    for zp in _zone_params:
        N = zp["n_channels"]
        for i in range(N):
            ao   = 2.0 * math.pi * i / N + zp["phase_start"]
            quat = ti.Vector([0.0, math.sin(ao / 2.0), 0.0, math.cos(ao / 2.0)])
            ch = RectangularHelix(
                radius    = zp["helix_radius"],
                height    = zp["height"],
                pitch     = zp["pitch"],
                ch_radial = zp["ch_h"] * 0.5,   # SDF half-extents
                ch_axial  = zp["ch_w"] * 0.5,
                center    = ti.Vector([0.0, zp["center_y"], 0.0]),
                orientation = quat,
            )
            chamber_wall = chamber_wall.subtraction(ch)

else:
    # ── Uniform single-geometry channels ─────────────────────────────────────
    for i in range(eg.n_channels):
        ao   = 2.0 * math.pi * i / eg.n_channels
        quat = ti.Vector([0.0, math.sin(ao / 2.0), 0.0, math.cos(ao / 2.0)])
        if CHANNEL_SHAPE == "rectangular":
            ch = RectangularHelix(
                radius    = eg.channel_r,
                height    = eg.chamber_h_mm * 0.88,
                pitch     = eg.channel_pitch,
                ch_radial = eg.ch_h_mm * 0.5,
                ch_axial  = eg.ch_w_mm * 0.5,
                center    = ti.Vector([0.0, eg.chamber_cy, 0.0]),
                orientation = quat,
            )
        else:
            ch = Helix(
                radius    = eg.channel_r,
                height    = eg.chamber_h_mm * 0.88,
                pitch     = eg.channel_pitch,
                thickness = eg.channel_tube,
                center    = ti.Vector([0.0, eg.chamber_cy, 0.0]),
                orientation = quat,
            )
        chamber_wall = chamber_wall.subtraction(ch)

# ── 2b. COOLANT MANIFOLD END-CAP RINGS ───────────────────────────────────────
#   Annular grooves at the top (outlet) and bottom (inlet) of the jacket so
#   every helical channel is hydraulically connected to the inlet/outlet ports.
#   The Pipe SDF creates an annular ring: (radius = channel centreline,
#   thickness = slightly wider than the channel tube).
manifold_ring_h = eg.channel_tube * 3.0    # groove height — spans channel pitch
manifold_ring_t = eg.channel_tube * 2.4    # groove radial width

outlet_manifold = Pipe(
    height=manifold_ring_h,
    radius=eg.channel_r,
    thickness=manifold_ring_t,
    center=ti.Vector([0.0, eg.jacket_top_y, 0.0]),
)
inlet_manifold = Pipe(
    height=manifold_ring_h,
    radius=eg.channel_r,
    thickness=manifold_ring_t,
    center=ti.Vector([0.0, eg.jacket_bot_y, 0.0]),
)
chamber_wall = chamber_wall.subtraction(outlet_manifold).subtraction(inlet_manifold)

# ── 2c. GIMBAL MOUNT — trunnion bosses and actuator lugs ─────────────────────
#   Universal-joint arrangement:
#     Inner trunnion 1 : along X-axis  (pitch pivot)
#     Inner trunnion 2 : along Z-axis  (yaw pivot)
#     Actuator lugs   : 4× at 45°/135°/225°/315°  (push-rod attachments)
#     Outer ring      : separate assembly object
#
#   Geometry approach:
#     Trunnion boss = full-span Cylinder along X or Z, unioned to chamber wall.
#     Lug boss      = small Cylinder (axis along Y) outside jacket OD, unioned.
#     Bores are subtracted after each union so they cut cleanly through the solid.

if GIMBAL_MOUNT and _gimbal_spec is not None:
    gs = _gimbal_spec

    # Orientation quaternions for radial cylinders
    # ROT90_Z already defined (along X); define along Z:
    ROT90_X_fwd = ti.Vector([math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)])  # Y→Z

    def _radial_quat(angle_deg: float):
        """Quaternion that orients a Y-axis cylinder radially at angle_deg in XZ."""
        t  = math.radians(angle_deg)
        # Axis = cross(Ŷ, radial) = [sin(t), 0, -cos(t)]; rotate 90° about it
        s  = math.sqrt(0.5)  # sin/cos of 45°
        ax = math.sin(t);  az = -math.cos(t)
        return ti.Vector([ax * s, 0.0, az * s, s])

    # — Inner trunnion bosses (×2, X and Z axes) ——————————————————————————————
    _trun_r    = gs.trunnion_boss_od_mm * 0.5
    _trun_len  = gs.trunnion_pin_l_mm
    _bore_r    = gs.trunnion_pin_d_mm  * 0.5

    for _trun_quat in (ROT90_Z, ROT90_X_fwd):
        _boss = Cylinder(
            radius=_trun_r, height=_trun_len,
            center=ti.Vector([0.0, gs.gimbal_y_mm, 0.0]),
            orientation=_trun_quat,
        )
        _bore = Cylinder(
            radius=_bore_r, height=_trun_len + 2.0,
            center=ti.Vector([0.0, gs.gimbal_y_mm, 0.0]),
            orientation=_trun_quat,
        )
        _trunnion = _boss.subtraction(_bore)
        chamber_wall = chamber_wall.union(_trunnion)

    # — Actuator attachment lugs (×4 at 45°, 135°, 225°, 315°) ———————————————
    #   Each lug is a short cylinder (axis along Y) positioned at the jacket
    #   surface, extending outward by lug_d so it provides a graspable tab.
    #   A small Y-axis bore through the lug takes the actuator clevis pin.
    _lug_r     = gs.lug_d_mm * 0.5
    _lug_h     = gs.trunnion_boss_h_mm       # same collar height as trunnion boss
    _lug_cx_r  = eg.jacket_or + _lug_r       # lug centre radius from engine axis
    _lug_bore  = gs.lug_pin_d_mm * 0.5

    for _lug_angle in (45.0, 135.0, 225.0, 315.0):
        _at = math.radians(_lug_angle)
        _cx = _lug_cx_r * math.cos(_at)
        _cz = _lug_cx_r * math.sin(_at)
        _lug_ctr = ti.Vector([_cx, gs.gimbal_y_mm, _cz])

        _lug_body = Cylinder(radius=_lug_r, height=_lug_h, center=_lug_ctr)
        _lug_pin  = Cylinder(radius=_lug_bore, height=_lug_h + 2.0, center=_lug_ctr)
        _lug_obj  = _lug_body.subtraction(_lug_pin)
        chamber_wall = chamber_wall.union(_lug_obj)

    # — Outer gimbal ring (separate assembly object) ——————————————————————————
    #   Annular ring with:
    #     • Bearing pockets for inner trunnion pins (subtracted from ring ID face)
    #     • Outer trunnion stubs at X+90°=Z and Z+90°=-X for vehicle attachment
    _ring_ir   = gs.ring_id_mm   * 0.5
    _ring_or   = gs.ring_od_mm   * 0.5
    _ring_h    = gs.ring_h_mm
    _ring_wall = gs.ring_wall_mm

    gimbal_ring = Pipe(
        height    = _ring_h,
        radius    = (_ring_ir + _ring_or) * 0.5,
        thickness = _ring_or - _ring_ir,
        center    = ti.Vector([0.0, gs.gimbal_y_mm, 0.0]),
    )

    # Bearing pockets for inner trunnion pins — shallow recesses in ring ID
    _bearing_pocket_r = _bore_r + 0.1   # slip-fit on pin (+0.1 mm clearance)
    _bp_reach         = _ring_ir + _ring_wall * 0.4  # pocket depth into ring wall

    for _bp_quat in (ROT90_Z, ROT90_X_fwd):
        _bp = Cylinder(
            radius = _bearing_pocket_r,
            height = _ring_h + 2.0,
            center = ti.Vector([0.0, gs.gimbal_y_mm, 0.0]),
            orientation = _bp_quat,
        )
        gimbal_ring = gimbal_ring.subtraction(_bp)

    # Outer trunnion stubs (90° from inner, attach ring to vehicle)
    _outer_t_r   = gs.outer_trunnion_d_mm * 0.5
    _outer_t_len = _ring_or * 2.0 + gs.trunnion_reach_mm * 2.0

    # Outer trunnions orthogonal to inner: if inner are X and Z, outer are X+90=Z_neg and Z+90=X
    # Use angles 90° offset: inner X(0°)→outer Z(90°), inner Z(90°)→outer -X(180°/270°)
    # For simplicity: outer trunnion along same axes but shorter stubs  beyond ring OD
    for _ot_angle in (0.0, 90.0):    # at 0° and 90° = along Z-axis and X-axis
        _ot = math.radians(_ot_angle + 90.0)   # offset 90° from inner trunnions
        _ot_cx = (_ring_or + _outer_t_r) * math.cos(_ot)
        _ot_cz = (_ring_or + _outer_t_r) * math.sin(_ot)
        _ot_body = Cylinder(
            radius = _outer_t_r * 2.0,    # outer boss diameter
            height = _outer_t_r * 4.0,    # stub length
            center = ti.Vector([_ot_cx, gs.gimbal_y_mm, _ot_cz]),
        )
        _ot_bore = Cylinder(
            radius = _outer_t_r,
            height = _outer_t_r * 4.0 + 2.0,
            center = ti.Vector([_ot_cx, gs.gimbal_y_mm, _ot_cz]),
        )
        gimbal_ring = gimbal_ring.union(_ot_body.subtraction(_ot_bore))

    gimbal_ring.material = flange_mat

# ── 3. INJECTOR PLATE ────────────────────────────────────────────────────────
#   Unlike-doublet pattern: ox holes tilt outward, fuel holes tilt inward,
#   converging at the impingement height above the plate face.
IMPINGE_ANGLE = 20.0   # doublet half-angle, degrees

injector_plate, h_imp = make_injector_plate(
    center_y          = eg.inj_plate_y,
    r_chamber_mm      = eg.r_ch_mm,
    wall_mm           = eg.wall_mm,
    d_ox_mm           = eg.d_ox_mm,
    n_ox              = eg.n_ox,
    d_fuel_mm         = eg.d_fuel_mm,
    n_fuel            = eg.n_fuel,
    plate_thick_mm    = eg.PLATE_THICK,
    n_bolts           = 8,
    impinge_angle_deg = IMPINGE_ANGLE,
)
injector_plate.material = inj_mat

# ── Flange design reporting ───────────────────────────────────────────────────
print("\n" + "=" * 64)
print("  Bolted Flange Design")
print("=" * 64)
if eg.inj_flange_spec:
    BoltedFlangeDesign.print_summary(eg.inj_flange_spec)
if eg.exit_flange_spec:
    BoltedFlangeDesign.print_summary(eg.exit_flange_spec)

# Helper: build a SDF flange body from a FlangeSpec (or fallback values).
# face_y      — sealing-face world-Y (where O-ring seats and bolts are accessible)
# thickness   — flange axial thickness
# above_face  — True if flange grows in +Y from face_y; False for −Y
def _build_flange_sdf(spec: "FlangeSpec | None",
                      bore_r_mm: float,
                      outer_r_mm: float,
                      thickness: float,
                      face_y: float,
                      above_face: bool = False,
                      fallback_bc_r: float = 0.0,
                      fallback_n_bolts: int = 8,
                      fallback_bolt_r: float = 2.5):
    """Build flange Cylinder with bolt holes, counterbores, O-ring groove, and pin holes."""
    cy     = face_y + (thickness * 0.5 if above_face else -thickness * 0.5)
    seal_y = face_y   # O-ring seats on the sealing face
    cb_face_y = face_y + (thickness if above_face else -thickness)  # opposite (outer) face

    fl = Cylinder(
        radius=outer_r_mm,
        height=thickness,
        center=ti.Vector([0.0, cy, 0.0]),
    )
    # Bore clearance
    fl = fl.subtraction(Cylinder(
        radius=bore_r_mm - 0.1,
        height=thickness + 2.0,
        center=ti.Vector([0.0, cy, 0.0]),
    ))

    if spec is not None:
        bc_r    = spec.bolt_circle_r_mm
        bh_r    = spec.bolt_d_mm * 0.60    # through-hole clearance radius (1.2× nominal/2)
        cb_r    = spec.counterbore_d_mm * 0.5
        cb_h    = spec.counterbore_depth_mm
        n_b     = spec.N_bolts
        n_p     = spec.N_pins
        pin_r   = spec.pin_d_mm * 0.5
        pin_off = math.pi / n_b            # pins at mid-arc between bolt holes
        gr_r    = spec.oring_groove_r_mm
        gr_d    = spec.oring_groove_d_mm
        gr_w    = spec.oring_groove_w_mm
    else:
        bc_r    = fallback_bc_r
        bh_r    = fallback_bolt_r
        cb_r    = fallback_bolt_r * 1.6
        cb_h    = fallback_bolt_r * 2.0
        n_b     = fallback_n_bolts
        n_p     = max(2, n_b // 4)
        pin_r   = 1.5
        pin_off = math.pi / n_b
        gr_r    = bore_r_mm + 1.5
        gr_d    = 1.3
        gr_w    = 2.7

    # Through bolt holes
    fl = fl.subtraction(CircularHolePattern(
        ring_radius=bc_r, hole_radius=bh_r,
        hole_height=thickness + 2.0, n_holes=n_b,
        center=ti.Vector([0.0, cy, 0.0]),
    ))
    # Counterbores on outer (accessible) face
    cb_sign = -1.0 if above_face else 1.0   # counterbores cut inward from outer face
    fl = fl.subtraction(CircularHolePattern(
        ring_radius=bc_r, hole_radius=cb_r,
        hole_height=cb_h + 1.0, n_holes=n_b,
        center=ti.Vector([0.0, cb_face_y + cb_sign * cb_h * 0.5, 0.0]),
    ))
    # Alignment pin holes (offset by half bolt pitch)
    fl = fl.subtraction(CircularHolePattern(
        ring_radius=bc_r, hole_radius=pin_r,
        hole_height=thickness + 2.0, n_holes=n_p,
        center=ti.Vector([0.0, cy, 0.0]),
        orientation=ti.Vector([0.0, math.sin(pin_off * 0.5), 0.0,
                                math.cos(pin_off * 0.5)]),
    ))
    # O-ring groove (face seal) on the sealing face
    gr_sign = -1.0 if above_face else 1.0   # groove cuts inward from sealing face
    fl = fl.subtraction(Pipe(
        height    = gr_d + 1.0,
        radius    = gr_r,
        thickness = gr_w,
        center    = ti.Vector([0.0, seal_y + gr_sign * gr_d * 0.5, 0.0]),
    ))
    return fl


# ── 4. CHAMBER–INJECTOR FLANGE ───────────────────────────────────────────────
#   Sealing face at inj_flange_y (top of flange); flange body hangs below.
inj_flange = _build_flange_sdf(
    spec         = eg.inj_flange_spec,
    bore_r_mm    = eg.r_ch_mm,
    outer_r_mm   = eg.inj_flange_r,
    thickness    = eg.INFL_THICK,
    face_y       = eg.inj_flange_y,
    above_face   = False,          # flange extends below the sealing face
    fallback_bc_r    = eg.jacket_or + 1.8,
    fallback_n_bolts = 8,
    fallback_bolt_r  = 2.5,
)
inj_flange.material = flange_mat

# ── 5. NOZZLE-EXIT FLANGE ────────────────────────────────────────────────────
#   Sealing face at exit_y (nozzle exit plane); flange body extends above (+Y).
exit_flange = _build_flange_sdf(
    spec         = eg.exit_flange_spec,
    bore_r_mm    = eg.r_exit_mm,
    outer_r_mm   = eg.exit_flange_r,
    thickness    = eg.EXFL_THICK,
    face_y       = eg.exit_y,
    above_face   = True,           # flange extends above the exit plane
    fallback_bc_r    = eg.r_exit_mm * 1.15,
    fallback_n_bolts = 6,
    fallback_bolt_r  = 3.0,
)
exit_flange.material = flange_mat

# ── 6. PROPELLANT INLET PORTS ────────────────────────────────────────────────
#   Radial Cylinder tubes (along X) entering the manifold end-cap grooves.
ROT90_Z      = ti.Vector([0.0, 0.0, -math.sqrt(0.5), math.sqrt(0.5)])
inlet_tube_h = eg.jacket_or * 2.2   # tube length spans the jacket diameter

ox_port = Cylinder(
    radius=eg.inlet_tube_r,
    height=inlet_tube_h,
    center=ti.Vector([0.0, eg.ox_port_y, 0.0]),
    orientation=ROT90_Z,
)
ox_port.material = wall_mat

fuel_port = Cylinder(
    radius=eg.inlet_tube_r,
    height=inlet_tube_h,
    center=ti.Vector([0.0, eg.fuel_port_y, 0.0]),
    orientation=ROT90_Z,
)
fuel_port.material = wall_mat

# Hollow bores through the jacket wall at port connection points
ox_bore = Cylinder(
    radius=eg.inlet_tube_r - eg.wall_mm * 0.5,
    height=inlet_tube_h + 2.0,
    center=ti.Vector([0.0, eg.ox_port_y, 0.0]),
    orientation=ROT90_Z,
)
fuel_bore = Cylinder(
    radius=eg.inlet_tube_r - eg.wall_mm * 0.5,
    height=inlet_tube_h + 2.0,
    center=ti.Vector([0.0, eg.fuel_port_y, 0.0]),
    orientation=ROT90_Z,
)
chamber_wall = chamber_wall.subtraction(ox_bore).subtraction(fuel_bore)

# ── 7. PRESSURE-TAP INSTRUMENTATION PORTS ────────────────────────────────────
#   Three Ø1.5 mm radial bores through the chamber wall at physics-significant
#   axial stations: head-end (combustion stability), half-L* (Pc reference),
#   and throat-entrance (heat-flux measurement).  Each port is a single Cylinder
#   aligned along X (using ROT90_Z).  They are subtracted from chamber_wall only
#   (not the jacket manifold grooves) to avoid opening the coolant circuit.
TAP_DIAMETER   = 1.5        # mm
tap_r          = TAP_DIAMETER * 0.5
tap_len        = eg.jacket_or * 2.4   # spans the full jacket OD with margin

_tap_stations = [
    ("head-end",    eg.chamber_cy + eg.chamber_h_mm * 0.40),
    ("half-L*",     eg.chamber_cy),
    ("throat-ent",  eg.chamber_cy - eg.chamber_h_mm * 0.38),
]

for _tap_name, _tap_y in _tap_stations:
    _tap = Cylinder(
        radius=tap_r,
        height=tap_len,
        center=ti.Vector([0.0, _tap_y, 0.0]),
        orientation=ROT90_Z,
    )
    chamber_wall = chamber_wall.subtraction(_tap)

# ── Geometry summary ─────────────────────────────────────────────────────────
_if = eg.inj_flange_spec
_ef = eg.exit_flange_spec
print(f"\n  Injector plate  : Ø{eg.inj_flange_r * 2:.1f} mm disc, "
      f"t = {eg.PLATE_THICK:.0f} mm")
print(f"  Ox orifices     : {eg.n_ox} × Ø{eg.d_ox_mm:.2f} mm  "
      f"(r = {eg.r_ch_mm * 0.38:.1f} mm, tilt +{IMPINGE_ANGLE:.0f}°)")
print(f"  Fuel orifices   : {eg.n_fuel} × Ø{eg.d_fuel_mm:.2f} mm  "
      f"(r = {eg.r_ch_mm * 0.68:.1f} mm, tilt -{IMPINGE_ANGLE:.0f}°)")
print(f"  Impingement ht  : {h_imp:.1f} mm above plate face")
if eg.use_axial_channels:
    _ch_type = "axial"
elif ADAPTIVE_CHANNELS:
    _ch_type = f"adaptive helical ({len(_zone_params)} zones)"
else:
    _ch_type = f"helical α={eg.channel_pitch_angle_deg:.1f}°"
print(f"  Cooling jacket  : OD = {eg.jacket_or * 2:.1f} mm, "
      f"{eg.n_channels} {_ch_type} channels")
if eg.channel_adjustment_note:
    print(f"  Channel note    : {eg.channel_adjustment_note}")
print(f"  Manifold rings  : r = {eg.channel_r:.1f} mm, "
      f"h = {manifold_ring_h:.1f} mm (top & bottom)")
print(f"  Nozzle channels : {n_nozzle_ch} helical, r = {nozzle_ch_r:.1f} mm")
print(f"  Inlet ports     : Ø{eg.inlet_tube_r * 2:.1f} mm  "
      f"(ox @ Y = {eg.ox_port_y:.1f}, fuel @ Y = {eg.fuel_port_y:.1f})")
print(f"  Pressure taps   : 3× Ø{TAP_DIAMETER:.1f} mm radial  "
      f"(head, half-L*, throat)")
if _if:
    print(f"  Inj flange      : Ø{eg.inj_flange_r * 2:.1f} mm  "
          f"t = {eg.INFL_THICK:.1f} mm  "
          f"{_if.N_bolts}× {_if.bolt_label}  BC r = {_if.bolt_circle_r_mm:.1f} mm  "
          f"O-ring CS = {_if.oring_cs_mm:.2f} mm")
if _ef:
    print(f"  Exit flange     : Ø{eg.exit_flange_r * 2:.1f} mm  "
          f"t = {eg.EXFL_THICK:.1f} mm  "
          f"{_ef.N_bolts}× {_ef.bolt_label}  BC r = {_ef.bolt_circle_r_mm:.1f} mm  "
          f"SF = {_ef.SF_achieved:.1f}×")
if GIMBAL_MOUNT and _gimbal_spec is not None:
    _gs = _gimbal_spec
    print(f"  Gimbal mount    : Y = {_gs.gimbal_y_mm:.1f} mm  ±{_gs.gimbal_angle_max_deg:.1f}°  "
          f"pin Ø{_gs.trunnion_pin_d_mm:.1f} mm  boss Ø{_gs.trunnion_boss_od_mm:.1f} mm  "
          f"ring ID/OD {_gs.ring_id_mm:.0f}/{_gs.ring_od_mm:.0f} mm  "
          f"F_act = {_gs.F_actuator_N:.0f} N")
eg.print_feature_summary()


# ============================================================================
#  CHANNEL CFD — 1-D pressure-drop and heat-transfer verification
# ============================================================================

if RUN_CFD:
    print("\n" + "=" * 64)
    print("  Channel CFD — 1-D FVM Pressure-Drop Verification")
    print("=" * 64)

    # _bartz, mdot_coolant, _T_inlet, _P_inlet already built above.
    # Use representative geometry for the 1-D channel solver.
    # When ADAPTIVE_CHANNELS is active, use the throat-zone geometry (highest flux);
    # otherwise use the global optimiser geometry.
    if ADAPTIVE_CHANNELS and '_zones' in dir():
        # Find the zone closest to the throat for representative sizing
        _throat_zone = min(_zones, key=lambda z: abs(z.center_y_mm - THROAT_Y))
        _cfd_ch_w    = _throat_zone.ch_w_mm  * 1e-3
        _cfd_ch_h    = _throat_zone.ch_h_mm  * 1e-3
        _cfd_pitch   = _throat_zone.pitch_mm * 1e-3
        _cfd_turns   = _throat_zone.n_turns
    else:
        _cfd_ch_w   = eg.ch_w_mm       * 1e-3
        _cfd_ch_h   = eg.ch_h_mm       * 1e-3
        _cfd_pitch  = eg.channel_pitch  * 1e-3
        _cfd_turns  = eg.channel_n_turns

    _ch_flow = HelicalChannelFlow(
        helix_radius    = eg.channel_r    * 1e-3,   # mm → m
        ch_w            = _cfd_ch_w,
        ch_h            = _cfd_ch_h,
        pitch           = _cfd_pitch,
        n_turns         = _cfd_turns,
        n_channels      = eg.n_channels,
        props           = ETHANOL_PROPS,
        n_cells         = 300,
    )

    _circuit = CoolingCircuit(
        channel         = _ch_flow,
        manifold_radius = eg.channel_r    * 1e-3,
        manifold_tube_r = eg.channel_tube * 1e-3,
    )

    # Bartz peak heat flux at the throat; mean channel flux ≈ 35% of peak.
    _q_throat = _bartz.heat_flux(local_radius=nd.r_throat, local_mach=1.0,
                                  T0=T_c, T_wall=600.0)
    _q_mean   = _q_throat * 0.35

    print(f"\n  Bartz throat heat flux : {_q_throat / 1e6:.2f} MW/m²")
    print(f"  Mean channel heat flux : {_q_mean / 1e6:.2f} MW/m²  (used for 1-D CFD)")
    print(f"  Coolant                : {ETHANOL_PROPS.name}")
    print(f"  Total coolant flow     : {mdot_coolant * 1e3:.3f} g/s  "
          f"({eg.n_channels} channels × "
          f"{mdot_coolant / eg.n_channels * 1e3:.4f} g/s each)")
    print(f"  Channel path length    : {_ch_flow.path_length * 1e3:.1f} mm")
    print(f"  D_h                    : {_ch_flow.D_h * 1e3:.3f} mm")
    if ADAPTIVE_CHANNELS and '_throat_zone' in dir():
        print(f"  CFD representative zone: {_throat_zone.label}  "
              f"ch_w={_throat_zone.ch_w_mm:.3f} mm  "
              f"pitch={_throat_zone.pitch_mm:.1f} mm")

    _result  = _circuit.solve(total_mass_flow=mdot_coolant,
                               T_inlet=_T_inlet, P_inlet=_P_inlet,
                               heat_flux_profile=_q_mean)
    _result.print_summary()

    print("  Design pressure budget:")
    _circuit.print_budget(_result, P_C)
    _budget = _result.verify(P_C, dp_fraction_target=0.20)
    if not _budget["ok"]:
        print(f"  ⚠  ΔP/Pc exceeds 20% target by "
              f"{abs(_budget['margin_kPa']):.1f} kPa — "
              f"consider increasing n_channels or reducing channel length")

    # ── OpenFOAM case export ─────────────────────────────────────────────────
    if EXPORT_OPENFOAM:
        print("\n  Writing OpenFOAM verification case …")
        _of = OpenFOAMExport(
            channel=_ch_flow, total_mass_flow=mdot_coolant,
            T_inlet=_T_inlet, P_inlet=_P_inlet,
            heat_flux=float(_q_throat),
            n_cells_axial=200, n_cells_cross=10,
        )
        _of.write("of_channel_case")
        print("  Run with:  cd of_channel_case && bash run.sh")


# ============================================================================
#  STL EXPORT + PRINTABILITY REPORT
# ============================================================================

# Full assembly
assembly = [
    nozzle_wall,
    throat_liner,
    chamber_wall,
    injector_plate,
    inj_flange,
    exit_flange,
    ox_port,
    fuel_port,
]
if GIMBAL_MOUNT and _gimbal_spec is not None:
    assembly.append(gimbal_ring)

if EXPORT_STL:
    engine_ymin  = eg.inj_plate_y - eg.PLATE_THICK
    engine_ymax  = eg.exit_y + eg.EXFL_THICK + 2.0
    engine_xmax  = max(eg.exit_flange_r, eg.inj_flange_r) + 5.0

    # ── Adaptive export resolution ────────────────────────────────────────────
    #   Ensure the smallest printable feature is covered by ≥ 3 voxels.
    #   Resolution is clamped to [128, 512] to keep export times reasonable.
    min_feature_mm  = max(0.3, min(eg.d_ox_mm, eg.d_fuel_mm,
                                    eg.channel_tube * 2.0, eg.land_width_mm))
    engine_extent   = max(engine_xmax * 2.2, engine_ymax - engine_ymin)
    target_res      = int(engine_extent / (min_feature_mm / 3.0))
    export_res      = max(128, min(512, target_res))
    voxel_mm        = engine_extent / export_res
    print(f"\n  Adaptive resolution : {export_res}³ voxels")
    print(f"  Min feature size    : {min_feature_mm:.2f} mm  "
          f"→ {engine_extent / export_res:.2f} mm/voxel  "
          f"({export_res / (engine_extent / min_feature_mm):.1f}× Nyquist)")

    export_bv = BuildVolume(
        center=[0.0, (engine_ymin + engine_ymax) * 0.5, 0.0],
        size=[engine_xmax * 2.2, (engine_ymax - engine_ymin) * 1.1,
              engine_xmax * 2.2],
        shape="box",
    )

    # ── Full assembly STL ────────────────────────────────────────────────────
    print("\n  Exporting STL …")
    export_scene = Scene(objects=assembly, build_volume=export_bv, headless=True)
    stl_path = "rocket_engine_1kN.stl"
    MarchingCubes.export_sdf_to_stl(export_scene, stl_path, resolution=export_res)
    print(f"  → {stl_path}")

    # Watertight validation
    try:
        import trimesh
        mesh = trimesh.load(stl_path)
        wt   = mesh.is_watertight
        print(f"  Watertight   : {'✓' if wt else '✗  open edges detected'}")
        if not wt:
            trimesh.repair.fix_normals(mesh)
            trimesh.repair.fill_holes(mesh)
            if mesh.is_watertight:
                mesh.export(stl_path)
                print("  Auto-repaired and re-exported.")
            else:
                print("  ⚠  Could not auto-repair — try higher export resolution.")
        print(f"  Triangles    : {len(mesh.faces):,}  |  "
              f"Vertices: {len(mesh.vertices):,}")
    except ImportError:
        print("  (install trimesh for watertight validation)")

    # ── Cutaway STL for inspection ───────────────────────────────────────────
    cutaway_box = Box(
        center=ti.Vector([engine_xmax * 0.6,
                          (engine_ymin + engine_ymax) * 0.5, 0.0]),
        bounds=ti.Vector([engine_xmax * 1.2,
                          (engine_ymax - engine_ymin) * 1.2,
                          engine_xmax * 2.4]),
    )
    cutaway_assembly = []
    for obj in assembly:
        c = obj.subtraction(cutaway_box)
        c.material = obj.material
        cutaway_assembly.append(c)

    cutaway_scene = Scene(objects=cutaway_assembly, build_volume=export_bv,
                          headless=True)
    cut_path = "rocket_engine_1kN_cutaway.stl"
    MarchingCubes.export_sdf_to_stl(cutaway_scene, cut_path, resolution=export_res)
    print(f"  → {cut_path}")

    # ── Printability analysis ────────────────────────────────────────────────
    print("\n  Running printability analysis …")
    analyser = PrintabilityAnalyser(export_scene, build_volume=export_bv,
                                    resolution=64)

    # Analyse two build orientations: nozzle-up (+Y) and nozzle-down (−Y)
    report_up   = analyser.analyse(build_direction=[0.0,  1.0, 0.0])
    report_down = analyser.analyse(build_direction=[0.0, -1.0, 0.0])

    print("\n  Build direction: nozzle-exit UP   (+Y)")
    report_up.print_summary()
    print("  Build direction: nozzle-exit DOWN (−Y)")
    report_down.print_summary()

    # Recommend the orientation with fewer overhangs
    if report_up.overhang_fraction <= report_down.overhang_fraction:
        best_label  = "nozzle-exit UP  (+Y)"
        best_dir    = [0.0,  1.0, 0.0]
        best_report = report_up
    else:
        best_label  = "nozzle-exit DOWN (−Y)"
        best_dir    = [0.0, -1.0, 0.0]
        best_report = report_down

    print(f"  → Recommended build orientation: {best_label}")
    if best_report.overhang_fraction > 0.20:
        print("  ⚠  > 20 % overhangs in best orientation — consider SPLIT_BODY design")

    # ── Support-pillar geometry ───────────────────────────────────────────────
    #   Re-run analyse for the chosen direction so support_pillars() uses the
    #   correct overhang voxel map, then generate minimal vertical support pillars.
    analyser.analyse(build_direction=best_dir)
    support_pillars = analyser.support_pillars()

    if support_pillars:
        print(f"\n  Support pillars : {len(support_pillars)} generated  "
              f"(r = {analyser._cell[0] * 1.5:.1f} mm each)")

        # Export "with supports" STL — useful for slicer pre-processing
        supported_assembly = assembly + support_pillars
        sup_scene  = Scene(objects=supported_assembly, build_volume=export_bv,
                           headless=True)
        sup_path   = "rocket_engine_1kN_supported.stl"
        MarchingCubes.export_sdf_to_stl(sup_scene, sup_path, resolution=export_res)
        print(f"  → {sup_path}  (assembly + auto-supports)")
    else:
        print("\n  Support pillars : none required — geometry is self-supporting")

    # ── Multi-material STL export ─────────────────────────────────────────────
    #   Export each sub-assembly as a separate STL file so slicers can assign
    #   different materials (e.g. copper alloy for the chamber, stainless for
    #   the injector plate, generic PETG for flanges in an FDM context).
    #
    #   Sub-assembly groups:
    #     chamber_wall  → <material>_chamber.stl   (regen-cooled jacket)
    #     nozzle_wall   → <material>_nozzle.stl    (convergent+divergent bell)
    #     injector_plate→ injector_plate.stl        (stainless-steel orifice disc)
    #     flanges       → flanges.stl               (both flanges + inlet ports)
    print("\n  Multi-material sub-assembly export …")
    _mat_tag = WALL_MATERIAL.lower().replace("-", "")

    _sub_assemblies = [
        (f"rocket_engine_1kN_{_mat_tag}_chamber.stl",  [chamber_wall]),
        (f"rocket_engine_1kN_{_mat_tag}_nozzle.stl",   [nozzle_wall]),
        ("rocket_engine_1kN_injector_plate.stl",        [injector_plate]),
        ("rocket_engine_1kN_flanges.stl",               [inj_flange, exit_flange,
                                                          ox_port, fuel_port]),
    ]

    for _sub_path, _sub_objs in _sub_assemblies:
        _sub_scene = Scene(objects=_sub_objs, build_volume=export_bv, headless=True)
        MarchingCubes.export_sdf_to_stl(_sub_scene, _sub_path, resolution=export_res)
        print(f"  → {_sub_path}")

    # ── Split-body design ─────────────────────────────────────────────────────
    #   When SPLIT_BODY is True and the engine exceeds MAX_PART_HEIGHT_MM, the
    #   assembly is cut at the chamber–nozzle junction (just above the throat)
    #   into two parts that fit in a standard build volume:
    #
    #   Part A (nozzle bell):  everything above split_y — prints nozzle-exit down
    #   Part B (chamber body): everything at or below split_y — prints injector up
    #
    #   A pair of mating flange rings with alignment-pin holes is added at the
    #   split face so the parts can be bolted together after printing.
    MAX_PART_HEIGHT_MM = 200.0   # threshold: split only if engine is taller
    engine_height = engine_ymax - engine_ymin

    if SPLIT_BODY and engine_height > MAX_PART_HEIGHT_MM:
        # Split just above the throat — the natural structural division
        split_y  = THROAT_Y + eg.z_min_mm * 0.05   # 5 % above convergent start
        half_dim = max(engine_xmax, 200.0) * 1.5

        # Clip boxes: "above" selects Part A, "below" selects Part B
        above_box = Box(
            center = ti.Vector([0.0, split_y + half_dim, 0.0]),
            bounds = ti.Vector([half_dim * 2, half_dim, half_dim * 2]),
        )
        below_box = Box(
            center = ti.Vector([0.0, split_y - half_dim, 0.0]),
            bounds = ti.Vector([half_dim * 2, half_dim, half_dim * 2]),
        )

        # Physics-size the split-body mating flange (bore = chamber radius, P = P_c)
        _split_fd      = BoltedFlangeDesign(
            bore_r_mm       = eg.r_ch_mm,
            P_seal_Pa       = P_C,
            label           = "split-body junction",
            flange_material = WALL_MATERIAL,
        )
        _split_spec    = _split_fd.design()
        BoltedFlangeDesign.print_summary(_split_spec)

        split_flange_r = _split_spec.flange_od_mm * 0.5
        split_flange_h = _split_spec.flange_t_mm

        def _make_split_flange(face_y, above: bool):
            return _build_flange_sdf(
                spec         = _split_spec,
                bore_r_mm    = eg.r_ch_mm,
                outer_r_mm   = split_flange_r,
                thickness    = split_flange_h,
                face_y       = face_y,
                above_face   = above,
            )

        flange_A = _make_split_flange(split_y, above=True)
        flange_A.material = flange_mat
        flange_B = _make_split_flange(split_y, above=False)
        flange_B.material = flange_mat

        # Build Part A and Part B by intersecting each assembly object
        part_a_objs = [flange_A]
        part_b_objs = [flange_B]
        for obj in assembly:
            a = obj.intersection(above_box)
            a.material = obj.material
            part_a_objs.append(a)
            b = obj.intersection(below_box)
            b.material = obj.material
            part_b_objs.append(b)

        # Part A build volume (nozzle bell half)
        a_height = engine_ymax - split_y
        bv_a = BuildVolume(
            center=[0.0, split_y + a_height * 0.5, 0.0],
            size=[engine_xmax * 2.2, a_height * 1.1, engine_xmax * 2.2],
            shape="box",
        )
        # Part B build volume (chamber half)
        b_height = split_y - engine_ymin
        bv_b = BuildVolume(
            center=[0.0, engine_ymin + b_height * 0.5, 0.0],
            size=[engine_xmax * 2.2, b_height * 1.1, engine_xmax * 2.2],
            shape="box",
        )

        print(f"\n  Split-body export  (engine height {engine_height:.0f} mm "
              f"> {MAX_PART_HEIGHT_MM:.0f} mm threshold)")
        print(f"  Split plane        Y = {split_y:.1f} mm")
        print(f"  Part A height      {a_height:.0f} mm  (nozzle bell)")
        print(f"  Part B height      {b_height:.0f} mm  (chamber body)")

        sc_a = Scene(objects=part_a_objs, build_volume=bv_a, headless=True)
        sc_b = Scene(objects=part_b_objs, build_volume=bv_b, headless=True)
        path_a = "rocket_engine_1kN_partA_nozzle.stl"
        path_b = "rocket_engine_1kN_partB_chamber.stl"
        MarchingCubes.export_sdf_to_stl(sc_a, path_a, resolution=export_res)
        print(f"  → {path_a}")
        MarchingCubes.export_sdf_to_stl(sc_b, path_b, resolution=export_res)
        print(f"  → {path_b}")
    elif SPLIT_BODY:
        print(f"\n  Split-body: engine height {engine_height:.0f} mm ≤ "
              f"{MAX_PART_HEIGHT_MM:.0f} mm — no split needed")


# ============================================================================
#  INTERACTIVE RENDER  (cutaway view)
# ============================================================================

if not SHOW_RENDER:
    print("\n  --no-render specified; skipping viewer.")
    sys.exit(0)

build_volume = BuildVolume(
    center=[0.0, THROAT_Y, 0.0],
    size=[300.0, 300.0, 300.0], shape="box",
)

# Half-section cutaway for the viewer
cutaway = Box(
    center=ti.Vector([100.0, THROAT_Y, 0.0]),
    bounds=ti.Vector([100.0, 300.0, 300.0]),
)

render_objects = []
for obj in assembly:
    c = obj.subtraction(cutaway)
    c.material = obj.material
    render_objects.append(c)

scene = Scene(
    name=f"1 kN N2O/Ethanol [{WALL_MATERIAL}] — Printable Engine",
    res=(1280, 720),
    build_volume=build_volume,
    theme="Classic",
    show_controls=True,
    objects=render_objects,
)

compiled = False
while scene.window.running:
    if not compiled:
        scene.precompile()
        compiled = True
    else:
        scene.camera.update(scene.window, scene.handle_input)
        scene.render()
        scene.show()
