"""
1 kN N2O/Ethanol Rocket Engine — Advanced FluidForm Example
============================================================

Demonstrates the full physics-driven design workflow with multi-variable
optimisation for the cooling system, comparing CuCrZr and Al6061-T6.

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
  python Examples/advanced_rocket_engine.py

Edit SETTINGS below to switch materials or disable the optimizer.
"""

import math
import taichi as ti

# --- FluidForm ---------------------------------------------------------------
from fluidform.Primitives import Box, Cylinder, Helix, RevolutionSolid
from fluidform.SceneRenderer import Scene, BuildVolume
from fluidform.GeometryObject import Material

# --- Physics -----------------------------------------------------------------
from fluidform.Physics.combustion import PropellantThermo
from fluidform.Physics.nozzle_design import NozzleDesign
from fluidform.Physics.heat_transfer import WALL_MATERIALS
from fluidform.Physics.pipe_hydraulics import ShowerheadInjector
from fluidform.Physics.optimization import (
    EngineOptimizer, ETHANOL_COOLANT,
    compare_coolants, print_comparison_table, standard_n2o_ethanol_scenarios,
)


# ============================================================================
#  SETTINGS
# ============================================================================

WALL_MATERIAL      = "CuCrZr"   # "CuCrZr" | "Al6061_T6" | "Al7075_T6" | "Inconel_625"
FILM_COOLING_ETA   = 0.0         # 0.0 = no film cooling; 0.10 = 10% of fuel mass flow
RUN_OPTIMIZER      = True        # False = use fixed default vars (faster start)
SHOW_SENSITIVITY   = True
THRUST             = 1000.0      # N
EXPANSION_RATIO    = 40.0        # A_e / A*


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
#  SCENE GEOMETRY
# ============================================================================

S = 1000.0       # m → mm
THROAT_Y = 80.0  # world-Y of throat

def to_scene(profile):
    return [(r * S, z * S + THROAT_Y) for r, z in profile]

closed_scene = to_scene(closed_profile)

r_ch_mm      = nd.r_chamber * S
z_min_mm     = min(z for _, z in bore_profile) * S
chamber_h_mm = abs(z_min_mm) * 0.80
chamber_cy   = THROAT_Y + z_min_mm - chamber_h_mm * 0.5

_MAT_COLOUR = {
    "CuCrZr":     ti.Vector([0.72, 0.46, 0.22]),
    "Al6061_T6":  ti.Vector([0.84, 0.87, 0.90]),
    "Al7075_T6":  ti.Vector([0.79, 0.83, 0.87]),
    "Inconel_625":ti.Vector([0.75, 0.72, 0.70]),
}
wall_col   = _MAT_COLOUR.get(WALL_MATERIAL, ti.Vector([0.7, 0.7, 0.7]))
wall_rough = 0.12 if "Al" in WALL_MATERIAL else 0.28

# Nozzle wall
nozzle_wall = RevolutionSolid(
    profile=closed_scene,
    center=ti.Vector([0.0, 0.0, 0.0]),
    grid_res=80,
)
nozzle_wall.material = Material(color=wall_col, roughness=wall_rough, metallic=0.95)

# Chamber
chamber = Cylinder(
    radius=r_ch_mm, height=chamber_h_mm,
    center=ti.Vector([0.0, chamber_cy, 0.0]),
)
chamber.material = Material(color=wall_col, roughness=wall_rough, metallic=0.95)

# Cooling channels
helix_r = (r_ch_mm + TW_M * S) * 1.04
channels = []
for i in range(N_CH):
    ao = 2.0 * math.pi * i / N_CH
    quat = ti.Vector([0.0, math.sin(ao / 2.0), 0.0, math.cos(ao / 2.0)])
    helix = Helix(
        radius=helix_r,
        height=chamber_h_mm * 0.88,
        pitch=chamber_h_mm * 0.88 / max(1, N_CH // 4),
        thickness=min(CW_M, CH_M) * S * 1.5,
        center=ti.Vector([0.0, chamber_cy, 0.0]),
        orientation=quat,
    )
    helix.material = Material(color=wall_col * 1.12, roughness=0.08, metallic=1.0)
    channels.append(helix)

# Injector plate
inj_y = chamber_cy - chamber_h_mm * 0.5 - 5.0
inj_plate = Box(
    center=ti.Vector([0.0, inj_y, 0.0]),
    bounds=ti.Vector([r_ch_mm * 2.3, 9.0, r_ch_mm * 2.3]),
)
inj_plate.material = Material(
    color=ti.Vector([0.58, 0.58, 0.63]), roughness=0.06, metallic=0.98,
)

# Cutaway
cutaway = Box(
    center=ti.Vector([100.0, THROAT_Y, 0.0]),
    bounds=ti.Vector([100.0, 300.0, 300.0]),
)
nozzle_cut  = nozzle_wall.subtraction(cutaway)
chamber_cut = chamber.subtraction(cutaway)
inj_cut     = inj_plate.subtraction(cutaway)
nozzle_cut.material  = nozzle_wall.material
chamber_cut.material = chamber.material
inj_cut.material     = inj_plate.material

ch_objects = []
for i, h in enumerate(channels):
    if i % 2 == 0:
        hc = h.subtraction(cutaway)
        hc.material = h.material
        ch_objects.append(hc)
    else:
        ch_objects.append(h)


# ============================================================================
#  RENDER
# ============================================================================

build_volume = BuildVolume(
    center=[0.0, THROAT_Y, 0.0],
    size=[300.0, 300.0, 300.0], shape="box",
)

scene = Scene(
    name=f"1 kN N2O/Ethanol [{WALL_MATERIAL}]",
    res=(1280, 720),
    build_volume=build_volume,
    theme="Classic",
    show_controls=True,
    objects=[nozzle_cut, chamber_cut, inj_cut] + ch_objects,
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
