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
from fluidform.Primitives import Box, Cylinder, Helix, Pipe, RevolutionSolid
from fluidform.SceneRenderer import Scene, BuildVolume
from fluidform.GeometryObject import Material
from fluidform.InjectorPlate import CircularHolePattern, make_injector_plate
from fluidform.MarchingCubes import MarchingCubes
from fluidform.Printability import PrintabilityAnalyser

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
#  SCENE GEOMETRY  — comprehensive printable engine assembly
# ============================================================================

S        = 1000.0   # m → mm scale factor
THROAT_Y = 80.0     # world-Y of nozzle throat (mm)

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
wall_col   = _MAT_COLOUR.get(WALL_MATERIAL, ti.Vector([0.7, 0.7, 0.7]))
wall_rough = 0.12 if "Al" in WALL_MATERIAL else 0.28
wall_mat   = Material(color=wall_col, roughness=wall_rough, metallic=0.95)
flange_mat = Material(color=wall_col * 0.88, roughness=0.18, metallic=0.90)
inj_mat    = Material(color=ti.Vector([0.58, 0.58, 0.63]),
                      roughness=0.06, metallic=0.98)

# ── Key dimensions (mm) ──────────────────────────────────────────────────────
r_ch_mm   = nd.r_chamber * S       # chamber bore radius
r_exit_mm = nd.r_exit    * S       # nozzle exit radius
wall_mm   = TW_M * S               # structural wall thickness  (= wall_thick_mm)
ch_w_mm   = CW_M * S               # cooling-channel width  (mm)
ch_h_mm   = CH_M * S               # cooling-channel height (mm)

# Y extents of the physics profile
z_min_mm     = min(z for _, z in bore_profile) * S   # most-upstream profile z (< 0)
z_max_mm     = max(z for _, z in bore_profile) * S   # nozzle-exit z (> 0)

# Cylindrical chamber section prepended to the convergent nozzle
chamber_h_mm = abs(z_min_mm) * 0.80
chamber_cy   = THROAT_Y + z_min_mm - chamber_h_mm * 0.5

# ── 1. NOZZLE WALL (convergent + divergent bell) ──────────────────────────────
#   RevolutionSolid of closed bore+outer profile → hollow nozzle wall
bore_scene   = to_scene(bore_profile)
outer_scene  = to_scene(outer_profile)
closed_scene = bore_scene + list(reversed(outer_scene))

nozzle_wall = RevolutionSolid(
    profile=closed_scene,
    center=ti.Vector([0.0, 0.0, 0.0]),
    grid_res=80,
)
nozzle_wall.material = wall_mat

# ── 2. REGENERATIVELY COOLED CHAMBER WALL ────────────────────────────────────
#   Build a thick-walled cylinder then subtract helical cooling channels.
#
#   Wall cross-section (radial):
#     inner bore  : 0            → r_ch_mm
#     structural  : r_ch_mm      → r_ch_mm + wall_mm
#     channels    : r_ch_mm + wall_mm → r_ch_mm + wall_mm + ch_h_mm
#     outer jacket: r_ch_mm + wall_mm + ch_h_mm → r_ch_mm + wall_mm + ch_h_mm + wall_mm
#
jacket_or   = r_ch_mm + wall_mm + ch_h_mm + wall_mm   # outer jacket radius

chamber_outer = Cylinder(
    radius=jacket_or,
    height=chamber_h_mm,
    center=ti.Vector([0.0, chamber_cy, 0.0]),
)
chamber_bore = Cylinder(
    radius=r_ch_mm - 0.1,          # tiny undersize → clean union with nozzle bore
    height=chamber_h_mm + 2.0,     # slightly taller → no end-cap artefacts
    center=ti.Vector([0.0, chamber_cy, 0.0]),
)
chamber_wall = chamber_outer.subtraction(chamber_bore)
chamber_wall.material = wall_mat

# Helical cooling channels — subtracted from the chamber jacket
channel_r     = r_ch_mm + wall_mm + ch_h_mm * 0.5   # channel-centreline radius
channel_pitch = chamber_h_mm / max(1, N_CH // 4)     # axial pitch per turn
channel_tube  = min(ch_w_mm, ch_h_mm) * 0.45         # tube radius ≈ half smaller dim

for i in range(N_CH):
    ao   = 2.0 * math.pi * i / N_CH
    quat = ti.Vector([0.0, math.sin(ao / 2.0), 0.0, math.cos(ao / 2.0)])
    ch   = Helix(
        radius=channel_r,
        height=chamber_h_mm * 0.94,
        pitch=channel_pitch,
        thickness=channel_tube,
        center=ti.Vector([0.0, chamber_cy, 0.0]),
        orientation=quat,
    )
    chamber_wall = chamber_wall.subtraction(ch)

# ── 3. INJECTOR PLATE ────────────────────────────────────────────────────────
#   Physics-sized orifice pattern: ox on inner ring, fuel on outer ring.
#   Manifold pockets, central igniter port, and bolt holes included.
PLATE_THICK = 12.0   # mm
inj_plate_y  = chamber_cy - chamber_h_mm * 0.5 - PLATE_THICK * 0.5 - 1.5

injector_plate = make_injector_plate(
    center_y      = inj_plate_y,
    r_chamber_mm  = r_ch_mm,
    wall_mm       = wall_mm,
    d_ox_mm       = d_ox   * 1000.0,
    n_ox          = 30,
    d_fuel_mm     = d_fuel * 1000.0,
    n_fuel        = 30,
    plate_thick_mm= PLATE_THICK,
    n_bolts       = 8,
)
injector_plate.material = inj_mat

# ── 4. CHAMBER–INJECTOR FLANGE ───────────────────────────────────────────────
#   Annular ring at the upstream end of the chamber wall, with bolt holes.
inj_flange_y  = chamber_cy - chamber_h_mm * 0.5
inj_flange_r  = jacket_or + 4.0   # flange outer radius
INFL_THICK    = 8.0

inj_flange = Cylinder(
    radius=inj_flange_r,
    height=INFL_THICK,
    center=ti.Vector([0.0, inj_flange_y - INFL_THICK * 0.5, 0.0]),
)
inj_flange = inj_flange.subtraction(
    CircularHolePattern(
        ring_radius=jacket_or + 1.8,
        hole_radius=2.5,
        hole_height=INFL_THICK + 2.0,
        n_holes=8,
        center=ti.Vector([0.0, inj_flange_y - INFL_THICK * 0.5, 0.0]),
    )
)
# Clear the chamber bore through the flange
inj_flange = inj_flange.subtraction(
    Cylinder(
        radius=r_ch_mm - 0.1,
        height=INFL_THICK + 2.0,
        center=ti.Vector([0.0, inj_flange_y - INFL_THICK * 0.5, 0.0]),
    )
)
inj_flange.material = flange_mat

# ── 5. NOZZLE-EXIT FLANGE ────────────────────────────────────────────────────
exit_y       = z_max_mm + THROAT_Y
exit_flange_r = r_exit_mm + (r_exit_mm - nd.r_throat * S) * 0.35 + 6.0
EXFL_THICK   = 8.0

exit_flange = Cylinder(
    radius=exit_flange_r,
    height=EXFL_THICK,
    center=ti.Vector([0.0, exit_y + EXFL_THICK * 0.5, 0.0]),
)
exit_flange = exit_flange.subtraction(
    CircularHolePattern(
        ring_radius=r_exit_mm * 1.15,
        hole_radius=3.0,
        hole_height=EXFL_THICK + 2.0,
        n_holes=6,
        center=ti.Vector([0.0, exit_y + EXFL_THICK * 0.5, 0.0]),
    )
)
# Clear the nozzle bore through the flange
exit_flange = exit_flange.subtraction(
    Cylinder(
        radius=r_exit_mm + 0.5,
        height=EXFL_THICK + 2.0,
        center=ti.Vector([0.0, exit_y + EXFL_THICK * 0.5, 0.0]),
    )
)
exit_flange.material = flange_mat

# ── 6. PROPELLANT INLET PORTS ────────────────────────────────────────────────
#   Two radial Ø inlet_d tubes tangent to the cooling jacket, offset ±Y so
#   they connect to the upper (ox) and lower (fuel) ends of the jacket.
#   Oriented along X (quaternion: 90° rotation around Z).
inlet_d     = max(5.0, math.sqrt(nd.mass_flow) * 18.0)  # port bore radius, mm
inlet_tube_r = inlet_d / 2.0
inlet_tube_h = jacket_or * 2.2                            # tube length (through jacket)
ROT90_Z = ti.Vector([0.0, 0.0, -math.sqrt(0.5), math.sqrt(0.5)])  # axis along X

ox_port_y   = chamber_cy + chamber_h_mm * 0.25
fuel_port_y = chamber_cy - chamber_h_mm * 0.25

ox_port = Cylinder(
    radius=inlet_tube_r,
    height=inlet_tube_h,
    center=ti.Vector([0.0, ox_port_y, 0.0]),
    orientation=ROT90_Z,
)
ox_port.material = wall_mat

fuel_port = Cylinder(
    radius=inlet_tube_r,
    height=inlet_tube_h,
    center=ti.Vector([0.0, fuel_port_y, 0.0]),
    orientation=ROT90_Z,
)
fuel_port.material = wall_mat

# Hollow the bores through the chamber wall where the ports connect
ox_bore = Cylinder(
    radius=inlet_tube_r - wall_mm * 0.5,
    height=inlet_tube_h + 2.0,
    center=ti.Vector([0.0, ox_port_y, 0.0]),
    orientation=ROT90_Z,
)
fuel_bore = Cylinder(
    radius=inlet_tube_r - wall_mm * 0.5,
    height=inlet_tube_h + 2.0,
    center=ti.Vector([0.0, fuel_port_y, 0.0]),
    orientation=ROT90_Z,
)
chamber_wall = chamber_wall.subtraction(ox_bore).subtraction(fuel_bore)

print(f"\n  Injector plate: Ø{(r_ch_mm + wall_mm + 4.0)*2:.1f} mm disc, "
      f"t={PLATE_THICK:.0f} mm")
print(f"  Ox orifices  : 30 × Ø{d_ox*1000:.2f} mm on r={r_ch_mm*0.38:.1f} mm circle")
print(f"  Fuel orifices: 30 × Ø{d_fuel*1000:.2f} mm on r={r_ch_mm*0.68:.1f} mm circle")
print(f"  Cooling jacket: OD={jacket_or*2:.1f} mm, {N_CH} helical channels "
      f"Ø{channel_tube*2:.2f} mm tube")
print(f"  Inlet ports  : Ø{inlet_d:.1f} mm  (ox @ Y={ox_port_y:.1f} mm, "
      f"fuel @ Y={fuel_port_y:.1f} mm)")


# ============================================================================
#  STL EXPORT + PRINTABILITY REPORT
# ============================================================================

# Full assembly list (all solid bodies)
assembly = [
    nozzle_wall,
    chamber_wall,
    injector_plate,
    inj_flange,
    exit_flange,
    ox_port,
    fuel_port,
]

if EXPORT_STL:
    # Build bounding box around the full engine
    engine_ymin = inj_plate_y - PLATE_THICK
    engine_ymax = exit_y + EXFL_THICK + 2.0
    engine_xmax = max(exit_flange_r, inj_flange_r) + 5.0

    export_bv = BuildVolume(
        center=[0.0, (engine_ymin + engine_ymax) * 0.5, 0.0],
        size=[engine_xmax * 2.2, (engine_ymax - engine_ymin) * 1.1,
              engine_xmax * 2.2],
        shape="box",
    )

    print("\n  Exporting STL …")
    export_scene = Scene(
        objects=assembly,
        build_volume=export_bv,
        headless=True,
    )

    stl_path = "rocket_engine_1kN.stl"
    MarchingCubes.export_sdf_to_stl(export_scene, stl_path, resolution=256)
    print(f"  → {stl_path}")

    # Cutaway half for inspection
    cutaway_box = Box(
        center=ti.Vector([engine_xmax * 0.6, (engine_ymin + engine_ymax) * 0.5, 0.0]),
        bounds=ti.Vector([engine_xmax * 1.2,
                          (engine_ymax - engine_ymin) * 1.2,
                          engine_xmax * 2.4]),
    )
    cutaway_assembly = []
    for obj in assembly:
        c = obj.subtraction(cutaway_box)
        c.material = obj.material
        cutaway_assembly.append(c)

    cutaway_scene = Scene(
        objects=cutaway_assembly,
        build_volume=export_bv,
        headless=True,
    )
    cut_path = "rocket_engine_1kN_cutaway.stl"
    MarchingCubes.export_sdf_to_stl(cutaway_scene, cut_path, resolution=256)
    print(f"  → {cut_path}")

    # Printability report
    print("\n  Running printability analysis …")
    analyser = PrintabilityAnalyser(export_scene, build_volume=export_bv,
                                    resolution=64)
    report = analyser.analyse(build_direction=[0.0, 1.0, 0.0])
    report.print_summary()

    # Minimum feature-size check
    min_feature = min(channel_tube * 2, d_ox * 1000, d_fuel * 1000)
    print(f"  Minimum feature sizes:")
    print(f"    Throat radius   : {nd.r_throat*1000:.2f} mm")
    print(f"    Cooling tube Ø  : {channel_tube*2:.2f} mm")
    print(f"    Ox orifice Ø    : {d_ox*1000:.2f} mm")
    print(f"    Fuel orifice Ø  : {d_fuel*1000:.2f} mm")
    print(f"    Smallest feature: {min_feature:.2f} mm  "
          f"{'✓ printable (≥ 0.4 mm)' if min_feature >= 0.4 else '⚠ below 0.4 mm — check printer resolution'}")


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

# Cutaway half for the interactive viewer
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
