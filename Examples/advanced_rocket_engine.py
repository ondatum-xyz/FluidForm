"""
1 kN LOx/Ethanol Rocket Engine — Advanced FluidForm Example
============================================================

Full design chain:
  1. Combustion thermochemistry  → T_c, γ, M_mol, c*
  2. Isentropic nozzle sizing    → r_throat, r_exit, mass flow, Isp
  3. Rao parabolic bell contour  → [(r, z)] profile
  4. Bartz heat transfer         → q(z), T_wall(z) profiles
  5. Dittus-Boelter regen cooling → h_coolant, ΔP_cooling
  6. Showerhead injector sizing  → d_hole, ΔP_inj

Geometry rendered:
  • Nozzle wall (RevolutionSolid from Rao profile, Inconel 625)
  • 16 helical cooling channels (Helix primitives, copper alloy)
  • Combustion chamber (Cylinder, copper alloy)
  • Injector plate (Box with booleans)
  • Cutaway section (Box subtraction revealing the interior)
  • Printed design summary table in console

Run:
  python Examples/advanced_rocket_engine.py
"""

import math
import taichi as ti

# --- FluidForm imports -------------------------------------------------------
from fluidform.Primitives import Box, Cylinder, Helix, Pipe, RevolutionSolid
from fluidform.SceneRenderer import Scene, BuildVolume
from fluidform.Assets.Library import MaterialsLibrary
from fluidform.GeometryObject import Material

# --- Physics layer imports ---------------------------------------------------
from fluidform.Physics.gas_models import CaloricallyPerfectGas
from fluidform.Physics.combustion import PropellantThermo
from fluidform.Physics.isentropic_flow import IsentropicFlow
from fluidform.Physics.nozzle_design import NozzleDesign
from fluidform.Physics.heat_transfer import (
    BartzCorrelation, CoolingChannel, WallConductionStack, AxialHeatProfile
)
from fluidform.Physics.pipe_hydraulics import ShowerheadInjector, PipeLine


# ============================================================================
#  STEP 1 — Combustion thermochemistry
# ============================================================================

THRUST       = 1000.0   # N
P_CHAMBER    = 3.0e6    # Pa  (30 bar)
OF_RATIO     = 2.4      # Slightly fuel-rich for thermal management
EPSILON      = 60.0     # Expansion ratio A_e / A*
P_AMBIENT    = 0.0      # Vacuum (design point)

thermo = PropellantThermo(
    pair_key="LOx_Ethanol",
    of_ratio=OF_RATIO,
    P_chamber=P_CHAMBER,
)

T_c   = thermo.T_chamber()           # K
gamma = thermo.effective_gamma()      # dimensionless
M_mol = thermo.effective_M_mol()      # kg/mol
c_star_val = thermo.c_star()          # m/s

gas = thermo.gas_model()              # CaloricallyPerfectGas

print("\n" + "=" * 60)
print("  LOx/Ethanol 1 kN Rocket Engine — Design Output")
print("=" * 60)
print(f"  Propellant pair    : LOx / Ethanol")
print(f"  O/F ratio          : {OF_RATIO:.2f}")
print(f"  Chamber pressure   : {P_CHAMBER/1e6:.1f} MPa")
print(f"  Adiabatic T_c      : {T_c:.0f} K")
print(f"  Effective γ        : {gamma:.3f}")
print(f"  Effective M_mol    : {M_mol*1000:.1f} g/mol")
print(f"  c*                 : {c_star_val:.1f} m/s")


# ============================================================================
#  STEP 2 — Isentropic nozzle sizing
# ============================================================================

nd = NozzleDesign(
    gas=gas,
    T_chamber=T_c,
    P_chamber=P_CHAMBER,
    thrust=THRUST,
    expansion_ratio=EPSILON,
    P_ambient=P_AMBIENT,
    nozzle_type="rao",
    half_angle_deg=15.0,
    convergent_half_angle_deg=30.0,
    contraction_ratio=8.0,
    n_points=300,
)

r_throat    = nd.r_throat           # m
r_exit      = nd.r_exit             # m
r_chamber   = nd.r_chamber          # m
mass_flow   = nd.mass_flow          # kg/s
Isp         = nd.Isp                # s
CF          = nd.CF

print(f"\n  Thrust             : {THRUST:.0f} N")
print(f"  Mass flow          : {mass_flow:.4f} kg/s")
print(f"  Expansion ratio    : {EPSILON:.0f}")
print(f"  Exit Mach          : {nd.M_exit:.2f}")
print(f"  CF                 : {CF:.3f}")
print(f"  Isp (vacuum)       : {Isp:.1f} s")
print(f"  Throat radius r*   : {r_throat*1000:.2f} mm")
print(f"  Exit radius r_e    : {r_exit*1000:.2f} mm")
print(f"  Chamber radius r_c : {r_chamber*1000:.2f} mm")


# ============================================================================
#  STEP 3 — Nozzle contour and wall profile
# ============================================================================

# Inner-bore profile: [(r, z)] from chamber inlet to exit
bore_profile = nd.full_profile()   # [(r_m, z_m), ...]

# Build a closed wall profile by offsetting inward r by wall_thickness
WALL_THICKNESS = 0.002   # 2 mm wall
closed_profile = []

# Outer wall (parallel offset outward in r)
outer = [(r + WALL_THICKNESS, z) for r, z in bore_profile]

# Close at the entry (combustion-chamber end) and exit plane
entry_r = bore_profile[0][0]
entry_z = bore_profile[0][1]
exit_r  = bore_profile[-1][0]
exit_z  = bore_profile[-1][1]

# Build closed polygon: bore forward, then outer backward
closed_profile = bore_profile + list(reversed(outer))

# Get Mach number profile for heat transfer
bore_with_mach = nd.full_profile_with_mach()   # [(r, z, M)]


# ============================================================================
#  STEP 4 — Bartz heat transfer
# ============================================================================

# Gas properties at flame conditions (approximate)
MU_GAS   = 8.0e-5   # Pa·s
PR_GAS   = 0.55
CP_GAS   = gas.Cp   # J/(kg·K)
R_CURV   = 0.382 * r_throat  # throat radius of curvature

bartz = BartzCorrelation(
    gas_gamma=gamma,
    mu_gas=MU_GAS,
    Pr_gas=PR_GAS,
    Cp_gas=CP_GAS,
    c_star=c_star_val,
    P0=P_CHAMBER,
    r_c=R_CURV,
    r_throat=r_throat,
)

# Wall: 2 mm Inconel-625 liner
wall_stack = WallConductionStack()
wall_stack.add_material("Inconel_625", thickness=0.002)

# Coolant side
N_CHANNELS   = 16
CHAN_H       = 0.003    # channel height, m
CHAN_W       = 0.003    # channel width, m
D_h = 2 * (CHAN_H * CHAN_W) / (CHAN_H + CHAN_W)   # hydraulic diameter
A_c = CHAN_H * CHAN_W

# Ethanol properties at ~200 K (cryogenic feed)
MU_ETHANOL   = 4.0e-4    # Pa·s
PR_ETHANOL   = 6.0
K_ETHANOL    = 0.17      # W/(m·K)
RHO_ETHANOL  = 800.0     # kg/m³

mdot_fuel = mass_flow / (1.0 + OF_RATIO)   # fuel mass flow, kg/s

cooling_ch = CoolingChannel(
    hydraulic_diameter=D_h,
    channel_area=A_c,
    n_channels=N_CHANNELS,
)
h_c = cooling_ch.h_coolant(
    mass_flow_total=mdot_fuel,
    mu=MU_ETHANOL,
    Pr=PR_ETHANOL,
    k_fluid=K_ETHANOL,
)

axial = AxialHeatProfile(bartz, wall_stack, h_coolant=h_c, T_coolant=200.0)
q_profile, T_wall_profile = axial.compute(bore_with_mach, T_c)

q_peak = max(q_profile) if q_profile else 0.0
T_wall_peak = max(T_wall_profile) if T_wall_profile else 0.0

print(f"\n  Peak heat flux     : {q_peak/1e6:.2f} MW/m²")
print(f"  Peak T_wall (hot)  : {T_wall_peak:.0f} K")
print(f"  Coolant h_c        : {h_c:.0f} W/(m²·K)")
print(f"  N cooling channels : {N_CHANNELS}")
print(f"  Channel D_h        : {D_h*1000:.2f} mm")


# ============================================================================
#  STEP 5 — Injector sizing
# ============================================================================

DP_INJ_FRAC  = 0.20    # ΔP_inj = 20% of P_chamber (typical)
DP_INJECTOR  = DP_INJ_FRAC * P_CHAMBER

mdot_ox   = mass_flow * OF_RATIO / (1.0 + OF_RATIO)
mdot_fuel = mass_flow / (1.0 + OF_RATIO)

N_OX_HOLES   = 30
N_FUEL_HOLES = 30

from fluidform.Physics.pipe_hydraulics import Orifice
RHO_LOX      = 1140.0    # kg/m³ (liquid oxygen at 90 K)

inj_ox   = ShowerheadInjector(N_OX_HOLES,   Cd=0.70)
inj_fuel = ShowerheadInjector(N_FUEL_HOLES, Cd=0.70)
d_ox   = inj_ox.hole_diameter(mdot_ox,   DP_INJECTOR, RHO_LOX)
d_fuel = inj_fuel.hole_diameter(mdot_fuel, DP_INJECTOR, RHO_ETHANOL)

print(f"\n  Injector ΔP        : {DP_INJECTOR/1e3:.0f} kPa")
print(f"  LOx hole Ø         : {d_ox*1000:.2f} mm  (×{N_OX_HOLES})")
print(f"  Ethanol hole Ø     : {d_fuel*1000:.2f} mm  (×{N_FUEL_HOLES})")
print("=" * 60 + "\n")


# ============================================================================
#  STEP 6 — Scale to scene units (1 scene unit = 1 mm)
# ============================================================================

S = 1000.0    # metres → millimetres

def scale_profile(profile):
    return [(r * S, z * S) for r, z in profile]

closed_profile_mm = scale_profile(closed_profile)

# Key dimensions in mm
r_throat_mm   = r_throat  * S
r_exit_mm     = r_exit    * S
r_chamber_mm  = r_chamber * S

# Find z-range of the nozzle
z_min_mm = min(z for _, z in bore_profile) * S
z_max_mm = max(z for _, z in bore_profile) * S
nozzle_length_mm = z_max_mm - z_min_mm
chamber_length_mm = abs(z_min_mm) * 0.8   # approximate chamber length

# Scene origin: throat at (0, 0, 0), nozzle exits upward (+Y)
# We map: profile z → world Y, profile r → world XZ

# Offset all geometry so throat is at scene Y=0 and chamber is below
THROAT_Y = 60.0    # world Y position of throat


# ============================================================================
#  STEP 7 — Build geometry
# ============================================================================

mat_lib = MaterialsLibrary()

# --- Nozzle wall (RevolutionSolid) ---
# The profile z-axis maps to world Y.  Center the throat at THROAT_Y.
# We need to offset the profile: add THROAT_Y to the z coordinate.
offset_profile_mm = [(r, z + THROAT_Y) for r, z in closed_profile_mm]

nozzle_wall = RevolutionSolid(
    profile=offset_profile_mm,
    center=ti.Vector([0.0, 0.0, 0.0]),
    grid_res=80,
)
nozzle_wall.material = Material(
    color=ti.Vector([0.8, 0.75, 0.70]),
    roughness=0.3,
    metallic=0.95,
)

# --- Combustion chamber (Cylinder above the convergent section) ---
chamber_height_mm = chamber_length_mm
chamber_center_y  = THROAT_Y + z_min_mm - chamber_height_mm * 0.5

chamber = Cylinder(
    radius=r_chamber_mm,
    height=chamber_height_mm,
    center=ti.Vector([0.0, chamber_center_y, 0.0]),
)
chamber.material = Material(
    color=ti.Vector([0.85, 0.65, 0.45]),
    roughness=0.2,
    metallic=0.98,
)

# --- 16 Helical cooling channels ---
# Helices wrap around the nozzle outer wall in the cylindrical chamber region
cooling_channels = []
helix_radius_mm = (r_chamber_mm + WALL_THICKNESS * S) * 1.05

for i in range(N_CHANNELS):
    angle_offset = (2.0 * math.pi * i) / N_CHANNELS
    # Rotate each helix's start position by offset
    quat = ti.Vector([
        0.0,
        math.sin(angle_offset / 2.0),
        0.0,
        math.cos(angle_offset / 2.0),
    ])
    helix = Helix(
        radius=helix_radius_mm,
        height=chamber_height_mm * 0.9,
        pitch=chamber_height_mm * 0.9 / (N_CHANNELS / 4),
        thickness=1.5,
        center=ti.Vector([0.0, chamber_center_y, 0.0]),
        orientation=quat,
    )
    helix.material = Material(
        color=ti.Vector([0.95, 0.72, 0.30]),
        roughness=0.15,
        metallic=1.0,
    )
    cooling_channels.append(helix)

# --- Injector plate ---
inj_plate_y  = chamber_center_y - chamber_height_mm * 0.5 - 4.0
inj_plate = Box(
    center=ti.Vector([0.0, inj_plate_y, 0.0]),
    bounds=ti.Vector([r_chamber_mm * 2.2, 8.0, r_chamber_mm * 2.2]),
)
inj_plate.material = Material(
    color=ti.Vector([0.7, 0.7, 0.75]),
    roughness=0.1,
    metallic=0.98,
)

# --- Cutaway (reveal the interior) ---
# Subtract a half-space box to cut the engine in half along the X-Z plane
cutaway_box = Box(
    center=ti.Vector([60.0, THROAT_Y, 0.0]),
    bounds=ti.Vector([100.0, 250.0, 250.0]),
)

# Apply cutaway to nozzle wall, chamber, and injector plate
nozzle_wall_cut = nozzle_wall.subtraction(cutaway_box)
nozzle_wall_cut.material = nozzle_wall.material

chamber_cut = chamber.subtraction(cutaway_box)
chamber_cut.material = chamber.material

inj_plate_cut = inj_plate.subtraction(cutaway_box)
inj_plate_cut.material = inj_plate.material

# Apply cutaway to half the cooling channels (show a sample)
visible_channels = []
for i, helix in enumerate(cooling_channels):
    if i % 2 == 0:
        ch_cut = helix.subtraction(cutaway_box)
        ch_cut.material = helix.material
        visible_channels.append(ch_cut)
    else:
        visible_channels.append(helix)


# ============================================================================
#  STEP 8 — Scene setup and render loop
# ============================================================================

build_volume = BuildVolume(
    center=[0.0, THROAT_Y, 0.0],
    size=[300.0, 300.0, 300.0],
    shape="box",
)

all_objects = (
    [nozzle_wall_cut, chamber_cut, inj_plate_cut]
    + visible_channels
)

scene = Scene(
    name="1 kN LOx/Ethanol Rocket Engine",
    res=(1280, 720),
    build_volume=build_volume,
    theme="Classic",
    show_controls=True,
    objects=all_objects,
)

is_compiled = False
while scene.window.running:
    if not is_compiled:
        scene.precompile()
        is_compiled = True
    else:
        scene.camera.update(scene.window, scene.handle_input)
        scene.render()
        scene.show()
