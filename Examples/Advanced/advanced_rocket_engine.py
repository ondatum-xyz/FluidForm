"""
Advanced: 1 kN Pressure-Fed LOx/Ethanol Rocket Engine
=======================================================
Capstone example for the fluidform.Physics stack (GitHub issues #11-#18).

Runs a full first-principles engine design -- combustion, nozzle contour,
regenerative-cooling heat flux, coaxial swirl injector sizing, and
feed-line pressure drop -- then builds the resulting geometry: a
regeneratively-cooled tube-wall nozzle, a central coaxial swirl injector
element, and the injector plate, all shown with a quarter section cutaway.

Design flow
-----------
  1. PropellantThermo   -- adiabatic flame temperature, c*, gas properties
  2. NozzleDesign       -- Rao 80% bell contour from thrust + expansion ratio
  3. BartzCorrelation +
     AxialHeatProfile   -- peak wall heat flux / temperature along the bore
  4. SwirlInjector       -- coaxial swirl element sizing (ox post + fuel
                            annulus), each an independent simplex swirl
                            atomizer sharing one injector face
  5. PipeLine           -- feed-line pressure drop for both propellant legs
  6. Geometry:
       - RevolutionSolid nozzle wall, built as a single closed profile
         (outer contour + reversed inner contour) so the hollow wall needs
         zero CSG operations
       - A tube-wall regenerative cooling jacket: round tubes following
         the nozzle's own tapering exterior contour (Spline, GPU-baked)
       - A coaxial swirl injector element (oxidiser post + swirl chamber
         + tangential ports, fuel annulus + tangential ports)
       - A quarter-section cutaway (subtract one quadrant) applied to
         every part, since GeometryObject only allows one CSG operation
         per object (see GeometryObject._check_csg_chain_depth)

Run:
    python Examples/Advanced/advanced_rocket_engine.py

The design + geometry logic lives in build_engine() so it can be reused
headlessly by Renders/generate_rocket_engine_render.py without duplicating
the physics.
"""

import math
import taichi as ti

from fluidform.Primitives import RevolutionSolid, Box, Cylinder, Pipe, Spline
from fluidform.SceneRenderer import Scene, BuildVolume
from fluidform.Assets.Library import MaterialsLibrary

from fluidform.Physics.combustion import PropellantThermo
from fluidform.Physics.nozzle_design import NozzleDesign
from fluidform.Physics.heat_transfer import (
    BartzCorrelation, WallConductionStack, AxialHeatProfile,
)
from fluidform.Physics.pipe_hydraulics import PipeLine, SwirlInjector


# ═══════════════════════════════════════════════════════════════════════════
#  Quaternion helper -- orients a primitive's local +Y axis to point along
#  the tangential direction at angle theta around the world Y axis, for the
#  swirl injector's tangential inlet ports.
# ═══════════════════════════════════════════════════════════════════════════

def _axis_angle_quat(axis, angle_rad):
    ax, ay, az = axis
    n = math.sqrt(ax * ax + ay * ay + az * az)
    ax, ay, az = ax / n, ay / n, az / n
    s = math.sin(angle_rad / 2.0)
    return (ax * s, ay * s, az * s, math.cos(angle_rad / 2.0))


def _quat_mult(q1, q2):
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
    return (x, y, z, w)


def _tangential_quat(theta):
    """Local +Y -> (-sin(theta), 0, cos(theta)), verified via headless SDF probe:
    rotate +90 deg around X (local Y -> world +Z), then -theta around Y
    (world +Z -> tangential direction at angle theta)."""
    q_x90 = _axis_angle_quat((1.0, 0.0, 0.0), math.pi / 2.0)
    q_y = _axis_angle_quat((0.0, 1.0, 0.0), -theta)
    return _quat_mult(q_y, q_x90)


def build_engine():
    """Design and build the 1 kN LOx/Ethanol engine. Returns (objects, bv)."""
    mat = MaterialsLibrary()

    # ═════════════════════════════════════════════════════════════════════
    #  1. Combustion -- LOx / Ethanol, O/F = 1.3 (fuel-rich, improves cooling)
    # ═════════════════════════════════════════════════════════════════════

    P_CHAMBER = 20.0e5   # 20 bar
    OF_RATIO = 1.3
    THRUST = 1000.0      # N, vacuum
    EXPANSION_RATIO = 8.0
    WALL_THICKNESS_M = 0.002   # 2 mm CuCrZr, standard regen chamber wall

    thermo = PropellantThermo("LOx_Ethanol", of_ratio=OF_RATIO, P_chamber=P_CHAMBER)
    gas = thermo.gas_model()

    # ═════════════════════════════════════════════════════════════════════
    #  2. Nozzle contour -- Rao 80% bell sized from thrust + expansion ratio
    # ═════════════════════════════════════════════════════════════════════

    nozzle = NozzleDesign(
        gas=gas,
        T_chamber=thermo.T_chamber(),
        P_chamber=P_CHAMBER,
        thrust=THRUST,
        expansion_ratio=EXPANSION_RATIO,
        contraction_ratio=5.0,
        n_points=60,   # keep the profile compact -- RevolutionSolid bakes an
                       # SDF grid in pure Python, cost scales with profile size
    )

    # ═════════════════════════════════════════════════════════════════════
    #  3. Wall heat transfer -- Bartz hot-gas side + CuCrZr conduction
    # ═════════════════════════════════════════════════════════════════════

    bartz = BartzCorrelation(
        gas_gamma=gas.gamma,
        mu_gas=8.0e-5,      # Pa.s, typical combustion-product viscosity
        Pr_gas=0.6,         # typical for LOx/hydrocarbon combustion products
        Cp_gas=gas.Cp,
        c_star=thermo.c_star(),
        P0=P_CHAMBER,
        r_c=nozzle.r_curve,
        r_throat=nozzle.r_throat,
    )
    wall_stack = WallConductionStack().add_material("CuCrZr", WALL_THICKNESS_M)
    heat_profile = AxialHeatProfile(
        bartz, wall_stack,
        h_coolant=1.5e4,   # W/(m^2.K), representative ethanol-side coefficient
        T_coolant=250.0,   # K, ethanol coolant inlet temperature
    )
    stations = nozzle.full_profile_with_mach()
    q_profile, T_wall_profile = heat_profile.compute(stations, T0=thermo.T_chamber())
    peak_q = max(q_profile)
    peak_T_wall = max(T_wall_profile)

    # ═════════════════════════════════════════════════════════════════════
    #  4. Coaxial swirl injector sizing -- one central element, ox post +
    #     fuel annulus, each an independent simplex swirl atomizer sharing
    #     the injector face.
    # ═════════════════════════════════════════════════════════════════════

    RHO_LOX = 1141.0      # kg/m^3, liquid oxygen
    RHO_ETHANOL = 789.0   # kg/m^3, 95% ethanol
    DP_INJECTOR = 0.20 * P_CHAMBER

    m_dot_fuel = nozzle.mass_flow / (1.0 + OF_RATIO)
    m_dot_ox = nozzle.mass_flow - m_dot_fuel

    N_PORTS_OX = 3
    N_PORTS_FUEL = 6
    SWIRL_NUMBER = 2.5   # geometric characteristic A target, typical 1.5-4

    inj_ox, cd_ox = SwirlInjector.design_for_mass_flow(
        m_dot_ox, DP_INJECTOR, RHO_LOX, n_ports=N_PORTS_OX, swirl_number=SWIRL_NUMBER)
    inj_fuel, cd_fuel = SwirlInjector.design_for_mass_flow(
        m_dot_fuel, DP_INJECTOR, RHO_ETHANOL, n_ports=N_PORTS_FUEL, swirl_number=SWIRL_NUMBER)

    # ═════════════════════════════════════════════════════════════════════
    #  5. Feed line pressure drop -- ox and fuel legs, pressure-fed system
    # ═════════════════════════════════════════════════════════════════════

    feed_ox = PipeLine(diameter=0.008, length=0.5, roughness=1.5e-6)
    feed_ox.add_minor_loss("elbow_90", count=2)
    dP_feed_ox = feed_ox.pressure_drop(mass_flow=m_dot_ox, rho=RHO_LOX, mu=1.9e-4)

    feed_fuel = PipeLine(diameter=0.006, length=0.5, roughness=1.5e-6)
    feed_fuel.add_minor_loss("elbow_90", count=2)
    dP_feed_fuel = feed_fuel.pressure_drop(mass_flow=m_dot_fuel, rho=RHO_ETHANOL, mu=1.2e-3)

    # ═════════════════════════════════════════════════════════════════════
    #  Console design summary
    # ═════════════════════════════════════════════════════════════════════

    print("\n" + "=" * 60)
    print("  1 kN LOx/Ethanol Engine -- Design Summary")
    print("=" * 60)
    print("  COMBUSTION")
    print(f"    O/F ratio          : {OF_RATIO:6.2f}  (stoich: {thermo.pair.of_stoich:.2f})")
    print(f"    T_chamber (frozen) : {thermo.T_chamber():7.0f} K")
    print(f"    gamma_effective    : {thermo.effective_gamma():7.3f}")
    print(f"    Mean molar mass    : {thermo.effective_M_mol()*1000.0:7.2f} g/mol")
    print(f"    c*                 : {thermo.c_star():7.0f} m/s")

    nozzle.print_summary()

    print("  THERMAL (peak along bore)")
    print(f"    Peak heat flux     : {peak_q/1e6:7.2f} MW/m^2")
    print(f"    Peak wall temp     : {peak_T_wall:7.0f} K  "
          f"({'OK' if peak_T_wall < 773.0 else 'EXCEEDS'} CuCrZr 773 K limit)")

    print("\n  COAXIAL SWIRL INJECTOR (single central element)")
    print(f"    Ox post   : {inj_ox}")
    print(f"    Fuel ann. : {inj_fuel}")
    print(f"    Injector dP        : {DP_INJECTOR/1e5:.1f} bar "
          f"({DP_INJECTOR/P_CHAMBER*100:.0f}% of Pc)")

    print("\n  FEED LINES")
    print(f"    Ox line dP         : {dP_feed_ox/1e5:.2f} bar")
    print(f"    Fuel line dP       : {dP_feed_fuel/1e5:.2f} bar")
    print("=" * 60 + "\n")

    # ═════════════════════════════════════════════════════════════════════
    #  Geometry -- nozzle wall as a single-profile RevolutionSolid
    #
    #  RevolutionSolid.union/subtraction/intersection only stores ONE CSG
    #  operation per object (see GeometryObject._check_csg_chain_depth), so
    #  every part below gets exactly one op: the quarter-section cutaway.
    #  The hollow nozzle wall itself needs a second "operation" (outer minus
    #  inner) that it can't spare, so it's instead built as a SINGLE closed
    #  polygon: the outer contour from chamber to exit, then the inner
    #  contour reversed from exit back to chamber. RevolutionSolid
    #  auto-closes the last point back to the first, which caps the
    #  injector-end back face and the exit rim for free, at zero CSG cost.
    # ═════════════════════════════════════════════════════════════════════

    # Profile comes back in metres; scene primitives elsewhere in this
    # codebase are scaled roughly to millimetres (see
    # Examples/Advanced/example_injector_head.py), so convert for a nozzle
    # that reads at the right size next to other parts.
    profile_mm = [(r * 1000.0, z * 1000.0) for r, z in nozzle.full_profile()]
    wall_t_mm = WALL_THICKNESS_M * 1000.0

    outer_profile = [(r + wall_t_mm, z) for r, z in profile_mm]
    inner_profile = profile_mm
    wall_profile = outer_profile + list(reversed(inner_profile))

    z_min_mm = min(z for _, z in profile_mm)
    z_max_mm = max(z for _, z in profile_mm)
    r_out_max_mm = nozzle.r_exit * 1000.0 + wall_t_mm

    # Injector plate, flush against the chamber (back / -Y) end.
    plate_radius = nozzle.r_chamber * 1000.0 * 1.15
    plate_height = 4.0
    plate_y = z_min_mm - plate_height / 2.0 - 0.5

    # Anchor point behind the plate where the propellant feed lines "enter"
    # the injector body (visible as short stubs poking out the back).
    back_y = plate_y - plate_height / 2.0 - 8.0

    # ─────────────────────────────────────────────────────────────────────
    #  Quarter-section cutaway: subtract a single quadrant box (spanning
    #  the +X, +Z octant, full length of the engine) from every part. One
    #  Box instance is reused as the CSG operand across every subtraction
    #  (safe -- it is never itself CSG-composed -- see how generate_renders.py's
    #  build_scene() reuses one `gyroid_sheet` operand across three objects).
    # ─────────────────────────────────────────────────────────────────────

    y_lo_full = back_y - 2.0
    y_hi_full = z_max_mm
    y_mid_full = (y_lo_full + y_hi_full) / 2.0
    y_half_full = (y_hi_full - y_lo_full) / 2.0 * 1.05
    BIG = r_out_max_mm * 10.0

    quadrant_cutter = Box(
        center=ti.Vector([BIG / 2.0, y_mid_full, BIG / 2.0]),
        bounds=ti.Vector([BIG / 2.0, y_half_full, BIG / 2.0]),
    )

    def cut(obj):
        obj.subtraction(quadrant_cutter)
        return obj

    objects = []

    # --- Nozzle wall ---------------------------------------------------------

    nozzle_wall = RevolutionSolid(profile=wall_profile, center=ti.Vector([0.0, 0.0, 0.0]), grid_res=48)
    nozzle_wall.material = mat.copper
    objects.append(cut(nozzle_wall))

    # --- Regenerative cooling jacket: tube-wall construction ------------------
    # N round tubes follow the nozzle's own tapering OUTER contour (chamber
    # to exit), brazed against the structural wall -- the classical
    # "tube wall" regen-cooling technique (used on e.g. early Redstone/H-1
    # engines), rather than milled channels. A round Spline tube naturally
    # gives a solid tube; showing the coolant bore inside would need a
    # second CSG op (hollow tube minus the cutaway) that isn't available,
    # so tubes are shown solid, consistent with the rest of this assembly.

    N_TUBES = 8
    TUBE_R_MM = 1.5
    TUBE_GAP_MM = 0.3

    for i in range(N_TUBES):
        theta = 2.0 * math.pi * i / N_TUBES
        path = []
        for r_o, z in outer_profile:
            radius = r_o + TUBE_R_MM + TUBE_GAP_MM
            path.append([radius * math.cos(theta), z, radius * math.sin(theta)])
        tube = Spline(points=path, radius=TUBE_R_MM, adaptive=True)
        tube.material = mat.stainless_steel
        objects.append(cut(tube))

    # --- Injector plate --------------------------------------------------------

    injector_plate = Cylinder(radius=plate_radius, height=plate_height,
                               center=ti.Vector([0.0, plate_y, 0.0]))
    injector_plate.material = mat.stainless_steel
    objects.append(cut(injector_plate))

    # --- Coaxial swirl injector: oxidiser post ---------------------------------
    # Feed tube -> swirl chamber (tangential ports feed in here) -> exit
    # orifice, recessed slightly behind the injector face so the oxidiser
    # spray develops before meeting the fuel film (standard coaxial-swirl
    # practice).

    R_exit_ox_mm = inj_ox.R_exit * 1000.0
    R_in_ox_mm = inj_ox.R_in * 1000.0
    r_port_ox_mm = inj_ox.r_port * 1000.0

    injector_face_y = z_min_mm
    ox_recess_mm = 2.0
    ox_tip_y = injector_face_y - ox_recess_mm

    ox_exit_h_mm = 1.5
    ox_swirl_chamber_h_mm = 3.0
    # Chamber outer wall sits exactly at the tangential-port centreline
    # radius, so ports (centred on that radius) straddle the wall: half
    # the drilled stub visible outside, half reaching the swirl cavity.
    ox_swirl_chamber_r_mm = R_in_ox_mm
    ox_post_outer_r_mm = R_exit_ox_mm + 0.8

    ox_post_h_mm = (ox_tip_y - back_y) - ox_exit_h_mm - ox_swirl_chamber_h_mm
    y = back_y
    ox_post_center_y = y + ox_post_h_mm / 2.0; y += ox_post_h_mm
    ox_swirl_center_y = y + ox_swirl_chamber_h_mm / 2.0; y += ox_swirl_chamber_h_mm
    ox_exit_center_y = y + ox_exit_h_mm / 2.0; y += ox_exit_h_mm

    ox_post = Cylinder(radius=ox_post_outer_r_mm, height=ox_post_h_mm,
                        center=ti.Vector([0.0, ox_post_center_y, 0.0]))
    ox_post.material = mat.stainless_steel
    objects.append(cut(ox_post))

    ox_swirl_chamber = Cylinder(radius=ox_swirl_chamber_r_mm, height=ox_swirl_chamber_h_mm,
                                 center=ti.Vector([0.0, ox_swirl_center_y, 0.0]))
    ox_swirl_chamber.material = mat.stainless_steel
    objects.append(cut(ox_swirl_chamber))

    ox_exit = Cylinder(radius=R_exit_ox_mm, height=ox_exit_h_mm,
                        center=ti.Vector([0.0, ox_exit_center_y, 0.0]))
    ox_exit.material = mat.stainless_steel
    objects.append(cut(ox_exit))

    ox_port_len_mm = max(3.0, r_port_ox_mm * 4.0)
    for i in range(N_PORTS_OX):
        theta = 2.0 * math.pi * i / N_PORTS_OX
        qx, qy, qz, qw = _tangential_quat(theta)
        cx = R_in_ox_mm * math.cos(theta)
        cz = R_in_ox_mm * math.sin(theta)
        port = Cylinder(radius=r_port_ox_mm, height=ox_port_len_mm,
                         center=ti.Vector([cx, ox_swirl_center_y, cz]),
                         orientation=ti.Vector([qx, qy, qz, qw]))
        port.material = mat.stainless_steel
        objects.append(cut(port))

    # --- Coaxial swirl injector: fuel annulus ----------------------------------
    # A Pipe primitive is naturally an annulus (see Pipe.SDF), so the fuel
    # sleeve's hollow bore needs no CSG at all -- only the shared quarter
    # cutaway consumes its one CSG slot.

    R_exit_fuel_equiv_mm = inj_fuel.R_exit * 1000.0
    r_port_fuel_mm = inj_fuel.r_port * 1000.0

    # Inner bore must clear both the ox post and its (wider) swirl chamber.
    fuel_inner_r_mm = max(ox_post_outer_r_mm, ox_swirl_chamber_r_mm) + 0.3
    # Outer radius from equal-area match to the swirl-injector's equivalent
    # circular exit area (the SwirlInjector formula assumes a plain circular
    # orifice; here that area is instead an annulus around the ox post).
    fuel_outer_r_mm = math.sqrt(fuel_inner_r_mm ** 2 + R_exit_fuel_equiv_mm ** 2)

    fuel_sleeve_h_mm = injector_face_y - back_y
    fuel_sleeve_center_y = (back_y + injector_face_y) / 2.0
    fuel_ports_y = back_y + fuel_sleeve_h_mm * 0.15   # near the upstream end

    fuel_sleeve = Pipe(
        height=fuel_sleeve_h_mm,
        radius=(fuel_inner_r_mm + fuel_outer_r_mm) / 2.0,
        thickness=(fuel_outer_r_mm - fuel_inner_r_mm),
        center=ti.Vector([0.0, fuel_sleeve_center_y, 0.0]),
    )
    fuel_sleeve.material = mat.aluminum
    objects.append(cut(fuel_sleeve))

    fuel_port_len_mm = max(3.0, r_port_fuel_mm * 4.0)
    for i in range(N_PORTS_FUEL):
        theta = 2.0 * math.pi * i / N_PORTS_FUEL
        qx, qy, qz, qw = _tangential_quat(theta)
        # Ports enter through the sleeve's actual outer wall (not the
        # idealised circular-injector R_in, which doesn't apply to an
        # annular exit -- see the fuel_outer_r_mm note above).
        cx = fuel_outer_r_mm * math.cos(theta)
        cz = fuel_outer_r_mm * math.sin(theta)
        port = Cylinder(radius=r_port_fuel_mm, height=fuel_port_len_mm,
                         center=ti.Vector([cx, fuel_ports_y, cz]),
                         orientation=ti.Vector([qx, qy, qz, qw]))
        port.material = mat.aluminum
        objects.append(cut(port))

    # ─────────────────────────────────────────────────────────────────────
    #  Build volume
    # ─────────────────────────────────────────────────────────────────────

    bv = BuildVolume(
        center=[0.0, y_mid_full, 0.0],
        size=[r_out_max_mm * 2.5, (y_hi_full - y_lo_full) + 20.0, r_out_max_mm * 2.5],
    )

    return objects, bv


if __name__ == "__main__":
    engine_objects, build_volume = build_engine()

    renderer = Scene(
        name="1 kN LOx/Ethanol Engine",
        res=(1280, 720),
        build_volume=build_volume,
        show_controls=True,
        objects=engine_objects,
        theme="Classic",
    )

    # Boilerplate render loop
    is_compiled = False

    while renderer.window.running:
        if not is_compiled:
            renderer.precompile()
            is_compiled = True
        else:
            renderer.camera.update(renderer.window, renderer.handle_input)
            renderer.render()
            renderer.show()
