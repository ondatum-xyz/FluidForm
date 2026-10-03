"""
Advanced: Rocket Engine Cutaway
===============================
A small liquid rocket engine, built entirely from SDF primitives and shown
with a quarter-section cutaway: a copper thrust chamber and bell nozzle, a
tube-wall cooling jacket wrapped around it, and a coaxial swirl injector at
the head end.

It shows off what SDF geometry makes easy, not how to design an engine: the
dimensions are fixed and merely plausible (a ~1 kN class engine), and
nothing here is computed from combustion or flow physics.

What it demonstrates
--------------------
  - RevolutionSolid from a 2D profile: the chamber and nozzle wall is one
    closed polygon (outer contour + reversed inner contour), so the hollow
    wall costs no CSG operation
  - Spline tubes following a curved path: eight cooling tubes hug the
    nozzle's own tapering exterior
  - Pipe as a natural annulus, and Cylinders oriented with quaternions for
    the injector's tangential swirl ports
  - One shared CSG operand: a single Box subtracts the same quadrant from
    every part (GeometryObject allows one CSG operation per object, see
    GeometryObject._check_csg_chain_depth)

Run:
    python Examples/Advanced/advanced_rocket_engine.py

The geometry lives in build_engine() so Renders/generate_rocket_engine_render.py
can reuse it headlessly.

Startup: about 85 s cold and still about 40 s once cached.
"""

import math
import taichi as ti

from fluidform.Primitives import RevolutionSolid, Box, Cylinder, Pipe, Spline
from fluidform.SceneRenderer import Scene, BuildVolume
from fluidform.Assets.Library import MaterialsLibrary


# ═══════════════════════════════════════════════════════════════════════════
#  Dimensions, mm. Fixed and plausible rather than designed.
# ═══════════════════════════════════════════════════════════════════════════

R_THROAT = 9.0
R_CHAMBER = 20.0           # contraction ratio ~5
R_EXIT = 26.0              # expansion ratio ~8
CHAMBER_LENGTH = 25.0      # cylindrical section before the convergent cone
WALL_T = 2.0               # chamber / nozzle wall

N_TUBES = 8                # cooling jacket
TUBE_R = 1.5
TUBE_GAP = 0.3

PLATE_HEIGHT = 4.0         # injector plate
FEED_LENGTH = 8.0          # how far the injector body pokes out behind the plate

# Coaxial swirl injector element: oxidiser post inside a fuel sleeve.
OX_EXIT_R = 1.8            # oxidiser exit orifice
OX_SWIRL_R = 2.9           # swirl chamber, where the tangential ports enter
OX_PORT_R = 0.85
N_PORTS_OX = 3
FUEL_EXIT_R = 1.75         # equivalent circular exit of the fuel annulus
FUEL_PORT_R = 0.6
N_PORTS_FUEL = 6


# ═══════════════════════════════════════════════════════════════════════════
#  Chamber and bell nozzle contour
# ═══════════════════════════════════════════════════════════════════════════

def bell_profile(r_throat, r_chamber, r_exit, chamber_length,
                 converge_deg=30.0, bell_start_deg=25.0, bell_exit_deg=9.0, bell_fraction=0.8):
    """Inner contour of a chamber and bell nozzle as [(r, z)], chamber to
    exit, with the throat at z = 0 and the flow toward +z.

    The classic shape: a cylindrical chamber, a fillet into a straight
    convergent cone, a tight arc through the throat, then a parabolic bell
    (a quadratic Bezier between the end of the throat arc and the exit lip,
    tangent to both). bell_fraction sets its length against a 15-degree
    cone of the same expansion, as an "80 % bell" does.
    """
    tc = math.radians(converge_deg)
    tn = math.radians(bell_start_deg)
    te = math.radians(bell_exit_deg)

    # Throat, upstream side: arc of radius 1.5 Rt sweeping back to the cone angle.
    r_up = 1.5 * r_throat
    upstream = [(r_throat + r_up * (1.0 - math.cos(a)), -r_up * math.sin(a))
                for a in (tc * (7 - k) / 7 for k in range(8))]      # cone end -> throat
    r1, z1 = upstream[0]

    # Fillet of radius Rt from the cylinder into the cone, placed so its end
    # lies on the cone line through (r1, z1).
    r_fil = r_throat
    z_fil = z1 - r_fil * math.sin(tc) - (r_chamber - r_fil * (1.0 - math.cos(tc)) - r1) / math.tan(tc)
    fillet = [(r_chamber - r_fil * (1.0 - math.cos(b)), z_fil + r_fil * math.sin(b))
              for b in (tc * k / 5 for k in range(6))]                # cylinder end -> cone start

    # Throat, downstream side: arc of radius 0.382 Rt out to the bell's start angle.
    r_dn = 0.382 * r_throat
    downstream = [(r_throat + r_dn * (1.0 - math.cos(c)), r_dn * math.sin(c))
                  for c in (tn * k / 5 for k in range(6))]
    rn, zn = downstream[-1]

    # Bell: quadratic Bezier from N to the exit E, control point Q where
    # their tangents meet.
    expansion = (r_exit / r_throat) ** 2
    ze = bell_fraction * (math.sqrt(expansion) - 1.0) * r_throat / math.tan(math.radians(15.0))
    zq = (r_exit - rn - math.tan(te) * ze + math.tan(tn) * zn) / (math.tan(tn) - math.tan(te))
    rq = rn + math.tan(tn) * (zq - zn)
    bell = []
    for k in range(1, 31):
        t = k / 30
        a, b, c = (1 - t) ** 2, 2 * t * (1 - t), t ** 2
        bell.append((a * rn + b * rq + c * r_exit, a * zn + b * zq + c * ze))

    chamber = [(r_chamber, z_fil - chamber_length)]
    return chamber + fillet + upstream[1:] + downstream[1:] + bell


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
    """Build the engine. Returns (objects, build_volume)."""
    mat = MaterialsLibrary()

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

    inner_profile = bell_profile(R_THROAT, R_CHAMBER, R_EXIT, CHAMBER_LENGTH)
    outer_profile = [(r + WALL_T, z) for r, z in inner_profile]
    wall_profile = outer_profile + list(reversed(inner_profile))

    z_min_mm = min(z for _, z in inner_profile)
    z_max_mm = max(z for _, z in inner_profile)
    r_out_max_mm = R_EXIT + WALL_T

    # Injector plate, flush against the chamber (back / -Y) end.
    plate_radius = R_CHAMBER * 1.15
    plate_height = PLATE_HEIGHT
    plate_y = z_min_mm - plate_height / 2.0 - 0.5

    # Anchor point behind the plate where the propellant feed lines "enter"
    # the injector body (visible as short stubs poking out the back).
    back_y = plate_y - plate_height / 2.0 - FEED_LENGTH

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

    nozzle_wall = RevolutionSolid(profile=wall_profile, center=ti.Vector([0.0, 0.0, 0.0]), grid_res=64)
    nozzle_wall.material = mat.copper
    objects.append(cut(nozzle_wall))

    # --- Cooling jacket: tube-wall construction --------------------------------
    # Round tubes follow the wall's own tapering OUTER contour, chamber to
    # exit, as on tube-wall engines (early Redstone/H-1) rather than milled
    # channels. A Spline tube is solid; showing a bore inside would need a
    # second CSG op (hollow tube minus the cutaway) that isn't available.

    for i in range(N_TUBES):
        theta = 2.0 * math.pi * i / N_TUBES
        path = []
        for r_o, z in outer_profile:
            radius = r_o + TUBE_R + TUBE_GAP
            path.append([radius * math.cos(theta), z, radius * math.sin(theta)])
        tube = Spline(points=path, radius=TUBE_R, adaptive=True)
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

    R_exit_ox_mm = OX_EXIT_R
    R_in_ox_mm = OX_SWIRL_R
    r_port_ox_mm = OX_PORT_R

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

    R_exit_fuel_equiv_mm = FUEL_EXIT_R
    r_port_fuel_mm = FUEL_PORT_R

    # Inner bore must clear both the ox post and its (wider) swirl chamber.
    fuel_inner_r_mm = max(ox_post_outer_r_mm, ox_swirl_chamber_r_mm) + 0.3
    # Outer radius: an annulus with the same area as a FUEL_EXIT_R circle.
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
        # Ports enter through the sleeve's outer wall.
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
        name="Rocket Engine Cutaway",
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
