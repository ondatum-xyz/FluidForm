"""
InjectorPlate — physics-driven injector plate geometry for FluidForm.

Classes
-------
CircularHolePattern
    SDF primitive: N evenly-spaced cylindrical (or tilted) holes on a bolt-circle.
    Supports straight axial holes (``tilt_deg=0``) and angled doublet/triplet
    orifices (``tilt_deg != 0``).  Uses domain repetition (pattern_circular) for
    O(1) SDF evaluation regardless of hole count.

AxialChannelPattern
    SDF primitive: N evenly-spaced straight cylinders (along Y) on a bolt-circle.
    Used in place of helical channels when the build direction makes helices
    unprintable without supports.  Also O(1) via domain repetition.

Functions
---------
make_injector_plate(center_y, r_chamber_mm, wall_mm, d_ox_mm, n_ox,
                    d_fuel_mm, n_fuel, plate_thick_mm, n_bolts,
                    impinge_angle_deg)
    Assemble and return a full injector-plate SDF object with:
      • Oxidiser orifices on an inner annular bolt-circle (tilted outward)
      • Fuel orifices on an outer annular bolt-circle   (tilted inward)
      • Shallow manifold pockets (annular recesses) on the propellant-feed face
      • Central igniter / pressure-port bore
      • Perimeter mounting bolt holes
"""

from __future__ import annotations
import math

import taichi as ti

from fluidform.Primitives import Primitives, Cylinder, Pipe
from fluidform.GeometryObject import GeometryObject, Material


# ---------------------------------------------------------------------------
# CircularHolePattern
# ---------------------------------------------------------------------------

@ti.data_oriented
class CircularHolePattern(Primitives):
    """
    SDF for N identical holes evenly spaced on a bolt-circle.

    Each hole is centred at:
        (ring_radius · cos(2πi/N),  center_y,  ring_radius · sin(2πi/N))
    for i = 0 … N-1, with its axis tilted by ``tilt_deg`` from the Y-axis
    in the outward-radial direction.

    ``tilt_deg > 0`` tilts the jet OUTWARD (away from engine axis).
    ``tilt_deg < 0`` tilts the jet INWARD  (toward engine axis).

    Domain repetition (pattern_circular) folds the evaluation point into the
    canonical sector, giving O(1) SDF cost regardless of hole count.

    Parameters
    ----------
    ring_radius : float
        Radial distance from Y-axis to hole centre (mm).
    hole_radius : float
        Hole radius (mm).
    hole_height : float
        Hole depth along the hole axis (mm).  Slightly larger than plate
        thickness avoids surface artefacts.
    n_holes : int
        Number of holes.
    tilt_deg : float
        Tilt angle from Y-axis in the outward radial direction (degrees).
        0 = straight axial hole (default).
    center : ti.Vector
        World-space pattern centre (mm).
    orientation : ti.Vector
        Orientation quaternion (default: identity).
    """

    def __init__(
        self,
        ring_radius: float,
        hole_radius: float,
        hole_height: float,
        n_holes: int,
        tilt_deg: float = 0.0,
        center=ti.Vector([0.0, 0.0, 0.0]),
        orientation=ti.Vector([0.0, 0.0, 0.0, 1.0]),
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.ring_radius = float(ring_radius)
        self.hole_radius = float(hole_radius)
        self.hole_height = float(hole_height)
        self.n_holes = int(n_holes)
        self.tilt_deg = float(tilt_deg)
        # Pre-compute axis components at Python time → compile-time constants
        tilt_rad = math.radians(tilt_deg)
        self.tilt_sin = math.sin(tilt_rad)   # axis_x component (outward radial)
        self.tilt_cos = math.cos(tilt_rad)   # axis_y component (axial)
        self.center = center
        self.orientation = orientation

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        # Transform to local frame
        p_rel   = p - self.center
        p_local = self.rotate_vector(p_rel, self.quat_inv(self.orientation))

        # Fold all N sectors into the canonical sector (centred on angle = 0)
        p_rep = self.pattern_circular(p_local, float(self.n_holes))

        # Shift: canonical hole sits at (ring_radius, center_y, 0) in local space
        p_hole = ti.Vector([p_rep.x - self.ring_radius, p_rep.y, p_rep.z])

        result = ti.f32(0.0)
        if ti.static(abs(self.tilt_deg) < 1e-6):
            # ── Straight axial cylinder (axis along Y) ────────────────────────
            r_xz = ti.Vector([p_hole.x, p_hole.z]).norm()
            d = ti.abs(ti.Vector([r_xz, p_hole.y])) - ti.Vector(
                [self.hole_radius, self.hole_height * 0.5]
            )
            result = (ti.min(ti.max(d.x, d.y), 0.0)
                      + ti.Vector([ti.max(d.x, 0.0), ti.max(d.y, 0.0)]).norm())
        else:
            # ── Tilted cylinder ───────────────────────────────────────────────
            # Axis direction in local hole frame:
            #   +X is outward radial  (after pattern_circular fold)
            #   +Y is axial (engine axis)
            # tilt_sin, tilt_cos are compile-time constants baked at init.
            axis = ti.Vector([self.tilt_sin, self.tilt_cos, 0.0])

            # Projection of p_hole onto the cylinder axis
            t = p_hole.dot(axis)

            # Radial distance from the tilted cylinder axis
            radial = (p_hole - axis * t).norm() - self.hole_radius

            # Axial excess beyond the finite length
            axial = ti.abs(t) - self.hole_height * 0.5

            result = (ti.min(ti.max(radial, axial), 0.0)
                      + ti.Vector([ti.max(radial, 0.0), ti.max(axial, 0.0)]).norm())

        return result


# ---------------------------------------------------------------------------
# AxialChannelPattern
# ---------------------------------------------------------------------------

@ti.data_oriented
class AxialChannelPattern(Primitives):
    """
    SDF for N identical straight cylindrical channels aligned along the Y-axis,
    evenly spaced on a bolt-circle of radius ``ring_radius``.

    This is used as a build-direction-aware fallback when helical cooling
    channels cannot be made self-supporting (e.g. the engine is printed
    perpendicular to its axis, or the build direction demands a pitch angle
    ≥ 90°).  Axial channels are always self-supporting in any build direction
    that has a non-zero component along the engine axis.

    Like ``CircularHolePattern``, domain repetition (pattern_circular) gives
    O(1) SDF evaluation regardless of channel count.

    Parameters
    ----------
    ring_radius : float
        Radial distance from Y-axis to each channel centreline (mm).
    channel_radius : float
        Radius of each cylindrical channel void (mm).
    channel_height : float
        Length of each channel along Y (mm).
    n_channels : int
        Number of channels.
    center : ti.Vector
        World-space centre of the pattern (mm).
    orientation : ti.Vector
        Orientation quaternion (default: identity).
    """

    def __init__(
        self,
        ring_radius: float,
        channel_radius: float,
        channel_height: float,
        n_channels: int,
        center=ti.Vector([0.0, 0.0, 0.0]),
        orientation=ti.Vector([0.0, 0.0, 0.0, 1.0]),
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.ring_radius    = float(ring_radius)
        self.channel_radius = float(channel_radius)
        self.channel_height = float(channel_height)
        self.n_channels     = int(n_channels)
        self.center         = center
        self.orientation    = orientation

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        p_rel   = p - self.center
        p_local = self.rotate_vector(p_rel, self.quat_inv(self.orientation))

        # Fold into canonical sector (canonical channel on +X side of ring)
        p_rep = self.pattern_circular(p_local, float(self.n_channels))

        # Shift: canonical channel axis sits at (ring_radius, y, 0)
        p_ch = ti.Vector([p_rep.x - self.ring_radius, p_rep.y, p_rep.z])

        # Standard finite-cylinder SDF (axis along Y)
        r_xz = ti.Vector([p_ch.x, p_ch.z]).norm()
        d = ti.abs(ti.Vector([r_xz, p_ch.y])) - ti.Vector(
            [self.channel_radius, self.channel_height * 0.5]
        )
        return ti.min(ti.max(d.x, d.y), 0.0) + ti.Vector(
            [ti.max(d.x, 0.0), ti.max(d.y, 0.0)]
        ).norm()


# ---------------------------------------------------------------------------
# make_injector_plate
# ---------------------------------------------------------------------------

def make_injector_plate(
    center_y: float,
    r_chamber_mm: float,
    wall_mm: float,
    d_ox_mm: float,
    n_ox: int,
    d_fuel_mm: float,
    n_fuel: int,
    plate_thick_mm: float = 12.0,
    n_bolts: int = 8,
    impinge_angle_deg: float = 20.0,
) -> GeometryObject:
    """
    Build and return a full unlike-doublet injector plate SDF object.

    The plate is a disc whose Y-axis is the engine axis.  Features:

    * Oxidiser orifices on an inner bolt-circle (38 % of r_ch), tilted outward
      by ``impinge_angle_deg`` so they converge with the fuel jets.
    * Fuel orifices on an outer bolt-circle (68 % of r_ch), tilted inward
      by the same angle to complete each doublet pair.
    * Impingement height above the face:
        h_imp = (r_fuel − r_ox) / tan(impinge_angle_deg)
    * Shallow annular manifold pockets on the propellant-feed (−Y) face.
    * Central Ø 8 mm igniter / pressure-port bore.
    * ``n_bolts`` mounting bolt holes on the outer rim.

    Parameters
    ----------
    center_y          : Y coordinate of plate centre, mm.
    r_chamber_mm      : Combustion-chamber bore radius, mm.
    wall_mm           : Structural wall thickness around the bore, mm.
    d_ox_mm           : Oxidiser orifice diameter, mm.
    n_ox              : Number of oxidiser orifices.
    d_fuel_mm         : Fuel orifice diameter, mm.
    n_fuel            : Number of fuel orifices.
    plate_thick_mm    : Plate thickness, mm (default 12 mm).
    n_bolts           : Mounting bolt hole count (default 8).
    impinge_angle_deg : Doublet half-angle from vertical, degrees (default 20°).
                        Set to 0 for straight axial (showerhead) orifices.

    Returns
    -------
    GeometryObject
        Composed SDF object.  Call ``.material = …`` to assign appearance.
    """
    # --- derived geometry ---------------------------------------------------
    plate_r    = r_chamber_mm + wall_mm + 4.0   # outer radius of disc
    r_ox       = r_chamber_mm * 0.38             # oxidiser bolt-circle
    r_fuel     = r_chamber_mm * 0.68             # fuel bolt-circle
    r_bolts    = plate_r * 0.87                  # mounting bolt-circle
    manifold_d = 4.0                             # manifold pocket depth, mm
    manifold_y = center_y - plate_thick_mm * 0.5 + manifold_d * 0.5

    # Impingement height for reference (printed externally, not used in geometry)
    h_imp = (r_fuel - r_ox) / math.tan(math.radians(impinge_angle_deg)) if impinge_angle_deg > 0 else float("inf")

    cy = ti.Vector([0.0, center_y, 0.0])

    # --- plate body ---------------------------------------------------------
    plate = Cylinder(radius=plate_r, height=plate_thick_mm, center=cy)

    # --- oxidiser orifices (tilt OUTWARD toward fuel ring) ------------------
    r_ox_hole = max(d_ox_mm / 2.0, 0.3)
    ox_holes = CircularHolePattern(
        ring_radius=r_ox,
        hole_radius=r_ox_hole,
        hole_height=plate_thick_mm + 2.0,
        n_holes=n_ox,
        tilt_deg=+impinge_angle_deg,   # positive = outward
        center=cy,
    )

    # --- fuel orifices (tilt INWARD toward oxidiser ring) -------------------
    r_fuel_hole = max(d_fuel_mm / 2.0, 0.3)
    fuel_holes = CircularHolePattern(
        ring_radius=r_fuel,
        hole_radius=r_fuel_hole,
        hole_height=plate_thick_mm + 2.0,
        n_holes=n_fuel,
        tilt_deg=-impinge_angle_deg,   # negative = inward
        center=cy,
    )

    # --- propellant manifold pockets (annular recesses on feed face) --------
    manifold_thick = max(d_ox_mm * 2.5, 3.0)
    ox_manifold = Pipe(
        height=manifold_d,
        radius=r_ox,
        thickness=manifold_thick,
        center=ti.Vector([0.0, manifold_y, 0.0]),
    )

    manifold_thick_f = max(d_fuel_mm * 2.5, 3.0)
    fuel_manifold = Pipe(
        height=manifold_d,
        radius=r_fuel,
        thickness=manifold_thick_f,
        center=ti.Vector([0.0, manifold_y, 0.0]),
    )

    # --- central igniter / pressure port (Ø 8 mm) ---------------------------
    igniter_port = Cylinder(
        radius=4.0,
        height=plate_thick_mm + 2.0,
        center=cy,
    )

    # --- mounting bolt holes ------------------------------------------------
    bolt_holes = CircularHolePattern(
        ring_radius=r_bolts,
        hole_radius=2.5,
        hole_height=plate_thick_mm + 2.0,
        n_holes=n_bolts,
        center=cy,
    )

    # --- compose ------------------------------------------------------------
    result = (
        plate
        .subtraction(ox_holes)
        .subtraction(fuel_holes)
        .subtraction(ox_manifold)
        .subtraction(fuel_manifold)
        .subtraction(igniter_port)
        .subtraction(bolt_holes)
    )

    return result, h_imp
