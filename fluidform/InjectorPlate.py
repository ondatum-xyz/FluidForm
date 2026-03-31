"""
InjectorPlate — physics-driven injector plate geometry for FluidForm.

Classes
-------
CircularHolePattern
    SDF primitive: N evenly-spaced cylindrical holes on an annular bolt-circle.
    Uses domain repetition (pattern_circular) for O(1) SDF evaluation regardless
    of hole count — no N-deep boolean tree required.

Functions
---------
make_injector_plate(center_y, r_chamber_mm, wall_mm, d_ox_mm, n_ox,
                    d_fuel_mm, n_fuel, plate_thick_mm, n_bolts)
    Assemble and return a full injector-plate SDF object with:
      • Oxidiser orifices on an inner annular bolt-circle
      • Fuel orifices on an outer annular bolt-circle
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
    SDF for N identical cylindrical holes evenly spaced on a bolt-circle.

    Each hole is aligned along the Y-axis and centred at:
        (ring_radius · cos(2πi/N),  center_y,  ring_radius · sin(2πi/N))
    for i = 0 … N-1.

    Domain repetition (pattern_circular) folds the evaluation point into the
    canonical sector, so the SDF cost is O(1) regardless of hole count.

    Parameters
    ----------
    ring_radius : float
        Radial distance from the Y-axis to each hole centre (mm).
    hole_radius : float
        Hole radius (mm).
    hole_height : float
        Hole depth along Y (mm).  Make this slightly larger than the plate
        thickness to avoid numerical surface artefacts.
    n_holes : int
        Number of holes.
    center : ti.Vector
        World-space centre of the pattern (mm).
    orientation : ti.Vector
        Orientation quaternion (default: identity → holes along world Y).
    """

    def __init__(
        self,
        ring_radius: float,
        hole_radius: float,
        hole_height: float,
        n_holes: int,
        center=ti.Vector([0.0, 0.0, 0.0]),
        orientation=ti.Vector([0.0, 0.0, 0.0, 1.0]),
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.ring_radius = float(ring_radius)
        self.hole_radius = float(hole_radius)
        self.hole_height = float(hole_height)
        self.n_holes = int(n_holes)
        self.center = center
        self.orientation = orientation

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        # Transform to local frame
        p_rel = p - self.center
        p_local = self.rotate_vector(p_rel, self.quat_inv(self.orientation))

        # Fold all N sectors into the canonical sector centred on angle = 0
        p_rep = self.pattern_circular(p_local, float(self.n_holes))

        # Shift so that the canonical hole axis sits on (ring_radius, y, 0)
        p_hole = ti.Vector([p_rep.x - self.ring_radius, p_rep.y, p_rep.z])

        # Cylinder SDF (axis along Y in local space)
        r_xy = ti.Vector([p_hole.x, p_hole.z]).norm()
        d = ti.abs(ti.Vector([r_xy, p_hole.y])) - ti.Vector(
            [self.hole_radius, self.hole_height * 0.5]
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
) -> GeometryObject:
    """
    Build and return a full injector plate SDF object.

    The plate is a disc whose Y-axis is the engine axis.  Features:

    * Oxidiser orifices on an inner bolt-circle (38 % of chamber radius).
    * Fuel orifices on an outer bolt-circle  (68 % of chamber radius).
    * Shallow annular manifold pockets on the propellant-feed face (−Y).
    * Central Ø 8 mm igniter / pressure-port bore.
    * 8× mounting bolt holes on the outer rim.

    Parameters
    ----------
    center_y      : Y coordinate of plate centre, mm (engine axis = Y).
    r_chamber_mm  : Combustion-chamber bore radius, mm.
    wall_mm       : Structural wall thickness around the bore, mm.
    d_ox_mm       : Oxidiser orifice diameter, mm.
    n_ox          : Number of oxidiser orifices.
    d_fuel_mm     : Fuel orifice diameter, mm.
    n_fuel        : Number of fuel orifices.
    plate_thick_mm: Plate thickness, mm (default 12 mm).
    n_bolts       : Mounting bolt hole count (default 8).

    Returns
    -------
    GeometryObject
        Composed SDF object ready to be added to a FluidForm scene.
        Call ``.material = …`` on the returned object to assign appearance.
    """
    # --- derived geometry ---------------------------------------------------
    plate_r      = r_chamber_mm + wall_mm + 4.0   # outer radius of disc
    r_ox         = r_chamber_mm * 0.38             # oxidiser bolt-circle radius
    r_fuel       = r_chamber_mm * 0.68             # fuel bolt-circle radius
    r_bolts      = plate_r * 0.87                  # mounting bolt-circle radius
    manifold_d   = 4.0                             # manifold pocket depth, mm
    manifold_y   = center_y - plate_thick_mm * 0.5 + manifold_d * 0.5

    cy = ti.Vector([0.0, center_y, 0.0])

    # --- plate body ---------------------------------------------------------
    plate = Cylinder(radius=plate_r, height=plate_thick_mm, center=cy)

    # --- oxidiser orifices --------------------------------------------------
    # Clamp minimum printable hole radius to 0.3 mm
    r_ox_hole = max(d_ox_mm / 2.0, 0.3)
    ox_holes = CircularHolePattern(
        ring_radius=r_ox,
        hole_radius=r_ox_hole,
        hole_height=plate_thick_mm + 2.0,
        n_holes=n_ox,
        center=cy,
    )

    # --- fuel orifices ------------------------------------------------------
    r_fuel_hole = max(d_fuel_mm / 2.0, 0.3)
    fuel_holes = CircularHolePattern(
        ring_radius=r_fuel,
        hole_radius=r_fuel_hole,
        hole_height=plate_thick_mm + 2.0,
        n_holes=n_fuel,
        center=cy,
    )

    # --- propellant manifold pockets (annular recesses on feed face) --------
    # Pipe(height, radius, thickness, center): annular SDF around the Y-axis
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

    return result
