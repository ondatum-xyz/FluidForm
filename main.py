"""Interactive FluidForm gyroid (TPMS) heat exchanger.

A counterflow heat exchanger whose core is a single gyroid minimal surface.
A balanced TPMS splits space into two interpenetrating, never-touching
labyrinths, one on either side of the surface. Thicken the surface into a
thin wall and you get two separate fluid networks with a huge shared wetted
area between them. That's why gyroid cores are used in additively
manufactured heat exchangers.

    * Hot circuit (red)   — enters axially at the left, leaves axially at
                            the right, through the gyroid's `val < -t`
                            labyrinth.
    * Cold circuit (blue) — enters radially from the top over the right-hand
                            plenum, leaves radially through the bottom over
                            the left-hand plenum, through the complementary
                            `val > +t` labyrinth, so it runs against the hot
                            stream: counterflow.
    * Wall                — the `|val| <= t` membrane between them, i.e. the
                            printed metal part. Hidden by default, so the view
                            shows the two fluid volumes as in a CFD
                            cut-away. Pass `show_wall=True` to see it.
    * Housing (green)     — a waisted barrel with swollen end plenums, cut in
                            half lengthways to reveal the core.

The core, housing and gyroid all come from stock FluidForm parts
(`RevolutionSolid`, `Gyroid`/`GyroidShell`, `Cylinder`, `Box`). The two fluid
domains are one `Gyroid(lattice_type='sheet')` each. They share the same
negative `thickness` and differ only in `invert`, so they're exact
complements of each other on either side of the wall. See `Lattice.invert` in
fluidform/Infills.py.

Run:
    python main.py
"""

from __future__ import annotations

import math

import taichi as ti

# NOT called at import time: this module is also imported by
# Renders/generate_renders.py, which must make its own `ti.init()` call
# before any Taichi-touching import. Callers that only import the builder
# functions must call `ti.init(...)` themselves first.
from fluidform.GeometryObject import Material
from fluidform.Infills import Gyroid, GyroidShell
from fluidform.PipeNetwork import _direction_to_quat
from fluidform.Primitives import Box, Cylinder, RevolutionSolid
from fluidform.SceneRenderer import BuildVolume, Camera, Scene

# ── Materials ────────────────────────────────────────────────────────────────
# Opaque, softly glossy colours instead of the glass presets. A dense gyroid
# rendered as refractive glass turns into visual noise, and the goal is to
# read the two labyrinths as two clearly separate volumes.
HOT_FLUID = dict(color=(0.93, 0.55, 0.60), roughness=0.35)
COLD_FLUID = dict(color=(0.50, 0.72, 0.93), roughness=0.35)
HOUSING = dict(color=(0.52, 0.72, 0.45), roughness=0.55)
WALL = dict(color=(0.78, 0.50, 0.36), roughness=0.45, metallic=1.0)


def _material(color, roughness, metallic=0.0) -> Material:
    return Material(color=ti.Vector(list(color)), alpha=1.0, metallic=metallic,
                    roughness=roughness, ior=1.45)


# ── Geometry proportions (fractions of the core half-length / radii) ─────────
# The core's radius profile along the axis. It's widest at the two plenums
# (|u| = _PLENUM_U), pinches in to the waist at the centre, and closes with an
# elliptical dome onto the hot port at each end (|u| = 1).
_PLENUM_U = 0.62
# Axial samples per half of the revolution profile. RevolutionSolid bakes on
# the CPU in pure Python with cost ∝ grid points × profile points, so this and
# _PROFILE_GRID_RES are kept just high enough for a smooth silhouette.
_PROFILE_SAMPLES = 18
_PROFILE_GRID_RES = 56
# How far the housing's end collars run along the hot ports, as a multiple
# of the hot port's radius.
_COLLAR_FACTOR = 1.2


def _core_radius(u: float, waist_r: float, plenum_r: float, port_r: float) -> float:
    """Inner radius of the core at normalised axial position `u` ∈ [-1, 1]."""
    a = abs(u)
    if a <= _PLENUM_U:
        s = math.sin(0.5 * math.pi * a / _PLENUM_U)
        return waist_r + (plenum_r - waist_r) * s * s
    # Quarter-ellipse dome from the plenum down to the hot port.
    s = (a - _PLENUM_U) / (1.0 - _PLENUM_U)
    return port_r + (plenum_r - port_r) * math.sqrt(max(1.0 - s * s, 0.0))


def _axial_stations(half_len: float) -> list[float]:
    """Axial sample positions, clustered towards the domed ends.

    The dome drops steeply to the port radius over the last few percent of
    the length, so an evenly spaced sampling would round it off.
    """
    n = _PROFILE_SAMPLES
    out = []
    for i in range(-n, n + 1):
        t = i / n
        # sin() easing: dense near |t| = 1, sparse near the waist.
        out.append(half_len * math.sin(0.5 * math.pi * t))
    return out


def _dims(length: float, diameter: float, waist_ratio: float, hot_port_ratio: float):
    half_len = length / 2.0
    plenum_r = diameter / 2.0
    waist_r = plenum_r * waist_ratio
    port_r = plenum_r * hot_port_ratio
    return half_len, plenum_r, waist_r, port_r


def build_heat_exchanger_objects(
    length: float = 100.0,
    diameter: float = 48.0,
    waist_ratio: float = 0.72,
    hot_port_ratio: float = 0.36,
    cold_port_ratio: float = 0.24,
    cell_size: float = 7.0,
    wall_level: float = 0.18,
    housing_wall: float = 2.0,
    show_wall: bool = False,
    cutaway: bool = True,
):
    """Build the gyroid core, housing and ports.

    Parameters
    ----------
    length          : core length along the flow axis (X), plenum to plenum,
                      excluding the hot-port collars.
    diameter        : core inner diameter at the plenums (the widest point).
    waist_ratio     : core diameter at the centre waist / `diameter`.
    hot_port_ratio  : axial hot-port diameter / `diameter`.
    cold_port_ratio : radial cold-port diameter / `diameter`.
    cell_size       : gyroid unit-cell period in mm. Smaller cells give more
                      wetted area and a higher pressure drop. Stay at or
                      above `Lattice.BAKEABLE_MIN_PERIOD` (4 mm) to keep the
                      baked, fast render path.
    wall_level      : half-thickness of the separating wall, in gyroid
                      level-set units. The level set spans roughly ±1.5, and
                      0.18 gives a wall about 7% of a cell thick. Larger
                      values give a thicker wall and narrower channels.
    housing_wall    : housing wall thickness in mm.
    show_wall       : add the printable gyroid wall (copper) between the two
                      fluid domains.
    cutaway         : cut the housing in half lengthways (the -Z half stays)
                      so the core is visible.

    The flow axis is world X. The part stands on its bottom cold port, so the
    bottom of that port sits on the print bed at Y = 0.

    One CSG operation per scene object: the GPU scene format stores a single
    boolean op per object (see GeometryObject._record_csg_sync_hazard). Each
    fluid domain spends its one op on `core ∩ gyroid`, and the housing
    spends its one op on the cut-away. The ports are separate, uncomposed
    objects, and overlapping objects render and voxelise as one solid.
    """
    half_len, plenum_r, waist_r, hot_r = _dims(length, diameter, waist_ratio, hot_port_ratio)
    cold_r = plenum_r * cold_port_ratio
    collar = hot_r * _COLLAR_FACTOR
    shell_r = plenum_r + housing_wall          # housing outer radius at the plenums
    port_reach = shell_r + cold_r * 3.0        # cold ports stick this far out of the axis
    y0 = port_reach                            # axis height: bottom port rests on the bed
    center = ti.Vector([0.0, y0, 0.0])
    axis_q = ti.Vector(_direction_to_quat([1.0, 0.0, 0.0]))  # local +Y → world +X

    # ── Core envelope ────────────────────────────────────────────────────
    # RevolutionSolid revolves an (r, z) polygon about its local Y axis; the
    # orientation turns that onto world X. Its profile z is the axial
    # coordinate.
    stations = _axial_stations(half_len)
    inner = [(_core_radius(z / half_len, waist_r, plenum_r, hot_r), z) for z in stations]
    core_profile = [(0.0, -half_len)] + inner + [(0.0, half_len)]

    # A fresh container per fluid domain: `.intersection()` mutates its
    # receiver, and each receiver gets exactly one op.
    def _core():
        return RevolutionSolid(profile=core_profile, center=center,
                               orientation=axis_q, grid_res=_PROFILE_GRID_RES)

    # ── Gyroid fluid domains ─────────────────────────────────────────────
    # Sheet mode keeps `val < thickness`. With thickness = -wall_level:
    #   invert=False → val < -t  (hot labyrinth)
    #   invert=True  → val > +t  (cold labyrinth)
    # and GyroidShell(thickness=2t) keeps |val| <= t, the wall between them.
    # All three share one center, so their cells line up exactly.
    def _gyroid(invert: bool) -> Gyroid:
        return Gyroid(period=cell_size, thickness=-wall_level, center=center,
                      lattice_type='sheet', invert=invert)

    # k=0: hard intersection. A blend radius would round off the gyroid
    # where it meets the envelope and open a gap between the domains there.
    hot = _core().intersection(_gyroid(False), k=0.0)
    hot.name, hot.info = "Hot fluid", {"role": "Hot circuit"}
    hot.material = _material(**HOT_FLUID)

    cold = _core().intersection(_gyroid(True), k=0.0)
    cold.name, cold.info = "Cold fluid", {"role": "Cold circuit"}
    cold.material = _material(**COLD_FLUID)

    objects = [hot, cold]

    if show_wall:
        wall = _core().intersection(
            GyroidShell(period=cell_size, thickness=2.0 * wall_level, center=center), k=0.0)
        wall.name, wall.info = "Gyroid wall", {"role": "Heat-transfer surface"}
        wall.material = _material(**WALL)
        objects.append(wall)

    # ── Housing ──────────────────────────────────────────────────────────
    # One closed profile, outer contour out and inner contour back, so the
    # hollow shell costs no CSG op (the same trick as
    # Examples/Advanced/advanced_rocket_engine.py). The ends run out as
    # collars around the hot ports.
    z_end = half_len + collar
    outer = ([(hot_r + housing_wall, -z_end)]
             + [(r + housing_wall, z) for r, z in inner]
             + [(hot_r + housing_wall, z_end)])
    inner_back = [(hot_r, z_end)] + list(reversed(inner)) + [(hot_r, -z_end)]
    housing = RevolutionSolid(profile=outer + inner_back, center=center,
                              orientation=axis_q, grid_res=_PROFILE_GRID_RES + 16)
    housing.name, housing.info = "Housing", {"role": "Housing"}
    housing.material = _material(**HOUSING)
    if cutaway:
        big = z_end + shell_r
        # Removes the +Z half (the side facing the default camera).
        housing.subtraction(Box(center=ti.Vector([0.0, y0, big * 0.5]),
                                bounds=ti.Vector([big, big, big * 0.5])), k=0.0)
    objects.append(housing)

    # ── Ports ────────────────────────────────────────────────────────────
    # Hot: axial, through the collars, sunk a little into the dome so it
    # merges with the hot labyrinth's fingers there.
    x_in, x_out = half_len - hot_r * 0.4, z_end + hot_r * 2.5
    for sign, label in ((-1.0, "Hot inlet"), (1.0, "Hot outlet")):
        port = Cylinder(radius=hot_r, height=x_out - x_in,
                        center=ti.Vector([sign * (x_in + x_out) * 0.5, y0, 0.0]),
                        orientation=axis_q, name=label, info={"role": "Hot circuit"})
        port.material = _material(**HOT_FLUID)
        objects.append(port)

    # Cold: radial, over the plenums. Cold enters over the hot outlet's
    # plenum and leaves over the hot inlet's, so the two run counterflow.
    # Each port reaches down into the core by ~a cell so it taps the cold
    # labyrinth.
    plenum_x = half_len * _PLENUM_U
    reach_in = plenum_r - cell_size
    cold_len = port_reach - reach_in
    for x, side, label in ((plenum_x, 1.0, "Cold inlet"), (-plenum_x, -1.0, "Cold outlet")):
        y = y0 + side * (reach_in + cold_len * 0.5)
        port = Cylinder(radius=cold_r, height=cold_len, center=ti.Vector([x, y, 0.0]),
                        name=label, info={"role": "Cold circuit"})
        port.material = _material(**COLD_FLUID)
        objects.append(port)

    return objects


def build_heat_exchanger_scene(
    *,
    name: str = "Gyroid Heat Exchanger",
    res: tuple[int, int] = (1280, 720),
    theme: str = "Classic",  # FluidForm's light-background theme. "Light" is not a
                             # registered theme name and silently no-ops (see
                             # `Scene.set_theme`), leaving the background uninitialized.
    show_controls: bool = False,
    headless: bool = False,
    **geometry,
) -> Scene:
    """Create the scene for the interactive example or a render.

    Extra keyword arguments are forwarded to `build_heat_exchanger_objects`.
    """
    length = geometry.get("length", 100.0)
    diameter = geometry.get("diameter", 48.0)
    half_len = length / 2.0
    radius = diameter / 2.0
    y0 = radius + geometry.get("housing_wall", 2.0) + radius * geometry.get("cold_port_ratio", 0.24) * 3.0
    span = half_len * 1.35

    build_volume = BuildVolume(
        center=[0.0, y0, 0.0],
        size=[length * 1.6, y0 * 2.0 + 4.0, diameter * 1.8],
        shape="box",
    )
    camera = Camera(
        pos=(-span * 0.35, y0 + span * 0.55, span * 1.55),
        target=(0.0, y0 * 0.95, 0.0),
    )
    return Scene(
        name=name,
        res=res,
        camera=camera,
        build_volume=build_volume,
        theme=theme,
        show_controls=show_controls,
        objects=build_heat_exchanger_objects(**geometry),
        rt_enabled=False,
        headless=headless,
    )


if __name__ == "__main__":
    ti.init(arch=ti.gpu, offline_cache=True)
    renderer = build_heat_exchanger_scene(show_controls=True)
    renderer.start()
