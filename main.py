"""Interactive FluidForm crossflow heat exchanger.

Two flow paths cross through a single widened central section and swap
sides, so every inlet/outlet port runs parallel to the others — the classic
counterflow arrangement — rather than the ports themselves crossing at an
angle. Built entirely from stock FluidForm primitives (`Spline`, `Cylinder`,
`Pipe`, `Box`); no custom SDF classes.

* `length`      — overall length of each flow path, port to port
* `diameter`    — port (inlet/outlet) diameter
* `angle_deg`   — how sharply each path bends into the crossing — the angle
                  between its port-line direction and its own tangent at
                  the crossing centre. Larger = tighter bend, more lateral
                  offset between the two port lines.
* `widen_factor`— how much wider the crossed section is than the ports.

Run:
    python main.py
"""

from __future__ import annotations

import math

import taichi as ti

# NOT called at import time: this module is also imported by
# Renders/generate_renders.py, which needs to control its own `ti.init()`
# call (arch/offline_cache flags, and doing it before any Taichi-touching
# import) — calling it here unconditionally would re-init a second time
# right after. None of the module-level code below touches Taichi (no
# `ti.*` calls in default argument values), so it's safe to defer; callers
# that only import `build_heat_exchanger_objects`/`_scene` must call
# `ti.init(...)` themselves first, same as `generate_renders.py` already
# does.
from fluidform.Assets.Library import MaterialsLibrary
from fluidform.PipeNetwork import _direction_to_quat
from fluidform.Primitives import Box, Cylinder, Pipe, Spline
from fluidform.SceneRenderer import BuildVolume, Camera, Scene

# Flow path length as a fraction spent in the "bend" (crossing centre to
# where the port's straight run starts) vs. the straight port run itself.
#
# KNOWN LIMITATION: for a physically sensible pipe, `diameter` needs to stay
# comfortably smaller than `length` — checked by sweeping the parameter
# space, this breaks down once `port_radius` exceeds the straight run's own
# length (`half_len * (1 - _BEND_FRACTION)`), e.g. `diameter=25` on
# `length=30`. At that point the Catmull-Rom control points sit closer
# together than the radii interpolated between them, so the widened core
# and the port radius can no longer be resolved as geometrically distinct —
# confirmed by direct SDF sampling: the crossing measured barely wider than
# the port instead of `widen_factor` times wider. This is a property of
# the control-point layout, not a `Spline` bug; not worth solving for what
# is a degenerate pipe proportion (see GitHub issue for the separate,
# genuine `Spline` gotcha this investigation also turned up).
_BEND_FRACTION = 0.35

# Wall thickness of the outer housing, as a multiple of port radius.
_SHELL_WALL_THICKNESS_FACTOR = 0.6
# Clearance between the widened core / port stubs and the housing's inner
# wall, as a multiple of port radius.
_SHELL_CLEARANCE_FACTOR = 1.0

# Fin supports: thin print-bed-to-underside blades, one per housing end,
# offset from the very centerline (where a horizontal cylinder is already
# tangent to the bed with zero gap) out to where the shell's underside has
# lifted enough to need one.
_FIN_HALF_THICKNESS = 0.6
_FIN_HALF_LENGTH = 1.5
_FIN_X_OFFSET_FACTOR = 0.5  # fraction of shell outer radius


def build_heat_exchanger_objects(
    length: float = 60.0,
    diameter: float = 10.0,
    angle_deg: float = 45.0,
    widen_factor: float = 2.0,
):
    """Two crossed-and-swapped flow paths plus a housing and print supports.

    Path A starts at `x=-d, z=-L/2` and ends at `x=+d, z=+L/2`; path B is
    its mirror image in X. Both cross at the origin, where the `Spline`'s
    per-control-point radius widens to `widen_factor * port_radius` — the
    enlarged heat-exchange volume. `d` (the lateral offset between the two
    port lines) is derived from `angle_deg`: the bend's tangent at the
    crossing makes `angle_deg / 2` with the port-line (Z) direction, so
    `d = z_bend * tan(angle_deg / 2)`.

    Every port is capped with a straight `Cylinder` stub along Z — the
    `Spline`'s own end tangent is only approximately axial (Catmull-Rom),
    so the stubs are what make the four ports *exactly* parallel, which is
    the actual requirement here, not a cosmetic addition.

    `Spline` is grid-backed (type_id 33, `SceneRenderer._GRID_BACKED_TYPE_NAMES`)
    and must never be boolean-composed — `.union()`/`.subtraction()` would
    double-apply on the GPU (see `_is_grid_backed`'s docstring). Every part
    here is a separate, uncomposed scene object; overlapping objects render
    and voxelize as one solid, which is enough for a single printable body
    without needing any CSG.
    """
    mat = MaterialsLibrary()
    port_r = diameter / 2.0
    core_r = port_r * widen_factor
    half_len = length / 2.0
    z_bend = half_len * _BEND_FRACTION
    half = math.radians(angle_deg) / 2.0
    d = z_bend * math.tan(half)

    shell_outer = max(d + port_r, core_r) + port_r * _SHELL_CLEARANCE_FACTOR
    wall_t = port_r * _SHELL_WALL_THICKNESS_FACTOR
    y0 = shell_outer  # axis height: shell rests flush on the print bed (Y=0)

    def _flow_path(sign: float, glass, label: str) -> Spline:
        points = [
            [sign * d, y0, -half_len],
            [sign * d, y0, -z_bend],
            [0.0, y0, 0.0],
            [sign * d, y0, z_bend],
            [sign * d, y0, half_len],
        ]
        radii = [port_r, port_r, core_r, port_r, port_r]
        # `radius=` (the scalar constructor default, 0.1) sizes the baked
        # SDF grid's padding — NOT `max(radii)`, even though `radii` is
        # what actually varies the surface. Left at its default, the grid
        # is padded for a 0.1-radius spline and the widened core gets
        # truncated at the grid boundary (confirmed: sampling the SDF past
        # that boundary read a stale/clamped value instead of the true
        # widened surface). Passing `radius=core_r` explicitly sizes the
        # grid to actually contain the widest point.
        path = Spline(points=points, radius=core_r, radii=radii, closed=False,
                       name=f"{label} flow path", info={"role": label})
        path.material = glass
        return path

    def _port_stub(x: float, z_center: float, sign: float, glass, label: str) -> Cylinder:
        # Overlaps the spline's straight run at that end by half its own
        # length, so the union has no seam and the stub carries the axis
        # exactly parallel to Z regardless of the spline's own end tangent.
        stub_len = z_bend
        center_z = z_center + sign * stub_len * 0.5
        stub = Cylinder(
            radius=port_r, height=stub_len,
            center=ti.Vector([x, y0, center_z]),
            orientation=ti.Vector(_direction_to_quat([0.0, 0.0, 1.0])),
            name=f"{label} port stub", info={"role": label},
        )
        stub.material = glass
        return stub

    path_a = _flow_path(-1.0, mat.red_glass, "Hot")
    path_b = _flow_path(1.0, mat.cyan_glass, "Cool")

    ports = [
        _port_stub(-d, -half_len, +1.0, mat.red_glass, "Hot inlet"),
        _port_stub(-d, half_len, -1.0, mat.red_glass, "Hot outlet"),
        _port_stub(d, -half_len, +1.0, mat.cyan_glass, "Cool inlet"),
        _port_stub(d, half_len, -1.0, mat.cyan_glass, "Cool outlet"),
    ]

    # Housing: a single hollow tube along Z, long enough to fully enclose
    # both flow paths including their port stubs.
    shell = Pipe(
        height=length, radius=shell_outer - wall_t * 0.5, thickness=wall_t,
        center=ti.Vector([0.0, y0, 0.0]),
        orientation=ti.Vector(_direction_to_quat([0.0, 0.0, 1.0])),
        name="Housing", info={"role": "Housing"},
    )
    shell.material = mat.black_anodized

    # Fin supports: the shell is a horizontal cylinder, tangent to the bed
    # along its exact centerline (x=0) with zero gap there — but off to
    # either side its underside lifts away from Y=0, a real overhang once
    # printed. One fin at each end, offset in X, height set to the shell's
    # true underside there.
    fins = []
    fin_x = shell_outer * _FIN_X_OFFSET_FACTOR
    underside_y = y0 - math.sqrt(max(shell_outer**2 - fin_x**2, 0.0))
    if underside_y > 0.05:
        for fin_z in (-half_len * 0.9, half_len * 0.9):
            for sign in (-1.0, 1.0):
                fin = Box(
                    center=ti.Vector([sign * fin_x, underside_y * 0.5, fin_z]),
                    bounds=ti.Vector([_FIN_HALF_THICKNESS, underside_y * 0.5, _FIN_HALF_LENGTH]),
                    name="Fin support", info={"role": "Print support"},
                )
                fin.material = mat.orange_glass
                fins.append(fin)

    return [path_a, path_b, shell, *ports, *fins]


def build_heat_exchanger_scene(
    *,
    length: float = 60.0,
    diameter: float = 10.0,
    angle_deg: float = 45.0,
    widen_factor: float = 2.0,
    name: str = "Crossflow Heat Exchanger",
    res: tuple[int, int] = (1280, 720),
    theme: str = "Classic",  # FluidForm's light-background theme — "Light" is not a
                             # registered theme name and silently no-ops (see
                             # `Scene.set_theme`), leaving the background uninitialized.
    show_controls: bool = False,
    headless: bool = False,
) -> Scene:
    """Create the scene for the interactive example or a render."""
    port_r = diameter / 2.0
    core_r = port_r * widen_factor
    half_len = length / 2.0
    z_bend = half_len * _BEND_FRACTION
    half = math.radians(angle_deg) / 2.0
    d = z_bend * math.tan(half)
    shell_outer = max(d + port_r, core_r) + port_r * _SHELL_CLEARANCE_FACTOR
    footprint = max(half_len, shell_outer) * 1.3

    build_volume = BuildVolume(
        center=[0.0, shell_outer * 3.0, 0.0],
        size=[footprint * 1.6, shell_outer * 6.0, footprint * 2.6],
        shape="box",
    )
    camera = Camera(
        pos=(footprint * 1.4, footprint * 1.1, footprint * 1.6),
        target=(0.0, shell_outer, 0.0),
    )
    scene = Scene(
        name=name,
        res=res,
        camera=camera,
        build_volume=build_volume,
        theme=theme,
        show_controls=show_controls,
        objects=build_heat_exchanger_objects(
            length=length, diameter=diameter, angle_deg=angle_deg, widen_factor=widen_factor),
        rt_enabled=False,
        headless=headless,
    )
    return scene


if __name__ == "__main__":
    ti.init(arch=ti.gpu, offline_cache=True)
    renderer = build_heat_exchanger_scene(show_controls=True)
    renderer.start()
