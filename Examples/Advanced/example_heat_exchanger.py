"""Advanced: Cinematic Counterflow Heat Exchanger
==================================================

A polished plate-and-fin exchanger scene designed to show FluidForm's TPMS,
glass, material, and ray-tracing capabilities together:

* Red glass marks the hot stream, entering upper-left and leaving lower-left.
* Cyan glass marks the cool stream, entering lower-right and leaving
  upper-right.
* A copper Gyroid sheet between them acts as the high-area heat-transfer fin.

The paths make several opposing passes across the core, so the counterflow
relationship remains understandable from a single product-style render.

Run:
    python Examples/Advanced/example_heat_exchanger.py
"""

from __future__ import annotations

import math

import taichi as ti

from fluidform.Assets.Library import MaterialsLibrary
from fluidform.GeometryObject import Material
from fluidform.Infills import Gyroid
from fluidform.Primitives import Box, Cylinder, Sphere, Spline, Torus
from fluidform.SceneRenderer import BuildVolume, Camera, Scene


# The fluid paths run along X, but Cylinder and Torus are defined around their
# local Y axis. This quaternion rotates local +Y onto world +X.
_X_AXIS_QUAT = (0.0, 0.0, -math.sqrt(0.5), math.sqrt(0.5))


def _emissive_marker(color: tuple[float, float, float]) -> Material:
    """Return a small, deliberately restrained glow for a stream endpoint."""
    return Material(
        color=ti.Vector(color),
        alpha=0.85,
        metallic=0.0,
        roughness=0.12,
        ior=1.45,
        diffusivity=0.6,
        emissivity=0.30,
        radiance=ti.Vector(color),
    )


def build_counterflow_heat_exchanger_objects():
    """Build the heat-transfer core, opposing circuits, ports, and rails.

    Each renderable has at most one CSG operation. The copper core's
    ``Box.intersection(Gyroid)`` is the only boolean in the scene; the fluid
    circuits are independent spline objects instead of deep CSG chains.
    """
    mat = MaterialsLibrary()

    # Thin, high-area plate-and-fin core. Its small Z thickness leaves the
    # red/cyan circuits visible on opposite sides of the copper Gyroid sheet.
    core = Box(
        center=ti.Vector([0.0, 42.0, 0.0]),
        bounds=ti.Vector([35.0, 28.0, 4.0]),
        name="Copper gyroid heat-transfer core",
        info={"role": "Heat-transfer fin", "material": "Copper", "flow": "Counterflow"},
    )
    core.material = mat.copper
    core = core.intersection(Gyroid(period=8.0, thickness=0.85, lattice_type="sheet"), k=0.0)

    # Hot stream: upper-left inlet -> lower-left outlet. Catmull-Rom smooths
    # the turnarounds into continuous tubes rather than disconnected segments.
    hot_path = [
        [-58.0, 66.0, 7.5], [-42.0, 66.0, 7.5],
        [-32.0, 61.0, 7.5], [29.0, 61.0, 7.5],
        [35.0, 56.0, 7.5], [-29.0, 50.0, 7.5],
        [-35.0, 45.0, 7.5], [29.0, 39.0, 7.5],
        [35.0, 34.0, 7.5], [-29.0, 28.0, 7.5],
        [-35.0, 23.0, 7.5], [-42.0, 18.0, 7.5],
        [-58.0, 18.0, 7.5],
    ]
    hot_stream = Spline(
        hot_path, radius=2.15, subdivisions=5, grid_res=64,
        name="Hot red-glass circuit",
        info={"role": "Hot stream", "direction": "upper-left to lower-left"},
    )
    hot_stream.material = mat.red_glass

    # Cool stream: lower-right inlet -> upper-right outlet, passing through
    # the same core in the reverse direction to make the design counterflow.
    cool_path = [
        [58.0, 18.0, -7.5], [42.0, 18.0, -7.5],
        [32.0, 23.0, -7.5], [-29.0, 23.0, -7.5],
        [-35.0, 28.0, -7.5], [29.0, 34.0, -7.5],
        [35.0, 39.0, -7.5], [-29.0, 45.0, -7.5],
        [-35.0, 50.0, -7.5], [29.0, 56.0, -7.5],
        [35.0, 61.0, -7.5], [42.0, 66.0, -7.5],
        [58.0, 66.0, -7.5],
    ]
    cool_stream = Spline(
        cool_path, radius=2.15, subdivisions=5, grid_res=64,
        name="Cool cyan-glass circuit",
        info={"role": "Cool stream", "direction": "lower-right to upper-right"},
    )
    cool_stream.material = mat.cyan_glass

    # Narrow rails frame the core without hiding the counterflow paths.
    top_rail = Box(center=ti.Vector([0.0, 71.0, 0.0]), bounds=ti.Vector([38.0, 1.25, 8.0]),
                   name="Top mounting rail")
    bottom_rail = Box(center=ti.Vector([0.0, 13.0, 0.0]), bounds=ti.Vector([38.0, 1.25, 8.0]),
                      name="Bottom mounting rail")
    top_rail.material = mat.black_anodized
    bottom_rail.material = mat.black_anodized

    # Four product-style ports complete the circuit routes. Glass nipples keep
    # the stream colour visible to the outer edge; metal collars and emissive
    # endpoint markers make the inlets/outlets read in a dark presentation.
    port_specs = [
        ([-66.0, 66.0, 7.5], mat.red_glass, (1.0, 0.08, 0.02), "Hot inlet"),
        ([-66.0, 18.0, 7.5], mat.red_glass, (1.0, 0.03, 0.01), "Hot outlet"),
        ([66.0, 18.0, -7.5], mat.cyan_glass, (0.02, 0.8, 1.0), "Cool inlet"),
        ([66.0, 66.0, -7.5], mat.cyan_glass, (0.02, 0.55, 1.0), "Cool outlet"),
    ]
    ports = []
    for center, glass_material, glow_color, label in port_specs:
        nipple = Cylinder(
            radius=2.4, height=16.0, center=ti.Vector(center), orientation=ti.Vector(_X_AXIS_QUAT),
            name=f"{label} glass nipple", info={"role": label},
        )
        nipple.material = glass_material
        ring = Torus(
            center=ti.Vector([center[0] + (7.0 if center[0] < 0.0 else -7.0), center[1], center[2]]),
            tx=3.9, ty=0.85, orientation=ti.Vector(_X_AXIS_QUAT),
            name=f"{label} retaining collar", info={"role": "Port collar"},
        )
        ring.material = mat.black_anodized
        marker = Sphere(
            center=ti.Vector([center[0] + (-7.75 if center[0] < 0.0 else 7.75), center[1], center[2]]),
            radius=1.45, name=f"{label} thermal indicator", info={"role": label},
        )
        marker.material = _emissive_marker(glow_color)
        ports.extend([nipple, ring, marker])

    return [core, hot_stream, cool_stream, top_rail, bottom_rail, *ports]


def build_counterflow_heat_exchanger_scene(
    *,
    name: str = "Counterflow Heat Exchanger",
    res: tuple[int, int] = (1280, 720),
    theme: str = "Dark",
    show_controls: bool = False,
    headless: bool = False,
) -> Scene:
    """Create the finished scene for the interactive example or a render."""
    build_volume = BuildVolume(center=[0.0, 42.0, 0.0], size=[165.0, 105.0, 80.0], shape="box")
    camera = Camera(pos=(116.0, 91.0, 128.0), target=(0.0, 42.0, 0.0))
    scene = Scene(
        name=name,
        res=res,
        camera=camera,
        build_volume=build_volume,
        theme=theme,
        show_controls=show_controls,
        objects=build_counterflow_heat_exchanger_objects(),
        rt_enabled=True,
        headless=headless,
    )

    scene.show_bbox = False
    scene.show_floor = True
    scene.set_skylight(color=(0.10, 0.14, 0.22), intensity=0.22, enabled=True)

    # Warm key + cool and warm point accents sculpt the copper and make both
    # glass circuits legible against the black Dark-theme environment.
    scene.lights[0].pos = ti.Vector([0.45, 0.82, 0.32]).normalized()
    scene.lights[0].color = ti.Vector([1.0, 0.38, 0.16])
    scene.lights[0].intensity = 2.8
    scene.lights[0].type = 1
    scene.lights[1].pos = ti.Vector([-55.0, 78.0, 78.0])
    scene.lights[1].color = ti.Vector([0.16, 0.78, 1.0])
    scene.lights[1].intensity = 1800.0
    scene.lights[1].type = 0
    scene.lights[2].pos = ti.Vector([55.0, 40.0, -70.0])
    scene.lights[2].color = ti.Vector([1.0, 0.16, 0.05])
    scene.lights[2].intensity = 1300.0
    scene.lights[2].type = 0

    return scene


if __name__ == "__main__":
    renderer = build_counterflow_heat_exchanger_scene(show_controls=True)
    renderer.start()
