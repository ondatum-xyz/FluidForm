"""Advanced: Cinematic Gyroid Heat Exchanger
=============================================

A TPMS-partitioned exchanger: a single Gyroid level-set field carves one
solid block into three interlocking, non-overlapping regions —

* the **hot** channel labyrinth (red glass),
* the **cool** channel labyrinth (cyan glass), and
* a thin **copper** membrane (the Gyroid's own zero-level surface,
  thickened into a skeletal wall) that separates them everywhere they meet.

This is the real mechanism behind TPMS heat-exchanger cores: a balanced
triply-periodic minimal surface (Gyroid, Schwarz P/D, ...) divides space
into two congruent, mutually non-mixing labyrinths on either side of its
zero level set. Carving one block with the surface directly — rather than
routing separate tubes near a TPMS fin — is what makes the design work:
maximum shared wall area between the two fluids, and both channel networks
free to fill the same volume without ever touching.

Because both labyrinths are already 3-connected (each threads through all
three axes), the two fluids don't need to share an inlet/outlet axis: hot
flows straight through the block along Z, cool flows straight through along
the perpendicular X — a crossflow arrangement that keeps each fluid's ports
on its own pair of faces instead of contending for the same two.

Run:
    python Examples/Advanced/example_heat_exchanger.py
"""

from __future__ import annotations

import math

import taichi as ti

from fluidform.Assets.Library import MaterialsLibrary
from fluidform.GeometryObject import Material
from fluidform.Infills import Gyroid
from fluidform.Primitives import Box, Cylinder, Sphere, Torus
from fluidform.SceneRenderer import BuildVolume, Camera, Scene

# Cylinder/Torus are defined around their local Y axis. These quaternions
# rotate local +Y onto the world axis each fluid actually flows along: hot
# ports point along +Z, cool ports point along +X.
_Z_AXIS_QUAT = (math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5))
_X_AXIS_QUAT = (0.0, 0.0, -math.sqrt(0.5), math.sqrt(0.5))

# Shared Gyroid field for all three carved regions — same period/center for
# every one, so the three SDFs partition the block with no gaps or overlaps
# (verified: for any point exactly one of the three is solid).
_PERIOD = 9.0
_WALL_HALF = 0.75  # half-thickness of the copper membrane straddling val==0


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


def _build_port(nipple_center, collar_offset, marker_offset, axis_quat,
                 glass_material, glow_color, label):
    """One inlet/outlet: glass nipple + retaining collar + emissive marker.

    ``collar_offset``/``marker_offset`` are added to ``nipple_center`` along
    the flow axis — collar sits toward the core, marker sits toward the tip.
    """
    nipple = Cylinder(
        radius=2.4, height=16.0, center=ti.Vector(nipple_center), orientation=ti.Vector(axis_quat),
        name=f"{label} glass nipple", info={"role": label},
    )
    nipple.material = glass_material
    ring = Torus(
        center=ti.Vector([a + b for a, b in zip(nipple_center, collar_offset)]),
        tx=3.9, ty=0.85, orientation=ti.Vector(axis_quat),
        name=f"{label} retaining collar", info={"role": "Port collar"},
    )
    ring.material = MaterialsLibrary().black_anodized
    marker = Sphere(
        center=ti.Vector([a + b for a, b in zip(nipple_center, marker_offset)]),
        radius=1.45, name=f"{label} thermal indicator", info={"role": label},
    )
    marker.material = _emissive_marker(glow_color)
    return [nipple, ring, marker]


def build_gyroid_heat_exchanger_objects():
    """Build the TPMS-partitioned core, its crossflow ports, and rails.

    Each renderable has at most one CSG operation: the core box is
    intersected with the Gyroid field three separate times (once per
    material), each with a different threshold/sign so the three results
    tile the block without overlap — see ``fluidform.Infills.Lattice``'s
    ``invert`` flag.
    """
    mat = MaterialsLibrary()

    core_center = ti.Vector([0.0, 42.0, 0.0])
    core_bounds = ti.Vector([35.0, 28.0, 24.0])

    # Copper membrane: the Gyroid's own zero-level surface, thickened into a
    # skeletal wall — |val| < WALL_HALF.
    wall = Box(center=core_center, bounds=core_bounds, name="Copper gyroid membrane",
               info={"role": "Heat-transfer wall", "material": "Copper"})
    wall.material = mat.copper
    wall = wall.intersection(Gyroid(period=_PERIOD, thickness=_WALL_HALF, lattice_type='skeletal'), k=0.0)

    # Hot channel labyrinth: one side of the surface — val < -WALL_HALF.
    hot_core = Box(center=core_center, bounds=core_bounds, name="Hot gyroid channel network",
                    info={"role": "Hot channel", "flow": "along Z"})
    hot_core.material = mat.red_glass
    hot_core = hot_core.intersection(
        Gyroid(period=_PERIOD, thickness=-_WALL_HALF, lattice_type='sheet'), k=0.0)

    # Cool channel labyrinth: the *other* side of the same surface —
    # val > +WALL_HALF, reached via invert=True rather than a second field.
    cool_core = Box(center=core_center, bounds=core_bounds, name="Cool gyroid channel network",
                     info={"role": "Cool channel", "flow": "along X"})
    cool_core.material = mat.cyan_glass
    cool_core = cool_core.intersection(
        Gyroid(period=_PERIOD, thickness=-_WALL_HALF, lattice_type='sheet', invert=True), k=0.0)

    # Rails frame the block top/bottom without hiding the crossflow ports.
    top_rail = Box(center=ti.Vector([0.0, 71.0, 0.0]), bounds=ti.Vector([38.0, 1.25, 26.0]),
                   name="Top mounting rail")
    bottom_rail = Box(center=ti.Vector([0.0, 13.0, 0.0]), bounds=ti.Vector([38.0, 1.25, 26.0]),
                      name="Bottom mounting rail")
    top_rail.material = mat.black_anodized
    bottom_rail.material = mat.black_anodized

    # Hot flows along Z (in at -Z, out at +Z); cool flows along X (in at -X,
    # out at +X) — crossflow, so each fluid gets its own pair of faces.
    ports = []
    ports += _build_port(
        (0.0, 42.0, -20.0), (0.0, 0.0, 7.0), (0.0, 0.0, -7.75),
        _Z_AXIS_QUAT, mat.red_glass, (1.0, 0.08, 0.02), "Hot inlet")
    ports += _build_port(
        (0.0, 42.0, 20.0), (0.0, 0.0, -7.0), (0.0, 0.0, 7.75),
        _Z_AXIS_QUAT, mat.red_glass, (1.0, 0.03, 0.01), "Hot outlet")
    ports += _build_port(
        (-25.5, 42.0, 0.0), (7.0, 0.0, 0.0), (-7.75, 0.0, 0.0),
        _X_AXIS_QUAT, mat.cyan_glass, (0.02, 0.8, 1.0), "Cool inlet")
    ports += _build_port(
        (25.5, 42.0, 0.0), (-7.0, 0.0, 0.0), (7.75, 0.0, 0.0),
        _X_AXIS_QUAT, mat.cyan_glass, (0.02, 0.55, 1.0), "Cool outlet")

    return [wall, hot_core, cool_core, top_rail, bottom_rail, *ports]


def build_gyroid_heat_exchanger_scene(
    *,
    name: str = "Gyroid Heat Exchanger",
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
        objects=build_gyroid_heat_exchanger_objects(),
        rt_enabled=False,
        headless=headless,
    )

    scene.show_bbox = False
    scene.show_floor = True
    scene.set_skylight(color=(0.10, 0.14, 0.22), intensity=0.22, enabled=True)

    # Warm key + cool and warm point accents sculpt the copper and make both
    # glass channel networks legible against the black Dark-theme environment.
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
    renderer = build_gyroid_heat_exchanger_scene(show_controls=True)
    renderer.start()
