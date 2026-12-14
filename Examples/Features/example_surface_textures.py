"""Surface textures: height maps displaced into the shape (``GeometryObject.displace``).

Four parts, each textured differently (``fluidform.textures``):

- a knob with a diamond knurl wrapped round it (``mapping="cylindrical"``),
- a block covered in hexagonal tiles on every face (``mapping="triplanar"``),
- a plate with raised lettering on its top (``mapping="planar"``, ``text``),
- a ball with irregular cells pressed into it (a negative depth engraves).

The textures are geometry, not shading: they cast shadows, combine with CSG and
export to STL.

    python Examples/Features/example_surface_textures.py                 # the viewer
    python Examples/Features/example_surface_textures.py --render out.png [--quick]
    python Examples/Features/example_surface_textures.py --stl knob.stl  # the knob alone
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from fluidform import Box, Camera, Cylinder, RoundedBox, Scene, Sphere  # noqa: E402
from fluidform.textures import hexagons, knurl, text, voronoi  # noqa: E402


def knob():
    return Cylinder(center=(-24.0, 0.0, 0.0), radius=9.0, height=16.0, color=(0.78, 0.80, 0.83),
                    metallic=0.0, roughness=0.5).displace(
        knurl(), depth=0.7, size=3.0, mapping="cylindrical", axis="y")


def block():
    return Box(center=(0.0, 0.0, 0.0), bounds=(8.0, 8.0, 8.0), color=(0.85, 0.45, 0.2), roughness=0.5).displace(
        hexagons(), depth=0.6, size=3.2)


def plate():
    return RoundedBox(center=(0.0, -6.0, 22.0), bounds=(20.0, 2.0, 8.0), radius=1.0, color=(0.2, 0.45, 0.8),
                      roughness=0.45).displace(text("FluidForm"), depth=1.0, size=34.0, mapping="planar", axis="y")


def ball():
    return Sphere(center=(24.0, 1.0, 0.0), radius=9.0, color=(0.9, 0.88, 0.82), roughness=0.6).displace(
        voronoi(cells=10), depth=-0.6, size=9.0)


def build_objects():
    return [knob(), block(), plate(), ball()]


def _camera():
    return Camera(pos=(10.0, 45.0, 75.0), target=(0.0, -2.0, 6.0))


def build_scene(*, res=(1280, 720), headless=False, show_controls=False):
    return Scene(name="Surface textures", res=res, camera=_camera(), objects=build_objects(),
                 show_controls=show_controls, headless=headless, build_volume=None)


def render(path, quick=False):
    res, spp = ((800, 450), 16) if quick else ((1600, 900), 96)
    scene = Scene(name="Surface textures", res=res, camera=_camera(), objects=build_objects(), headless=True,
                  build_volume=None, background_color=(0.93, 0.94, 0.95), use_gradient=False)
    scene.show_bbox = False
    scene.set_sun_lighting(direction=(-0.4, 0.9, 0.5), color=(1.0, 0.97, 0.92), intensity=4.0)
    scene.render_mode = "full"
    scene.save_image(path, samples=spp, bounces=3)
    print(f"  wrote {path}")


def export_stl(path):
    from fluidform import MarchingCubes
    scene = Scene(name="knob", objects=[knob()], headless=True, build_volume=None)
    MarchingCubes.export_sdf_to_stl(scene, path, resolution=200)
    print(f"  wrote {path}")


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--render" in args:
        render(args[args.index("--render") + 1], "--quick" in args)
    elif "--stl" in args:
        export_stl(args[args.index("--stl") + 1])
    else:
        build_scene(show_controls=True).start()
