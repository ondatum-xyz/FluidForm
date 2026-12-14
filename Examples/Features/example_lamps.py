"""
Lamps — Emissive Objects as the Only Light
==========================================
A gyroid lattice block, a ball and a floor in a dark room, lit only by two emissive
objects: a small warm lamp and a cool strip light. The scene's lights, skylight
and backdrop are all off.

In the path tracer (``render_mode = "full"``) each diffuse surface aims a ray at
one of the lamps every sample, as well as bouncing at random, and weighs the two
against each other (next-event estimation with multiple importance sampling), so
a small lamp lights the scene cleanly in a few dozen samples instead of a speckle
of fireflies.

Run:
    python Examples/Features/example_lamps.py
    python Examples/Features/example_lamps.py --render out.jpg [--quick]

Startup: about 4 s.
"""
import sys

from fluidform import Box, Camera, Gyroid, Scene, Sphere


def build_scene(**kw):
    floor = Box(center=(0, -0.5, 0), bounds=(30, 0.5, 20), color=(0.75, 0.75, 0.78), roughness=0.8)
    wall = Box(center=(0, 12, -14), bounds=(30, 12, 0.5), color=(0.7, 0.68, 0.66), roughness=0.9)
    block = Gyroid(period=2.5, thickness=0.25, color=(0.85, 0.6, 0.3), roughness=0.5).intersection(
        Box(center=(-5, 4, 0), bounds=(4, 4, 4)))
    ball = Sphere(center=(6, 3, 2), radius=3, color=(0.3, 0.5, 0.8), roughness=0.4)
    ball.material.coat, ball.material.coat_roughness = 0.8, 0.05     # a glazed ball
    lamp = Sphere(center=(1, 10, 4), radius=0.8, color=(1.0, 0.85, 0.6), emissivity=6.0, radiance=(1.0, 0.8, 0.55))
    strip = Box(center=(-14, 7, -4), bounds=(0.3, 5, 0.3), color=(0.7, 0.85, 1.0), emissivity=2.0,
                radiance=(0.6, 0.8, 1.0))
    scene = Scene(name="Lamps", objects=[floor, wall, block, ball, lamp, strip], build_volume=None,
                  camera=Camera(pos=(0, 12, 34), target=(0, 4, 0)), background_color=(0.0, 0.0, 0.0),
                  use_gradient=False, **kw)
    scene.show_bbox = False
    scene.render_mode = "full"
    for light in scene.lights:
        light.intensity = 0.0
    scene.set_skylight(enabled=False)
    scene.set_light_env(0.0)
    return scene


def render(path, quick=False):
    """Path-trace the room to ``path`` (1600 x 900 at 128 samples; 800 x 450 at 32
    with ``quick``)."""
    res, samples = ((800, 450), 32) if quick else ((1600, 900), 128)
    scene = build_scene(headless=True, res=res)
    scene.save_image(path, samples=samples, bounces=6)
    return path


if __name__ == "__main__":
    if "--render" in sys.argv:
        out = sys.argv[sys.argv.index("--render") + 1]
        print("wrote", render(out, quick="--quick" in sys.argv))
    else:
        build_scene().start()
