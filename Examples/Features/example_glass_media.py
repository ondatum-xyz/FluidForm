"""
Glass Media — Coloured and Cloudy Glass
=======================================
What fills a glass object (``set_medium``), path-traced (``render_mode = "full"``):

  1. Tinted glass as before: the colour is applied once, so slabs 2, 5 and 10 mm
     thick are all the same colour.
  2. Absorbing resin (``attenuation_distance``): the same slabs, now deeper in colour
     the thicker they are (Beer-Lambert), as a clear SLA resin print looks.
  3. Opal (``scatter``): light scatters inside the sphere, so it glows where the sun
     reaches it and lets the backdrop through only faintly.
  4. Smoky quartz (both, forward scattering ``anisotropy``): a haze that is brighter
     looking toward the light.

The preview applies the absorption; the scattering shows in the path tracer.

Run:
    python Examples/Features/example_glass_media.py
    python Examples/Features/example_glass_media.py --render out.jpg [--quick]

Startup: about 4 s.
"""
import sys

from fluidform import Box, Camera, Scene, Sphere


def build_scene(**kw):
    amber = (0.95, 0.55, 0.15)

    def steps(x, **medium):
        """Three slabs of resin side by side, 2, 5 and 10 mm thick (along the view)."""
        parts = []
        for k, t in enumerate((2.0, 5.0, 10.0)):
            b = Box(center=(x + (k - 1) * 4.0, 6.5, t / 2 - 5), bounds=(1.6, 5.5, t / 2), color=amber,
                    alpha=0.3, ior=1.5, roughness=0.0)
            parts.append(b.set_medium(**medium) if medium else b)
        return parts

    flat = steps(-24)                              # 1: tinted once
    resin = steps(-9, attenuation_distance=6.0)    # 2: Beer-Lambert
    opal = Sphere(center=(7, 6.5, 0), radius=5.5, color=(0.85, 0.92, 0.98), alpha=0.1, ior=1.45,
                  roughness=0.0).set_medium(attenuation_distance=25.0, scatter=0.8, anisotropy=0.2)
    quartz = Sphere(center=(22, 6.5, 0), radius=5.5, color=(0.75, 0.7, 0.65), alpha=0.1, ior=1.54,
                    roughness=0.0).set_medium(attenuation_distance=20.0, scatter=0.15, anisotropy=0.7)
    floor = Box(center=(0, 0.5, 0), bounds=(36, 0.5, 12), color=(0.82, 0.82, 0.84), roughness=0.7)
    scene = Scene(name="Glass media", objects=[*flat, *resin, opal, quartz, floor], build_volume=None,
                  camera=Camera(pos=(0, 11, 45), target=(0, 5.5, 0)), background_color=(0.88, 0.9, 0.93),
                  use_gradient=False, **kw)
    scene.show_bbox = False
    scene.render_mode = "full"
    scene.set_sun_lighting(direction=(-0.4, 0.8, 0.45), color=(1.0, 0.97, 0.92), intensity=4.0)
    return scene


def render(path, quick=False):
    """Path-trace the four media to ``path`` (1600 x 700 at 256 samples; 800 x 350 at 32
    with ``quick``)."""
    res, samples = ((800, 350), 32) if quick else ((1600, 700), 256)
    scene = build_scene(headless=True, res=res)
    scene.save_image(path, samples=samples, bounces=16)
    return path


if __name__ == "__main__":
    if "--render" in sys.argv:
        out = sys.argv[sys.argv.index("--render") + 1]
        print("wrote", render(out, quick="--quick" in sys.argv))
    else:
        build_scene().start()
