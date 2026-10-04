#!/usr/bin/env python3
"""Ray-traced hero renders of the coral exchangers and cores.

    python Renders/generate_coral_renders.py maze Dark
    python Renders/generate_coral_renders.py labyrinth Classic --res 1920 1080 --samples 512
    python Renders/generate_coral_renders.py chain Dark

One scene per process (Taichi can't build a second Scene's kernels in the
same process). The first ray-trace compile takes minutes. PNGs go to
Renders/coral/.
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "Examples" / "Advanced"))
sys.path.insert(0, str(HERE))

import taichi as ti  # noqa: E402

ti.init(arch=ti.gpu, offline_cache=True)

from generate_renders import render_high_quality, save_png, studio_environment  # noqa: E402

LOOK = {"Classic": dict(light=0.7, sky=0.25, strips=2.5), "Dark": dict(light=1.0, sky=None, strips=5.0)}


def build(kind, theme, res):
    if kind in ("maze", "labyrinth"):
        import example_coral_heat_exchanger as hx
        return hx.build_coral_hx_scene(core=kind, res=res, theme=theme, headless=True)
    import example_coral_cores as cc
    scene = cc.build_coral_scene(res=res, theme=theme, headless=True, cores=(kind,), section_height=None)
    return scene


# kind -> (camera position, target): the cores' default camera looks down
# on a section plane, which is no hero shot.
CAMERAS = {"chain": ((75.0, 120.0, 250.0), (0.0, 80.0, 0.0)),
           "budding": ((75.0, 110.0, 240.0), (0.0, 75.0, 0.0))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["maze", "labyrinth", "chain", "budding"])
    ap.add_argument("theme", choices=list(LOOK))
    ap.add_argument("--res", type=int, nargs=2, default=(1600, 1000))
    ap.add_argument("--samples", type=int, default=256)
    ap.add_argument("--max-seconds", type=float, default=1800.0)
    a = ap.parse_args()
    scene = build(a.kind, a.theme, tuple(a.res))
    if a.kind in CAMERAS and a.kind != "chain":
        pos, tgt = CAMERAS[a.kind]
        scene.camera.pos[0], scene.camera.pos[1], scene.camera.pos[2] = pos
        scene.camera.target[0], scene.camera.target[1], scene.camera.target[2] = tgt
    if a.kind == "chain":
        # Cut high up, where all 8 mazes are grown, and look down on them.
        cut = 0.85 * 170.0
        scene.slices[0].data = ti.Vector([0.0, 1.0, 0.0, cut])
        scene.slices[0].state = 1
        scene.slices[0].visuals = 0
        scene.camera.pos[0], scene.camera.pos[1], scene.camera.pos[2] = 55.0, cut + 105.0, 105.0
        scene.camera.target[0], scene.camera.target[1], scene.camera.target[2] = 0.0, cut - 30.0, 0.0
    if a.kind in ("maze", "labyrinth"):
        # Cut across the fully grown middle of the core and look down on the
        # section: that's where the maze or labyrinth shows.
        H = max(o.bounds_max[1] for o in scene.objects)
        cut = 0.5 * H - 2.0
        scene.slices[0].data = ti.Vector([0.0, 1.0, 0.0, cut])
        scene.slices[0].state = 1
        scene.slices[0].visuals = 0
        scene.camera.pos[0], scene.camera.pos[1], scene.camera.pos[2] = 45.0, cut + 85.0, 85.0
        scene.camera.target[0], scene.camera.target[1], scene.camera.target[2] = 0.0, cut - 8.0, 0.0
    look = LOOK[a.theme]
    scene.rt_enabled = True
    scene.show_bbox = False
    for i in range(3):
        scene.lights[i].intensity = scene.lights[i].intensity * look["light"]
    if look["sky"] is not None:
        scene.set_skylight(intensity=look["sky"])
    studio_environment(scene, a.theme, look["strips"])
    px = render_high_quality(scene, a.samples, a.max_seconds)
    out = HERE / "coral" / f"{a.kind}_{a.theme.lower()}.png"
    out.parent.mkdir(exist_ok=True)
    from PIL import Image
    import numpy as np
    rgb = (np.clip(px, 0, 1) * 255).round().astype(np.uint8).transpose(1, 0, 2)[::-1]
    Image.fromarray(rgb).save(out)
    print("WROTE", out)


if __name__ == "__main__":
    main()
