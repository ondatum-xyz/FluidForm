#!/usr/bin/env python3
"""Render the rocket engine cutaway (Examples/Advanced/advanced_rocket_engine.py)
headlessly, using the same pipeline as generate_renders.py.

Builds the engine (injector head bolted to a regeneratively cooled chamber
and bell nozzle, quarter-section cutaway) via that example's
build_engine(), frames it with the example's own cutaway_camera(), renders
it and writes a PNG to this directory. No window is opened --
Scene(headless=True) never creates a ti.ui.Window, so this runs on any
machine with a GPU compute backend, display or not.

Uses the raster tier (render_raster(), tonemapped into pixels_accum -- see
Tests/test_render_modes_integration.py for the same call pattern): the
scene is all opaque metal, so a single render_raster() call already gives
a full-quality frame. Pass --exploded for the head lifted off.

Usage:
    python Renders/generate_rocket_engine_render.py
    python Renders/generate_rocket_engine_render.py --res 1920 1080
    python Renders/generate_rocket_engine_render.py --exploded
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import taichi as ti

ti.init(arch=ti.gpu, offline_cache=True)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "Examples" / "Advanced"))

from fluidform.scene_renderer import Scene

import advanced_rocket_engine as rocket_engine

OUTPUT_DIR = Path(__file__).parent


def build_scene(res: tuple[int, int], exploded: bool = False):
    """The rocket engine scene from advanced_rocket_engine.build_engine()
    (geometry shared with the interactive example), framed by its
    cutaway_camera().

    Returns (scene, cam_pos, cam_target) -- render_raster() takes the
    camera explicitly rather than reading it off the Scene.
    """
    objects, bv = rocket_engine.build_engine(exploded=exploded)
    camera = rocket_engine.cutaway_camera(bv)
    cam_pos = tuple(float(c) for c in camera.default_pos)
    target = tuple(float(c) for c in camera.default_target)
    scene = Scene(name="Rocket Engine", res=res, camera=camera,
                  build_volume=bv, theme="Classic", show_controls=False,
                  objects=objects, headless=True)
    return scene, cam_pos, target


def render_frame(scene: Scene, cam_pos, cam_target) -> np.ndarray:
    """One raster/deferred frame: full-quality, no accumulation loop needed."""
    scene.precompile()
    cp = ti.Vector(list(cam_pos))
    ct = ti.Vector(list(cam_target))
    scene.render_raster(cp, ct, 1)
    return scene.pixels_accum.to_numpy()


def save_png(pixels: np.ndarray, path: Path) -> None:
    from PIL import Image
    srgb = np.clip(pixels, 0.0, 1.0)
    rgb = (srgb * 255.0).round().astype(np.uint8)
    rgb = rgb.transpose(1, 0, 2)[::-1]  # (x, y, rgb) with y-up -> (row, col, rgb) top-down
    img = Image.fromarray(rgb, mode="RGB")
    img.save(path)
    print(f"  wrote {path.relative_to(OUTPUT_DIR.parent)} ({path.stat().st_size / 1024:.0f} KiB)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--res", type=int, nargs=2, default=(1920, 1080), metavar=("W", "H"))
    parser.add_argument("--exploded", action="store_true", help="lift the injector head off the chamber")
    args = parser.parse_args()

    res = tuple(args.res)
    print(f"[RocketEngine] rendering ({res[0]}x{res[1]}, quarter-section cutaway)...")
    scene, cam_pos, cam_target = build_scene(res, args.exploded)
    pixels = render_frame(scene, cam_pos, cam_target)
    save_png(pixels, OUTPUT_DIR / "RocketEngine.png")


if __name__ == "__main__":
    main()
