#!/usr/bin/env python3
"""Render the 1 kN LOx/Ethanol rocket engine (Examples/Advanced/advanced_rocket_engine.py)
headlessly, using the same pipeline as generate_renders.py.

Builds the engine scene (tube-wall cooling jacket, coaxial swirl injector,
quarter-section cutaway) via that example's build_engine(), then renders it
and writes a PNG to this directory. No window is opened --
Scene(headless=True) never creates a ti.ui.Window, so this runs on any
machine with a GPU compute backend, display or not.

Uses the raster/deferred tier (render_raster(), tonemapped into
pixels_accum -- see Tests/test_render_modes_integration.py for the same
call pattern), not Ray Traced mode: this scene is all opaque metal (copper,
stainless, aluminium), so there is no glass refraction to justify RT's
multi-bounce path tracer, whose kernel alone took ~10 minutes to compile
for this object count. The raster tier's own kernel (Visibility +
single-bounce Reflections) is what precompile() actually warms and is far
cheaper, and a single render_raster() call already produces a
full-quality, tonemapped frame (no sample-accumulation loop needed).

Usage:
    python Renders/generate_rocket_engine_render.py
    python Renders/generate_rocket_engine_render.py --res 1920 1080
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import taichi as ti

ti.init(arch=ti.gpu, offline_cache=True)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "Examples" / "Advanced"))

from fluidform.SceneRenderer import Scene, Camera

import advanced_rocket_engine as rocket_engine

OUTPUT_DIR = Path(__file__).parent


def build_scene(res: tuple[int, int]):
    """The 1 kN LOx/Ethanol engine scene, quarter-section cutaway, from
    advanced_rocket_engine.build_engine() (design + geometry shared with the
    interactive example -- see that file for the physics).

    Returns (scene, cam_pos, cam_target) -- render_raster() takes the
    camera explicitly rather than reading it off the Scene.
    """
    objects, bv = rocket_engine.build_engine()

    center_y = float(bv.center_val[1])
    radius = max(float(bv.size_val[0]), float(bv.size_val[2])) / 2.0
    height = float(bv.size_val[1])
    bottom_y = center_y - height / 2.0

    # The nozzle wall is only 2 mm thick, so its quarter-cut barely changes
    # the OUTER silhouette (cutting a sliver from a thin shell leaves the
    # outer contour almost untouched -- the cut only reads by looking past
    # the missing material into the hollow bore, confirmed via a direct
    # render_visibility ray test: looking from inside the bore toward the
    # removed (+X,+Z) wedge gives a 0.0 hit fraction, pure background).
    # The injector assembly (plate, ox post, fuel sleeve) is mostly SOLID,
    # so its cut cross-section has real visible area -- frame there instead
    # of the distant nozzle-exit silhouette, and this is also literally the
    # new geometry (cooling jacket + coaxial swirl injector) being shown off.
    target = (0.0, center_y, 0.0)
    span = max(radius * 2.0, height) * 1.2
    cam_pos = (target[0] + span * 1.0, target[1] + span * 0.5, target[2] + span * 0.55)
    camera = Camera(pos=cam_pos, target=target)

    scene = Scene(name="1 kN LOx/Ethanol Engine", res=res, camera=camera,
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
    args = parser.parse_args()

    res = tuple(args.res)
    print(f"[RocketEngine] rendering ({res[0]}x{res[1]}, quarter-section cutaway)...")
    scene, cam_pos, cam_target = build_scene(res)
    pixels = render_frame(scene, cam_pos, cam_target)
    save_png(pixels, OUTPUT_DIR / "RocketEngine.png")


if __name__ == "__main__":
    main()
