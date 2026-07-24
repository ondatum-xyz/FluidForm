#!/usr/bin/env python3
"""Generate the FluidForm showcase renders in this folder, headlessly.

Renders main.py's boolean-CSG demo scene (red/cyan glass + copper boxes,
gyroid sheet infill) once per theme, in Ray Traced mode for full glass
refraction and reflections, and writes a PNG per theme to this directory.
No window is opened — `Scene(headless=True)` never creates a `ti.ui.Window`,
so this runs on any machine with a GPU compute backend, display or not.

Both renders are opaque, showing their own theme's background — Light uses
the Classic theme's light background, Dark uses the Dark theme's actual
dark background, floor and bounding box (see TRANSPARENT below for the
now-unused cutout path, kept in case a future render wants it).

Usage:
    python Renders/generate_renders.py
    python Renders/generate_renders.py --res 1920 1080 --samples 32
    python Renders/generate_renders.py --themes Dark
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import taichi as ti

ti.init(arch=ti.gpu, offline_cache=True)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fluidform.Primitives import Box
from fluidform.Infills import Gyroid
from fluidform.SceneRenderer import Scene, Camera, BuildVolume
from fluidform.Assets.Library import MaterialsLibrary

OUTPUT_DIR = Path(__file__).parent

# User-facing render name -> actual fluidform.Assets.Themes theme name.
# There is no literal "Light" theme in FluidForm — "Classic" is its light-
# background theme, paired here with "Dark" for the light/dark showcase pair.
THEMES = {
    "Light": "Classic",
    "Dark": "Dark",
}

# Renders that get a transparent cutout (no backdrop, no floor/bbox) instead
# of a filled background. Neither showcase render uses this any more — both
# should show their own theme's actual background — but the capability is
# kept available per-name for future renders that might want it.
TRANSPARENT = {
    "Light": False,
    "Dark": False,
}


def build_scene(theme: str, res: tuple[int, int], transparent: bool = False) -> Scene:
    """The main.py demo scene: three boxes, one gyroid sheet, three materials."""
    mat = MaterialsLibrary()

    gyroid_sheet = Gyroid(period=10.0, thickness=0.5, lattice_type='sheet')

    box_1 = Box(center=ti.Vector([-25.0, 25.0, 0.0]), bounds=ti.Vector([12.5, 25.0, 25.0]))
    box_2 = Box(center=ti.Vector([25.0, 25.0, 0.0]), bounds=ti.Vector([12.5, 25.0, 25.0]))
    box_3 = Box(center=ti.Vector([0.0, 25.0, 0.0]), bounds=ti.Vector([12.5, 25.0, 25.0]))

    box_1.material = mat.red_glass
    box_2.material = mat.cyan_glass
    box_3.material = mat.copper

    box_1 = box_1.intersection(gyroid_sheet)
    box_2 = box_2.intersection(gyroid_sheet)
    box_3 = box_3.subtraction(gyroid_sheet)

    build_volume = BuildVolume(center=[0.0, 50.0, 0.0], size=[100.0, 100.0, 100.0], shape='box')
    camera = Camera(pos=(200.0, 100.0, 200.0), target=(0.0, 50.0, 0.0))

    scene = Scene(name="Implicit Engine", res=res, camera=camera,
                  build_volume=build_volume, theme=theme, show_controls=False,
                  objects=[box_1, box_2, box_3], rt_enabled=True, headless=True)
    if transparent:
        scene.show_bbox = False
        scene.show_floor = False
    return scene


def render_high_quality(scene: Scene, min_samples: int, max_seconds: float) -> np.ndarray:
    """Drive the Ray Traced accumulation loop to convergence, headlessly.

    render() with a static camera (Camera.is_moving defaults to False and is
    never set otherwise here, since nothing calls camera.update()) ramps the
    RT stride 4 -> 2 -> 1 and then keeps accumulating samples into
    pixels_accum each call. We stop once full resolution has accumulated at
    least `min_samples`, or after `max_seconds` as a safety cap.
    """
    scene.precompile()
    start = time.perf_counter()
    while True:
        scene.render()
        if scene._rt_stride == 1 and scene._rt_frame_count >= min_samples:
            break
        if time.perf_counter() - start > max_seconds:
            print(f"  [!] stopped at {max_seconds:.0f}s budget "
                  f"(stride={scene._rt_stride}, samples={scene._rt_frame_count})")
            break

    display_buf = scene.pixels_accum if scene._accum_count > 1 else scene.pixels
    return display_buf.to_numpy()


def compute_alpha_mask(scene: Scene) -> np.ndarray:
    """Opaque wherever the primary camera ray hits real scene geometry.

    A fresh render_visibility pass (already JIT-warmed by precompile()) gives
    vis_id >= 0 only where a ray actually hit an object. Masking on hit-id
    rather than pixel color means glass surfaces stay opaque even though
    their color legitimately shows background/sky through refraction — only
    truly empty pixels (and, with show_bbox/show_floor off, the floor and
    bounding-box wireframe) become transparent.
    """
    scene.sync_uniforms()
    u = scene.uniforms[None]
    scene.render_visibility(
        scene.camera.pos, scene.camera.target, scene.oob_mode,
        u.has_bv, u.bv_center, u.bv_bounds, 1, 0, scene.show_references[None])
    hit = scene.vis_id.to_numpy() >= 0
    return hit.transpose(1, 0)[::-1]  # match save_png's (row, col) orientation


def save_png(pixels: np.ndarray, path: Path, alpha: np.ndarray | None = None) -> None:
    from PIL import Image
    srgb = np.clip(pixels, 0.0, 1.0)
    rgb = (srgb * 255.0).round().astype(np.uint8)
    rgb = rgb.transpose(1, 0, 2)[::-1]  # (x, y, rgb) with y-up -> (row, col, rgb) top-down
    if alpha is None:
        img = Image.fromarray(rgb, mode="RGB")
    else:
        a = (alpha.astype(np.uint8) * 255)
        img = Image.fromarray(np.dstack([rgb, a]), mode="RGBA")
    img.save(path)
    print(f"  wrote {path.relative_to(OUTPUT_DIR.parent)} ({path.stat().st_size / 1024:.0f} KiB)")


def _render_one(name: str, res: tuple[int, int], samples: int, max_seconds: float) -> None:
    transparent = TRANSPARENT[name]
    print(f"[{name}] rendering ({res[0]}x{res[1]}, theme={THEMES[name]!r}"
          f"{', transparent cutout' if transparent else ''})…")
    scene = build_scene(THEMES[name], res=res, transparent=transparent)
    pixels = render_high_quality(scene, min_samples=samples, max_seconds=max_seconds)
    alpha = compute_alpha_mask(scene) if transparent else None
    save_png(pixels, OUTPUT_DIR / f"{name}.png", alpha=alpha)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--res", type=int, nargs=2, default=(2560, 1440), metavar=("W", "H"))
    parser.add_argument("--samples", type=int, default=128,
                         help="minimum full-resolution RT samples to accumulate per image (default: 128)")
    parser.add_argument("--max-seconds", type=float, default=2400.0,
                         help="per-image time budget safety cap in seconds (default: 2400)")
    parser.add_argument("--themes", nargs="+", default=list(THEMES), choices=list(THEMES),
                         help="which showcase renders to (re)generate (default: all)")
    args = parser.parse_args()

    if len(args.themes) > 1:
        # Building a second Scene's Taichi kernels in the same process trips a
        # Taichi AST-compiler assertion on re-trace (ast_transformer.py's
        # build_FunctionDef). Tests/run_tests.py works around the identical
        # class of issue by giving every suite its own subprocess ("one
        # ti.init per suite") — do the same here, one subprocess per theme,
        # so this script still runs as a single command with no arguments.
        import subprocess
        script = str(Path(__file__).resolve())
        for name in args.themes:
            subprocess.run([sys.executable, script,
                             "--res", str(args.res[0]), str(args.res[1]),
                             "--samples", str(args.samples),
                             "--max-seconds", str(args.max_seconds),
                             "--themes", name], check=True)
        return

    _render_one(args.themes[0], tuple(args.res), args.samples, args.max_seconds)


if __name__ == "__main__":
    main()
