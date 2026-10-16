#!/usr/bin/env python3
"""Render main.py's demo scene as a cinematic orbiting movie clip, headlessly.

Sweeps the camera in a level orbit around the scene target while the Ray
Trace path tracer accumulates each frame to a clean, low-noise image. The
sky/floor/bounding-box backdrop and skylight fill are switched off so the
glass boxes sit on a pure black void, lit only by the scene's own lights —
including the default warm point light below the scene (see
Scene._setup_default_lights in fluidform/scene_renderer.py) — for an
under-lit, glass-glowing-in-the-dark look.

No window is opened — `Scene(headless=True)` never creates a `ti.ui.Window`,
so this runs on any machine with a GPU compute backend, display or not.

Usage:
    python Renders/generate_cinematic_orbit.py
    python Renders/generate_cinematic_orbit.py --res 1920 1080 --duration 12 --samples 48
    python Renders/generate_cinematic_orbit.py --degrees 180 --fps 24 --out Renders/orbit.mp4
"""
import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import taichi as ti

ti.init(arch=ti.gpu, offline_cache=True)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fluidform.primitives import Box
from fluidform.infills import Gyroid
from fluidform.scene_renderer import Scene, Camera, BuildVolume
from fluidform.assets.library import MaterialsLibrary

OUTPUT_DIR = Path(__file__).parent


def build_scene(res: tuple[int, int]) -> Scene:
    """The main.py demo scene, with the background switched off.

    Same three boxes / gyroid-sheet infill / materials as main.py, but with
    show_bbox, show_floor and the skylight fill all disabled and the theme
    background forced to black, so nothing but the lit geometry is visible.
    """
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
                  build_volume=build_volume, theme="Classic", show_controls=False,
                  objects=[box_1, box_2, box_3], rt_enabled=True, headless=True)

    # Background off: no floor, no bounding box, no sky gradient, no skylight
    # fill. What's left lighting the scene is the default 3-light rig set up
    # by Scene.__init__ — a warm underlight at (0, -50, 0) among them — so the
    # glass reads as under-lit against a black void instead of washed out by
    # a bright backdrop.
    scene.skylight_enabled[None] = 0

    # HDRI Enabled (Lighting tab setting) — no texture has been loaded via
    # load_hdri(), so hdri_pixels is still all zeros; this just switches the
    # background/IBL source from the sky gradient to that (black) texture.
    scene.hdri_enabled[None] = 1

    return scene


def _restart_accumulation(scene: Scene) -> None:
    """Discard accumulated RT samples so the next call starts a clean frame.

    Mirrors the reset Scene.render() itself performs on the camera-moving /
    scene-dirty paths (see SceneRenderer.py's render()) — we drive the camera
    directly here (never call Camera.update()), so that automatic reset never
    fires and has to be replicated by hand between orbit angles.
    """
    scene._rt_clear_full()
    scene._rt_frame_count = 0
    scene._rt_stride = 4
    scene._rt_phase_count = 0
    scene._has_settled_frame = False
    scene._godray_dirty = True


def _set_camera_orbit(scene: Scene, radius: float, theta: float, phi: float, target) -> None:
    """Position the camera on a sphere of `radius` around `target`.

    theta = azimuth (rotation around the world Y axis), phi = polar angle
    from +Y (elevation) — same spherical convention Camera._orbit() uses for
    interactive orbiting.
    """
    rel = (
        radius * math.sin(phi) * math.cos(theta),
        radius * math.cos(phi),
        radius * math.sin(phi) * math.sin(theta),
    )
    pos = (target[0] + rel[0], target[1] + rel[1], target[2] + rel[2])
    scene.camera.cam.position(*pos)
    scene.camera.cam.lookat(*target)


def render_frame(scene: Scene, min_samples: int, max_seconds: float) -> np.ndarray:
    """Accumulate RT samples at the current (already-reset) camera pose.

    Same polling loop as Renders/generate_renders.py's render_high_quality():
    keep calling scene.render() until full resolution (stride==1) has
    accumulated at least `min_samples` samples, or the per-frame time budget
    runs out.
    """
    start = time.perf_counter()
    while True:
        scene.render()
        if scene._rt_stride == 1 and scene._rt_frame_count >= min_samples:
            break
        if time.perf_counter() - start > max_seconds:
            print(f"    [!] frame stopped at {max_seconds:.0f}s budget "
                  f"(stride={scene._rt_stride}, samples={scene._rt_frame_count})")
            break

    display_buf = scene.pixels_accum if scene._accum_count > 1 else scene.pixels
    return display_buf.to_numpy()


def to_image(pixels: np.ndarray) -> np.ndarray:
    """Taichi's (x, y, rgb) y-up field layout -> standard (row, col, rgb) top-down uint8."""
    srgb = np.clip(pixels, 0.0, 1.0)
    rgb = (srgb * 255.0).round().astype(np.uint8)
    return rgb.transpose(1, 0, 2)[::-1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--res", type=int, nargs=2, default=(1280, 720), metavar=("W", "H"))
    parser.add_argument("--fps", type=float, default=30.0, help="output frame rate (default: 30)")
    parser.add_argument("--duration", type=float, default=8.0, help="clip length in seconds (default: 8)")
    parser.add_argument("--degrees", type=float, default=360.0,
                         help="total azimuth sweep across the clip (default: 360, a full orbit)")
    parser.add_argument("--samples", type=int, default=24,
                         help="minimum full-resolution RT samples to accumulate per frame (default: 24)")
    parser.add_argument("--max-seconds-per-frame", type=float, default=60.0,
                         help="per-frame time budget safety cap in seconds (default: 60)")
    parser.add_argument("--out", type=str, default=str(OUTPUT_DIR / "cinematic_orbit.mp4"),
                         help="output .mp4 path (default: Renders/cinematic_orbit.mp4)")
    args = parser.parse_args()

    num_frames = max(1, round(args.duration * args.fps))
    print(f"[cinematic_orbit] {num_frames} frames @ {args.fps} fps, "
          f"{args.res[0]}x{args.res[1]}, {args.degrees}° sweep, "
          f">= {args.samples} RT samples/frame")

    scene = build_scene(tuple(args.res))
    scene.precompile()
    # First render_mode==1 call JIT-compiles the RT kernel and returns early
    # (see Scene.render()'s "if not self._rt_compiled" branch) — pay that
    # cost once, up front, before the orbit loop's timing matters.
    scene.render()

    target = (float(scene.camera.target.x), float(scene.camera.target.y), float(scene.camera.target.z))
    pos0 = scene.camera.pos
    rel0 = (float(pos0.x) - target[0], float(pos0.y) - target[1], float(pos0.z) - target[2])
    radius = math.sqrt(rel0[0] ** 2 + rel0[1] ** 2 + rel0[2] ** 2)
    theta0 = math.atan2(rel0[2], rel0[0])
    phi0 = math.acos(max(-1.0, min(1.0, rel0[1] / radius)))

    sweep = math.radians(args.degrees)
    # A full 360 degree sweep divides by num_frames so the last frame stops
    # one step short of a full circle (frame 0 already covers that angle);
    # a partial sweep divides by num_frames - 1 so the last frame lands
    # exactly on --degrees.
    is_full_circle = abs(args.degrees % 360.0) < 1e-9
    step_divisor = num_frames if is_full_circle else max(1, num_frames - 1)

    import imageio
    writer = imageio.get_writer(args.out, fps=args.fps, codec="libx264",
                                 quality=8, macro_block_size=None)
    try:
        t_total = time.perf_counter()
        for i in range(num_frames):
            theta = theta0 + sweep * (i / step_divisor)
            _set_camera_orbit(scene, radius, theta, phi0, target)
            _restart_accumulation(scene)

            t_frame = time.perf_counter()
            pixels = render_frame(scene, args.samples, args.max_seconds_per_frame)
            writer.append_data(to_image(pixels))

            print(f"  frame {i + 1}/{num_frames}  "
                  f"({time.perf_counter() - t_frame:.1f}s, "
                  f"samples={scene._rt_frame_count}, "
                  f"total {time.perf_counter() - t_total:.1f}s)", flush=True)
    finally:
        writer.close()

    print(f"[cinematic_orbit] wrote {args.out}")


if __name__ == "__main__":
    main()
