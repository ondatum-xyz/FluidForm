#!/usr/bin/env python3
"""Generate the FluidForm gyroid heat exchanger showcase renders headlessly.

Renders main.py's gyroid (TPMS) heat exchanger (two interlocked gyroid
fluid labyrinths inside a cut-away housing) once per theme, with the WGSL
path tracer for full glass refraction and reflections, and writes a PNG
per theme to this directory.
No window is opened — a headless Scene renders through wgpu with no OS
window, so this runs on any machine with a GPU, display or not.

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

from main import build_heat_exchanger_scene
from fluidform.scene_renderer import Scene

OUTPUT_DIR = Path(__file__).parent

# User-facing render name -> actual fluidform.assets.themes theme name.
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

# Showcase-only lighting trims per render, applied on top of the theme. The
# Classic theme's warm-white studio backdrop doubles as ambient light, and
# at full strength it washes the saturated fluid colours out to pastels
# after ACES; a dimmer key/fill/rim and skylight keep them reading.
# Dark's lighting is already right as-is.
LIGHT_SCALE = {
    "Light": 0.7,
    "Dark": 1.0,
}
SKYLIGHT_INTENSITY = {
    "Light": 0.25,
    "Dark": None,  # keep the theme's own
}

# Softbox strips in the procedural studio environment (see
# studio_environment()), per render: overall radiance of the strips.
# Glass shows whatever it refracts and reflects, so it needs bright shapes
# to pick up; a plain backdrop leaves it washed out (Light) or black (Dark).
STUDIO_STRIPS = {
    "Light": 2.5,
    "Dark": 5.0,
}


def studio_environment(scene: Scene, theme: str, strip_radiance: float) -> None:
    """Upload a procedural equirectangular "studio" as the scene's HDRI.

    The environment is the theme's own background colour everywhere the
    camera looks directly (so each render keeps its theme's backdrop), plus
    soft-edged light strips overhead and behind the camera, out of shot,
    for the glass to refract and reflect. It's written straight into
    `hdri_pixels` as linear float, so the strips can be brighter than 1.0,
    which no LDR file on disk could express.
    """
    from fluidform.assets.themes import themes

    H, W = scene._HDRI_H, scene._HDRI_W
    # Pixel centres -> direction, matching Scene.sample_hdri's lat-long mapping.
    theta = (np.arange(H) + 0.5) / H * np.pi              # 0 = straight up (+Y)
    phi = (np.arange(W) + 0.5) / W * 2.0 * np.pi - np.pi   # atan2(z, x)
    th, ph = np.meshgrid(theta, phi, indexing="ij")

    def band(x, lo, hi, soft):
        """1 inside [lo, hi], smooth falloff over `soft` either side."""
        return (np.clip((x - lo + soft) / soft, 0, 1) * np.clip((hi + soft - x) / soft, 0, 1))

    def phi_dist(a):
        return np.abs((ph - a + np.pi) % (2.0 * np.pi) - np.pi)

    deg = np.pi / 180.0
    # Overhead: two long parallel softboxes running along the flow axis (X).
    top = sum(band(th, 8 * deg, 38 * deg, 4 * deg) * band(phi_dist(a), 0, 9 * deg, 3 * deg)
              for a in (np.pi / 2, -np.pi / 2))
    # Behind the camera (+Z, phi = +90°): two tall vertical strips, angled
    # off the view axis so camera-facing flats (the cut-away's section
    # faces) don't mirror them straight back as a white wash.
    back = sum(band(th, 50 * deg, 105 * deg, 5 * deg) * band(phi_dist(a), 0, 5 * deg, 2 * deg)
               for a in (50 * deg, 130 * deg))
    # Either side of the part (±X, 90° off the view axis, so out of shot):
    # broad panels that give the glass lattice something to refract when
    # seen side-on.
    sides = sum(band(th, 45 * deg, 110 * deg, 6 * deg) * band(phi_dist(a), 0, 14 * deg, 5 * deg)
                for a in (0.0, np.pi))
    strips = np.clip(top + back + sides, 0.0, 1.0)[..., None] * strip_radiance

    base = np.array(themes[theme]["bg_color"], dtype=np.float32)
    # The theme's backdrop only needs to fill the half of the sky the camera
    # can see (-Z). Behind the camera (+Z) it fades to a dim studio grey, so
    # metal has dark surroundings to reflect and reads as copper rather than
    # a pale mirror of a white room.
    behind = np.clip(np.sin(ph) / np.sin(25 * deg), 0.0, 1.0)[..., None]   # 1 once > 25° into +Z
    dim = np.minimum(base, 0.12)
    env = (base * (1.0 - behind) + dim * behind
           + strips * np.array([1.0, 0.98, 0.95], dtype=np.float32))
    # hdri_pixels is [x, y] = [col, row]; env is [row, col, 3].
    scene.hdri_pixels.from_numpy(np.ascontiguousarray(env.transpose(1, 0, 2), dtype=np.float32))
    scene.hdri_enabled[None] = 1
    scene._hdri_loaded = True


def build_scene(theme: str, res: tuple[int, int], transparent: bool = False,
                light_scale: float = 1.0, skylight: float | None = None,
                strip_radiance: float | None = None) -> Scene:
    """The same gyroid heat exchanger built by main.py, without a window."""
    scene = build_heat_exchanger_scene(
        name="Gyroid Heat Exchanger",
        res=res,
        theme=theme,
        show_controls=False,
        headless=True,
    )
    scene.show_bbox = False  # the wireframe build box only clutters a hero shot
    for i in range(3):
        scene.lights[i].intensity = scene.lights[i].intensity * light_scale
    if skylight is not None:
        scene.set_skylight(intensity=skylight)
    if strip_radiance is not None:
        studio_environment(scene, theme, strip_radiance)
    if transparent:
        scene.show_floor = False
    return scene


def render_high_quality(scene: Scene, min_samples: int, max_seconds: float) -> np.ndarray:
    """Drive the progressive path tracer to convergence, headlessly.

    Each render() with a static camera (nothing calls camera.update() here)
    adds samples: 4x4, then 2x2, then full-resolution passes, each 8x8 tile
    sampling until its variance settles. We stop once a full-resolution
    pixel has `min_samples`, every tile has converged, or after
    `max_seconds` as a safety cap. Returns (H, W, 3) in [0, 1], top row first.
    """
    scene.precompile()
    start = time.perf_counter()
    while True:
        scene.render()
        if scene._rt_frame_count >= min_samples or scene._rt_idle():
            break
        if time.perf_counter() - start > max_seconds:
            print(f"  [!] stopped at {max_seconds:.0f}s budget (samples={scene._rt_frame_count})")
            break
    return scene.frame_image()


def compute_alpha_mask(scene: Scene) -> np.ndarray:
    """Opaque wherever the primary camera ray hits real scene geometry.

    A primary-ray trace gives an object id >= 0 only where a ray actually
    hit an object. Masking on hit-id rather than pixel color means glass
    surfaces stay opaque even though their color legitimately shows
    background/sky through refraction — only truly empty pixels (and, with
    show_bbox/show_floor off, the floor and bounding-box wireframe) become
    transparent.
    """
    ws = scene._viewer.sync.ws
    cam = scene.camera
    _, ids, _ = ws.trace(cam.pos, cam.target, res=tuple(scene.res), t_max=ws.reach(cam.pos))
    return (ids >= 0).transpose(1, 0)[::-1]  # [i, j] y-up -> (row, col) top-down


def save_png(pixels: np.ndarray, path: Path, alpha: np.ndarray | None = None) -> None:
    """``pixels``: (H, W, 3) in [0, 1], top row first (``Scene.frame_image``)."""
    from PIL import Image
    rgb = (np.clip(pixels, 0.0, 1.0) * 255.0).round().astype(np.uint8)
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
    scene = build_scene(THEMES[name], res=res, transparent=transparent,
                        light_scale=LIGHT_SCALE[name], skylight=SKYLIGHT_INTENSITY[name],
                        strip_radiance=STUDIO_STRIPS[name])
    pixels = render_high_quality(scene, min_samples=samples, max_seconds=max_seconds)
    alpha = compute_alpha_mask(scene) if transparent else None
    save_png(pixels, OUTPUT_DIR / f"{name}.png", alpha=alpha)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--res", type=int, nargs=2, default=(2560, 1440), metavar=("W", "H"))
    parser.add_argument("--samples", type=int, default=10*128,
                         help="minimum full-resolution RT samples to accumulate per image (default: 1280)")
    parser.add_argument("--max-seconds", type=float, default=2400.0,
                         help="per-image time budget safety cap in seconds (default: 2400)")
    parser.add_argument("--themes", nargs="+", default=list(THEMES), choices=list(THEMES),
                         help="which showcase renders to (re)generate (default: all)")
    args = parser.parse_args()

    if len(args.themes) > 1:
        # One subprocess per theme: a second Scene in one process re-traces
        # its Taichi scene kernels (sync_objects_to_gpu), which trips a Taichi
        # AST-compiler assertion (ast_transformer.py's build_FunctionDef), so
        # this still runs as a single command with no arguments.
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
