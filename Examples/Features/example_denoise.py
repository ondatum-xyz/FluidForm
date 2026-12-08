"""
Denoise — A Clean Picture from a Few Samples
============================================
The lamp-lit room of ``example_lamps.py`` path-traced at 16 samples per pixel, then
cleaned up by Intel Open Image Denoise, guided by each pixel's albedo and normal so
the lattice's struts and the ball's highlight stay sharp.

Needs the ``denoise`` extra: ``pip install 'fluidform[denoise]'``. In the window the
Render tab's Denoise toggle (``scene.rt_denoise``) is on, so the picture is denoised at
16, 32, 64 ... samples and once it settles.

Run:
    python Examples/Features/example_denoise.py
    python Examples/Features/example_denoise.py --render out.jpg [--quick]

Startup: about 4 s.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from example_lamps import build_scene  # noqa: E402


def render(path, quick=False):
    """Side by side at 16 samples: as traced (left) and denoised (right); 1600 x 450
    (800 x 225 with ``quick``)."""
    from PIL import Image
    res = (400, 225) if quick else (800, 450)
    scene = build_scene(headless=True, res=res)
    noisy = scene.render_image(samples=16, bounces=6, seed=3)
    clean = scene.render_image(samples=16, bounces=6, seed=3, denoise=True)
    both = np.concatenate([noisy, clean], axis=1)
    Image.fromarray((np.clip(both, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)).save(path, quality=92)
    return path


if __name__ == "__main__":
    if "--render" in sys.argv:
        out = sys.argv[sys.argv.index("--render") + 1]
        print("wrote", render(out, quick="--quick" in sys.argv))
    else:
        scene = build_scene()
        scene.rt_denoise = True
        scene.start()
