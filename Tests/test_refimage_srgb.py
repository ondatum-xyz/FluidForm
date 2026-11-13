#!/usr/bin/env python3
"""
test_refimage_srgb.py — RefImage decodes its image from sRGB to linear.

Regression: RefImage used the PNG's sRGB bytes directly as a linear albedo,
and the renderer then tonemapped and gamma-encoded them like any material
colour, so the picture was encoded twice: black rendered mid-grey and
saturated colours washed out (worst in Ray Trace mode).

  T1  stored texture RGB follows the sRGB curve (0, 0.5 and 1 checked)
  T2  alpha is stored unchanged
  T3  rendered (WGSL path tracer) dark-grey half of a grey/white image stays dark

Usage:
    python Tests/test_refimage_srgb.py
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import taichi as ti

ti.init(arch=ti.cpu, offline_cache=False)

import numpy as np
from PIL import Image

from fluidform.references import RefImage
from fluidform.scene_renderer import Scene

PASS = "\033[32mPASS\033[0m"
FAIL = "\033[31mFAIL\033[0m"
_failures: list[str] = []


def _assert(cond, name, detail=""):
    if cond:
        print(f"  {PASS}  {name}")
    else:
        print(f"  {FAIL}  {name}  {detail}")
        _failures.append(name)


def _png(rgba_rows):
    """Write a uint8 RGBA array to a temp PNG and return its path."""
    fd, path = tempfile.mkstemp(suffix=".png")
    os.close(fd)
    Image.fromarray(np.asarray(rgba_rows, dtype=np.uint8), "RGBA").save(path)
    return path


def test_texture_decode():
    print("\n[T1/T2 texture decode]")
    # One row: black, sRGB mid-grey (188 ~ linear 0.5), white, half-alpha red.
    path = _png([[[0, 0, 0, 255], [188, 188, 188, 255],
                  [255, 255, 255, 255], [255, 0, 0, 128]]])
    try:
        tex = RefImage(path).texture.to_numpy()
    finally:
        os.remove(path)
    _assert(np.allclose(tex[0, 0, :3], 0.0, atol=1e-6), "black stays 0", tex[0, 0])
    _assert(np.allclose(tex[0, 1, :3], 0.5029, atol=2e-3), "sRGB 188 -> linear ~0.5", tex[0, 1])
    _assert(np.allclose(tex[0, 2, :3], 1.0, atol=1e-6), "white stays 1", tex[0, 2])
    _assert(abs(tex[0, 3, 3] - 128 / 255) < 1e-6, "alpha unchanged", tex[0, 3])


def test_rendered_dark_grey_stays_dark():
    print("\n[T3 rendered dark-grey/white image]")
    img = np.zeros((32, 64, 4), dtype=np.uint8)
    img[..., 3] = 255
    img[:, :32, :3] = 60                        # left half dark grey (sRGB 60)
    img[:, 32:, :3] = 255                       # right half white
    path = _png(img)
    try:
        ref = RefImage(path, width=40.0)
        scene = Scene(name="refimage_srgb", res=(96, 64), objects=[ref],
                      headless=True, show_controls=False)
    finally:
        os.remove(path)
    if not _wgpu():
        print("  [SKIP] wgpu unavailable")
        return
    px = scene.render_image(samples=16, seed=0, backend="wgsl",
                            camera=((0.0, 0.0, 30.0), (0.0, 0.0, 0.0)))   # (H, W, 3), display-encoded
    dark = float(px[28:36, 30:38].mean())       # left of centre
    white = float(px[28:36, 58:66].mean())      # right of centre
    # Measured: dark/white = 0.346/0.955 with the decode. Without it sRGB 60
    # would be used as a linear albedo of 0.235, which is what an image of
    # sRGB 134 decodes to: that renders 0.776, so the bound below separates them.
    _assert(white > 0.6, "white half renders bright", f"white={white:.3f}")
    _assert(dark < 0.55 * white, "dark-grey half stays dark",
            f"dark={dark:.3f}, white={white:.3f}")


def _wgpu():
    try:
        from fluidform.ir import wgsl_run
        return wgsl_run.available()
    except Exception:
        return False


if __name__ == "__main__":
    test_texture_decode()
    test_rendered_dark_grey_stays_dark()
    print()
    if _failures:
        print(f"{len(_failures)} FAILED")
        sys.exit(1)
    print("all passed")
