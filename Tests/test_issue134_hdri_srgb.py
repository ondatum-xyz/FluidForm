#!/usr/bin/env python3
"""
test_issue134_hdri_srgb.py — load_hdri decodes LDR images from sRGB.

Regression (issue #134): load_hdri divided 8-bit images by 255 but did not
decode them from sRGB, and the renderer treats hdri_pixels as linear light
and gamma-encodes the final image itself — so an LDR environment map was
encoded twice (washed-out, too-bright sky and IBL). 16-bit PNGs weren't
normalised at all (values up to 65535).

  H1  8-bit PNG: 0 / sRGB 188 / 255 load as 0 / ~0.503 / 1 (linear)
  H2  16-bit PNG: normalised by 65535, then decoded (sRGB 0.737 -> ~0.503)
  H3  float TIFF: values kept as is, including > 1 (no normalise, no decode)

Usage:
    python Tests/test_issue134_hdri_srgb.py
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import taichi as ti

ti.init(arch=ti.cpu, offline_cache=False)

import numpy as np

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


_scene = None


def _load(img, suffix):
    """Write `img` to a temp file, load_hdri it, return hdri_pixels (W, H, 3)."""
    import imageio.v2 as imageio
    global _scene
    if _scene is None:
        _scene = Scene(name="hdri_srgb", res=(32, 32), objects=[],
                       headless=True, show_controls=False)
    fd, path = tempfile.mkstemp(suffix=suffix)
    os.close(fd)
    try:
        imageio.imwrite(path, img)
        _scene.load_hdri(path)
    finally:
        os.remove(path)
    return _scene.hdri_pixels.to_numpy()


def _stripes(dtype, values):
    """(H, W, 3) image of vertical stripes, one per value, 1024 x 512."""
    img = np.zeros((512, 1024, 3), dtype=dtype)
    w = 1024 // len(values)
    for i, v in enumerate(values):
        img[:, i * w:(i + 1) * w] = v
    return img


def _stripe_means(px, n):
    """Mean of each stripe's interior in hdri_pixels [x, y, c] layout."""
    w = px.shape[0] // n
    return [float(px[i * w + 8:(i + 1) * w - 8].mean()) for i in range(n)]


def test_8bit():
    print("\n[H1 8-bit PNG]")
    m = _stripe_means(_load(_stripes(np.uint8, [0, 188, 255]), ".png"), 3)
    _assert(abs(m[0]) < 1e-6, "0 stays 0", m)
    _assert(abs(m[1] - 0.5029) < 2e-3, "sRGB 188 -> linear ~0.503 (was 0.737)", m)
    _assert(abs(m[2] - 1.0) < 1e-5, "255 -> 1", m)


def test_16bit():
    print("\n[H2 16-bit PNG]")
    gray = _stripes(np.uint16, [0, 48316, 65535])[..., 0]   # 16-bit grayscale
    m = _stripe_means(_load(gray, ".png"), 3)
    _assert(abs(m[0]) < 1e-6, "0 stays 0", m)
    _assert(abs(m[1] - 0.5029) < 2e-3, "48316/65535 -> linear ~0.503", m)
    _assert(abs(m[2] - 1.0) < 1e-5, "65535 -> 1 (was 65535)", m)


def test_float():
    print("\n[H3 float TIFF]")
    m = _stripe_means(_load(_stripes(np.float32, [0.25, 2.5]), ".tiff"), 2)
    _assert(abs(m[0] - 0.25) < 1e-5, "0.25 kept linear (not decoded)", m)
    _assert(abs(m[1] - 2.5) < 1e-5, "2.5 kept (HDR range not clipped)", m)


if __name__ == "__main__":
    test_8bit()
    test_16bit()
    test_float()
    print()
    if _failures:
        print(f"{len(_failures)} FAILED")
        sys.exit(1)
    print("all passed")
