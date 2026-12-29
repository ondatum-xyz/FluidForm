"""Draws FluidForm's icon (``fluidform/assets/Icon``): "Ff", two letters merged along one
centre bar and rounded through their distance field, with the field's contours around them.

    python Docs/brand/make_icon.py

Writes a dark and a light version, each twice: ``fluidform-*.png`` fills the canvas (Windows
and Linux), ``fluidform-macos-*.png`` has the margin Dock icons have. ``mark.png`` is the
letters alone, as coverage; the controls panel and the loading screen colour it.
"""
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, gaussian_filter

OUT = Path(__file__).resolve().parents[2] / "fluidform" / "assets" / "Icon"
N = 1024                        # drawn at this size, saved at half of it
STROKE, TOP = 0.165, 0.42       # the letters' stroke width and half height (the tile's is 1)

# background top and bottom, the letters' left and right colours, contour colour and opacities
THEMES = {
    "dark": ("18222E", "0B1017", "FF9A3C", "45B4FF", "45B4FF", (0.45, 0.25, 0.12)),
    "light": ("FBFAF7", "ECEAE4", "F27F1B", "1583D8", "1583D8", (0.55, 0.32, 0.16)),
}


def rgb(code):
    return np.array([int(code[i:i + 2], 16) / 255 for i in (0, 2, 4)])


def bar(x, y, x0, y0, x1, y1, r=STROKE / 2):
    """Distance to a rectangle with corner radius ``r``; round-ended by default."""
    qx, qy = (abs(v - (a + b) / 2) - (b - a) / 2 + r for v, a, b in ((x, x0, x1), (y, y0, y1)))
    return np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - r


def letters(x, y):
    """The sharp letters: the F, the f's stem and hook, and the bar through both."""
    w, r = STROKE, STROKE / 2
    stem, bend = 0.225, 0.17                                    # the f's stem, its hook's radius
    cx, cy = stem + bend, TOP - r - bend
    hook = np.where((x <= cx) & (y >= cy), abs(np.hypot(x - cx, y - cy) - bend) - r, 9)
    return np.minimum.reduce([
        bar(x, y, -0.60, -TOP, -0.60 + w, TOP, 0.03), bar(x, y, -0.60, TOP - w, -0.30, TOP, 0.03),
        bar(x, y, -0.60, TOP - w, -0.04, TOP), bar(x, y, -0.60, -0.10, 0.50, -0.10 + w),
        bar(x, y, stem - r, -TOP, stem + r, cy + 0.01, 0.03), hook, bar(x, y, cx - 0.09, TOP - w, 0.59, TOP)])


def cover(d, px):
    """How much of a pixel the shape covers, from its distance."""
    return np.clip(0.5 - d / px, 0, 1)[..., None]


def shape(half):
    """The rounded letters: pixel size, coordinates, their distance, and that of the contours."""
    px = 2 / N / half
    a = ((np.arange(N) + 0.5) / N * 2 - 1) / half
    x, y = np.meshgrid(a, -a)

    def distance(inside):
        return (distance_transform_edt(~inside) - distance_transform_edt(inside)) * px

    def close(d, r):            # out by r and back: rounds the inside corners
        return -(distance(distance(d < 0) > r) - r)

    d = close(letters(x, y), 0.085)
    d = -close(-d, 0.078)       # and the outside ones
    d = gaussian_filter(distance(d < 0), 0.026 / px)
    return px, x, y, d, gaussian_filter(np.maximum(distance(close(d, 0.16) < 0), 0), 0.014 / px)


def draw(theme, half):
    """The icon as an RGBA image; ``half`` is the tile's half width (1 fills the canvas)."""
    top, bottom, left, right, line, opacity = THEMES[theme]
    px, x, y, d, around = shape(half)

    c = rgb(top) + (rgb(bottom) - rgb(top)) * np.clip((1 - y) / 2, 0, 1)[..., None]
    for i, alpha in enumerate(opacity):
        m = cover(abs(around - 0.09 * (i + 1)) - 0.0095, px) * alpha
        c = c * (1 - m) + rgb(line) * m
    t = np.clip((x + 0.6 * y) / 1.25 + 0.5, 0, 1)[..., None]
    m = cover(d, px)
    c = c * (1 - m) + (rgb(left) + (rgb(right) - rgb(left)) * t * t * (3 - 2 * t)) * m
    tile = (abs(x) ** 5 + abs(y) ** 5) ** 0.2 - 1
    rgba = np.dstack([np.clip(c, 0, 1), cover(tile, px)[..., 0]])
    return Image.fromarray((rgba * 255 + 0.5).astype(np.uint8)).resize((N // 2, N // 2), Image.LANCZOS)


def mark():
    """The letters' coverage, cropped to them, as a greyscale image."""
    px, _, _, d, _ = shape(1.0)
    im = Image.fromarray((cover(d, px)[..., 0] * 255 + 0.5).astype(np.uint8))
    im = im.crop(im.getbbox())
    return im.resize((round(im.width / 4), round(im.height / 4)), Image.LANCZOS)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    mark().save(OUT / "mark.png", optimize=True)
    for theme in THEMES:
        draw(theme, 0.98).save(OUT / f"fluidform-{theme}.png", optimize=True)
        draw(theme, 0.805).save(OUT / f"fluidform-macos-{theme}.png", optimize=True)
