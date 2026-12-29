"""Draws the long logo, "Fluidform" (``Docs/brand/wordmark-*.png``), in the icon's colours.

    python Docs/brand/make_wordmark.py

Writes a dark and a light version, each on its background and transparent. Each letter is
bars and arcs of one stroke width, its corners rounded through its distance field.
``fluidform/assets/Icon/wordmark.png`` is the letters alone, as coverage; the controls panel
and the loading screen colour it (``style.WORDMARK``, the same colours as here).
"""
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, gaussian_filter

from make_icon import OUT as ICONS, THEMES, cover, rgb

OUT = Path(__file__).resolve().parent
PX = 1 / 360                    # drawn at this size (a small letter is 1 high), saved at half of it
W, R = 0.23, 0.115              # the stroke's width and half of it
ASC, OVER, GAP = 1.52, 0.012, 0.2       # the tall letters' height, how far curves overshoot, the usual space
PAD = 0.3
EDGE = 0.5                      # the empty border a letter is drawn with, more than any rounding reaches
# the colours between the icon's orange and blue: brighter than a straight blend, which goes grey
MIDDLE = {"dark": ("F6BE8C", "A9C6E8"), "light": ("F0A066", "6CA6EA")}


def distance(inside):
    return (distance_transform_edt(~inside) - distance_transform_edt(inside)) * PX


class Letter:
    """Fills a letter's strokes in, ``x`` from its left edge and ``y`` from the baseline."""

    def __init__(self):
        self.x, self.y = np.meshgrid(np.arange(-EDGE, 2.4, PX), np.arange(ASC + EDGE, -EDGE, -PX))
        self.inside = np.zeros(self.x.shape, bool)

    def bar(self, x0, y0, x1, y1):
        self.inside |= (self.x >= x0) & (self.x <= x1) & (self.y >= y0) & (self.y <= y1)

    def arc(self, cx, cy, r, start=0, end=360):
        """Part of a ring whose centre line has radius ``r``, anticlockwise from ``start`` degrees."""
        dx, dy = self.x - cx, self.y - cy
        self.inside |= (abs(np.hypot(dx, dy) - r) <= R) & ((np.degrees(np.arctan2(dy, dx)) - start) % 360 <= end - start)

    def foot(self, x, top):
        """A stem from ``top`` that curves off to the right at the baseline."""
        q = 0.235
        self.bar(x, R + q, x + W, top)
        self.arc(x + R + q, R + q, q, 180, 270)
        self.bar(x + R + q, 0, x + R + q + 0.05, W)

    def fill(self, x0, y0, x1, y1):
        """Smooths the dent where a curve meets a stem, inside this box."""
        full = distance(distance(self.inside) > 0.4) > 0.4
        self.inside |= full & (self.x >= x0) & (self.x <= x1) & (self.y >= y0) & (self.y <= y1)

    def distance(self):
        d = -(distance(distance(self.inside) > 0.05) - 0.05)       # rounds the inside corners
        d = distance(distance(d < 0) < -0.045) - 0.045             # and the outside ones
        return gaussian_filter(d, 0.01 / PX)


def letters():
    """Each letter with its width and the space after it."""
    bowl = 0.5 - R + OVER                   # the round letters' centre line
    arch = bowl * 0.93

    a = Letter()                            # F
    a.bar(0, 0, W, ASC), a.bar(0, ASC - W, 0.86, ASC), a.bar(0, 1 - W, 0.74, 1)
    yield a, 0.86, GAP * 0.8
    a = Letter()                            # l
    a.foot(0, ASC)
    yield a, 2 * R + 0.285, GAP * 0.62
    a = Letter()                            # u
    cy = R - OVER + arch
    a.bar(0, cy, W, 1), a.arc(R + arch, cy, arch, 180, 360), a.bar(2 * arch, 0, 2 * arch + W, 1)
    a.fill(R + arch, -OVER, 2 * arch + W, 0.1)
    yield a, 2 * arch + W, GAP
    a = Letter()                            # i
    a.bar(0, 0, W, 1)
    a.inside |= np.hypot(a.x - R, a.y - ASC + 0.14) < 0.15
    yield a, W, GAP * 0.85
    a = Letter()                            # d
    a.arc(R + bowl, 0.5, bowl), a.bar(2 * bowl, 0, 2 * bowl + W, ASC)
    a.fill(R + bowl, -OVER, 2 * bowl + W, 0.1)
    yield a, 2 * bowl + W, GAP * 0.62
    a = Letter()                            # f, its bar level with the F's
    q, stem = 0.27, 0.17
    cy = ASC - R - q
    a.bar(stem, 0, stem + W, cy), a.arc(stem + R + q, cy, q, 90, 180)
    a.bar(stem + R + q, ASC - W, stem + R + q + 0.12, ASC), a.bar(0, 1 - W, stem + R + 0.4, 1)
    yield a, stem + R + 0.4, GAP * 0.28
    a = Letter()                            # o
    a.arc(R + bowl, 0.5, bowl)
    yield a, 2 * bowl + W, GAP * 0.95
    a = Letter()                            # r
    a.bar(0, 0, W, 1), a.arc(R + 0.36, 1 - R - 0.36 + OVER, 0.36, 78, 180)
    a.fill(0, 0.9, R + 0.36, 1 + OVER)
    yield a, R + 0.45, GAP * 0.75
    a = Letter()                            # m
    h = arch * 0.86
    cy = 1 - R - h + OVER
    a.bar(0, 0, W, 1), a.arc(R + h, cy, h, 0, 180), a.bar(2 * h, 0, 2 * h + W, cy)
    a.arc(R + 3 * h, cy, h, 0, 180), a.foot(4 * h, cy)
    a.fill(0, 0.9, R + h, 1 + OVER)
    yield a, 4 * h + R + 0.285, 0


def word():
    """The word's distance, and how far along it each column is (0 to 1)."""
    drawn, x = [], 0.0
    for letter, width, space in letters():
        drawn.append((letter.distance(), x))
        x += width + space
    d = np.full((round((ASC + 2 * PAD) / PX), round((x + 2 * PAD) / PX)), 9.0)
    # a letter's border is wider than the word's, so its outer rows and columns are left out
    cut = round((EDGE - PAD) / PX)
    for part, at in drawn:
        part, left = part[cut:cut + d.shape[0], cut:], round(at / PX)
        there = d[:part.shape[0], left:left + part.shape[1]]
        np.minimum(there, part[:, :there.shape[1]], out=there)
    return d, np.clip((np.arange(d.shape[1]) * PX - PAD) / x, 0, 1)


def ramp(codes, t):
    """The colour at each ``t``, blended smoothly through ``codes``."""
    at = np.linspace(0, 1, 1025)
    stops = np.array([rgb(c) for c in codes])
    return np.stack([np.interp(t, at, gaussian_filter(np.interp(at, np.linspace(0, 1, len(codes)), c), 72, mode="nearest"))
                     for c in stops.T], axis=-1)


if __name__ == "__main__":
    d, along = word()
    covered = cover(d, PX)
    alone = Image.fromarray((covered[..., 0] * 255 + 0.5).astype(np.uint8))
    alone = alone.crop(alone.getbbox())
    alone.resize((round(alone.width / 4), round(alone.height / 4)), Image.LANCZOS).save(ICONS / "wordmark.png", optimize=True)
    for theme, (background, _, left, right, *_) in THEMES.items():
        ink = np.broadcast_to(ramp((left, *MIDDLE[theme], right), along), (*d.shape, 3))
        for name, image in (("", rgb(background) * (1 - covered) + ink * covered),
                            ("-transparent", np.dstack([ink, covered]))):
            im = Image.fromarray((image * 255 + 0.5).astype(np.uint8))
            im = im.resize((im.width // 2, im.height // 2), Image.LANCZOS)
            im.save(OUT / f"wordmark-{theme}{name}.png", optimize=True)
