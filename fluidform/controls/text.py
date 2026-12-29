"""Text for the controls panel: fonts, measurement, and a string atlas.

Whole strings (not glyphs) are rasterised by Pillow/FreeType into one
8-bit coverage atlas, so the panel gets FreeType's hinting, kerning and
anti-aliasing for free and the GPU only blits rectangles. A string is
rendered once and reused until it drops out of use; a changing readout
(FPS, a dragged slider value) costs one small Pillow draw per new value.
"""

import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .style import FONT_DIR, MARK_FILE, TEXT_STYLES, WORDMARK_FILE

MARK_H, WORDMARK_H = 14, 15  # px at ui scale 1.0
_SANS = "IBMPlexSans[wdth,wght].ttf"
_MONO = {400: "IBMPlexMono-Regular.ttf", 500: "IBMPlexMono-Medium.ttf"}


def _fallback_font(size):
    """Pillow >= 10.1 ships a scalable default; older Pillow a bitmap one."""
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


class Fonts:
    """FreeType faces for each named style at one ui scale."""

    def __init__(self, scale: float = 1.0):
        self.scale = scale
        self._faces = {}
        self._widths = {}
        for name, (family, weight, size) in TEXT_STYLES.items():
            self._faces[name] = self._load(family, weight, size * scale)
        # Line metrics per style: (ascent, descent, height)
        self.metrics = {}
        for name, f in self._faces.items():
            try:
                a, d = f.getmetrics()
            except AttributeError:
                a, d = int(f.size * 0.8), int(f.size * 0.25)
            self.metrics[name] = (a, d, a + d)

    @staticmethod
    def _load(family, weight, size):
        try:
            if family == "mono":
                path = os.path.join(FONT_DIR, _MONO.get(weight, _MONO[400]))
                return ImageFont.truetype(path, size)
            f = ImageFont.truetype(os.path.join(FONT_DIR, _SANS), size)
            try:
                # Axes are (Weight, Width) in this file; keep normal width.
                f.set_variation_by_axes([weight, 100])
            except Exception:
                pass
            return f
        except OSError:
            return _fallback_font(size)

    def face(self, style):
        return self._faces[style]

    def height(self, style):
        return self.metrics[style][2]

    def width(self, text, style):
        if not text:
            return 0.0
        # Pillow's getlength is the panel's hottest call (wrap and fit measure every
        # candidate string every frame); the width of a string in a face never changes.
        key = (style, text)
        w = self._widths.get(key)
        if w is None:
            if len(self._widths) > 8192:
                self._widths.clear()
            w = self._widths[key] = float(self._faces[style].getlength(text))
        return w

    def fit(self, text, style, max_w):
        """Truncate ``text`` with an ellipsis so it fits ``max_w`` pixels."""
        if self.width(text, style) <= max_w:
            return text
        lo, hi = 0, len(text)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if self.width(text[:mid] + "…", style) <= max_w:
                lo = mid
            else:
                hi = mid - 1
        return text[:lo].rstrip() + "…"

    def wrap(self, text, style, max_w):
        """Greedy word wrap into lines no wider than ``max_w`` pixels."""
        lines = []
        for para in text.split("\n"):
            words = para.split(" ")
            line = ""
            for w in words:
                cand = w if not line else line + " " + w
                if not line or self.width(cand, style) <= max_w:
                    line = cand
                else:
                    lines.append(line)
                    line = w
            lines.append(line)
        return lines


_images = {}


def mark_bitmap(scale):
    """The Ff mark's coverage at a ui scale, as an (h, w) uint8 array (drawn by Docs/brand/make_icon.py)."""
    return _bitmap(MARK_FILE, MARK_H * scale)


def wordmark_bitmap(scale):
    """The long logo's, likewise (Docs/brand/make_wordmark.py)."""
    return _bitmap(WORDMARK_FILE, WORDMARK_H * scale)


def _bitmap(path, height):
    if path not in _images:
        with Image.open(path) as im:
            _images[path] = im.convert("L")
    im, h = _images[path], int(round(height))
    return np.asarray(im.resize((int(round(h * im.width / im.height)), h), Image.LANCZOS), dtype=np.uint8)


class TextAtlas:
    """Shelf-packed 8-bit coverage atlas of rendered strings.

    ``entry(text, style)`` returns ``(u, v, w, h)`` in atlas pixels (v down).
    ``dirty`` is set whenever pixels changed and the GPU copy needs a re-upload.
    """

    PAD = 1

    def __init__(self, fonts: Fonts, size=(1024, 1024)):
        self.fonts = fonts
        self.w, self.h = size
        self.pixels = np.zeros((self.h, self.w), dtype=np.uint8)
        self._entries = {}
        self._used = {}  # owner -> keys drawn in that owner's latest frame
        self._reset_shelves()
        self.dirty = True
        self.generation = 0  # bumps on compaction: earlier (u, v) are stale

    def _reset_shelves(self):
        self._shelf_y = 0
        self._shelf_h = 0
        self._cursor_x = 0

    def begin_frame(self, owner="panel"):
        self._owner = owner
        self._used[owner] = set()

    def _alloc(self, w, h):
        if self._cursor_x + w > self.w:
            self._shelf_y += self._shelf_h + self.PAD
            self._shelf_h = 0
            self._cursor_x = 0
        if self._shelf_y + h > self.h or w > self.w:
            return None
        u, v = self._cursor_x, self._shelf_y
        self._cursor_x += w + self.PAD
        self._shelf_h = max(self._shelf_h, h)
        return u, v

    def _render(self, text, style):
        if style == "wordmark":                      # the logo: a picture kept with the strings
            return wordmark_bitmap(self.fonts.scale)
        face = self.fonts.face(style)
        a, d, lh = self.fonts.metrics[style]
        w = int(np.ceil(self.fonts.width(text, style))) + 2
        img = Image.new("L", (max(w, 1), lh), 0)
        ImageDraw.Draw(img).text((1, 0), text, font=face, fill=255)
        return np.asarray(img, dtype=np.uint8)

    def lookup(self, key):
        """(u, v, w, h) for an already-rendered key, or None."""
        return self._entries.get(key)

    def entry(self, text, style):
        key = (text, style)
        self._used.setdefault(getattr(self, "_owner", "panel"), set()).add(key)
        e = self._entries.get(key)
        if e is not None:
            return e
        bitmap = self._render(text, style)
        h, w = bitmap.shape
        slot = self._alloc(w, h)
        if slot is None:
            self._compact()
            slot = self._alloc(w, h)
            if slot is None:  # a single string larger than the atlas
                return (0, 0, 0, 0)
        u, v = slot
        self.pixels[v:v + h, u:u + w] = bitmap
        e = self._entries[key] = (u, v, w, h)
        self.dirty = True
        return e

    def _compact(self):
        """Atlas full: drop strings no owner drew last and repack the rest.

        Bumps ``generation``: any owner holding primitives built before the
        compaction must rebuild them (their atlas coordinates moved).
        """
        used = set().union(*self._used.values()) if self._used else set()
        keep = [k for k in self._entries if k in used]
        self._entries.clear()
        self.pixels[:] = 0
        self._reset_shelves()
        self.dirty = True
        self.generation += 1
        for text, style in keep:
            bitmap = self._render(text, style)
            h, w = bitmap.shape
            slot = self._alloc(w, h)
            if slot is None:
                continue
            u, v = slot
            self.pixels[v:v + h, u:u + w] = bitmap
            self._entries[(text, style)] = (u, v, w, h)
