"""Draw lists for the controls panel: primitive records and band binning.

The panel and the selection HUD record their shapes into a :class:`DrawList`:
SDF shapes (rounded rects, capsules, colour ramps) plus text rectangles sampled
from ``TextAtlas``, one float32 row of ``NF`` columns each. :func:`bin_bands`
bins them into horizontal bands so each pixel only visits the few primitives
overlapping its band. ``wgpu_overlay.WgpuOverlay`` rasterises them into the
window's premultiplied RGBA8 panel layer, re-rastering only when they change.
"""

import numpy as np

# Primitive record layout (float32 columns)
NF = 20
K_RECT, K_TEXT, K_LINE, K_SV, K_HUE, K_RAMP = 0, 1, 2, 3, 4, 5
# columns
_KIND, _X0, _Y0, _X1, _Y1, _RAD, _R, _G, _B, _A = range(10)
_CX0, _CY0, _CX1, _CY1, _P0, _P1, _P2, _P3, _SOFT, _STROKE = range(10, 20)

BAND_H = 16
TEXT_GAMMA = 0.8  # <1 thickens light-on-dark text blended in display space

_BIG = 1.0e6


class DrawList:
    """Accumulates primitives in screen pixels (origin top-left, y down)."""

    def __init__(self):
        self.rows = []
        self._text_rows = []  # (row index, atlas key) resolved at finalize
        self._clip = [(-_BIG, -_BIG, _BIG, _BIG)]

    # --- clipping -------------------------------------------------------
    @property
    def clip(self):
        return self._clip[-1]

    def push_clip(self, x0, y0, x1, y1):
        c = self._clip[-1]
        self._clip.append((max(c[0], x0), max(c[1], y0), min(c[2], x1), min(c[3], y1)))

    def pop_clip(self):
        self._clip.pop()

    # --- primitives -----------------------------------------------------
    def _row(self, kind, x0, y0, x1, y1, color, radius=0.0, p=(0.0, 0.0, 0.0, 0.0), soft=0.0, stroke=0.0):
        c = self._clip[-1]
        r, g, b = color[0], color[1], color[2]
        a = color[3] if len(color) > 3 else 1.0
        if a <= 0.0:
            return None
        self.rows.append((kind, x0, y0, x1, y1, radius, r, g, b, a,
                          c[0], c[1], c[2], c[3], p[0], p[1], p[2], p[3], soft, stroke))
        return len(self.rows) - 1

    def rect(self, x0, y0, x1, y1, color, radius=0.0, soft=0.0, stroke=0.0):
        if x1 <= x0 or y1 <= y0:
            return None
        return self._row(K_RECT, x0, y0, x1, y1, color, radius, soft=soft, stroke=stroke)

    def circle(self, cx, cy, r, color, stroke=0.0):
        return self.rect(cx - r, cy - r, cx + r, cy + r, color, radius=r, stroke=stroke)

    def line(self, xa, ya, xb, yb, width, color):
        pad = width * 0.5 + 1.0
        return self._row(K_LINE, min(xa, xb) - pad, min(ya, yb) - pad, max(xa, xb) + pad, max(ya, yb) + pad,
                         color, p=(xa, ya, xb, yb), stroke=width)

    def text(self, atlas, x, y, text, style, color):
        """Draw ``text`` with its top-left at (x, y); returns its width in px."""
        if not text:
            return 0
        u, v, w, h = atlas.entry(text, style)
        if w == 0:
            return 0
        x, y = int(round(x)), int(round(y))
        i = self._row(K_TEXT, x, y, x + w, y + h, color, p=(u, v, 0.0, 0.0))
        if i is not None:
            self._text_rows.append((i, (text, style)))
        return w

    def sv_square(self, x0, y0, x1, y1, hue, radius=0.0):
        return self._row(K_SV, x0, y0, x1, y1, (1, 1, 1, 1), radius, p=(hue, 0.0, 0.0, 0.0))

    def hue_bar(self, x0, y0, x1, y1, radius=0.0):
        return self._row(K_HUE, x0, y0, x1, y1, (1, 1, 1, 1), radius)

    def ramp(self, x0, y0, x1, y1, color_a, color_b, radius=0.0):
        """A rect shaded left to right from ``color_a`` (rgb or rgba; its
        alpha is the whole rect's) to ``color_b`` (rgb)."""
        if x1 <= x0 or y1 <= y0:
            return None
        return self._row(K_RAMP, x0, y0, x1, y1, color_a, radius, p=(color_b[0], color_b[1], color_b[2], 0.0))

    def patch(self, i, **kw):
        """Edit a primitive after the fact (e.g. a card sized by its body)."""
        if i is None:
            return
        row = list(self.rows[i])
        cols = {"x0": _X0, "y0": _Y0, "x1": _X1, "y1": _Y1}
        for k, v in kw.items():
            row[cols[k]] = v
        self.rows[i] = tuple(row)

    # --- output ---------------------------------------------------------
    def finalize(self, atlas):
        """Return (prims float32 (n, NF), bbox (x0, y0, x1, y1) or None)."""
        if not self.rows:
            return np.zeros((0, NF), np.float32), None
        arr = np.asarray(self.rows, dtype=np.float32)
        # Re-resolve text coordinates: the atlas may have compacted mid-frame.
        for i, key in self._text_rows:
            e = atlas.lookup(key)
            if e is None:
                e = atlas.entry(*key)
            arr[i, _P0], arr[i, _P1] = e[0], e[1]
        pad = arr[:, _SOFT] + 1.0
        x0 = np.maximum(arr[:, _X0] - pad, arr[:, _CX0])
        y0 = np.maximum(arr[:, _Y0] - pad, arr[:, _CY0])
        x1 = np.minimum(arr[:, _X1] + pad, arr[:, _CX1])
        y1 = np.minimum(arr[:, _Y1] + pad, arr[:, _CY1])
        keep = (x1 > x0) & (y1 > y0)
        if not keep.any():
            return np.zeros((0, NF), np.float32), None
        arr = arr[keep]
        bbox = (float(x0[keep].min()), float(y0[keep].min()), float(x1[keep].max()), float(y1[keep].max()))
        return arr, bbox


def bin_bands(prims, n_bands, band_h=BAND_H):
    """CSR band lists: band_start (n_bands + 1,), band_items (painter order)."""
    n = len(prims)
    if n == 0:
        return np.zeros(n_bands + 1, np.int32), np.zeros(1, np.int32)
    pad = prims[:, _SOFT] + 1.0
    y0 = np.maximum(prims[:, _Y0] - pad, prims[:, _CY0])
    y1 = np.minimum(prims[:, _Y1] + pad, prims[:, _CY1])
    b0 = np.clip(np.floor(y0 / band_h), 0, n_bands - 1).astype(np.int64)
    b1 = np.clip(np.floor(y1 / band_h), 0, n_bands - 1).astype(np.int64)
    reps = np.maximum(b1 - b0 + 1, 0)
    total = int(reps.sum())
    prim_ids = np.repeat(np.arange(n, dtype=np.int64), reps)
    starts = np.repeat(np.cumsum(reps) - reps, reps)
    band_ids = np.repeat(b0, reps) + (np.arange(total) - starts)
    order = np.lexsort((prim_ids, band_ids))
    items = prim_ids[order].astype(np.int32)
    band_start = np.searchsorted(band_ids[order], np.arange(n_bands + 1)).astype(np.int32)
    if total == 0:
        items = np.zeros(1, np.int32)
    return band_start, items
