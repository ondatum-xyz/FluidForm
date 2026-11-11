"""GPU drawing for the controls panel: draw lists, raster, and present.

The panel is drawn into its own premultiplied RGBA8 ``layer`` field, and
only when its content changes. Each frame, ``present`` blends that layer
over the display buffer *inside* the f32 -> RGBA8 conversion that
``canvas.set_image`` already runs (Taichi's ``copy_image_f32_to_rgba8``),
so an idle panel adds a bounds test and one texel read per frame rather
than a pass of its own, and never touches the accumulation buffers.

Primitives are SDF shapes (rounded rects, capsules, colour ramps)
plus text rectangles sampled from ``TextAtlas``. They are binned into
horizontal bands on the CPU so each pixel only visits the few primitives
overlapping its band.
"""

import numpy as np
import taichi as ti

# Primitive record layout (float32 columns)
NF = 20
K_RECT, K_TEXT, K_LINE, K_SV, K_HUE, K_RAMP = 0, 1, 2, 3, 4, 5
# columns
_KIND, _X0, _Y0, _X1, _Y1, _RAD, _R, _G, _B, _A = range(10)
_CX0, _CY0, _CX1, _CY1, _P0, _P1, _P2, _P3, _SOFT, _STROKE = range(10, 20)

BAND_H = 16
TEXT_GAMMA = 0.8  # <1 thickens light-on-dark text blended in display space

_BIG = 1.0e6


@ti.kernel
def _copy_region(layer: ti.template(), out: ti.types.ndarray(dtype=ti.u32, ndim=2), x0: ti.i32, j0: ti.i32):
    for a, b in ti.ndrange(out.shape[0], out.shape[1]):
        out[a, b] = layer[x0 + a, j0 + b]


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


@ti.func
def _hsv2rgb(h, s, v):
    k = ti.Vector([0.0, 4.0, 2.0])
    rgb = ti.Vector([0.0, 0.0, 0.0])
    for c in ti.static(range(3)):
        x = (h * 6.0 + k[c]) % 6.0
        rgb[c] = ti.min(ti.max(ti.abs(x - 3.0) - 1.0, 0.0), 1.0)
    return v * (1.0 + s * (rgb - 1.0))


@ti.func
def _round_box(px, py, x0, y0, x1, y1, rad):
    hx = (x1 - x0) * 0.5
    hy = (y1 - y0) * 0.5
    r = ti.min(rad, ti.min(hx, hy))
    qx = ti.abs(px - (x0 + hx)) - hx + r
    qy = ti.abs(py - (y0 + hy)) - hy + r
    outside = ti.sqrt(ti.max(qx, 0.0) ** 2 + ti.max(qy, 0.0) ** 2)
    return outside + ti.min(ti.max(qx, qy), 0.0) - r


@ti.kernel
def _raster(layer: ti.template(), atlas: ti.template(),
            prims: ti.types.ndarray(dtype=ti.f32, ndim=2),
            band_start: ti.types.ndarray(dtype=ti.i32, ndim=1),
            band_items: ti.types.ndarray(dtype=ti.i32, ndim=1),
            x0: ti.i32, y0: ti.i32, w: ti.i32, h: ti.i32, band_h: ti.i32, text_gamma: ti.f32):
    H = layer.shape[1]
    for a, b in ti.ndrange(w, h):
        X = x0 + a
        Y = y0 + b
        px = X + 0.5
        py = Y + 0.5
        band = Y // band_h
        acc = ti.Vector([0.0, 0.0, 0.0, 0.0])
        for k in range(band_start[band], band_start[band + 1]):
            q = band_items[k]
            if px < prims[q, 10] or py < prims[q, 11] or px >= prims[q, 12] or py >= prims[q, 13]:
                continue
            soft = prims[q, 18]
            if (px < prims[q, 1] - soft - 1.0 or px > prims[q, 3] + soft + 1.0
                    or py < prims[q, 2] - soft - 1.0 or py > prims[q, 4] + soft + 1.0):
                continue
            kind = ti.cast(prims[q, 0], ti.i32)
            col = ti.Vector([prims[q, 6], prims[q, 7], prims[q, 8]])
            cov = 0.0
            if kind == 1:  # text
                if px >= prims[q, 1] and px < prims[q, 3] and py >= prims[q, 2] and py < prims[q, 4]:
                    u = ti.cast(prims[q, 14], ti.i32) + (X - ti.cast(prims[q, 1], ti.i32))
                    v = ti.cast(prims[q, 15], ti.i32) + (Y - ti.cast(prims[q, 2], ti.i32))
                    t = ti.cast(atlas[u, v], ti.f32) / 255.0
                    cov = ti.pow(t, text_gamma)
            elif kind == 2:  # capsule segment
                ax = prims[q, 14]
                ay = prims[q, 15]
                bx = prims[q, 16] - ax
                by = prims[q, 17] - ay
                l2 = ti.max(bx * bx + by * by, 1e-6)
                t = ti.min(ti.max(((px - ax) * bx + (py - ay) * by) / l2, 0.0), 1.0)
                dx = px - ax - bx * t
                dy = py - ay - by * t
                d = ti.sqrt(dx * dx + dy * dy) - prims[q, 19] * 0.5
                cov = ti.min(ti.max(0.5 - d, 0.0), 1.0)
            else:  # rounded rect / colour ramps
                sd = _round_box(px, py, prims[q, 1], prims[q, 2], prims[q, 3], prims[q, 4], prims[q, 5])
                stroke = prims[q, 19]
                if stroke > 0.0:
                    sd = ti.abs(sd + stroke * 0.5) - stroke * 0.5
                if soft > 0.0:
                    c = ti.min(ti.max(0.5 - sd / soft, 0.0), 1.0)
                    cov = c * c * (3.0 - 2.0 * c)
                else:
                    cov = ti.min(ti.max(0.5 - sd, 0.0), 1.0)
                if kind == 3:
                    s = (px - prims[q, 1]) / ti.max(prims[q, 3] - prims[q, 1], 1.0)
                    v = 1.0 - (py - prims[q, 2]) / ti.max(prims[q, 4] - prims[q, 2], 1.0)
                    col = _hsv2rgb(prims[q, 14], ti.min(ti.max(s, 0.0), 1.0), ti.min(ti.max(v, 0.0), 1.0))
                elif kind == 4:
                    hh = (px - prims[q, 1]) / ti.max(prims[q, 3] - prims[q, 1], 1.0)
                    col = _hsv2rgb(ti.min(ti.max(hh, 0.0), 0.9999), 1.0, 1.0)
                elif kind == 5:
                    tr = ti.min(ti.max((px - prims[q, 1]) / ti.max(prims[q, 3] - prims[q, 1], 1e-3), 0.0), 1.0)
                    col = col + (ti.Vector([prims[q, 14], prims[q, 15], prims[q, 16]]) - col) * tr
            al = prims[q, 9] * cov
            if al > 0.0:
                acc[0] = col[0] * al + acc[0] * (1.0 - al)
                acc[1] = col[1] * al + acc[1] * (1.0 - al)
                acc[2] = col[2] * al + acc[2] * (1.0 - al)
                acc[3] = al + acc[3] * (1.0 - al)
        packed = ti.u32(0)
        for c in ti.static(range(4)):
            byte = ti.cast(ti.min(ti.max(acc[c], 0.0), 1.0) * 255.0 + 0.5, ti.u32)
            packed |= byte << (8 * c)
        layer[X, H - 1 - Y] = packed


@ti.kernel
def _present(src: ti.template(), layer: ti.template(), dst: ti.types.ndarray(dtype=ti.u32, ndim=2),
             bx0: ti.i32, by0: ti.i32, bx1: ti.i32, by1: ti.i32):
    # Mirrors taichi.ui.staging_buffer.copy_image_f32_to_rgba8 exactly
    # (clamp, *255, truncate) so pixels outside the panel are bit-identical
    # to canvas.set_image(src).
    for i, j in ti.ndrange(src.shape[0], src.shape[1]):
        c = ti.min(ti.max(src[i, j], 0.0), 1.0)
        if i >= bx0 and i < bx1 and j >= by0 and j < by1:
            l = layer[i, j]
            if l != 0:
                a = ti.cast((l >> 24) & 255, ti.f32) / 255.0
                ui = ti.Vector([ti.cast(l & 255, ti.f32), ti.cast((l >> 8) & 255, ti.f32),
                                ti.cast((l >> 16) & 255, ti.f32)]) / 255.0
                c = ti.min(ui + c * (1.0 - a), 1.0)
        p = ti.cast(c * 255.0, ti.u32)
        dst[i, j] = p[0] | (p[1] << 8) | (p[2] << 16) | (ti.u32(0xFF) << 24)


class UIOverlay:
    """Owns the panel layer and composites it at present time.

    Several producers (the controls panel, the selection HUD) ``submit``
    their finalized primitive arrays under a name; the overlay re-rasters
    only when the combined content changed, over the union of the old and
    new bounding boxes.
    """

    ORDER = ("panel", "hud")

    def __init__(self, res, atlas):
        self.res = (int(res[0]), int(res[1]))
        self.atlas = atlas
        self._layers = {}
        self._dirty = False
        self._bbox = None        # screen-space bbox currently in the layer
        self._fields = None
        self._staging = None
        self.raster_count = 0    # for tests / perf checks

    # --- GPU resources (allocated together: one SNode tree) -------------
    def _ensure_fields(self):
        if self._fields is None:
            W, H = self.res
            layer = ti.field(ti.u32, shape=(W, H))
            atlas = ti.field(ti.u8, shape=(self.atlas.w, self.atlas.h))
            self._fields = (layer, atlas)
            self._staging = np.zeros((W, H), dtype=np.uint32)
            self.atlas.dirty = True
        return self._fields

    @property
    def n_bands(self):
        return (self.res[1] + BAND_H - 1) // BAND_H

    def submit(self, name, prims, bbox):
        old = self._layers.get(name)
        if old is not None and old[1] == bbox and old[0].shape == prims.shape and np.array_equal(old[0], prims):
            return
        if prims is None or len(prims) == 0:
            if old is None:
                return
            self._layers.pop(name, None)
        else:
            self._layers[name] = (prims, bbox)
        self._dirty = True

    def remove(self, name):
        if self._layers.pop(name, None) is not None:
            self._dirty = True

    @property
    def visible(self):
        return bool(self._layers) or self._bbox is not None

    def _pixel_bbox(self, b):
        W, H = self.res
        x0 = max(0, int(np.floor(b[0])))
        y0 = max(0, int(np.floor(b[1])))
        x1 = min(W, int(np.ceil(b[2])))
        y1 = min(H, int(np.ceil(b[3])))
        return (x0, y0, x1, y1) if x1 > x0 and y1 > y0 else None

    def flush(self):
        """Re-raster the layer if any producer's content changed."""
        if not self._dirty:
            return
        self._dirty = False
        layer, atlas_f = self._ensure_fields()
        if self.atlas.dirty:
            atlas_f.from_numpy(np.ascontiguousarray(self.atlas.pixels.T))
            self.atlas.dirty = False
        parts = [self._layers[n] for n in self.ORDER if n in self._layers]
        parts += [v for n, v in self._layers.items() if n not in self.ORDER]
        new_bbox = None
        for _, b in parts:
            pb = self._pixel_bbox(b) if b is not None else None
            if pb is None:
                continue
            new_bbox = pb if new_bbox is None else (min(new_bbox[0], pb[0]), min(new_bbox[1], pb[1]),
                                                    max(new_bbox[2], pb[2]), max(new_bbox[3], pb[3]))
        region = new_bbox
        if self._bbox is not None:
            ob = self._bbox
            region = ob if region is None else (min(region[0], ob[0]), min(region[1], ob[1]),
                                                max(region[2], ob[2]), max(region[3], ob[3]))
        self._bbox = new_bbox
        if region is None:
            return
        prims = np.concatenate([p for p, _ in parts]) if parts else np.zeros((0, NF), np.float32)
        band_start, items = bin_bands(prims, self.n_bands)
        if len(prims) == 0:
            prims = np.zeros((1, NF), np.float32)
        x0, y0, x1, y1 = region
        _raster(layer, atlas_f, np.ascontiguousarray(prims, dtype=np.float32), band_start, items,
                x0, y0, x1 - x0, y1 - y0, BAND_H, TEXT_GAMMA)
        self.raster_count += 1

    def read_region(self, x0, y0, x1, y1):
        """The layer's pixels in screen rows [y0, y1) and columns [x0, x1) as a (y1 - y0, x1 - x0)
        uint32 array, top row first (copies just that region, not the whole layer)."""
        layer, _ = self._ensure_fields()
        H = self.res[1]
        out = np.zeros((x1 - x0, y1 - y0), dtype=np.uint32)
        _copy_region(layer, out, x0, H - y1)
        return np.ascontiguousarray(out.T[::-1])

    def present(self, canvas, src):
        """``canvas.set_image(src)`` with the panel layer blended on top."""
        self.flush()
        if self._bbox is None:
            canvas.set_image(src)
            return
        from taichi.ui.utils import get_field_info
        layer, _ = self._fields
        W, H = self.res
        x0, y0, x1, y1 = self._bbox
        # screen y-down rows [y0, y1) are field rows j in [H - y1, H - y0)
        _present(src, layer, self._staging, x0, H - y1, x1, H - y0)
        canvas.canvas.set_image(get_field_info(self._staging))

    def warmup(self):
        """Compile the raster/present kernels (called from precompile())."""
        layer, atlas_f = self._ensure_fields()
        prims = np.zeros((1, NF), np.float32)
        bs, items = bin_bands(np.zeros((0, NF), np.float32), self.n_bands)
        _raster(layer, atlas_f, prims, bs, items, 0, 0, 1, 1, BAND_H, TEXT_GAMMA)

    def warmup_present(self, canvas, src):
        """Compile ``present`` for one display buffer without showing anything."""
        layer, _ = self._ensure_fields()
        _present(src, layer, self._staging, 0, 0, 0, 0)
