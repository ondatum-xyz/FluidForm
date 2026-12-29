"""Immediate-mode controls panel drawn with SDF primitives.

``Panel`` implements the call surface the tab modules were written against
(Taichi GGUI's ``text / button / checkbox / slider_int / slider_float /
color_edit_3``) plus native extras (``section / segmented / hint``), so a
tab's ``draw(gui, renderer, state)`` runs unchanged against it or the
GGUI-style fakes in Tests/. Layout
is a single top-down pass: each call places its row at the cursor, hit-tests
it against this frame's input, emits primitives and returns the (possibly
edited) value — returning the caller's *own* object when nothing changed, so
``f32_eq``-style change detection in the tabs keeps working.

Coordinates are render-buffer pixels, origin top-left, y down.
"""

import colorsys
import math

from . import style as S
from .canvas import DrawList

_BIG = 1.0e6


class Input:
    """One frame of pointer/keyboard input, in buffer pixels (y down)."""

    __slots__ = ("mx", "my", "down", "pressed", "released", "shift", "keys", "moved")

    def __init__(self, mx=None, my=None, down=False, pressed=False, released=False,
                 shift=False, keys=(), moved=False):
        self.mx, self.my = mx, my
        self.down, self.pressed, self.released = down, pressed, released
        self.shift = shift
        self.keys = list(keys)
        self.moved = moved


def _fmt_digits(lo, hi):
    span = abs(hi - lo)
    if span <= 0:
        return 2
    return int(min(4, max(0, 2 - math.floor(math.log10(span)))))


class Panel:
    native = True  # widgets.py dispatches to the richer native calls

    def __init__(self, fonts, atlas, metrics, animator):
        self.fonts = fonts
        self.atlas = atlas
        self.m = metrics
        self.anim = animator
        # persistent interaction state
        self.hot = None
        self.hot_kind = None
        self.active = None
        self.edit = None            # numeric entry: dict(id, buf, fresh, kind, lo, hi)
        self.pickers = {}           # colour widget id -> open?
        self._hsv = {}              # colour widget id -> (h, s, v, rgb it was derived from)
        self._drag = None           # slider drag anchor
        self.heights = {}           # section key -> measured body height
        self.scroll = 0.0
        self.content_h = 0.0
        self.pos = None             # panel top-left, set by the owner
        self.collapsed = False
        self.rect = (0, 0, 0, 0)    # last drawn panel rect (x0, y0, x1, y1)
        self.dl = None
        self._commit = None         # value committed from a numeric field this frame

    # ------------------------------------------------------------------
    # frame lifecycle
    # ------------------------------------------------------------------
    owner = "panel"  # atlas bookkeeping key (the HUD uses its own)

    def begin(self, inp: Input, now: float, x: float, y: float, max_h: float, res, width=None):
        m = self.m
        self.inp, self.now, self.res = inp, now, res
        self.dl = DrawList()
        self.atlas.begin_frame(self.owner)
        self.anim.begin()
        self._seen = set()
        self.rects = {}  # widget id -> hit rect this frame (tests, debugging)
        self._dup = {}
        self._sections = []
        self._indent = 0
        self._disabled = 0
        self._danger_next = False
        self.hot = None
        self.hot_kind = None
        self.x, self.y = x, y
        self.w = width or m.panel_w
        self.max_h = max_h
        self._top = y + m.pad * 0.6
        dl = self.dl
        # background placeholders, sized in end()
        self._bg = (
            dl.rect(x, y + 4 * m.scale, x + self.w, y + 40, S.PANEL_SHADOW, radius=m.radius_panel, soft=m.shadow),
            dl.rect(x, y, x + self.w, y + 40, S.PANEL_BG, radius=m.radius_panel),
            dl.rect(x, y, x + self.w, y + 40, S.PANEL_EDGE, radius=m.radius_panel, stroke=1.0),
        )

    @property
    def wants_keyboard(self):
        return self.edit is not None

    @property
    def animating(self):
        return self.anim.active or self.edit is not None

    def capture(self):
        """True while a drag that started on the panel is in progress."""
        return self.active is not None

    def contains(self, px, py):
        x0, y0, x1, y1 = self.rect
        return x0 <= px <= x1 and y0 <= py <= y1

    # ------------------------------------------------------------------
    # chrome: header, tab bar, content viewport
    # ------------------------------------------------------------------
    def header(self, stats: str = ""):
        m, dl, inp = self.m, self.dl, self.inp
        x0 = self.x + m.pad
        x1 = self.x + self.w - m.pad
        yc = self.y + m.pad + m.header_h * 0.5 - 2 * m.scale
        bx = x0 + 2 * m.scale
        bx += self._mark(bx, yc) + 7 * m.scale
        self._text(bx, yc, "FluidForm", "brand", S.INK)

        # collapse toggle (chevron in a round button)
        r = 9 * m.scale
        cx, cy = x1 - r, yc
        cid = ("__collapse__",)
        hov, _, clicked = self._behavior(cid, (cx - r, cy - r, cx + r, cy + r))
        h = self._hover_anim(cid, hov)
        dl.circle(cx, cy, r, S.mix(S.CONTROL_BG, S.CONTROL_HOT, h))
        if clicked:
            self.collapsed = not self.collapsed
        c = self.anim.value(("collapse",), 1.0 if self.collapsed else 0.0, self.now, S.OMEGA_LAYOUT)
        self._chevron(cx, cy, 3.5 * m.scale, -90.0 * c, S.mix(S.MUTED, S.INK, h))
        if stats:
            self._text(cx - r - 8 * m.scale, yc, stats, "mono", S.MUTED, align="r")

        # dragging the header moves the panel
        hid = ("__move__",)
        hov, pressed, _ = self._behavior(hid, (self.x, self.y, cx - r - 4, self.y + m.pad + m.header_h))
        if pressed:
            self._drag = (inp.mx, inp.my, self.x, self.y)
        if self.active == hid and inp.down and self._drag is not None:
            mx0, my0, px0, py0 = self._drag
            W, H = self.res
            nx = min(max(px0 + inp.mx - mx0, 0.0), W - self.w)
            ny = min(max(py0 + inp.my - my0, 0.0), H - (m.pad + m.header_h))
            self.pos = (nx, ny)
        self._top = self.y + m.pad + m.header_h

    def tab_bar(self, tabs, current):
        m, dl = self.m, self.dl
        if self._collapse_t() >= 0.999:
            return current
        x0 = self.x + m.pad
        x1 = self.x + self.w - m.pad
        y0 = self._top + 2 * m.scale
        pad_x = 10 * m.scale
        nat = [self.fonts.width(t, "tab") + 2 * pad_x for t in tabs]
        rows = [list(range(len(tabs)))]
        if sum(nat) > x1 - x0 - 6 * m.scale:
            half = (len(tabs) + 1) // 2
            rows = [list(range(half)), list(range(half, len(tabs)))]
        new = current
        y = y0
        geo = {}
        for row in rows:
            avail = x1 - x0 - 6 * m.scale
            extra = (avail - sum(nat[i] for i in row)) / len(row)
            dl.rect(x0, y, x1, y + m.tab_h, S.CONTROL_BG, radius=m.tab_h * 0.5)
            tx = x0 + 3 * m.scale
            for i in row:
                w = nat[i] + extra
                geo[i] = (tx, y + 3 * m.scale, tx + w, y + m.tab_h - 3 * m.scale)
                tx += w
            y += m.tab_h + 4 * m.scale
        # sliding pill under the current tab
        ci = tabs.index(current) if current in tabs else 0
        gx0, gy0, gx1, gy1 = geo[ci]
        px0 = self.anim.value(("tabpill", "x0"), gx0, self.now, S.OMEGA_LAYOUT, eps=0.2)
        px1 = self.anim.value(("tabpill", "x1"), gx1, self.now, S.OMEGA_LAYOUT, eps=0.2)
        py0 = self.anim.value(("tabpill", "y0"), gy0, self.now, S.OMEGA_LAYOUT, eps=0.2)
        dl.rect(px0, py0, px1, py0 + (gy1 - gy0), S.FLUX + (1.0,), radius=(gy1 - gy0) * 0.5)
        for i, t in enumerate(tabs):
            gx0, gy0, gx1, gy1 = geo[i]
            tid = ("__tab__", t)
            hov, _, clicked = self._behavior(tid, (gx0, gy0, gx1, gy1))
            h = self._hover_anim(tid, hov)
            if clicked:
                new = t
            # text colour follows the pill's coverage of this tab
            same_row = abs(py0 - gy0) < (gy1 - gy0)
            cover = (max(0.0, min(px1, gx1) - max(px0, gx0)) / max(gx1 - gx0, 1.0)) if same_row else 0.0
            cover *= max(0.0, 1.0 - abs(py0 - gy0) / max(gy1 - gy0, 1.0))
            base = S.mix(S.MUTED, S.INK, h)
            col = S.mix(base, S.ON_FLUX, cover)
            self._text((gx0 + gx1) * 0.5, (gy0 + gy1) * 0.5, t, "tab", col, align="c")
        self._top = y + 4 * m.scale
        return new

    def begin_content(self, fade_key=None):
        """Open the scrolling content viewport below the header/tab bar.

        Returns False when the panel is fully collapsed: the caller can skip
        drawing the tab body altogether.
        """
        m = self.m
        self._content_top = self._top
        avail = self.y + self.max_h - m.pad - self._content_top
        self._avail = max(avail, 40.0)
        max_scroll = max(0.0, self.content_h - self._avail)
        self.scroll = min(max(self.scroll, 0.0), max_scroll)
        sc = self.anim.value(("scroll",), self.scroll, self.now, S.OMEGA_LAYOUT * 1.5, eps=0.2)
        self.dl.push_clip(self.x, self._content_top, self.x + self.w, self._content_top + self._avail)
        self.cy = self._content_top - sc
        # the body fades in when the tab changes
        if fade_key != getattr(self, "_fade_key", None):
            self._fade_key = fade_key
            self.anim.value(("fade",), 0.0, self.now, S.OMEGA_LAYOUT, snap=True)
        self._fade = self.anim.value(("fade",), 1.0, self.now, S.OMEGA_LAYOUT)
        if self.collapsed:
            self._disabled += 1  # still drawn while the collapse animates, never clickable
        return self._collapse_t() < 0.999 or not self.collapsed

    def end(self):
        """Close sections, size the panel, and return (prims, bbox)."""
        m, dl = self.m, self.dl
        while self._sections:
            self._close_section()
        self._fade = 1.0
        self._disabled = 0
        content_h = self.cy - (self._content_top - self.anim.peek(("scroll",), self.scroll))
        self.content_h = content_h + m.pad * 0.5
        dl.pop_clip()

        ct = self._collapse_t()
        full_h = (self._content_top - self.y) + min(self.content_h, self._avail) + m.pad * 0.5
        collapsed_h = m.pad * 2 + m.header_h
        target_h = full_h + (collapsed_h - full_h) * (1.0 if self.collapsed else 0.0)
        h = self.anim.value(("panel_h",), target_h, self.now, S.OMEGA_LAYOUT, eps=0.3)
        if ct > 0.0:
            h = min(h, full_h)
        x0, y0, x1, y1 = self.x, self.y, self.x + self.w, self.y + h
        for i in self._bg:
            dl.patch(i, y1=y1 if i != self._bg[0] else y1 + 4 * m.scale)
        # everything below the animated bottom edge is clipped away
        for idx in range(len(dl.rows)):
            row = dl.rows[idx]
            if idx in self._bg:
                continue
            if row[13] > y1 - 1:  # clip y1 column
                r = list(row)
                r[13] = y1 - 1
                dl.rows[idx] = tuple(r)

        # scroll rail
        if self.content_h > self._avail + 0.5 and ct < 0.5:
            rx1 = x1 - 5 * m.scale
            rx0 = rx1 - m.rail_w
            ry0, ry1 = self._content_top + 2, self._content_top + self._avail - 2
            span = ry1 - ry0
            frac = self._avail / self.content_h
            th = max(span * frac, 24 * m.scale)
            max_scroll = self.content_h - self._avail
            ty = ry0 + (span - th) * (self.scroll / max_scroll if max_scroll > 0 else 0.0)
            rid = ("__rail__",)
            hov, pressed, _ = self._behavior(rid, (rx0 - 6, ry0, rx1 + 4, ry1), clip=False)
            if pressed:
                self._drag = (self.inp.my, self.scroll)
            if self.active == rid and self.inp.down and self._drag is not None:
                my0, s0 = self._drag
                self.scroll = min(max(s0 + (self.inp.my - my0) * max_scroll / max(span - th, 1.0), 0.0), max_scroll)
            hh = self._hover_anim(rid, hov or self.active == rid)
            dl.rect(rx0, ty, rx1, ty + th, S.RAIL + (0.14 + 0.16 * hh,), radius=m.rail_w * 0.5)

        self.rect = (x0, y0, x1, y1)
        # finish the frame: release / forget state for vanished widgets
        if self.active is not None and not self.inp.down:
            self.active = None
            self._drag = None
        if self.active is not None and self.active not in self._seen:
            self.active = None
        if self.edit is not None and self.edit["id"] not in self._seen:
            self.edit = None
        prims, bbox = dl.finalize(self.atlas)
        return prims, bbox

    def scroll_by(self, dy):
        self.scroll = min(max(self.scroll + dy, 0.0), max(0.0, self.content_h - getattr(self, "_avail", 0.0)))

    def _collapse_t(self):
        return self.anim.peek(("collapse",), 1.0 if self.collapsed else 0.0)

    # ------------------------------------------------------------------
    # low-level helpers
    # ------------------------------------------------------------------
    def _id(self, label, kind=""):
        path = tuple(s["key"] for s in self._sections)
        base = (path, kind, label)
        n = self._dup.get(base, 0)
        self._dup[base] = n + 1
        return base + (n,)

    def _hit(self, rect, clip=True):
        inp = self.inp
        if inp.mx is None or self._disabled:
            return False
        x0, y0, x1, y1 = rect
        if clip:
            c = self.dl.clip
            x0, y0, x1, y1 = max(x0, c[0]), max(y0, c[1]), min(x1, c[2]), min(y1, c[3])
        return x0 <= inp.mx < x1 and y0 <= inp.my < y1

    def _behavior(self, wid, rect, clip=True):
        """Returns (hovered, pressed_now, clicked)."""
        self._seen.add(wid)
        self.rects[wid] = rect
        inp = self.inp
        hovered = self._hit(rect, clip) and (self.active is None or self.active == wid)
        if hovered:
            self.hot = wid
        pressed = False
        if hovered and inp.pressed and self.active is None:
            self.active = wid
            pressed = True
        clicked = self.active == wid and inp.released and self._hit(rect, clip)
        return hovered, pressed, clicked

    def _hover_anim(self, wid, hovered):
        return self.anim.value(("hover", wid), 1.0 if hovered else 0.0, self.now, S.OMEGA_HOVER, eps=0.01)

    def _col(self, c, a=1.0):
        return S.rgba(c, a * getattr(self, "_fade", 1.0))

    def _text(self, x, yc, text, style, color, align="l", max_w=None):
        """Draw text vertically centred on ``yc``; returns its advance width."""
        if max_w is not None:
            text = self.fonts.fit(text, style, max_w)
        w = self.fonts.width(text, style)
        a, d, lh = self.fonts.metrics[style]
        top = yc - lh * 0.5 + 0.5
        if align == "r":
            x -= w
        elif align == "c":
            x -= w * 0.5
        self.dl.text(self.atlas, x, top, text, style, self._col(color))
        return w

    def _mark(self, x, yc):
        """The Ff mark, its gradient drawn as two-pixel strips; returns its width."""
        _, _, w, h = self.atlas.entry("Ff", "mark")
        x, y = round(x), round(yc - h * 0.5)
        for i in range(0, w, 2):
            self.dl.push_clip(x + i, y, min(x + i + 2, x + w), y + h)
            self.dl.text(self.atlas, x, y, "Ff", "mark", S.mark_color((i + 1) / w))
            self.dl.pop_clip()
        return w

    def _chevron(self, cx, cy, s, angle_deg, color, width=None):
        """A 'v' chevron rotated by angle_deg (0 = pointing down)."""
        width = width or 1.5 * self.m.scale
        a = math.radians(angle_deg)
        ca, sa = math.cos(a), math.sin(a)

        def rot(px, py):
            return cx + px * ca - py * sa, cy + px * sa + py * ca

        p0 = rot(-s, -s * 0.5)
        p1 = rot(0.0, s * 0.5)
        p2 = rot(s, -s * 0.5)
        self.dl.line(p0[0], p0[1], p1[0], p1[1], width, self._col(color))
        self.dl.line(p1[0], p1[1], p2[0], p2[1], width, self._col(color))

    def _x0(self):
        return self.x + self.m.pad + self.m.card_pad + self._indent

    def _x1(self):
        return self.x + self.w - self.m.pad - self.m.card_pad

    def _advance(self, h, gap=None):
        y = self.cy
        self.cy += h + (self.m.row_gap if gap is None else gap)
        return y

    # ------------------------------------------------------------------
    # sections
    # ------------------------------------------------------------------
    def section(self, state, key, label, default_open=True, level=0, summary=None):
        m, dl = self.m, self.dl
        while self._sections and self._sections[-1]["level"] >= level:
            self._close_section()
        open_now = state.get(key, default_open)
        if self._sections or self.cy > self._content_top - self.anim.peek(("scroll",), 0.0) + 1:
            self.cy += m.section_gap if level == 0 else 0
        y = self.cy
        hh = m.row_h + (6 if level == 0 else 2) * m.scale
        card = None
        if level == 0:
            card = dl.rect(self.x + m.pad, y, self.x + self.w - m.pad, y + hh, self._col(S.CARD_BG), radius=m.radius_card)
        hx0 = self.x + m.pad if level == 0 else self._x0() - 4 * m.scale
        wid = ("__section__", key)
        hov, _, clicked = self._behavior(wid, (hx0, y, self.x + self.w - m.pad, y + hh))
        if clicked:
            open_now = not open_now
            state[key] = open_now
        h = self._hover_anim(wid, hov)
        if level == 0 and h > 0.01:
            dl.rect(self.x + m.pad, y, self.x + self.w - m.pad, y + hh, self._col(S.CARD_EDGE_HOT, h),
                    radius=m.radius_card, stroke=1.0)
        o = self.anim.value(("open", key), 1.0 if open_now else 0.0, self.now, S.OMEGA_LAYOUT)
        yc = y + hh * 0.5
        cx = (self.x + m.pad + m.card_pad + 4 * m.scale) if level == 0 else self._x0() + 3 * m.scale
        self._chevron(cx, yc, 3.2 * m.scale, -90.0 * (1.0 - o), S.mix(S.MUTED, S.INK, h))
        tx = cx + 10 * m.scale
        style = "title" if level == 0 else "strong"
        tcol = S.INK if level == 0 else S.mix(S.MUTED, S.INK, max(h, o))
        tw = self._text(tx, yc, label, style, tcol, max_w=self._x1() - tx - 40 * m.scale)
        if summary and o < 0.999:
            avail = self._x1() - (tx + tw + 12 * m.scale)
            if avail > 20:
                self._text(self._x1(), yc, summary, "mono", S.rgba(S.FAINT, 1.0 - o), align="r", max_w=avail)
        body_top = y + hh
        self.cy = body_top
        rec = dict(key=key, label=label, level=level, card=card, body_top=body_top, o=o, clip=False,
                   disabled=not open_now, indent=self._indent)
        if o <= 0.001 and not open_now:
            rec["empty"] = True
            self._sections.append(rec)
            return False
        known = self.heights.get(key)
        clip_h = (known if known is not None else (_BIG if o >= 0.999 else 0.0)) * o
        dl.push_clip(-_BIG, body_top, _BIG, body_top + clip_h)
        rec["clip"] = True
        if rec["disabled"]:
            self._disabled += 1
        if level >= 1:
            self._indent += m.indent
        self.cy = body_top + (2 if level == 0 else 2) * m.scale
        self._sections.append(rec)
        return True

    def _close_section(self):
        m, dl = self.m, self.dl
        rec = self._sections.pop()
        if rec.get("empty"):
            if rec["card"] is not None:
                dl.patch(rec["card"], y1=rec["body_top"])
            return
        body_h = self.cy - rec["body_top"] + (m.card_pad * 0.6 if rec["level"] == 0 else 0)
        self.heights[rec["key"]] = body_h
        self.cy = rec["body_top"] + body_h * rec["o"]
        if rec["clip"]:
            dl.pop_clip()
        if rec["disabled"]:
            self._disabled -= 1
        self._indent = rec["indent"]
        if rec["card"] is not None:
            dl.patch(rec["card"], y1=self.cy)

    # ------------------------------------------------------------------
    # text-like rows
    # ------------------------------------------------------------------
    def text(self, text, color=None):
        color = S.current(color or S.MUTED)
        if text.startswith("· "):
            return self.hint([text[2:]], caution=(color == S.CAUTION))
        if color == S.DANGER:
            self._danger_next = True
            return self._para(text, "small", S.DANGER)
        if color == S.INK:
            self.cy += 2 * self.m.scale
            return self._para(text, "title", S.INK)
        if color == S.FORM:
            return self._para(text, "strong", S.FORM, dot=S.FORM)
        if color == S.MUTED and ": " in text and len(text) <= 48:
            label, value = text.split(": ", 1)
            return self.readout(label, value)
        return self._para(text, "body", color)

    def text_colored(self, text, color):
        return self.text(text, color)

    def heading(self, text):
        self.cy += 2 * self.m.scale
        self._para(text, "title", S.INK)

    def _para(self, text, style, color, dot=None):
        m = self.m
        x0 = self._x0() + (10 * m.scale if dot else 0)
        lines = self.fonts.wrap(text, style, self._x1() - x0)
        lh = self.fonts.height(style) + 1 * m.scale
        y = self._advance(lh * len(lines), gap=m.row_gap * 0.5)
        for i, ln in enumerate(lines):
            yc = y + lh * (i + 0.5)
            self._text(x0, yc, ln, style, color)
        if dot:
            self.dl.circle(self._x0() + 3 * m.scale, y + lh * 0.5, 2.5 * m.scale, self._col(dot))

    def hint(self, lines, caution=False):
        m = self.m
        color = S.CAUTION if caution else S.FAINT
        text = " ".join(l.strip() for l in lines)
        x0 = self._x0() + 9 * m.scale
        style = "small"
        wrapped = self.fonts.wrap(text, style, self._x1() - x0)
        lh = self.fonts.height(style) + 1 * m.scale
        y = self._advance(lh * len(wrapped), gap=m.row_gap * 0.75)
        self.dl.circle(self._x0() + 2.5 * m.scale, y + lh * 0.5 + 0.5, 1.8 * m.scale, self._col(color))
        for i, ln in enumerate(wrapped):
            self._text(x0, y + lh * (i + 0.5), ln, style, color)

    def legend(self, items):
        """A colour key: one line per (text, rgb), muted text after a dot
        of the colour it explains (the colour is data here, not state)."""
        m = self.m
        style = "small"
        x0 = self._x0() + 14 * m.scale
        lh = self.fonts.height(style) + 3 * m.scale
        for text, color in items:
            y = self._advance(lh, gap=m.row_gap * 0.25)
            yc = y + lh * 0.5
            self.dl.circle(self._x0() + 5 * m.scale, yc + 0.5, 4.0 * m.scale, self._col(color))
            self._text(x0, yc, text, style, S.MUTED, max_w=self._x1() - x0)

    def colour_bar(self, colors, marks=(), above=("", ""), below=("", "")):
        """A colour scale: ``colors`` (n, 3) sampled evenly left to right,
        drawn as pixel-aligned linear ramps between the samples. ``marks``:
        (fraction along the bar, label) ticks, labelled under it.
        ``above`` / ``below``: words over / under its left and right ends."""
        m, dl = self.m, self.dl
        style = "small"
        lh = self.fonts.height(style) + 2 * m.scale
        x0, x1 = round(self._x0()), round(self._x1())
        if any(above):
            ya = self._advance(lh, gap=m.row_gap * 0.2)
            self._text(x0, ya + lh * 0.5, above[0], style, S.MUTED)
            self._text(x1, ya + lh * 0.5, above[1], style, S.MUTED, align="r")
        bar_h = 9 * m.scale
        y = round(self._advance(bar_h, gap=m.row_gap * 0.35))
        n = len(colors)
        # Each segment's edges on whole pixels, so neighbours tile with no
        # anti-aliased seam between them.
        xs = [round(x0 + (x1 - x0) * k / (n - 1)) for k in range(n)]
        for k in range(n - 1):
            if xs[k + 1] > xs[k]:
                dl.ramp(xs[k], y, xs[k + 1], y + round(bar_h), self._col(colors[k]), colors[k + 1])
        yl = self._advance(lh, gap=m.row_gap * 0.5)
        taken = []
        for frac, label in marks:
            xm = x0 + (x1 - x0) * float(frac)
            dl.line(xm, y - 2 * m.scale, xm, y + bar_h + 2 * m.scale, 1.5 * m.scale, self._col(S.INK))
            if label:
                w = self.fonts.width(label, style)
                xc = min(max(xm, x0 + w * 0.5), x1 - w * 0.5)
                self._text(xc, yl + lh * 0.5, label, style, S.INK, align="c")
                taken.append((xc - w * 0.5 - 4 * m.scale, xc + w * 0.5 + 4 * m.scale))
        # End labels, unless a mark's label sits on top of them.
        for text, align, xa in ((below[0], "l", x0), (below[1], "r", x1)):
            if not text:
                continue
            w = self.fonts.width(text, style)
            lo, hi = (xa, xa + w) if align == "l" else (xa - w, xa)
            if not any(lo < b and a < hi for a, b in taken):
                self._text(xa, yl + lh * 0.5, text, style, S.MUTED, align=align)

    def readout(self, label, value):
        m = self.m
        y = self._advance(m.row_h - 4 * m.scale)
        yc = y + (m.row_h - 4 * m.scale) * 0.5
        vw = self._text(self._x1(), yc, value, "mono", S.INK, align="r", max_w=self._x1() - self._x0() - m.label_w)
        self._text(self._x0(), yc, label, "body", S.MUTED, max_w=self._x1() - self._x0() - vw - m.gap)

    # ------------------------------------------------------------------
    # controls
    # ------------------------------------------------------------------
    def button(self, label):
        m, dl = self.m, self.dl
        danger, self._danger_next = self._danger_next, False
        y = self._advance(m.row_h)
        tw = self.fonts.width(label, "strong")
        x0 = self._x0()
        x1 = min(x0 + tw + 26 * m.scale, self._x1())
        wid = self._id(label, "button")
        hov, _, clicked = self._behavior(wid, (x0, y, x1, y + m.row_h))
        h = self._hover_anim(wid, hov)
        p = self.anim.value(("press", wid), 1.0 if (self.active == wid and self.inp.down) else 0.0,
                            self.now, S.OMEGA_HOVER, eps=0.01)
        inset = 1.2 * m.scale * p
        if danger:
            bg = S.rgba(S.DANGER, 0.14 + 0.12 * h)
            fg = S.mix(S.DANGER, S.INK, 0.25 * h)
        else:
            bg = S.mix(S.CONTROL_BG, S.CONTROL_HOT, h)
            fg = S.INK
        dl.rect(x0 + inset, y + inset, x1 - inset, y + m.row_h - inset, self._col(bg), radius=m.row_h * 0.5)
        self._text((x0 + x1) * 0.5, y + m.row_h * 0.5, label, "strong", fg, align="c", max_w=x1 - x0 - 16)
        return clicked

    def button_row(self, labels, cols=4, active=None):
        """A grid of equal pill buttons; returns the clicked label or None.

        ``active`` (a label) is drawn selected, like a segmented choice, to
        show a state the buttons last produced — e.g. the current view.
        """
        m, dl = self.m, self.dl
        x0, x1 = self._x0(), self._x1()
        gap = 4 * m.scale
        bw = (x1 - x0 - gap * (cols - 1)) / cols
        clicked_label = None
        rows = (len(labels) + cols - 1) // cols
        for r in range(rows):
            y = self._advance(m.row_h)
            for c in range(cols):
                i = r * cols + c
                if i >= len(labels):
                    break
                label = labels[i]
                bx0 = x0 + c * (bw + gap)
                wid = self._id(label, "rowbtn")
                hov, _, clicked = self._behavior(wid, (bx0, y, bx0 + bw, y + m.row_h))
                if clicked:
                    clicked_label = label
                h = self._hover_anim(wid, hov)
                sel = self.anim.value(("rowsel", wid), 1.0 if label == active else 0.0,
                                      self.now, S.OMEGA_STATE)
                p = self.anim.value(("press", wid), 1.0 if (self.active == wid and self.inp.down) else 0.0,
                                    self.now, S.OMEGA_HOVER, eps=0.01)
                inset = 1.2 * m.scale * p
                bg = S.mix(S.mix(S.CONTROL_BG, S.CONTROL_HOT, h), S.FLUX + (0.30,), sel)
                dl.rect(bx0 + inset, y + inset, bx0 + bw - inset, y + m.row_h - inset,
                        self._col(bg), radius=m.row_h * 0.5)
                fg = S.mix(S.mix(S.MUTED, S.INK, h), S.INK, sel)
                self._text(bx0 + bw * 0.5, y + m.row_h * 0.5, label, "tab", fg, align="c",
                           max_w=bw - 8 * m.scale)
        return clicked_label

    def item_row(self, index, name, enabled, selected=False, selectable=False):
        """One list row: ``[index] name`` on the left, an inline Enabled toggle
        on the right. Returns ``(enabled, select_clicked)``.

        With ``selectable`` the name is a click target (hover lifts the row);
        ``selected`` tints the row FORM, the held-selection colour. A disabled
        item's name is dimmed so the list reads its state at a glance.
        """
        m, dl = self.m, self.dl
        h = m.row_h + 4 * m.scale
        y = self._advance(h, gap=2 * m.scale)
        x0, x1 = self._x0(), self._x1()
        rx0, rx1 = x0 - 6 * m.scale, x1 + 6 * m.scale
        yc = y + h * 0.5
        tw, th = m.toggle_w, m.toggle_h
        tx0 = x1 - tw
        # toggle
        tid = self._id(f"{index}", "item_toggle")
        thov, _, tclicked = self._behavior(tid, (tx0 - 6 * m.scale, y, rx1, y + h))
        new_enabled = (not bool(enabled)) if tclicked else enabled
        # name (select target)
        nid = self._id(f"{index}", "item_name")
        nhov, _, nclicked = self._behavior(nid, (rx0, y, tx0 - 8 * m.scale, y + h)) if selectable else (False, False, False)
        hn = self._hover_anim(nid, nhov)
        sel = self.anim.value(("itemsel", nid), 1.0 if selected else 0.0, self.now, S.OMEGA_STATE)
        bg = S.mix(S.CONTROL_BG[:3] + (0.0,), S.CONTROL_BG, hn)
        bg = S.mix(bg, S.FORM + (0.14,), sel)
        if bg[3] > 0.005:
            dl.rect(rx0, y, rx1, y + h, self._col(bg), radius=m.radius_ctrl)
        if sel > 0.01:
            dl.circle(x0 + 2.5 * m.scale, yc, 2.5 * m.scale, self._col(S.FORM, sel))
        ix = x0 + 10 * m.scale * sel
        iw = self._text(ix, yc, f"{index}", "mono", S.FAINT)
        on = 1.0 if new_enabled else 0.0
        name_col = S.mix(S.FAINT, S.mix(S.INK, S.FORM, sel), on)
        self._text(ix + iw + 8 * m.scale, yc, name, "body", name_col,
                   max_w=tx0 - (ix + iw + 8 * m.scale) - 10 * m.scale)
        # toggle drawing (same as checkbox)
        ht = self._hover_anim(tid, thov)
        t = self.anim.value(("toggle", tid), on, self.now, S.OMEGA_STATE)
        track = S.mix(S.TRACK, S.FLUX + (0.38,), t)
        track = track[:3] + (track[3] + 0.05 * ht,)
        ty0 = yc - th * 0.5
        dl.rect(tx0, ty0, x1, ty0 + th, self._col(track), radius=th * 0.5)
        kr = th * 0.5 - 2 * m.scale
        dl.circle(tx0 + th * 0.5 + (tw - th) * t, yc, kr, self._col(S.mix(S.MUTED, S.FLUX, t)))
        return new_enabled, bool(nclicked)

    def checkbox(self, label, value):
        m, dl = self.m, self.dl
        y = self._advance(m.row_h)
        x0, x1 = self._x0(), self._x1()
        wid = self._id(label, "toggle")
        hov, _, clicked = self._behavior(wid, (x0, y, x1, y + m.row_h))
        new = (not bool(value)) if clicked else value
        h = self._hover_anim(wid, hov)
        t = self.anim.value(("toggle", wid), 1.0 if new else 0.0, self.now, S.OMEGA_STATE)
        yc = y + m.row_h * 0.5
        self._text(x0, yc, label, "body", S.mix(S.MUTED, S.INK, h), max_w=x1 - x0 - m.toggle_w - m.gap)
        tw, th = m.toggle_w, m.toggle_h
        tx0, ty0 = x1 - tw, yc - th * 0.5
        track = S.mix(S.TRACK, S.FLUX + (0.38,), t)
        track = track[:3] + (track[3] + 0.05 * h,)
        dl.rect(tx0, ty0, x1, ty0 + th, self._col(track), radius=th * 0.5)
        kr = th * 0.5 - 2 * m.scale
        kx = tx0 + th * 0.5 + (tw - th) * t
        dl.circle(kx, yc, kr, self._col(S.mix(S.MUTED, S.FLUX, t)))
        return new

    def slider_float(self, label, value, lo, hi, unit="", digits=None):
        return self._slider(label, value, lo, hi, False, unit, digits)

    def slider_int(self, label, value, lo, hi, unit=""):
        return self._slider(label, value, lo, hi, True, unit, 0)

    def _slider(self, label, value, lo, hi, is_int, unit, digits):
        m, dl, inp = self.m, self.dl, self.inp
        y = self._advance(m.row_h)
        x0, x1 = self._x0(), self._x1()
        yc = y + m.row_h * 0.5
        lo_f, hi_f = float(lo), float(hi)
        span = hi_f - lo_f
        d = 0 if is_int else (digits if digits is not None else _fmt_digits(lo_f, hi_f))
        wid = self._id(label, "slider")
        vid = wid + ("value",)
        tx0 = x0 + m.label_w
        tx1 = x1 - m.value_w - m.gap
        v = float(value)
        new = v
        # --- track drag
        hov, pressed, _ = self._behavior(wid, (tx0 - 6 * m.scale, y, tx1 + 6 * m.scale, y + m.row_h))
        if hov:
            self.hot_kind = "slider"
        if pressed:
            self._drag = {"mx": inp.mx, "v": v}
            self._commit_edit()
        if self.active == wid and inp.down and isinstance(self._drag, dict) and span > 0:
            if inp.shift:
                new = self._drag["v"] + (inp.mx - self._drag["mx"]) / max(tx1 - tx0, 1.0) * span * 0.1
            else:
                new = lo_f + (inp.mx - tx0) / max(tx1 - tx0, 1.0) * span
            new = min(max(new, lo_f), hi_f)
            self._drag["mx"], self._drag["v"] = inp.mx, new
        # --- keyboard nudge while hovered
        if hov and span > 0:
            for k in inp.keys:
                if k in ("Left", "Right"):
                    step = 1.0 if is_int else span / (1000.0 if inp.shift else 100.0)
                    new = min(max(new + (step if k == "Right" else -step), lo_f), hi_f)
        # --- numeric field
        edited = self._value_field(vid, x1 - m.value_w, y, x1, y + m.row_h, new, d, unit, lo_f, hi_f, is_int)
        if edited is not None:
            new = edited
        if is_int:
            new = int(round(new))
        changed = (new != (int(value) if is_int else v))
        # --- draw
        h = self._hover_anim(wid, hov or self.active == wid)
        self._text(x0, yc, label, "body", S.mix(S.MUTED, S.INK, h), max_w=m.label_w - 6 * m.scale)
        f = 0.0 if span <= 0 else min(max((float(new) - lo_f) / span, 0.0), 1.0)
        fa = self.anim.value(("fill", wid), f, self.now, S.OMEGA_HOVER * 1.4, eps=0.001)
        th = m.track_h
        dl.rect(tx0, yc - th * 0.5, tx1, yc + th * 0.5, self._col(S.TRACK), radius=th * 0.5)
        kx = tx0 + (tx1 - tx0) * fa
        if kx > tx0 + 0.5:
            dl.rect(tx0, yc - th * 0.5, kx, yc + th * 0.5, self._col(S.FLUX), radius=th * 0.5)
        kr = m.knob * 0.5 * (1.0 + 0.22 * h)
        dl.circle(kx, yc + 0.6 * m.scale, kr + 1.0 * m.scale, self._col((0, 0, 0, 0.35)))
        dl.circle(kx, yc, kr, self._col(S.INK))
        if not changed:
            return value
        return new

    def _value_field(self, vid, x0, y0, x1, y1, v, d, unit, lo, hi, is_int):
        """Right-aligned numeric readout; click to type. Returns a committed value or None."""
        m, dl, inp = self.m, self.dl, self.inp
        hov, pressed, _ = self._behavior(vid, (x0, y0, x1, y1))
        result = None
        if pressed and (self.edit is None or self.edit["id"] != vid):
            self._commit_edit()
            self.edit = {"id": vid, "buf": f"{v:.{d}f}", "fresh": True, "lo": lo, "hi": hi, "int": is_int}
        editing = self.edit is not None and self.edit["id"] == vid
        if editing:
            e = self.edit
            for k in inp.keys:
                if k in "0123456789" and len(k) == 1 or k in (".", "-"):
                    e["buf"] = k if e["fresh"] else e["buf"] + k
                    e["fresh"] = False
                elif k == "BackSpace":
                    e["buf"] = "" if e["fresh"] else e["buf"][:-1]
                    e["fresh"] = False
                elif k == "Return":
                    result = self._parse_edit(e)
                    self.edit = None
                    editing = False
                    break
                elif k == "Escape":
                    self.edit = None
                    editing = False
                    break
            # click elsewhere commits
            if editing and inp.pressed and not hov:
                result = self._parse_edit(e)
                self.edit = None
                editing = False
        if self._commit is not None and self._commit[0] == vid:
            result = self._commit[1]
            self._commit = None
        h = self._hover_anim(vid, hov or editing)
        yc = (y0 + y1) * 0.5
        bx0 = x0
        if editing:
            dl.rect(bx0, y0 + 1, x1, y1 - 1, self._col(S.FIELD_BG), radius=m.radius_ctrl)
            dl.rect(bx0, y0 + 1, x1, y1 - 1, self._col(S.FLUX, 0.8), radius=m.radius_ctrl, stroke=1.0)
            buf = self.edit["buf"]
            sel = self.edit["fresh"]
            tw = self.fonts.width(buf, "mono")
            tx = x1 - 6 * m.scale - tw
            if sel and buf:
                dl.rect(tx - 1, yc - 7 * m.scale, x1 - 6 * m.scale + 1, yc + 7 * m.scale, self._col(S.FLUX, 0.30), radius=2)
            self._text(tx, yc, buf, "mono", S.INK)
            blink = 0.5 + 0.5 * math.cos(self.now * math.tau / 1.06)
            if not sel:
                dl.rect(x1 - 5.5 * m.scale, yc - 6 * m.scale, x1 - 4.5 * m.scale, yc + 6 * m.scale,
                        self._col(S.FLUX, 0.25 + 0.75 * blink))
        else:
            if h > 0.01:
                dl.rect(bx0, y0 + 1, x1, y1 - 1, self._col(S.CONTROL_BG, h * 1.4), radius=m.radius_ctrl)
            shown = v if result is None else result
            num = f"{int(round(shown))}" if is_int else f"{shown:.{d}f}"
            rx = x1 - 5 * m.scale
            if unit:
                uw = self._text(rx, yc + 0.5, unit, "small", S.FAINT, align="r")
                rx -= uw + 2 * m.scale
            self._text(rx, yc, num, "mono", S.INK, align="r")
        if result is not None:
            result = min(max(result, lo), hi)
        return result

    def _parse_edit(self, e):
        try:
            val = float(e["buf"])
        except ValueError:
            return None
        return float(int(round(val))) if e["int"] else val

    def _commit_edit(self):
        """Commit an in-progress numeric edit (focus moved elsewhere)."""
        if self.edit is not None:
            val = self._parse_edit(self.edit)
            if val is not None:
                self._commit = (self.edit["id"], val)
            self.edit = None

    def segmented(self, label, index, options):
        m, dl = self.m, self.dl
        if self._sections and label and label == self._sections[-1]["label"]:
            label = ""  # BRAND §4: a control label never repeats its section name
        y = self._advance(m.row_h)
        x0, x1 = self._x0(), self._x1()
        yc = y + m.row_h * 0.5
        cx0 = x0 + m.label_w if label else x0
        if label:
            self._text(x0, yc, label, "body", S.MUTED, max_w=m.label_w - 6 * m.scale)
        n = len(options)
        seg_w = (x1 - cx0 - 4 * m.scale) / n
        fits = all(self.fonts.width(o, "tab") <= seg_w - 8 * m.scale for o in options)
        wid = self._id(label or "|".join(options), "seg")
        new = index
        dl.rect(cx0, y + 1, x1, y + m.row_h - 1, self._col(S.CONTROL_BG), radius=(m.row_h - 2) * 0.5)
        if not fits:
            # stepper: ‹ value ›, left half steps back, right half forward
            hov, _, clicked = self._behavior(wid, (cx0, y, x1, y + m.row_h))
            h = self._hover_anim(wid, hov)
            if clicked:
                new = (index - 1) % n if self.inp.mx < (cx0 + x1) * 0.5 else (index + 1) % n
            self._chevron(cx0 + 10 * m.scale, yc, 3 * m.scale, 90.0, S.mix(S.FAINT, S.INK, h))
            self._chevron(x1 - 10 * m.scale, yc, 3 * m.scale, -90.0, S.mix(S.FAINT, S.INK, h))
            self._text((cx0 + x1) * 0.5, yc, options[new], "tab", S.INK, align="c", max_w=x1 - cx0 - 30 * m.scale)
            return new
        for i, o in enumerate(options):
            sx0 = cx0 + 2 * m.scale + seg_w * i
            sid = wid + (i,)
            hov, _, clicked = self._behavior(sid, (sx0, y, sx0 + seg_w, y + m.row_h))
            if clicked:
                new = i
        px = self.anim.value(("seg", wid), cx0 + 2 * m.scale + seg_w * new, self.now, S.OMEGA_LAYOUT, eps=0.2)
        dl.rect(px, y + 3 * m.scale, px + seg_w, y + m.row_h - 3 * m.scale, self._col(S.SEG_PILL),
                radius=(m.row_h - 6 * m.scale) * 0.5)
        for i, o in enumerate(options):
            sx0 = cx0 + 2 * m.scale + seg_w * i
            h = self._hover_anim(wid + (i,), self.hot == wid + (i,))
            cover = max(0.0, min(px + seg_w, sx0 + seg_w) - max(px, sx0)) / seg_w
            col = S.mix(S.mix(S.MUTED, S.INK, h * 0.6), S.INK, cover)
            self._text(sx0 + seg_w * 0.5, yc, o, "tab", col, align="c")
        return new

    def color_edit_3(self, label, value):
        m, dl, inp = self.m, self.dl, self.inp
        y = self._advance(m.row_h)
        x0, x1 = self._x0(), self._x1()
        yc = y + m.row_h * 0.5
        wid = self._id(label, "color")
        rgb = tuple(float(c) for c in value)
        new = list(rgb)
        # chip toggles the picker
        cx0 = x0 + m.label_w
        chip = (cx0, yc - m.chip_h * 0.5, cx0 + m.chip_w, yc + m.chip_h * 0.5)
        hov, _, clicked = self._behavior(wid, (x0, y, cx0 + m.chip_w + 4, y + m.row_h))
        if clicked:
            self.pickers[wid] = not self.pickers.get(wid, False)
        h = self._hover_anim(wid, hov)
        self._text(x0, yc, label, "body", S.mix(S.MUTED, S.INK, h), max_w=m.label_w - 6 * m.scale)
        dl.rect(*chip, self._col(tuple(min(max(c, 0.0), 1.0) for c in rgb)), radius=5 * m.scale)
        dl.rect(*chip, self._col(S.CHIP_EDGE + (0.18 + 0.2 * h,)), radius=5 * m.scale, stroke=1.0)
        # three editable channel values
        fx0 = cx0 + m.chip_w + 6 * m.scale
        cw = (x1 - fx0) / 3.0
        for k in range(3):
            got = self._value_field(wid + ("ch", k), fx0 + cw * k, y, fx0 + cw * (k + 1), y + m.row_h,
                                    new[k], 2, "", 0.0, 1.0, False)
            if got is not None:
                new[k] = got
        # picker
        open_t = self.anim.value(("picker", wid), 1.0 if self.pickers.get(wid) else 0.0, self.now, S.OMEGA_STATE)
        if open_t > 0.001:
            ph = m.picker_sv_h + m.picker_hue_h + 8 * m.scale
            top = self.cy
            dl.push_clip(-_BIG, top - 6 * m.scale, _BIG, top + ph * open_t)
            hs = self._hsv.get(wid)
            if hs is None or hs[3] != tuple(new):
                hh, ss, vv = colorsys.rgb_to_hsv(*[min(max(c, 0.0), 1.0) for c in new])
                if hs is not None and (ss < 1e-4 or vv < 1e-4):
                    hh = hs[0]  # hue is undefined on the grey axis: keep the last one
                hs = (hh, ss, vv, tuple(new))
            hh, ss, vv = hs[0], hs[1], hs[2]
            sx0, sy0, sx1, sy1 = x0, top, x1, top + m.picker_sv_h
            dl.sv_square(sx0, sy0, sx1, sy1, hh, radius=6 * m.scale)
            sid = wid + ("sv",)
            _, pressed, _ = self._behavior(sid, (sx0, sy0, sx1, sy1))
            if self.active == sid and inp.down:
                ss = min(max((inp.mx - sx0) / (sx1 - sx0), 0.0), 1.0)
                vv = min(max(1.0 - (inp.my - sy0) / (sy1 - sy0), 0.0), 1.0)
                new = list(colorsys.hsv_to_rgb(hh, ss, vv))
            mx, my = sx0 + ss * (sx1 - sx0), sy0 + (1.0 - vv) * (sy1 - sy0)
            dl.circle(mx, my, 5 * m.scale, self._col((1, 1, 1, 0.95)), stroke=1.6 * m.scale)
            hy0 = sy1 + 6 * m.scale
            hy1 = hy0 + m.picker_hue_h
            dl.hue_bar(sx0, hy0, sx1, hy1, radius=m.picker_hue_h * 0.5)
            hid = wid + ("hue",)
            _, pressed, _ = self._behavior(hid, (sx0, hy0 - 3, sx1, hy1 + 3))
            if self.active == hid and inp.down:
                hh = min(max((inp.mx - sx0) / (sx1 - sx0), 0.0), 0.9999)
                new = list(colorsys.hsv_to_rgb(hh, ss, vv))
            hx = sx0 + hh * (sx1 - sx0)
            dl.circle(hx, (hy0 + hy1) * 0.5, m.picker_hue_h * 0.5 + 1.5 * m.scale,
                      self._col((1, 1, 1, 0.95)), stroke=1.6 * m.scale)
            self._hsv[wid] = (hh, ss, vv, tuple(new))
            dl.pop_clip()
            self.cy = top + (ph + m.row_gap) * open_t
        if all(abs(a - b) < 1e-9 for a, b in zip(new, rgb)):
            return value
        return tuple(new)
