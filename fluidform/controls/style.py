"""Design tokens for the custom-drawn controls panel (Docs/BRAND.md).

Colours are display-referred sRGB floats in 0..1, the same space the
renderer's display buffer is in, so the panel blends straight over the
frame. Metrics are pixels at ui scale 1.0 (a 720-line render buffer);
``Metrics(scale)`` multiplies them for taller buffers.

The colours below are the dark set. ``set_mode("light")`` swaps in ``_LIGHT``,
so draw with ``S.INK`` (read each time), never a copy. The tabs do hold copies,
as names for a role; ``current`` turns those into the mode's colour.
"""

import math
import os

# --- Brand — the two halves of "FluidForm" -------------------------------
FLUX = (0.27, 0.71, 1.00)  # sky blue: active/live/interactive state
FORM = (1.00, 0.60, 0.24)  # orange: a held selection (picked object, slice)
MARK = ((1.00, 0.60, 0.24), (0.27, 0.71, 1.00))  # the Ff mark, left to right (the icon's colours)
WORDMARK = ((1.00, 0.60, 0.24), (0.96, 0.75, 0.55), (0.66, 0.78, 0.91), (0.27, 0.71, 1.00))  # the long logo

# --- Neutral ramp ---------------------------------------------------------
INK   = (0.93, 0.94, 0.95)  # primary text: headings, panel labels
MUTED = (0.62, 0.65, 0.68)  # secondary text: readouts, counts, units
FAINT = (0.42, 0.45, 0.48)  # tertiary: hints, prerequisite notes, rules

# --- Semantic -------------------------------------------------------------
POSITIVE = (0.45, 0.78, 0.54)  # completed (boot-log done lines)
CAUTION  = (0.95, 0.72, 0.34)  # control visible but currently has no effect
DANGER   = (0.89, 0.42, 0.37)  # precedes a destructive action

# --- Surfaces (rgba) ------------------------------------------------------
# The panel is a translucent dark glass over the live render; every other
# surface is a low-alpha white lift on top of it (black, in light mode), so the hierarchy reads the
# same over a black (Dark) or warm-white (Classic) backdrop.
PANEL_BG      = (0.067, 0.086, 0.102, 0.90)
PANEL_EDGE    = (1.0, 1.0, 1.0, 0.08)
PANEL_SHADOW  = (0.0, 0.0, 0.0, 0.35)
CARD_BG       = (1.0, 1.0, 1.0, 0.035)
CARD_EDGE_HOT = (1.0, 1.0, 1.0, 0.07)
CONTROL_BG    = (1.0, 1.0, 1.0, 0.06)
CONTROL_HOT   = (1.0, 1.0, 1.0, 0.11)
TRACK         = (1.0, 1.0, 1.0, 0.10)
SEG_PILL      = (1.0, 1.0, 1.0, 0.13)
FIELD_BG      = (0.0, 0.0, 0.0, 0.35)
RAIL          = (1.0, 1.0, 1.0)     # the scroll rail; its alpha follows the pointer
CHIP_EDGE     = (1.0, 1.0, 1.0)     # a colour chip's outline, likewise
ON_FLUX       = (0.05, 0.07, 0.08)  # text on a FLUX fill (the current tab)
BACKDROP      = (0.055, 0.067, 0.078)  # behind the loading card
TEXT_GAMMA    = 0.8  # <1 thickens text: light-on-dark blended in display space looks thin

# --- Light mode -----------------------------------------------------------
_LIGHT = dict(
    FLUX=(0.07, 0.47, 0.80), FORM=(0.76, 0.35, 0.02),
    MARK=((0.95, 0.50, 0.11), (0.08, 0.51, 0.85)),
    WORDMARK=((0.95, 0.50, 0.11), (0.94, 0.63, 0.40), (0.42, 0.65, 0.92), (0.08, 0.51, 0.85)),
    INK=(0.10, 0.12, 0.15), MUTED=(0.32, 0.35, 0.39), FAINT=(0.44, 0.47, 0.51),
    POSITIVE=(0.12, 0.50, 0.26), CAUTION=(0.62, 0.40, 0.00), DANGER=(0.76, 0.20, 0.16),
    PANEL_BG=(0.973, 0.973, 0.965, 0.94), PANEL_EDGE=(0.0, 0.0, 0.0, 0.10), PANEL_SHADOW=(0.0, 0.0, 0.0, 0.20),
    CARD_BG=(0.0, 0.0, 0.0, 0.035), CARD_EDGE_HOT=(0.0, 0.0, 0.0, 0.10),
    CONTROL_BG=(0.0, 0.0, 0.0, 0.06), CONTROL_HOT=(0.0, 0.0, 0.0, 0.11), TRACK=(0.0, 0.0, 0.0, 0.14),
    SEG_PILL=(1.0, 1.0, 1.0, 0.95), FIELD_BG=(1.0, 1.0, 1.0, 0.90),
    RAIL=(0.0, 0.0, 0.0), CHIP_EDGE=(0.0, 0.0, 0.0), ON_FLUX=(1.0, 1.0, 1.0),
    BACKDROP=(0.90, 0.90, 0.885), TEXT_GAMMA=1.0,
)
_DARK = {k: globals()[k] for k in _LIGHT}
_ROLES = {_DARK[k]: k for k in ("FLUX", "FORM", "INK", "MUTED", "FAINT", "POSITIVE", "CAUTION", "DANGER")}
mode = "dark"


def set_mode(name):
    """Use the ``"dark"`` or ``"light"`` colours, for every panel in the process."""
    global mode
    if name != mode:
        globals().update({"dark": _DARK, "light": _LIGHT}[name])
        mode = name


def current(color):
    """The mode's colour for a token imported by value (``from .style import INK``);
    any other colour is returned as is."""
    role = _ROLES.get(tuple(color))
    return globals()[role] if role else color


# --- Motion ---------------------------------------------------------------
# Critically damped springs (anim.Spring). omega ~ 4.5 / settle-time, so
# 18 rad/s settles in ~250 ms, 26 in ~170 ms.
OMEGA_LAYOUT = 18.0   # section expand, tab/segment pill, panel collapse
OMEGA_STATE  = 22.0   # toggle knob, picker open
OMEGA_HOVER  = 30.0   # hover/press highlights

# How often an idle panel re-reads renderer state (live readouts such as
# FPS/sample count, or edits made from user code).
IDLE_POLL_S = 0.25

FONT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "assets", "Fonts")
MARK_FILE = os.path.join(os.path.dirname(FONT_DIR), "Icon", "mark.png")
WORDMARK_FILE = os.path.join(os.path.dirname(MARK_FILE), "wordmark.png")

# Text styles: name -> (family, weight, size_px). family "sans" | "mono".
TEXT_STYLES = {
    "brand":  ("sans", 600, 13.0),
    "title":  ("sans", 600, 12.0),
    "body":   ("sans", 400, 12.0),
    "strong": ("sans", 500, 12.0),
    "small":  ("sans", 400, 11.0),
    "tab":    ("sans", 500, 11.5),
    "mono":   ("mono", 400, 11.0),
    "mono_b": ("mono", 500, 11.0),
}


class Metrics:
    """Pixel metrics at a given ui scale (1.0 = 720-line buffer)."""

    _BASE = dict(
        panel_w=320, pad=10, radius_panel=14, radius_card=10, radius_ctrl=7,
        row_h=22, row_gap=4, section_gap=6, header_h=26, tab_h=24,
        label_w=94, value_w=58, gap=8, card_pad=10, indent=10,
        toggle_w=30, toggle_h=17, knob=12, track_h=3, chip_w=22, chip_h=15,
        picker_sv_h=84, picker_hue_h=10, rail_w=4, shadow=14,
    )

    def __init__(self, scale: float = 1.0):
        self.scale = scale
        for k, v in self._BASE.items():
            setattr(self, k, int(round(v * scale)))


def ui_scale_for(res_h: int) -> float:
    """Scale the panel with the render buffer so it isn't tiny on a 4K buffer.

    Quantised to quarter steps so text sizes stay on a small set of
    rasterised sizes.
    """
    return max(1.0, math.floor(res_h / 720.0 * 4.0 + 0.25) / 4.0)


def mix(a, b, t):
    return tuple(x + (y - x) * t for x, y in zip(a, b))


def mark_color(t):
    """The Ff mark's colour at ``t`` (0..1) across it, as in the icon."""
    return mix(MARK[0], MARK[1], t * t * (3.0 - 2.0 * t))


def wordmark_color(t):
    """The long logo's colour at ``t`` (0..1) along it."""
    at = min(max(t, 0.0), 1.0) * (len(WORDMARK) - 1)
    i = min(int(at), len(WORDMARK) - 2)
    return mix(WORDMARK[i], WORDMARK[i + 1], at - i)


def rgba(c, a=1.0):
    return (c[0], c[1], c[2], a) if len(c) == 3 else (c[0], c[1], c[2], c[3] * a)
