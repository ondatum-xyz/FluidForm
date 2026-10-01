"""Design tokens for the custom-drawn controls panel (Docs/BRAND.md).

Colours are display-referred sRGB floats in 0..1, the same space the
renderer's display buffer is in, so the panel blends straight over the
frame. Metrics are pixels at ui scale 1.0 (a 720-line render buffer);
``Metrics(scale)`` multiplies them for taller buffers.
"""

import math
import os

# --- Brand — the two halves of "FluidForm" -------------------------------
FLUX = (0.24, 0.78, 0.82)  # cyan-teal: active/live/interactive state
FORM = (0.95, 0.68, 0.28)  # warm amber: a held selection (picked object, slice)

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
# surface is a low-alpha white lift on top of it, so the hierarchy reads the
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
TOGGLE_OFF_KNOB = MUTED

# --- Motion ---------------------------------------------------------------
# Critically damped springs (anim.Spring). omega ~ 4.5 / settle-time, so
# 18 rad/s settles in ~250 ms, 26 in ~170 ms.
OMEGA_LAYOUT = 18.0   # section expand, tab/segment pill, panel collapse
OMEGA_STATE  = 22.0   # toggle knob, picker open
OMEGA_HOVER  = 30.0   # hover/press highlights

# How often an idle panel re-reads renderer state (live readouts such as
# FPS/sample count, or edits made from user code).
IDLE_POLL_S = 0.25

FONT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "Assets", "Fonts")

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


def rgba(c, a=1.0):
    return (c[0], c[1], c[2], a) if len(c) == 3 else (c[0], c[1], c[2], c[3] * a)
