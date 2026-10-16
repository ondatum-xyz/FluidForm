#!/usr/bin/env python3
"""
test_controls_panel.py — the custom-drawn controls panel (fluidform/controls/).

Covers the parts that don't need a window:

  * Widgets driven with synthetic input (click, drag, typed numeric entry,
    Escape, segmented choice, section toggle) return the right values, and
    return the caller's *own* object when untouched (tabs rely on identity /
    f32_eq to detect "no change").
  * Animation is time-based: the same wall-clock time gives the same
    position whatever the frame rate.
  * An idle ControlsWindow stops running its tab code between idle polls.
  * Draw-list band binning matches a brute-force overlap test.
  * GPU (Taichi CPU backend): the present kernel is bit-identical to
    canvas.set_image's own f32->RGBA8 conversion outside the panel, and the
    rasteriser writes the panel where it was drawn.
  * The CPU loading screen renders a full frame.

Usage
-----
    python Tests/test_controls_panel.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import taichi as ti

ti.init(arch=ti.cpu, offline_cache=False)

from fluidform.controls import style as S
from fluidform.controls.anim import Animator, Spring
from fluidform.controls.canvas import DrawList, NF, bin_bands, UIOverlay, _present, BAND_H
from fluidform.controls.panel import Input, Panel
from fluidform.controls.text import Fonts, TextAtlas
from fluidform.controls import loading

PASS = "\033[32mPASS\033[0m"
FAIL = "\033[31mFAIL\033[0m"
_failures = []


def _assert(cond, name, detail=""):
    if cond:
        print(f"  {PASS}  {name}")
    else:
        msg = f"{name}: {detail}" if detail else name
        print(f"  {FAIL}  {msg}")
        _failures.append(msg)


_FONTS = Fonts(1.0)
RES = (1280, 720)


class Harness:
    """Drives a Panel frame by frame with synthetic input and a fake clock."""

    def __init__(self):
        self.atlas = TextAtlas(_FONTS)
        self.panel = Panel(_FONTS, self.atlas, S.Metrics(1.0), Animator())
        self.t = 100.0
        self.state = {}

    def frame(self, draw, inp=None, dt=1 / 60):
        self.t += dt
        p = self.panel
        p.begin(inp or Input(), self.t, 20, 20, 650, RES)
        p.header("60 fps")
        p.begin_content(fade_key="t")
        out = draw(p)
        prims, bbox = p.end()
        return out, prims, bbox

    def rect(self, kind, label):
        for wid, r in self.panel.rects.items():
            if len(wid) >= 3 and wid[1] == kind and wid[2] == label:
                return r
        raise KeyError((kind, label, list(self.panel.rects)))

    def settle(self, draw, n=60):
        for _ in range(n):
            out = self.frame(draw)[0]
        return out


def click_at(x, y):
    return [Input(x, y, True, True, False, moved=True), Input(x, y, False, False, True)]


def centre(r):
    return (r[0] + r[2]) * 0.5, (r[1] + r[3]) * 0.5


# ── widgets ────────────────────────────────────────────────────────────────

def test_checkbox_click_and_identity():
    print("\n[test_checkbox_click_and_identity]")
    h = Harness()
    val = {"v": False}
    draw = lambda p: p.checkbox("Show Floor", val["v"])
    out = h.settle(draw, 3)
    _assert(out is val["v"], "untouched checkbox returns the caller's object")
    x, y = centre(h.rect("toggle", "Show Floor"))
    results = [h.frame(draw, i)[0] for i in click_at(x, y)]
    _assert(results[-1] is True, "click (press then release on the row) toggles", f"{results}")


def test_fast_click_same_frame():
    print("\n[test_fast_click_same_frame]")
    h = Harness()
    draw = lambda p: p.button("Reset Camera")
    h.settle(draw, 3)
    x, y = centre(h.rect("button", "Reset Camera"))
    out = h.frame(draw, Input(x, y, False, True, True, moved=True))[0]
    _assert(out is True, "press+release between two frames still counts as a click")


def test_slider_drag_identity_and_fine():
    print("\n[test_slider_drag_identity_and_fine]")
    h = Harness()
    cur = {"v": 0.5}

    def draw(p):
        cur["v"] = p.slider_float("Intensity", cur["v"], 0.0, 10.0)
        return cur["v"]

    v0 = cur["v"]
    h.settle(draw, 3)
    _assert(cur["v"] is v0, "untouched slider returns the caller's object")
    r = h.rect("slider", "Intensity")
    m = S.Metrics(1.0)
    tx0 = r[0] + 6
    tx1 = r[2] - 6
    y = (r[1] + r[3]) * 0.5
    x = tx0 + 0.75 * (tx1 - tx0)
    h.frame(draw, Input(x, y, True, True, False, moved=True))
    _assert(abs(cur["v"] - 7.5) < 1e-6, "press on track jumps to the cursor (75% -> 7.5)", f"{cur['v']}")
    # Shift = fine: moving 40 px only moves a tenth as far
    h.frame(draw, Input(x + 40, y, True, False, False, shift=True, moved=True))
    expect = 7.5 + 40 / (tx1 - tx0) * 10.0 * 0.1
    _assert(abs(cur["v"] - expect) < 1e-4, "Shift-drag is 10x finer", f"{cur['v']} vs {expect}")
    h.frame(draw, Input(x + 40, y, False, False, True))
    _assert(h.panel.active is None, "release ends the drag")


def test_numeric_entry_commit_and_cancel():
    print("\n[test_numeric_entry_commit_and_cancel]")
    h = Harness()
    cur = {"v": 1.0}

    def draw(p):
        cur["v"] = p.slider_float("Exposure", cur["v"], 0.0, 4.0, unit="×")

    h.settle(draw, 3)
    vr = None
    for wid, r in h.panel.rects.items():
        if wid[-1] == "value":
            vr = r
    x, y = centre(vr)
    for i in click_at(x, y):
        h.frame(draw, i)
    _assert(h.panel.wants_keyboard, "clicking the value opens a numeric field")
    for k in ["2", ".", "5"]:
        h.frame(draw, Input(x, y, keys=[k]))
    _assert(h.panel.edit["buf"] == "2.5", "typing replaces the selected text", h.panel.edit["buf"])
    h.frame(draw, Input(x, y, keys=["Return"]))
    _assert(abs(cur["v"] - 2.5) < 1e-9 and not h.panel.wants_keyboard, "Return commits", f"{cur['v']}")
    for i in click_at(x, y):
        h.frame(draw, i)
    h.frame(draw, Input(x, y, keys=["9"]))
    h.frame(draw, Input(x, y, keys=["Return"]))
    _assert(abs(cur["v"] - 4.0) < 1e-9, "out-of-range entry clamps to the slider range", f"{cur['v']}")
    for i in click_at(x, y):
        h.frame(draw, i)
    h.frame(draw, Input(x, y, keys=["1", "Escape"]))
    _assert(abs(cur["v"] - 4.0) < 1e-9 and not h.panel.wants_keyboard, "Escape cancels", f"{cur['v']}")


def test_segmented_and_section():
    print("\n[test_segmented_and_section]")
    h = Harness()
    cur = {"i": 0, "open": None}

    def draw(p):
        cur["open"] = p.section(h.state, "q", "Render Quality", True, 0, "Direct")
        if cur["open"]:
            cur["i"] = p.segmented("Quality", cur["i"], ["Direct", "Ray Traced"])

    h.settle(draw, 3)
    seg = [r for wid, r in h.panel.rects.items() if len(wid) > 4 and wid[1] == "seg"]
    _assert(len(seg) == 2, "one hit target per option", f"{len(seg)}")
    x, y = centre(seg[1])
    for i in click_at(x, y):
        h.frame(draw, i)
    _assert(cur["i"] == 1, "clicking an option selects it", f"{cur['i']}")
    hx, hy = centre(h.panel.rects[("__section__", "q")])
    for i in click_at(hx, hy):
        h.frame(draw, i)
    _assert(h.state["q"] is False, "clicking the header collapses the section")
    _assert(cur["open"] is True, "body is still drawn while the collapse animates")
    out_seg = h.frame(draw, Input(x, y, True, True, False, moved=True))
    _assert(h.panel.active is None, "a collapsing body ignores clicks")
    h.settle(draw, 60)
    _assert(cur["open"] is False, "body stops being drawn once fully collapsed")


def test_color_picker_returns_identity_and_edits():
    print("\n[test_color_picker_returns_identity_and_edits]")
    h = Harness()
    cur = {"c": (0.2, 0.4, 0.6)}

    def draw(p):
        cur["c"] = p.color_edit_3("Color", cur["c"])

    c0 = cur["c"]
    h.settle(draw, 3)
    _assert(cur["c"] is c0, "untouched colour returns the caller's tuple")
    x, y = centre(h.rect("color", "Color"))
    for i in click_at(x - 40, y):
        h.frame(draw, i)
    h.settle(draw, 40)
    sv = [r for wid, r in h.panel.rects.items() if wid[-1] == "sv"]
    _assert(len(sv) == 1, "clicking the swatch opens the picker")
    sx0, sy0, sx1, sy1 = sv[0]
    h.frame(draw, Input(sx1 - 1, sy0 + 1, True, True, False, moved=True))
    r, g, b = cur["c"]
    _assert(max(r, g, b) > 0.95 and min(r, g, b) < 0.05,
            "dragging to the top-right of the SV square gives a saturated, bright colour", f"{cur['c']}")


def test_item_row_toggle_and_select():
    print("\n[test_item_row_toggle_and_select]")
    h = Harness()
    cur = {"on": True, "sel": False}

    def draw(p):
        cur["on"], cur["sel"] = p.item_row(3, "Gyroid", cur["on"], selected=False, selectable=True)

    on0 = cur["on"]
    h.settle(draw, 3)
    _assert(cur["on"] is on0 and cur["sel"] is False, "untouched row returns the caller's value, no selection")
    tx, ty = centre(h.rect("item_toggle", "3"))
    for i in click_at(tx, ty):
        h.frame(draw, i)
    _assert(cur["on"] is False and cur["sel"] is False, "clicking the inline toggle disables, doesn't select")
    nx, ny = centre(h.rect("item_name", "3"))
    results = []
    for i in click_at(nx, ny):
        h.frame(draw, i)
        results.append(cur["sel"])
    _assert(results[-1] is True and cur["on"] is False, "clicking the name selects, leaves the toggle alone")

    h2 = Harness()
    out = {}

    def draw2(p):
        out["r"] = p.item_row(0, "Box", True, selectable=False)

    h2.settle(draw2, 3)
    _assert(not any(len(w) > 1 and w[1] == "item_name" for w in h2.panel.rects), "non-selectable rows have no name target")


# ── animation / idle ───────────────────────────────────────────────────────

def test_animation_is_time_based():
    print("\n[test_animation_is_time_based]")

    def run(fps, until):
        # Target changes at t=0 (the frame a click lands on), then frames
        # arrive at the given rate.
        sp = Spring(0.0, S.OMEGA_LAYOUT)
        sp.step(100.0, 0.0)
        t, x = 0.0, 0.0
        n = int(round(until * fps))
        for i in range(1, n + 1):
            x = sp.step(100.0, i / fps)
        return x

    a = run(240, 0.1)
    b = run(10, 0.1)
    _assert(abs(a - b) < 1.0, "same position at 240 fps and 10 fps after 100 ms", f"{a:.2f} vs {b:.2f}")
    c = run(60, 1.0)
    _assert(c == 100.0, "settles exactly on the target", f"{c}")


class _FakeWindow:
    def __init__(self):
        self.pos = (0.9, 0.5)
        self.down = False

    def get_cursor_pos(self):
        return self.pos

    def is_pressed(self, *keys):
        return self.down if keys and keys[0] == ti.ui.LMB else False


class _FakeRenderer:
    has_field = False
    fluid_systems = []
    material_selection = False
    res = RES
    _fps = 60.0

    def __init__(self):
        from fluidform.controls.context import UIContext
        self.window = _FakeWindow()
        self.camera = None
        self._ctx = UIContext(RES)

    def _ui_context(self):
        return self._ctx


def test_idle_panel_stops_drawing():
    print("\n[test_idle_panel_stops_drawing]")
    import time as _time
    from fluidform.controls.window import ControlsWindow
    r = _FakeRenderer()
    cw = ControlsWindow(r)
    cw.current_tab = "(none)"
    for _ in range(200):  # let the open/fade animations settle
        cw.update()
        _time.sleep(0.002)
    n0 = cw.pass_count
    t0 = _time.perf_counter()
    for _ in range(30):
        cw.update()
    elapsed = _time.perf_counter() - t0
    polls = int(elapsed / S.IDLE_POLL_S) + 1
    _assert(cw.pass_count - n0 <= polls,
            "no tab passes between idle polls when nothing moves", f"{cw.pass_count - n0} passes in {elapsed*1e3:.1f} ms")
    r.window.pos = (0.1, 0.9)  # cursor onto the panel
    n1 = cw.pass_count
    cw.update()
    _assert(cw.pass_count == n1 + 1, "pointer activity over the panel triggers a pass")
    _assert(cw.contains(0.1, 0.9), "contains() matches the drawn panel")
    _assert(not cw.contains(0.9, 0.5), "contains() is False away from the panel")


# ── camera views ───────────────────────────────────────────────────────────

class _NoInputWindow:
    def get_events(self, tag=None):
        return []

    def get_cursor_pos(self):
        return None

    def is_pressed(self, *keys):
        return False


def test_camera_preset_views():
    print("\n[test_camera_preset_views]")
    from fluidform.scene_renderer import Camera
    cam = Camera(pos=(10.0, 20.0, 30.0), target=(1.0, 2.0, 3.0))
    dist0 = float(np.linalg.norm(np.array([9.0, 18.0, 27.0])))
    ok = True
    for name, v in Camera.VIEWS.items():
        cam.set_view(name)
        pos = np.array(list(cam.cam.curr_position), float)
        tgt = np.array(list(cam.cam.curr_lookat), float)
        rel = pos - tgt
        d = np.array(v) / np.linalg.norm(v)
        if (abs(np.linalg.norm(rel) - dist0) > 1e-3 or np.linalg.norm(rel / np.linalg.norm(rel) - d) > 1e-4
                or np.linalg.norm(tgt - [1, 2, 3]) > 1e-5 or cam.current_view() != name):
            ok = False
            print("   ", name, rel, cam.current_view())
    _assert(ok, "each view keeps target and distance, and current_view() names it")

    cam.set_view("Top")
    cam._orbit(0.0, 0.0)
    _assert(cam.current_view() == "Top", "a zero orbit drag doesn't pull Top out to the 0.1 rad clamp")
    cam._orbit(0.0, -0.05)
    _assert(cam.current_view() is None, "tilting away leaves the preset")

    w = _NoInputWindow()
    cam.update(w)
    cam.set_view("Front")
    cam.update(w)
    _assert(cam.is_moving, "a preset jump counts as camera motion on the next update (restarts RT)")
    cam.update(w)
    _assert(not cam.is_moving, "...for exactly one update")
    cam.reset_camera()
    cam.update(w)
    _assert(cam.is_moving, "Reset Camera does too")


# ── drawing ────────────────────────────────────────────────────────────────

def test_band_binning_matches_brute_force():
    print("\n[test_band_binning_matches_brute_force]")
    rng = np.random.default_rng(3)
    dl = DrawList()
    for _ in range(300):
        x0, y0 = rng.uniform(0, 600, 2)
        dl.rect(x0, y0, x0 + rng.uniform(1, 90), y0 + rng.uniform(1, 90), (1, 1, 1, 1),
                soft=float(rng.choice([0.0, 8.0])))
    prims = np.asarray(dl.rows, np.float32)
    nb = 720 // BAND_H
    bs, items = bin_bands(prims, nb)
    ok = True
    for b in range(nb):
        got = list(items[bs[b]:bs[b + 1]])
        y_lo, y_hi = b * BAND_H, (b + 1) * BAND_H
        pad = prims[:, 18] + 1.0
        want = [i for i in range(len(prims))
                if prims[i, 2] - pad[i] < y_hi and prims[i, 4] + pad[i] >= y_lo]
        if sorted(got) != sorted(want) or got != sorted(got):
            ok = False
            break
    _assert(ok, "every band lists exactly the overlapping primitives, in painter order")


def test_present_bit_identical_and_raster():
    print("\n[test_present_bit_identical_and_raster]")
    from taichi.ui.staging_buffer import copy_image_f32_to_rgba8
    W, H = 96, 64
    src = ti.Vector.field(3, ti.f32, shape=(W, H))
    src.from_numpy(np.random.default_rng(1).uniform(-0.2, 1.2, (W, H, 3)).astype(np.float32))
    atlas = TextAtlas(_FONTS, size=(256, 64))
    ov = UIOverlay((W, H), atlas)
    dl = DrawList()
    dl.rect(10, 10, 50, 40, (1.0, 0.0, 0.0, 1.0), radius=6)
    prims, bbox = dl.finalize(atlas)
    ov.submit("panel", prims, bbox)
    ov.flush()
    ref = np.zeros((W, H), np.uint32)
    copy_image_f32_to_rgba8(src, ref, 3, False)
    layer = ov._fields[0]
    x0, y0, x1, y1 = ov._bbox
    _present(src, layer, ov._staging, x0, H - y1, x1, H - y0)
    out = ov._staging
    inside = np.zeros((W, H), bool)
    inside[x0:x1, H - y1:H - y0] = True
    _assert(np.array_equal(out[~inside], ref[~inside]), "bit-identical to set_image's conversion outside the panel")
    centre = out[30, H - 1 - 25]
    _assert((centre & 0xFF) == 255 and ((centre >> 8) & 0xFF) == 0,
            "panel pixels are written where the rect was drawn", hex(int(centre)))
    lay = layer.to_numpy()
    _assert(lay[2, H - 1 - 2] == 0, "layer stays clear outside the primitives")


def test_loading_screen_renders():
    print("\n[test_loading_screen_renders]")
    log = [{"message": "Compiling Direct kernel (2/2)", "detail": "RT motion-preview", "progress": 0.5}]
    img = loading.render((320, 200), _FONTS, log, elapsed=1.2)
    _assert(img.shape == (320, 200) and img.dtype == np.uint32, "packed (W, H) uint32 frame")
    _assert(len(np.unique(img)) > 20, "card, text and bar are drawn")


if __name__ == "__main__":
    test_checkbox_click_and_identity()
    test_fast_click_same_frame()
    test_slider_drag_identity_and_fine()
    test_numeric_entry_commit_and_cancel()
    test_segmented_and_section()
    test_color_picker_returns_identity_and_edits()
    test_item_row_toggle_and_select()
    test_animation_is_time_based()
    test_camera_preset_views()
    test_idle_panel_stops_drawing()
    test_band_binning_matches_brute_force()
    test_present_bit_identical_and_raster()
    test_loading_screen_renders()
    print()
    if _failures:
        print(f"{len(_failures)} failure(s)")
        sys.exit(1)
    print("All controls panel tests passed.")
