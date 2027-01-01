#!/usr/bin/env python3
"""
test_flow.py — fluidform.physics.flow: liquid flow through a part, drawn on its walls
=====================================================================================

1  Without the solver: one ImportError that names the extra; importing
   fluidform.physics or the module itself loads no solver
2  analyse hands its arguments to streamwise.flow and its result back, untouched
3  show_flow on a made-up answer: a straight-line pressure comes out in the ramp's
   colours on the passage's walls; the outside and the wall beyond the solved box
   keep the part's own material; the range, its unit and NOT settled; a list's
   parts each take their own walls; clear_flow
4  Paint too coarse for a thin wall says so, and the cells it asks for are enough
5  Refusals: an unknown quantity, a result without it, a part that isn't the one solved
6  A real solve (skipped without Streamwise or a GPU): laminar f Re within 3% of 64,
   the same numbers as calling Streamwise directly, painted, and streamlines through it
7  show_lines on a made-up swirl: lines keep to their circles, each stands for an equal
   share of the flow, pulses keep the fluid's pace, starts of one's own, refusals
8  show_slice and show_volume on the same swirl: colours in their places, the metal left
   alone, no film on the part's outer faces, one band of values, clear_view
9  The Flow tab: each control reaches the picture, only the slice follows a drag, the part
   cut at the slice
10 All three on screen (needs a GPU): on the pixels the renderer's own rays meet, hidden by
   metal, not by glass, a slice hiding the line behind it, a cloud as thick as the way
   through it, pulses moving with the clock and nothing else in the picture changed, alike in
   a still, a transparent still and a window, and following an edit to the part

1 to 5 and 7 to 9 need neither Streamwise nor a GPU.

Run:
    python Tests/run_tests.py flow
    python Tests/test_flow.py
"""

import importlib.util
import os
import subprocess
import sys
import types
import warnings

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

import numpy as np

from fluidform.ir import from_scene
from fluidform.physics import flow, stress_ramp
from fluidform.primitives import Box, Cylinder
from fluidform.scene_renderer import Scene
from Tests._checks import check, finish

GREY = (0.6, 0.6, 0.6)


class Answer:
    """A solver's answer with a pressure falling along y: 100 at y = -8 to 0 at y = 8, down a bore of radius r."""

    def __init__(self, r=1.0, x=0.0, settled=True, heat=True):
        y, a = np.meshgrid(np.arange(-8, 8, 0.1) + 0.05, np.arange(0, 2 * np.pi, 0.1 / r))
        y, a = y.ravel(), a.ravel()
        n = np.stack([np.cos(a), 0 * a, np.sin(a)], 1)
        self.settled = settled
        self._walls = dict(at=n * r + np.stack([0 * y + x, y, 0 * y], 1), n=n, area=np.full(len(y), 1e-8),
                           p=100 * (8 - y) / 16, heat=2 * y + 50 if heat else None)

    def walls(self):
        return self._walls


def bored(half=(4, 10, 4), r=1.0, x=0.0):
    part = Box(center=(x, 0, 0), bounds=half, color=GREY)
    part.subtraction(Cylinder(r, 40.0, center=(x, 0, 0)))
    return part


def drawn(part, pts):
    """The colours the renderer gives points of the surface: trilinear in the paint, clamped to its box."""
    from scipy.ndimage import map_coordinates
    q = part.overlay_paint
    img, lo, hi = np.asarray(q.image)[..., 0, :3], np.asarray(q.lo), np.asarray(q.hi)
    at = (np.asarray(pts, float) - lo) / (hi - lo) * (np.array(img.shape[:3]) - 1)
    return np.stack([map_coordinates(img[..., k], at.T, order=1, mode="nearest") for k in range(3)], 1)


def off(got, want):
    return float(np.abs(got - np.asarray(want)).max())


def raises(kind, words, fn):
    try:
        fn()
    except kind as e:
        return all(w in str(e) for w in words)
    return False


def test_missing():
    print("\n1  without the solver")
    code = """
import sys
class Hide:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] == "streamwise": raise ModuleNotFoundError("No module named 'streamwise'", name="streamwise")
sys.meta_path.insert(0, Hide())
import fluidform
print(sorted(m for m in sys.modules if m.startswith(("fluidform.physics", "streamwise"))))
import fluidform.physics
print("fluidform.physics.flow" in sys.modules)
from fluidform.physics import flow
try: flow.analyse(None, 1.0)
except ImportError as e: print(e)
"""
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT,
                       env=dict(os.environ, PYTHONPATH=ROOT), timeout=120)
    out = p.stdout.splitlines()
    check("it ran", p.returncode == 0 and len(out) == 3, p.stderr[-300:] or out)
    out += [""] * 3
    check("import fluidform loads neither physics nor the solver", out[0] == "[]", out[0])
    check("import fluidform.physics leaves flow unloaded", out[1] == "False", out[1])
    check("one clear error, naming the solver and where it is", "needs the Streamwise solver" in out[2] and "https://github.com/ondatum-xyz/Streamwise" in out[2], out[2])


def test_pass_through():
    print("\n2  analyse passes straight through")
    seen, back = [], object()
    fake = types.ModuleType("streamwise")
    fake.flow = lambda *a, **k: (seen.append((a, k)), back)[1]
    old = sys.modules.get("streamwise")
    sys.modules["streamwise"] = fake
    try:
        part = object()
        got = [flow.analyse(part, 3.0, along="y"), flow.analyse(part, mdot=0.1, void=True, across=32)]
    finally:
        if old is None:
            del sys.modules["streamwise"]
        else:
            sys.modules["streamwise"] = old
    check("the arguments as given", seen == [((part, 3.0), {"along": "y"}), ((part, None), {"mdot": 0.1, "void": True, "across": 32})], seen)
    check("the result as it came", got == [back, back])


def test_colours():
    print("\n3  the colours")
    part, answer = bored(), Answer()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        span = flow.show_flow(part, answer, vmin=0, vmax=100)
    y = np.linspace(-7, 7, 29)
    a = np.linspace(0, 6, 29)
    wall = np.stack([np.cos(a), y, np.sin(a)], 1)
    e = off(drawn(part, wall), stress_ramp((8 - y) / 16))
    check("the walls take the ramp's colours", e < 0.05, f"largest error {e:.3f}")
    e = off(drawn(part, [(4, 0, 0), (-4, 5, 2), (0, 10, 3), (3, -10, 0), (0, 3, 4)]), GREY)
    check("the outside keeps its own", e < 1e-6, f"{e:.2g}")
    e = off(drawn(part, [(1, 9.5, 0), (0, -9.5, 1), (0, 9, -1)]), GREY)
    check("so does the passage beyond the solved box", e < 1e-6, f"{e:.2g}")
    check("the range and unit", tuple(span[:4]) == (0.0, 100.0, "Pa", "pressure") and str(span) == "wall pressure: blue 0 to red 100 Pa", span)
    scene = Scene(headless=True, res=(32, 32), objects=[part], build_volume=None)
    check("the scene's materials carry it", from_scene.materials(scene)[0].paint is part.overlay_paint)
    span = flow.show_flow(part, answer)
    check("by default the 1st to 99th percentile", abs(span.low - 1) < 0.5 and abs(span.high - 99) < 0.5, span)
    span = flow.show_flow(part, answer, "heat")
    check("heat, with its own unit", span.unit == "W/m²K" and 34 < span.low < span.high < 66, span)
    rough = Answer()
    rough.walls()["heat"] = 100 * (1 + 0.3 * np.random.default_rng(1).standard_normal(len(rough.walls()["at"])))
    span = flow.show_flow(part, rough, "heat")
    check("heat that jumps from face to face is averaged", 85 < span.low < span.high < 115, span)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        span = flow.show_flow(part, Answer(settled=False))
    check("an unsettled run says so, twice", "NOT settled" in str(span) and any("not settled" in str(x.message) for x in w), span)

    both = Answer()
    far = Answer(x=20.0)
    both._walls = {k: np.concatenate([v, far._walls[k]]) for k, v in both._walls.items()}
    both._walls["p"][len(far._walls["p"]):] += 1000
    one, two = bored(), bored(x=20.0)
    spans = [flow.show_flow(q, both) for q in (one, two)]
    check("each part of a list takes its own walls", spans[0].high < 101 and spans[1].low > 1000, spans)

    void = Cylinder(1.0, 16.0, color=GREY)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        flow.show_flow(void, answer, vmin=0, vmax=100)
    e = off(drawn(void, wall), stress_ramp((8 - y) / 16))
    check("the fluid's own shape is painted too", e < 0.05, f"{e:.3f}")

    flow.clear_flow(part)
    check("clear_flow takes it off", part.overlay_paint is None and from_scene.materials(scene)[0].paint is None)


def test_coarse():
    print("\n4  thin walls")
    part, answer = bored(half=(1.1, 10, 1.1)), Answer()          # 0.1 mm of metal at the thinnest

    def painted(**kw):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            flow.show_flow(part, answer, **kw)
        return [str(x.message) for x in w]
    said = painted(cells=20_000)
    check("coarse paint says so", len(said) == 1 and "too coarse" in said[0] and "cells=" in said[0], said)
    want = int(said[0].split("cells=")[1].split(" ")[0].replace(",", "")) if said else 0
    outside = [(1.1, y, 0.0) for y in np.linspace(-7, 7, 15)]
    bleed = off(drawn(part, outside), GREY)
    check("and it was right to: the outside is stained", bleed > 0.05, f"{bleed:.2f}")
    again = painted(cells=int(want * 1.2))
    clean = off(drawn(part, outside), GREY)
    check("the cells it asks for are enough", not again and clean < 1e-6, f"{want:,} cells, stain {clean:.2g}, {again}")


def test_refusals():
    print("\n5  refusals")
    part = bored()
    check("an unknown quantity", raises(ValueError, ["'speed'", "'pressure'", "'heat'"], lambda: flow.show_flow(part, Answer(), "speed")))
    check("a result without heat", raises(ValueError, ["no wall heat"], lambda: flow.show_flow(part, Answer(heat=False), "heat")))
    check("another part", raises(ValueError, ["changed or moved"], lambda: flow.show_flow(bored(r=2.0), Answer())))
    check("nothing painted by a refusal", getattr(part, "overlay_paint", None) is None)


def test_solve():
    print("\n6  a real solve")
    if importlib.util.find_spec("streamwise") is None:
        print("  [SKIP] Streamwise isn't installed")
        return
    from fluidform.ir import wgsl_run
    if not wgsl_run.available():
        print("  [SKIP] no GPU (wgpu)")
        return
    import streamwise
    from fluidform.openfoam import Fluid
    oil = Fluid("oil", 1000.0, 1e-2, 0.5, 100.0)
    part = Box(center=(0, 0, 0), bounds=(2, 12, 2), color=GREY)
    part.subtraction(Cylinder(1.0, 30.0))
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*matmul")    # numpy 2.2 on Apple's BLAS, spurious
        r = flow.analyse(part, 0.25, fluid=oil, along="y")
        s = streamwise.flow(part, 0.25, fluid=oil, along="y")
    print(f"  {r}")
    a, b = r.at(1.0), r.at(7.0)
    f_re = (a["p"] - b["p"]) / 6e-3 * 2e-3 / (0.5 * 1000 * 0.25 ** 2) * 50
    check("settled, laminar", r.settled and not r.turbulent)
    check("friction x Re within 3% of 64", abs(f_re / 64 - 1) < 0.03, f"{f_re:.2f}")
    check("the same as calling Streamwise directly", abs(r.drop / s.drop - 1) < 1e-3 and abs(r.film / s.film - 1) < 1e-3
          and r.cells == s.cells, f"{r.drop:.3f} and {s.drop:.3f} Pa, {r.film:.2f} and {s.film:.2f} W/m²K")
    lined = types.SimpleNamespace(overlays=[])
    if hasattr(r, "near"):                                   # Streamwise since January 2027
        print(f"  {flow.show_lines(lined, r, count=40)}")
        ends = lined.overlays[0].points[np.append(lined.overlays[0].starts[1:], len(lined.overlays[0].points)) - 1]
        rad = np.hypot(*lined.overlays[0].points[:, [0, 2]].T)
        check("streamlines run from one end to the other, straight once the flow has settled in", (ends[:, 1] > 11.0).mean() > 0.95
              and max(np.ptp(q[y > 0]) for q, y in zip(*(np.split(k, lined.overlays[0].starts[1:]) for k in (rad, lined.overlays[0].points[:, 1])))) < 0.03, f"{(ends[:, 1] > 11.0).mean():.0%}")
    span = flow.show_flow(part, r)
    print(f"  {span}")
    c = drawn(part, [(1, -10, 0), (1, 10, 0), (2, 0, 0)])
    check("red where it enters, blue where it leaves, the outside its own", c[0][0] > 0.7 and c[0][2] < 0.4 and c[1][2] > 0.6
          and c[1][0] < 0.3 and off(c[2], GREY) < 1e-6, np.round(c, 2).tolist())


class Swirl:
    """Flow up a bore of radius 1 with a parabola's profile, turning as it goes: every line is a helix."""
    box, axis, width, speed, settled = ((-1.5, -8, -1.5), (1.5, 8, 1.5)), 1, 2.0, 0.5, True

    def near(self, P):
        P = np.asarray(P, float)
        r2 = P[:, 0] ** 2 + P[:, 2] ** 2
        up = np.maximum(1 - r2, 0)
        return dict(v=np.stack([-0.8 * P[:, 2] * up, up, 0.8 * P[:, 0] * up], 1), p=100 * (8 - P[:, 1]) / 16, warm=r2, gap=1 - np.sqrt(r2))


def test_lines():
    print("\n7  streamlines")
    s = types.SimpleNamespace(overlays=[])
    span = flow.show_lines(s, Swirl(), count=400)
    L = s.overlays[0]
    each = np.split(np.arange(len(L.points)), L.starts[1:])
    rad = np.hypot(L.points[:, 0], L.points[:, 2])
    e = max(np.ptp(rad[i]) for i in each)
    check("every line keeps its distance from the axis", len(L) == 400 and e < 2e-3, f"{len(L)} lines, off by {e:.1e} mm")
    first = np.sort(rad[L.starts])
    share = 1 - (1 - first ** 2) ** 2                         # of the flow, inside that radius
    e = np.abs(share - (np.arange(400) + 0.5) / 400).max()
    check("each stands for an equal share of the flow", e < 0.02, f"{e:.3f}")
    i = each[int(np.argmin(rad[L.starts]))]
    v = np.linalg.norm(Swirl().near(L.points[i])["v"], axis=1)
    want = 1e-3 * np.linalg.norm(np.diff(L.points[i], axis=0), axis=1).sum() / v.mean() * span.slower
    check("pulses keep the fluid's pace, slowed as it says", abs((L.times[i[-1]] - L.times[i[0]]) / want - 1) < 0.01 and L.times[i[0]] == 0)
    check("the range and unit", span.low == 0 and 0.9 < span.high < 1.3 and span.unit == "m/s" and str(span).startswith("speed: blue 0 to red")
          and "times slower than the flow" in str(span), span)
    span = flow.show_lines(s, Swirl(), "pressure", vmin=0, vmax=100, pulses=False)
    e = off(s.overlays[0].colours, stress_ramp((8 - s.overlays[0].points[:, 1]) / 16))
    check("coloured by pressure, without pulses", e < 1e-3 and s.overlays[0].times is None and "slower" not in str(span), f"{e:.1e}")
    flow.show_lines(s, Swirl(), start=[(0.5, 0, 0), (0, 3, -0.2)])
    y = [s.overlays[0].points[i, 1] for i in np.split(np.arange(len(s.overlays[0].points)), s.overlays[0].starts[1:])]
    check("lines through points of one's own, both ways", len(y) == 2 and all(q[0] < -7.8 and q[-1] > 7.8 and (np.diff(q) > 0).all() for q in y))
    kept = s.overlays
    check("refuses an unknown quantity", raises(ValueError, ["'heat'", "'speed'"], lambda: flow.show_lines(s, Swirl(), "heat")))
    check("a result without near()", raises(ValueError, ["update Streamwise"], lambda: flow.show_lines(s, Answer())))
    check("a start in the metal", raises(ValueError, ["in the fluid"], lambda: flow.show_lines(s, Swirl(), start=[(1.2, 0, 0)])))
    check("nothing drawn by a refusal", s.overlays is kept)


def test_fields():
    print("\n8  slices and clouds")
    from fluidform import FieldSlice, FieldVolume, LineSet
    s = types.SimpleNamespace(overlays=[])
    flow.show_lines(s, Swirl(), count=5)
    span = flow.show_slice(s, Swirl(), "pressure", across="z", vmin=0, vmax=100)
    q = [o for o in s.overlays if isinstance(o, FieldSlice)][0]
    rows, cols = q.image.shape[:2]
    at = np.asarray(q.corner) + np.linspace(0, 1, cols)[None, :, None] * np.asarray(q.across) + np.linspace(0, 1, rows)[:, None, None] * np.asarray(q.up)
    a, rad = q.image[..., 3], np.abs(at[..., 0])
    e = off(q.image[a > 0][:, :3], stress_ramp((8 - at[a > 0][:, 1]) / 16))
    check("a slice carries the field's colours in their places", e < 1e-5 and np.abs(at[..., 2]).max() < 1e-9 and span.unit == "Pa", f"{e:.1e}")
    check("the fluid is covered and the metal is left alone", a[rad < 0.95].min() == 1 and a[rad > 1.05].max() == 0)
    check("and it is cropped to the fluid", rad.max() < 1.15 and max(rows, cols) > 5 * min(rows, cols), q.image.shape)
    flow.show_slice(s, Swirl(), across="y", at=[-4, 0, 4])
    kinds = [type(o) for o in s.overlays]
    check("several at once, in place of the last, the lines kept", kinds.count(FieldSlice) == 3 and kinds.count(LineSet) == 1)
    flow.show_slice(s, Swirl(), across=(0, 1, 1), at=1.0)
    q = s.overlays[-1]
    c = np.asarray(q.corner) + np.multiply.outer([0, 1], q.across) + np.multiply.outer([0, 1], q.up)
    check("at a slant", np.abs(c @ (0, 1, 1) / 2 ** 0.5 - 1).max() < 1e-9)

    span = flow.show_volume(s, Swirl(), cells=200_000)
    v = s.overlays[-1]
    axes = [np.linspace(lo, hi, k) for lo, hi, k in zip(v.lo, v.hi, v.values.shape)]
    X, Y, Z = np.meshgrid(*axes, indexing="ij")
    rad = np.hypot(X, Z)
    h = axes[0][1] - axes[0][0]
    mid = np.argmin(rad[:, 0, :].ravel())
    core = v.density[:, 5, :].ravel()[mid] * 2.0
    check("a cloud: thickest in the fast core, none in the metal", isinstance(v, FieldVolume) and v.density[rad > 1 + h].max() == 0
          and v.density.max() <= v.density[:, 5, :].ravel()[mid] * 1.02 and abs(1 - np.exp(-core) - 0.85) < 0.03, f"hides {1 - np.exp(-core):.2f}")
    flow.show_volume(s, Swirl(), between=(0, 0.3), cells=200_000)
    v = s.overlays[-1]
    fast = np.linalg.norm(Swirl().near(np.stack([X, Y, Z], -1).reshape(-1, 3))["v"], axis=1).reshape(X.shape)
    on = v.density > 0
    check("a band of values alone", on[(fast < 0.29) & (rad < 1 - h)].all() and not on[fast > 0.31].any())
    check("refusals", raises(ValueError, ["no fluid on the slice"], lambda: flow.show_slice(s, Swirl(), across="x", at=1.3))
          and raises(ValueError, ["unknown quantity"], lambda: flow.show_volume(s, Swirl(), "heat"))
          and raises(ValueError, ["strength"], lambda: flow.show_volume(s, Swirl(), strength=1.0)))

    class Outer(Swirl):                                       # a box whose sides lie a hair inside the block's own
        box = ((-1.4999, -8, -1.4999), (1.4999, 8, 1.4999))

        def near(self, P):
            q = super().near(P)
            return q | dict(gap=np.maximum(q["gap"], np.abs(np.asarray(P)[:, [0, 2]]).max(1) - 1.5))
    flow.show_volume(s, Outer(), between=(-1, 9), cells=200_000)
    edge = s.overlays[-1].density[0].max()
    flow.show_slice(s, Outer(), across="y")
    img = s.overlays[-2 if isinstance(s.overlays[-1], FieldVolume) else -1].image[..., 3]
    check("no film on the part's outer faces", edge == 0 and img[0].max() == 0 and img[:, 0].max() == 0)
    flow.clear_view(s)
    check("clear_view takes everything off", s.overlays == [])


class Clicks:
    """A stand-in for the panel: each control gives back what ``set`` holds under its label, else what it had."""
    def __init__(self, dragging=False, **set_):
        self.set, self.seen, self.dragging = {k.replace("_", " "): v for k, v in set_.items()}, [], dragging

    def _give(self, label, value):
        self.seen.append(label)
        return self.set.get(label, value)

    def checkbox(self, label, value): return self._give(label, value)
    def slider_float(self, label, value, lo, hi): return self._give(label, value)
    def slider_int(self, label, value, lo, hi): return self._give(label, value)
    def button(self, label): return self._give(label.split(": ")[0], False)
    def text(self, text, color=None): self.seen.append(text)
    def capture(self): return self.dragging


def test_panel():
    print("\n9  the Flow tab")
    from fluidform import FieldSlice, FieldVolume, LineSet
    from fluidform.physics.flow_panel import Sampled, draw_flow
    grid = Sampled.of(Swirl())
    P = np.random.default_rng(1).uniform((-0.6, -7, -0.6), (0.6, 7, 0.6), (4000, 3))
    a, b = Swirl().near(P), grid.near(P)
    e = max(np.abs(a["v"] - b["v"]).max(), np.abs(a["p"] - b["p"]).max() / 100, np.abs(a["gap"] - b["gap"]).max() / 10)
    check("the grid gives back the flow", e < 0.01 and grid.axis == 1, f"{e:.4f}")
    s = types.SimpleNamespace(overlays=[], extra_tabs=[], camera=types.SimpleNamespace(pos=(0, 0, 20)), _scene_dirty=False,
                              slices=[types.SimpleNamespace(data=None, state=0, visuals=1)])
    view = flow.show_panel(s, grid)
    get = lambda kind: next((o for o in s.overlays if isinstance(o, kind)), None)
    check("show_panel adds the tab and draws the lines", s.extra_tabs == ["Flow"] and get(LineSet) is not None and get(FieldSlice) is None)
    kept, state = list(s.overlays), {}
    draw_flow(Clicks(), s, state)
    check("drawing the tab changes nothing by itself", len(kept) == len(s.overlays) and all(p is q for p, q in zip(kept, s.overlays)))
    draw_flow(Clicks(Show_Slice=True, Show_Field=True, Lines=20), s, state)
    check("switches and sliders reach the picture", get(FieldSlice) is not None and get(FieldVolume) is not None and len(get(LineSet).starts) == 20)
    lines, cloud = get(LineSet), get(FieldVolume)
    draw_flow(Clicks(dragging=True, Position=0.3, Lines=50, Strength=0.5), s, state)
    q = get(FieldSlice)
    check("while dragging only the slice follows, coarsely", get(LineSet) is lines and get(FieldVolume) is cloud and abs(q.corner[2] - 0.3) < 1e-6)
    draw_flow(Clicks(), s, state)
    check("and on release all is sharp", get(FieldSlice).image.shape[1] > 1.5 * q.image.shape[1] and len(get(LineSet).starts) == 50 and get(FieldVolume) is not cloud)
    draw_flow(Clicks(Cut_Part_Here=True), s, state)
    c = s.slices[0]
    check("the part is cut at the slice, on the camera's side", c.state == 1 and np.allclose(c.data, (0, 0, 1, 0.3)) and s._scene_dirty)
    view.across, view.at[0] = 0, 0.99
    draw_flow(Clicks(), s, state)
    view.at[0] = 5.0
    draw_flow(Clicks(), s, state)
    gui = Clicks()                                            # the message comes with the panel's next pass
    draw_flow(gui, s, state)
    check("a slice that misses the fluid says so", get(FieldSlice) is None and any("no fluid" in t for t in gui.seen))
    draw_flow(Clicks(Show_Lines=False, Show_Slice=False, Show_Field=False), s, state)
    check("all off", s.overlays == [])
    draw_flow(Clicks(Speed=True), s, state)
    check("another quantity brings its own range", view.quantity == "pressure" and view.high > 50)
    view.quantity = "warm"
    view.auto_range()
    draw_flow(Clicks(Red_At=40.0), s, state)
    gui = Clicks()
    draw_flow(gui, s, state)
    check("temperature is set in % and says of what", abs(view.high - 0.4) < 1e-6 and any("comes in at" in t for t in gui.seen))

    class Gas(Swirl):                                         # a result that names what it has
        fields = {"mach": ("Mach", ""), "pressure": ("pressure", "bar"), "temperature": ("temperature", "K")}

        def near(self, P):
            q = super().near(P)
            return dict(v=q["v"], gap=q["gap"], p=q["p"], mach=2 * np.linalg.norm(q["v"], axis=1), temperature=600 - 100 * q["warm"])
    s.overlays = []
    span = flow.show_slice(s, Gas(), "mach", at=0.0)
    check("a gas is coloured by its Mach number", span.low == 0 and 1.8 < span.high < 2.1 and str(span) == f"Mach: blue 0 to red {span.high:.4g}", span)
    check("by speed as well, and not by what it hasn't got", flow.show_slice(s, Gas()).unit == "m/s"
          and raises(ValueError, ["'warm'", "'temperature'"], lambda: flow.show_slice(s, Gas(), "warm")))
    view = flow.show_panel(s, Gas(), lines=False, slices=True)
    a, b = Gas().near(P), view.flow.near(P)
    first, state = view.quantity, {}
    draw_flow(Clicks(Mach=True), s, state)
    draw_flow(Clicks(Pressure=True), s, state)
    check("and the tab offers what it names", first == "mach" and view.quantity == "temperature" and view.low > 490
          and np.abs(a["temperature"] - b["temperature"]).max() < 1 and not view.error)
    gui = Clicks()
    draw_flow(gui, types.SimpleNamespace(), {})
    check("without a flow it says how to get one", any("show_panel" in t for t in gui.seen))


def test_drawn():
    print("\n10  on screen")
    from fluidform.ir import wgsl_run
    if not wgsl_run.available():
        print("  [SKIP] no GPU (wgpu)")
        return
    from fluidform import Camera, FieldSlice, FieldVolume, LineSet
    part = Box(center=(0, 0, 0), bounds=(2, 2, 2), color=GREY)
    cam = Camera(pos=(3, 5, 14), target=(0, 0, 0))
    scene = Scene(headless=True, res=(320, 200), objects=[part], camera=cam, build_volume=None)
    scene.show_bbox = False

    def shot(*over, **k):
        scene.overlays = list(over)
        return scene.render_image(samples=2, **k)

    def marked(img, base):
        return np.abs(img - base).max(2) > 0.02
    plain = shot()
    red = (1.0, 0.0, 0.0)

    def line(z, **k):
        return LineSet([(-5, 0.7, z), (5, 0.7, z)], [0], red, radius=0.1, **k)
    front = marked(shot(line(4.0, behind=0.0)), plain)
    ws = scene_ws(scene)
    ray = lambda r, c: ws.pixel_ray(cam.pos, cam.target, (320, 200), c, 199 - r)
    miss = []
    for r, c in zip(*np.nonzero(front)):                      # how far the ray of each marked pixel passes from the line
        o, d = ray(r, c)
        n = np.cross(d, (1, 0, 0))
        miss.append(((0, 0.7, 4.0) - o) @ n / np.linalg.norm(n))
    wide = 14 / 1.5 / 200                                     # about a pixel, mm
    check("a line lies where the renderer's rays meet it", len(miss) > 300 and abs(np.mean(miss)) < 0.15 * wide and np.abs(miss).max() < 0.1 + wide,
          f"{len(miss)} pixels, off by {np.mean(miss) / wide:+.2f} of a pixel, at most {np.abs(miss).max():.3f} mm")
    depth, _, _ = ws.trace(cam.pos, cam.target, res=(320, 200), t_max=100.0)
    solid = depth.T[::-1] >= 0
    empty = shot(alpha=True)[..., 3] == 0                     # no sample of these pixels met the box
    back = marked(shot(line(-4.0, behind=0.0)), plain)
    check("metal in front hides it, and only there", back.sum() > 100 and not (back & solid).any(), f"{back.sum()} pixels, {(back & solid).sum()} on the box")
    check("unless some is let through", (marked(shot(line(-4.0, behind=0.3)), plain) & solid).sum() > 50)

    def slab(z):
        img = np.zeros((40, 60, 4))
        img[..., 3], img[:, :30, 2], img[:, 30:, 1] = 1, 1, 1             # blue on the left, green on the right
        return FieldSlice((-3, -1, z), (6, 0, 0), (0, 2, 0), img)
    pic = shot(slab(4.0))
    here = marked(pic, plain)
    hit = [(o + d * ((4.0 - o[2]) / d[2]), pic[r, c]) for r, c in zip(*np.nonzero(here)) for o, d in [ray(r, c)]]
    good = [((q[0] < 0) == (px[2] > px[1])) and abs(q[0]) < 3.06 and abs(q[1]) < 1.06 for q, px in hit if abs(q[0]) > 0.12]
    check("a slice lies in its place, the right way round", len(good) > 2000 and all(good), f"{len(good)} pixels, {len(good) - sum(good)} wrong")
    check("metal hides a slice", not (marked(shot(slab(-4.0)), plain) & solid).any())
    both = shot(slab(4.0), line(3.0, behind=0.0)), shot(slab(4.0), line(5.0, behind=0.0))
    full = np.zeros_like(here)                                # pixels wholly inside the slice
    full[1:-1, 1:-1] = np.all([np.roll(here, k, (0, 1))[1:-1, 1:-1] for k in np.argwhere(np.ones((3, 3))) - 1], 0)
    n = [int((marked(q, pic) & full).sum()) for q in both]
    check("a slice hides the line behind it, not the one in front", n[0] == 0 and n[1] > 100, n)

    n = 21
    fog = FieldVolume((-1, -1, 3), (1, 1, 5), np.ones((n, n, n)), np.full((n, n, n), 0.5), [(0, 0, 1), red])
    thick = shot(fog, alpha=True)[..., 3]
    want = []
    rows, cols = np.nonzero(empty & (thick > 0))
    for r, c in list(zip(rows, cols))[::7]:                   # 1 - exp(-density x the way through the box)
        o, d = ray(r, c)
        a, b = ((-1, -1, 3) - o) / d, ((1, 1, 5) - o) / d
        want.append((1 - np.exp(-0.5 * max(np.maximum(a, b).min() - np.minimum(a, b).max(), 0)), thick[r, c]))
    e = np.abs(np.diff(np.array(want), axis=1)).max() if want else 9.0
    lit = shot(fog)
    check("a cloud is as thick as the way through it", len(want) > 5 and e < 0.03, f"{len(want)} pixels, off by {e:.3f}")
    at = np.unravel_index(np.argmax(np.where(empty, thick, 0)), thick.shape)
    e = np.abs(lit[at] - (plain[at] * (1 - thick[at]) + np.array(red) * thick[at])).max()
    check("in its ramp's colour", e < 0.02 and thick[at] > 0.3, f"{e:.3f} at {thick[at]:.2f}")
    away = FieldVolume((-1, -1, -5), (1, 1, -3), fog.values, fog.density, fog.ramp)
    check("metal hides it", not (marked(shot(away), plain) & solid).any())

    part.material.alpha = 0.2
    glass = shot()
    check("glass hides none of them", all((marked(shot(q), glass) & solid).sum() > 50 for q in (line(-4.0, behind=0.0), slab(-4.0), away)))
    part.material.alpha = 1.0

    run = line(4.0, times=[0.0, 2.0], period=2.0)
    scene.overlay_clock = 0.5
    a = shot(run)
    scene.overlay_clock = 1.5
    b = shot(run)
    head = [int(np.abs(q - (1.0, 0.3, 0.3)).sum(2).min(0).argmin()) for q in (a, b)]
    check("pulses move along a line with the clock", head[1] - head[0] > 80, head)
    check("and nothing else in the picture changes", not (marked(a, b) & ~front).any())
    c = shot(run, alpha=True)
    check("a transparent still keeps it", c[front & empty][:, 3].max() > 0.9 and c[~front & empty][:, 3].max() < 0.1)
    b = shot(run)
    for _ in range(3):
        scene.render()
    taken = scene._viewer.session.samples_per_pixel
    window = scene._viewer.snapshot() / 255.0
    on = front & ~solid
    e = np.abs(window[on] - b[on]).mean()
    check("a window shows the same", e < 0.02, f"{e:.3f}")
    scene.overlay_clock = 0.5
    moved = scene._viewer.snapshot() / 255.0
    check("and moving pulses doesn't restart the render", np.abs(moved - window).max() > 0.2 and scene._viewer.session.samples_per_pixel == taken)
    part.center = (0.0, -3.0, 0.0)                            # the part moves off the line behind it
    scene.overlays = [line(-4.0, behind=0.0)]
    scene.sync_objects_to_gpu()
    scene.render()
    now = scene._viewer.snapshot() / 255.0
    scene.overlays = []
    check("an edit to the part moves what it hides", (marked(now, scene._viewer.snapshot() / 255.0) & solid).sum() > 50)


def scene_ws(scene):
    from fluidform.ir.from_scene import wgsl_inputs
    return wgsl_inputs(scene)[0]


if __name__ == "__main__":
    test_missing()
    test_pass_through()
    test_colours()
    test_coarse()
    test_refusals()
    test_solve()
    test_lines()
    test_fields()
    test_panel()
    test_drawn()
    sys.exit(finish())
