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
   the same numbers as calling Streamwise directly, painted

1 to 5 need neither Streamwise nor a GPU.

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
    check("one clear error, naming the extra", 'pip install "fluidform[flow]"' in out[2], out[2])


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
    span = flow.show_flow(part, r)
    print(f"  {span}")
    c = drawn(part, [(1, -10, 0), (1, 10, 0), (2, 0, 0)])
    check("red where it enters, blue where it leaves, the outside its own", c[0][0] > 0.7 and c[0][2] < 0.4 and c[1][2] > 0.6
          and c[1][0] < 0.3 and off(c[2], GREY) < 1e-6, np.round(c, 2).tolist())


if __name__ == "__main__":
    test_missing()
    test_pass_through()
    test_colours()
    test_coarse()
    test_refusals()
    test_solve()
    sys.exit(finish())
