#!/usr/bin/env python3
"""
test_issue135_overhang_colour_bar.py — Issue #135: the Build tab's overhang
colour bar
==========================================================================
The Printability section explained the overlay with three swatches whose
colours were a copy of the overlay kernel's. It now draws a colour bar
sampled from the overlay's own colour function.

1  overhang_ramp: a vertical face is the up/sideways green, the threshold
   is where the overlay jumps to full-strength yellow, a flat ceiling is
   full red
2  The overlay itself (a headless WGSL render of a sphere, alpha 1, over the
   same render without the overlay) paints every pixel the ramp's colour ×
   weight for that pixel's overhang angle: the bar and the viewport can't
   disagree
3  The custom panel's Build tab, overlay on: a colour bar of ramp
   primitives from the first to the last ramp colour, the threshold
   marked and labelled, the ends labelled good / bad; the mark moves when
   the self-supporting angle changes; overlay off, no bar
4  build_tab.py holds no copy of the overlay's colours

Run:
    python Tests/run_tests.py issue135_overhang_colour_bar
    python Tests/test_issue135_overhang_colour_bar.py
"""

import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import taichi as ti

ti.init(arch=ti.cpu, offline_cache=False)

from fluidform.primitives import Sphere
from fluidform.scene_renderer import (OVERHANG_NEAR, OVERHANG_OK, OVERHANG_OVER, BuildVolume, Scene,
                                     overhang_ramp)
from fluidform.controls import build_tab
from fluidform.controls import style as S
from fluidform.controls.anim import Animator
from fluidform.controls.canvas import K_LINE, K_RAMP
from fluidform.controls.panel import Input, Panel
from fluidform.controls.text import Fonts, TextAtlas

PASS = "\033[32mPASS\033[0m"
FAIL = "\033[31mFAIL\033[0m"
_failures = 0


def _assert(cond, label, detail=""):
    global _failures
    if cond:
        print(f"  {PASS} {label}")
    else:
        _failures += 1
        print(f"  {FAIL} {label}  {detail}")


def _near(a, b, tol=1e-4):
    return bool(np.all(np.abs(np.asarray(a, float) - np.asarray(b, float)) <= tol))


def test_ramp():
    print("\n1  overhang_ramp")
    theta = math.radians(45.0)
    n = 91  # one sample per degree
    ramp = overhang_ramp(n, theta)
    _assert(ramp.shape == (n, 4), "(n, 4): rgb and blend weight", f"{ramp.shape}")
    _assert(_near(ramp[0, :3], OVERHANG_OK) and _near(ramp[0, 3], 0.25),
            "a vertical face: the up/sideways green, light tint", f"{ramp[0]}")
    mix = np.array(OVERHANG_OK) + 0.6 * (np.array(OVERHANG_NEAR) - np.array(OVERHANG_OK))
    _assert(_near(ramp[45, :3], mix, 1e-3) and _near(ramp[45, 3], 0.5),
            "at the limit (45°): green 60% of the way to yellow, half strength", f"{ramp[45]}")
    _assert(_near(ramp[46, 3], 1.0) and ramp[46, 0] > 0.95 and ramp[46, 1] > 0.7,
            "just past it: near-yellow at full strength", f"{ramp[46]}")
    _assert(_near(ramp[-1, :3], OVERHANG_OVER) and _near(ramp[-1, 3], 1.0), "a flat ceiling: full red",
            f"{ramp[-1]}")
    _assert(np.all(np.diff(ramp[46:, 1]) <= 1e-6), "past the limit, steadily redder")


def test_overlay_matches_ramp():
    print("\n2  The overlay paints the ramp's colours")
    bv = BuildVolume(center=[0, 0, 0], size=[60, 60, 60], self_supporting_angle_deg=45.0)
    centre = np.array([0.0, 5.0, 0.0])
    scene = Scene(name="test_issue135", res=(64, 64), headless=True, build_volume=bv,
                  objects=[Sphere(center=ti.Vector(centre.tolist()), radius=10.0)])
    scene.show_floor = scene.show_bbox = False
    try:
        from fluidform.ir import wgsl_run
        if not wgsl_run.available():
            raise ImportError
    except Exception:
        print("  [SKIP] wgpu unavailable")
        return scene
    scene.overhang_overlay_alpha = 1.0
    cam_pos, cam_t = np.array([0.0, -30.0, 25.0]), np.array([0.0, 5.0, 0.0])  # from below: lots of overhang
    cam = (tuple(cam_pos), tuple(cam_t))
    scene.show_overhang = True
    tinted = scene.render_image(samples=4, camera=cam, backend="wgsl")
    scene.show_overhang = False
    base = scene.render_image(samples=4, camera=cam, backend="wgsl")      # seeded: the same samples
    scene.show_overhang = True

    # The sphere's hits, analytically, and its normal there. render_image's rows
    # run top first, _rays' j runs up.
    from test_sdf_ir_wgsl_scene import _rays
    W, H = 64, 64
    rd = _rays((W, H), cam_pos, cam_t)
    oc = cam_pos - centre
    b = np.einsum("ij,j->i", rd, oc)
    disc = b * b - (oc @ oc - 100.0)
    idx = np.nonzero(disc > 0.1 * disc.max())[0]            # well inside the silhouette
    p = oc + (-b[idx] - np.sqrt(disc[idx]))[:, None] * rd[idx]
    nrm = p / 10.0
    n_ramp = 4001
    ramp = overhang_ramp(n_ramp, float(bv.self_supporting_angle))
    errs = []
    for k_pix, n_vec in zip(idx, nrm):
        dot = float(n_vec[1])
        if dot >= 0.0:
            continue  # up or sideways: one flat tint, not on the bar
        if abs(abs(dot) - math.sin(bv.self_supporting_angle)) < 0.02:
            continue  # straddles the jump at the limit
        a = math.asin(min(-dot, 1.0))  # overhang angle past vertical
        k = int(round(a / (0.5 * math.pi) * (n_ramp - 1)))
        i, j = k_pix // H, k_pix % H
        row = H - 1 - j
        w = ramp[k, 3]
        want = base[row, i] * (1.0 - w) + ramp[k, :3] * w
        errs.append(float(np.abs(tinted[row, i] - want).max()))
    errs = np.array(errs)
    _assert(len(errs) > 300, "plenty of downward-facing sphere pixels", f"{len(errs)}")
    # Statistical tolerance: the pixel's normal is analytic here but a gradient
    # estimate in the shader, and the colour moves fast near the silhouette.
    _assert(errs.mean() < 0.02 and (errs < 0.1).mean() > 0.97,
            "each is the ramp's colour x weight over the base at its angle (mean < 0.02, 97% within 0.1)",
            f"mean {errs.mean():.4f}, {100 * (errs < 0.1).mean():.1f}% within 0.1")
    return scene


class _Harness:
    def __init__(self):
        fonts = Fonts(1.0)
        self.atlas = TextAtlas(fonts)
        self.panel = Panel(fonts, self.atlas, S.Metrics(1.0), Animator())
        self.t = 100.0

    def frame(self, draw):
        self.t += 1 / 60
        p = self.panel
        p.begin(Input(), self.t, 20, 20, 900, (1280, 900))
        p.header("60 fps")
        p.begin_content(fade_key="t")
        draw(p)
        prims, _ = p.end()
        return prims, p


def test_panel_bar(scene):
    print("\n3  The Build tab's colour bar")
    h = _Harness()
    state = {"printability": True}
    scene.show_overhang = True
    texts = []

    def draw(p):
        orig = p._text

        def rec(x, yc, text, *a, **k):
            texts.append((text, x))
            return orig(x, yc, text, *a, **k)
        p._text = rec
        try:
            build_tab._printability(p, scene, state)
        finally:
            p._text = orig

    prims, p = h.frame(draw)
    ramps = prims[prims[:, 0] == K_RAMP]
    _assert(len(ramps) >= 20, "drawn as a run of ramp segments", f"{len(ramps)}")
    if len(ramps) == 0:
        return
    ramp = overhang_ramp(build_tab._RAMP_SAMPLES, math.radians(45.0))
    first = ramps[np.argmin(ramps[:, 1])]
    last = ramps[np.argmax(ramps[:, 3])]
    _assert(_near(first[6:9], ramp[0, :3], 1e-5) and _near(last[14:17], ramp[-1, :3], 1e-5),
            "from the ramp's first colour to its last", f"{first[6:9]} … {last[14:17]}")
    _assert(np.all(ramps[:, 1] == np.round(ramps[:, 1])) and np.all(ramps[:, 3] == np.round(ramps[:, 3])),
            "segment edges on whole pixels (no seams)")
    bx0, bx1 = float(ramps[:, 1].min()), float(ramps[:, 3].max())
    by0 = float(ramps[:, 2].min())
    words = [t for t, _ in texts]
    for want in ("Self-supporting", "Needs support", "45°", "0°", "90°"):
        _assert(want in words, f"labelled {want!r}", f"{words}")

    def mark_x(prims):
        lines = prims[prims[:, 0] == K_LINE]
        ticks = lines[(lines[:, 14] == lines[:, 16]) & (lines[:, 15] < by0) & (lines[:, 17] > by0)]
        return float(ticks[0, 14]) if len(ticks) else None

    x45 = mark_x(prims)
    _assert(x45 is not None and abs((x45 - bx0) / (bx1 - bx0) - 0.5) < 0.01, "the 45° mark halfway along",
            f"{x45} in [{bx0}, {bx1}]")
    bv = scene.build_volume
    bv.self_supporting_angle_deg, bv.self_supporting_angle = 60.0, math.radians(60.0)
    texts.clear()
    prims, _ = h.frame(draw)
    x60 = mark_x(prims)
    _assert(x60 is not None and abs((x60 - bx0) / (bx1 - bx0) - 60.0 / 90.0) < 0.01,
            "changing the angle to 60° moves the mark two thirds along", f"{x60}")
    _assert("60°" in [t for t, _ in texts], "and relabels it")
    bv.self_supporting_angle_deg, bv.self_supporting_angle = 45.0, math.radians(45.0)

    scene.show_overhang = False
    prims, _ = h.frame(draw)
    _assert(not np.any(prims[:, 0] == K_RAMP), "overlay off: no bar")


def test_no_colour_copy():
    print("\n4  No copy of the overlay's colours in the Build tab")
    src = open(build_tab.__file__).read()
    copies = [c for c in (OVERHANG_OK, OVERHANG_NEAR, OVERHANG_OVER)
              if f"{c[0]:.2f}, {c[1]:.2f}, {c[2]:.2f}" in src]
    _assert(not copies, "build_tab.py doesn't spell them out", f"{copies}")


def main() -> int:
    test_ramp()
    scene = test_overlay_matches_ramp()
    test_panel_bar(scene)
    test_no_colour_copy()
    print(f"\n{'All passed' if _failures == 0 else f'{_failures} failed'}")
    return 1 if _failures else 0


if __name__ == "__main__":
    sys.exit(main())
