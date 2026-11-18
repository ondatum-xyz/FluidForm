#!/usr/bin/env python3
"""
test_issue50_hdri_skylight_ui.py — Issue #50 regression: HDRI/Skylight
Lighting-tab clarity.

Background
----------
Toggling HDRI Enabled appeared to "activate" Skylight Enabled: with no HDRI
texture ever loaded (load_hdri() is code-only, no file picker), hdri_pixels
is all zeros, so the HDRI-on ambient base is pure black — Skylight's
contribution, previously drowned out by the theme's bg_color baseline,
suddenly becomes the only visible ambient term. Skylight was never gated by
HDRI; the confusion was a GUI clarity gap, fixed via a Python-side
Scene._hdri_loaded flag (SceneRenderer.py) and two GUI hints in
fluidform/controls/lighting_tab.py.

This test drives the real lighting_tab.draw() against a real headless Scene
with a minimal fake `gui` that also records text() calls, and checks:
  - _hdri_loaded defaults to False and load_hdri() sets it True
  - the HDRI section is left out until a texture has been loaded (it used
    to show with a warning; October 2026 hides it instead)
  - the Skylight section clarifies that it stacks on top of Background/HDRI

Usage
-----
    python Tests/test_issue50_hdri_skylight_ui.py
    python -m pytest Tests/test_issue50_hdri_skylight_ui.py -v
"""

import sys
import os
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import taichi as ti
ti.init(arch=ti.cpu, offline_cache=False)

import numpy as np

from fluidform.primitives import Sphere
from fluidform.scene_renderer import Scene
from fluidform.controls import lighting_tab

PASS = "\033[32mPASS\033[0m"
FAIL = "\033[31mFAIL\033[0m"

_failures: list[str] = []


def _assert(cond: bool, name: str, detail: str = "") -> None:
    if cond:
        print(f"  {PASS}  {name}")
    else:
        msg = f"{name}: {detail}" if detail else name
        print(f"  {FAIL}  {msg}")
        _failures.append(msg)


def _make_scene() -> Scene:
    sphere = Sphere(radius=1.0, center=[0.0, 0.0, 0.0])
    return Scene(name="test_issue50", res=(64, 64), objects=[sphere], headless=True)


class FakeGui:
    """Returns queued values in call order; records every text() call."""

    def __init__(self):
        self._overrides: dict[str, object] = {}
        self.texts: list[str] = []
        self.labels: list[str] = []

    def override(self, label: str, value):
        self._overrides[label] = value

    def text(self, msg, *a, **k):
        self.texts.append(msg)

    def button(self, label):
        self.labels.append(label)
        return False

    def checkbox(self, label, value):
        self.labels.append(label)
        return self._overrides.get(label, value)

    def slider_int(self, label, value, lo, hi):
        self.labels.append(label)
        return self._overrides.get(label, value)

    def slider_float(self, label, value, lo, hi):
        self.labels.append(label)
        return self._overrides.get(label, value)

    def color_edit_3(self, label, value):
        return self._overrides.get(label, value)


def test_hdri_loaded_flag_defaults_false():
    print("\n[test_hdri_loaded_flag_defaults_false]")
    r = _make_scene()
    _assert(hasattr(r, "_hdri_loaded"), "_hdri_loaded attribute exists")
    _assert(r._hdri_loaded is False, "_hdri_loaded defaults to False")


def test_load_hdri_sets_loaded_flag():
    print("\n[test_load_hdri_sets_loaded_flag]")
    r = _make_scene()
    from PIL import Image
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
        path = f.name
    try:
        img = np.random.randint(0, 255, size=(8, 8, 3), dtype=np.uint8)
        Image.fromarray(img, mode="RGB").save(path)
        r.load_hdri(path)
        _assert(r._hdri_loaded is True, "_hdri_loaded set True after load_hdri()")
    finally:
        os.unlink(path)


def test_hdri_section_hidden_until_loaded():
    """Before load_hdri() the HDRI toggle could only blacken the background,
    so the Lighting tab leaves the section out until a texture is loaded."""
    print("\n[test_hdri_section_hidden_until_loaded]")
    r = _make_scene()
    gui = FakeGui()
    lighting_tab.draw(gui, r, {"hdri": True})
    _assert(not any("HDRI" in l for l in gui.labels),
            "no HDRI section before load_hdri()", f"labels={gui.labels}")


def test_hdri_section_shown_once_loaded():
    print("\n[test_hdri_section_shown_once_loaded]")
    r = _make_scene()
    r.hdri_enabled[None] = 1
    r._hdri_loaded = True
    gui = FakeGui()
    lighting_tab.draw(gui, r, {"hdri": True})
    _assert(any("HDRI" in l for l in gui.labels), "HDRI section drawn once loaded",
            f"labels={gui.labels}")
    _assert("Exposure" in gui.labels, "Exposure slider drawn when HDRI is enabled",
            f"labels={gui.labels}")


def test_skylight_section_clarifies_stacking():
    print("\n[test_skylight_section_clarifies_stacking]")
    r = _make_scene()
    r.skylight_enabled[None] = 1
    gui = FakeGui()
    state = {}  # skylight section defaults to open

    lighting_tab.draw(gui, r, state)

    # issue #255: the skylight lights the scene with the light environment, not the backdrop
    clarified = any("light environment" in t for t in gui.texts)
    _assert(clarified, "Skylight section says it stacks on the light environment",
            f"texts={gui.texts}")


def main() -> int:
    test_hdri_loaded_flag_defaults_false()
    test_load_hdri_sets_loaded_flag()
    test_hdri_section_hidden_until_loaded()
    test_hdri_section_shown_once_loaded()
    test_skylight_section_clarifies_stacking()

    print()
    if _failures:
        print(f"FAILED: {len(_failures)} test(s) failed:")
        for f in _failures:
            print(f"  - {f}")
        return 1
    else:
        print("All tests passed.")
        return 0


if __name__ == "__main__":
    sys.exit(main())
