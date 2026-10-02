#!/usr/bin/env python3
"""
test_controls_scene_dirty.py — Issue #7 regression: slice + SDF-cache
controls must mark _scene_dirty so RT accumulation restarts cleanly.

Background
----------
render()'s Phase 8 scene-change handling only restarts RT progressive
accumulation when Scene._scene_dirty is True (see SceneRenderer.py, "Phase 8:
scene-change handling"). sync_objects_to_gpu() and sync_materials() already
set it. Before this fix, fluidform/controls/slicing_tab.py (slice state,
visuals, position/normal) and the SDF-cache toggle in render_tab.py mutated
renderer state directly without setting the flag — a mid-session change
would silently blend pre-change and post-change RT samples together
(exactly the stale-accumulation-buffer symptom reported in #7, just via the
RT path tracer's accumulator instead of the old raster TAA buffer).

This test drives the real tab draw() functions against a real headless
Scene with a minimal fake `gui` object, and asserts `_scene_dirty` is set
only on frames where a value actually changes — not every frame (which
would defeat RT's progressive accumulation entirely).

Usage
-----
    python Tests/test_controls_scene_dirty.py
    python -m pytest Tests/test_controls_scene_dirty.py -v
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import taichi as ti

ti.init(arch=ti.cpu, offline_cache=False)

from fluidform.Primitives import Sphere
from fluidform.SceneRenderer import Scene
from fluidform.controls import slicing_tab, render_tab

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
    return Scene(name="test_controls_scene_dirty", res=(64, 64), objects=[sphere], headless=True)


class FakeGui:
    """Returns queued values in call order; button presses are one-shot flags."""

    def __init__(self):
        self._button_presses: set[str] = set()
        self._slider_overrides: dict[str, float] = {}

    def press(self, label: str):
        self._button_presses.add(label)

    def override(self, label: str, value):
        self._slider_overrides[label] = value

    def text(self, *a, **k):
        pass

    def button(self, label):
        return label in self._button_presses

    def checkbox(self, label, value):
        return self._slider_overrides.get(label, value)

    def slider_int(self, label, value, lo, hi):
        return self._slider_overrides.get(label, value)

    def slider_float(self, label, value, lo, hi):
        return self._slider_overrides.get(label, value)

    def color_edit_3(self, label, value):
        return self._slider_overrides.get(label, value)


def test_slicing_tab_idle_frame_does_not_mark_dirty():
    print("\n[test_slicing_tab_idle_frame_does_not_mark_dirty]")
    r = _make_scene()
    r._scene_dirty = False
    gui = FakeGui()
    state = {}

    slicing_tab.draw(gui, r, state)

    _assert(not r._scene_dirty, "_scene_dirty stays False when nothing changed")


def test_slicing_tab_state_button_marks_dirty():
    print("\n[test_slicing_tab_state_button_marks_dirty]")
    r = _make_scene()
    r._scene_dirty = False
    gui = FakeGui()
    gui.press("State: Off")
    state = {}

    slicing_tab.draw(gui, r, state)

    _assert(r._scene_dirty, "_scene_dirty set after slice state toggled")
    _assert(r.slices[0].state == 1, "slice state actually advanced", f"got {r.slices[0].state}")


def test_slicing_tab_snap_axis():
    print("\n[test_slicing_tab_snap_axis]")
    for label, want in (("X", (1, 0, 0)), ("Y", (0, 1, 0)), ("Z", (0, 0, 1))):
        r = _make_scene()
        r.slices[0].data = ti.Vector([0.6, 0.0, -0.8, 3.0])
        r._scene_dirty = False
        gui = FakeGui()
        gui.press(label)
        slicing_tab.draw(gui, r, {"slice_parameters": True})
        d = r.slices[0].data
        _assert(tuple(round(float(c), 6) for c in (d.x, d.y, d.z)) == want,
                f"snap {label} sets exact axis normal", f"got {d}")
        _assert(abs(float(d.w) - 3.0) < 1e-6, f"snap {label} keeps position")
        _assert(r._scene_dirty, f"snap {label} marks dirty")


def test_slicing_tab_flip_normal():
    print("\n[test_slicing_tab_flip_normal]")
    r = _make_scene()
    r.slices[0].data = ti.Vector([0.6, 0.0, -0.8, 3.0])
    r.slices[0].state = 1
    r._scene_dirty = False
    gui = FakeGui()
    gui.press("Flip Normal")
    slicing_tab.draw(gui, r, {"slice_parameters": True})
    d = r.slices[0].data
    _assert(abs(d.x + 0.6) < 1e-5 and abs(d.y) < 1e-5 and abs(d.z - 0.8) < 1e-5,
            "flip negates arbitrary normal", f"got {d}")
    _assert(abs(float(d.w) - 3.0) < 1e-6, "flip keeps position")
    _assert(r.slices[0].state == 1, "flip keeps state")
    _assert(r._scene_dirty, "flip marks dirty")


def test_slicing_tab_position_change_marks_dirty():
    print("\n[test_slicing_tab_position_change_marks_dirty]")
    r = _make_scene()
    r._scene_dirty = False
    gui = FakeGui()
    gui.override("Position", r.slices[0].data.w + 1.0)
    state = {}

    slicing_tab.draw(gui, r, state)

    _assert(r._scene_dirty, "_scene_dirty set after slice position changed")


def test_slicing_tab_visuals_change_marks_dirty():
    print("\n[test_slicing_tab_visuals_change_marks_dirty]")
    r = _make_scene()
    r._scene_dirty = False
    gui = FakeGui()
    gui.override("Show SDF", True)
    state = {"slice_visuals": True}

    slicing_tab.draw(gui, r, state)

    _assert(r._scene_dirty, "_scene_dirty set after slice visuals changed")
    _assert(r.slices[0].visuals & 2, "SDF visual bit actually set")


def test_render_tab_sdf_cache_toggle_marks_dirty():
    print("\n[test_render_tab_sdf_cache_toggle_marks_dirty]")
    r = _make_scene()
    r._scene_dirty = False
    gui = FakeGui()
    gui.override("Enabled", True)
    state = {"sdf_cache": True}

    render_tab.draw(gui, r, state)

    _assert(r._scene_dirty, "_scene_dirty set after SDF cache toggled on")
    _assert(bool(r.use_sdf_cache[None]), "use_sdf_cache actually enabled")


def test_render_tab_idle_frame_does_not_mark_dirty():
    print("\n[test_render_tab_idle_frame_does_not_mark_dirty]")
    r = _make_scene()
    r._scene_dirty = False
    gui = FakeGui()
    state = {"sdf_cache": True}

    render_tab.draw(gui, r, state)

    _assert(not r._scene_dirty, "_scene_dirty stays False when SDF cache checkbox untouched")


def main() -> int:
    test_slicing_tab_idle_frame_does_not_mark_dirty()
    test_slicing_tab_state_button_marks_dirty()
    test_slicing_tab_position_change_marks_dirty()
    test_slicing_tab_snap_axis()
    test_slicing_tab_flip_normal()
    test_slicing_tab_visuals_change_marks_dirty()
    test_render_tab_sdf_cache_toggle_marks_dirty()
    test_render_tab_idle_frame_does_not_mark_dirty()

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
