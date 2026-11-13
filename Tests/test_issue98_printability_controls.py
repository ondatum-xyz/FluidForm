#!/usr/bin/env python3
"""
test_issue98_printability_controls.py — Issue #98: the Build tab
(printability, printed objects, export) and controls consistency
==========================================================================
Drives the real tab draw() functions against a real headless Scene with a
minimal fake `gui` that records every widget label and text line, and can
override what a widget returns (as if the user changed it).

P1  With no build volume, Show Overhangs is drawn with a caution hint and
    nothing else (there's no angle or direction to set)
P2  The toggle sets Scene.show_overhang; an idle frame changes nothing
P3  Max Overhang round-trips to BuildVolume.self_supporting_angle(_deg)
P4  Opacity writes Scene.overhang_overlay_alpha
P5  Build Direction cycles the build volume's direction through the axes
P6  In Ray Traced mode, turning overhangs on drops to Direct (the overlay
    only exists there); left on in RT, a caution hint says so
P7  Printed Objects: unticking an object sets its `printed` flag and the
    overlay's GPU mask; sync_objects_to_gpu() uploads the flags too
P8  The overlay (WGSL renderer) leaves an unprinted object's pixels alone and
    tints a printed one's
P9  (part 2) The Render tab's Shortcuts section lists the camera and panel
    bindings, with Ctrl+click picking only when the scene enables it
P10 (part 2) Every control label in every tab follows Docs/BRAND.md §4:
    Title Case (small joining words aside)
P11 (part 2) Analyse runs PrintabilityAnalyser on the printed objects and
    shows its readouts; they're flagged stale once a setting changes; with
    nothing printed it says so, and the objects are left enabled
P12 (part 2) Export writes the printed part: STL, STL per material, STEP
    (offered only when the part is plain primitives, a hint otherwise) and
    the scene file (with a note when it can't hold every object); with
    nothing printed it writes nothing and says so
P13 (part 2) Render Quality's Bounces slider: drawn in Ray Traced only,
    writes Scene.rt_max_bounces (not the motion preview's depth), and
    restarts RT accumulation (_scene_dirty) only on a frame that changes it

Run:
    python Tests/run_tests.py issue98_printability_controls
    python Tests/test_issue98_printability_controls.py
"""

import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import taichi as ti

ti.init(arch=ti.cpu, offline_cache=False)

import numpy as np

from fluidform.primitives import Sphere
from fluidform.scene_renderer import Scene, BuildVolume
from fluidform.controls import (build_tab, field_tab, lighting_tab, material_tab, object_tab,
                                reference_tab, render_tab, slicing_tab)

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


class FakeGui:
    """Records every widget call; returns queued overrides or the passed value."""

    def __init__(self):
        self._presses: set[str] = set()
        self._overrides: dict[str, object] = {}
        self.texts: list[str] = []
        self.labels: set[str] = set()

    def press(self, label):
        self._presses.add(label)

    def override(self, label, value):
        self._overrides[label] = value

    def text(self, msg, *a, **k):
        self.texts.append(msg)

    def button(self, label):
        self.labels.add(label)
        return label in self._presses

    def checkbox(self, label, value):
        self.labels.add(label)
        return self._overrides.get(label, value)

    def slider_int(self, label, value, lo, hi):
        self.labels.add(label)
        return self._overrides.get(label, value)

    def slider_float(self, label, value, lo, hi):
        self.labels.add(label)
        return self._overrides.get(label, value)

    def color_edit_3(self, label, value):
        self.labels.add(label)
        return self._overrides.get(label, value)


OPEN = {"printability": True, "printed_objects": True}

# One scene for every test: a Scene per test would spend Taichi's SNode-tree
# budget for nothing. Each test resets what it touches.
_SPHERE = Sphere(radius=1.0, center=[0.0, 0.0, 0.0])
SCENE = Scene(name="test_issue98", res=(32, 32), objects=[_SPHERE], headless=True)
_BV = BuildVolume(center=(0, 0, 0), size=(10, 10, 10))


def _reset(build_volume=True):
    r = SCENE
    r.build_volume = _BV if build_volume else None
    _BV.self_supporting_angle_deg, _BV.self_supporting_angle = 45.0, math.radians(45.0)
    _BV.build_direction = ti.Vector([0.0, 1.0, 0.0])
    r.show_overhang = False
    r.overhang_overlay_alpha = 0.75
    r.render_mode[None] = 0
    _SPHERE.printed = True
    _SPHERE.enabled = True
    r.sync_overhang_mask()
    r.printability_report = None
    return r


def _draw(r, gui):
    build_tab.draw(gui, r, dict(OPEN))


def _row_label():
    name = getattr(_SPHERE, "display_name", None) or getattr(_SPHERE, "name", None) or "Sphere"
    return f"[0] {name}"


def test_p1_no_build_volume():
    print("\n[P1 no build volume]")
    r, gui = _reset(build_volume=False), FakeGui()
    _draw(r, gui)
    _assert("Show Overhangs" in gui.labels, "Show Overhangs is drawn")
    _assert(any("No build volume" in t and "check against" in t for t in gui.texts),
            "caution hint explains why it can't show", f"texts={gui.texts}")
    _assert("Max Overhang" not in gui.labels and "Opacity" not in gui.labels,
            "no angle or strength sliders without a build volume")


def test_p2_toggle():
    print("\n[P2 toggle]")
    r = _reset()
    _draw(r, FakeGui())
    _assert(r.show_overhang is False, "an idle frame leaves overhangs off")
    gui = FakeGui()
    gui.override("Show Overhangs", True)
    _draw(r, gui)
    _assert(r.show_overhang is True, "ticking Show Overhangs sets Scene.show_overhang")
    _draw(r, FakeGui())
    _assert(r.show_overhang is True, "an idle frame leaves it on")


def test_p3_angle_round_trip():
    print("\n[P3 max overhang angle]")
    r = _reset()
    _draw(r, FakeGui())
    _assert(_BV.self_supporting_angle_deg == 45.0, "an idle frame leaves the angle at 45°")
    gui = FakeGui()
    gui.override("Max Overhang", 60.0)
    _draw(r, gui)
    _assert(abs(_BV.self_supporting_angle_deg - 60.0) < 1e-6, "slider writes self_supporting_angle_deg",
            f"{_BV.self_supporting_angle_deg}")
    _assert(abs(_BV.self_supporting_angle - math.radians(60.0)) < 1e-6,
            "and self_supporting_angle (radians), which the overlay reads", f"{_BV.self_supporting_angle}")
    _assert(any("From vertical" in t for t in gui.texts), "the angle's convention is stated")


def test_p4_overlay_strength():
    print("\n[P4 overlay opacity]")
    r = _reset()
    gui = FakeGui()
    gui.override("Opacity", 0.4)
    _draw(r, gui)
    _assert(abs(r.overhang_overlay_alpha - 0.4) < 1e-6, "slider writes overhang_overlay_alpha",
            f"{r.overhang_overlay_alpha}")


def test_p5_build_direction():
    print("\n[P5 build direction]")
    r = _reset()
    gui = FakeGui()
    _draw(r, gui)
    _assert("Build Direction: +Y" in gui.labels, "shows the current direction (+Y)", f"{sorted(gui.labels)}")
    gui = FakeGui()
    gui.press("Build Direction: +Y")
    _draw(r, gui)
    d = _BV.build_direction
    _assert((d[0], d[1], d[2]) == (0.0, -1.0, 0.0), "cycling moves it to -Y", f"{(d[0], d[1], d[2])}")
    gui = FakeGui()
    _draw(r, gui)
    _assert("Build Direction: -Y" in gui.labels, "and the control follows it")


def test_p6_ray_traced_mode():
    print("\n[P6 ray traced mode]")
    r = _reset()
    calls = []
    original = r.set_render_tier
    r.set_render_tier = lambda tier: calls.append(tier)
    try:
        r.render_mode[None] = 1
        gui = FakeGui()
        gui.override("Show Overhangs", True)
        _draw(r, gui)
        _assert(calls == [0], "turning overhangs on in RT drops to Direct", f"calls={calls}")
        _assert(r.show_overhang is True, "and turns them on")
        # Left on in RT (e.g. the user switched back): a caution hint says so.
        gui = FakeGui()
        _draw(r, gui)
        _assert(any("Direct quality only" in t for t in gui.texts), "hint while on in RT",
                f"texts={gui.texts}")
    finally:
        r.set_render_tier = original
        r.render_mode[None] = 0


def test_p7_printed_objects():
    print("\n[P7 printed objects]")
    r = _reset()
    gui = FakeGui()
    _draw(r, gui)
    _assert(_row_label() in gui.labels, "lists each object", f"{sorted(gui.labels)}")
    gui = FakeGui()
    gui.override(_row_label(), False)
    _draw(r, gui)
    _assert(_SPHERE.printed is False, "unticking sets printed = False")
    _assert(int(r.overhang_skip[0]) == 1, "and the GPU mask")
    _SPHERE.printed = True
    r.sync_objects_to_gpu()
    _assert(int(r.overhang_skip[0]) == 0, "sync_objects_to_gpu() uploads the flags too")


def test_p8_overlay_respects_mask():
    print("\n[P8 overlay on the WGSL renderer]")
    try:
        from fluidform.ir import wgsl_run
        if not wgsl_run.available():
            raise ImportError
    except Exception:
        print("  [SKIP] wgpu unavailable")
        return
    r = _reset()
    r.show_floor = r.show_bbox = False
    r.overhang_overlay_alpha = 1.0
    cam = ((0.0, -6.0, 6.0), (0.0, 0.0, 0.0))       # from below: the sphere's underside is an overhang

    def shot():
        return r.render_image(samples=4, camera=cam, backend="wgsl")

    base = shot()
    r.show_overhang = True
    printed = shot()
    _assert(np.abs(printed - base).max() > 0.05, "a printed object is tinted")
    _SPHERE.printed = False
    r.sync_overhang_mask()
    unprinted = shot()
    _assert(np.abs(unprinted - base).max() < 1e-6, "an unprinted object keeps its shaded colour")
    _SPHERE.printed = True
    r.sync_overhang_mask()
    r.show_overhang = False


# A second scene with object picking (and so the Material tab) enabled.
PICK = Scene(name="test_issue98_pick", res=(32, 32), objects=[Sphere(radius=1.0, center=[0.0, 0.0, 0.0])],
             headless=True, material_selection=True)
PICK.picked_object, PICK.picked_object_id = PICK.objects[0], 0


def test_p9_shortcuts():
    print("\n[P9 shortcuts]")
    for scene, picking in ((_reset(), False), (PICK, True)):
        gui = FakeGui()
        render_tab.draw(gui, scene, {"shortcuts": True})
        lines = set(gui.texts)
        for want in ("Orbit: Drag", "Pan: Shift+drag or middle-drag", "Zoom: Right-drag",
                     "Reset Camera: R", "Auto-Orbit: O", "Quit: Esc", "Fine Slider: Shift+drag",
                     "Type a Value: Click the number"):
            _assert(want in lines, f"lists {want!r} (picking {'on' if picking else 'off'})")
        _assert(("Select Object: Ctrl+click" in lines) == picking,
                f"Ctrl+click listed only when picking is on (picking {'on' if picking else 'off'})")
    gui = FakeGui()
    render_tab.draw(gui, _reset(), {})
    _assert(not any(t.startswith("Orbit:") for t in gui.texts), "the section starts collapsed")


_SMALL_WORDS = {"a", "an", "and", "as", "at", "by", "for", "in", "of", "on", "or", "the", "to"}


def _title_case_violations(label):
    """Words of `label` that break Title Case. Cycle buttons ("Quality:
    Direct") are checked on both sides of the colon; a section header's
    disclosure marker is dropped."""
    label = label.lstrip("▾▸ ").strip()
    bad = []
    for part in label.split(": "):
        for k, word in enumerate(part.split()):
            for piece in word.split("-"):
                head = piece.lstrip("([+-±")[:1]
                if not head or not head.isalpha():
                    continue  # numbers, symbols, axis names like "+Y"
                if head.islower() and not (k > 0 and piece in _SMALL_WORDS):
                    bad.append(word)
    return bad


def test_p10_label_grammar():
    print("\n[P10 label grammar]")
    r = _reset()
    import numpy as _np
    r.ref_image_pixels = _np.zeros((8, 8, 3), dtype=_np.float32)
    r.ref_image_w, r.ref_image_h = 8, 8
    labels = set()
    # Every section open, so every control is drawn.
    everything = {k: True for k in ("render_quality", "oob_visibility", "printability", "printed_objects", "export",
                                    "sdf_cache", "camera", "shortcuts", "theme", "key_light", "ambient",
                                    "hdri", "slice_visuals", "slice_parameters", "field_visualization",
                                    "field_influence")}
    try:
        for tab in (render_tab, build_tab, lighting_tab, slicing_tab, object_tab, reference_tab, field_tab):
            gui = FakeGui()
            tab.draw(gui, r, dict(everything))
            labels |= gui.labels
        gui = FakeGui()
        material_tab.draw(gui, PICK, dict(everything))
        labels |= gui.labels
        # Controls drawn only in Ray Traced (Bounces).
        r.render_mode[None] = 1
        gui = FakeGui()
        render_tab.draw(gui, r, dict(everything))
        labels |= gui.labels
    finally:
        r.ref_image_pixels = None
        r.render_mode[None] = 0
    # Object rows are "[index] name": names are the scene author's.
    labels = {l for l in labels if not l.removeprefix("Select ").startswith("[")}
    _assert(len(labels) > 30, "drew the controls of every tab", f"{len(labels)} labels")
    bad = {l: _title_case_violations(l) for l in sorted(labels)}
    bad = {l: w for l, w in bad.items() if w}
    _assert(not bad, "every control label is Title Case", f"{bad}")


def test_p11_analyse():
    print("\n[P11 analyse]")
    r = _reset()
    gui = FakeGui()
    _draw(r, gui)
    _assert("Analyse" in gui.labels and not any(t.startswith("Part Height") for t in gui.texts),
            "Analyse button, no readouts before it's pressed")
    gui = FakeGui()
    gui.press("Analyse")
    _draw(r, gui)
    rep = r.printability_report
    _assert(rep is not None and rep.n_surface_voxels > 0, "pressing it analyses the scene")
    # A unit sphere: 2 tall, its downward cap past 45° about 14.6% of it.
    _assert(abs(rep.build_height - 2.0) < 0.3, "part height is the sphere's (not the build volume's)",
            f"{rep.build_height:.2f}")
    texts = set(gui.texts)
    _assert(any(t.startswith("Needs Support: ") and "% of surface" in t for t in texts),
            "shows the share needing support", f"{texts}")
    _assert(any(t.startswith("Part Height: ") and t.endswith(" mm") for t in texts), "shows the part height")
    _assert(not any("Settings have changed" in t for t in texts), "not stale straight after")
    gui = FakeGui()
    gui.override("Max Overhang", 60.0)
    _draw(r, gui)
    gui = FakeGui()
    _draw(r, gui)
    _assert(any("Settings have changed" in t for t in gui.texts), "stale once the angle changes")

    _SPHERE.printed = False
    gui = FakeGui()
    gui.press("Analyse")
    _draw(r, gui)
    _assert(any("Nothing to analyse" in t for t in gui.texts), "says so when nothing is printed",
            f"{gui.texts}")
    _assert(_SPHERE.enabled is True and r.objects[0] is _SPHERE, "and leaves the objects enabled")
    _reset()


class Blob(Sphere):
    """A custom object type: no STEP solid, not saved in a scene file."""


def test_p12_export():
    print("\n[P12 export]")
    import tempfile
    r = _reset()
    out = tempfile.mkdtemp()
    old_dir, build_tab.EXPORT_DIR = build_tab.EXPORT_DIR, os.path.join(out, "exports")
    try:
        state = {"export": True}
        gui = FakeGui()
        build_tab.draw(gui, r, state)
        for label in ("Resolution: 256", "Export STL", "Export Material STLs", "Export STEP", "Save Scene"):
            _assert(label in gui.labels, f"offers {label!r}", f"{sorted(gui.labels)}")

        def press(label):
            gui = FakeGui()
            gui.press(label)
            build_tab.draw(gui, r, state)
            return state.get("export_msg")

        stem = os.path.join(build_tab.EXPORT_DIR, "test-issue98")
        ok, msg = press("Export STL")
        _assert(ok and os.path.getsize(stem + ".stl") > 0, "Export STL writes exports/<scene>.stl", msg)
        import trimesh
        mesh = trimesh.load(stem + ".stl")
        _assert(mesh.is_watertight and abs(mesh.extents.max() - 2.0) < 0.05,
                "a watertight mesh of the unit sphere", f"extents {mesh.extents}")
        ok, msg = press("Export Material STLs")
        _assert(ok and os.path.exists(stem + "_mat0.stl"), "Export Material STLs writes one file per material (_mat0.stl)", msg)
        ok, msg = press("Export STEP")
        _assert(ok and os.path.getsize(stem + ".step") > 0, "Export STEP writes a .step for plain primitives", msg)
        ok, msg = press("Save Scene")
        _assert(ok and os.path.getsize(stem + ".json") > 0, "Save Scene writes the scene file", msg)

        os.remove(stem + ".stl")
        _SPHERE.printed = False
        ok, msg = press("Export STL")
        _assert(not ok and not os.path.exists(stem + ".stl") and "no printed surface" in msg,
                "with nothing printed, nothing is written and it says so", msg)
        _assert(_SPHERE.enabled, "the unprinted object is enabled again afterwards")
        _SPHERE.printed = True
    finally:
        build_tab.EXPORT_DIR = old_dir

    # A custom object type: STEP isn't offered and the scene file can't hold it.
    gui = FakeGui()
    build_tab.draw(gui, CUSTOM, {"export": True})
    _assert("Export STEP" not in gui.labels and any("STEP needs" in t for t in gui.texts),
            "no STEP button for a custom part, a hint instead", f"{gui.texts}")
    _assert("Save Scene" not in gui.labels and any("can go in a scene file" in t for t in gui.texts),
            "no Save Scene when nothing can be saved, a hint instead", f"{gui.texts}")
    _reset()


def test_p13_bounces():
    print("\n[P13 bounces]")
    r = _reset()
    state = {"render_quality": True}
    bounces, motion = r.rt_max_bounces, r.rt_motion_max_bounces
    try:
        gui = FakeGui()
        render_tab.draw(gui, r, dict(state))
        _assert("Bounces" not in gui.labels, "no Bounces slider in Direct", f"{sorted(gui.labels)}")

        r.render_mode[None] = 1
        r._scene_dirty = False
        gui = FakeGui()
        render_tab.draw(gui, r, dict(state))
        _assert("Bounces" in gui.labels, "Bounces slider in Ray Traced", f"{sorted(gui.labels)}")
        _assert(any("glass" in t for t in gui.texts), "with a hint on what it trades", f"{gui.texts}")
        _assert(not r._scene_dirty and r.rt_max_bounces == bounces, "an idle frame changes nothing")

        gui = FakeGui()
        gui.override("Bounces", 6)
        render_tab.draw(gui, r, dict(state))
        _assert(r.rt_max_bounces == 6, "writes Scene.rt_max_bounces", f"{r.rt_max_bounces}")
        _assert(r._scene_dirty, "a change restarts RT accumulation")
        _assert(r.rt_motion_max_bounces == motion, "leaves the motion preview's depth alone")

        r._scene_dirty = False
        gui = FakeGui()
        render_tab.draw(gui, r, dict(state))
        _assert(not r._scene_dirty, "the next, unchanged frame doesn't restart it again")
    finally:
        r.rt_max_bounces, r.rt_motion_max_bounces = bounces, motion
        r._scene_dirty = False
        r.render_mode[None] = 0


CUSTOM = Scene(name="test_issue98_custom", res=(32, 32), objects=[Blob(radius=1.0, center=[0.0, 0.0, 0.0])],
               headless=True)


if __name__ == "__main__":
    print("=" * 60)
    print("Issue #98: printability controls")
    print("=" * 60)
    test_p1_no_build_volume()
    test_p2_toggle()
    test_p3_angle_round_trip()
    test_p4_overlay_strength()
    test_p5_build_direction()
    test_p6_ray_traced_mode()
    test_p7_printed_objects()
    test_p8_overlay_respects_mask()
    test_p9_shortcuts()
    test_p10_label_grammar()
    test_p11_analyse()
    test_p12_export()
    test_p13_bounces()
    print()
    if _failures:
        print(f"FAILED  {len(_failures)} test(s):")
        for f in _failures:
            print(f"  - {f}")
        sys.exit(1)
    print("All issue #98 printability control tests passed.")
    sys.exit(0)
