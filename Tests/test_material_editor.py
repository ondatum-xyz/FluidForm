#!/usr/bin/env python3
"""
test_material_editor.py — Tests for the material editor and its f32-epsilon fix.

Covers three areas:

  1. _f32_eq helper correctness — pure-Python, no Taichi kernels.
     Verifies that f32 round-trip noise (the root cause of the 6fps regression)
     is absorbed, while genuine slider moves are still detected.

  2. _draw_material change-detection logic — uses numpy to replicate the exact
     precision loss a Taichi GGUI slider introduces (f64 Python float → f32
     stored inside Taichi → widened back to f64 on read).  Asserts that all 12
     slider comparisons return changed=False when no slider has moved, and
     changed=True when any one slider is meaningfully different.

  3. material_selection flag — headless Scene and mock-renderer ControlsWindow
     tests confirming:
       • pick_callback is None  when material_selection=False (default)
       • pick_callback is bound when material_selection=True
       • "Material" tab absent  when material_selection=False
       • "Material" tab present when material_selection=True
       • Tab ordering is stable (Field < Material < Fluid when all present)

Usage
-----
    python Tests/test_material_editor.py
    python -m pytest Tests/test_material_editor.py -v
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

# Ensure repo root is importable.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# ---------------------------------------------------------------------------
# Taichi must be initialised before any FluidForm import.
# Use CPU arch + no offline cache so this test is fast and self-contained.
# ---------------------------------------------------------------------------
import taichi as ti

ti.init(arch=ti.cpu, offline_cache=False)

from fluidform.controls_window import ControlsWindow  # noqa: E402 — after ti.init
from fluidform.scene_renderer import Scene            # noqa: E402 — after ti.init


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _f32_roundtrip(value: float) -> float:
    """Return *value* after a float64 → float32 → float64 round-trip.

    This is exactly what a Taichi GGUI slider does internally: the Python float
    is stored as f32 and then returned as a Python float again.
    """
    return float(np.float32(value))


def _make_mock_renderer(
    material_selection: bool = False,
    has_field: bool = False,
    fluid_systems=None,
):
    """Lightweight stand-in for Scene, sufficient to construct ControlsWindow."""

    class _Mock:
        pass

    r = _Mock()
    r.material_selection = material_selection
    r.has_field = has_field
    r.fluid_systems = fluid_systems if fluid_systems is not None else []
    return r


# ---------------------------------------------------------------------------
# 1. _f32_eq helper
# ---------------------------------------------------------------------------

class TestF32Eq(unittest.TestCase):
    """Unit-tests for ControlsWindow._f32_eq."""

    def _eq(self, a, b):
        return ControlsWindow._f32_eq(a, b)

    # --- Basic correctness ---

    def test_identical_values_are_equal(self):
        """Exact same float must compare equal."""
        self.assertTrue(self._eq(0.5, 0.5))
        self.assertTrue(self._eq(0.0, 0.0))
        self.assertTrue(self._eq(1.0, 1.0))

    def test_f32_roundtrip_absorbed(self):
        """f64 → f32 → f64 round-trip noise must be hidden by the epsilon.

        This is the exact source of the 6fps regression: a Python float64 stored
        in a Taichi GGUI slider (f32) and read back produces a value that differs
        by up to ~1e-7.  A raw ``!=`` comparison would see these as different
        every frame, triggering sync_objects_to_gpu() + _rt_clear() (and then a BVH rebuild)
        on every render tick.
        """
        for raw in (0.0, 0.25, 0.5, 0.75, 1.0, 0.123456789, 1.5, 3.0, 5.0):
            rt = _f32_roundtrip(raw)
            with self.subTest(raw=raw):
                if rt != raw:
                    # Confirm the bug existed: raw != would have triggered each frame.
                    self.assertNotEqual(rt, raw,
                        "Pre-condition: f32 round-trip should introduce a gap")
                # Our fix must absorb it.
                self.assertTrue(self._eq(rt, raw),
                    f"_f32_eq must treat {rt!r} == {raw!r} (f32 round-trip noise)")

    def test_genuine_change_detected(self):
        """A real slider move (delta >= 0.01) must register as changed."""
        for base in (0.0, 0.5, 1.0):
            for delta in (0.01, 0.05, 0.1, 0.5):
                with self.subTest(base=base, delta=delta):
                    self.assertFalse(self._eq(base + delta, base),
                        f"Change of {delta} from {base} must not be masked")

    def test_symmetric(self):
        """_f32_eq(a, b) must equal _f32_eq(b, a)."""
        pairs = [
            (0.5, _f32_roundtrip(0.5)),
            (0.0, 0.0),
            (1.0, 1.5),
        ]
        for a, b in pairs:
            with self.subTest(a=a, b=b):
                self.assertEqual(self._eq(a, b), self._eq(b, a))

    def test_within_epsilon_boundary(self):
        """_f32_eq uses strict < 1e-6, so:
          - gap < 1e-6  → equal
          - gap = 1e-6  → not equal (strict less-than)
          - gap > 1e-6  → not equal
        """
        base = 0.5
        self.assertTrue(self._eq(base, base + 9e-7))    # inside window → equal
        self.assertFalse(self._eq(base, base + 1e-6))   # at boundary (strict <) → not equal
        self.assertFalse(self._eq(base, base + 2e-6))   # outside window → not equal


# ---------------------------------------------------------------------------
# 2. _draw_material change-detection logic
# ---------------------------------------------------------------------------

class TestMaterialChangeDetection(unittest.TestCase):
    """Verify the 'changed' guard in _draw_material doesn't fire spuriously."""

    # Representative set of 12 material values matching the slider layout:
    # Color R/G/B, Alpha, Metallic, Roughness, IOR, Diffusivity, Emissivity,
    # Radiance R/G/B
    _MATERIAL_VALUES = [0.8, 0.6, 0.4,   # Color R, G, B
                        1.0,              # Alpha
                        0.0,              # Metallic
                        0.5,              # Roughness
                        1.5,              # IOR
                        0.3,              # Diffusivity
                        0.0,              # Emissivity
                        1.0, 0.5, 0.0]   # Radiance R, G, B

    def _compute_changed(self, orig_vals, slider_vals):
        """Replicate the 'changed' expression from _draw_material."""
        eq = ControlsWindow._f32_eq
        return any(not eq(s, v) for s, v in zip(slider_vals, orig_vals))

    def test_f32_roundtrip_does_not_trigger_changed(self):
        """Simulate a full render frame with no slider movement.

        Each stored Python float64 goes through a f32 round-trip (as GGUI
        sliders do) and must NOT be detected as changed.
        """
        orig   = self._MATERIAL_VALUES
        slider = [_f32_roundtrip(v) for v in orig]

        # Pre-condition: the old bug existed — at least one pair differs with !=.
        raw_changed = any(s != v for s, v in zip(slider, orig))
        self.assertTrue(raw_changed,
            "Pre-condition failed: f32 round-trip should make at least one pair differ")

        # Post-fix: the epsilon comparison must suppress the noise.
        self.assertFalse(self._compute_changed(orig, slider),
            "f32 round-trip values must not trigger 'changed' after the epsilon fix")

    def test_single_slider_move_triggers_changed(self):
        """Moving exactly one slider by 0.05 must set changed=True."""
        orig = list(self._MATERIAL_VALUES)
        for i in range(len(orig)):
            slider = [_f32_roundtrip(v) for v in orig]
            slider[i] = _f32_roundtrip(orig[i]) + 0.05
            with self.subTest(slider_index=i):
                self.assertTrue(self._compute_changed(orig, slider),
                    f"Slider {i} moved by 0.05 must be detected as changed")

    def test_all_sliders_at_zero_no_change(self):
        """Edge-case: all sliders at 0.0 with f32 round-trip → no change."""
        orig   = [0.0] * 12
        slider = [_f32_roundtrip(v) for v in orig]
        self.assertFalse(self._compute_changed(orig, slider))

    def test_all_sliders_at_max_no_change(self):
        """Edge-case: all sliders at max values with f32 round-trip → no change."""
        orig   = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 3.0, 1.0, 1.0, 5.0, 5.0, 5.0]
        slider = [_f32_roundtrip(v) for v in orig]
        self.assertFalse(self._compute_changed(orig, slider))


# ---------------------------------------------------------------------------
# 3. material_selection flag — Scene integration
# ---------------------------------------------------------------------------

class TestMaterialSelectionOnScene(unittest.TestCase):
    """Verify material_selection=False/True gates the pick callback."""

    def test_default_is_false(self):
        """material_selection defaults to False — no pick_callback bound."""
        scene = Scene(res=(64, 64), headless=True)
        self.assertFalse(scene.material_selection)
        self.assertIsNone(scene.camera.pick_callback,
            "pick_callback must be None when material_selection=False (default)")

    def test_false_explicitly_no_callback(self):
        """Explicit material_selection=False — pick_callback is None."""
        scene = Scene(res=(64, 64), headless=True, material_selection=False)
        self.assertIsNone(scene.camera.pick_callback)

    def test_true_binds_callback(self):
        """material_selection=True must wire pick_object_at to pick_callback."""
        scene = Scene(res=(64, 64), headless=True, material_selection=True)
        self.assertTrue(scene.material_selection)
        self.assertIsNotNone(scene.camera.pick_callback,
            "pick_callback must be bound when material_selection=True")
        # Bound methods are re-created on every attribute access so `is` always
        # fails.  Compare the underlying function instead.
        self.assertIs(scene.camera.pick_callback.__func__, Scene.pick_object_at,
            "pick_callback must point to Scene.pick_object_at")

    def test_mouse_over_ui_callback_always_bound(self):
        """mouse_over_ui_callback must be bound regardless of material_selection.

        Camera needs this to avoid firing orbit/pan while the cursor is over the
        controls panel — unrelated to material editing.
        """
        for flag in (False, True):
            with self.subTest(material_selection=flag):
                scene = Scene(res=(64, 64), headless=True,
                              material_selection=flag)
                self.assertIsNotNone(scene.camera.mouse_over_ui_callback)


# ---------------------------------------------------------------------------
# 4. material_selection flag — ControlsWindow tab composition
# ---------------------------------------------------------------------------

class TestControlsWindowMaterialTab(unittest.TestCase):
    """Verify 'Material' tab appears iff material_selection is True."""

    def test_absent_when_disabled(self):
        """'Material' must not appear in tabs when material_selection=False."""
        r  = _make_mock_renderer(material_selection=False)
        cw = ControlsWindow(r)
        self.assertNotIn("Material", cw.tabs)

    def test_present_when_enabled(self):
        """'Material' must appear in tabs when material_selection=True."""
        r  = _make_mock_renderer(material_selection=True)
        cw = ControlsWindow(r)
        self.assertIn("Material", cw.tabs)

    def test_absent_by_default_via_getattr(self):
        """Renderer without material_selection attr → Material tab absent.

        Uses getattr fallback — guards against old renderers that pre-date the
        flag.
        """
        class _OldRenderer:
            has_field = False
            fluid_systems = []
            # no material_selection attribute

        cw = ControlsWindow(_OldRenderer())
        self.assertNotIn("Material", cw.tabs)

    def test_tab_ordering_all_present(self):
        """Controls < Slicing < Field < Material < Fluid ordering is preserved."""
        r = _make_mock_renderer(
            material_selection=True,
            has_field=True,
            fluid_systems=[object()],
        )
        cw   = ControlsWindow(r)
        tabs = cw.tabs

        self.assertIn("Material", tabs)
        # Verify relative order
        self.assertLess(tabs.index("Render"),    tabs.index("Slicing"))
        self.assertLess(tabs.index("Slicing"),   tabs.index("Field"))
        self.assertLess(tabs.index("Field"),     tabs.index("Material"))
        self.assertLess(tabs.index("Material"),  tabs.index("Fluid"))

    def test_tab_ordering_no_field(self):
        """Without Field tab: Controls < Slicing < Material < Fluid."""
        r = _make_mock_renderer(
            material_selection=True,
            has_field=False,
            fluid_systems=[object()],
        )
        cw   = ControlsWindow(r)
        tabs = cw.tabs

        self.assertNotIn("Field", tabs)
        self.assertIn("Material", tabs)
        self.assertLess(tabs.index("Slicing"),  tabs.index("Material"))
        self.assertLess(tabs.index("Material"), tabs.index("Fluid"))

    def test_tab_ordering_no_fluid(self):
        """Without Fluid tab: Controls < Slicing < Field < Material."""
        r = _make_mock_renderer(
            material_selection=True,
            has_field=True,
            fluid_systems=[],
        )
        cw   = ControlsWindow(r)
        tabs = cw.tabs

        self.assertNotIn("Fluid", tabs)
        self.assertIn("Material", tabs)
        self.assertLess(tabs.index("Field"), tabs.index("Material"))


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    loader = unittest.TestLoader()
    suite  = unittest.TestSuite()
    for cls in (
        TestF32Eq,
        TestMaterialChangeDetection,
        TestMaterialSelectionOnScene,
        TestControlsWindowMaterialTab,
    ):
        suite.addTests(loader.loadTestsFromTestCase(cls))

    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
