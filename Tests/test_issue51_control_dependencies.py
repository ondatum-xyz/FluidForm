#!/usr/bin/env python3
"""
test_issue51_control_dependencies.py — Issue #51 regression: Controls window
hidden-interaction audit.

Background
----------
#51 asked for a pass across all fluidform/controls/ tabs to (1) remove dead
controls that no render path reads, and (2) surface non-obvious dependencies
between controls — either by hiding the dependent control (same-section
prerequisite, the pattern #50 already established for HDRI Exposure) or by
printing a one-line hint (cross-section/cross-tab prerequisite, since hiding
a control there would make it vanish mysteriously).

This test drives the real tab draw() functions against a real headless
Scene with a minimal fake `gui` that records every checkbox()/slider_*()/
button() label and every text() line, and asserts:
  - the two dead controls (Show Overlap, Diffusivity) are no longer drawn
  - each hint appears exactly when its prerequisite is unmet, and
    disappears once the prerequisite is satisfied

Usage
-----
    python Tests/test_issue51_control_dependencies.py
    python -m pytest Tests/test_issue51_control_dependencies.py -v
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import taichi as ti

ti.init(arch=ti.cpu, offline_cache=False)

from fluidform.Primitives import Sphere
from fluidform.SceneRenderer import Scene, BuildVolume
from fluidform.controls import render_tab, lighting_tab, slicing_tab, material_tab, reference_tab, field_tab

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


def _make_scene(**kwargs) -> Scene:
    sphere = Sphere(radius=1.0, center=[0.0, 0.0, 0.0])
    return Scene(name="test_issue51", res=(64, 64), objects=[sphere], headless=True, **kwargs)


class FakeGui:
    """Records every widget call; returns queued overrides or the passed value."""

    def __init__(self):
        self._button_presses: set[str] = set()
        self._overrides: dict[str, object] = {}
        self.texts: list[str] = []
        self.widget_labels: set[str] = set()

    def press(self, label: str):
        self._button_presses.add(label)

    def override(self, label: str, value):
        self._overrides[label] = value

    def text(self, msg, *a, **k):
        self.texts.append(msg)

    def button(self, label):
        self.widget_labels.add(label)
        return label in self._button_presses

    def checkbox(self, label, value):
        self.widget_labels.add(label)
        return self._overrides.get(label, value)

    def slider_int(self, label, value, lo, hi):
        self.widget_labels.add(label)
        return self._overrides.get(label, value)

    def slider_float(self, label, value, lo, hi):
        self.widget_labels.add(label)
        return self._overrides.get(label, value)

    def color_edit_3(self, label, value):
        self.widget_labels.add(label)
        return self._overrides.get(label, value)


def _open(*keys) -> dict:
    return {k: True for k in keys}


# ── Dead controls removed ───────────────────────────────────────────────────

def test_show_overlap_removed():
    print("\n[test_show_overlap_removed]")
    r = _make_scene()
    gui = FakeGui()
    render_tab.draw(gui, r, _open("render_quality", "oob_visibility", "sdf_cache", "lattice_lod", "camera"))
    _assert("Show Overlap" not in gui.widget_labels, "Show Overlap checkbox no longer drawn")
    _assert(not hasattr(r, "show_overlap"), "Scene has no show_overlap attribute")


def test_diffusivity_removed():
    print("\n[test_diffusivity_removed]")
    r = _make_scene(material_selection=True)
    r.picked_object = r.objects[0]
    r.picked_object_id = 0
    gui = FakeGui()
    material_tab.draw(gui, r, {})
    _assert("Diffusivity" not in gui.widget_labels, "Diffusivity slider no longer drawn")


# ── render_tab hints ─────────────────────────────────────────────────────────

def test_render_tab_bbox_floor_hint_without_build_volume():
    print("\n[test_render_tab_bbox_floor_hint_without_build_volume]")
    r = _make_scene()
    gui = FakeGui()
    render_tab.draw(gui, r, _open("render_quality", "oob_visibility"))
    _assert(any("No build volume" in t for t in gui.texts),
            "hints that BBox/Floor are no-ops with no build volume", f"texts={gui.texts}")


def test_render_tab_no_bbox_floor_hint_with_build_volume():
    print("\n[test_render_tab_no_bbox_floor_hint_with_build_volume]")
    r = _make_scene()
    r.build_volume = BuildVolume(center=(0, 0, 0), size=(10, 10, 10))
    gui = FakeGui()
    render_tab.draw(gui, r, _open("render_quality", "oob_visibility"))
    _assert(not any("No build volume" in t for t in gui.texts),
            "no hint once a build volume is present", f"texts={gui.texts}")


def test_render_tab_sdf_cache_lod_reciprocal_hints():
    print("\n[test_render_tab_sdf_cache_lod_reciprocal_hints]")
    r = _make_scene()
    r.use_sdf_cache[None] = 1
    r.lod_enabled[None] = 1
    gui = FakeGui()
    render_tab.draw(gui, r, _open("render_quality", "sdf_cache", "lattice_lod"))
    _assert(any("disables Lattice LOD" in t for t in gui.texts),
            "SDF Cache section warns LOD is disabled by the bake", f"texts={gui.texts}")
    _assert(any("SDF Cache is on above" in t for t in gui.texts),
            "Lattice LOD section warns it has no visible effect", f"texts={gui.texts}")


def test_render_tab_no_cache_lod_hints_when_only_one_active():
    print("\n[test_render_tab_no_cache_lod_hints_when_only_one_active]")
    r = _make_scene()
    r.use_sdf_cache[None] = 0
    r.lod_enabled[None] = 1
    gui = FakeGui()
    render_tab.draw(gui, r, _open("render_quality", "sdf_cache", "lattice_lod"))
    _assert(not any("disables Lattice LOD" in t or "SDF Cache is on above" in t for t in gui.texts),
            "no reciprocal hint when only LOD is on", f"texts={gui.texts}")


def test_render_tab_quality_tier_hint():
    print("\n[test_render_tab_quality_tier_hint]")
    r = _make_scene()
    gui = FakeGui()
    render_tab.draw(gui, r, _open("render_quality"))
    _assert(any("SSAO active" in t for t in gui.texts),
            "Direct tier names what's active/inactive", f"texts={gui.texts}")


# ── lighting_tab hints + reorder ────────────────────────────────────────────

def test_lighting_tab_ssao_tier_hint():
    print("\n[test_lighting_tab_ssao_tier_hint]")
    r = _make_scene()
    r.render_mode[None] = 1  # Ray Traced

    # Reuses this test's Scene (rather than creating another) to also check
    # the Basic/Advanced split (Docs/BRAND.md §6): with Advanced collapsed,
    # the "advanced" section body — and everything nested in it, including
    # the "hdri" section() call itself — never runs, so no widget carrying
    # "HDRI" in its label is drawn. The section() header button is the one
    # unconditional signal that would exist if the nested section had even
    # been reached.
    collapsed_gui = FakeGui()
    lighting_tab.draw(collapsed_gui, r, _open("theme", "background", "key_light", "ambient"))
    _assert("▸ Advanced" in collapsed_gui.widget_labels,
            "Advanced group header is drawn (collapsed)", f"labels={collapsed_gui.widget_labels}")
    _assert(not any("HDRI" in lbl for lbl in collapsed_gui.widget_labels),
            "Advanced controls (e.g. HDRI) stay hidden until Advanced is opened",
            f"labels={collapsed_gui.widget_labels}")

    gui = FakeGui()
    gui.override("Enabled", True)
    lighting_tab.draw(gui, r, _open("advanced", "ssao"))
    _assert(any("only runs in Direct" in t for t in gui.texts),
            "SSAO hints it's inactive outside Direct", f"texts={gui.texts}")


def test_lighting_tab_god_rays_tier_and_light_type_hints():
    print("\n[test_lighting_tab_god_rays_tier_and_light_type_hints]")
    r = _make_scene()
    r.render_mode[None] = 0  # Direct
    r.lights[0].type = 0     # Point, not Directional
    gui = FakeGui()
    gui.override("Enabled", True)
    lighting_tab.draw(gui, r, _open("advanced", "god_rays"))
    _assert(any("only run in Ray Traced" in t for t in gui.texts),
            "God Rays hints it's inactive outside Ray Traced", f"texts={gui.texts}")
    _assert(any("Requires Key Light = Directional" in t for t in gui.texts),
            "God Rays hints Key Light must be Directional", f"texts={gui.texts}")


def test_lighting_tab_god_rays_no_hints_when_satisfied():
    print("\n[test_lighting_tab_god_rays_no_hints_when_satisfied]")
    r = _make_scene()
    r.render_mode[None] = 1  # Ray Traced
    r.lights[0].type = 1     # Directional
    gui = FakeGui()
    gui.override("Enabled", True)
    lighting_tab.draw(gui, r, _open("advanced", "god_rays"))
    _assert(not any("only run in Ray Traced" in t or "Requires Key Light" in t for t in gui.texts),
            "no God Rays hints once tier and light type are both satisfied", f"texts={gui.texts}")


def test_lighting_tab_basic_advanced_order():
    print("\n[test_lighting_tab_basic_advanced_order]")
    # Structural check (Docs/BRAND.md §6, supersedes issue #51's flat
    # Background -> HDRI -> Skylight ordering): Basic sections (Theme,
    # Background, Key Light, Ambient) precede the collapsed Advanced group,
    # and HDRI/SSAO/God Rays/per-light editing all live inside it. Pure
    # source inspection — no Scene needed (the runtime "Advanced starts
    # collapsed" check lives in test_lighting_tab_ssao_tier_hint, reusing
    # that test's Scene rather than adding another one — issue #83).
    import inspect
    src = inspect.getsource(lighting_tab.draw)
    theme_pos = src.index('"theme"')
    bg_pos = src.index('"background"')
    key_light_pos = src.index('"key_light"')
    ambient_pos = src.index('"ambient"')
    advanced_pos = src.index('"advanced"')
    hdri_pos = src.index('"hdri"')
    ssao_pos = src.index('"ssao"')
    god_rays_pos = src.index('"god_rays"')
    all_lights_pos = src.index('"all_lights"')
    _assert(theme_pos < bg_pos < key_light_pos < ambient_pos < advanced_pos,
            "Basic sections ordered Theme -> Background -> Key Light -> Ambient")
    _assert(advanced_pos < hdri_pos < ssao_pos < god_rays_pos < all_lights_pos,
            "HDRI/SSAO/God Rays/All Lights all nested inside Advanced")


# ── slicing_tab hints ────────────────────────────────────────────────────────

def test_slicing_tab_state_off_hint():
    print("\n[test_slicing_tab_state_off_hint]")
    r = _make_scene()
    gui = FakeGui()
    slicing_tab.draw(gui, r, _open("slice_visuals", "slice_parameters"))
    _assert(any("State is Off" in t for t in gui.texts),
            "hints Visuals/Parameters are inert while State is Off", f"texts={gui.texts}")


def test_slicing_tab_no_state_hint_when_active():
    print("\n[test_slicing_tab_no_state_hint_when_active]")
    r = _make_scene()
    r.slices[0].state = 1  # Normal
    gui = FakeGui()
    slicing_tab.draw(gui, r, _open("slice_visuals", "slice_parameters"))
    _assert(not any("State is Off" in t for t in gui.texts),
            "no hint once slice State is active", f"texts={gui.texts}")


def test_slicing_tab_show_field_hidden_without_field():
    print("\n[test_slicing_tab_show_field_hidden_without_field]")
    r = _make_scene()
    _assert(r.has_field is False, "sanity: scene has no field")
    gui = FakeGui()
    slicing_tab.draw(gui, r, _open("slice_visuals"))
    _assert("Show Field" not in gui.widget_labels, "Show Field control hidden when scene has no field")


def test_slicing_tab_sdf_density_hint():
    print("\n[test_slicing_tab_sdf_density_hint]")
    r = _make_scene()
    r.slices[0].visuals = 1  # Show Plane only, Show SDF off
    gui = FakeGui()
    slicing_tab.draw(gui, r, _open("slice_parameters"))
    _assert(any("only affects the Show SDF visual" in t for t in gui.texts),
            "SDF Density hints it only affects Show SDF", f"texts={gui.texts}")


# ── material_tab hints ───────────────────────────────────────────────────────

def test_material_tab_ior_hint_when_opaque():
    print("\n[test_material_tab_ior_hint_when_opaque]")
    r = _make_scene(material_selection=True)
    r.picked_object = r.objects[0]
    r.picked_object_id = 0
    r.objects[0].material.alpha = 1.0
    gui = FakeGui()
    material_tab.draw(gui, r, {})
    _assert(any("Alpha is opaque" in t for t in gui.texts),
            "IOR hints it's a no-op when Alpha is opaque", f"texts={gui.texts}")


def test_material_tab_radiance_hint_when_not_emissive():
    print("\n[test_material_tab_radiance_hint_when_not_emissive]")
    r = _make_scene(material_selection=True)
    r.picked_object = r.objects[0]
    r.picked_object_id = 0
    r.objects[0].material.emissivity = 0.0
    gui = FakeGui()
    material_tab.draw(gui, r, {})
    _assert(any("Emissivity > 0" in t for t in gui.texts),
            "Radiance hints it needs Emissivity > 0", f"texts={gui.texts}")


def test_material_tab_no_object_mentions_object_tab():
    print("\n[test_material_tab_no_object_mentions_object_tab]")
    r = _make_scene(material_selection=True)
    r.picked_object = None
    gui = FakeGui()
    material_tab.draw(gui, r, {})
    _assert(any("Select for Material tab" in t for t in gui.texts),
            "no-selection message points at the Object tab's picker button", f"texts={gui.texts}")


# ── reference_tab hints ──────────────────────────────────────────────────────

def test_reference_tab_hint_when_overlay_off():
    print("\n[test_reference_tab_hint_when_overlay_off]")
    r = _make_scene()
    import numpy as np
    r.ref_image_pixels = np.zeros((8, 8, 3), dtype=np.float32)
    r.ref_image_w, r.ref_image_h = 8, 8
    r.show_ref_image = False
    gui = FakeGui()
    reference_tab.draw(gui, r, {})
    _assert(any("Show overlay is off" in t for t in gui.texts),
            "hints placement controls are inert while overlay is off", f"texts={gui.texts}")


# ── field_tab structure + hints ─────────────────────────────────────────────

def test_field_tab_has_sections():
    print("\n[test_field_tab_has_sections]")
    r = _make_scene()
    r.show_field_volumetric[None] = 0
    r.enable_field_influence[None] = 0
    gui = FakeGui()
    field_tab.draw(gui, r, _open("field_visualization", "field_influence"))
    _assert("Show Volumetric" in gui.widget_labels and "Apply to Geometry" in gui.widget_labels,
            "field_tab still draws its controls under section()")
    _assert(any("Show Volumetric, currently off" in t for t in gui.texts),
            "Viz Density hints it's a no-op while Show Volumetric is off", f"texts={gui.texts}")
    _assert(any("Apply to Geometry is on" in t for t in gui.texts),
            "Influence Strength hints it needs Apply to Geometry", f"texts={gui.texts}")


def main() -> int:
    test_show_overlap_removed()
    test_diffusivity_removed()
    test_render_tab_bbox_floor_hint_without_build_volume()
    test_render_tab_no_bbox_floor_hint_with_build_volume()
    test_render_tab_sdf_cache_lod_reciprocal_hints()
    test_render_tab_no_cache_lod_hints_when_only_one_active()
    test_render_tab_quality_tier_hint()
    test_lighting_tab_ssao_tier_hint()
    test_lighting_tab_god_rays_tier_and_light_type_hints()
    test_lighting_tab_god_rays_no_hints_when_satisfied()
    test_lighting_tab_basic_advanced_order()
    test_slicing_tab_state_off_hint()
    test_slicing_tab_no_state_hint_when_active()
    test_slicing_tab_show_field_hidden_without_field()
    test_slicing_tab_sdf_density_hint()
    test_material_tab_ior_hint_when_opaque()
    test_material_tab_radiance_hint_when_not_emissive()
    test_material_tab_no_object_mentions_object_tab()
    test_reference_tab_hint_when_overlay_off()
    test_field_tab_has_sections()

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
