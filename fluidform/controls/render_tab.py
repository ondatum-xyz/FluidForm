"""Render tab — quality, OOB mode, visibility, printability, SDF cache, camera."""

import math

import taichi as ti

from .widgets import section, hint, readout, cycle_button, button_row, item_row, legend, slider, f32_eq

# Build directions the Printability section offers (GGUI has no dropdown).
_AXES = [("+Y", (0.0, 1.0, 0.0)), ("-Y", (0.0, -1.0, 0.0)),
         ("+X", (1.0, 0.0, 0.0)), ("-X", (-1.0, 0.0, 0.0)),
         ("+Z", (0.0, 0.0, 1.0)), ("-Z", (0.0, 0.0, -1.0))]
# The overhang overlay's colours (SceneRenderer.apply_overhang_overlay).
_OK, _NEAR, _OVER = (0.10, 0.90, 0.25), (1.00, 0.80, 0.05), (0.95, 0.10, 0.10)


def draw(gui, renderer, state):
    r = renderer
    tier_names = ["Direct", "Ray Traced"]
    current_tier = int(r.render_mode[None])

    if section(gui, state, "render_quality", "Render Quality", summary=tier_names[current_tier]):
        # Render Quality — from the instant raster preview up to the full
        # progressive multi-bounce path tracer.
        new_tier = cycle_button(gui, current_tier, tier_names, prefix="Quality: ")
        if new_tier != current_tier:
            r.set_render_tier(new_tier)
        if current_tier == 1:
            if not r._rt_compiled:
                readout(gui, "RT: compiling on first use...")
            else:
                readout(gui, f"Samples: {r._rt_frame_count}")

    modes = ["Clip", "Red", "On"]
    if section(gui, state, "oob_visibility", "OOB & Visibility", summary=f"OOB {modes[r.oob_mode]}"):
        r.oob_mode = cycle_button(gui, r.oob_mode, modes, prefix="Mode: ")

        r.show_bbox = gui.checkbox("Show BBox", r.show_bbox)
        r.show_floor = gui.checkbox("Show Floor", r.show_floor)
        if r.build_volume is None:
            hint(gui, "No build volume in this scene — both are no-ops", caution=True)

        refs = bool(r.show_references[None])
        new_refs = gui.checkbox("Show References", refs)
        if new_refs != refs:
            r.show_references[None] = int(new_refs)

    _printability(gui, r, state)

    use_cache = bool(r.use_sdf_cache[None])
    if section(gui, state, "sdf_cache", "SDF Cache", default_open=False, summary="On" if use_cache else "Off"):
        new_cache = gui.checkbox("Enabled", use_cache)
        if new_cache != use_cache:
            # Issue #59: go through the persistent property so the choice
            # survives scene edits and render-tier switches (it also resets
            # RT accumulation — issue #7 — and triggers a lazy rebake).
            r.sdf_cache = new_cache

    cam = r.camera
    view = cam.current_view() if hasattr(cam, "current_view") else None
    orbit = bool(cam.orbit_mode)
    if section(gui, state, "camera", "Camera", summary="Orbiting" if orbit else view):
        # Preset views keep the current target and zoom; Top/Bottom are
        # viewed with the front (+Z) of the part toward the bottom of the screen.
        picked = button_row(gui, list(cam.VIEWS), cols=4, active=view)
        if picked is not None:
            cam.set_view(picked)
        cam.orbit_mode = gui.checkbox("Auto-Orbit", cam.orbit_mode)
        if gui.button("Reset Camera"):
            cam.reset_camera()

    if section(gui, state, "shortcuts", "Shortcuts", default_open=False):
        # Camera.update() and the panel's own input handling (controls/window.py,
        # panel.py): keep this list in step with them.
        readout(gui, "Orbit: Drag")
        readout(gui, "Pan: Shift+drag or middle-drag")
        readout(gui, "Zoom: Right-drag")
        readout(gui, "Reset Camera: R")
        readout(gui, "Auto-Orbit: O")
        if getattr(r, "material_selection", False):
            readout(gui, "Select Object: Ctrl+click")
        readout(gui, "Quit: Esc")
        hint(gui, "In this panel")
        readout(gui, "Fine Slider: Shift+drag")
        readout(gui, "Nudge Slider: Hover, then ← →")
        readout(gui, "Type a Value: Click the number")
        readout(gui, "Scroll Panel: ↑ ↓")


def _printability(gui, r, state):
    """Overhang analysis: the build-direction overlay and its settings.

    The overlay is drawn by the Direct tier only, and needs a build volume
    (it supplies the build direction and the self-supporting angle). Both
    prerequisites stay visible as hints rather than hiding the toggle
    (issue #51)."""
    bv = r.build_volume
    on = bool(r.show_overhang)
    if not section(gui, state, "printability", "Printability", default_open=bv is not None,
                   summary="Overhangs on" if on else "Overhangs off"):
        return
    rt = int(r.render_mode[None]) == 1
    new_on = gui.checkbox("Show Overhangs", on)
    if new_on != on:
        r.show_overhang = new_on
        if new_on and rt and bv is not None:
            r.set_render_tier(0)  # the overlay exists in Direct only
            rt = False
    if bv is None:
        hint(gui, "No build volume in this scene, so there's nothing to check against", caution=True)
        return
    if rt:
        hint(gui, "Overhangs show in Direct quality only", caution=on)

    deg = float(bv.self_supporting_angle_deg)
    new_deg = slider(gui, "Max Overhang", deg, 20.0, 70.0, unit="°", digits=0)
    if not f32_eq(new_deg, deg):
        bv.self_supporting_angle_deg = float(new_deg)
        bv.self_supporting_angle = math.radians(float(new_deg))
    hint(gui, "From vertical: a face leaning further than this past vertical needs support")

    alpha = float(r.overhang_overlay_alpha)
    new_alpha = slider(gui, "Opacity", alpha, 0.1, 1.0)
    if not f32_eq(new_alpha, alpha):
        r.overhang_overlay_alpha = float(new_alpha)

    d = bv.build_direction
    current = max(range(len(_AXES)), key=lambda k: sum(a * b for a, b in zip(_AXES[k][1], (d[0], d[1], d[2]))))
    picked = cycle_button(gui, current, [name for name, _ in _AXES], prefix="Build Direction: ")
    if picked != current:
        bv.build_direction = ti.Vector(list(_AXES[picked][1]))

    legend(gui, [("Faces up or sideways", _OK),
                 ("Faces down but prints, yellower near the limit", _NEAR),
                 ("Overhang that needs support, redder when flatter", _OVER)])

    if gui.button("Analyse"):
        _analyse(r)
    report = getattr(r, "printability_report", None)
    if report is not None:
        if report.n_surface_voxels == 0:
            hint(gui, "Nothing to analyse: no checked object in the build volume", caution=True)
        else:
            frac = report.overhang_fraction
            readout(gui, f"Needs Support: {frac * 100:.1f}% of surface" if frac > 0 else "Needs Support: None")
            if frac > 0:
                readout(gui, f"Worst Overhang: {report.max_overhang_angle_deg:.0f}° past the limit")
            readout(gui, f"Part Height: {report.build_height:.1f} mm")
            if r._printability_key != _analysis_key(r):
                hint(gui, "Settings have changed since this analysis", caution=True)
            hint(gui, "Approximate: sampled on a 64³ grid across the build volume."
                      " Faces resting on the bed don't count")

    checked = [bool(getattr(o, "check_overhangs", True)) for o in r.objects]
    if r.objects and section(gui, state, "overhang_objects", "Objects Checked", default_open=False,
                             level=1, summary=f"{sum(checked)} of {len(checked)}"):
        hint(gui, "Leave out parts that aren't printed, like fluids")
        changed = False
        for i, obj in enumerate(r.objects):
            name = getattr(obj, "display_name", None) or getattr(obj, "name", None) or obj.__class__.__name__
            now, _ = item_row(gui, i, name, checked[i])
            if now != checked[i]:
                obj.check_overhangs = now
                changed = True
        if changed:
            r.sync_overhang_mask()


def _analysis_key(r):
    """What a printability analysis depends on, to tell when it's stale."""
    bv = r.build_volume
    d = bv.build_direction
    return (round(float(bv.self_supporting_angle_deg), 3), (float(d[0]), float(d[1]), float(d[2])),
            tuple((bool(getattr(o, "check_overhangs", True)), bool(getattr(o, "enabled", True)))
                  for o in r.objects))


def _analyse(r):
    """Run PrintabilityAnalyser over the checked objects and keep its report
    on the scene. The analyser (its grids are Taichi fields) is made once
    per build volume and reused."""
    from ..Printability import PrintabilityAnalyser
    analyser = getattr(r, "_printability_analyser", None)
    if analyser is None or analyser._bv is not r.build_volume:
        analyser = r._printability_analyser = PrintabilityAnalyser(r)
    r.printability_report = analyser.analyse(checked_only=True)
    r._printability_key = _analysis_key(r)
