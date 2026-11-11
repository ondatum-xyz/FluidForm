"""Render tab — quality, OOB mode, visibility, SDF cache, camera, shortcuts."""

from .widgets import section, hint, readout, cycle_button, button_row, slider_int


def draw(gui, renderer, state):
    r = renderer
    tier_names = ["Direct", "Ray Traced"]
    wgsl = getattr(r, "_viewer", None) is not None
    current_tier = 1 if wgsl else int(r.render_mode[None])

    if wgsl and section(gui, state, "render_quality", "Render Quality", summary="Path traced"):
        # The WGSL window always path traces progressively (a cheap preview while the
        # camera moves), so there is no tier to pick; the bounces still apply.
        readout(gui, f"Samples: {r._rt_frame_count}")
        bounces = int(r.rt_max_bounces)
        new_bounces = slider_int(gui, "Bounces", bounces, 1, 8)
        if new_bounces != bounces:
            r.rt_max_bounces = int(new_bounces)
        hint(gui, "More bounces show more through glass and reflections, but each sample is slower")
    elif not wgsl and section(gui, state, "render_quality", "Render Quality", summary=tier_names[current_tier]):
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
            # Path depth of the still-frame pass (bounce 0 is the primary
            # hit). A runtime kernel argument, so no recompile; the motion
            # preview keeps its own rt_motion_max_bounces.
            bounces = int(r.rt_max_bounces)
            new_bounces = slider_int(gui, "Bounces", bounces, 1, 8)
            if new_bounces != bounces:
                r.rt_max_bounces = int(new_bounces)
                r._scene_dirty = True  # restart accumulation at the new depth
            hint(gui, "More bounces show more through glass and reflections, but each sample is slower")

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
