"""Render tab — quality (full or low-resolution look), OOB mode, visibility, SDF cache, camera, shortcuts."""

from .widgets import section, hint, readout, cycle_button, button_row, slider, slider_int


def draw(gui, renderer, state):
    r = renderer

    low = r.render_mode == "low"
    if section(gui, state, "render_quality", "Render Quality", summary="Low resolution" if low else "Path traced"):
        # The window always path traces progressively (a cheap preview while the
        # camera moves); the look picks full path tracing or the low-resolution
        # preview (Scene.render_mode), and the bounces apply to the full look.
        looks = ["Full", "Low"]
        picked = cycle_button(gui, int(low), looks, prefix="Look: ")
        if picked != int(low):
            r.render_mode = "low" if picked == 1 else "full"
            low = picked == 1
        readout(gui, f"Samples: {r._rt_frame_count}")
        if low:
            hint(gui, "Low: opaque and unreflective, direct light only. Settles in a few samples")
        else:
            bounces = int(r.rt_max_bounces)
            new_bounces = slider_int(gui, "Bounces", bounces, 1, 8)
            if new_bounces != bounces:
                r.rt_max_bounces = int(new_bounces)
            hint(gui, "More bounces show more through glass and reflections, but each sample is slower")
            from .. import denoise as dn
            on = bool(r.rt_denoise)
            if dn.available():
                new_on = gui.checkbox("Denoise", on)
                if new_on != on:
                    r.rt_denoise = new_on
                hint(gui, "Cleans up the picture at 16, 32, 64 ... samples and once it settles")
            else:
                hint(gui, "Denoise: pip install 'fluidform[denoise]'", caution=True)

    modes = ["Clip", "Red", "On"]
    if section(gui, state, "oob_visibility", "OOB & Visibility", summary=f"OOB {modes[r.oob_mode]}"):
        r.oob_mode = cycle_button(gui, r.oob_mode, modes, prefix="Mode: ")

        r.show_bbox = gui.checkbox("Show BBox", r.show_bbox)
        r.show_floor = gui.checkbox("Show Floor", r.show_floor)
        if r.build_volume is None:
            hint(gui, "No build volume in this scene — both are no-ops", caution=True)

        refs = bool(r.show_references)
        new_refs = gui.checkbox("Show References", refs)
        if new_refs != refs:
            r.show_references = int(new_refs)

    use_cache = bool(r.use_sdf_cache)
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
        if cam.orbit_mode:
            cam.orbit_speed = slider(gui, "Orbit Speed", cam.orbit_speed, *cam.ORBIT_SPEEDS, unit="×")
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
        readout(gui, "Orbit Speed: Hold O + wheel")
        if getattr(r, "material_selection", False):
            readout(gui, "Select Object: Ctrl+click")
        readout(gui, "Quit: Esc")
        hint(gui, "In this panel")
        readout(gui, "Fine Slider: Shift+drag")
        readout(gui, "Nudge Slider: Hover, then ← →")
        readout(gui, "Type a Value: Click the number")
        readout(gui, "Scroll Panel: ↑ ↓")
