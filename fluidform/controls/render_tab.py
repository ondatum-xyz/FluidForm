"""Render tab — quality, OOB mode, visibility, SDF cache, LOD, camera."""

from .widgets import section


def draw(gui, renderer, state):
    r = renderer

    gui.text(f"FPS: {r._fps:.1f}")

    if section(gui, state, "render_quality", "Render Quality"):
        # Render Quality — single slider from the instant raster preview
        # up to the full progressive multi-bounce path tracer.
        tier_names = ["Reflections", "Ray Traced"]
        current_tier = int(r.render_mode[None])
        new_tier = gui.slider_int("Quality", current_tier, 0, 1)
        if new_tier != current_tier:
            r.set_render_tier(new_tier)
        gui.text(f"Tier: {tier_names[current_tier]}")
        if r.render_mode[None] == 1:
            if not r._rt_compiled:
                gui.text("RT: compiling on first use...")
            else:
                gui.text(f"Samples: {r._rt_frame_count}")

    if section(gui, state, "oob_visibility", "OOB & Visibility"):
        modes = ["Clip", "Red", "On"]
        if gui.button(f"Mode: {modes[r.oob_mode]}"):
            r.oob_mode = (r.oob_mode + 1) % 3

        r.show_overlap = gui.checkbox("Show Overlap", r.show_overlap)
        r.show_bbox = gui.checkbox("Show BBox", r.show_bbox)
        r.show_floor = gui.checkbox("Show Floor", r.show_floor)

        refs = bool(r.show_references[None])
        if gui.checkbox("Show References", refs):
            r.show_references[None] = 1
        else:
            r.show_references[None] = 0

    if section(gui, state, "sdf_cache", "SDF Cache", default_open=False):
        use_cache = bool(r.use_sdf_cache[None])
        new_cache = gui.checkbox("SDF Cache", use_cache)
        if new_cache != use_cache:
            r.use_sdf_cache[None] = int(new_cache)
            if new_cache:
                r.bake_sdf_grid()
            # Grid vs. analytic SDF evaluation is read every march step; RT
            # mode accumulates progressively, so without this a toggle mid-
            # session blends pre-toggle and post-toggle samples (issue #7).
            r._scene_dirty = True

    if section(gui, state, "lattice_lod", "Lattice LOD", default_open=False):
        lod_on = bool(r.lod_enabled[None])
        if gui.checkbox("LOD Enabled", lod_on):
            r.lod_enabled[None] = 1
        else:
            r.lod_enabled[None] = 0
        if lod_on:
            r.lod_factor[None] = gui.slider_float("LOD Factor", float(r.lod_factor[None]), 0.0, 2.0)
            r.lod_near[None] = gui.slider_float("LOD Near", float(r.lod_near[None]), 0.0, 50.0)
            r.lod_far[None] = gui.slider_float("LOD Far", float(r.lod_far[None]), 1.0, 200.0)

    if section(gui, state, "camera", "Camera"):
        if gui.button("Reset Camera"):
            r.camera.reset_camera()
        r.camera.orbit_mode = gui.checkbox("Auto-Orbit", r.camera.orbit_mode)
