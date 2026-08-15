"""Render tab — quality, OOB mode, visibility, SDF cache, LOD, camera."""

from .widgets import section, hint, readout


def draw(gui, renderer, state):
    r = renderer

    readout(gui, f"FPS: {r._fps:.1f}")

    if section(gui, state, "render_quality", "Render Quality"):
        # Render Quality — single slider from the instant raster preview
        # up to the full progressive multi-bounce path tracer.
        tier_names = ["Direct", "Ray Traced"]
        current_tier = int(r.render_mode[None])
        new_tier = gui.slider_int("Quality", current_tier, 0, 1)
        if new_tier != current_tier:
            r.set_render_tier(new_tier)
        readout(gui, f"Tier: {tier_names[current_tier]}")
        if r.render_mode[None] == 1:
            if not r._rt_compiled:
                readout(gui, "RT: compiling on first use...")
            else:
                readout(gui, f"Samples: {r._rt_frame_count}")
        # SSAO (Lighting tab) only runs in Direct; God Rays (Lighting
        # tab) only runs in Ray Traced — see SceneRenderer.render().
        if current_tier == 0:
            hint(gui, "SSAO active here; God Rays inactive in Direct")
            r.q0_light_scale = gui.slider_float(
                "Direct Light", float(r.q0_light_scale), 0.0, 2.0)
            r.q0_ambient_scale = gui.slider_float(
                "Ambient", float(r.q0_ambient_scale), 0.0, 2.0)
        else:
            hint(gui, "God Rays active here; SSAO inactive in Ray Traced")

    if section(gui, state, "oob_visibility", "OOB & Visibility"):
        modes = ["Clip", "Red", "On"]
        if gui.button(f"Mode: {modes[r.oob_mode]}"):
            r.oob_mode = (r.oob_mode + 1) % 3

        r.show_bbox = gui.checkbox("Show BBox", r.show_bbox)
        r.show_floor = gui.checkbox("Show Floor", r.show_floor)
        if r.build_volume is None:
            hint(gui, "No build volume in this scene — both are no-ops", caution=True)

        refs = bool(r.show_references[None])
        if gui.checkbox("Show References", refs):
            r.show_references[None] = 1
        else:
            r.show_references[None] = 0

    if section(gui, state, "sdf_cache", "SDF Cache", default_open=False):
        use_cache = bool(r.use_sdf_cache[None])
        new_cache = gui.checkbox("Enabled", use_cache)
        if new_cache != use_cache:
            # Issue #59: go through the persistent property so the choice
            # survives scene edits and render-tier switches (it also resets
            # RT accumulation — issue #7 — and triggers a lazy rebake).
            r.sdf_cache = new_cache
        if new_cache and bool(r.lod_enabled[None]):
            hint(gui, "Bake uses d_total=0, which disables Lattice LOD below", caution=True)

    if section(gui, state, "lattice_lod", "Lattice LOD", default_open=False):
        lod_on = bool(r.lod_enabled[None])
        if gui.checkbox("Enabled", lod_on):
            r.lod_enabled[None] = 1
        else:
            r.lod_enabled[None] = 0
        if lod_on:
            r.lod_factor[None] = gui.slider_float("Factor", float(r.lod_factor[None]), 0.0, 2.0)
            r.lod_near[None] = gui.slider_float("Near", float(r.lod_near[None]), 0.0, 50.0)
            r.lod_far[None] = gui.slider_float("Far", float(r.lod_far[None]), 1.0, 200.0)
            if bool(r.use_sdf_cache[None]):
                hint(gui, "SDF Cache is on above — LOD has no visible effect", caution=True)

    if section(gui, state, "camera", "Camera"):
        if gui.button("Reset Camera"):
            r.camera.reset_camera()
        r.camera.orbit_mode = gui.checkbox("Auto-Orbit", r.camera.orbit_mode)
