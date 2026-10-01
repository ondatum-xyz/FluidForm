"""Render tab — quality, OOB mode, visibility, SDF cache, LOD, camera."""

from .widgets import section, hint, readout, cycle_button, slider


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
        # SSAO (Lighting tab) only runs in Direct; God Rays (Lighting
        # tab) only runs in Ray Traced — see SceneRenderer.render().
        if current_tier == 0:
            hint(gui, "SSAO active here; God Rays inactive in Direct")
            r.q0_light_scale = slider(gui, "Direct Light", float(r.q0_light_scale), 0.0, 2.0, unit="×")
            r.q0_ambient_scale = slider(gui, "Ambient", float(r.q0_ambient_scale), 0.0, 2.0, unit="×")
        else:
            hint(gui, "God Rays active here; SSAO inactive in Ray Traced")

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
        if new_cache and bool(r.lod_enabled[None]):
            hint(gui, "Bake uses d_total=0, which disables Lattice LOD below", caution=True)

    lod_on = bool(r.lod_enabled[None])
    if section(gui, state, "lattice_lod", "Lattice LOD", default_open=False, summary="On" if lod_on else "Off"):
        new_lod = gui.checkbox("Enabled", lod_on)
        if new_lod != lod_on:
            r.lod_enabled[None] = int(new_lod)
        if new_lod:
            for field, label, lo, hi, unit in ((r.lod_factor, "Factor", 0.0, 2.0, ""),
                                               (r.lod_near, "Near", 0.0, 50.0, "mm"),
                                               (r.lod_far, "Far", 1.0, 200.0, "mm")):
                old = float(field[None])
                new = slider(gui, label, old, lo, hi, unit=unit)
                if new != old:
                    field[None] = new
            if bool(r.use_sdf_cache[None]):
                hint(gui, "SDF Cache is on above — LOD has no visible effect", caution=True)

    orbit = bool(r.camera.orbit_mode)
    if section(gui, state, "camera", "Camera", summary="Orbiting" if orbit else None):
        r.camera.orbit_mode = gui.checkbox("Auto-Orbit", r.camera.orbit_mode)
        if gui.button("Reset Camera"):
            r.camera.reset_camera()
