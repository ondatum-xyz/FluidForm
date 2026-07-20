"""Lighting tab — skylight, SSAO, HDRI, god rays, wireframe colors, theme, lights."""

from .widgets import section, cycle_button


def draw(gui, renderer, state):
    r = renderer

    if section(gui, state, "skylight", "Skylight"):
        sky_on = bool(r.skylight_enabled[None])
        new_sky = gui.checkbox("Skylight Enabled", sky_on)
        if new_sky != sky_on:
            r.skylight_enabled[None] = int(new_sky)
        if new_sky:
            r.skylight_intensity[None] = gui.slider_float(
                "Skylight Intensity", float(r.skylight_intensity[None]), 0.0, 2.0)
            c = r.skylight_color[None]
            new_c = gui.color_edit_3("Skylight Color", (float(c[0]), float(c[1]), float(c[2])))
            r.skylight_color[None] = [new_c[0], new_c[1], new_c[2]]

    if section(gui, state, "ssao", "SSAO", default_open=False):
        r.ssao_enabled = gui.checkbox("SSAO Enabled", r.ssao_enabled)
        if r.ssao_enabled:
            r.ssao_radius = gui.slider_float("SSAO Radius", r.ssao_radius, 0.05, 1.0)
            r.ssao_strength = gui.slider_float("SSAO Strength", r.ssao_strength, 0.0, 1.5)

    if section(gui, state, "hdri", "HDRI", default_open=False):
        hdri_on = bool(r.hdri_enabled[None])
        new_hdri = gui.checkbox("HDRI Enabled", hdri_on)
        if new_hdri != hdri_on:
            r.hdri_enabled[None] = int(new_hdri)
        if new_hdri:
            r.hdri_exposure[None] = gui.slider_float(
                "HDRI Exposure", float(r.hdri_exposure[None]), 0.0, 4.0)
            gui.text("(load_hdri(path) is code-only — no file picker)")

    if section(gui, state, "god_rays", "God Rays", default_open=False):
        r.god_rays_enabled = gui.checkbox("God Rays Enabled", r.god_rays_enabled)
        if r.god_rays_enabled:
            r.god_rays_color = gui.color_edit_3("God Ray Color", r.god_rays_color)
            r.god_rays_intensity = gui.slider_float("Intensity", r.god_rays_intensity, 0.0, 2.0)
            r.god_rays_decay = gui.slider_float("Decay", r.god_rays_decay, 0.8, 0.999)
            r.god_rays_weight = gui.slider_float("Weight", r.god_rays_weight, 0.0, 1.0)
            r.god_rays_num_samples = gui.slider_int("Samples", r.god_rays_num_samples, 8, 128)

    if section(gui, state, "wireframe_colors", "Wireframe Colors", default_open=False):
        ec = r.wf_edge_color[None]
        new_ec = gui.color_edit_3("Edge Color", (float(ec[0]), float(ec[1]), float(ec[2])))
        r.wf_edge_color[None] = [new_ec[0], new_ec[1], new_ec[2]]

        bc = r.wf_base_color[None]
        new_bc = gui.color_edit_3("Base Color", (float(bc[0]), float(bc[1]), float(bc[2])))
        r.wf_base_color[None] = [new_bc[0], new_bc[1], new_bc[2]]

    if section(gui, state, "theme", "Theme", default_open=False):
        theme_names = sorted(r.themes.keys())
        current_idx = theme_names.index(r.current_theme) if r.current_theme in theme_names else 0
        new_idx = cycle_button(gui, current_idx, theme_names, prefix="Theme: ")
        if new_idx != current_idx:
            r.set_theme(theme_names[new_idx])
        gui.text("(switching theme resets wireframe/skylight/light colors)")

    if section(gui, state, "lights", "Lights", default_open=False):
        type_names = ["Point", "Directional"]
        for i in range(r.num_lights):
            if section(gui, state, f"light_{i}", f"Light {i}", default_open=False):
                light = r.lights[i]
                c = light.color
                new_c = gui.color_edit_3(f"L{i} Color", (float(c[0]), float(c[1]), float(c[2])))
                r.lights[i].color = [new_c[0], new_c[1], new_c[2]]

                r.lights[i].intensity = gui.slider_float(
                    f"L{i} Intensity", float(light.intensity), 0.0, 10.0)

                new_type = cycle_button(gui, int(light.type), type_names, prefix=f"L{i} Type: ")
                r.lights[i].type = new_type
