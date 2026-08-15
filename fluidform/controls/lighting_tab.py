"""Lighting tab — Basic/Advanced split per Docs/BRAND.md §6.

Basic (always visible): Theme, Background, Key Light (Light 0 only), Ambient
(skylight enable/intensity). These are the controls that shape the look of
almost every scene. Advanced (collapsed by default): HDRI, SSAO, God Rays,
the skylight color picker, and full per-light editing for every light
including Light 0 — power-user controls that are easy to leave alone.

No control is removed and no default behavior changes from the prior
single-list layout; only grouping and visibility defaults changed. Light 0
is reachable from both Key Light and All Lights — both read/write
r.lights[0], so they can't drift out of sync with each other.
"""

import taichi as ti

from .widgets import section, cycle_button, hint


def draw(gui, renderer, state):
    r = renderer

    # --- Basic --------------------------------------------------------

    if section(gui, state, "theme", "Theme"):
        theme_names = sorted(r.themes.keys())
        current_idx = theme_names.index(r.current_theme) if r.current_theme in theme_names else 0
        new_idx = cycle_button(gui, current_idx, theme_names, prefix="Theme: ")
        if new_idx != current_idx:
            r.set_theme(theme_names[new_idx])
        hint(gui, "Switching theme resets skylight/light colors")

    if section(gui, state, "background", "Background"):
        if bool(r.hdri_enabled[None]):
            hint(gui, "HDRI is enabled in Advanced — overrides the colors below", caution=True)
        grad_on = bool(r.use_gradient)
        new_grad = gui.checkbox("Sky Gradient", grad_on)
        if new_grad != grad_on:
            r.use_gradient = new_grad
        bg = r.active_theme_bg
        new_bg = gui.color_edit_3(
            "Horizon Color", (float(bg[0]), float(bg[1]), float(bg[2])))
        if (new_bg[0], new_bg[1], new_bg[2]) != (bg[0], bg[1], bg[2]):
            r.active_theme_bg = ti.Vector([new_bg[0], new_bg[1], new_bg[2]])
        if new_grad:
            sky = r.active_theme_sky
            new_sky = gui.color_edit_3(
                "Zenith Color", (float(sky[0]), float(sky[1]), float(sky[2])))
            if (new_sky[0], new_sky[1], new_sky[2]) != (sky[0], sky[1], sky[2]):
                r.active_theme_sky = ti.Vector([new_sky[0], new_sky[1], new_sky[2]])

    if section(gui, state, "key_light", "Key Light"):
        if r.num_lights == 0:
            hint(gui, "Scene has no lights")
        else:
            light = r.lights[0]
            c = light.color
            new_c = gui.color_edit_3("Color", (float(c[0]), float(c[1]), float(c[2])))
            r.lights[0].color = [new_c[0], new_c[1], new_c[2]]

            r.lights[0].intensity = gui.slider_float(
                "Intensity", float(light.intensity), 0.0, 10.0)

            type_names = ["Point", "Directional"]
            new_type = cycle_button(gui, int(light.type), type_names, prefix="Type: ")
            r.lights[0].type = new_type

    if section(gui, state, "ambient", "Ambient"):
        sky_on = bool(r.skylight_enabled[None])
        new_sky = gui.checkbox("Enabled", sky_on)
        if new_sky != sky_on:
            r.skylight_enabled[None] = int(new_sky)
        if new_sky:
            r.skylight_intensity[None] = gui.slider_float(
                "Intensity", float(r.skylight_intensity[None]), 0.0, 2.0)
            hint(gui, "Adds on top of Background/HDRI, not gated by it")

    # --- Advanced -------------------------------------------------------

    if section(gui, state, "advanced", "Advanced", default_open=False):

        if section(gui, state, "hdri", "HDRI", default_open=False):
            hdri_on = bool(r.hdri_enabled[None])
            new_hdri = gui.checkbox("Enabled", hdri_on)
            if new_hdri != hdri_on:
                r.hdri_enabled[None] = int(new_hdri)
            if new_hdri:
                r.hdri_exposure[None] = gui.slider_float(
                    "Exposure", float(r.hdri_exposure[None]), 0.0, 4.0)
                hint(gui, "load_hdri(path) is code-only — no file picker")
                if not r._hdri_loaded:
                    hint(gui, "No HDRI image loaded — background/reflections",
                         "will be black until load_hdri(path) is called", caution=True)

        if section(gui, state, "ssao", "SSAO", default_open=False):
            r.ssao_enabled = gui.checkbox("Enabled", r.ssao_enabled)
            if r.ssao_enabled:
                r.ssao_radius = gui.slider_float("Radius", r.ssao_radius, 0.05, 1.0)
                r.ssao_strength = gui.slider_float("Strength", r.ssao_strength, 0.0, 1.5)
                # SSAO only runs in Direct — see SceneRenderer.render().
                if int(r.render_mode[None]) != 0:
                    hint(gui, "Quality is Ray Traced — SSAO only runs in Direct", caution=True)

        if section(gui, state, "god_rays", "God Rays", default_open=False):
            r.god_rays_enabled = gui.checkbox("Enabled", r.god_rays_enabled)
            if r.god_rays_enabled:
                r.god_rays_color = gui.color_edit_3("Color", r.god_rays_color)
                r.god_rays_intensity = gui.slider_float("Intensity", r.god_rays_intensity, 0.0, 2.0)
                r.god_rays_decay = gui.slider_float("Decay", r.god_rays_decay, 0.8, 0.999)
                r.god_rays_weight = gui.slider_float("Weight", r.god_rays_weight, 0.0, 1.0)
                r.god_rays_num_samples = gui.slider_int("Samples", r.god_rays_num_samples, 8, 128)
                # God rays only run in Ray Traced, on Light 0 when it's
                # Directional — see SceneRenderer.render().
                if int(r.render_mode[None]) != 1:
                    hint(gui, "Quality is Direct — God Rays only run in Ray Traced", caution=True)
                if r.num_lights == 0 or int(r.lights[0].type) != 1:
                    hint(gui, "Requires Key Light = Directional", caution=True)

        if section(gui, state, "ambient_color", "Ambient Color", default_open=False):
            c = r.skylight_color[None]
            new_c = gui.color_edit_3("Color", (float(c[0]), float(c[1]), float(c[2])))
            r.skylight_color[None] = [new_c[0], new_c[1], new_c[2]]

        if section(gui, state, "all_lights", "All Lights", default_open=False):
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
