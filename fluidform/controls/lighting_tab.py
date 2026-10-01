"""Lighting tab — Basic/Advanced split per Docs/BRAND.md §6.

Basic (always visible): Theme, Background, Key Light (Light 0 only), Ambient
(skylight enable/intensity). These are the controls that shape the look of
almost every scene. Advanced (collapsed by default): HDRI, SSAO, God Rays,
the skylight color picker, and full per-light editing for every light
including Light 0 — power-user controls that are easy to leave alone.

Light 0 is reachable from both Key Light and All Lights — both read/write
r.lights[0], so they can't drift out of sync with each other. Every write
happens only when the control actually changed: reading and writing Taichi
fields from Python is a device round-trip each.
"""

import taichi as ti

from .widgets import section, cycle_button, hint, slider, slider_int

_TYPE_NAMES = ["Point", "Directional"]


def _rgb(v):
    return (float(v[0]), float(v[1]), float(v[2]))


def _light_controls(gui, r, i, prefix=""):
    """Color / Intensity / Type for light ``i``; writes back only on change."""
    light = r.lights[i]
    c = _rgb(light.color)
    new_c = gui.color_edit_3(f"{prefix}Color", c)
    if tuple(new_c) != c:
        r.lights[i].color = [new_c[0], new_c[1], new_c[2]]

    inten = float(light.intensity)
    new_i = slider(gui, f"{prefix}Intensity", inten, 0.0, 10.0)
    if new_i != inten:
        r.lights[i].intensity = new_i

    ltype = int(light.type)
    new_type = cycle_button(gui, ltype, _TYPE_NAMES, prefix=f"{prefix}Type: ")
    if new_type != ltype:
        r.lights[i].type = new_type


def draw(gui, renderer, state):
    r = renderer

    # --- Basic --------------------------------------------------------

    if section(gui, state, "theme", "Theme", summary=r.current_theme):
        theme_names = sorted(r.themes.keys())
        current_idx = theme_names.index(r.current_theme) if r.current_theme in theme_names else 0
        new_idx = cycle_button(gui, current_idx, theme_names, prefix="Theme: ")
        if new_idx != current_idx:
            r.set_theme(theme_names[new_idx])
        hint(gui, "Switching theme resets skylight/light colors")

    grad_on = bool(r.use_gradient)
    if section(gui, state, "background", "Background", summary="Gradient" if grad_on else "Flat"):
        if bool(r.hdri_enabled[None]):
            hint(gui, "HDRI is enabled in Advanced — overrides the colors below", caution=True)
        new_grad = gui.checkbox("Sky Gradient", grad_on)
        if new_grad != grad_on:
            r.use_gradient = new_grad
        bg = _rgb(r.active_theme_bg)
        new_bg = gui.color_edit_3("Horizon Color", bg)
        if tuple(new_bg) != bg:
            r.active_theme_bg = ti.Vector([new_bg[0], new_bg[1], new_bg[2]])
        if new_grad:
            sky = _rgb(r.active_theme_sky)
            new_sky = gui.color_edit_3("Zenith Color", sky)
            if tuple(new_sky) != sky:
                r.active_theme_sky = ti.Vector([new_sky[0], new_sky[1], new_sky[2]])

    key_summary = None
    if r.num_lights > 0:
        key_summary = f"{_TYPE_NAMES[int(r.lights[0].type)]} · {float(r.lights[0].intensity):.1f}"
    if section(gui, state, "key_light", "Key Light", summary=key_summary):
        if r.num_lights == 0:
            hint(gui, "Scene has no lights")
        else:
            _light_controls(gui, r, 0)

    sky_on = bool(r.skylight_enabled[None])
    sky_i = float(r.skylight_intensity[None])
    if section(gui, state, "ambient", "Ambient", summary=f"{sky_i:.2f}" if sky_on else "Off"):
        new_sky = gui.checkbox("Enabled", sky_on)
        if new_sky != sky_on:
            r.skylight_enabled[None] = int(new_sky)
        if new_sky:
            new_i = slider(gui, "Intensity", sky_i, 0.0, 2.0, unit="×")
            if new_i != sky_i:
                r.skylight_intensity[None] = new_i
            hint(gui, "Adds on top of Background/HDRI, not gated by it")

    # --- Advanced -------------------------------------------------------

    if section(gui, state, "advanced", "Advanced", default_open=False,
               summary="HDRI · SSAO · God Rays"):

        hdri_on = bool(r.hdri_enabled[None])
        if section(gui, state, "hdri", "HDRI", default_open=False, level=1, summary="On" if hdri_on else "Off"):
            new_hdri = gui.checkbox("Enabled", hdri_on)
            if new_hdri != hdri_on:
                r.hdri_enabled[None] = int(new_hdri)
            if new_hdri:
                exp = float(r.hdri_exposure[None])
                new_exp = slider(gui, "Exposure", exp, 0.0, 4.0, unit="×")
                if new_exp != exp:
                    r.hdri_exposure[None] = new_exp
                hint(gui, "load_hdri(path) is code-only — no file picker")
                if not r._hdri_loaded:
                    hint(gui, "No HDRI image loaded — background/reflections",
                         "will be black until load_hdri(path) is called", caution=True)

        if section(gui, state, "ssao", "SSAO", default_open=False, level=1,
                   summary="On" if r.ssao_enabled else "Off"):
            r.ssao_enabled = gui.checkbox("Enabled", r.ssao_enabled)
            if r.ssao_enabled:
                r.ssao_radius = slider(gui, "Radius", r.ssao_radius, 0.05, 1.0)
                r.ssao_strength = slider(gui, "Strength", r.ssao_strength, 0.0, 1.5)
                # SSAO only runs in Direct — see SceneRenderer.render().
                if int(r.render_mode[None]) != 0:
                    hint(gui, "Quality is Ray Traced — SSAO only runs in Direct", caution=True)

        if section(gui, state, "god_rays", "God Rays", default_open=False, level=1,
                   summary="On" if r.god_rays_enabled else "Off"):
            r.god_rays_enabled = gui.checkbox("Enabled", r.god_rays_enabled)
            if r.god_rays_enabled:
                r.god_rays_color = gui.color_edit_3("Color", r.god_rays_color)
                r.god_rays_intensity = slider(gui, "Intensity", r.god_rays_intensity, 0.0, 2.0)
                r.god_rays_decay = slider(gui, "Decay", r.god_rays_decay, 0.8, 0.999)
                r.god_rays_weight = slider(gui, "Weight", r.god_rays_weight, 0.0, 1.0)
                r.god_rays_num_samples = slider_int(gui, "Samples", r.god_rays_num_samples, 8, 128)
                # God rays only run in Ray Traced, on Light 0 when it's
                # Directional — see SceneRenderer.render().
                if int(r.render_mode[None]) != 1:
                    hint(gui, "Quality is Direct — God Rays only run in Ray Traced", caution=True)
                if r.num_lights == 0 or int(r.lights[0].type) != 1:
                    hint(gui, "Requires Key Light = Directional", caution=True)

        if section(gui, state, "ambient_color", "Ambient Color", default_open=False, level=1):
            c = _rgb(r.skylight_color[None])
            new_c = gui.color_edit_3("Color", c)
            if tuple(new_c) != c:
                r.skylight_color[None] = [new_c[0], new_c[1], new_c[2]]

        if section(gui, state, "all_lights", "All Lights", default_open=False, level=1,
                   summary=str(r.num_lights)):
            for i in range(r.num_lights):
                if section(gui, state, f"light_{i}", f"Light {i}", default_open=False, level=2):
                    _light_controls(gui, r, i, prefix=f"L{i} ")
