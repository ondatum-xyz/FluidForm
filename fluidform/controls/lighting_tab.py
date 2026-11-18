"""Lighting tab — Theme, Exposure, Key Light, Ambient, and HDRI once one is loaded.

The theme owns the rest of the lighting rig (background colours, the fill
and rim lights, the ambient colour), so those stay theme-driven and are
settable from code (``set_theme``, ``scene.lights``, ``set_skylight``)
rather than duplicated here. Light 0 is the key light. Every write happens
only when a control actually changed: reading and writing Taichi fields
from Python is a device round-trip each.
"""

from .widgets import section, cycle_button, hint, slider

_TYPE_NAMES = ["Point", "Directional"]


def _rgb(v):
    return (float(v[0]), float(v[1]), float(v[2]))


def draw(gui, renderer, state):
    r = renderer

    if section(gui, state, "theme", "Theme", summary=r.current_theme):
        theme_names = sorted(r.themes.keys())
        current_idx = theme_names.index(r.current_theme) if r.current_theme in theme_names else 0
        new_idx = cycle_button(gui, current_idx, theme_names, prefix="Theme: ")
        if new_idx != current_idx:
            r.set_theme(theme_names[new_idx])
        hint(gui, "Switching theme resets skylight/light colors")

    exposure = float(getattr(r, "exposure", 1.0))
    if section(gui, state, "exposure", "Exposure", summary=f"{exposure:.2f}×"):
        new_exp = slider(gui, "Scene Exposure", exposure, 0.1, 4.0, unit="×")
        if new_exp != exposure:
            r.exposure = new_exp
        hint(gui, "Scales the light before tone mapping; keeps the accumulated samples")

    key_summary = None
    if r.num_lights > 0:
        key_summary = f"{_TYPE_NAMES[int(r.lights[0].type)]} · {float(r.lights[0].intensity):.1f}"
    if section(gui, state, "key_light", "Key Light", summary=key_summary):
        if r.num_lights == 0:
            hint(gui, "Scene has no lights")
        else:
            light = r.lights[0]
            c = _rgb(light.color)
            new_c = gui.color_edit_3("Color", c)
            if tuple(new_c) != c:
                r.lights[0].color = [new_c[0], new_c[1], new_c[2]]

            inten = float(light.intensity)
            new_i = slider(gui, "Intensity", inten, 0.0, 10.0)
            if new_i != inten:
                r.lights[0].intensity = new_i

            ltype = int(light.type)
            new_type = cycle_button(gui, ltype, _TYPE_NAMES, prefix="Type: ")
            if new_type != ltype:
                r.lights[0].type = new_type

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
            hint(gui, "Lights the scene on top of the theme's light environment")

    # HDRI only once load_hdri(path) has been called: before that the toggle
    # could only swap the background for black (issue #50).
    if r._hdri_loaded:
        hdri_on = bool(r.hdri_enabled[None])
        if section(gui, state, "hdri", "HDRI", summary="On" if hdri_on else "Off"):
            new_hdri = gui.checkbox("Enabled", hdri_on)
            if new_hdri != hdri_on:
                r.hdri_enabled[None] = int(new_hdri)
            if new_hdri:
                exp = float(r.hdri_exposure[None])
                new_exp = slider(gui, "Exposure", exp, 0.0, 4.0, unit="×")
                if new_exp != exp:
                    r.hdri_exposure[None] = new_exp
