"""Field tab — point-cloud field visualization and influence controls."""

from .widgets import section, hint


def draw(gui, renderer, state):
    r = renderer

    if section(gui, state, "field_visualization", "Visualization"):
        vol = bool(r.show_field_volumetric[None])
        new_vol = gui.checkbox("Show Volumetric", vol)
        if new_vol != vol:
            r.show_field_volumetric[None] = 1 if new_vol else 0

        val = float(r.field_viz_density[None])
        new_val = gui.slider_float("Density", val, 0.01, 2.0)
        if new_val != val:
            r.field_viz_density[None] = new_val
        if not new_vol:
            hint(gui, "Density only affects Show Volumetric, currently off", caution=True)

    if section(gui, state, "field_influence", "Geometry Influence"):
        active = bool(r.enable_field_influence[None])
        new_active = gui.checkbox("Apply to Geometry", active)
        if new_active != active:
            r.enable_field_influence[None] = 1 if new_active else 0

        strength = float(r.field_influence_strength[None])
        new_strength = gui.slider_float("Strength", strength, 0.0, 2.0)
        if new_strength != strength:
            r.field_influence_strength[None] = new_strength
        if not new_active:
            hint(gui, "Strength only applies when Apply to Geometry is on", caution=True)
