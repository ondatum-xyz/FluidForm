"""Field tab — point-cloud field visualization and influence controls."""


def draw(gui, renderer, state):
    r = renderer
    gui.text("Field Visualization")

    vol = bool(r.show_field_volumetric[None])
    if gui.checkbox("Show Volumetric", vol):
        r.show_field_volumetric[None] = 1
    else:
        r.show_field_volumetric[None] = 0

    val = float(r.field_viz_density[None])
    new_val = gui.slider_float("Viz Density", val, 0.01, 2.0)
    r.field_viz_density[None] = new_val

    active = bool(r.enable_field_influence[None])
    if gui.checkbox("Apply to Geometry", active):
        r.enable_field_influence[None] = 1
    else:
        r.enable_field_influence[None] = 0

    strength = float(r.field_influence_strength[None])
    new_strength = gui.slider_float("Influence Strength", strength, 0.0, 2.0)
    r.field_influence_strength[None] = new_strength
