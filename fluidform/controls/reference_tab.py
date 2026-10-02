"""Reference tab — pan/zoom/opacity controls for the reference image overlay
loaded via Scene.import_reference_image(). Composited into the display
buffer each frame (see SceneRenderer._composite_reference_image) rather than
a separate GGUI window — Taichi GGUI (1.7.4) has no image-display widget.
"""

from .widgets import f32_eq, hint, heading, readout, slider, DANGER


def draw(gui, renderer, state):
    r = renderer

    if r.ref_image_pixels is None:
        heading(gui, "No reference image loaded.")
        hint(gui, "Call scene.import_reference_image(path)")
        return

    readout(gui, f"{r.ref_image_w}x{r.ref_image_h} image")

    r.show_ref_image = gui.checkbox("Show Overlay", r.show_ref_image)
    if not r.show_ref_image:
        hint(gui, "Show Overlay is off — Scale/Opacity/Pan below have no effect", caution=True)

    new_scale = slider(gui, "Scale", r.ref_image_scale, 0.2, 3.0, unit="×")
    if not f32_eq(new_scale, r.ref_image_scale):
        r.ref_image_scale = new_scale

    new_opacity = gui.slider_float("Opacity", r.ref_image_opacity, 0.0, 1.0)
    if not f32_eq(new_opacity, r.ref_image_opacity):
        r.ref_image_opacity = new_opacity

    off_x, off_y = r.ref_image_offset
    new_off_x = slider(gui, "Pan X", off_x, 0.0, float(r.res[0]), unit="px")
    new_off_y = slider(gui, "Pan Y", off_y, 0.0, float(r.res[1]), unit="px")
    if not f32_eq(new_off_x, off_x) or not f32_eq(new_off_y, off_y):
        r.ref_image_offset = [new_off_x, new_off_y]

    if gui.button("Reset Placement"):
        r.ref_image_scale = 1.0
        r.ref_image_offset = [0.0, 0.0]

    gui.text("Discards the loaded reference image", color=DANGER)
    if gui.button("Clear Image"):
        r.clear_reference_image()
