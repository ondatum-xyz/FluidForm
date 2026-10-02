"""Slicing tab — slice selection, state, visuals, plane parameters."""

import taichi as ti

from .widgets import (section, f32_eq, hint, heading, cycle_button, slider,
                      button_row, FORM, DANGER)

_AXES = {"X": (1.0, 0.0, 0.0), "Y": (0.0, 1.0, 0.0), "Z": (0.0, 0.0, 1.0)}
_AXIS_EPS = 1e-4


def draw(gui, renderer, state):
    r = renderer

    heading(gui, "Slice Selection")
    r.selected_slice = gui.slider_int("Index", r.selected_slice, 0, r.num_slices - 1)

    idx = r.selected_slice
    gui.text(f"Editing slice {idx}", color=FORM)

    states = ["Off", "Normal", "Reverse", "Cut"]
    curr_state = r.slices[idx].state
    new_state = cycle_button(gui, curr_state, states, prefix="State: ")
    if new_state != curr_state:
        r.slices[idx].state = new_state
        # Slice state is read every march step in both raster and RT modes;
        # RT progressively accumulates, so a stale in-flight sample would
        # otherwise blend pre-toggle and post-toggle geometry (issue #7).
        r._scene_dirty = True

    if curr_state == 0:
        hint(gui, "State is Off — Visuals/Parameters below have no effect",
             "until State is Normal/Reverse/Cut", caution=True)

    if section(gui, state, "slice_visuals", "Visuals", level=0):
        vis = r.slices[idx].visuals
        v_plane = bool(vis & 1)
        v_sdf = bool(vis & 2)

        if gui.checkbox("Show Plane", v_plane): vis |= 1
        else: vis &= ~1

        if gui.checkbox("Show SDF", v_sdf): vis |= 2
        else: vis &= ~2

        if r.has_field:
            v_field = bool(vis & 4)
            if gui.checkbox("Show Field", v_field): vis |= 4
            else: vis &= ~4

        if vis != r.slices[idx].visuals:
            r.slices[idx].visuals = vis
            r._scene_dirty = True

    if section(gui, state, "slice_parameters", "Parameters"):
        r.slice_sdf_density = gui.slider_float("SDF Density", r.slice_sdf_density,
                                                    r.slice_sdf_density_nom * 0.1,
                                                    r.slice_sdf_density_nom * 10.0)
        if not bool(r.slices[idx].visuals & 2):
            hint(gui, "SDF Density only affects the Show SDF visual, currently off", caution=True)

        # Data vector: [nx, ny, nz, pos]
        d = r.slices[idx].data
        pos = d.w
        nx, ny, nz = d.x, d.y, d.z

        new_pos = slider(gui, "Position", pos,
                         r.default_slice_pos - 10.0,
                         r.default_slice_pos + r.slice_height_max, unit="mm")

        heading(gui, "Normal Direction")
        active = next((k for k, a in _AXES.items()
                       if all(abs(abs(c) - abs(v)) < _AXIS_EPS
                              for c, v in zip((nx, ny, nz), a))), None)
        snap = button_row(gui, list(_AXES), cols=3, active=active)
        flip = gui.button("Flip Normal")
        if snap is not None or flip:
            if snap is not None:
                nx, ny, nz = _AXES[snap]
            else:
                nx, ny, nz = -nx, -ny, -nz
            r.slices[idx].data = ti.Vector([nx, ny, nz, pos])
            r._scene_dirty = True

        new_nx = gui.slider_float("X", nx, -1.0, 1.0)
        new_ny = gui.slider_float("Y", ny, -1.0, 1.0)
        new_nz = gui.slider_float("Z", nz, -1.0, 1.0)

        # Normalize
        n = ti.Vector([new_nx, new_ny, new_nz])
        if n.norm_sqr() > 0.001:
            n = n.normalized()

        if (not f32_eq(new_pos, pos) or not f32_eq(new_nx, nx)
                or not f32_eq(new_ny, ny) or not f32_eq(new_nz, nz)):
            r.slices[idx].data = ti.Vector([n.x, n.y, n.z, new_pos])
            r._scene_dirty = True

        gui.text("Resets position, normal and state", color=DANGER)
        if gui.button("Reset Slice"):
            r.slices[idx].data = ti.Vector([0.0, 1.0, 0.0, r.default_slice_pos])
            r.slices[idx].state = 0
            r._scene_dirty = True
