"""Object tab — live per-object enable/disable toggles."""

from .widgets import section, heading, readout, FORM


def draw(gui, renderer, state):
    r = renderer

    if not r.objects:
        heading(gui, "Scene has no objects.")
        return

    readout(gui, f"{len(r.objects)} object(s)")

    changed = False
    for i, obj in enumerate(r.objects):
        title = f"[{i}] {getattr(obj, 'display_name', obj.__class__.__name__)}"
        was_enabled = bool(getattr(obj, 'enabled', True))
        if section(gui, state, f"object_{i}", title, default_open=False,
                   summary="On" if was_enabled else "Off"):
            now_enabled = gui.checkbox("Enabled", was_enabled)
            if now_enabled != was_enabled:
                obj.enabled = now_enabled
                changed = True

            if getattr(r, "material_selection", False):
                is_picked = getattr(r, "picked_object_id", None) == i
                if is_picked:
                    gui.text("Selected for Material tab", color=FORM)
                elif gui.button("Select for Material tab"):
                    r.picked_object_id = i
                    r.picked_object = obj
                    r.highlight_obj_id[None] = i

    if changed:
        # Issue #38: enable/disable itself doesn't move bounds (is_enabled is
        # only referenced inside _eval_obj_sdf's per-sample gate, never by
        # _build_bvh — see SceneRenderer.py), so on paper this looks like
        # another candidate for a sync_materials()-style cheap path. But it
        # also has to invalidate the RISC SDF-cache grid: _bake_dense_pass
        # bakes distances through the same is_enabled-gated evaluation path,
        # so a stale grid from an earlier offset()/shell()/etc. call would
        # keep showing a toggled object in its old state unless _grid_dirty
        # is set (sync_objects_to_gpu sets it unconditionally; a cheap path
        # would have to remember to as well). Full sync_objects_to_gpu()
        # already benefits from the Phase 21 bulk-upload rewrite (a single
        # kernel launch instead of O(N*fields) round-trips), so the toggle
        # keeps using it rather than risk a stale cached grid.
        r.sync_objects_to_gpu()
