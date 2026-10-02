"""Object tab — one row per object: name, inline Enabled toggle.

With ``material_selection=True`` clicking a name selects that object for the
Material tab (and the selection HUD), the same as Ctrl+clicking it in the
viewport; the selected row is tinted FORM.
"""

from .widgets import heading, hint, item_row


def draw(gui, renderer, state):
    r = renderer

    if not r.objects:
        heading(gui, "Scene has no objects.")
        return

    selectable = bool(getattr(r, "material_selection", False))
    picked = getattr(r, "picked_object_id", -1) if selectable else -1
    if selectable:
        hint(gui, "Click a name to select it for the Material tab")

    changed = False
    for i, obj in enumerate(r.objects):
        name = getattr(obj, 'display_name', None) or obj.__class__.__name__
        was_enabled = bool(getattr(obj, 'enabled', True))
        now_enabled, select = item_row(gui, i, name, was_enabled,
                                       selected=(picked == i), selectable=selectable)
        if now_enabled != was_enabled:
            obj.enabled = now_enabled
            changed = True
        if select:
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
