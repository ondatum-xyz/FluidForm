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
        # Enabling/disabling doesn't move geometry, but it does change the
        # SDF-cache grid (scene_sampling skips disabled objects when it bakes
        # the grid), so it takes the full sync_objects_to_gpu(), which sets
        # _grid_dirty, rather than a sync_materials()-style cheap path.
        r.sync_objects_to_gpu()
