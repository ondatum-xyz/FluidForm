"""Object tab — live per-object enable/disable toggles."""

from .widgets import section


def draw(gui, renderer, state):
    r = renderer

    if not r.objects:
        gui.text("Scene has no objects.")
        return

    gui.text(f"{len(r.objects)} object(s)")
    gui.text("---")

    changed = False
    for i, obj in enumerate(r.objects):
        title = f"[{i}] {obj.__class__.__name__}"
        if section(gui, state, f"object_{i}", title, default_open=False):
            was_enabled = bool(getattr(obj, 'enabled', True))
            now_enabled = gui.checkbox(f"[{i}] Enabled", was_enabled)
            if now_enabled != was_enabled:
                obj.enabled = now_enabled
                changed = True

            if getattr(r, "material_selection", False):
                if gui.button(f"[{i}] Select for Material tab"):
                    r.picked_object_id = i
                    r.picked_object = obj
                    r.highlight_obj_id[None] = i

    if changed:
        r.sync_objects_to_gpu()
