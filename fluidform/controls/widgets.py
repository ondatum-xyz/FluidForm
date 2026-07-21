"""Shared widget helpers for the ControlsWindow tabs."""

# One accent color per tab, used to color-code navigation and headers so the
# active tab is identifiable at a glance (GGUI's sub_window API has no panel/
# widget styling hooks — text() is the only widget that accepts a color).
TAB_COLORS = {
    "Render":   (0.40, 0.70, 1.00),  # blue
    "Lighting": (1.00, 0.80, 0.30),  # amber
    "Slicing":  (0.45, 0.90, 0.55),  # green
    "Field":    (0.75, 0.55, 1.00),  # violet
    "Material": (1.00, 0.55, 0.35),  # orange
    "Fluid":    (0.35, 0.85, 0.95),  # cyan
}
_DEFAULT_TAB_COLOR = (0.85, 0.85, 0.85)


def tab_color(tab_name: str) -> tuple:
    """Accent color for a tab, falling back to light gray if unassigned."""
    return TAB_COLORS.get(tab_name, _DEFAULT_TAB_COLOR)


def section(gui, state: dict, key: str, label: str, default_open: bool = True) -> bool:
    """Draw a collapsible section header; returns whether to draw its body.

    ``state`` is the caller's persistent per-frame dict (survives across
    frames the same way ``current_tab`` does), keyed by ``key``.
    """
    open_now = state.get(key, default_open)
    marker = "-" if open_now else "+"
    if gui.button(f"[{marker}] {label}"):
        open_now = not open_now
        state[key] = open_now
    return open_now


def cycle_button(gui, current_index: int, options: list, prefix: str = "") -> int:
    """Draw a button that cycles through ``options`` on each click."""
    if gui.button(f"{prefix}{options[current_index]}"):
        return (current_index + 1) % len(options)
    return current_index


def f32_eq(a: float, b: float) -> bool:
    """Compare two floats with f32 epsilon tolerance.

    Taichi GGUI sliders return values with float32 precision.  Reading
    material properties from Python gives float64.  A direct ``!=``
    comparison can return True every frame even when no slider has moved
    (due to the f32->f64 round-trip), causing a spurious sync_objects_to_gpu
    call and full BVH rebuild on every render() call.
    """
    return abs(a - b) < 1e-6
