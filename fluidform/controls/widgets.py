"""Shared widget helpers for the ControlsWindow tabs."""

# One accent color per tab, used to color-code navigation and headers so the
# active tab is identifiable at a glance (GGUI's sub_window API has no panel/
# widget styling hooks — text() is the only widget that accepts a color).
# Soft, desaturated hues — GGUI is built on Dear ImGui, whose stock dark
# theme favors muted color with a single blue accent for active/interactive
# elements rather than a saturated per-item palette.
TAB_COLORS = {
    "Render":   (0.40, 0.70, 1.00),  # soft blue
    "Lighting": (1.00, 0.80, 0.30),  # soft amber
    "Slicing":  (0.45, 0.90, 0.55),  # soft green
    "Object":   (0.95, 0.75, 0.85),  # soft pink
    "Reference": (0.65, 0.95, 0.80),  # soft mint
    "Field":    (0.75, 0.55, 1.00),  # soft violet
    "Material": (1.00, 0.55, 0.35),  # soft orange
    "Fluid":    (0.35, 0.85, 0.95),  # soft cyan
}
_DEFAULT_TAB_COLOR = (0.85, 0.85, 0.85)

# Dear ImGui's default "grab"/"checkmark" accent — used for active/in-progress
# state on chrome that isn't tab-specific (e.g. the loading screen).
ACCENT = (0.35, 0.65, 0.95)
# Muted success color for completed boot-log lines — kept soft rather than a
# neon green so it reads as status text, not a game HUD.
DONE_GREEN = (0.45, 0.75, 0.50)
DIM_GREY   = (0.55, 0.55, 0.55)


def tab_color(tab_name: str) -> tuple:
    """Accent color for a tab, falling back to light gray if unassigned."""
    return TAB_COLORS.get(tab_name, _DEFAULT_TAB_COLOR)


def section(gui, state: dict, key: str, label: str, default_open: bool = True) -> bool:
    """Draw a collapsible section header; returns whether to draw its body.

    ``state`` is the caller's persistent per-frame dict (survives across
    frames the same way ``current_tab`` does), keyed by ``key``. Uses Dear
    ImGui's own disclosure-triangle convention (▾ expanded / ▸ collapsed)
    rather than a bracketed marker.
    """
    open_now = state.get(key, default_open)
    marker = "▾" if open_now else "▸"
    if gui.button(f"{marker} {label}"):
        open_now = not open_now
        state[key] = open_now
    return open_now


def progress_bar(filled: int, total: int) -> str:
    """Render a plain ASCII progress bar: ``[====     ]``."""
    filled = max(0, min(filled, total))
    return "[" + "=" * filled + " " * (total - filled) + "]"


def cycle_button(gui, current_index: int, options: list, prefix: str = "") -> int:
    """Draw a button that cycles through ``options`` on each click."""
    if gui.button(f"{prefix}{options[current_index]}"):
        return (current_index + 1) % len(options)
    return current_index


def hint(gui, *lines: str) -> None:
    """Draw one or more dim status/context lines below a control.

    Use for cross-section or cross-tab prerequisites, where hiding the
    dependent control would make it vanish mysteriously (issue #51) — the
    control stays visible, but the reader is told why it's currently inert.
    """
    for line in lines:
        gui.text(line, color=DIM_GREY)


def requires(gui, ok: bool, message: str) -> bool:
    """Draw a hint when a prerequisite is unmet; returns ``ok`` unchanged.

    Lets call sites read ``if requires(gui, some_flag, "..."):`` to both
    surface the dependency and gate follow-on logic in one line.
    """
    if not ok:
        hint(gui, message)
    return ok


def f32_eq(a: float, b: float) -> bool:
    """Compare two floats with f32 epsilon tolerance.

    Taichi GGUI sliders return values with float32 precision.  Reading
    material properties from Python gives float64.  A direct ``!=``
    comparison can return True every frame even when no slider has moved
    (due to the f32->f64 round-trip), causing a spurious sync_objects_to_gpu
    call and full BVH rebuild on every render() call.
    """
    return abs(a - b) < 1e-6
