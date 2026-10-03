"""Shared widget helpers for the ControlsWindow tabs.

Tabs call these helpers instead of the raw gui methods where the custom
panel (``panel.Panel``, ``gui.native == True``) has a richer control than
GGUI's basic set — sections with summaries, segmented choices, wrapped
hints, sliders with units. Against any other ``gui`` (Taichi GGUI, or the
fakes in Tests/) each helper falls back to exactly the plain calls and
labels it always made, so the GGUI path and its tests are unchanged.

Colour tokens follow Docs/BRAND.md and live in ``style.py``: one accent
(FLUX), one held-selection colour (FORM), a three-step neutral ramp, and
three semantic status colours. Colour means state, never category.
"""

from .style import FLUX, FORM, INK, MUTED, FAINT, POSITIVE, CAUTION, DANGER  # noqa: F401


def is_native(gui) -> bool:
    return getattr(gui, "native", False) is True


def section(gui, state: dict, key: str, label: str, default_open: bool = True,
            level: int = 0, summary: str = None) -> bool:
    """Draw a collapsible section header; returns whether to draw its body.

    ``state`` is the caller's persistent per-frame dict (survives across
    frames the same way ``current_tab`` does), keyed by ``key``. ``level``
    nests a section inside the previous one; ``summary`` is shown on the
    header while the section is collapsed so closing it never hides state.
    The GGUI fallback uses Dear ImGui's disclosure-triangle convention
    (▾ expanded / ▸ collapsed).
    """
    if is_native(gui):
        return gui.section(state, key, label, default_open, level, summary)
    open_now = state.get(key, default_open)
    marker = "▾" if open_now else "▸"
    if gui.button(f"{marker} {label}"):
        open_now = not open_now
        state[key] = open_now
    return open_now


def heading(gui, text: str) -> None:
    """Draw a primary-emphasis text line (INK)."""
    gui.text(text, color=INK)


def readout(gui, text: str) -> None:
    """Draw a secondary ``Label: value`` readout line (MUTED)."""
    gui.text(text, color=MUTED)


def progress_bar(filled: int, total: int) -> str:
    """Render a plain ASCII progress bar: ``[====     ]``."""
    filled = max(0, min(filled, total))
    return "[" + "=" * filled + " " * (total - filled) + "]"


def cycle_button(gui, current_index: int, options: list, prefix: str = "") -> int:
    """Pick one of ``options``; returns the new index.

    Native: a segmented control labelled ``prefix`` (minus its colon).
    GGUI: a button labelled ``{prefix}{current}`` that cycles on each click.
    """
    if is_native(gui):
        return gui.segmented(prefix.rstrip().rstrip(":"), current_index, options)
    if gui.button(f"{prefix}{options[current_index]}"):
        return (current_index + 1) % len(options)
    return current_index


def button_row(gui, labels, cols=4, active=None):
    """A row (or grid) of action buttons; returns the clicked label or None.

    Native: equal pills, ``active`` drawn selected. GGUI: one button each.
    """
    if is_native(gui):
        return gui.button_row(list(labels), cols=cols, active=active)
    clicked = None
    for label in labels:
        if gui.button(label):
            clicked = label
    return clicked


def item_row(gui, index, name, enabled, selected=False, selectable=False):
    """A list row with an inline Enabled toggle; returns (enabled, select_clicked).

    Native: one row, name on the left (a click target when ``selectable``),
    toggle on the right. GGUI: a checkbox labelled ``[index] name`` plus,
    when selectable and not already selected, a ``Select [index] name`` button.
    """
    if is_native(gui):
        return gui.item_row(index, name, enabled, selected, selectable)
    title = f"[{index}] {name}"
    new_enabled = gui.checkbox(title, enabled)
    clicked = False
    if selectable:
        if selected:
            gui.text(f"Selected: {title}", color=FORM)
        else:
            clicked = bool(gui.button(f"Select {title}"))
    return new_enabled, clicked


def slider(gui, label: str, value: float, lo: float, hi: float, unit: str = "", digits: int = None) -> float:
    """``slider_float`` that shows ``unit`` beside the value in the custom panel."""
    if is_native(gui):
        return gui.slider_float(label, value, lo, hi, unit=unit, digits=digits)
    return gui.slider_float(label, value, lo, hi)


def slider_int(gui, label: str, value: int, lo: int, hi: int, unit: str = "") -> int:
    if is_native(gui):
        return gui.slider_int(label, value, lo, hi, unit=unit)
    return gui.slider_int(label, value, lo, hi)


def hint(gui, *lines: str, caution: bool = False) -> None:
    """Draw a status/context note below a control.

    Use for cross-section or cross-tab prerequisites, where hiding the
    dependent control would make it vanish mysteriously (issue #51) — the
    control stays visible, but the reader is told why it's currently inert.
    Per Docs/BRAND.md: FAINT for ordinary context, CAUTION when the line
    explains that a currently-visible control has no effect right now.
    ``lines`` are joined and word-wrapped by the custom panel; GGUI draws
    one ``· ``-prefixed line each.
    """
    if is_native(gui):
        gui.hint(list(lines), caution=caution)
        return
    color = CAUTION if caution else FAINT
    for line in lines:
        gui.text(f"· {line}", color=color)


def legend(gui, items) -> None:
    """A colour key for a viewport overlay: ``items`` is a list of
    ``(text, (r, g, b))``. Native: a dot of each colour beside muted text.
    GGUI: each line drawn in its colour."""
    if is_native(gui):
        gui.legend(list(items))
        return
    for text, color in items:
        gui.text(text, color=color)


def colour_bar(gui, colors, marks=(), above=("", ""), below=("", ""), fallback=()) -> None:
    """A colour scale for a viewport overlay (see Panel.colour_bar).
    GGUI can't draw a gradient: it gets ``fallback``, a legend's items."""
    if is_native(gui):
        gui.colour_bar(colors, marks, above, below)
        return
    legend(gui, fallback)


def requires(gui, ok: bool, message: str) -> bool:
    """Draw a caution hint when a prerequisite is unmet; returns ``ok`` unchanged.

    Lets call sites read ``if requires(gui, some_flag, "..."):`` to both
    surface the dependency and gate follow-on logic in one line.
    """
    if not ok:
        hint(gui, message, caution=True)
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
