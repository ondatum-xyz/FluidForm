"""Shared widget helpers for the ControlsWindow tabs.

Color tokens follow Docs/BRAND.md: one accent (FLUX), one held-selection
color (FORM), a three-step neutral ramp, and three semantic status colors.
GGUI's sub_window API has no panel/widget styling hooks — text() is the only
widget that accepts a color — so these are the entire styling surface.
Colour means state, never category: no per-tab hues.
"""

# Brand — the two halves of "FluidForm".
FLUX = (0.24, 0.78, 0.82)  # cyan-teal: active/live/interactive state
FORM = (0.95, 0.68, 0.28)  # warm amber: a held selection (picked object, slice)

# Neutral ramp
INK   = (0.93, 0.94, 0.95)  # primary text: headings, panel labels
MUTED = (0.62, 0.65, 0.68)  # secondary text: readouts, counts, units
FAINT = (0.42, 0.45, 0.48)  # tertiary: hints, prerequisite notes, rules

# Semantic
POSITIVE = (0.45, 0.78, 0.54)  # completed (boot-log done lines)
CAUTION  = (0.95, 0.72, 0.34)  # control visible but currently has no effect
DANGER   = (0.89, 0.42, 0.37)  # precedes a destructive action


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


def heading(gui, text: str) -> None:
    """Draw a primary-emphasis text line (INK)."""
    gui.text(text, color=INK)


def readout(gui, text: str) -> None:
    """Draw a secondary readout line (MUTED) — counts, tiers, samples."""
    gui.text(text, color=MUTED)


def progress_bar(filled: int, total: int) -> str:
    """Render a plain ASCII progress bar: ``[====     ]``."""
    filled = max(0, min(filled, total))
    return "[" + "=" * filled + " " * (total - filled) + "]"


def cycle_button(gui, current_index: int, options: list, prefix: str = "") -> int:
    """Draw a button that cycles through ``options`` on each click."""
    if gui.button(f"{prefix}{options[current_index]}"):
        return (current_index + 1) % len(options)
    return current_index


def hint(gui, *lines: str, caution: bool = False) -> None:
    """Draw one or more ``· ``-prefixed status/context lines below a control.

    Use for cross-section or cross-tab prerequisites, where hiding the
    dependent control would make it vanish mysteriously (issue #51) — the
    control stays visible, but the reader is told why it's currently inert.
    Per Docs/BRAND.md: FAINT for ordinary context, CAUTION when the line
    explains that a currently-visible control has no effect right now.
    """
    color = CAUTION if caution else FAINT
    for line in lines:
        gui.text(f"· {line}", color=color)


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
