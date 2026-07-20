"""Shared widget helpers for the ControlsWindow tabs."""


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
