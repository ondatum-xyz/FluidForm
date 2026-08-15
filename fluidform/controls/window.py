"""ControlsWindow — Taichi GGUI-based controls panel for FluidForm.

Uses Taichi's built-in GGUI immediate-mode sub_window API (drawn inside the
same ti.ui.Window as the 3D viewport) rather than a separate OS-level
toolkit — this project previously tried a separate tkinter window and
reverted it due to library conflicts with the single-threaded GPU render
loop.
"""

from . import field_tab, fluid_tab, lighting_tab, material_tab, object_tab, reference_tab, render_tab, slicing_tab
from .widgets import f32_eq, FAINT


class ControlsWindow:
    """Taichi GGUI controls window, updated from the main render thread."""

    _f32_eq = staticmethod(f32_eq)

    def __init__(self, renderer):
        self.renderer = renderer
        self.rect = (0.02, 0.02, 0.25, 0.6) # x, y, w, h

        self.current_tab = "Render"
        self.tabs = ["Render", "Lighting", "Slicing", "Object", "Reference"]
        if self.renderer.has_field:
            self.tabs.append("Field")
        # Material editor tab is opt-in: requires material_selection=True on the
        # Scene so that the object picker is also active (tab is useless without it).
        if getattr(self.renderer, "material_selection", False):
            self.tabs.append("Material")
        if self.renderer.fluid_systems:
            self.tabs.append("Fluid")

        # Persistent collapsible-section open/closed state, shared across tabs.
        self._section_open = {}

        # Fluid spawn parameters (persistent UI state)
        self._fluid_spawn_state = {"count": 200, "height": 5.0, "size": 2.0}

        self.visible = True

    @property
    def alive(self):
        return self.visible

    def close(self):
        self.visible = False

    def contains(self, x, y):
        """Check if coordinates (0..1) are inside the control window.

        `x, y` come from Window.get_cursor_pos(), which is bottom-left
        origin with +y up. `self.rect` is in gui.sub_window's coordinate
        space (x, y, w, h), where (x, y) is the top-left corner with +y
        down. Flip y before comparing so the hit-test matches where the
        panel is actually drawn.
        """
        if not self.visible: return False
        rx, ry, rw, rh = self.rect
        top_down_y = 1.0 - y
        return (rx <= x <= rx + rw) and (ry <= top_down_y <= ry + rh)

    def update(self):
        """Draw and update the controls window. Must be called once per frame."""
        if not self.visible:
            return

        gui = self.renderer.window.get_gui()

        with gui.sub_window("FluidForm Controls", *self.rect) as w:
            # button() can't take a color, so the active tab is marked by the
            # ● glyph (see Docs/BRAND.md §3/§5) rather than a duplicate,
            # separately-colored text line — one row per tab, not two.
            for tab_name in self.tabs:
                is_active = tab_name == self.current_tab
                if w.button(f"{'●' if is_active else '·'} {tab_name}"):
                    self.current_tab = tab_name

            w.text("─" * 40, color=FAINT)

            if self.current_tab == "Render":
                render_tab.draw(w, self.renderer, self._section_open)
            elif self.current_tab == "Lighting":
                lighting_tab.draw(w, self.renderer, self._section_open)
            elif self.current_tab == "Slicing":
                slicing_tab.draw(w, self.renderer, self._section_open)
            elif self.current_tab == "Object":
                object_tab.draw(w, self.renderer, self._section_open)
            elif self.current_tab == "Reference":
                reference_tab.draw(w, self.renderer, self._section_open)
            elif self.current_tab == "Field":
                field_tab.draw(w, self.renderer, self._section_open)
            elif self.current_tab == "Material":
                material_tab.draw(w, self.renderer, self._section_open)
            elif self.current_tab == "Fluid":
                fluid_tab.draw(w, self.renderer, self._section_open, self._fluid_spawn_state)
