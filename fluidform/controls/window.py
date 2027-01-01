"""ControlsWindow — the in-viewport controls panel for FluidForm.

The panel is drawn by FluidForm itself (``panel.Panel``: SDF shapes and
FreeType text rasterised into an overlay layer on wgpu — ``wgpu_overlay.py``
— which the window's presenter blends over the picture). It stays in the
same window and the same process: a separate OS-level toolkit was tried
once (tkinter) and reverted over conflicts with the single-threaded GPU
render loop.

Cost model: the tab code only runs when something could have changed —
pointer/keyboard activity over the panel, an animation in flight, or an
idle poll every ``style.IDLE_POLL_S`` for live readouts. The layer is
re-rasterised only when the drawn content actually differs. Otherwise a
frame costs a few cheap input queries plus the fused present.
"""

import time

from . import (build_tab, field_tab, fluid_tab, lighting_tab, material_tab, object_tab, reference_tab,
               render_tab, slicing_tab)
from .. import extensions
from . import style as S
from .widgets import f32_eq

# Key and button names as the window reports them (viewer.InputState)
_LMB, _MMB, _RMB, _SHIFT = "LMB", "MMB", "RMB", "Shift"
_LEFT, _RIGHT, _UP, _DOWN = "Left", "Right", "Up", "Down"


class ControlsWindow:
    """Controls panel, updated from the main render thread once per frame."""

    _f32_eq = staticmethod(f32_eq)

    def __init__(self, renderer):
        self.renderer = renderer
        self.rect = (0.02, 0.02, 0.25, 0.6)  # x, y, w, h (fractions, y down) — kept current

        self.current_tab = "Render"
        self.tabs = ["Render", "Build", "Lighting", "Slicing", "Object", "Reference"]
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

        # Drawing state is created lazily on the first update(), so a
        # ControlsWindow can be built against a renderer with no window.
        self.panel = None
        self._ctx = None
        self._keys = []
        self._press_events = 0
        self._prev_down = False
        self._prev_shift = False
        self._prev_mouse = None
        self._was_over = False
        self._last_pass = -1.0
        self._force = True
        self._atlas_gen = None
        self._mode = S.mode
        self.pass_count = 0  # tab-draw passes run (perf tests)
        self.input_passes = 0  # of those, the ones input drove (a click, a drag, keys): edits can follow

    @property
    def alive(self):
        return self.visible

    def close(self):
        self.visible = False
        if self._ctx is not None:
            self._ctx.overlay.remove("panel")
        cam = getattr(self.renderer, "camera", None)
        if cam is not None and getattr(cam, "ui_event_filter", None) == self._on_event:
            cam.ui_event_filter = None

    # ------------------------------------------------------------------
    # geometry / hit-testing (window-normalised, as the camera reports it)
    # ------------------------------------------------------------------
    def _to_px(self, x, y):
        W, H = self.renderer.res
        return x * W, (1.0 - y) * H

    def contains(self, x, y):
        """Check if coordinates (0..1) are inside the control panel.

        `x, y` come from Window.get_cursor_pos(), which is bottom-left
        origin with +y up. The panel is laid out top-down in buffer pixels,
        so flip y before comparing. A drag that started on the panel keeps
        "containing" the cursor until release, so a slider pulled past the
        panel edge doesn't start orbiting the camera.
        """
        if not self.visible:
            return False
        if self.panel is None:
            rx, ry, rw, rh = self.rect
            top_down_y = 1.0 - y
            return (rx <= x <= rx + rw) and (ry <= top_down_y <= ry + rh)
        if self.panel.capture():
            return True
        return self.panel.contains(*self._to_px(x, y))

    # ------------------------------------------------------------------
    # input
    # ------------------------------------------------------------------
    def _on_event(self, event):
        """Camera.update() offers each PRESS event here first; True consumes it.

        LMB presses over the panel are consumed so Ctrl+click picking never
        fires through it. While a numeric field is being edited every key is
        ours (so typing 'r' doesn't reset the camera and Escape cancels the
        edit instead of closing the window).
        """
        if not self.visible or self.panel is None:
            return False
        key = event.key
        if key == _LMB:
            pos = self.renderer.window.get_cursor_pos()
            if pos is not None and self.contains(pos[0], pos[1]):
                self._press_events += 1
                return True
            return False
        if key in (_MMB, _RMB):
            return False
        if self.panel.wants_keyboard:
            self._keys.append(key)
            return True
        if key in (_LEFT, _RIGHT) and self.panel.hot_kind == "slider":
            self._keys.append(key)
            return True
        if key in (_UP, _DOWN) and self._was_over:
            self._keys.append(key)
            return True
        return False

    def _poll_input(self):
        from .panel import Input
        w = self.renderer.window
        pos = w.get_cursor_pos()
        mx = my = None
        if pos is not None:
            mx, my = self._to_px(pos[0], pos[1])
        down = bool(w.is_pressed(_LMB))
        fast = self._press_events
        self._press_events = 0
        pressed = (down and not self._prev_down) or fast > 0
        released = (not down) and (self._prev_down or fast > 0)
        shift = bool(w.is_pressed(_SHIFT))
        moved = (mx, my) != self._prev_mouse
        keys, self._keys = self._keys, []
        inp = Input(mx, my, down, pressed, released, shift, keys, moved)
        changed_mods = shift != self._prev_shift
        self._prev_down, self._prev_shift, self._prev_mouse = down, shift, (mx, my)
        return inp, changed_mods

    # ------------------------------------------------------------------
    # per-frame update
    # ------------------------------------------------------------------
    def _ensure_panel(self):
        if self.panel is not None:
            return
        from .anim import Animator
        from .panel import Panel
        self._ctx = self.renderer._ui_context()
        c = self._ctx
        self.panel = Panel(c.fonts, c.atlas, c.metrics, Animator())
        W, H = self.renderer.res
        self.panel.pos = (self.rect[0] * W, self.rect[1] * H)
        cam = getattr(self.renderer, "camera", None)
        if cam is not None:
            cam.ui_event_filter = self._on_event

    def update(self):
        """Draw and update the controls panel. Must be called once per frame."""
        if not self.visible:
            return
        self._ensure_panel()
        inp, changed_mods = self._poll_input()
        now = time.perf_counter()
        p = self.panel
        over = inp.mx is not None and (p.contains(inp.mx, inp.my) or p.capture())
        activity = (inp.keys or inp.pressed or inp.released
                    or (inp.moved and (over or self._was_over))
                    or (changed_mods and p.capture()))
        self._was_over = over
        if self._atlas_gen != self._ctx.atlas.generation or self._mode != S.mode:
            self._force, self._mode = True, S.mode
        if not (activity or self._force or p.animating or now - self._last_pass >= S.IDLE_POLL_S):
            return
        self._force = False
        self._last_pass = now
        if activity:
            self.input_passes += 1
        self._run_pass(inp, now)

    def _stats(self):
        r = self.renderer
        fps = float(getattr(r, "_fps", 0.0) or 0.0)
        parts = [f"{fps:4.1f} fps"]
        try:
            parts.append(f"{int(r._rt_frame_count)} spp")
        except Exception:
            pass
        return "  ".join(parts)

    def _run_pass(self, inp, now):
        p = self.panel
        W, H = self.renderer.res
        m = self._ctx.metrics
        x, y = p.pos
        max_h = max(min(0.9 * H, 0.98 * H - y), 120.0 * m.scale)
        for k in inp.keys:
            if k in ("Up", "Down") and not p.wants_keyboard:
                p.scroll_by((-1 if k == "Up" else 1) * 48 * m.scale)
        p.begin(inp, now, x, y, max_h, (W, H))
        p.header(self._stats())
        for name in getattr(self.renderer, "extra_tabs", ()):        # a library's own tab, opened when it comes
            if name not in self.tabs:
                self.tabs.append(name)
                self.current_tab = name
        new_tab = p.tab_bar(self.tabs, self.current_tab)
        if p.begin_content(fade_key=self.current_tab):
            self._draw_tab(p)
        prims, bbox = p.end()
        self._atlas_gen = self._ctx.atlas.generation
        if new_tab != self.current_tab:
            self.current_tab = new_tab
            self._force = True
        self._ctx.overlay.submit("panel", prims, bbox)
        x0, y0, x1, y1 = p.rect
        self.rect = (x0 / W, y0 / H, (x1 - x0) / W, (y1 - y0) / H)
        self.pass_count += 1

    def _draw_tab(self, w):
        tab = self.current_tab
        if tab == "Render":
            render_tab.draw(w, self.renderer, self._section_open)
        elif tab == "Build":
            build_tab.draw(w, self.renderer, self._section_open)
        elif tab == "Lighting":
            lighting_tab.draw(w, self.renderer, self._section_open)
        elif tab == "Slicing":
            slicing_tab.draw(w, self.renderer, self._section_open)
        elif tab == "Object":
            object_tab.draw(w, self.renderer, self._section_open)
        elif tab == "Reference":
            reference_tab.draw(w, self.renderer, self._section_open)
        elif tab == "Field":
            field_tab.draw(w, self.renderer, self._section_open)
        elif tab == "Material":
            material_tab.draw(w, self.renderer, self._section_open)
        elif tab == "Fluid":
            fluid_tab.draw(w, self.renderer, self._section_open, self._fluid_spawn_state)
        else:
            for s in extensions.panel_sections(tab):
                s.draw(w, self.renderer, self._section_open)
