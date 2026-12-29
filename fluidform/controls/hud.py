"""Selection HUD: the picked object's identity and ``describe()`` values.

Drawn with the same ``Panel`` as the controls (no header, no input) into
the shared overlay, top-right so it never overlaps the controls panel.
Independent of ``show_controls`` — it appears whenever
``material_selection=True`` and something is picked.
"""

import time

from . import style as S
from .anim import Animator
from .panel import Input, Panel


class PickHUD:
    def __init__(self, ctx):
        self.ctx = ctx
        self.panel = Panel(ctx.fonts, ctx.atlas, ctx.metrics, Animator())
        self.panel.owner = "hud"
        self._sig = None
        self._last = -1.0
        self._gen = None
        self._mode = None

    def hide(self):
        self._sig = None
        self.ctx.overlay.remove("hud")

    def update(self, renderer):
        obj = renderer.picked_object
        if obj is None:
            if self._sig is not None:
                self.hide()
            return
        now = time.perf_counter()
        sig = (renderer.picked_object_id, id(obj))
        if (sig == self._sig and not self.panel.animating and now - self._last < S.IDLE_POLL_S
                and self._gen == self.ctx.atlas.generation and self._mode == S.mode):
            return
        self._sig, self._last, self._mode = sig, now, S.mode

        name = getattr(obj, "display_name", None) or type(obj).__name__
        describe = getattr(obj, "describe", None)
        info = describe() if callable(describe) else {}

        p, m = self.panel, self.ctx.metrics
        W, H = self.ctx.res
        w = int(256 * m.scale)
        p.begin(Input(), now, W - 0.02 * W - w, 0.02 * H, 0.6 * H, (W, H), width=w)
        p.begin_content(fade_key=sig)
        p.text(f"[{renderer.picked_object_id}] {name}", color=S.FORM)
        p.readout("Type", type(obj).__name__)
        p.readout("Enabled", "Yes" if bool(getattr(obj, "enabled", True)) else "No")
        for k, v in list(info.items())[:12]:
            p.readout(str(k), f"{v:.4g}" if isinstance(v, float) else str(v))
        prims, bbox = p.end()
        self._gen = self.ctx.atlas.generation
        self.ctx.overlay.submit("hud", prims, bbox)
