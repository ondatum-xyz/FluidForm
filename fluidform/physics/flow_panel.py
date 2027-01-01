"""The Flow tab of the controls panel: a solved flow's streamlines, slices and cloud, live.

`fluidform.physics.flow.show_panel` makes the `FlowView` and opens the tab. Asking the solver's
result again takes seconds, too long for a slider, so the view reads it once, onto a fine grid
(`Sampled`), and draws from that with the same functions a script uses.
"""

import numpy as np

from ..controls.widgets import colour_bar, cycle_button, hint, readout, section, slider, slider_int
from .view import stress_ramp


class Sampled:
    """A flow read once onto a grid: what `analyse` returned as far as drawing goes, and quick to ask.
    ``grid`` is (nx, ny, nz, n): velocity (m/s), each of ``fields`` but the speed, distance to the wall (mm)."""

    def __init__(self, grid, lo, hi, axis, width, speed, settled=True, text="", fields=None):
        from .flow import FIELDS, KEYS
        self.fields = dict(fields or FIELDS)
        self.names = [KEYS.get(q, q) for q in self.fields if q != "speed"]
        self.grid = np.moveaxis(np.asarray(grid, np.float32), -1, 0)
        self.box, self.axis = (np.asarray(lo, float), np.asarray(hi, float)), int(axis)
        self.width, self.speed, self.settled, self.text = float(width), float(speed), bool(settled), str(text)

    @classmethod
    def of(cls, result, cells=4_000_000):
        """Read ``result`` at up to ``cells`` points over the part of its box that holds the fluid."""
        def points(a, b, h):
            axes = [np.linspace(p, q, int(np.ceil((q - p) / h)) + 1) for p, q in zip(a, b)]
            return np.stack(np.meshgrid(*axes, indexing="ij"), -1)

        from .flow import KEYS, fields_of
        fields = fields_of(result)
        lo, hi = (np.asarray(b, float) for b in result.box)
        h = max(result.width / 12, float(((hi - lo).prod() / 1e6) ** (1 / 3)))
        P = points(lo, hi, h).reshape(-1, 3)
        wet = P[result.near(P)["gap"] > -h]
        a, b = np.maximum(wet.min(0) - h, lo), np.minimum(wet.max(0) + h, hi)
        a[result.axis], b[result.axis] = lo[result.axis], hi[result.axis]
        P = points(a, b, max(result.width / 50, float(((b - a).prod() / cells) ** (1 / 3))))
        shape, P, read = P.shape[:3], P.reshape(-1, 3), []
        for i in range(0, len(P), 400_000):
            q = result.near(P[i:i + 400_000])
            read.append(np.column_stack([q["v"], *(q[KEYS.get(k, k)] for k in fields if k != "speed"), q["gap"]]).astype(np.float32))
        return cls(np.concatenate(read).reshape(*shape, -1), a, b, result.axis, result.width, result.speed,
                   getattr(result, "settled", True), result, fields)

    def near(self, points):
        """As the result's own ``near``, between the grid's points in straight lines."""
        lo, hi = self.box
        n = np.array(self.grid.shape[1:])
        x = np.clip((np.asarray(points, float).reshape(-1, 3) - lo) / (hi - lo) * (n - 1), 0, n - 1)
        i = np.minimum(x.astype(np.int64), n - 2)
        f = (x - i).astype(np.float32)
        flat, at = self.grid.reshape(len(self.grid), -1), (i[:, 0] * n[1] + i[:, 1]) * n[2] + i[:, 2]
        out = np.zeros((len(flat), len(at)), np.float32)
        for a in (0, 1):
            for b in (0, 1):
                for c in (0, 1):
                    w = np.where(a, f[:, 0], 1 - f[:, 0]) * np.where(b, f[:, 1], 1 - f[:, 1]) * np.where(c, f[:, 2], 1 - f[:, 2])
                    out += w * flat[:, at + (a * n[1] + b) * n[2] + c]
        out = out.astype(float)
        return dict(zip(self.names, out[3:]), v=out[:3].T, gap=out[-1])


class FlowView:
    """What the Flow tab shows of one flow. Set its attributes, then `apply` draws what changed."""
    def __init__(self, result, lines=True, slices=False, volume=False, quantity=None):
        self.flow = result if isinstance(result, Sampled) else Sampled.of(result)
        lo, hi = self.flow.box
        from .flow import _field
        quantity = quantity or next(iter(self.flow.fields))
        _field(self.flow, quantity)                          # refuses one it hasn't got
        self.quantity, self.low, self.high = quantity, None, None
        self.lines, self.count, self.thickness, self.behind, self.pulses = lines, 100, 1.0, 0.12, True
        self.slices, self.across, self.at, self.cut = slices, 2, [float(m) for m in (lo + hi) / 2], False
        self.volume, self.strength, self.band, self.between = volume, 0.85, False, None
        self.error, self._drawn = "", {}
        g = self.flow.grid
        wet = g[-1] > 0
        self._wet = {"speed": np.linalg.norm(g[:3, wet], axis=0)} | {
            q: g[3 + i][wet] for i, q in enumerate(k for k in self.flow.fields if k != "speed")}
        self.auto_range()

    def auto_range(self):
        """Colours from the 1st to the 99th percentile over the fluid, speed and Mach number from 0."""
        from .flow import _span
        self.low, self.high = _span(self._wet[self.quantity], self.quantity, None, None)
        self.between = (self.low, 0.5 * (self.low + self.high))

    def limits(self):
        """The lowest and highest value of the quantity shown."""
        from .flow import ZERO
        v = self._wet[self.quantity]
        return min(float(v.min()), 0.0 if self.quantity in ZERO else np.inf), float(v.max())

    def apply(self, scene, dragging=False):
        """Bring the scene's overlays up to what is set. While a slider is ``dragging`` only the slice
        follows, coarsely; the rest waits for its release."""
        from . import flow
        from ..overlays import FieldSlice, FieldVolume, LineSet
        colours = (self.quantity, self.low, self.high)
        k = dict(quantity=self.quantity, vmin=self.low, vmax=self.high)
        fine = 40 if dragging else 90
        jobs = [(LineSet, self.lines, (*colours, self.count, self.thickness, self.behind, self.pulses), dragging, lambda: flow.show_lines(
                    scene, self.flow, count=self.count, radius=self.flow.width / 70 * self.thickness, behind=self.behind, pulses=self.pulses, **k)),
                (FieldSlice, self.slices, (*colours, self.across, self.at[self.across]), False, lambda: flow.show_slice(
                    scene, self.flow, across="xyz"[self.across], at=self.at[self.across], pixels=fine, **k)),
                (FieldVolume, self.volume, (*colours, self.strength, self.band and self.between), dragging, lambda: flow.show_volume(
                    scene, self.flow, between=self.between if self.band else None, strength=self.strength, **k))]
        for kind, on, key, wait, draw in jobs:
            was, sharp = self._drawn.get(kind, (None, True))
            if not on:
                if was is not None:
                    flow._put(scene, kind, [])
                    self._drawn[kind] = (None, True)
                continue
            coarse = dragging and kind is FieldSlice
            if (key == was and (sharp or dragging)) or (wait and was is not None):
                continue
            self._drawn[kind] = (key, not coarse)
            if kind is FieldSlice:
                self.error = ""
            try:
                draw()
            except ValueError as e:                          # a slice that misses the fluid
                flow._put(scene, kind, [])
                self.error = str(e)

    def cut_part(self, scene):
        """Cut the scene at the slice, on the camera's side of it, or (``cut`` False) stop."""
        s, n = scene.slices[0], [0.0, 0.0, 0.0]
        n[self.across] = 1.0
        at = self.at[self.across]
        state = 0 if not self.cut else 1 if float(np.dot(scene.camera.pos, n)) >= at else 2
        s.data, s.state, s.visuals = (*n, at), state, 0
        scene._scene_dirty = True


def draw_flow(gui, r, state):
    """The Flow tab: what to colour by and between, then the lines, the slice and the cloud."""
    view = getattr(r, "flow_view", None)
    from .flow import FIELDS
    if view is None:
        hint(gui, "To see a flow here, solve it in the script:", "flow.show_panel(scene, flow.analyse(part, 1.0))")
        return
    if not view.flow.settled:
        hint(gui, "This flow had not settled when it stopped: don't use its numbers", caution=True)
    fields = view.flow.fields
    if view.quantity not in fields:                              # speed, which every flow has
        fields = {view.quantity: FIELDS[view.quantity], **fields}
    names, k = list(fields), list(fields).index(view.quantity)
    picked = cycle_button(gui, k, [w[:1].upper() + w[1:] for w, _ in fields.values()])        # full width: no label
    if picked != k:
        view.quantity = names[picked]
        view.auto_range()
    warm = view.quantity == "warm"
    unit, by = ("%", 100.0) if warm else (fields[view.quantity][1], 1.0)        # shown as value x by
    a, b = view.limits()

    def pick(label, value):
        shown = slider(gui, label, value * by, a * by, b * by, unit=unit)
        return value if shown == value * by else shown / by
    colour_bar(gui, stress_ramp(np.linspace(0, 1, 17)), below=(f"{view.low * by:.4g} {unit}", f"{view.high * by:.4g} {unit}"))
    if warm:
        hint(gui, "0%: as it comes in at the inlet; 100%: the walls")
    view.low = min(pick("Blue At", view.low), view.high)
    view.high = max(pick("Red At", view.high), view.low + 1e-6 * (b - a))
    if gui.button("Fit Colours"):
        view.auto_range()

    if section(gui, state, "flow_lines", "Streamlines", summary="On" if view.lines else "Off"):
        view.lines = bool(gui.checkbox("Show Lines", view.lines))
        if view.lines:
            view.count = slider_int(gui, "Lines", view.count, 10, 400)
            view.thickness = slider(gui, "Thickness", view.thickness, 0.3, 4.0)
            view.behind = slider(gui, "Through Metal", view.behind, 0.0, 1.0)
            view.pulses = bool(gui.checkbox("Moving Pulses", view.pulses))

    if section(gui, state, "flow_slice", "Slice", summary="On" if view.slices else "Off"):
        view.slices = bool(gui.checkbox("Show Slice", view.slices))
        before = (view.across, view.at[view.across], view.cut)
        view.across = cycle_button(gui, view.across, ["X", "Y", "Z"], prefix="Across: ")
        lo, hi = (float(e[view.across]) for e in view.flow.box)
        view.at[view.across] = slider(gui, "Position", view.at[view.across], lo, hi, unit="mm")
        view.cut = bool(gui.checkbox("Cut Part Here", view.cut))
        if (view.across, view.at[view.across], view.cut) != before and (view.cut or before[2]):
            view.cut_part(r)
        if view.slices and view.error:
            hint(gui, view.error, caution=True)

    if section(gui, state, "flow_volume", "3D Field", summary="On" if view.volume else "Off"):
        view.volume = bool(gui.checkbox("Show Field", view.volume))
        if view.volume:
            view.strength = slider(gui, "Strength", view.strength, 0.05, 0.99)
            view.band = bool(gui.checkbox("One Band Only", view.band))
            if view.band:
                low = pick("From", view.between[0])
                view.between = (low, max(pick("To", view.between[1]), low))

    if str(view.flow.text) and section(gui, state, "flow_result", "Result", default_open=False):
        for part in str(view.flow.text).replace(", ", "; ").split("; "):
            readout(gui, part[:1].upper() + part[1:])
    capture = getattr(gui, "capture", None)
    view.apply(r, dragging=bool(callable(capture) and capture()))
