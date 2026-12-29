"""Boot/loading screen, drawn on the CPU with Pillow.

It is shown *while shaders compile*, so it must not need any shader of its
own: the frame is rasterised with Pillow and handed to the canvas as the
same packed-RGBA8 host buffer ``canvas.set_image`` builds internally.

``BootSequence`` is the model behind the screen (issue #153): an ordered
list of steps with timings, a progress estimate driven by elapsed time
against the durations recorded on the previous run, and a cold/cached
verdict per finished step. It is pure Python so tests can drive it with a
fake clock and no window.

``BootSequence``, the step estimates and ``source_fingerprint`` were built
for the Taichi renderer's multi-step kernel compile (0.3 and earlier). The
WGSL renderer draws the screen twice, before and after its one compile
(``viewer.Viewer.precompile``), through :func:`render`; the rest is kept
for its tests.
"""

import json
import os
import time

import numpy as np
from PIL import Image, ImageDraw

from . import style as S
from .text import mark_bitmap
from .. import __version__

_SS = 3  # supersampling for the card's rounded edges

# Fallback estimates (seconds) for a step with no recorded history: rough
# cold-compile times on Apple Silicon for a mid-sized scene.
DEFAULT_ESTIMATES = {
    "visibility": 20.0,
    "direct": 15.0,
    "overlays": 2.0,
    "ui": 0.3,
    "raytrace": 45.0,
    "direct_grid": 6.0,
}
_DEFAULT_EST = 5.0

# A finished step faster than this fraction of its recorded cold time was
# served by a compile cache (Taichi's offline cache, when this was written).
# Cached loads were typically 5-15% of cold.
_CACHED_FRACTION = 0.35
# Within a step the bar never claims more than this share of the step until
# the step actually finishes — an estimate that runs long parks short of full.
_STEP_CAP = 0.92


def _c8(c, a=1.0):
    return tuple(int(round(v * 255)) for v in c[:3]) + (int(round(a * 255)),)


def source_fingerprint(paths):
    """Newest mtime across *paths* (files or directories of .py files).

    Taichi's offline cache was keyed on kernel source, so if nothing here had
    changed since the last run the coming compile would most likely hit the
    cache. Cheap: one stat per file, no hashing.
    """
    newest = 0.0
    for p in paths:
        if not p:
            continue
        try:
            if os.path.isdir(p):
                for root, _dirs, files in os.walk(p):
                    for f in files:
                        if f.endswith(".py"):
                            newest = max(newest, os.path.getmtime(os.path.join(root, f)))
            elif os.path.exists(p):
                newest = max(newest, os.path.getmtime(p))
        except OSError:
            pass
    return round(newest, 3)


class TimingStore:
    """Per-script step durations from previous runs, kept as one JSON file.

    Layout: ``{script: {"fingerprint": f, "steps": {key: {"cold": s, "warm": s}}}}``.
    Every read/write is best-effort: a missing, corrupt or read-only file just
    means default estimates.
    """

    def __init__(self, path):
        self.path = path
        self.data = {}
        if path:
            try:
                with open(path) as fh:
                    d = json.load(fh)
                if isinstance(d, dict):
                    self.data = d
            except (OSError, ValueError):
                pass

    def entry(self, script):
        e = self.data.get(script)
        return e if isinstance(e, dict) else {}

    def record(self, script, fingerprint, key, seconds, cached):
        e = self.data.setdefault(script, {})
        e["fingerprint"] = fingerprint
        st = e.setdefault("steps", {}).setdefault(key, {})
        st["warm" if cached else "cold"] = round(float(seconds), 3)

    def save(self):
        if not self.path:
            return
        try:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            tmp = self.path + ".tmp"
            with open(tmp, "w") as fh:
                json.dump(self.data, fh, indent=1, sort_keys=True)
            os.replace(tmp, self.path)
        except OSError:
            pass


class BootSequence:
    """Ordered compile/load steps with time-based progress.

    ``plan`` is the list of step keys expected in this sequence, so the bar
    can weight the steps still to come; a ``begin()`` for a key not in the
    plan is appended to it.
    """

    def __init__(self, title, plan=(), store=None, script="", fingerprint=0.0,
                 cache_enabled=True, clock=time.perf_counter):
        self.title = title
        self.plan = list(plan)
        self.store = store
        self.script = script
        self.clock = clock
        self.cache_enabled = cache_enabled
        prev = store.entry(script) if store is not None else {}
        self._history = prev.get("steps", {}) if isinstance(prev.get("steps"), dict) else {}
        # Same sources as the recorded run → the offline cache should hit.
        self.expect_cached = bool(cache_enabled and prev
                                  and prev.get("fingerprint") == fingerprint
                                  and fingerprint)
        self.fingerprint = fingerprint
        self.steps = []          # dicts: key, label, detail, hint, est, t0, t1, status, kernels
        self.t0 = clock()
        self.done = False

    # ── estimates ──────────────────────────────────────────────────────────
    def _recorded(self, key):
        h = self._history.get(key)
        return h if isinstance(h, dict) else {}

    def estimate(self, key):
        h = self._recorded(key)
        if self.expect_cached and "warm" in h:
            return max(0.05, h["warm"])
        if "cold" in h:
            return max(0.05, h["cold"])
        return DEFAULT_ESTIMATES.get(key, _DEFAULT_EST)

    # ── step lifecycle ────────────────────────────────────────────────────
    @property
    def current(self):
        if self.steps and self.steps[-1]["t1"] is None:
            return self.steps[-1]
        return None

    def begin(self, key, label, detail=None, hint=None):
        self.finish()
        if key not in self.plan:
            self.plan.append(key)
        self.steps.append({"key": key, "label": label, "detail": detail, "hint": hint,
                           "est": self.estimate(key), "t0": self.clock(), "t1": None,
                           "status": None, "kernels": []})
        return self.steps[-1]

    def note_kernel(self, name):
        """A kernel finished its Python AST pass; its C++ compile is next."""
        cur = self.current
        if cur is not None:
            cur["kernels"].append(name)

    def finish(self):
        cur = self.current
        if cur is None:
            return None
        cur["t1"] = self.clock()
        dur = cur["t1"] - cur["t0"]
        cold = self._recorded(cur["key"]).get("cold")
        if not self.cache_enabled:
            cached = False
        elif cold is not None:
            cached = dur < _CACHED_FRACTION * cold
        else:
            # No history: assume a real compile unless it was near-instant.
            cached = dur < 0.5 and self.expect_cached
        cur["status"] = "cached" if cached else "compiled"
        if self.store is not None:
            self.store.record(self.script, self.fingerprint, cur["key"], dur, cached)
        return cur

    def complete(self):
        self.finish()
        self.done = True
        if self.store is not None:
            self.store.save()

    # ── derived state ─────────────────────────────────────────────────────
    def elapsed(self):
        return self.clock() - self.t0

    def progress(self):
        if self.done:
            return 1.0
        done_keys = [s["key"] for s in self.steps if s["t1"] is not None]
        ests = {k: self.estimate(k) for k in self.plan}
        for s in self.steps:
            ests[s["key"]] = s["est"]
        total = sum(ests.values()) or 1.0
        acc = sum(ests[k] for k in done_keys)
        cur = self.current
        if cur is not None:
            frac = min((self.clock() - cur["t0"]) / max(cur["est"], 1e-3), _STEP_CAP)
            acc += frac * cur["est"]
        return max(0.0, min(0.99, acc / total))

    def remaining(self):
        """Estimated seconds left, or None when there's nothing sensible to say."""
        if self.done:
            return 0.0
        started = {s["key"] for s in self.steps}
        rest = sum(self.estimate(k) for k in self.plan if k not in started)
        cur = self.current
        if cur is not None:
            rest += max(0.0, cur["est"] - (self.clock() - cur["t0"]))
        return rest

    def cache_note(self):
        if not self.cache_enabled:
            return "Offline cache off — every start compiles"
        if self.expect_cached:
            return "Sources unchanged — loading kernels from cache"
        return "First run after a change — compiling, later starts are faster"

    def log(self):
        """The screen's line items, in the dict shape ``render()`` draws."""
        out = []
        for s in self.steps:
            e = {"message": s["label"], "detail": None, "progress": None}
            if s["t1"] is not None:
                e["duration"] = s["t1"] - s["t0"]
                e["status"] = s["status"]
            else:
                e["detail"] = s["detail"]
                e["hint"] = s["hint"]
                if s["kernels"]:
                    e["kernel"] = s["kernels"][-1]
                e["progress"] = self.progress()
            out.append(e)
        if self.done and out:
            out[-1]["progress"] = 1.0
        return out


_CARDS = {}


def _card(cw, ch, s):
    """Supersampled rounded card with a soft edge, cached by size: the
    LANCZOS downsample is a third of a frame's cost and the card only
    changes size when a line is added."""
    key = (cw, ch, s, S.mode)
    card = _CARDS.get(key)
    if card is None:
        card = Image.new("RGBA", (cw * _SS, ch * _SS), (0, 0, 0, 0))
        ImageDraw.Draw(card).rounded_rectangle(
            (0, 0, cw * _SS - 1, ch * _SS - 1), radius=int(16 * s * _SS),
            fill=_c8(S.PANEL_BG, 1.0), outline=_c8(S.PANEL_EDGE, S.PANEL_EDGE[3]), width=_SS)
        card = card.resize((cw, ch), Image.LANCZOS)
        if len(_CARDS) > 16:
            _CARDS.clear()
        _CARDS[key] = card
    return card


def render(res, fonts, log, elapsed=None, scale=1.0, title="Starting", note=None,
           remaining=None):
    """Return the loading frame as a (W, H) uint32 array (field layout, y up).

    ``log`` is a list of ``{"message", "detail", "progress"}`` dicts, newest
    last, optionally with ``duration``/``status`` (finished steps) and
    ``hint``/``kernel`` (the current step). ``note`` is a footer line (cache
    status); ``remaining`` an estimate in seconds.
    """
    W, H = res
    img = Image.new("RGBA", (W, H), _c8(S.BACKDROP))
    s = scale
    pad = int(22 * s)
    lh = int(fonts.height("body") + 7 * s)
    last = log[-1] if log else {"message": "", "detail": None, "progress": None}
    n_lines = len(log) + (1 if last.get("detail") else 0)
    n_lines += 1 if last.get("kernel") else 0
    n_lines += 1 if last.get("hint") else 0
    n_lines += 1 if last.get("progress") is not None else 0
    n_lines += 1 if (elapsed is not None or remaining is not None) else 0
    n_lines += 1 if note else 0
    cw = int(460 * s)
    ch = int(pad * 2 + fonts.height("brand") + 14 * s + lh * n_lines)
    cx0, cy0 = (W - cw) // 2, (H - ch) // 2

    img.alpha_composite(_card(cw, ch, s), (cx0, cy0))

    d = ImageDraw.Draw(img)
    x = cx0 + pad
    xr = cx0 + cw - pad
    y = cy0 + pad
    brand = fonts.face("brand")
    small = fonts.face("small")
    mark = mark_bitmap(s)
    mh, mw = mark.shape
    colours = np.array([S.mark_color((i + 0.5) / mw) for i in range(mw)]) * 255 + 0.5
    logo = np.dstack([np.broadcast_to(colours[None].astype(np.uint8), (mh, mw, 3)), mark])
    img.alpha_composite(Image.fromarray(logo), (x, int(y + (fonts.height("brand") - mh) / 2 + 1)))
    bx = x + mw + 7 * s
    d.text((bx, y), "FluidForm", font=brand, fill=_c8(S.INK))
    d.text((bx + fonts.width("FluidForm", "brand") + 8 * s, y + fonts.height("brand") - fonts.height("small")),
           f"v{__version__}", font=small, fill=_c8(S.FAINT))
    d.text((xr, y + 1), title, font=small, fill=_c8(S.FAINT), anchor="ra")
    y += fonts.height("brand") + 14 * s

    body, mono = fonts.face("body"), fonts.face("mono")
    for i, e in enumerate(log):
        is_last = i == len(log) - 1 and e.get("duration") is None
        mark, mcol, tcol = ("›", S.FLUX, S.INK) if is_last else ("✓", S.POSITIVE, S.MUTED)
        d.text((x, y), mark, font=body, fill=_c8(mcol))
        d.text((x + 16 * s, y), e["message"], font=body, fill=_c8(tcol))
        if e.get("duration") is not None:
            tag = f"{e['duration']:.1f} s"
            if e.get("status"):
                tag += " · " + ("cached" if e["status"] == "cached" else "compiled")
            d.text((xr, y + 2 * s), tag, font=small, fill=_c8(S.FAINT), anchor="ra")
        y += lh
    if last.get("detail"):
        d.text((x + 16 * s, y), str(last["detail"]), font=small, fill=_c8(S.FAINT))
        y += lh
    if last.get("kernel"):
        d.text((x + 16 * s, y), f"Building {last['kernel']}", font=mono, fill=_c8(S.MUTED))
        y += lh
    if last.get("hint"):
        d.text((x + 16 * s, y), str(last["hint"]), font=small, fill=_c8(S.FLUX))
        y += lh
    if last.get("progress") is not None:
        p = max(0.0, min(1.0, float(last["progress"])))
        bx0, bx1 = x + 16 * s, xr - 44 * s
        bh = 4 * s
        by = y + fonts.height("body") * 0.5 - bh * 0.5
        d.rounded_rectangle((bx0, by, bx1, by + bh), radius=bh / 2, fill=_c8(S.mix(S.PANEL_BG[:3], S.TRACK[:3], S.TRACK[3])))
        if p > 0:
            d.rounded_rectangle((bx0, by, bx0 + max(bh, (bx1 - bx0) * p), by + bh), radius=bh / 2, fill=_c8(S.FLUX))
        d.text((xr, y), f"{int(p * 100)}%", font=mono, fill=_c8(S.INK), anchor="ra")
        y += lh
    if elapsed is not None or remaining is not None:
        parts = []
        if elapsed is not None:
            parts.append(f"Elapsed {elapsed:.1f} s")
        if remaining is not None and remaining >= 1.0:
            parts.append(f"about {remaining:.0f} s left")
        d.text((x + 16 * s, y), " · ".join(parts), font=small, fill=_c8(S.FAINT))
        y += lh
    if note:
        d.text((x + 16 * s, y), str(note), font=small, fill=_c8(S.FAINT))

    arr = np.asarray(img, dtype=np.uint8)[::-1].transpose(1, 0, 2)
    return np.ascontiguousarray(arr).view(np.uint32).reshape(W, H)
