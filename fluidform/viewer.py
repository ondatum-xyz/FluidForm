"""The Scene's window on wgpu: the WGSL path tracer, the controls panel and camera input.

A windowed ``Scene`` opens a :class:`Window` (rendercanvas on glfw). The window offers
what ``Camera.update`` and the controls panel read (``running``, ``get_events``,
``is_pressed``, ``get_cursor_pos``, with GGUI's key names: "LMB",
"Shift", "Escape", ...), plus wheel zoom and resizing.

A :class:`Viewer` per scene does each frame's work: ``SceneSync`` keeps a
``PathSession`` in step with the scene's objects, materials, lights and editor state;
the session renders on the GPU; the panel and selection HUD rasterise into a
``WgpuOverlay`` layer; :class:`Presenter` blends the layer over the session's display
buffer, in place on the same device. Ctrl+click
picks through a WGSL trace. ``Scene.render()``, ``show()``, ``precompile()`` and
``start()`` delegate here, so the usual loop runs as before. A headless scene gets a
Viewer on a :class:`HeadlessWindow` on its first render (:func:`headless`): the same
session and sync with nothing on screen, read back with ``Scene.frame_image()``.

Fluids step on NumPy (``FluidSystem.update``) each frame, as ``Scene.render`` steps
them; their particles, and a point cloud's points, are re-read into the WGSL scene
when they change (``version``). :func:`unsupported` says why a scene can't be drawn
(an object with no IR form, such as a user ``direct_sdf`` class).
"""
from __future__ import annotations

import logging
import math
import os
import time

import numpy as np

log = logging.getLogger(__name__)

# rendercanvas key names -> the names Camera and the panel use (GGUI's); letters arrive lower case
KEYS = {"ArrowUp": "Up", "ArrowDown": "Down", "ArrowLeft": "Left", "ArrowRight": "Right",
        "Enter": "Return", "Backspace": "BackSpace", "Escape": "Escape", "Shift": "Shift",
        "Control": "Control", "Alt": "Alt", "Meta": "Super", "Tab": "Tab", "Delete": "Delete"}
BUTTONS = {1: "LMB", 2: "RMB", 3: "MMB"}
PRESS, RELEASE = "Press", "Release"

WHEEL_ZOOM = 0.0015      # Camera._zoom delta per wheel unit (a notch is about 100)
WHEEL_ORBIT = 0.002      # log of the auto-orbit speed per wheel unit, with O held (a notch is about 20%)
WHEEL_SCROLL = 0.5       # panel scroll (pixels) per wheel unit


def available() -> bool:
    """True if the WGSL window can open: wgpu with an adapter, and rendercanvas with glfw
    (looked for, not imported)."""
    import importlib.util
    try:
        if importlib.util.find_spec("rendercanvas") is None or importlib.util.find_spec("glfw") is None:
            return False
        from .ir import wgsl_run
        return wgsl_run.available()
    except Exception:
        return False


def unsupported(scene) -> str | None:
    """Why the WGSL renderer can't draw ``scene`` yet, or None if it can (reads only
    ``objects``, so it works part way through ``Scene.__init__``)."""
    for o in scene.objects:
        try:
            o.to_ir()
        except Exception as e:                       # noqa: BLE001
            return f"{type(o).__name__} has no IR form ({e})"
    return None


_TAICHI_GONE = ("Taichi's renderer was removed in 0.3: the WGSL path tracer is the only renderer. "
                "Drop backend='taichi' / FLUIDFORM_BACKEND=taichi")


def resolve_backend(backend, headless) -> str:
    """The Scene's renderer: always "wgsl". ``backend`` (or ``FLUIDFORM_BACKEND``) may still
    name it; "taichi" is an error as an argument and a logged warning as the environment
    variable. A window needs wgpu with an adapter, rendercanvas and glfw; a headless scene
    needs wgpu installed, and finds out whether it has an adapter on its first render
    (:func:`headless`)."""
    if backend is not None and str(backend).strip().lower() not in ("wgsl",):
        if str(backend).strip().lower() == "taichi":
            raise ValueError(_TAICHI_GONE)
        raise ValueError(f"backend must be 'wgsl', got {backend!r}")
    env = os.environ.get("FLUIDFORM_BACKEND", "").strip().lower()
    if env == "taichi":
        log.warning(f"[FluidForm] FLUIDFORM_BACKEND=taichi is ignored. {_TAICHI_GONE}")
    elif env not in ("", "wgsl"):
        raise ValueError(f"FLUIDFORM_BACKEND must be 'wgsl', got {env!r}")
    if headless:
        import importlib.util
        if importlib.util.find_spec("wgpu") is None:
            raise RuntimeError("FluidForm renders with wgpu, which is missing: pip install wgpu")
    elif not available():
        raise RuntimeError("the window needs wgpu (with a GPU adapter), rendercanvas and glfw: "
                           "pip install wgpu rendercanvas glfw")
    return "wgsl"


class Event:
    """A key or button event, as :meth:`Window.get_events` returns them."""

    __slots__ = ("key", "type")

    def __init__(self, key, type):
        self.key, self.type = key, type

    def __repr__(self):
        return f"Event({self.key!r}, {self.type!r})"


class InputState:
    """Pointer, buttons, keys and wheel, fed with rendercanvas events (:meth:`feed`) and
    read by ``Camera.update`` and the panel. Separate from :class:`Window` so tests can drive it."""

    def __init__(self, size):
        self.size = (float(size[0]), float(size[1]))
        self.pos = None
        self.down = set()
        self.events = []
        self.wheel = 0.0
        self.presses = 0          # key presses so far (one may toggle a setting the view reads)

    def feed(self, ev):
        k = ev["event_type"]
        if "x" in ev and "y" in ev:
            self.pos = (float(ev["x"]), float(ev["y"]))
        for m in ev.get("modifiers", ()) or ():
            self.down.add(KEYS.get(m, m))
        if k in ("pointer_down", "pointer_up"):
            name = BUTTONS.get(ev.get("button"))
            if name is None:
                return
            if k == "pointer_down":
                self.down.add(name)
                self.events.append(Event(name, PRESS))
            else:
                self.down.discard(name)
                self.events.append(Event(name, RELEASE))
        elif k in ("key_down", "key_up"):
            key = ev.get("key", "")
            name = KEYS.get(key, key.lower() if len(key) == 1 else key)
            if k == "key_down":
                self.down.add(name)
                self.events.append(Event(name, PRESS))
                self.presses += 1
            else:
                self.down.discard(name)
                self.events.append(Event(name, RELEASE))
            if name in ("Shift", "Control", "Alt", "Super") and k == "key_up":
                self.down.discard(name)
        elif k == "wheel":
            self.wheel += float(ev.get("dy", 0.0))
        if k in ("pointer_up", "pointer_down", "pointer_move"):
            mods = {KEYS.get(m, m) for m in ev.get("modifiers", ()) or ()}
            for m in ("Shift", "Control", "Alt", "Super"):
                if m not in mods:
                    self.down.discard(m)

    def take_events(self, kind=None):
        evs = self.events if kind is None else [e for e in self.events if e.type == kind]
        self.events = []
        return evs

    def take_wheel(self):
        w, self.wheel = self.wheel, 0.0
        return w

    def is_pressed(self, *keys):
        return any(k in self.down for k in keys)

    def cursor(self):
        """The pointer: (x, y) in [0, 1], y up; None before it is seen."""
        if self.pos is None:
            return None
        w, h = self.size
        return (self.pos[0] / w, 1.0 - self.pos[1] / h)


class Window:
    """A rendercanvas (glfw) window on the WGSL renderer's device."""
    THEME_POLL_S = 0.5

    def __init__(self, title, res, vsync=False):
        from rendercanvas.glfw import RenderCanvas
        from . import app_identity
        from .ir import wgsl_run
        self.device = wgsl_run._get_device()
        app_identity.before_window()
        self.canvas = RenderCanvas(size=tuple(int(x) for x in res), title=title, update_mode="manual",
                                   vsync=vsync, present_method="screen")
        app_identity.after_window(getattr(self.canvas, "_window", None))
        self._theme_t = -1.0
        self.follow_theme()
        self.context = self.canvas.get_context("wgpu")
        fmt = self.context.get_preferred_format(self.device.adapter)
        # the display is tone mapped already: write it as is, not through an sRGB encode
        self.format = fmt[:-5] if fmt.endswith("-srgb") else fmt
        self.context.configure(device=self.device, format=self.format)
        self.input = InputState(res)
        self._draw = None
        self.canvas.add_event_handler(self.input.feed, "pointer_move", "pointer_down", "pointer_up",
                                      "wheel", "key_down", "key_up")
        self.canvas.request_draw(self._paint)

    # ---- what Camera.update and the panel read ------------------------------------
    @property
    def running(self):
        return not self.canvas.get_closed()

    @running.setter
    def running(self, value):
        if not value:
            self.canvas.close()

    def follow_theme(self):
        """The panel's colours and the icon in the system's light or dark mode, looked up
        every THEME_POLL_S so a change shows while the window is open."""
        now = time.perf_counter()
        if self._theme_t >= 0.0 and now - self._theme_t < self.THEME_POLL_S:
            return
        self._theme_t = now
        from . import app_identity
        from .controls import style
        style.set_mode(app_identity.follow_theme(getattr(self.canvas, "_window", None)))

    def poll(self):
        """Pump the OS events into :attr:`input` (``get_events`` does this too)."""
        if not self.canvas.get_closed():
            self.canvas._process_events()
        self.input.size = self.logical_size()

    def get_events(self, kind=None):
        self.poll()
        return self.input.take_events(kind)

    def is_pressed(self, *keys):
        return self.input.is_pressed(*keys)

    def get_cursor_pos(self):
        return self.input.cursor()

    def show(self):
        """No-op: :meth:`present` puts each frame on screen."""

    def close(self):
        self.canvas.close()

    # ---- the wgpu side ------------------------------------------------------------
    def logical_size(self):
        w, h = self.canvas.get_logical_size()
        return (max(1.0, float(w)), max(1.0, float(h)))

    def physical_size(self):
        return tuple(int(x) for x in self.canvas.get_physical_size())

    def present(self, draw):
        """Run ``draw(texture_view, physical_size)`` on the next surface texture and show it."""
        if self.canvas.get_closed():
            return
        self._draw = draw
        self.canvas.force_draw()

    def _paint(self):
        if self._draw is None:
            return
        self._draw(self.context.get_current_texture().create_view(), self.physical_size())


PRESENT_WGSL = """
// res (the render's size), phys (the surface's), layer row length, then whether DISP is read;
// rbox: the reference image's box (x0, y0, w, h in render pixels, y up); rimg: its size,
// opacity and whether there is one
struct U { res: vec2<f32>, phys: vec2<f32>, lw: f32, has_disp: f32, has_over: f32, pad: f32,
           rbox: vec4<f32>, rimg: vec4<f32> };
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> LAYER: array<u32>;
@group(0) @binding(2) var<storage, read> DISP: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> REF: array<vec4<f32>>;
@group(0) @binding(4) var OVER: texture_2d<f32>;       // Scene.overlays, premultiplied, at the surface's size
struct VOut { @builtin(position) pos: vec4<f32> };
@vertex fn vs(@builtin(vertex_index) i: u32) -> VOut {
    var p = array<vec2<f32>, 3>(vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
    var o: VOut; o.pos = vec4(p[i], 0.0, 1.0); return o;
}
@fragment fn fs(v: VOut) -> @location(0) vec4<f32> {
    // the render pixel under this surface pixel (HiDPI, or a resize still settling)
    let px = vec2<u32>(min(v.pos.xy * u.res / u.phys, u.res - vec2(1.0)));
    let h = u32(u.res.y);
    var c = vec3<f32>(0.0);
    // the session indexes i * h + j with j up; the window's y runs down
    if (u.has_disp > 0.5) { c = clamp(DISP[px.x * h + (h - 1u - px.y)].xyz, vec3(0.0), vec3(1.0)); }
    if (u.has_over > 0.5) {
        let l = textureLoad(OVER, vec2<i32>(v.pos.xy), 0);
        c = l.xyz + c * (1.0 - l.w);
    }
    // the reference image (Scene.import_reference_image): a box over the picture, under the panel
    if (u.rimg.w > 0.5) {
        let fx = f32(px.x) + 0.5;
        let fy = f32(h) - f32(px.y) - 0.5;
        if (fx >= u.rbox.x && fx < u.rbox.x + u.rbox.z && fy >= u.rbox.y && fy < u.rbox.y + u.rbox.w) {
            let sx = min(u32((fx - u.rbox.x) / u.rbox.z * u.rimg.x), u32(u.rimg.x) - 1u);
            let sy = min(u32((1.0 - (fy - u.rbox.y) / u.rbox.w) * u.rimg.y), u32(u.rimg.y) - 1u);
            let t = REF[sy * u32(u.rimg.x) + sx];
            c = c * (1.0 - u.rimg.z * t.w) + t.xyz * (u.rimg.z * t.w);
        }
    }
    // the premultiplied panel layer over the picture, then truncate to 8 bits
    let l = LAYER[px.y * u32(u.lw) + px.x];
    if (l != 0u) {
        let a = f32((l >> 24u) & 255u) / 255.0;
        let ui = vec3<f32>(f32(l & 255u), f32((l >> 8u) & 255u), f32((l >> 16u) & 255u)) / 255.0;
        c = min(ui + c * (1.0 - a), vec3(1.0));
    }
    return vec4(floor(c * 255.0) / 255.0, 1.0);
}
"""


class Presenter:
    """Draws the session's display with the overlay layer blended over it (``PRESENT_WGSL``)."""

    def __init__(self, device, fmt):
        import wgpu
        self._wgpu, self.device, self.format = wgpu, device, fmt
        B, S = wgpu.BufferUsage, wgpu.ShaderStage
        module = device.create_shader_module(code=PRESENT_WGSL)
        self.ub = device.create_buffer(size=64, usage=B.UNIFORM | B.COPY_DST)
        self.bgl = device.create_bind_group_layout(entries=[
            {"binding": 0, "visibility": S.FRAGMENT, "buffer": {"type": "uniform"}},
            {"binding": 1, "visibility": S.FRAGMENT, "buffer": {"type": "read-only-storage"}},
            {"binding": 2, "visibility": S.FRAGMENT, "buffer": {"type": "read-only-storage"}},
            {"binding": 3, "visibility": S.FRAGMENT, "buffer": {"type": "read-only-storage"}},
            {"binding": 4, "visibility": S.FRAGMENT, "texture": {"sample_type": "float"}}])
        layout = device.create_pipeline_layout(bind_group_layouts=[self.bgl])
        self._pipes = {}
        self._mk = lambda f: device.create_render_pipeline(
            layout=layout, vertex={"module": module, "entry_point": "vs"},
            fragment={"module": module, "entry_point": "fs", "targets": [{"format": f}]},
            primitive={"topology": "triangle-list"})
        self._group = None
        self._group_key = None
        self._dummy = device.create_buffer(size=16, usage=B.STORAGE)
        self._no_over = device.create_texture(size=(1, 1, 1), format="rgba8unorm",
                                               usage=wgpu.TextureUsage.TEXTURE_BINDING).create_view()
        self._off = None

    def _pipe(self, fmt):
        if fmt not in self._pipes:
            self._pipes[fmt] = self._mk(fmt)
        return self._pipes[fmt]

    def _bind(self, layer, display, ref, over=None):
        key = (id(layer), id(display), id(ref), id(over))
        if key != self._group_key:
            disp = display if display is not None else self._dummy
            img = ref if ref is not None else self._dummy
            self._group = self.device.create_bind_group(layout=self.bgl, entries=[
                {"binding": 0, "resource": {"buffer": self.ub, "offset": 0, "size": 64}},
                {"binding": 1, "resource": {"buffer": layer, "offset": 0, "size": layer.size}},
                {"binding": 2, "resource": {"buffer": disp, "offset": 0, "size": disp.size}},
                {"binding": 3, "resource": {"buffer": img, "offset": 0, "size": img.size}},
                {"binding": 4, "resource": self._no_over if over is None else over}])
            self._held = over               # an id is only its own while the view is alive
            self._group_key = key
        return self._group

    def draw(self, view, phys, res, layer, display, fmt=None, ref=None, over=None):
        """One full-screen pass into ``view`` (``phys`` pixels): ``display`` (a session's, at
        ``res``; None for black) under ``layer`` (packed RGBA8 rows of ``res[0]``). ``ref`` is
        the reference image, ``(buffer of RGBA f32 rows, (w, h), box, opacity)``, drawn between
        the two (see ``Viewer._reference``). ``over``: a `OverlayLayer`'s view, ``phys`` pixels, over ``display``."""
        buf, size, box, opacity = ref if ref is not None else (None, (1, 1), (0, 0, 0, 0), 0.0)
        group = self._bind(layer, display, buf, over)
        self.device.queue.write_buffer(self.ub, 0, np.array(
            [res[0], res[1], phys[0], phys[1], res[0], display is not None, over is not None, 0,
             *box, size[0], size[1], opacity, ref is not None], np.float32).tobytes())
        enc = self.device.create_command_encoder()
        rp = enc.begin_render_pass(color_attachments=[{"view": view, "load_op": "clear", "store_op": "store",
                                                       "clear_value": (0, 0, 0, 1)}])
        rp.set_pipeline(self._pipe(fmt or self.format))
        rp.set_bind_group(0, group)
        rp.draw(3)
        rp.end()
        self.device.queue.submit([enc.finish()])

    def snapshot(self, res, layer, display, ref=None, over=None):
        """The presented picture at ``res`` as an (H, W, 3) uint8 array, top row first."""
        W, H = int(res[0]), int(res[1])
        T = self._wgpu.TextureUsage
        if self._off is None or self._off.size[:2] != (W, H):
            self._off = self.device.create_texture(size=(W, H, 1), format="rgba8unorm",
                                                   usage=T.RENDER_ATTACHMENT | T.COPY_SRC)
        self.draw(self._off.create_view(), (W, H), (W, H), layer, display, fmt="rgba8unorm", ref=ref, over=over)
        data = self.device.queue.read_texture({"texture": self._off}, {"bytes_per_row": W * 4, "rows_per_image": H},
                                              (W, H, 1))
        return np.frombuffer(data, np.uint8).reshape(H, W, 4)[..., :3].copy()


class Viewer:
    """One Scene's frames on the WGSL renderer (see the module docstring).

    ``window`` is a :class:`Window`, or anything with its surface (a test's stand-in:
    ``input``, ``logical_size``, ``physical_size``, ``present``)."""

    BUDGET_MS = 14.0          # the frame governor's budget while the camera moves
    VIEW_POLL_S = 0.25        # how often the view (materials, lights, editor state) is compared unprompted
    RESIZE_SETTLE_S = 0.15    # a window size must hold this long before the render follows it

    def __init__(self, scene, window):
        self.scene, self.window = scene, window
        from .ir import wgsl_run
        self.device = wgsl_run._get_device()
        self.presenter = Presenter(self.device, getattr(window, "format", "rgba8unorm"))
        self.sync = None
        self.idle = False
        self._denoise_warned = False
        self._view_t = -1.0
        self._passes_key = (None, None, None)
        self._size_want = (tuple(scene.res), 0.0)
        self._frame_layer = None
        self._ref_buf, self._ref_key = None, None
        self._fluid_versions = ()
        self._over_layer, self._over_t0 = None, time.perf_counter()

    # ---- set-up ----------------------------------------------------------------------
    @property
    def session(self):
        return self.sync.session if self.sync is not None else None

    def overlay(self, res, atlas):
        from .controls.wgpu_overlay import WgpuOverlay
        return WgpuOverlay(self.device, res, atlas)

    def precompile(self):
        """Build the WGSL scene and session and run one frame, so its shaders are compiled."""
        if self.sync is not None:
            return
        why = unsupported(self.scene)
        if why is not None:
            raise RuntimeError(f"the WGSL renderer can't draw this scene ({why})")
        from .ir.from_scene import SceneSync
        sc = self.scene
        t0 = time.perf_counter()
        sc.show_loading("Compiling the WGSL renderer", 0.0, "Path tracer, BVH and shading shaders")
        sc.sync_objects_to_gpu(_keep_grid_edits=True)
        self.sync = SceneSync(sc, sc.res, budget_ms=self.BUDGET_MS, max_bounces=int(sc.rt_max_bounces))
        self.session.frame(sc.camera.pos, sc.camera.target)
        self.device.queue.read_buffer(self.session.display, 0, 16)       # waits for the compile
        sc.show_loading("Compiling the WGSL renderer", 1.0, f"Ready in {time.perf_counter() - t0:.1f} s")
        log.info(f"[FluidForm] WGSL renderer ready ({time.perf_counter() - t0:.1f} s)")

    # ---- per frame -------------------------------------------------------------------
    def _follow_size(self, now):
        """A new window size, once it has held for RESIZE_SETTLE_S: the render, the overlay
        and the panel's layout follow it (until then the old render is stretched)."""
        sc = self.scene
        if isinstance(self.window, HeadlessWindow):          # its size is res: follow res
            if tuple(self.session.res) != tuple(sc.res):
                self.sync.resize(tuple(sc.res))
            return
        lw, lh = self.window.logical_size()
        want = (int(min(max(round(lw), 64), 8192)), int(min(max(round(lh), 64), 8192)))
        if want != self._size_want[0]:
            self._size_want = (want, now)
        if want == tuple(sc.res) or now - self._size_want[1] < self.RESIZE_SETTLE_S:
            return
        sc.res = want
        self.sync.resize(want)
        if sc._ui_ctx is not None:
            sc._ui_ctx.res = want
            sc._ui_ctx.overlay.resize(want)
        cw = sc._controls_window
        if cw is not None:
            cw._force = True

    def _view_check(self, now):
        """Whether to compare the view (materials, lights, editor state; all plain Python
        state on the scene) this frame: at once after a panel edit, a key press, a pick or
        ``scene._view_dirty``, else every VIEW_POLL_S (a script's edits)."""
        if isinstance(self.window, HeadlessWindow):        # a script's edits land before its next frame
            return dict(check_view=True)
        sc = self.scene
        cw = sc._controls_window
        key = (cw.input_passes if cw is not None else 0, sc.picked_object_id, self.window.input.presses)
        if getattr(sc, "_view_dirty", False) or key != self._passes_key or now - self._view_t > self.VIEW_POLL_S:
            sc._view_dirty = False
            self._passes_key, self._view_t = key, now
            return dict(check_view=True)
        return dict(check_view=False)

    def render(self, camera=None):
        """``Scene.render``: wheel zoom, then the scene's edits, then one session frame."""
        sc = self.scene
        if self.sync is None:
            self.precompile()
        cam = camera if camera is not None else sc.camera
        now = time.perf_counter()
        dt = now - sc._last_frame_time
        sc._last_frame_time = now
        if dt > 0:
            sc._fps = 0.85 * sc._fps + 0.15 / dt
        self._follow_size(now)
        inp = self.window.input
        wheel = inp.take_wheel()
        if wheel:
            cw = sc._controls_window
            c = inp.cursor()
            if cw is not None and cw.panel is not None and c is not None and cw.contains(*c):
                cw.panel.scroll_by(wheel * WHEEL_SCROLL)
                cw._force = True
            elif inp.is_pressed("o"):
                cam.scale_orbit_speed(math.exp(-wheel * WHEEL_ORBIT))
                if cw is not None:
                    cw._force = True
            else:
                cam._zoom(-wheel * WHEEL_ZOOM)
                cam.is_moving = True
        self.sync.update(**self._view_check(now))
        if sc.fluid_systems and not sc.fluid_paused and dt > 0:
            # Scene.render's step: dt clamped to 1/30 s against slow frames, times the speed
            step = min(dt, 1.0 / 30.0) * sc.fluid_speed
            for fs in sc.fluid_systems:
                fs.update(step)
        versions = tuple(o.version for o in sc.fluid_systems + sc.point_clouds)
        if versions != self._fluid_versions:
            self._fluid_versions = versions
            self.sync.ws.refresh()              # the particles and their bounds, no recompile
            self.session.mark_scene_dirty()
        if self.session.max_bounces != int(sc.rt_max_bounces):        # the Render tab's slider
            self.session.max_bounces = int(sc.rt_max_bounces)
            self.session.mark_scene_dirty()
        low = sc.render_mode == "low"
        if self.session.low != low:                                   # Scene.render_mode
            self.session.low = low
            self.session.mark_scene_dirty()
        self._follow_denoise()
        changed = self.session.frame(cam.pos, cam.target, moving=cam.is_moving, over_ui=cam.is_over_ui)
        sc._rt_frame_count = self.session.samples_per_pixel
        self.idle = not changed and not cam.is_moving

    def _follow_denoise(self):
        """``Scene.rt_denoise`` (the Render tab's toggle): the first time it is on, a session
        that also gathers the denoiser's guides (a new path kernel); then the session denoises
        as it refines. Without Open Image Denoise it stays off, with one warning."""
        sc = self.scene
        want = sc.rt_denoise
        quality = ("high" if want is True else want) if want else None
        if quality is not None:
            from . import denoise as dn
            why = (None if quality in dn.QUALITIES else f"rt_denoise must be True, False or one of {dn.QUALITIES}")
            if why is None and not dn.available():
                why = f"rt_denoise is on but {dn._INSTALL}"
            if why is not None:
                if not self._denoise_warned:
                    log.warning(f"[FluidForm] {why}")
                    self._denoise_warned = True
                quality = None
        if quality is not None and self.session.denoise_error is not None:
            # an OIDN failure in an earlier frame: say so once and switch the toggle off
            log.warning(f"[FluidForm] denoising stopped: {self.session.denoise_error}")
            sc.rt_denoise = False
            self.session.denoise_error = None
            quality = None
        if quality is not None and not self.session.aov:
            self.sync.session_kw["aov"] = True
            cam = self.session._cam
            self.sync._rebuild()
            if cam is not None:
                self.session.set_camera(*cam)
        self.session.set_denoising(quality)

    def show(self):
        """``Scene.show``: the panel and HUD into the overlay, then the frame on screen."""
        if isinstance(self.window, HeadlessWindow):
            return
        sc = self.scene
        if hasattr(self.window, "follow_theme"):
            self.window.follow_theme()
        if sc._controls_window:
            if sc._controls_window.alive:
                sc._controls_window.update()
            else:
                sc._controls_window = None
        sc._draw_pick_hud()
        ov = sc._ui_context().overlay
        ov.flush()
        disp = self.session.display if self.session is not None else None
        ref = self._reference()
        self.window.present(lambda view, phys: self.presenter.draw(view, phys, sc.res, ov.layer, disp, ref=ref,
                                                                   over=self.overlays(phys)))

    def overlays(self, size):
        """``Scene.overlays`` as the last frame's camera sees them, on a texture of ``size``; None without any."""
        sc, s = self.scene, self.session
        if not sc.overlays or s is None or s._cam is None:
            return None
        if self._over_layer is None:
            from .overlays import OverlayLayer
            self._over_layer = OverlayLayer(self.device)
        clock = time.perf_counter() - self._over_t0 if sc.overlay_clock is None else sc.overlay_clock
        return self._over_layer.draw(sc.overlays, self.sync.ws, *s._cam, s.res, size, clock, sc._glass_parts(), s.version)

    def _reference(self):
        """The scene's reference image for the presenter, or None while it is hidden or unset.
        The picture goes to the GPU once per ``import_reference_image``."""
        sc = self.scene
        if not sc.show_ref_image or sc.ref_image_pixels is None:
            return None
        if self._ref_key != sc._ref_image_version:
            import wgpu
            rows = np.ascontiguousarray(sc.ref_image_pixels, np.float32)
            self._ref_buf = self.device.create_buffer(size=rows.nbytes,
                                                      usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST)
            self.device.queue.write_buffer(self._ref_buf, 0, rows.tobytes())
            self._ref_key = sc._ref_image_version
        return (self._ref_buf, (sc.ref_image_w, sc.ref_image_h), sc.reference_box(), sc.ref_image_opacity)

    def show_frame(self, frame):
        """A CPU-drawn frame (``controls.loading.render``: packed RGBA8, (W, H), y up) on screen."""
        W, H = frame.shape
        import wgpu
        rows = np.ascontiguousarray(frame.T[::-1])
        B = wgpu.BufferUsage
        if self._frame_layer is None or self._frame_layer.size != rows.nbytes:
            self._frame_layer = self.device.create_buffer(size=rows.nbytes, usage=B.STORAGE | B.COPY_DST)
        self.device.queue.write_buffer(self._frame_layer, 0, rows.tobytes())
        if hasattr(self.window, "poll"):
            self.window.poll()          # keeps the OS from marking a compiling window as hung
        self.window.present(lambda view, phys: self.presenter.draw(view, phys, (W, H), self._frame_layer, None))

    def pick(self, px, py) -> int:
        """The object id at render pixel (px, py) (y up), -1 for the background."""
        sc = self.scene
        if self.sync is None:
            self.precompile()
        ws = self.sync.ws
        depth, ids, _ = ws.trace(sc.camera.pos, sc.camera.target, res=tuple(sc.res), t_max=ws.reach(sc.camera.pos))
        obj = int(ids[px, py])
        if obj >= len(sc.objects):
            # a baked grid hit: the grid reports one id for every grid-backed object
            o, d = ws.pixel_ray(sc.camera.pos, sc.camera.target, sc.res, px, py)
            obj = sc._grid_hit_owner(o + d * float(depth[px, py]))
        return obj

    def snapshot(self):
        """What is on screen now, as an (H, W, 3) uint8 array, top row first."""
        sc = self.scene
        ov = sc._ui_context().overlay
        ov.flush()
        disp = self.session.display if self.session is not None else None
        return self.presenter.snapshot(sc.res, ov.layer, disp, ref=self._reference(), over=self.overlays(sc.res))


def attach(scene, window):
    """Make ``window`` the scene's window, drawn by a new :class:`Viewer`."""
    scene.window = window
    scene.canvas = scene.gui_scene = None
    scene._viewer = Viewer(scene, window)
    return scene._viewer


class HeadlessWindow:
    """What a headless scene's :class:`Viewer` draws to: no OS window, no input, the
    scene's ``res`` as its size (so setting ``res`` resizes the render)."""
    format = "rgba8unorm"

    def __init__(self, scene):
        self.scene = scene
        self.input = InputState(scene.res)

    def logical_size(self):
        return tuple(float(x) for x in self.scene.res)

    physical_size = logical_size

    def present(self, draw):
        pass


def headless(scene):
    """A :class:`Viewer` for a headless scene. Raises where the WGSL renderer can't render it:
    no wgpu adapter, or a part :func:`unsupported` names."""
    from .ir import wgsl_run
    why = None if wgsl_run.available() else "no wgpu adapter"
    why = why or unsupported(scene)
    if why is not None:
        raise RuntimeError(f"the WGSL renderer can't render this scene ({why})")
    return Viewer(scene, HeadlessWindow(scene))
