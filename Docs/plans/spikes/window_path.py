"""Spike 2: the WGSL path tracer in the window. Run: python Docs/plans/spikes/window_path.py [seconds_to_autoclose] [snapshot.png] [--scene mixed] [--size 1920x1080] [--budget 14] [--vsync off] [--orbit] [--profile] [--resize]

`window_spike.py` with the stand-in scene replaced by `PathSession` (wgsl_run): the session
and the window share one wgpu device, the fragment shader reads the session's display buffer
in place, and the panel is blended over it as before. Drag outside the panel to orbit (the
path tracer restarts and refines when you stop), wheel to zoom, the Exposure slider edits the
skylight (a scene-wide restart). Taichi still rasterises the panel layer.
"""
import sys, time, numpy as np
from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import taichi as ti
ti.init(arch=ti.cpu, log_level=ti.ERROR)
import wgpu
from rendercanvas.auto import RenderCanvas, loop
from fluidform.controls.context import UIContext
from fluidform.controls.panel import Panel, Input
from fluidform.controls.anim import Animator

def _flag(name, default=None):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default
_pos = [a for i, a in enumerate(sys.argv[1:], 1) if not a.startswith("--") and not sys.argv[i - 1].startswith("--")]
VSYNC = _flag("--vsync", "on") != "off"
AUTOCLOSE = float(_pos[0]) if _pos else 0.0
SNAPSHOT = _pos[1] if len(_pos) > 1 else None
W, H = (int(x) for x in _flag("--size", "960x600").split("x"))
BUDGET = float(_flag("--budget", 14.0))          # ms per moving frame (0: Taichi's 2 full samples)
PROFILE = "--profile" in sys.argv                # print where a frame goes
RESIZE_TEST = "--resize" in sys.argv               # resize the window by itself, print what happened
ORBIT = "--orbit" in sys.argv                     # drive the camera by itself for the first half
canvas = RenderCanvas(size=(W, H), title="FluidForm wgpu spike", update_mode="continuous", max_fps=1000, vsync=VSYNC, present_method="screen")
from fluidform.ir import wgsl_run
from fluidform.ir.wgsl_scene import Material, Light, Environment
from fluidform.primitives import Box, Sphere, Torus
dev = wgsl_run._get_device()
adapter = dev.adapter
ctx_gpu = canvas.get_context("wgpu")
fmt = ctx_gpu.get_preferred_format(adapter)
ctx_gpu.configure(device=dev, format=fmt)

ui = UIContext((W, H))               # the UI scale follows the first size and stays put on resize
# The panel layer is a fixed-size Taichi field (fields cannot be freed, and a resize per frame while
# dragging would exhaust Taichi's 512-tree cap): sized for the biggest window, only the panel's
# corner of it is ever drawn.
from fluidform.controls.canvas import UIOverlay
CAP_W, CAP_H = 704, 2560
ui.overlay = UIOverlay((CAP_W, CAP_H), ui.atlas)
panel = Panel(ui.fonts, ui.atlas, ui.metrics, Animator())
panel.pos = (16.0, 16.0)
objs = [Sphere(radius=1.0, center=[0, 0, 0]), Box(center=[0, -1.6, 0], bounds=[4, 0.5, 4]),
        Torus(center=[0, 0.2, 0], tx=1.8, ty=0.25)]
mats = [Material((0.8, 0.3, 0.2)), Material((0.6, 0.6, 0.7)),
        Material((0.2, 0.5, 0.8), metallic=1.0, roughness=0.3)]
lights = [Light(pos=(0.5, 0.8, -0.5), intensity=3.0, type=1)]
if _flag("--scene") == "mixed":      # 64 objects: spheres, twisted and sheared boxes
    from fluidform import ir
    trees, mats = [], []
    for i in range(4):
        for j in range(4):
            for k in range(4):
                c = (2.2 * (i - 1.5), 2.2 * (j - 1.5), 2.2 * (k - 1.5)); m = (i + j + k) % 3
                trees.append(ir.Sphere(0.8).at(c) if m == 0 else
                             ir.Box((0.6, 0.6, 0.6)).at(c).twist(0.5, axis=1, pivot=c) if m == 1 else
                             ir.Box((0.6, 0.5, 0.7)).at(c).shear((0.3, 0, 0, 0, 0, 0), pivot=c))
                mats.append(Material((0.6, 0.5, 0.4)))
else:
    trees = [o.to_ir() for o in objs]
session = wgsl_run.WgslScene(trees).session((W, H), mats, lights, Environment(), budget_ms=BUDGET or None)
state = dict(yaw=0.0, pitch=0.0, dist=1.0, lmb=False, mx=None, my=None, prev=(None, None),
             pressed=False, released=False, keys=[], shift=False, vals=dict(exposure=0.5, glass=True, mode=0, tab="Render"),
             open={}, log=[])

# ---- scene stand-in: a procedural image driven by an orbit camera ----
SHADER = """
struct U { res: vec2<f32>, phys: vec2<f32> };
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var layer_tex: texture_2d<f32>;
@group(0) @binding(2) var<storage, read> DISP: array<vec4<f32>>;
struct VOut { @builtin(position) pos: vec4<f32> };
@vertex fn vs(@builtin(vertex_index) i: u32) -> VOut {
    var p = array<vec2<f32>, 3>(vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
    var o: VOut; o.pos = vec4(p[i], 0.0, 1.0); return o;
}
@fragment fn fs(v: VOut) -> @location(0) vec4<f32> {
    // the render is at the window's logical size; the surface may be larger (HiDPI) or, while
    // a resize settles, a different size: pick the render pixel under this surface pixel
    let px = vec2<i32>(min(v.pos.xy * u.res / u.phys, u.res - vec2(1.0)));
    let w = u32(u.res.x); let h = u32(u.res.y);
    // the session indexes i * h + j with j up; the window's y runs down
    var col = DISP[u32(px.x) * h + (h - 1u - u32(px.y))].xyz;
    // the panel layer (RGBA8 premultiplied-ish per canvas._present), as _present blends it
    let l = textureLoad(layer_tex, px, 0);
    if (l.a > 0.0) { col = min(l.rgb + col * (1.0 - l.a), vec3(1.0)); }
    return vec4(col, 1.0);
}
"""
module = dev.create_shader_module(code=SHADER)
ub = dev.create_buffer(size=16, usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST)
tex = dev.create_texture(size=(CAP_W, CAP_H, 1), format="rgba8unorm", usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST)
bgl = dev.create_bind_group_layout(entries=[
    {"binding": 0, "visibility": wgpu.ShaderStage.FRAGMENT, "buffer": {"type": "uniform"}},
    {"binding": 1, "visibility": wgpu.ShaderStage.FRAGMENT, "texture": {"sample_type": "unfilterable-float"}},
    {"binding": 2, "visibility": wgpu.ShaderStage.FRAGMENT, "buffer": {"type": "read-only-storage"}}])
pipe = dev.create_render_pipeline(layout=dev.create_pipeline_layout(bind_group_layouts=[bgl]),
    vertex={"module": module, "entry_point": "vs"},
    fragment={"module": module, "entry_point": "fs", "targets": [{"format": fmt}]},
    primitive={"topology": "triangle-list"})
def make_bind_group():
    return dev.create_bind_group(layout=bgl, entries=[
        {"binding": 0, "resource": {"buffer": ub, "offset": 0, "size": 16}},
        {"binding": 1, "resource": tex.create_view()},
        {"binding": 2, "resource": {"buffer": session.display, "offset": 0, "size": session.display.size}}])
bg = make_bind_group()

pipe_off = dev.create_render_pipeline(layout=dev.create_pipeline_layout(bind_group_layouts=[bgl]),
    vertex={"module": module, "entry_point": "vs"},
    fragment={"module": module, "entry_point": "fs", "targets": [{"format": "rgba8unorm"}]},
    primitive={"topology": "triangle-list"})
off = [None]
def offscreen():
    if off[0] is None or off[0].size[:2] != (W, H):
        off[0] = dev.create_texture(size=(W, H, 1), format="rgba8unorm", usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.COPY_SRC)
    return off[0]

def snapshot(path):
    dev.queue.write_buffer(ub, 0, np.array([W, H, W, H], np.float32).tobytes())      # surface = render size
    enc = dev.create_command_encoder()
    rp = enc.begin_render_pass(color_attachments=[{"view": offscreen().create_view(), "load_op": "clear", "store_op": "store", "clear_value": (0, 0, 0, 1)}])
    rp.set_pipeline(pipe_off); rp.set_bind_group(0, bg); rp.draw(3); rp.end(); dev.queue.submit([enc.finish()])
    data = dev.queue.read_texture({"texture": offscreen()}, {"bytes_per_row": W * 4, "rows_per_image": H}, (W, H, 1))
    from PIL import Image
    Image.fromarray(np.frombuffer(data, np.uint8).reshape(H, W, 4)[..., :3]).save(path)

uploaded = [-1]
prev_box = [None]
def upload_layer():
    """Copy the panel layer to the texture: only the rows and columns it covered (before and
    after the change), not the whole window."""
    ui.overlay.flush()
    layer, _ = ui.overlay._fields if ui.overlay._fields else (None, None)
    if layer is None or uploaded[0] == ui.overlay.raster_count: return   # unchanged since the last upload
    uploaded[0] = ui.overlay.raster_count
    box, old = ui.overlay._bbox, prev_box[0]
    prev_box[0] = box
    boxes = [b for b in (box, old) if b is not None]
    if not boxes: return
    x0 = min(b[0] for b in boxes); y0 = min(b[1] for b in boxes)
    x1 = max(b[2] for b in boxes); y1 = max(b[3] for b in boxes)
    img = ui.overlay.read_region(x0, y0, x1, y1)
    dev.queue.write_texture({"texture": tex, "origin": (x0, y0, 0)}, img.view(np.uint8).reshape(y1 - y0, x1 - x0, 4).copy(),
                            {"bytes_per_row": (x1 - x0) * 4, "rows_per_image": y1 - y0}, (x1 - x0, y1 - y0, 1))

# ---- input: rendercanvas events -> Panel Input / orbit ----
@canvas.add_event_handler("pointer_move", "pointer_down", "pointer_up", "wheel", "key_down", "key_up")
def on_event(ev):
    k = ev["event_type"]
    if "x" in ev: state["mx"], state["my"] = ev["x"], ev["y"]
    if k == "pointer_down" and ev.get("button") == 1: state["lmb"] = True; state["pressed"] = True
    elif k == "pointer_up" and ev.get("button") == 1: state["lmb"] = False; state["released"] = True
    elif k == "wheel":
        if panel.contains(state["mx"] or 0, state["my"] or 0): panel.scroll_by(ev["dy"] * 0.5)
        else: state["dist"] = max(0.3, state["dist"] * (1.0 + ev["dy"] * 0.001))
        state["log"].append(("wheel", ev["dy"]))
    elif k == "key_down": state["keys"].append(ev["key"]); state["shift"] = "Shift" in ev.get("modifiers", ())

t0 = time.perf_counter(); frames = 0
size_state = dict(want=(W, H), since=0.0)
size_log = []
def sync_size(now):
    """Follow the window's size: the render, the panel layout and the bind group change once it
    has stopped changing for 0.15 s (each change reallocates the accumulation; until then the old
    render is stretched over the new surface)."""
    global W, H, bg
    lw, lh = canvas.get_logical_size()
    want = (int(min(max(round(lw), 320), 4096)), int(min(max(round(lh), 240), CAP_H)))
    if want != size_state["want"]:
        size_state["want"], size_state["since"] = want, now
    if want != (W, H) and now - size_state["since"] > 0.15:
        W, H = want
        session.resize((W, H))
        bg = make_bind_group()
        size_log.append((W, H))

TT = {}
def _tick(name, t):
    TT[name] = TT.get(name, 0.0) + time.perf_counter() - t
    return time.perf_counter()

def draw():
    global frames
    _t = time.perf_counter()
    now = time.perf_counter()
    if RESIZE_TEST and AUTOCLOSE:                  # drive the window size: small, then large
        phase = int(3 * (now - t0) / AUTOCLOSE)
        if phase >= 1 and state.get("rz", 0) < phase:
            state["rz"] = phase
            canvas.set_logical_size(*((700, 500) if phase == 1 else (1400, 900)))
    sync_size(now)
    mx, my = state["mx"], state["my"]
    over = mx is not None and (panel.contains(mx, my) or panel.capture())
    if state["lmb"] and not over and state["prev"][0] is not None and mx is not None:
        state["yaw"] -= (mx - state["prev"][0]) * 0.01; state["pitch"] = float(np.clip(state["pitch"] + (my - state["prev"][1]) * 0.01, -1.4, 1.4))
    inp = Input(mx, my, state["lmb"], state["pressed"], state["released"], state["shift"], state["keys"], (mx, my) != state["prev"])
    state["prev"] = (mx, my); state["pressed"] = state["released"] = False; state["keys"] = []
    _t = _tick('input', _t)
    panel.begin(inp, now, 16.0, 16.0, 0.9 * H, (W, H))
    # readouts that change every frame would re-raster the panel every frame: refresh 4x a second
    if now - state.get("txt_t", -1.0) > 0.25:
        state["txt_t"] = now
        state["fps_txt"] = f"{frames/max(now-t0,1e-6):4.1f} fps  path tracer"
        state["samples"] = session.samples_per_pixel
    panel.header(state["fps_txt"])
    v = state["vals"]
    v["tab"] = panel.tab_bar(["Render", "Build", "Lighting"], v["tab"])
    if panel.begin_content(fade_key=v["tab"]):
        if panel.section(state["open"], "scene", "Scene"):
            v["exposure"] = panel.slider_float("Exposure", v["exposure"], 0.0, 2.0)
            panel.hint(f"samples per pixel: {state['samples']}")
            v["glass"] = panel.checkbox("Glass", v["glass"])
            v["mode"] = panel.segmented("Mode", v["mode"], ["Raster", "Trace", "Path"])
        panel.hint(f"orbit: drag outside the panel   zoom: wheel   yaw {state['yaw']:+.2f}") if hasattr(panel, "hint") else None
    prims, bbox = panel.end()
    _t = _tick('panel', _t)
    ui.overlay.submit("panel", prims, bbox)
    upload_layer()
    _t = _tick('layer', _t)
    if v["exposure"] != state.get("sky"):
        state["sky"] = v["exposure"]
        session.update(env=Environment(skylight_intensity=0.8 * v["exposure"]))
    orbiting = ORBIT and AUTOCLOSE and now - t0 < AUTOCLOSE / 2
    if orbiting:
        state["yaw"] += 0.02
    yw, pt, ds = state["yaw"], state["pitch"], (7.0 if _flag("--scene") != "mixed" else 16.0) * state["dist"]
    cam = ds * np.array([np.sin(yw) * np.cos(pt), np.sin(pt), -np.cos(yw) * np.cos(pt)])
    session.frame(cam, np.zeros(3), moving=(state["lmb"] and not over) or orbiting, over_ui=bool(over))
    _t = _tick('session', _t)
    pw, ph = canvas.get_physical_size()
    dev.queue.write_buffer(ub, 0, np.array([W, H, pw, ph], np.float32).tobytes())
    enc = dev.create_command_encoder()
    rp = enc.begin_render_pass(color_attachments=[{"view": ctx_gpu.get_current_texture().create_view(),
                                                   "load_op": "clear", "store_op": "store", "clear_value": (0, 0, 0, 1)}])
    rp.set_pipeline(pipe); rp.set_bind_group(0, bg); rp.draw(3); rp.end()
    dev.queue.submit([enc.finish()])
    _tick('present', _t)
    frames += 1
    if frames == 40:                       # one-time JIT compiles are over: profile from here
        TT.clear(); state["prof0"] = frames
    if SNAPSHOT and frames == 20 and not RESIZE_TEST: snapshot(SNAPSHOT)
    if SNAPSHOT and RESIZE_TEST and AUTOCLOSE and now - t0 > 0.85 * AUTOCLOSE and not state.get("snap"):
        state["snap"] = True; snapshot(SNAPSHOT)      # after the last resize has settled
    if ORBIT and AUTOCLOSE and not orbiting and "mid" not in state:
        state["mid"] = (frames, now)
    if AUTOCLOSE and now - t0 > AUTOCLOSE:
        if "mid" in state:
            f0, t_mid = state["mid"]
            print(f"{W}x{H} budget {BUDGET}: moving {f0 / (t_mid - t0):.1f} fps, still {(frames - f0) / (now - t_mid):.1f} fps, stride {session.governor.stride if session.governor else '-'}, last moving frame {session.last_ms:.1f} ms")
        if PROFILE:
            print("ms/frame (after the first 40):", {k: round(v / max(frames - state.get("prof0", 0), 1) * 1000, 2) for k, v in TT.items()}, "rasters", ui.overlay.raster_count)
        if RESIZE_TEST:
            print("resizes applied:", size_log, "final render", session.res, "surface", canvas.get_physical_size())
        print("frames", frames, "fps", round(frames / (now - t0), 1), "events", state["log"][:3], "yaw", state["yaw"])
        canvas.close()
canvas.request_draw(draw)
loop.run()
