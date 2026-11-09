"""Spike: the real controls Panel drawn in a wgpu window (rendercanvas + glfw). Run: python Docs/plans/spikes/window_spike.py [seconds_to_autoclose] [snapshot.png]

Taichi still rasterises the panel layer (canvas._raster); everything else here is
wgpu: the scene image, the panel blend, mouse/wheel/key input, an orbit "camera".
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

AUTOCLOSE = float(sys.argv[1]) if len(sys.argv) > 1 else 0.0
W, H = 960, 600
canvas = RenderCanvas(size=(W, H), title="FluidForm wgpu spike", update_mode="continuous", present_method="screen")
adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
dev = adapter.request_device_sync()
ctx_gpu = canvas.get_context("wgpu")
fmt = ctx_gpu.get_preferred_format(adapter)
ctx_gpu.configure(device=dev, format=fmt)

ui = UIContext((W, H))
panel = Panel(ui.fonts, ui.atlas, ui.metrics, Animator())
panel.pos = (16.0, 16.0)
state = dict(yaw=0.0, pitch=0.0, dist=1.0, lmb=False, mx=None, my=None, prev=(None, None),
             pressed=False, released=False, keys=[], shift=False, vals=dict(exposure=0.5, glass=True, mode=0, tab="Render"),
             open={}, log=[])

# ---- scene stand-in: a procedural image driven by an orbit camera ----
SHADER = """
struct U { yaw: f32, pitch: f32, dist: f32, t: f32, res: vec2<f32>, exposure: f32, pad: f32 };
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var layer_tex: texture_2d<f32>;
struct VOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32> };
@vertex fn vs(@builtin(vertex_index) i: u32) -> VOut {
    var p = array<vec2<f32>, 3>(vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
    var o: VOut; o.pos = vec4(p[i], 0.0, 1.0); o.uv = (p[i] * 0.5 + 0.5) * vec2(1.0, -1.0) + vec2(0.0, 1.0); return o;
}
fn rot(a: f32) -> mat2x2<f32> { let c = cos(a); let s = sin(a); return mat2x2<f32>(c, s, -s, c); }
@fragment fn fs(v: VOut) -> @location(0) vec4<f32> {
    let px = vec2<i32>(v.pos.xy);
    // sphere trace a unit sphere + floor, camera orbiting by yaw/pitch
    let uvn = (v.uv * 2.0 - 1.0) * vec2(u.res.x / u.res.y, -1.0);
    var ro = vec3(0.0, 0.0, -3.5 * u.dist); var rd = normalize(vec3(uvn, 1.6));
    let ry = rot(u.pitch); let rxz = rot(u.yaw);
    var yz = ry * vec2(ro.y, ro.z); ro = vec3(ro.x, yz.x, yz.y); var yzd = ry * vec2(rd.y, rd.z); rd = vec3(rd.x, yzd.x, yzd.y);
    var xz = rxz * vec2(ro.x, ro.z); ro = vec3(xz.x, ro.y, xz.y); var xzd = rxz * vec2(rd.x, rd.z); rd = vec3(xzd.x, rd.y, xzd.y);
    var col = mix(vec3(0.2, 0.3, 0.4), vec3(0.05, 0.08, 0.12), v.uv.y);
    var t = 0.0;
    for (var i = 0; i < 64; i++) {
        let p = ro + rd * t;
        let d = min(length(p) - 1.0, p.y + 1.0);
        if (d < 0.001) {
            let n = normalize(select(vec3(0.0, 1.0, 0.0), p, length(p) - 1.0 < p.y + 1.0));
            col = vec3(0.8, 0.6, 0.4) * (0.2 + 0.8 * max(dot(n, normalize(vec3(0.5, 0.8, -0.4))), 0.0));
            break;
        }
        t += d; if (t > 20.0) { break; }
    }
    col = col * (0.5 + u.exposure);
    // panel layer (RGBA8 premultiplied-ish per canvas._present): blend as _present does
    let l = textureLoad(layer_tex, px, 0);
    if (l.a > 0.0) { col = min(l.rgb + col * (1.0 - l.a), vec3(1.0)); }
    return vec4(pow(col, vec3(1.0)), 1.0);
}
"""
module = dev.create_shader_module(code=SHADER)
ub = dev.create_buffer(size=48, usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST)
tex = dev.create_texture(size=(W, H, 1), format="rgba8unorm", usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST)
bgl = dev.create_bind_group_layout(entries=[
    {"binding": 0, "visibility": wgpu.ShaderStage.FRAGMENT, "buffer": {"type": "uniform"}},
    {"binding": 1, "visibility": wgpu.ShaderStage.FRAGMENT, "texture": {"sample_type": "unfilterable-float"}}])
pipe = dev.create_render_pipeline(layout=dev.create_pipeline_layout(bind_group_layouts=[bgl]),
    vertex={"module": module, "entry_point": "vs"},
    fragment={"module": module, "entry_point": "fs", "targets": [{"format": fmt}]},
    primitive={"topology": "triangle-list"})
bg = dev.create_bind_group(layout=bgl, entries=[
    {"binding": 0, "resource": {"buffer": ub, "offset": 0, "size": 48}},
    {"binding": 1, "resource": tex.create_view()}])

pipe_off = dev.create_render_pipeline(layout=dev.create_pipeline_layout(bind_group_layouts=[bgl]),
    vertex={"module": module, "entry_point": "vs"},
    fragment={"module": module, "entry_point": "fs", "targets": [{"format": "rgba8unorm"}]},
    primitive={"topology": "triangle-list"})
off = dev.create_texture(size=(W, H, 1), format="rgba8unorm", usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.COPY_SRC)

def snapshot(path):
    enc = dev.create_command_encoder()
    rp = enc.begin_render_pass(color_attachments=[{"view": off.create_view(), "load_op": "clear", "store_op": "store", "clear_value": (0, 0, 0, 1)}])
    rp.set_pipeline(pipe_off); rp.set_bind_group(0, bg); rp.draw(3); rp.end(); dev.queue.submit([enc.finish()])
    data = dev.queue.read_texture({"texture": off}, {"bytes_per_row": W * 4, "rows_per_image": H}, (W, H, 1))
    from PIL import Image
    Image.fromarray(np.frombuffer(data, np.uint8).reshape(H, W, 4)[..., :3]).save(path)

def upload_layer():
    ui.overlay.flush()
    layer, _ = ui.overlay._fields if ui.overlay._fields else (None, None)
    if layer is None: return
    a = layer.to_numpy()                      # (W, H) u32, j from bottom (field order)
    img = np.ascontiguousarray(a.T[::-1])     # rows top-down
    dev.queue.write_texture({"texture": tex}, img.view(np.uint8).reshape(H, W, 4).copy(),
                            {"bytes_per_row": W * 4, "rows_per_image": H}, (W, H, 1))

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
def draw():
    global frames
    now = time.perf_counter()
    mx, my = state["mx"], state["my"]
    over = mx is not None and (panel.contains(mx, my) or panel.capture())
    if state["lmb"] and not over and state["prev"][0] is not None and mx is not None:
        state["yaw"] -= (mx - state["prev"][0]) * 0.01; state["pitch"] = float(np.clip(state["pitch"] + (my - state["prev"][1]) * 0.01, -1.4, 1.4))
    inp = Input(mx, my, state["lmb"], state["pressed"], state["released"], state["shift"], state["keys"], (mx, my) != state["prev"])
    state["prev"] = (mx, my); state["pressed"] = state["released"] = False; state["keys"] = []
    panel.begin(inp, now, 16.0, 16.0, 0.9 * H, (W, H))
    panel.header(f"{frames/max(now-t0,1e-6):4.1f} fps")
    v = state["vals"]
    v["tab"] = panel.tab_bar(["Render", "Build", "Lighting"], v["tab"])
    if panel.begin_content(fade_key=v["tab"]):
        if panel.section(state["open"], "scene", "Scene"):
            v["exposure"] = panel.slider_float("Exposure", v["exposure"], 0.0, 2.0)
            v["glass"] = panel.checkbox("Glass", v["glass"])
            v["mode"] = panel.segmented("Mode", v["mode"], ["Raster", "Trace", "Path"])
        panel.hint(f"orbit: drag outside the panel   zoom: wheel   yaw {state['yaw']:+.2f}") if hasattr(panel, "hint") else None
    prims, bbox = panel.end()
    ui.overlay.submit("panel", prims, bbox)
    upload_layer()
    u = np.array([state["yaw"], state["pitch"], state["dist"], now - t0, W, H, v["exposure"], 0.0], np.float32)
    dev.queue.write_buffer(ub, 0, u.tobytes())
    enc = dev.create_command_encoder()
    rp = enc.begin_render_pass(color_attachments=[{"view": ctx_gpu.get_current_texture().create_view(),
                                                   "load_op": "clear", "store_op": "store", "clear_value": (0, 0, 0, 1)}])
    rp.set_pipeline(pipe); rp.set_bind_group(0, bg); rp.draw(3); rp.end()
    dev.queue.submit([enc.finish()])
    frames += 1
    if frames == 20 and len(sys.argv) > 2: snapshot(sys.argv[2])
    if AUTOCLOSE and now - t0 > AUTOCLOSE:
        print("frames", frames, "fps", round(frames / (now - t0), 1), "events", state["log"][:3], "yaw", state["yaw"])
        canvas.close()
canvas.request_draw(draw)
loop.run()
