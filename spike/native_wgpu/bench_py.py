"""Python side: FluidForm's own path (wgsl_run) and raw wgpu-py with reused buffers,
on the same kernels, points and dispatch sizes as rs/src/main.rs.
Usage: bench_py.py <scene> <points.f32> [--compile-only] [--nonce N]"""
import sys, time
from pathlib import Path
import numpy as np

T0 = time.perf_counter()
scene, ptsf = sys.argv[1], sys.argv[2]
compile_only = "--compile-only" in sys.argv
nonce = int(sys.argv[sys.argv.index("--nonce") + 1]) if "--nonce" in sys.argv else None
K = Path(__file__).parent / "kernels"
REPS = 7
WG = 64


def res(path, name, v):
    v = sorted(v) if isinstance(v, list) else [v]
    print(f"RESULT {path} {name} best_ms={v[0]:.3f} med_ms={v[len(v)//2]:.3f}", flush=True)


def ms(t):
    return (time.perf_counter() - t) * 1e3


t = time.perf_counter()
import wgpu
res("py", "import_wgpu", ms(t))
t = time.perf_counter()
import fluidform
from fluidform.ir import wgsl_run
import dump_kernels
res("py", "import_fluidform", ms(t))
assert "agent-a6467469749561f33" in fluidform.__file__, fluidform.__file__

# ---------------- FluidForm path ----------------
t = time.perf_counter()
dev = wgsl_run._get_device()
res("py_ff", "device_create", ms(t))
t = time.perf_counter()
tree = getattr(dump_kernels, scene)().to_ir()
res("py_ff", "build_ir_tree", ms(t))
t = time.perf_counter()
if nonce is not None:   # defeat Metal's on-disk cache, as the Rust bench does
    _orig = wgsl_run._EVAL_MAIN
    wgsl_run._EVAL_MAIN = _orig.replace("out[i] = ir_sdf(pts[i].xyz, 0u);",
                                        f"out[i] = ir_sdf(pts[i].xyz, 0u); if (i == 0xFFFFFFFFu) {{{{ out[0] = {nonce}.0; }}}}")
    wgsl_run._GRID_MAIN = wgsl_run._GRID_MAIN.replace("let d = ir_sdf(p, 0u);",
                                        f"let d = ir_sdf(p, 0u); if (i == 0xFFFFFFFFu) {{{{ dist[0] = {nonce}.0; }}}}")
inst = wgsl_run.compile(tree)
res("py_ff", "emit_wgsl_and_params", ms(t))
t = time.perf_counter(); inst.program._pipeline(); res("py_ff", "compile_eval_pipeline", ms(t))
t = time.perf_counter(); inst.program._grid_pipeline(); res("py_ff", "compile_grid_pipeline", ms(t))
if compile_only:
    sys.exit(0)

allpts = np.fromfile(ptsf, np.float32).reshape(-1, 3)
ref_p = np.fromfile(K / f"{scene}_ref_pts.f32", np.float32).reshape(-1, 3)
ref_d = np.fromfile(K / f"{scene}_ref_d.f32", np.float32)

SIZES = [1_000, 100_000, 2_097_152, 4_000_000]
ff = {}
for n in SIZES:
    pts = allpts[:n]
    inst.evaluate(pts)
    ff[n] = []
for _ in range(REPS):
    for n in SIZES:
        pts = allpts[:n]
        t = time.perf_counter(); inst.evaluate(pts); ff[n].append(ms(t))
for n in SIZES:
    res("py_ff", f"eval_{n}", ff[n])
p10 = allpts[:10_000]
v = []
for _ in range(REPS):
    t = time.perf_counter()
    for _ in range(200):
        inst.evaluate(p10)
    v.append(ms(t))
res("py_ff", "loop200x10k", v)
# through the public GeometryObject path too (to_ir + structural_key + compile per call)
obj = getattr(dump_kernels, scene)()
v = []
for _ in range(3):
    t = time.perf_counter()
    for _ in range(200):
        obj.evaluate(p10, backend="wgsl")
    v.append(ms(t))
res("py_ff", "loop200x10k_via_GeometryObject.evaluate", v)
shape = (256, 256, 256); origin = (-25.0,) * 3; step = (50.0 / 255,) * 3
wgsl_run.sample_grid_union([tree], [0], origin, step, shape)
v = []
for _ in range(REPS):
    t = time.perf_counter(); g, _ = wgsl_run.sample_grid_union([tree], [0], origin, step, shape); v.append(ms(t))
res("py_ff", "grid256", v)
rg = K / f"{scene}_grid256_rust.f32"
if rg.exists():
    print(f"# grid max|ff - rust| = {np.max(np.abs(np.fromfile(rg, np.float32) - g)):.3g}")

# ---------------- raw wgpu-py, buffers reused ----------------
B = wgpu.BufferUsage
src = (K / f"{scene}_eval.wgsl").read_text()
gsrc = (K / f"{scene}_grid.wgsl").read_text()
if nonce is not None:
    src = src.replace("out[i] = ir_sdf(pts[i].xyz, 0u);", f"out[i] = ir_sdf(pts[i].xyz, 0u); if (i == 0xFFFFFFFFu) {{ out[0] = {nonce + 1}.0; }}")
    gsrc = gsrc.replace("let d = ir_sdf(p, 0u);", f"let d = ir_sdf(p, 0u); if (i == 0xFFFFFFFFu) {{ dist[0] = {nonce + 1}.0; }}")
t = time.perf_counter()
pipe = dev.create_compute_pipeline(layout="auto", compute={"module": dev.create_shader_module(code=src), "entry_point": "main"})
res("py_raw", "compile_eval_pipeline", ms(t))
t = time.perf_counter()
gpipe = dev.create_compute_pipeline(layout="auto", compute={"module": dev.create_shader_module(code=gsrc), "entry_point": "main"})
res("py_raw", "compile_grid_pipeline", ms(t))
params = dev.create_buffer_with_data(data=np.fromfile(K / f"{scene}_params.f32", np.float32), usage=B.STORAGE)
CAP = 1 << 22
b_in = dev.create_buffer(size=16 * CAP, usage=B.STORAGE | B.COPY_DST)
b_out = dev.create_buffer(size=4 * CAP, usage=B.STORAGE | B.COPY_SRC)
b_st = dev.create_buffer(size=4 * CAP, usage=B.MAP_READ | B.COPY_DST)
layout = pipe.get_bind_group_layout(0)
padbuf = np.zeros((CAP, 4), np.float32)
_groups = {}


def raw_eval(pts):
    n = len(pts)
    padbuf[:n, :3] = pts
    dev.queue.write_buffer(b_in, 0, padbuf[:n])
    g = _groups.get(n)
    if g is None:   # bind group cached per size (a native host would do the same)
        g = _groups[n] = dev.create_bind_group(layout=layout, entries=[
            {"binding": 0, "resource": {"buffer": params}},
            {"binding": 1, "resource": {"buffer": b_in, "offset": 0, "size": 16 * n}},
            {"binding": 2, "resource": {"buffer": b_out, "offset": 0, "size": 4 * n}}])
    enc = dev.create_command_encoder()
    cp = enc.begin_compute_pass(); cp.set_pipeline(pipe); cp.set_bind_group(0, g)
    cp.dispatch_workgroups((n + WG - 1) // WG); cp.end()
    enc.copy_buffer_to_buffer(b_out, 0, b_st, 0, 4 * n)
    dev.queue.submit([enc.finish()])
    b_st.map_sync("READ", 0, 4 * n)
    out = np.frombuffer(b_st.read_mapped(0, 4 * n, copy=False), np.float32).copy()
    b_st.unmap()
    return out


def raw_evaluate(pts):
    out = np.empty(len(pts), np.float32)
    C = 1 << 21
    for a in range(0, len(pts), C):
        out[a:a + C] = raw_eval(pts[a:a + C])
    return out


print(f"# check max|raw - fluidform| = {np.max(np.abs(raw_evaluate(ref_p) - ref_d)):.3g}")
raw = {}
for n in SIZES:
    raw_evaluate(allpts[:n]); raw[n] = []
for _ in range(REPS):
    for n in SIZES:
        t = time.perf_counter(); raw_evaluate(allpts[:n]); raw[n].append(ms(t))
for n in SIZES:
    res("py_raw", f"eval_{n}", raw[n])
v = []
for _ in range(REPS):
    t = time.perf_counter()
    for _ in range(200):
        raw_evaluate(p10)
    v.append(ms(t))
res("py_raw", "loop200x10k", v)

total = 256 ** 3
gd = dev.create_buffer(size=4 * total, usage=B.STORAGE | B.COPY_SRC)
gi = dev.create_buffer(size=4 * total, usage=B.STORAGE | B.COPY_SRC)
gst = dev.create_buffer(size=4 * total, usage=B.MAP_READ | B.COPY_DST)
cfg = np.zeros(16, np.float32); cfg[0:3] = origin; cfg[4:7] = step
cu = cfg.view(np.uint32); cu[8:11] = shape; cu[12:16] = (0, total, 0, 1)
gcfg = dev.create_buffer_with_data(data=cfg, usage=B.UNIFORM)
gg = dev.create_bind_group(layout=gpipe.get_bind_group_layout(0), entries=[
    {"binding": 0, "resource": {"buffer": params}}, {"binding": 1, "resource": {"buffer": gcfg}},
    {"binding": 2, "resource": {"buffer": gd}}, {"binding": 3, "resource": {"buffer": gi}}])
groups = (total + WG - 1) // WG; gx = min(groups, 65535); gy = (groups + gx - 1) // gx


def raw_grid():
    enc = dev.create_command_encoder()
    cp = enc.begin_compute_pass(); cp.set_pipeline(gpipe); cp.set_bind_group(0, gg)
    cp.dispatch_workgroups(gx, gy); cp.end()
    enc.copy_buffer_to_buffer(gd, 0, gst, 0, 4 * total)
    dev.queue.submit([enc.finish()])
    gst.map_sync("READ")
    out = np.frombuffer(gst.read_mapped(copy=False), np.float32).copy()
    gst.unmap()
    return out


raw_grid()
v = []
for _ in range(REPS):
    t = time.perf_counter(); raw_grid(); v.append(ms(t))
res("py_raw", "grid256", v)
res("py", "process_total", ms(T0))
