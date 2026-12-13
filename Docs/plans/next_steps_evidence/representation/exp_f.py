"""F: adapter limits on this machine, and which grid-sized storage buffers can actually be made."""
import rep_lib as R, wgpu, numpy as np
from fluidform.ir import wgsl_run
ad = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
info = dict(ad.info)
R.emit("f_adapter", info={k: str(v) for k, v in info.items()}, wgpu=wgpu.__version__)
keys = ["max-buffer-size", "max-storage-buffer-binding-size", "max-uniform-buffer-binding-size", "max-texture-dimension-3d",
        "max-texture-dimension-2d", "max-texture-array-layers", "max-storage-buffers-per-shader-stage",
        "max-storage-textures-per-shader-stage", "max-sampled-textures-per-shader-stage",
        "max-compute-workgroups-per-dimension", "max-compute-invocations-per-workgroup", "max-bind-groups"]
R.emit("f_limits", adapter={k: int(ad.limits[k]) for k in keys if k in ad.limits})
dev = wgsl_run._get_device()
R.emit("f_limits", device_as_fluidform_requests_it={k: int(dev.limits[k]) for k in keys if k in dev.limits})
R.emit("f_features", adapter_features=sorted(str(x) for x in ad.features))
S = wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST
# creation passes validation only (Metal allocates lazily); the binding limit is what stops a 1024^3 f32 grid
for n in (256, 512, 768, 1023, 1024):
    size = 4 * n ** 3
    try:
        b = dev.create_buffer(size=size, usage=S)
        made = True; err = ""
        try:
            code = "@group(0) @binding(0) var<storage, read> G: array<f32>; @group(0) @binding(1) var<storage, read_write> O: array<f32>; @compute @workgroup_size(1) fn main() { O[0] = G[arrayLength(&G) - 1u]; }"
            pipe = dev.create_compute_pipeline(layout="auto", compute={"module": dev.create_shader_module(code=code), "entry_point": "main"})
            o = dev.create_buffer(size=16, usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC)
            dev.queue.write_buffer(b, size - 4, np.array([7.5], np.float32))
            grp = dev.create_bind_group(layout=pipe.get_bind_group_layout(0), entries=[{"binding": 0, "resource": {"buffer": b}}, {"binding": 1, "resource": {"buffer": o}}])
            enc = dev.create_command_encoder(); cp = enc.begin_compute_pass(); cp.set_pipeline(pipe); cp.set_bind_group(0, grp); cp.dispatch_workgroups(1); cp.end()
            dev.queue.submit([enc.finish()])
            got = float(np.frombuffer(dev.queue.read_buffer(o), np.float32)[0])
            bound = got == 7.5; err = "" if bound else f"read back {got}"
        except Exception as ex:
            bound = False; err = str(ex)[:300]
        R.emit("f_alloc", kind="storage buffer f32", n=n, bytes=size, gib=size / 2 ** 30, created=made, bound_and_read_last_element=bool(bound), error=err)
        b.destroy()
    except Exception as ex:
        R.emit("f_alloc", kind="storage buffer f32", n=n, bytes=size, gib=size / 2 ** 30, created=False, error=str(ex)[:300])
for n, fmt, bpp in ((256, "r32float", 4), (512, "r32float", 4), (1024, "r32float", 4), (1024, "r16float", 2), (2048, "r16float", 2), (2048, "r8unorm", 1)):
    try:
        t = dev.create_texture(size=(n, n, n), dimension="3d", format=fmt, usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST)
        R.emit("f_alloc", kind="3d texture " + fmt, n=n, bytes=bpp * n ** 3, gib=bpp * n ** 3 / 2 ** 30, created_unallocated=True, error="")
        t.destroy()
    except Exception as ex:
        R.emit("f_alloc", kind="3d texture " + fmt, n=n, bytes=bpp * n ** 3, gib=bpp * n ** 3 / 2 ** 30, created_unallocated=False, error=str(ex)[:200])
