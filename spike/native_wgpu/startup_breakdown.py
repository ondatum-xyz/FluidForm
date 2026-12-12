import time; t=time.perf_counter()
def lap(s):
    global t; n=time.perf_counter(); print(f"{s:40s} {1e3*(n-t):8.2f} ms"); t=n
import wgpu; lap("import wgpu")
from wgpu.backends.wgpu_native import _ffi; lib = _ffi.lib; lap("load wgpu-native lib (cffi)")
a = wgpu.gpu.request_adapter_sync(power_preference="high-performance"); lap("request_adapter_sync")
lim = dict(a.limits); lap("adapter.limits")
d = a.request_device_sync(required_limits={k: lim[k] for k in ("max-storage-buffers-per-shader-stage","max-storage-buffer-binding-size","max-buffer-size")}); lap("request_device_sync")
m = d.create_shader_module(code="@compute @workgroup_size(1) fn main() {}"); lap("first shader module (trivial)")
p = d.create_compute_pipeline(layout="auto", compute={"module": m, "entry_point": "main"}); lap("first pipeline (trivial)")
m = d.create_shader_module(code="@compute @workgroup_size(2) fn main() {}"); p = d.create_compute_pipeline(layout="auto", compute={"module": m, "entry_point": "main"}); lap("second pipeline (trivial)")
