"""Run an SDF IR tree as a Slang compute kernel (needs the optional ``slangpy``).

The evaluate-only counterpart of ``wgsl_run.WgslProgram``: the same parameter
buffer layout (the tree's PARAMs, then grid, table and point data), the same
structure-keyed cache. Slang picks the target from the device type, Metal on a
Mac; the emitted text is target-neutral.
"""
from __future__ import annotations

import numpy as np

from . import nodes as n
from . import slang_emit, wgsl_emit

_WORKGROUP = 64
_device = None
_cache: dict[tuple, "SlangProgram"] = {}

_MAIN = """\
StructuredBuffer<float> P;
StructuredBuffer<float4> PTS;
RWStructuredBuffer<float> OUT;
StructuredBuffer<uint> CNT;

{sdf}
[shader("compute")]
[numthreads({wg}, 1, 1)]
void evalMain(uint3 tid : SV_DispatchThreadID)
{{
    uint i = tid.x;
    if (i >= CNT[0]) {{ return; }}
    OUT[i] = ir_sdf(PTS[i].xyz, 0u);
}}
"""


def _get_device():
    global _device
    if _device is None:
        import slangpy as spy
        kind = spy.DeviceType.metal if hasattr(spy.DeviceType, "metal") else spy.DeviceType.automatic
        _device = spy.create_device(type=kind)
    return _device


def available() -> bool:
    """Whether slangpy imports and a device (with its target compiler) comes up
    and runs a trivial kernel."""
    try:
        compile(n.Sphere(1.0)).evaluate(np.zeros((1, 3)))
    except Exception:
        return False
    return True


class SlangProgram:
    def __init__(self, node: n.Node):
        if not wgsl_emit.supported(node):
            raise NotImplementedError("a Native part has no Slang form")
        import slangpy as spy
        self._spy = spy
        self.device = _get_device()
        self.key = n.structural_key(node)
        self.n_params = len(n.param_values(node))
        self._grids, self._grid_data = wgsl_emit.pack_grids([node], self.n_params)
        self.sdf_source = slang_emit.emit_sdf(node, self._grids)
        self.source = _MAIN.format(sdf=self.sdf_source, wg=_WORKGROUP)
        module = self.device.load_module_from_source(f"ir_{abs(hash(self.key))}", self.source)
        program = self.device.link_program([module], [module.entry_point("evalMain")])
        self._kernel = self.device.create_compute_kernel(program)
        self.set_params(node)

    def set_params(self, node: n.Node) -> None:
        if n.structural_key(node) != self.key:
            raise ValueError("node has a different structure; use compile()")
        data = np.concatenate([np.asarray(list(n.param_values(node)), dtype=np.float32), self._grid_data])
        self._P = self._buffer(data, 4)

    def refresh(self, node: n.Node) -> None:
        """Re-read the data behind grids, tables and point sets; no recompile."""
        _, self._grid_data = wgsl_emit.pack_grids([node], self.n_params)
        self.set_params(node)

    def _buffer(self, arr, stride, uav=False):
        spy = self._spy
        arr = np.ascontiguousarray(arr)
        usage = spy.BufferUsage.unordered_access if uav else spy.BufferUsage.shader_resource
        if uav:
            return self.device.create_buffer(element_count=len(arr), struct_size=stride, usage=usage)
        return self.device.create_buffer(element_count=max(arr.size * arr.itemsize // stride, 1),
                                         struct_size=stride, usage=usage, data=arr)

    def evaluate(self, points) -> np.ndarray:
        """Signed distance at each row of ``points`` (N, 3), unguarded."""
        pts = np.asarray(points, dtype=np.float32)
        padded = np.zeros((len(pts), 4), np.float32)
        padded[:, :3] = pts
        out = np.zeros(len(pts), np.float32)
        count = self._buffer(np.array([len(pts)], np.uint32), 4)
        pbuf = self._buffer(padded, 16)
        obuf = self._buffer(out, 4, uav=True)
        self._kernel.dispatch(thread_count=self._spy.uint3(len(pts), 1, 1),
                              vars={"P": self._P, "PTS": pbuf, "OUT": obuf, "CNT": count})
        return obuf.to_numpy().view(np.float32)[:len(pts)].copy()


def compile(node: n.Node) -> SlangProgram:
    """The cached program for ``node``'s structure, loaded with its values."""
    prog = _cache.get(n.structural_key(node))
    if prog is None:
        prog = _cache[n.structural_key(node)] = SlangProgram(node)
    else:
        prog.set_params(node)
    return prog
