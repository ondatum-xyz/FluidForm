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


def _make_buffer(arr, stride, uav=False):
    spy = _spy()
    arr = np.ascontiguousarray(arr)
    if uav:
        usage = spy.BufferUsage.unordered_access | spy.BufferUsage.shader_resource
        return _get_device().create_buffer(element_count=len(arr), struct_size=stride, usage=usage)
    return _get_device().create_buffer(element_count=max(arr.size * arr.itemsize // stride, 1),
                                       struct_size=stride, usage=spy.BufferUsage.shader_resource, data=arr)


def _spy():
    import slangpy as spy
    return spy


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
        if not wgsl_emit.supported(node) or any(isinstance(nd, n.Custom) for nd in n.walk(node)):
            raise NotImplementedError("a Native or Custom part has no Slang form")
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
        self._P = self._buffer_for(node)

    def _buffer_for(self, node: n.Node):
        if n.structural_key(node) != self.key:
            raise ValueError("node has a different structure; use compile()")
        _, grid_data = wgsl_emit.pack_grids([node], self.n_params)
        data = np.concatenate([np.asarray(list(n.param_values(node)), dtype=np.float32), grid_data])
        return self._buffer(data, 4)

    def refresh(self, node: n.Node) -> None:
        """Re-read the data behind grids, tables and point sets; no recompile."""
        _, self._grid_data = wgsl_emit.pack_grids([node], self.n_params)
        self.set_params(node)

    def _buffer(self, arr, stride, uav=False):
        return _make_buffer(arr, stride, uav)

    def instance(self, node: n.Node) -> "SlangInstance":
        return SlangInstance(self, node)

    def evaluate(self, points, params=None) -> np.ndarray:
        """Signed distance at each row of ``points`` (N, 3), unguarded."""
        P = self._P if params is None else params
        pts = np.asarray(points, dtype=np.float32)
        padded = np.zeros((len(pts), 4), np.float32)
        padded[:, :3] = pts
        out = np.zeros(len(pts), np.float32)
        count = self._buffer(np.array([len(pts)], np.uint32), 4)
        pbuf = self._buffer(padded, 16)
        obuf = self._buffer(out, 4, uav=True)
        self._kernel.dispatch(thread_count=self._spy.uint3(len(pts), 1, 1),
                              vars={"P": P, "PTS": pbuf, "OUT": obuf, "CNT": count})
        return obuf.to_numpy().view(np.float32)[:len(pts)].copy()


class SlangInstance:
    """One tree's values on a shared :class:`SlangProgram` (see ``WgslInstance``)."""

    def __init__(self, program: SlangProgram, node: n.Node):
        self.program = program
        self.set_params(node)

    def set_params(self, node: n.Node) -> None:
        self._P = self.program._buffer_for(node)

    def refresh(self, node: n.Node) -> None:
        self.set_params(node)

    def evaluate(self, points) -> np.ndarray:
        return self.program.evaluate(points, self._P)

    @property
    def sdf_source(self):
        return self.program.sdf_source


def compile(node: n.Node) -> SlangInstance:
    """A handle on the cached program for ``node``'s structure, with its values."""
    prog = _cache.get(n.structural_key(node))
    if prog is None:
        prog = _cache[n.structural_key(node)] = SlangProgram(node)
    return prog.instance(node)


# Binding numbers of wgsl_scene's buffers -> the global names in the Slang module.
_NAMES = {0: "P", 1: "OBJ", 2: "NODES", 3: "UNB", 4: "C", 5: "IN", 7: "MAT", 11: "HDRI", 12: "TEX"}


def _scene_class():
    from .wgsl_run import WgslScene

    class SlangScene(WgslScene):
        """``WgslScene`` on Slang: the same layout, BVH, buffers and host
        methods (``evaluate``, ``trace``, ``render``, ``refresh``), with the
        kernels translated from the WGSL (``slang_emit.emit_scene``) and run
        through slangpy. Where WGSL has one shader module per kind and option
        set, so does this."""

        def __init__(self, trees, ray_aware: bool = True, leaf_lists: bool = True):
            from . import wgsl_scene
            self._ws = wgsl_scene
            self.device = _get_device()
            self.layout = wgsl_scene.SceneLayout(trees)
            self.editor = None
            self.ray_aware = ray_aware
            self.leaf_lists = leaf_lists
            self._pipelines: dict[tuple, object] = {}
            self._upload()

        def _storage(self, arr):
            return _make_buffer(arr, 4 if arr.dtype.itemsize <= 4 and arr.ndim == 1 else arr.shape[-1] * arr.itemsize)

        def _alloc(self, size: int):
            return _make_buffer(np.zeros(size // 4, np.int32), 4, uav=True)

        def _read(self, buf) -> np.ndarray:
            return buf.to_numpy().view(np.float32)

        def _pipeline(self, kind, ray_aware, lists=False, shadows=False, glass=False,
                      glass_lists=True, relaxed=False, hdri=False, paint=(False, False)):
            cuts, overlays = self._ws.editor_flags(self.editor)
            key = (kind, ray_aware, lists, shadows, glass, glass_lists, relaxed, cuts, overlays, hdri, *paint)
            if key not in self._pipelines:
                src = slang_emit.emit_scene(self.layout, kind, ray_aware=ray_aware, lists=lists, shadows=shadows,
                                            glass=glass, glass_lists=glass_lists, relaxed=relaxed, cuts=cuts,
                                            overlays=overlays, hdri=hdri, paint=paint[0], paint_tex=paint[1])
                dev = self.device
                module = dev.load_module_from_source(f"scene_{abs(hash((src, kind)))}", src)
                program = dev.link_program([module], [module.entry_point(slang_emit.ENTRY[kind])])
                self._pipelines[key] = dev.create_compute_kernel(program)
            return self._pipelines[key]

        def _encode(self, kind, cfg, n_out, ray_aware=False, inp=None, repeat=1, extra=(),
                    out_size=16, lists=False, out=None, tiles_buf=None, shadows=False, glass=False,
                    glass_lists=True, relaxed=False, hdri=False, paint=(False, False)):
            kernel = self._pipeline(kind, ray_aware, lists, shadows, glass, glass_lists, relaxed, hdri, paint)
            cfg = np.array(cfg, np.float32)
            cfg[slang_emit.EVAL_COUNT] = n_out
            v = {"P": self.b_params, "OBJ": self.b_obj, "NODES": self.b_nodes, "UNB": self.b_unb,
                 "C": _make_buffer(cfg, 4)}
            if inp is not None:
                v["IN"] = _make_buffer(inp, 16) if isinstance(inp, np.ndarray) else inp
            for b, a in extra:
                v[_NAMES[b]] = _make_buffer(a, a.shape[-1] * 4 if a.ndim > 1 else 4)
            if out is None:
                out = _make_buffer(np.zeros((n_out, 4), np.float32), 16, uav=True)
            if kind == "tiles":
                v["TILES"] = out
            else:
                v["OUT"] = out
                if kind == "trace":
                    v["TILES"] = tiles_buf if tiles_buf is not None else _make_buffer(np.zeros(1, np.int32), 4)
            spy = _spy()
            for _ in range(repeat):
                kernel.dispatch(thread_count=spy.uint3(n_out, 1, 1), vars=v)
            return out

    return SlangScene


def __getattr__(name):
    if name == "SlangScene":
        globals()["SlangScene"] = _scene_class()
        return globals()["SlangScene"]
    raise AttributeError(name)
