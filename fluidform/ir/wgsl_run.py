"""Run emitted WGSL (``wgsl_emit``) on the GPU through wgpu-py.

Optional: needs the ``wgpu`` package (``pip install wgpu``); nothing else in
FluidForm imports this module. :meth:`WgslProgram.evaluate` is checked
against ``numpy_eval``, and :class:`WgslScene` traces and shades trees (one
tree is ``WgslScene([tree])``) with a step guard on a twisted or sheared
field (``analysis.guard_values``).

Programs are cached by ``structural_key``: changing a
value rewrites the parameter buffer and reuses the pipelines.

Point evaluation and grid sampling share a few work buffers per device
(:class:`_WorkBuffers`) instead of making new ones on every call; see there
for how much they hold and :func:`release_buffers` to free them.
"""
from __future__ import annotations

import dataclasses
import threading
import time
import weakref

import numpy as np

from . import wgsl_emit
from . import nodes as n

# Points per dispatch of an evaluation (well under 65535 workgroups' worth).
_EVAL_CHUNK = 1 << 21
_WORKGROUP = 64

_device = None
_cache: dict[tuple, "WgslProgram"] = {}
_work: "weakref.WeakKeyDictionary[object, _WorkBuffers]" = weakref.WeakKeyDictionary()
_work_lock = threading.Lock()


def available() -> bool:
    """Whether wgpu imports and finds an adapter."""
    try:
        _get_device()
    except Exception:
        return False
    return True


def _find_dxc():
    """``dxcompiler.dll`` for wgpu's Direct3D 12 backend, or None: ``FLUIDFORM_DXC_PATH``,
    then wgpu's own resources, then the newest Windows SDK."""
    import glob
    import os
    path = os.environ.get("FLUIDFORM_DXC_PATH", "").strip()
    if path:
        return path if os.path.isfile(path) else None
    try:
        from wgpu._coreutils import get_library_filename
        path = get_library_filename("dxcompiler.dll")
        if os.path.isfile(path):
            return path
    except Exception:
        pass
    root = os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")
    found = glob.glob(os.path.join(root, "Windows Kits", "10", "bin", "10.*", "x64", "dxcompiler.dll"))
    return max(found, key=lambda f: [int(x) for x in os.path.basename(os.path.dirname(os.path.dirname(f))).split(".")],
               default=None)


def _use_dxc():
    """On Windows, compile Direct3D 12 shaders with DXC when it is installed.
    wgpu's default there, FXC, builds shaders that lose the device on some
    scenes (a sphere traced with leaf lists, the field lattices, the baked
    grid: seen on WARP); DXC's run them. Must run before the wgpu instance exists.

    Returns the warning to give if the adapter turns out to be Direct3D 12
    (DXC missing, or not switched to), else None: the caller warns only then,
    so forcing Vulkan (``WGPU_BACKEND_TYPE=Vulkan``) or getting a Vulkan
    adapter never warns about a compiler it doesn't use."""
    import os
    import sys
    if sys.platform != "win32":
        return None
    forced = os.environ.get("WGPU_BACKEND_TYPE", "").strip().lower()
    if forced and forced not in ("d3d12", "dx12"):
        return None
    dxc = _find_dxc()
    if dxc is None:
        return ("FluidForm: dxcompiler.dll not found, so Direct3D 12 shaders compile with FXC, which loses "
                "the device on some scenes. Install the Windows SDK, set FLUIDFORM_DXC_PATH, or use "
                "Vulkan (WGPU_BACKEND_TYPE=Vulkan).")
    try:
        from wgpu.backends.wgpu_native import extras
        extras.set_instance_extras(dx12_compiler="dxc", dxc_path=dxc)
    except Exception as e:      # an instance already made, or an older wgpu: keep FXC
        return f"FluidForm: could not switch Direct3D 12 to DXC ({e}), so its shaders compile with FXC"
    return None


def _get_device():
    global _device
    if _device is None:
        import os
        if os.environ.get("FLUIDFORM_NO_GPU", "").strip().lower() not in ("", "0", "false"):
            # Run as a machine with no adapter does (NumPy everywhere, no renderer):
            # for testing the CPU path on a machine that has a GPU.
            raise RuntimeError("no wgpu adapter (FLUIDFORM_NO_GPU is set)")
        import wgpu
        dxc_warning = _use_dxc()
        # WGPU_BACKEND_TYPE (Metal, Vulkan, D3D12) picks the backend. A machine
        # with no GPU still gets a software adapter (lavapipe, WARP) if one is
        # installed: slow, but it renders the same.
        try:
            adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
        except RuntimeError:
            adapter = None
        if adapter is None:
            adapter = wgpu.gpu.request_adapter_sync(force_fallback_adapter=True)
        if dxc_warning and adapter is not None and dict(adapter.info).get("backend_type") == "D3D12":
            import warnings
            warnings.warn(dxc_warning, RuntimeWarning, stacklevel=2)
        # Ask for what the adapter has, not the WebGPU defaults: the path kernel
        # binds 10 storage buffers (the default is 8) and a scene grid is 64 MiB.
        want = ("max-storage-buffers-per-shader-stage", "max-storage-buffer-binding-size",
                "max-buffer-size")
        limits = {k: adapter.limits[k] for k in want if k in adapter.limits}
        _device = adapter.request_device_sync(required_limits=limits)
    return _device


_EVAL_MAIN = """
@group(0) @binding(0) var<storage, read> P: array<f32>;
@group(0) @binding(1) var<storage, read> pts: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;

{sdf}
@compute @workgroup_size({wg})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let i = gid.x;
    if (i >= arrayLength(&out)) {{ return; }}
    // Points arrive packed, x y z per row (no vec4 padding to fill on the host).
    let j = 3u * i;
    out[i] = ir_sdf(vec3<f32>(pts[j], pts[j + 1u], pts[j + 2u]), 0u);
}}
"""

# Sampling on a regular grid (:func:`sample_grid_union`): each thread works out
# its own cell's point from the grid's origin and step (nothing uploaded), and
# folds its object's distance into the running union and owner id, which stay
# on the GPU from one object to the next. ``misc``: (owner id, cells in this
# dispatch, first cell's flat index, 1 for the first object of the union).
_GRID_MAIN = """
struct GridCfg {{ origin: vec4<f32>, step: vec4<f32>, dims: vec4<u32>, misc: vec4<u32> }};
@group(0) @binding(0) var<storage, read> P: array<f32>;
@group(0) @binding(1) var<uniform> cfg: GridCfg;
@group(0) @binding(2) var<storage, read_write> dist: array<f32>;
@group(0) @binding(3) var<storage, read_write> owner: array<i32>;

{sdf}
@compute @workgroup_size({wg})
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) nwg: vec3<u32>) {{
    let i = gid.x + gid.y * nwg.x * {wg}u;
    if (i >= cfg.misc.y) {{ return; }}
    let c = cfg.misc.z + i;
    let nyz = cfg.dims.y * cfg.dims.z;
    let ix = c / nyz;
    let r = c - ix * nyz;
    let iy = r / cfg.dims.z;
    let iz = r - iy * cfg.dims.z;
    // fma rounds once, so p is origin + index * step worked out exactly and rounded to
    // f32, bit for bit the float64 points the NumPy and point paths evaluate (where the
    // backend fuses it, as Metal does; WGSL allows an unfused fma, within an ulp).
    let p = fma(vec3<f32>(f32(ix), f32(iy), f32(iz)), cfg.step.xyz, cfg.origin.xyz);
    let d = ir_sdf(p, 0u);
    let first = cfg.misc.w != 0u;
    let cur = select(dist[i], 1e10, first);
    if (d < cur) {{
        dist[i] = d;
        owner[i] = i32(cfg.misc.x);
    }} else if (first) {{
        dist[i] = 1e10;
        owner[i] = -1;
    }}
}}
"""

# Cells per grid dispatch: the distance and owner buffers hold this many (64 MiB each).
_GRID_CHUNK = 1 << 24


def _pow2(n: int, floor: int = 1 << 12) -> int:
    return max(floor, 1 << (int(n) - 1).bit_length())


class _WorkBuffers:
    """The work buffers point evaluation and grid sampling share on one device,
    so a call doesn't make (and zero) new GPU buffers or a temporary readback
    buffer each time.

    - ``inp`` / ``out``: a point evaluation's packed xyz input and its distances,
      bound to just the call's range. They grow in powers of two up to one
      dispatch (``_EVAL_CHUNK`` points: 24 MiB and 8 MiB).
    - ``dist`` / ``owner``: a grid's running union and owner ids, one dispatch's
      worth of cells; they grow in powers of two up to ``_GRID_CHUNK`` cells
      (64 MiB each).
    - ``staging``: a mappable buffer every result is copied into and read from
      in place (one map per readback), then copied once into the returned
      array. It grows to the largest single readback: at most one grid chunk's
      distances and owner ids, 128 MiB.

    Memory policy: grow-only, and bounded by those chunk sizes however large
    the grids or point sets get (bigger jobs go through in chunks): at most
    about 40 MiB a device for point evaluation, and about 290 MiB once a full
    grid chunk has been sampled with owner ids. Nothing is made until it is
    first needed, and :func:`release_buffers` frees everything (the next call
    makes what it needs again).

    One lock per device serialises calls that use the buffers, from the write
    of the input to the read of the result, so threads may share the device as
    they could when each call made its own buffers (the GPU queue runs one
    submission at a time either way).
    """

    def __init__(self, device):
        import wgpu
        self.device = device
        self.lock = threading.RLock()
        self._B = wgpu.BufferUsage
        self._MAP_READ = wgpu.MapMode.READ
        self.inp = self.out = self.staging = self.dist = self.owner = None

    def _grow(self, name: str, nbytes: int, usage, limit: int):
        buf = getattr(self, name)
        if buf is None or buf.size < nbytes:
            if buf is not None:
                buf.destroy()
            buf = self.device.create_buffer(size=min(_pow2(nbytes), max(limit, nbytes)), usage=usage)
            setattr(self, name, buf)
        return buf

    def eval_buffers(self, n: int):
        """(input, output) for ``n`` points (packed xyz in, one f32 out)."""
        B = self._B
        return (self._grow("inp", 12 * n, B.STORAGE | B.COPY_DST, 12 * _EVAL_CHUNK),
                self._grow("out", 4 * n, B.STORAGE | B.COPY_SRC, 4 * _EVAL_CHUNK))

    def grid_buffers(self, cells: int):
        """(distance, owner) for ``cells`` cells of one dispatch."""
        B = self._B
        return (self._grow("dist", 4 * cells, B.STORAGE | B.COPY_SRC, 4 * _GRID_CHUNK),
                self._grow("owner", 4 * cells, B.STORAGE | B.COPY_SRC, 4 * _GRID_CHUNK))

    def read_into(self, encoder, *pairs) -> None:
        """Finish ``encoder`` with copies of each ``(src, dst)`` pair's buffer
        (its first ``dst.nbytes`` bytes) into the staging buffer, submit it,
        map the staging buffer once and copy each result straight into ``dst``."""
        B = self._B
        total = sum(dst.nbytes for _, dst in pairs)
        st = self._grow("staging", total, B.MAP_READ | B.COPY_DST, 8 * _GRID_CHUNK)
        at = 0
        for src, dst in pairs:
            encoder.copy_buffer_to_buffer(src, 0, st, at, dst.nbytes)
            at += dst.nbytes
        self.device.queue.submit([encoder.finish()])
        st.map_sync(self._MAP_READ, 0, total)
        try:
            view = st.read_mapped(0, total, copy=False)
            at = 0
            for _, dst in pairs:
                dst[...] = np.frombuffer(view, dtype=dst.dtype, count=dst.size, offset=at)
                at += dst.nbytes
        finally:
            st.unmap()

    def release(self) -> None:
        for name in ("inp", "out", "staging", "dist", "owner"):
            buf = getattr(self, name)
            if buf is not None:
                buf.destroy()
                setattr(self, name, None)


def _work_buffers(device) -> _WorkBuffers:
    """The device's shared :class:`_WorkBuffers` (made on first use)."""
    wb = _work.get(device)
    if wb is None:
        with _work_lock:
            wb = _work.get(device)
            if wb is None:
                wb = _work[device] = _WorkBuffers(device)
    return wb


def release_buffers() -> None:
    """Free the work buffers point evaluation and grid sampling keep on each
    device (see :class:`_WorkBuffers`); they are made again when next needed.
    Compiled programs and their parameter buffers are kept."""
    with _work_lock:
        pools = list(_work.values())
    for wb in pools:
        with wb.lock:
            wb.release()


class WgslProgram:
    """A tree structure compiled to a WGSL evaluation kernel (unguarded
    distances); see :func:`compile`. Tracing is :class:`WgslScene`."""

    def __init__(self, node: n.Node):
        import wgpu
        self._wgpu = wgpu
        self.device = _get_device()
        self.key = n.structural_key(node)
        self.n_params = len(n.param_values(node))
        # Grid data rides in the parameter buffer, after the slots.
        self._grids, self._grid_data = wgsl_emit.pack_grids([node], self.n_params)
        self.sdf_source = wgsl_emit.emit_sdf(node, self._grids)
        self.eval_source = _EVAL_MAIN.format(sdf=self.sdf_source, wg=_WORKGROUP)
        self._pipeline_ = None
        self._grid_pipeline_ = None
        self.params = None
        self.set_params(node)

    # --- parameters -------------------------------------------------------
    def set_params(self, node: n.Node) -> None:
        """Load ``node``'s PARAMs."""
        self.params = self._buffer_for(node)

    def _buffer_for(self, node: n.Node):
        """A new parameter buffer (slots, then grid data) holding ``node``'s values."""
        if n.structural_key(node) != self.key:
            raise ValueError("node has a different structure; use compile()")
        _, grid_data = wgsl_emit.pack_grids([node], self.n_params)
        data = np.concatenate([np.asarray(list(n.param_values(node)), dtype=np.float32),
                               grid_data])
        usage = self._wgpu.BufferUsage.STORAGE
        return self.device.create_buffer_with_data(data=data, usage=usage)

    def refresh(self, node: n.Node) -> None:
        """Re-read the data behind ``node``'s grids, tables and point sets
        (a ``PointSet`` whose cloud changed); no recompile."""
        _, self._grid_data = wgsl_emit.pack_grids([node], self.n_params)
        self.set_params(node)

    # --- kernels ----------------------------------------------------------
    def _pipeline(self):
        if self._pipeline_ is None:
            module = self.device.create_shader_module(code=self.eval_source)
            self._pipeline_ = self.device.create_compute_pipeline(
                layout="auto", compute={"module": module, "entry_point": "main"})
        return self._pipeline_

    def _grid_pipeline(self):
        if self._grid_pipeline_ is None:
            src = _GRID_MAIN.format(sdf=self.sdf_source, wg=_WORKGROUP)
            module = self.device.create_shader_module(code=src)
            self._grid_pipeline_ = self.device.create_compute_pipeline(
                layout="auto", compute={"module": module, "entry_point": "main"})
        return self._grid_pipeline_

    def _run(self, pts: np.ndarray, out: np.ndarray, params=None) -> None:
        """Distances at the packed float32 rows ``pts`` (n, 3), into ``out`` (n,)."""
        dev = self.device
        params = self.params if params is None else params
        pipe = self._pipeline()
        n_out = len(out)
        wb = _work_buffers(dev)
        with wb.lock:
            # The shared buffers, bound to just this call's range, so
            # arrayLength(&out) is n_out.
            buf_in, buf_out = wb.eval_buffers(n_out)
            dev.queue.write_buffer(buf_in, 0, pts)
            group = dev.create_bind_group(layout=pipe.get_bind_group_layout(0), entries=[
                {"binding": 0, "resource": {"buffer": params}},
                {"binding": 1, "resource": {"buffer": buf_in, "offset": 0, "size": 12 * n_out}},
                {"binding": 2, "resource": {"buffer": buf_out, "offset": 0, "size": 4 * n_out}},
            ])
            enc = dev.create_command_encoder()
            cp = enc.begin_compute_pass()
            cp.set_pipeline(pipe)
            cp.set_bind_group(0, group)
            cp.dispatch_workgroups((n_out + _WORKGROUP - 1) // _WORKGROUP)
            cp.end()
            wb.read_into(enc, (buf_out, out))

    def evaluate(self, points, params=None) -> np.ndarray:
        """Signed distance at each row of ``points`` (N, 3), unguarded."""
        pts = np.ascontiguousarray(points, dtype=np.float32)
        if pts.size == 0:
            return np.empty(0, np.float32)
        if pts.ndim != 2 or pts.shape[1] != 3:
            raise ValueError(f"points must be (N, 3), got shape {pts.shape}")
        # A dispatch is at most 65535 workgroups (4.19M points): go in chunks.
        out = np.empty(len(pts), np.float32)
        for a in range(0, len(pts), _EVAL_CHUNK):
            part = pts[a:a + _EVAL_CHUNK]
            self._run(part, out[a:a + len(part)], params)
        return out

    def instance(self, node: n.Node) -> "WgslInstance":
        """A handle on this program that owns ``node``'s values."""
        return WgslInstance(self, node)


class WgslInstance:
    """One tree's values on a shared :class:`WgslProgram`: the pipeline is
    compiled once per structure, each handle keeps its own parameter buffer
    (the program's ``set_params`` rewrites the shared one)."""

    def __init__(self, program: WgslProgram, node: n.Node):
        self.program = program
        self.set_params(node)

    def set_params(self, node: n.Node) -> None:
        self.params = self.program._buffer_for(node)

    def refresh(self, node: n.Node) -> None:
        """Re-read the data behind grids, tables and point sets."""
        self.set_params(node)

    def evaluate(self, points) -> np.ndarray:
        return self.program.evaluate(points, self.params)

    @property
    def sdf_source(self):
        return self.program.sdf_source

    @property
    def _pipeline_(self):
        return self.program._pipeline_


def compile(node: n.Node) -> WgslInstance:
    """A handle on the cached program for ``node``'s structure, with its values."""
    prog = _cache.get(n.structural_key(node))
    if prog is None:
        prog = _cache[n.structural_key(node)] = WgslProgram(node)
    return prog.instance(node)


def sample_grid_union(trees, labels, origin, step, shape, with_ids=False):
    """The union (minimum) of ``trees`` on the grid ``origin + (i, j, k) * step``
    of ``shape`` (nx, ny, nz), in C order, evaluated on the GPU.

    Returns ``(distance, ids)``: flat float32 distances (1e10 where no tree is
    below it, as with no trees) and, with ``with_ids``, flat int32 ``labels`` of
    the tree with the lowest value (-1 where none; None without ``with_ids``).
    Ties go to the earlier tree, and a NaN never wins, as in the NumPy union.

    Unlike evaluating points, nothing per cell is uploaded: each thread computes
    its own point, and the running union stays on the GPU while every tree is
    folded in; only the result is read back (in chunks of ``_GRID_CHUNK`` cells).
    """
    nx, ny, nz = (int(s) for s in shape)
    total = nx * ny * nz
    dist = np.full(total, 1e10, np.float32)
    ids = np.full(total, -1, np.int32) if with_ids else None
    if not trees or total == 0:
        return dist, ids
    if total >= 1 << 32:
        raise ValueError(f"grid of {total} cells is too large to index on the GPU")
    dev = _get_device()
    insts = [compile(t) for t in trees]
    pipes = [inst.program._grid_pipeline() for inst in insts]
    chunk = min(_GRID_CHUNK, int(dev.limits["max-storage-buffer-binding-size"]) // 4)
    cfg = np.zeros(16, np.float32)
    cfg[0:3] = np.asarray(origin, np.float64)
    cfg[4:7] = np.asarray(step, np.float64)
    cfg_u = cfg.view(np.uint32)
    cfg_u[8:11] = (nx, ny, nz)
    wb = _work_buffers(dev)
    with wb.lock:
        _grid_chunks(dev, wb, insts, pipes, labels, cfg, total, chunk, dist, ids)
    return dist, ids


def _grid_chunks(dev, wb, insts, pipes, labels, cfg, total, chunk, dist, ids):
    """:func:`sample_grid_union`'s dispatches, with ``wb``'s lock held."""
    import wgpu
    cfg_u = cfg.view(np.uint32)
    buf_d, buf_i = wb.grid_buffers(min(chunk, total))
    for start in range(0, total, chunk):
        count = min(chunk, total - start)
        groups = (count + _WORKGROUP - 1) // _WORKGROUP
        gx = min(groups, 65535)
        gy = (groups + gx - 1) // gx
        enc = dev.create_command_encoder()
        for k, (inst, pipe, label) in enumerate(zip(insts, pipes, labels)):
            cfg_u[12:16] = (int(label) & 0xFFFFFFFF, count, start, 1 if k == 0 else 0)
            buf_cfg = dev.create_buffer_with_data(data=cfg, usage=wgpu.BufferUsage.UNIFORM)
            group = dev.create_bind_group(layout=pipe.get_bind_group_layout(0), entries=[
                {"binding": 0, "resource": {"buffer": inst.params}},
                {"binding": 1, "resource": {"buffer": buf_cfg}},
                {"binding": 2, "resource": {"buffer": buf_d, "offset": 0, "size": 4 * count}},
                {"binding": 3, "resource": {"buffer": buf_i, "offset": 0, "size": 4 * count}},
            ])
            cp = enc.begin_compute_pass()
            cp.set_pipeline(pipe)
            cp.set_bind_group(0, group)
            cp.dispatch_workgroups(gx, gy)
            cp.end()
        pairs = [(buf_d, dist[start:start + count])]
        if ids is not None:
            pairs.append((buf_i, ids[start:start + count]))
        wb.read_into(enc, *pairs)


def _texture_data(materials):
    """The TEX binding's contents: every image paint's texels in order (vec4 each), or None."""
    imgs = [np.asarray(m.paint.image, np.float32).reshape(-1, 4) for m in materials
            if m.paint is not None and hasattr(m.paint, "image")]
    return np.ascontiguousarray(np.concatenate(imgs)) if imgs else None


def _hdri_data(env) -> np.ndarray:
    """The HDRI binding's contents: (H, W) RGB triplets, flat."""
    return np.ascontiguousarray(env.hdri, np.float32).reshape(-1)


class WgslScene:
    """Many IR objects as one WGSL scene (see ``wgsl_scene``): share groups,
    per-object parameter slots, a BVH, and the step guard.

    ``ray_aware`` (traces only) drops BVH boxes the ray misses and bounds the
    step by the entry distance of boxes ahead; it returns a bound along that
    one ray, so it is never used for :meth:`evaluate`.

    ``grid`` (a ``wgsl_scene.SceneGrid``) and ``grid_store`` (the
    ``grid_store.GridStore`` holding its samples) draw the scene's baked grid
    (``Scene.sdf_cache`` on): it is one more object, index
    ``len(trees)``, which a hit resolves to the nearest tree (its material and
    normal); see ``SceneGrid.analytic`` for the two modes. The samples are
    uploaded again when the store changes; a new box is :meth:`set_grid`.
    """

    def __init__(self, trees, ray_aware: bool = True, leaf_lists: bool = True, grid=None,
                 grid_store=None, volumes=()):
        import wgpu
        from . import wgsl_scene
        self._wgpu, self._ws = wgpu, wgsl_scene
        self.device = _get_device()
        if (grid is None) != (grid_store is None):
            raise ValueError("a scene grid needs both grid and grid_store")
        self.layout = wgsl_scene.SceneLayout(trees, grid, volumes)
        self.grid_store = grid_store
        self.editor = None
        self.ray_aware = ray_aware
        self.leaf_lists = leaf_lists
        self._pipelines: dict[tuple, object] = {}
        self._upload()

    @property
    def n_groups(self) -> int:
        return len(self.layout.groups)

    def reach(self, cam, floor=1000.0) -> float:
        """How far a ray from ``cam`` must march to pass every object with finite bounds
        (the farthest corner of each box, plus 1), and at least ``floor``: the path
        tracer's ``t_max`` when none is given, so a scene thousands of units across
        still draws."""
        cam = np.asarray(cam, np.float64)
        far = [np.linalg.norm(np.maximum(np.abs(cam - b[0]), np.abs(cam - b[1])))
               for b in self.layout.bounds if b is not None]
        return max(floor, max(far, default=0.0) + 1.0)

    def _storage(self, arr):
        return self.device.create_buffer_with_data(
            data=np.ascontiguousarray(arr), usage=self._wgpu.BufferUsage.STORAGE)

    def _alloc(self, size: int):
        return self.device.create_buffer(
            size=size, usage=self._wgpu.BufferUsage.STORAGE | self._wgpu.BufferUsage.COPY_SRC)

    def _read(self, buf) -> np.ndarray:
        return np.frombuffer(self.device.queue.read_buffer(buf), dtype=np.float32)

    def _upload(self) -> None:
        L = self.layout
        self.b_params = self._storage(L.params)
        self.b_obj = self._storage(L.obj_table)
        self.b_nodes = self._storage(L.nodes)
        self.b_unb = self._storage(L.unbounded if len(L.unbounded) else np.zeros(1, np.uint32))

    def refresh(self) -> None:
        """Re-read every point set's cloud (its points, count and bounds) and
        every field volume: rewrites the data, the bounds and the BVH; no recompile."""
        self.layout.refresh()
        self._upload()

    def set_tree(self, i: int, tree: n.Node) -> None:
        """Edit object ``i`` (same structure): rewrites buffers, no recompile."""
        self.layout.set_tree(i, tree)
        self._upload()

    def set_grid(self, grid) -> None:
        """A new box or mode for the scene grid (``wgsl_scene.SceneGrid``):
        rewrites buffers, no recompile. Changed samples need no call."""
        self.layout.set_grid(grid)
        self._upload()

    def set_hidden(self, hidden) -> None:
        """Which objects are not drawn (one flag per object: ``enabled`` off, or a
        reference with references hidden): no rebuild, no recompile."""
        self.layout.set_hidden(hidden)
        self.b_obj = self._storage(self.layout.obj_table)

    def set_editor(self, editor) -> None:
        """The editor's view state (``wgsl_scene.Editor``: build volume,
        slices, picked object), or None; read by every later dispatch."""
        self.editor = editor

    def _grid_entries(self):
        """The GRID binding, uploading the samples if the store changed."""
        return [(10, self.grid_store.buffer(self.device))] if self.grid_store is not None else []

    def _pipeline(self, kind: str, ray_aware: bool, lists: bool = False, shadows: bool = False,
                  glass: bool = False, glass_lists: bool = True, relaxed: bool = False, hdri: bool = False,
                  paint=(False, False)):
        cuts, overlays = self._ws.editor_flags(self.editor)
        key = (kind, ray_aware, lists, shadows, glass, glass_lists, relaxed, cuts, overlays, hdri, *paint)
        if key not in self._pipelines:
            src = self._ws.emit_scene(self.layout, kind, ray_aware, lists=lists, shadows=shadows, glass=glass,
                                       glass_lists=glass_lists, relaxed=relaxed, cuts=cuts, overlays=overlays,
                                       hdri=hdri, paint=paint[0], paint_tex=paint[1])
            module = self.device.create_shader_module(code=src)
            self._pipelines[key] = self.device.create_compute_pipeline(
                layout="auto", compute={"module": module, "entry_point": "main"})
        return self._pipelines[key]

    def _encode(self, kind, cfg, n_out, ray_aware=False, inp=None, repeat=1, extra=(),
                out_size=16, lists=False, out=None, tiles_buf=None, shadows=False, glass=False,
                glass_lists=True, relaxed=False, hdri=False, paint=(False, False)):
        """Dispatch ``kind`` and return its output buffer (not read back).
        ``inp`` is a numpy array or a GPU buffer; ``extra`` is more
        (binding, numpy array) pairs; ``out_size`` the bytes per output item."""
        dev, wgpu = self.device, self._wgpu
        pipe = self._pipeline(kind, ray_aware, lists, shadows, glass, glass_lists, relaxed, hdri, paint)
        cfg = np.asarray(cfg, np.float32)
        entries = [(0, self.b_params), (1, self.b_obj), (2, self.b_nodes), (3, self.b_unb),
                   (4, self._storage(cfg))]
        if inp is not None:
            entries.append((5, self._storage(inp) if isinstance(inp, np.ndarray) else inp))
        entries += [(b, self._storage(a)) for b, a in extra]
        if kind != "tiles":
            entries += self._grid_entries()
        if out is None:
            out = dev.create_buffer(size=out_size * n_out,
                                    usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC)
        # layout="auto" keeps only the bindings a kernel reads: the shading
        # kernel needs the objects' raw fields, not the BVH; the tile kernel
        # needs the nodes and the camera and writes the lists (binding 9).
        if kind == "tiles":
            entries = [e for e in entries if e[0] in (2, 4)] + [(9, out)]
        else:
            entries.append((6, out))
            if kind == "shade" and not (shadows or glass) and self.grid_store is None:
                entries = [e for e in entries if e[0] not in (2, 3)]
            if kind == "trace":
                # Always declared; a one-word dummy when lists are off.
                entries.append((9, tiles_buf if tiles_buf is not None else self._storage(np.zeros(1, np.int32))))
        group = dev.create_bind_group(layout=pipe.get_bind_group_layout(0), entries=[
            {"binding": b, "resource": {"buffer": buf}} for b, buf in entries])
        enc = dev.create_command_encoder()
        cp = enc.begin_compute_pass()
        cp.set_pipeline(pipe)
        cp.set_bind_group(0, group)
        for _ in range(repeat):
            cp.dispatch_workgroups((n_out + _WORKGROUP - 1) // _WORKGROUP)
        cp.end()
        dev.queue.submit([enc.finish()])
        return out

    def _run(self, kind, cfg, n_out, ray_aware=False, inp=None, repeat=1):
        out = self._encode(kind, cfg, n_out, ray_aware, inp, repeat)
        return self._read(out).reshape(n_out, 4).copy()

    def _camera_cfg(self, cam, target, res, t_max, eps, max_steps):
        cam = np.asarray(cam, np.float64)
        fwd = np.asarray(target, np.float64) - cam
        fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, [0, 1, 0])
        right /= np.linalg.norm(right)
        up = np.cross(right, fwd)
        cfg = self._cfg()
        cfg[0:3], cfg[4:7], cfg[8:11], cfg[12:15] = cam, right, up, fwd
        cfg[16:21] = (res[0], res[1], t_max, eps, max_steps)
        return cfg

    def _cfg(self, **kw):
        cfg = np.zeros(self._ws.CFG_LEN, np.float32)
        L = self.layout
        self._ws.editor_cfg(self.editor, cfg, L)
        cfg[21], cfg[22] = L.n_unbounded, L.n_nodes
        # C[37] the objects' own tree, C[38] their unbounded count, C[39] the analytic layer
        cfg[37], cfg[38] = L.resolve_root, L.n_resolve_unb
        cfg[39] = float(L.grid is not None and L.grid.analytic)
        for k, v in kw.items():
            cfg[k] = v
        return cfg

    def evaluate(self, points):
        """(distance, object id) at each row of ``points``: the guarded
        scene field, BVH-pruned by box distance (exact for the minimum)."""
        pts = np.asarray(points, np.float32)
        padded = np.zeros((len(pts), 4), np.float32)
        padded[:, :3] = pts
        r = self._run("eval", self._cfg(), len(pts), inp=padded)
        return r[:, 0], r[:, 1].astype(np.int32)

    def trace(self, cam, target, res=(80, 50), t_max=16.0, eps=1e-3, max_steps=512,
              ray_aware=None, repeat=1, leaf_lists=None, relaxed=False, omega_max=1.6):
        """Sphere-trace primary rays (camera: 1.5 focal length, y up, as ``Tests/test_sdf_ir_render._rays``).
        Returns ``(depth, ids, steps)``, each of shape ``res`` indexed [i, j]:
        hit distance (-1 on a miss), hit object (-1 on a miss) and march steps.

        ``t_max`` is the farthest distance marched: set it past the farthest
        object (the default of 16 clips a scene farther than that from the
        camera). ``repeat`` > 1 issues the dispatch that many times in one
        submission and reads back once: for timing the shader without the
        buffer set-up and readback. ``leaf_lists`` (default: the scene's) builds
        per-tile leaf lists first (and the ray-aware culling they imply): each
        ray then marches a short list of the leaves it crosses instead of walking
        the BVH. ``relaxed`` advances by ``omega * d`` with ``omega`` adapted along
        the ray, up to ``omega_max`` (auto-relaxed sphere tracing, Bán & Valasek
        2023); it evaluates every object a ray can meet rather than
        bounding some by their boxes' entry distance, so it does fewer, dearer steps."""
        cfg = self._camera_cfg(cam, target, res, t_max, eps, max_steps)
        cfg[29] = omega_max
        ra = self.ray_aware if ray_aware is None else ray_aware
        lists = self.leaf_lists if leaf_lists is None else leaf_lists
        n = res[0] * res[1]
        tiles = self._build_tiles(cfg, res, repeat) if lists and self.layout.n_nodes else None
        out = self._encode("trace", cfg, n, ray_aware=ra, repeat=repeat,
                           lists=tiles is not None, tiles_buf=tiles, relaxed=relaxed)
        r = self._read(out).reshape(n, 4).copy()
        return (r[:, 0].reshape(res), r[:, 1].astype(np.int32).reshape(res),
                r[:, 2].astype(np.int32).reshape(res))

    @staticmethod
    def pixel_ray(cam, target, res, i, j):
        """``(origin, unit direction)`` of the ray ``trace`` marches for pixel [i, j]."""
        cam = np.asarray(cam, np.float64)
        fwd = np.asarray(target, np.float64) - cam
        fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, [0, 1, 0])
        right /= np.linalg.norm(right)
        up = np.cross(right, fwd)
        rd = ((i - 0.5 * res[0]) / res[1]) * right + ((j - 0.5 * res[1]) / res[1]) * up + 1.5 * fwd
        return cam, rd / np.linalg.norm(rd)

    def trace_ray(self, origin, direction, t_max=5000.0, eps=1e-3, max_steps=2048):
        """Sphere-trace one ray: ``(depth, object id)``, (-1, -1) on a miss. ``direction``
        need not be unit and may point along any axis (``trace`` builds its camera frame
        from world up, so it can't aim straight up or down)."""
        o = np.asarray(origin, np.float64)
        fwd = np.asarray(direction, np.float64)
        fwd = fwd / np.linalg.norm(fwd)
        helper = np.array([0.0, 1.0, 0.0]) if abs(fwd[1]) < 0.99 else np.array([1.0, 0.0, 0.0])
        right = np.cross(fwd, helper)
        right /= np.linalg.norm(right)
        up = np.cross(right, fwd)
        cfg = self._cfg()
        cfg[0:3], cfg[4:7], cfg[8:11], cfg[12:15] = o, right, up, fwd
        # the shader's pixel (i, j) looks along (i - W/2)/H right and (j - H/2)/H up: pixel
        # (1, 1) of a 2 x 2 frame looks straight along ``fwd``
        cfg[16:21] = (2, 2, t_max, eps, max_steps)
        out = self._encode("trace", cfg, 4, ray_aware=self.ray_aware, repeat=1, lists=False, tiles_buf=None, relaxed=False)
        r = self._read(out).reshape(4, 4)
        return float(r[3, 0]), int(r[3, 1])

    def _build_tiles(self, cfg, res, repeat=1):
        """Run the tile kernel for this camera; returns the list buffer.
        ``cfg`` gets the tile grid size written into it."""
        ts = self._ws.TILE_SIZE
        nx, ny = -(-res[0] // ts), -(-res[1] // ts)
        cfg[25], cfg[26] = nx, ny
        size = 4 * nx * ny * (1 + self._ws.TILE_CAP)
        buf = self._alloc(size)
        self._encode("tiles", cfg, nx * ny, out=buf, repeat=repeat)
        return buf

    def _shade_inputs(self, materials, lights, env):
        """The material and environment rows the shading kernels read (see
        ``wgsl_scene._SHADE_LIB`` for the layout)."""
        R = self._ws.MAT_ROWS
        mat = np.zeros((R * len(materials), 4), np.float32)
        for k, m in enumerate(materials):
            mat[R * k, :3], mat[R * k, 3] = m.color, m.metallic
            mat[R * k + 1, :3] = np.asarray(m.radiance) * m.emissivity * 10.0 if m.emissivity > 0.001 else 0.0
            mat[R * k + 1, 3] = m.roughness
            mat[R * k + 2] = m.alpha, m.ior, m.coat, m.coat_roughness
            mat[R * k + 4, :3] = m.scatter, m.attenuation_distance, m.anisotropy
        if self.layout.grid is not None:
            # the grid's own rows, for a grid hit no object claims
            mat = np.concatenate([mat, np.array([[0.8, 0.8, 0.8, 0.0], [0.0, 0.0, 0.0, 0.5],
                                                 [1.0, 1.45, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0],
                                                 [0.0, 0.0, 0.0, 0.0]], np.float32)])
        e = np.zeros((5 + 3 * max(len(lights), 1), 4), np.float32)
        e[0, :3], e[0, 3] = env.bg_color, float(env.use_gradient)
        e[1, :3], e[1, 3] = env.sky_zenith_color, float(env.skylight_enabled)
        sky = np.asarray(env.skylight_color) * env.skylight_intensity
        visible = np.dot(env.bg_color, env.bg_color) > 1e-8 or np.dot(env.sky_zenith_color, env.sky_zenith_color) > 1e-8
        e[2, :3], e[2, 3] = sky, float(visible)
        e[3, 0] = len(lights)
        e[4, 0], e[4, 1] = env.light_env_scale, env.exposure
        if env.hdri is not None:
            e[3, 1], e[3, 2], e[3, 3] = env.hdri.shape[0], env.hdri_exposure, env.hdri.shape[1]
        for k, light in enumerate(lights):
            e[5 + 3 * k, :3], e[5 + 3 * k, 3] = light.pos, float(light.type)
            e[6 + 3 * k, :3] = np.asarray(light.color) * light.intensity
            e[7 + 3 * k, :3] = light.color
        # the emitters the path tracer samples (see wgsl_scene._PATH_MAIN): env(4).z of them
        # from row env(4).w, two rows each; MAT row 4.w of an emitter is its number + 1
        em = self._emitter_rows(materials)
        if len(em):
            e[4, 2], e[4, 3] = len(em) // 2, len(e)
            for k in range(0, len(em), 2):
                mat[R * int(em[k, 3]) + 4, 3] = k // 2 + 1
            e = np.concatenate([e, em])
        # the paints' rows, after the environment's (MAT row 3 of a painted object points at them)
        rows, at, tex = [], len(mat) + len(e), 0
        for k, m in enumerate(materials):
            q = m.paint
            if q is None:
                continue
            first = at + len(rows)
            if isinstance(q, self._ws.AxesPaint):
                mat[R * k + 3, :2] = 1, first
                rows += [(*q.center, q.size), (q.thickness, 0, 0, 0)]
            elif isinstance(q, self._ws.VolumePaint):
                mat[R * k + 3, :2] = 3, first
                nx, ny, nz = q.image.shape[:3]
                rows += [(*q.lo, 0), (*q.hi, 0), (nx, ny, nz, tex)]
                tex += nx * ny * nz * 3
            else:
                mat[R * k + 3, :2] = 2, first
                h, w = q.image.shape[:2]
                rows += [(*q.center, q.width), (*q.right, q.height), (*q.up, q.opacity), (w, h, tex, 0)]
                tex += h * w
        if rows:
            e = np.concatenate([e, np.asarray(rows, np.float32)])
        return mat, e

    def _emitter_rows(self, materials) -> np.ndarray:
        """Two rows per object the path tracer aims light samples at: opaque, emissive,
        drawn and bounded. Rows (box lo, object) and (box hi, probability): an emitter
        is picked in proportion to its brightest channel times its box's surface area."""
        L, rows, power = self.layout, [], []
        for k, m in enumerate(materials):
            if m.emissivity <= 0.001 or m.alpha < 0.99 or k >= len(L.trees) or L.hidden[k] or L.bounds[k] is None:
                continue
            le = float(np.max(np.asarray(m.radiance, np.float64))) * m.emissivity * 10.0
            lo, hi = (np.asarray(b, np.float64) for b in L.bounds[k])
            e = hi - lo
            area = 2.0 * float(e[0] * e[1] + e[1] * e[2] + e[0] * e[2])
            if le <= 0.0 or not np.isfinite(area):
                continue
            rows += [(*lo, k), (*hi, 0.0)]
            power.append(le * area)
        if not rows:
            return np.zeros((0, 4), np.float32)
        out = np.asarray(rows, np.float64)
        out[1::2, 3] = np.asarray(power) / sum(power)
        return out.astype(np.float32)

    def render(self, cam, target, materials, lights, env=None, res=(160, 100), t_max=64.0,
               eps=1e-3, max_steps=512, ray_aware=None, repeat=1, leaf_lists=None,
               shadows=False, glass=False, max_bounces=3, glass_lists=True,
               relaxed=False, omega_max=1.6):
        """Trace and shade: an (w, h, 3) float image in [0, 1], indexed [i, j]
        like :meth:`trace`. Opaque surfaces only, lit as the old Taichi
        motion-preview tier lit them: per-light Lambert (or
        Cook-Torrance for metals), unshadowed, plus the 0.15-weighted ambient
        term, then ACES and gamma 2.2. ``materials`` is one
        ``wgsl_scene.Material`` per object, ``lights`` a list of
        ``wgsl_scene.Light``, ``env`` a ``wgsl_scene.Environment``. ``repeat`` > 1
        issues both passes that many times before reading back, for timing.
        ``shadows`` casts a hard shadow ray from each hit to each light
        through the BVH (``wgsl_scene.SHADOW_STEPS`` steps). ``glass`` follows
        rays through objects with ``alpha < 0.99`` (Fresnel-split reflection and
        refraction, ``max_bounces`` interactions; see ``wgsl_scene._GLASS_FN``)
        instead of shading them as opaque; ``glass_lists`` gives each such ray a
        per-ray leaf list (``wgsl_scene.GLASS_CAP``) in place of a BVH walk per step;
        ``relaxed`` and ``omega_max`` are as for :meth:`trace` (primary rays only)."""
        ws = self._ws
        if len(materials) != len(self.layout.trees):
            raise ValueError("one material per object")
        env = env or ws.Environment()
        cfg = self._camera_cfg(cam, target, res, t_max, eps, max_steps)
        ra = self.ray_aware if ray_aware is None else ray_aware
        n = res[0] * res[1]
        lists = self.leaf_lists if leaf_lists is None else leaf_lists
        tiles = self._build_tiles(cfg, res, repeat) if lists and self.layout.n_nodes else None
        cfg[29] = omega_max
        hit = self._encode("trace", cfg, n, ray_aware=ra, repeat=repeat,
                           lists=tiles is not None, tiles_buf=tiles, relaxed=relaxed)
        mat, e = self._shade_inputs(materials, lights, env)
        cfg[27] = len(mat)
        cfg[28] = min(max(int(max_bounces), 1), self._ws.GLASS_STACK - 1)
        extra = [(7, np.concatenate([mat, e]))]
        if env.hdri is not None:
            extra.append((11, _hdri_data(env)))
        tex = _texture_data(materials)
        if tex is not None:
            extra.append((12, tex))
        out = self._encode("shade", cfg, n, inp=hit, extra=extra, repeat=repeat, shadows=shadows,
                           glass=glass, glass_lists=glass_lists, hdri=env.hdri is not None,
                           paint=self._ws.paint_flags(materials))
        img = self._read(out).reshape(n, 4)
        return img[:, :3].reshape(res[0], res[1], 3).copy()

    def path_trace(self, cam, target, materials, lights, env=None, res=(160, 100), samples=8,
                   max_bounces=3, t_max=None, seed=0, first_sample=0, low=False, volume_bounces=64,
                   denoise=None, alpha=False):
        """A path-traced image, as ``Scene.render_raytrace_sample`` accumulated
        over ``samples`` samples and tone mapped: an (w, h, 3) float image in
        [0, 1], indexed [i, j]. Each pixel averages ``samples`` jittered paths
        of up to ``max_bounces`` interactions; ``seed`` and ``first_sample``
        pick the random streams (the same arguments give the same image).
        Materials, lights and the environment are as for :meth:`render`; a
        material's coat, textures and the HDRI are not mirrored. The editor
        state (:meth:`set_editor`) cuts the objects and draws its overlays on
        the camera ray (not in reflections). ``low`` renders the low-resolution look
        (:attr:`PathSession.low`). ``volume_bounces`` caps the scattering events inside a
        glass medium per path, apart from ``max_bounces`` (which counts surface events), so a
        cloudy object doesn't use up the surface bounces. ``denoise`` (None, or True or a
        quality: "high", "balanced", "fast") runs Open Image Denoise over the result
        (:meth:`PathSession.denoise`). ``alpha`` renders the background transparent and
        returns (w, h, 4) (:meth:`PathSession.rgba`). For a live view use :class:`PathSession`."""
        denoise = "high" if denoise is True else (None if denoise is False else denoise)
        sess = PathSession(self, res, materials, lights, env, max_bounces=max_bounces,
                           t_max=t_max, seed=seed, low=low, volume_bounces=volume_bounces,
                           aov=denoise is not None, alpha=alpha)
        sess.set_camera(cam, target)
        sess._build_tiles()
        for k in range(samples):
            sess.sample(first_sample + k)
        if denoise is not None:
            sess.denoise(denoise)
        return sess.rgba() if alpha else sess.image()

    def session(self, res, materials, lights, env=None, **kw):
        """A progressive path tracer on this scene: see :class:`PathSession`."""
        return PathSession(self, res, materials, lights, env, **kw)


DENOISE_FIRST = 16     # the first sample count a live session denoises at (then 32, 64, ...)


class PathSession:
    """The interactive path tracer: accumulation, display and convergence stay on the GPU.

    Call :meth:`frame` once per displayed frame with the camera; it follows
    ``progressive.Progressive`` (restart on a scene or camera change, a quick
    frame while the camera moves, then 4x4, 2x2 and full-resolution passes
    that accumulate until each 8x8 tile's variance is under ``threshold``)
    and returns whether the display changed. :meth:`image` reads it back as an
    (w, h, 3) array in [0, 1]; ``display`` is the GPU buffer (vec4 per pixel,
    index ``i * h + j``) for a presenter to read in place. After editing the
    scene (``WgslScene.set_tree``) or the materials, lights and environment
    (:meth:`update`), the next frame restarts.

    ``budget_ms`` (e.g. 14 for 60 fps) turns on the frame governor: a moving frame is one
    sample of direct light and ambient (1 bounce) every ``stride``-th pixel, the stride chosen
    from the measured cost of the last moving frames to fit the budget (1 to 4; the display
    repeats each sample over its block). Still frames are unchanged. Every 4th moving frame is timed
    (that waits for the GPU).

    ``aov`` also sums, per pixel, the albedo and normal of each sample's first surface (the
    guides of :meth:`denoise`); without it the path kernel compiles without them.
    :meth:`set_denoising` makes :meth:`frame` denoise as the picture refines (at 16, 32,
    64, ... samples and once it settles) and hold the last denoised picture in between.
    ``alpha`` renders the background transparent: a camera ray that leaves the scene adds
    no colour, and each pixel's coverage (with the environment's shadow catcher, the
    shadow on the floor) is summed beside the guides; :meth:`rgba` reads the picture with
    it. It implies ``aov``.
    """

    def __init__(self, scene, res, materials, lights, env=None, max_bounces=3, t_max=None,
                 seed=0, threshold=1e-3, budget_ms=None, low=False, volume_bounces=64, aov=False,
                 alpha=False):
        from . import progressive
        self.scene = scene
        # low: the low-resolution look (C[158]): every surface opaque, non-metallic and
        # uncoated, and each path ends at its first opaque hit (direct light and ambient)
        self.low = bool(low)
        self.alpha = bool(alpha)
        self.aov = bool(aov) or self.alpha
        self.denoising = None               # a quality: frame() denoises as it refines
        self.denoise_error = None           # why live denoising stopped (an OIDN failure)
        self._denoised_at = -1
        # scattering events inside a glass medium allowed per path, apart from max_bounces
        self.volume_bounces = int(volume_bounces)
        self._wgpu, self._ws = scene._wgpu, scene._ws
        self.device = scene.device
        self.max_bounces, self.t_max, self.seed, self.threshold = int(max_bounces), t_max, seed, threshold
        # budget_ms: while the camera moves, one direct-light sample (one bounce) per frame at
        # the finest stride that fits the budget
        self.governor = progressive.Governor(budget_ms) if budget_ms else None
        self._motion = (1, 1) if budget_ms else ()
        self.b_cfg = self.device.create_buffer(size=4 * self._ws.CFG_LEN, usage=self._wgpu.BufferUsage.STORAGE
                                               | self._wgpu.BufferUsage.COPY_DST)
        self._alloc(res)
        self._mat = None
        self.update(materials, lights, env)
        self.samples_taken = 0
        self.last_ms = 0.0
        self._pipes = {}
        self._load_print()

    def _alloc(self, res) -> None:
        """The per-resolution state: buffers, the schedule, the tile grid."""
        from . import progressive
        self.res = (int(res[0]), int(res[1]))
        ts = self._ws.TILE_SIZE
        self.tiles = (-(-self.res[0] // ts), -(-self.res[1] // ts))
        nt = self.tiles[0] * self.tiles[1]
        self.state = progressive.Progressive(nt, *self._motion)
        n = self.res[0] * self.res[1]
        B = self._wgpu.BufferUsage
        mk = lambda size: self.device.create_buffer(size=size, usage=B.STORAGE | B.COPY_SRC | B.COPY_DST)
        self.b_acc, self.b_m2, self.display = mk(16 * n), mk(16 * n), mk(16 * n)
        self.b_prev = mk(16 * n)            # the last moving frame, faded out after the camera stops
        self.b_ovl = mk(16 * n)             # the printability tint of each pixel's camera ray
        self.b_aux = mk(32 * n) if self.aov else None   # the denoiser's guides: albedo, normal sums
        self._denoised = None               # the denoised picture, laid out like b_acc
        self._use_prev = False
        # one i32 buffer: the convergence flags (one per tile), then the primary-ray tile lists
        self.b_conv = mk(4 * nt * (2 + self._ws.TILE_CAP))
        self._cam = None
        self._dirty = True
        self._displayed = False
        self._tiles_ok = False
        self._moving_frames = 0

    def resize(self, res) -> None:
        """Change the render resolution (a window resize): new buffers, the accumulation restarts.
        ``display`` is a new buffer, so a presenter must re-bind it."""
        if tuple(int(x) for x in res) == self.res:
            return
        self._alloc(res)

    # -- state ---------------------------------------------------------------------------

    def update(self, materials=None, lights=None, env=None) -> None:
        """New materials, lights or environment (any may be omitted: unchanged); restarts."""
        if materials is not None:
            if len(materials) != len(self.scene.layout.trees):
                raise ValueError("one material per object")
            self._materials = materials
        if lights is not None:
            self._lights = lights
        if env is not None or self._mat is None:
            self._env = env or self._ws.Environment()
        self._upload_shading()
        if env is not None or not hasattr(self, "_hdri"):
            self._hdri = (self.scene._storage(_hdri_data(self._env)) if self._env.hdri is not None else None)
        if materials is not None or not hasattr(self, "_tex"):
            tex = _texture_data(self._materials)
            self._tex = self.scene._storage(tex) if tex is not None else None
            self._paint = self._ws.paint_flags(self._materials)
        self._dirty = True

    def _upload_shading(self) -> None:
        """The material and environment rows; on a restart only when they changed (the
        emitters follow the objects' bounds and hidden flags)."""
        mat, e = self.scene._shade_inputs(self._materials, self._lights, self._env)
        rows = np.concatenate([mat, e])
        if self._mat is not None and np.array_equal(rows, self._rows):
            return
        self._rows, self._mat_rows = rows, len(mat)
        self._mat = self.scene._storage(rows)
        if self._cam is not None:
            self._cfg_base[27] = self._mat_rows

    def set_editor(self, editor) -> None:
        """New editor state (``wgsl_scene.Editor`` or None) for the scene. A
        change of the picked object only re-tints the display; any other
        change restarts."""
        old = self.scene.editor
        self.scene.set_editor(editor)
        self._load_print()
        if self._cam is not None:
            self.set_camera(*self._cam)
        if old is not None and editor is not None and dataclasses.replace(old, highlight=editor.highlight) == editor:
            if self._displayed:
                self._show(self._shown_stride)
        else:
            self._dirty = True

    def _load_print(self) -> None:
        """The FEAT buffer (skip flags, feature mask) for the editor's printability tints."""
        ed = self.scene.editor
        self._printing = self._ws.print_flags(ed)
        if self._printing:
            pr = ed.printability
            key = (pr.skip, id(pr.features))
            if getattr(self, "_feat_key", None) != key:
                self._feat = self.scene._storage(self._ws.print_data(ed, len(self.scene.layout.trees)))
                self._feat_key = key

    version = 0         # goes up with every edit to the scene, for a layer that follows it (overlays)

    def mark_scene_dirty(self) -> None:
        """The scene was edited: the next frame restarts (and may animate, see Progressive)."""
        self._dirty = True
        self.version += 1

    def _clear(self) -> None:
        enc = self.device.create_command_encoder()
        for b in (self.b_acc, self.b_m2, self.b_conv) + ((self.b_aux,) if self.aov else ()):
            enc.clear_buffer(b)
        self._denoised = None
        self.device.queue.submit([enc.finish()])

    # -- kernels -------------------------------------------------------------------------

    def _pipe(self, kind):
        flags = ((*self._ws.editor_flags(self.scene.editor), self._hdri is not None, *self._paint, self._printing,
                  self.aov, self.alpha)
                 if kind == "path" else (self._printing,) if kind == "tonemap" else ())
        key = (kind, *flags)
        if key not in self._pipes:
            if kind == "path":
                src = self._ws.emit_scene(self.scene.layout, "path", cuts=flags[0], overlays=flags[1],
                                          hdri=flags[2], paint=flags[3], paint_tex=flags[4], printing=flags[5],
                                          aov=flags[6], alpha=flags[7])
            elif kind == "tiles":
                src = self._ws.emit_scene(self.scene.layout, "tiles")
            elif kind == "tonemap":
                src = self._ws.emit_progressive(kind, printing=flags[0])
            else:
                src = self._ws.emit_progressive(kind)
            module = self.device.create_shader_module(code=src)
            self._pipes[key] = self.device.create_compute_pipeline(
                layout="auto", compute={"module": module, "entry_point": "main"})
        return self._pipes[key]

    def _dispatch(self, kind, entries, n):
        pipe = self._pipe(kind)
        group = self.device.create_bind_group(layout=pipe.get_bind_group_layout(0), entries=[
            {"binding": b, "resource": {"buffer": buf}} for b, buf in entries])
        enc = self.device.create_command_encoder()
        cp = enc.begin_compute_pass()
        cp.set_pipeline(pipe)
        cp.set_bind_group(0, group)
        cp.dispatch_workgroups((n + _WORKGROUP - 1) // _WORKGROUP)
        cp.end()
        self.device.queue.submit([enc.finish()])

    def _write_cfg(self, sample, stride, adaptive, bounces=None):
        cfg = self._cfg_base.copy()
        cfg[36] = float(self._use_prev)
        cfg[157] = self._env.exposure
        cfg[158] = float(self.low)
        cfg[159] = self.volume_bounces
        env = self._env
        cfg[160] = float(self.alpha)
        cfg[161] = float(self.alpha and env.shadow_catcher)
        cfg[162], cfg[163] = env.catcher_height, env.catcher_strength
        cfg[30], cfg[31], cfg[32], cfg[33], cfg[34] = sample, self.seed, stride, float(adaptive), self.threshold
        if bounces is not None:
            cfg[28] = bounces
        self.device.queue.write_buffer(self.b_cfg, 0, cfg.tobytes())

    def set_camera(self, cam, target) -> bool:
        """Point the camera; returns True if it moved since the last call (the first call
        is a scene restart, not a movement)."""
        cam, target = np.asarray(cam, np.float64), np.asarray(target, np.float64)
        moved = self._cam is not None and not (np.array_equal(cam, self._cam[0])
                                               and np.array_equal(target, self._cam[1]))
        if moved or self._cam is None:
            self._tiles_ok = False
        self._cam = (cam.copy(), target.copy())
        t_max = self.scene.reach(cam) if self.t_max is None else self.t_max
        cfg = self.scene._camera_cfg(cam, target, self.res, t_max, 1e-3, 0)
        cfg[25], cfg[26], cfg[35] = self.tiles[0], self.tiles[1], self.tiles[0] * self.tiles[1]
        cfg[27] = self._mat_rows
        cfg[28] = self.max_bounces
        self._cfg_base = cfg
        return moved

    def sample(self, index, stride=1, adaptive=False, bounces=None) -> None:
        """Add one path sample per pixel (every ``stride``-th) to the accumulation."""
        sc = self.scene
        if not self._tiles_ok:
            self._build_tiles()
        self._write_cfg(index, stride, adaptive, bounces)
        self._dispatch("path", [(0, sc.b_params), (1, sc.b_obj), (2, sc.b_nodes), (3, sc.b_unb),
                                (4, self.b_cfg), (6, self.b_acc), (7, self._mat),
                                (8, self.b_m2), (9, self.b_conv)] + sc._grid_entries()
                       + ([(11, self._hdri)] if self._hdri is not None else [])
                       + ([(12, self._tex)] if self._tex is not None else [])
                       + ([(13, self.b_ovl), (14, self._feat)] if self._printing else [])
                       + ([(15, self.b_aux)] if self.aov else []),
                       self.res[0] * self.res[1])
        self.samples_taken += 1
        if not self.denoising:
            self._denoised = None

    def _build_tiles(self) -> None:
        """The primary-ray leaf list of every 8x8 tile for this camera and BVH (the sample
        kernel reads it for the camera ray). Needed after anything that moves a camera or a bound."""
        if self._cam is None:
            return
        self._write_cfg(0, 1, False)
        self._dispatch("tiles", [(2, self.scene.b_nodes), (4, self.b_cfg), (9, self.b_conv)],
                       self.tiles[0] * self.tiles[1])
        self._tiles_ok = True

    def _show(self, stride) -> None:
        self._shown_stride = stride
        self._write_cfg(0, stride, False)
        acc = self._denoised if self._denoised is not None and stride == 1 else self.b_acc
        self._dispatch("tonemap", [(4, self.b_cfg), (5, acc), (6, self.display), (7, self.b_prev),
                                   (8, self.b_m2)] + ([(10, self.b_ovl)] if self._printing else []),
                       self.res[0] * self.res[1])

    def _scan(self) -> int:
        self._write_cfg(0, 1, False)
        self._dispatch("converge", [(4, self.b_cfg), (5, self.b_acc), (8, self.b_m2), (9, self.b_conv)],
                       self.tiles[0] * self.tiles[1])
        return self.converged_tiles

    # -- frames --------------------------------------------------------------------------

    def frame(self, cam, target, moving=None, over_ui=False) -> bool:
        """One displayed frame. The camera counts as moving when it differs from the last
        frame's (a wheel zoom, a drag, a program-driven orbit alike); ``moving=True`` forces it
        (a drag that has not moved the camera yet). Returns True if the display buffer was rewritten."""
        moved = self.set_camera(cam, target)
        moving = moved or bool(moving)      # a camera that changed is moving, however it was driven
        step = self.state.plan(moving=moving, scene_dirty=self._dirty, over_ui=over_ui,
                               motion_stride=self.governor.stride if self.governor else 1)
        self._dirty = False
        if step.keep_preview:
            enc = self.device.create_command_encoder()
            enc.copy_buffer_to_buffer(self.display, 0, self.b_prev, 0, self.display.size)
            self.device.queue.submit([enc.finish()])
        self._use_prev = step.use_preview
        if step.clear:
            self._clear()
            self._tiles_ok = False
            self._upload_shading()
        if step.samples == 0:
            # settled: one last denoise of the final accumulation
            if self.denoising and self.state.settled and self._denoised_at != self.state.frame_count:
                return self._live_denoise()
            return False
        # timing waits for the GPU (a stall the CPU would otherwise overlap with the next frame's
        # work), so only every 4th moving frame is timed
        timed = self.governor is not None and moving and self._moving_frames % 4 == 0
        self._moving_frames = self._moving_frames + 1 if moving else 0
        if timed:
            t0 = time.perf_counter()
        for k in range(step.samples):
            self.sample(step.first_sample + k, step.stride, step.adaptive, step.bounces)
        self._show(step.stride if step.display == "blocks" else 1)
        if timed:
            self.device.queue.read_buffer(self.display, 0, 16)      # waits for the frame
            self.last_ms = (time.perf_counter() - t0) * 1000.0
            self.governor.record(self.last_ms)
        if step.mark:
            self.state.scanned(self._scan())
        fc = self.state.frame_count
        if (self.denoising and step.display == "full" and step.stride == 1 and not moving
                and step.bounces is None and fc >= DENOISE_FIRST and fc & (fc - 1) == 0):
            self._live_denoise()
        self._displayed = True
        return True

    def set_denoising(self, quality) -> None:
        """Denoise as :meth:`frame` refines (``quality``: "high", "balanced" or "fast"), or
        stop (None: the display goes back to the noisy accumulation)."""
        if quality == self.denoising:
            return
        self.denoising = quality
        if quality is None and self._denoised is not None:
            self._denoised = None
            if self._displayed:
                self._show(1)
        elif quality is not None:
            self._denoised_at = -1
            if self.state.stride == 1 and self.state.frame_count >= DENOISE_FIRST:
                self._live_denoise()

    def _live_denoise(self) -> bool:
        """:meth:`denoise` for the live view: an OIDN failure (a device or driver error)
        stops live denoising and is kept in ``denoise_error`` instead of ending the frame."""
        try:
            self.denoise(self.denoising)
            return True
        except Exception as e:  # OIDN's own errors are RuntimeError; keep the viewer running
            self.denoise_error = f"{type(e).__name__}: {e}"
            self.denoising = None
            self._denoised = None
            self._show(1)
            return True

    def _acc(self) -> np.ndarray:
        return np.frombuffer(self.device.queue.read_buffer(self.b_acc), dtype=np.float32).reshape(-1, 4)

    def radiance(self) -> np.ndarray:
        """The accumulated radiance: each pixel's mean, linear and before exposure, as an
        (w, h, 3) float32 array (0 where a pixel has no sample)."""
        a = self._acc()
        return (a[:, :3] / np.maximum(a[:, 3:], 1.0)).reshape(self.res[0], self.res[1], 3)

    def guides(self):
        """The denoiser's guides, each an (w, h, 3) float32 array: the mean albedo (in
        [0, 1]) and the mean normal (in [-1, 1], not renormalised) of each pixel's first
        surface. Needs ``aov``."""
        if not self.aov:
            raise RuntimeError("guides need a session made with aov=True")
        a = np.frombuffer(self.device.queue.read_buffer(self.b_aux), dtype=np.float32).reshape(-1, 2, 4)
        k = np.maximum(a[:, 0, 3:], 1.0)
        shape = (self.res[0], self.res[1], 3)
        return (a[:, 0, :3] / k).reshape(shape), (a[:, 1, :3] / k).reshape(shape)

    def denoise(self, quality="high") -> None:
        """Denoise what has accumulated with Open Image Denoise (:func:`fluidform.denoise.denoise`,
        the ``denoise`` extra), guided by the albedo and normal when the session has ``aov``,
        and show it: :meth:`image` and ``display`` read the denoised picture, tone mapped and
        overlaid as usual, until the next sample. The accumulation is unchanged, so sampling
        carries on from the noisy sum."""
        from .. import denoise as dn
        a = self._acc()
        count = a[:, 3:]
        color = (a[:, :3] / np.maximum(count, 1.0)).reshape(self.res[0], self.res[1], 3)
        # OIDN wants the picture upright, (h, w) with the top row first; the buffers are
        # [i, j] with j up
        upright = lambda x: np.ascontiguousarray(x.transpose(1, 0, 2)[::-1])
        guides = [upright(g) for g in self.guides()] if self.aov else [None, None]
        out = dn.denoise(upright(color), *guides, quality=quality)[::-1].transpose(1, 0, 2)
        # laid out like the accumulation (sum, count), so the display's fade and picks still work
        rows = np.concatenate([out.reshape(-1, 3) * count, count], axis=1).astype(np.float32)
        B = self._wgpu.BufferUsage
        if self._denoised is None or self._denoised.size != rows.nbytes:
            self._denoised = self.device.create_buffer(size=rows.nbytes, usage=B.STORAGE | B.COPY_DST | B.COPY_SRC)
        self.device.queue.write_buffer(self._denoised, 0, rows.tobytes())
        self._denoised_at = self.state.frame_count
        self._show(1)
        self._displayed = True

    @property
    def denoised(self) -> bool:
        """True while the display shows a denoised picture (:meth:`denoise`; the next sample or
        restart ends it, or with :meth:`set_denoising` on, the next restart)."""
        return self._denoised is not None

    def image(self) -> np.ndarray:
        """The display as an (w, h, 3) float32 array in [0, 1] (tone mapped now if no frame ran)."""
        if not self._displayed:
            self._show(1)
        d = np.frombuffer(self.device.queue.read_buffer(self.display), dtype=np.float32)
        return d.reshape(-1, 4)[:, :3].reshape(self.res[0], self.res[1], 3).copy()

    def rgba(self) -> np.ndarray:
        """The picture with its transparent background, for a session made with ``alpha``:
        an (w, h, 4) float32 array in [0, 1], straight (not premultiplied) alpha. Alpha is
        each pixel's coverage. The colour is the accumulation (or the denoised picture)
        divided by it before the tonemap, as the display tone maps it (exposure, ACES,
        gamma 2.2), so a pixel the scene half covers keeps the scene's colour. Overlays
        and the pick tint are not drawn."""
        if not self.alpha:
            raise RuntimeError("rgba needs a session made with alpha=True")
        a = self._acc()
        count = np.maximum(a[:, 3:], 1.0)
        aux = np.frombuffer(self.device.queue.read_buffer(self.b_aux), dtype=np.float32).reshape(-1, 2, 4)
        cov = np.clip(aux[:, 1, 3:] / count, 0.0, 1.0)
        if self._denoised is not None:
            d = np.frombuffer(self.device.queue.read_buffer(self._denoised), dtype=np.float32).reshape(-1, 4)
            rad = d[:, :3] / np.maximum(d[:, 3:], 1.0)      # laid out like the accumulation
        else:
            rad = a[:, :3] / count
        col = np.where(cov > 1e-4, rad / np.maximum(cov, 1e-4), 0.0) * self._env.exposure
        col = np.clip((col * (2.51 * col + 0.03)) / (col * (2.43 * col + 0.59) + 0.14), 0.0, 1.0)
        col = np.power(col, 1.0 / 2.2)
        out = np.concatenate([col, cov], axis=1).astype(np.float32)
        return out.reshape(self.res[0], self.res[1], 4)

    @property
    def samples_per_pixel(self) -> int:
        """Samples a full-resolution pixel has had, from the schedule (no GPU read-back; the
        accumulated counts are ``sample_counts``, which copies the whole buffer)."""
        return self.state.frame_count

    @property
    def sample_counts(self) -> np.ndarray:
        """Samples taken per pixel, shape ``res``."""
        a = np.frombuffer(self.device.queue.read_buffer(self.b_acc), dtype=np.float32).reshape(-1, 4)
        return a[:, 3].reshape(self.res).astype(np.int32)

    @property
    def converged_tiles(self) -> int:
        nt = self.tiles[0] * self.tiles[1]
        conv = np.frombuffer(self.device.queue.read_buffer(self.b_conv, 0, 4 * nt), dtype=np.int32)
        return int((conv == 1).sum())
