"""Run emitted WGSL (``wgsl_emit``) on the GPU through wgpu-py.

Optional: needs the ``wgpu`` package (``pip install wgpu``); nothing else in
FluidForm imports this module. It exists to prove the IR has a second
backend that does not go through Taichi: :meth:`WgslProgram.evaluate` is
checked against ``numpy_eval``, and :class:`WgslScene` traces and shades
trees (one tree is ``WgslScene([tree])``) with the same step guard the Taichi
renderer applies to a twisted or sheared field (``analysis.guard_values``).

Like ``taichi_lower``, programs are cached by ``structural_key``: changing a
value rewrites the parameter buffer and reuses the pipelines.
"""
from __future__ import annotations

import numpy as np

from . import wgsl_emit
from . import nodes as n

# Points per dispatch of an evaluation (well under 65535 workgroups' worth).
_EVAL_CHUNK = 1 << 21
_WORKGROUP = 64

_device = None
_cache: dict[tuple, "WgslProgram"] = {}


def available() -> bool:
    """Whether wgpu imports and finds an adapter."""
    try:
        _get_device()
    except Exception:
        return False
    return True


def _get_device():
    global _device
    if _device is None:
        import wgpu
        adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
        _device = adapter.request_device_sync()
    return _device


_EVAL_MAIN = """
@group(0) @binding(0) var<storage, read> P: array<f32>;
@group(0) @binding(1) var<storage, read> pts: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;

{sdf}
@compute @workgroup_size({wg})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let i = gid.x;
    if (i >= arrayLength(&out)) {{ return; }}
    out[i] = ir_sdf(pts[i].xyz, 0u);
}}
"""

class WgslProgram:
    """A tree structure compiled to a WGSL evaluation kernel (unguarded
    distances); see :func:`compile`. Tracing is :class:`WgslScene`."""

    def __init__(self, node: n.Node):
        if not wgsl_emit.supported(node):
            raise NotImplementedError("a Native part has no WGSL form")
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

    def _run(self, inp: np.ndarray, n_out: int, params=None) -> np.ndarray:
        dev, wgpu = self.device, self._wgpu
        params = self.params if params is None else params
        pipe = self._pipeline()
        buf_in = dev.create_buffer_with_data(data=inp, usage=wgpu.BufferUsage.STORAGE)
        buf_out = dev.create_buffer(size=4 * n_out,
                                    usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC)
        group = dev.create_bind_group(layout=pipe.get_bind_group_layout(0), entries=[
            {"binding": 0, "resource": {"buffer": params}},
            {"binding": 1, "resource": {"buffer": buf_in}},
            {"binding": 2, "resource": {"buffer": buf_out}},
        ])
        enc = dev.create_command_encoder()
        cp = enc.begin_compute_pass()
        cp.set_pipeline(pipe)
        cp.set_bind_group(0, group)
        cp.dispatch_workgroups((n_out + _WORKGROUP - 1) // _WORKGROUP)
        cp.end()
        dev.queue.submit([enc.finish()])
        return np.frombuffer(dev.queue.read_buffer(buf_out), dtype=np.float32).copy()

    def evaluate(self, points, params=None) -> np.ndarray:
        """Signed distance at each row of ``points`` (N, 3), unguarded."""
        pts = np.asarray(points, dtype=np.float32)
        # A dispatch is at most 65535 workgroups (4.19M points): go in chunks.
        out = np.empty(len(pts), np.float32)
        for a in range(0, len(pts), _EVAL_CHUNK):
            part = pts[a:a + _EVAL_CHUNK]
            padded = np.zeros((len(part), 4), np.float32)
            padded[:, :3] = part
            out[a:a + len(part)] = self._run(padded, len(part), params)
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


class WgslScene:
    """Many IR objects as one WGSL scene (see ``wgsl_scene``): share groups,
    per-object parameter slots, a BVH, and the Taichi renderer's step guard.

    ``ray_aware`` (traces only) drops BVH boxes the ray misses and bounds the
    step by the entry distance of boxes ahead; it returns a bound along that
    one ray, so it is never used for :meth:`evaluate`.
    """

    def __init__(self, trees, ray_aware: bool = True, leaf_lists: bool = True):
        import wgpu
        from . import wgsl_scene
        self._wgpu, self._ws = wgpu, wgsl_scene
        self.device = _get_device()
        self.layout = wgsl_scene.SceneLayout(trees)
        self.ray_aware = ray_aware
        self.leaf_lists = leaf_lists
        self._pipelines: dict[tuple, object] = {}
        self._upload()

    @property
    def n_groups(self) -> int:
        return len(self.layout.groups)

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
        """Re-read every point set's cloud (its points, count and bounds):
        rewrites the data, the bounds and the BVH; no recompile."""
        self.layout.refresh()
        self._upload()

    def set_tree(self, i: int, tree: n.Node) -> None:
        """Edit object ``i`` (same structure): rewrites buffers, no recompile."""
        self.layout.set_tree(i, tree)
        self._upload()

    def _pipeline(self, kind: str, ray_aware: bool, lists: bool = False, shadows: bool = False,
                  glass: bool = False, glass_lists: bool = True, relaxed: bool = False):
        key = (kind, ray_aware, lists, shadows, glass, glass_lists, relaxed)
        if key not in self._pipelines:
            src = self._ws.emit_scene(self.layout, kind, ray_aware, lists=lists, shadows=shadows, glass=glass,
                                       glass_lists=glass_lists, relaxed=relaxed)
            module = self.device.create_shader_module(code=src)
            self._pipelines[key] = self.device.create_compute_pipeline(
                layout="auto", compute={"module": module, "entry_point": "main"})
        return self._pipelines[key]

    def _encode(self, kind, cfg, n_out, ray_aware=False, inp=None, repeat=1, extra=(),
                out_size=16, lists=False, out=None, tiles_buf=None, shadows=False, glass=False,
                glass_lists=True, relaxed=False):
        """Dispatch ``kind`` and return its output buffer (not read back).
        ``inp`` is a numpy array or a GPU buffer; ``extra`` is more
        (binding, numpy array) pairs; ``out_size`` the bytes per output item."""
        dev, wgpu = self.device, self._wgpu
        pipe = self._pipeline(kind, ray_aware, lists, shadows, glass, glass_lists, relaxed)
        cfg = np.asarray(cfg, np.float32)
        entries = [(0, self.b_params), (1, self.b_obj), (2, self.b_nodes), (3, self.b_unb),
                   (4, self._storage(cfg))]
        if inp is not None:
            entries.append((5, self._storage(inp) if isinstance(inp, np.ndarray) else inp))
        entries += [(b, self._storage(a)) for b, a in extra]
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
            if kind == "shade" and not (shadows or glass):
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
        cfg = np.zeros(32, np.float32)
        cfg[21], cfg[22] = len(self.layout.unbounded), self.layout.n_nodes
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
        the ray, up to ``omega_max`` (auto-relaxed sphere tracing, as the Taichi
        visibility pass); it evaluates every object a ray can meet rather than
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
        mat = np.zeros((3 * len(materials), 4), np.float32)
        for k, m in enumerate(materials):
            mat[3 * k, :3], mat[3 * k, 3] = m.color, m.metallic
            mat[3 * k + 1, :3] = np.asarray(m.radiance) * m.emissivity * 10.0 if m.emissivity > 0.001 else 0.0
            mat[3 * k + 1, 3] = m.roughness
            mat[3 * k + 2, :2] = m.alpha, m.ior
        e = np.zeros((4 + 3 * max(len(lights), 1), 4), np.float32)
        e[0, :3], e[0, 3] = env.bg_color, float(env.use_gradient)
        e[1, :3], e[1, 3] = env.sky_zenith_color, float(env.skylight_enabled)
        sky = np.asarray(env.skylight_color) * env.skylight_intensity
        visible = np.dot(env.bg_color, env.bg_color) > 1e-8 or np.dot(env.sky_zenith_color, env.sky_zenith_color) > 1e-8
        e[2, :3], e[2, 3] = sky, float(visible)
        e[3, 0] = len(lights)
        for k, light in enumerate(lights):
            e[4 + 3 * k, :3], e[4 + 3 * k, 3] = light.pos, float(light.type)
            e[5 + 3 * k, :3] = np.asarray(light.color) * light.intensity
            e[6 + 3 * k, :3] = light.color
        return mat, e

    def render(self, cam, target, materials, lights, env=None, res=(160, 100), t_max=64.0,
               eps=1e-3, max_steps=512, ray_aware=None, repeat=1, leaf_lists=None,
               shadows=False, glass=False, max_bounces=3, glass_lists=True,
               relaxed=False, omega_max=1.6):
        """Trace and shade: an (w, h, 3) float image in [0, 1], indexed [i, j]
        like :meth:`trace`. Opaque surfaces only, lit as the Taichi
        renderer's motion-preview tier lights them: per-light Lambert (or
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
        out = self._encode("shade", cfg, n, inp=hit, extra=[(7, np.concatenate([mat, e]))],
                           repeat=repeat, shadows=shadows, glass=glass, glass_lists=glass_lists)
        img = self._read(out).reshape(n, 4)
        return img[:, :3].reshape(res[0], res[1], 3).copy()

    def path_trace(self, cam, target, materials, lights, env=None, res=(160, 100), samples=8,
                   max_bounces=3, t_max=1000.0, seed=0, first_sample=0):
        """A path-traced image, as ``Scene.render_raytrace_sample`` accumulated
        over ``samples`` samples and tone mapped: an (w, h, 3) float image in
        [0, 1], indexed [i, j]. Each pixel averages ``samples`` jittered paths
        of up to ``max_bounces`` interactions; ``seed`` and ``first_sample``
        pick the random streams (the same arguments give the same image).
        Materials, lights and the environment are as for :meth:`render`; a
        material's coat, textures, the HDRI, the floor and bounding box
        overlays are not mirrored."""
        ws = self._ws
        if len(materials) != len(self.layout.trees):
            raise ValueError("one material per object")
        env = env or ws.Environment()
        cfg = self._camera_cfg(cam, target, res, t_max, 1e-3, 0)
        mat, e = self._shade_inputs(materials, lights, env)
        cfg[27] = len(mat)
        cfg[28] = max(int(max_bounces), 1)
        cfg[31] = seed
        n = res[0] * res[1]
        accum = self._alloc(16 * n)
        extra = [(7, np.concatenate([mat, e]))]
        for k in range(samples):
            cfg[30] = first_sample + k
            self._encode("path", cfg, n, out=accum, extra=extra)
        a = self._read(accum).reshape(n, 4)
        col = a[:, :3] / np.maximum(a[:, 3:4], 1.0)
        x = col
        mapped = np.clip((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0)
        return (mapped ** (1.0 / 2.2)).reshape(res[0], res[1], 3).astype(np.float32)
