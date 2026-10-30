"""Run emitted WGSL (``wgsl_emit``) on the GPU through wgpu-py.

Optional: needs the ``wgpu`` package (``pip install wgpu``); nothing else in
FluidForm imports this module. It exists to prove the IR has a second
backend that does not go through Taichi: :meth:`WgslProgram.evaluate` is
checked against ``numpy_eval``, and :meth:`WgslProgram.trace` is a sphere
tracer for one tree with the same step guard the Taichi renderer applies to
a twisted or sheared field (``analysis.guard_values``).

Like ``taichi_lower``, programs are cached by ``structural_key``: changing a
value rewrites the parameter buffer and reuses the pipelines.
"""
from __future__ import annotations

import numpy as np

from . import analysis, wgsl_emit
from . import nodes as n

_WORKGROUP = 64
_GUARD_SLOTS = 8  # lo(3), hi(3), margin, inv_l: after the tree's PARAMs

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

# C: cam(0..2) right(4..6) up(8..10) fwd(12..14) w h t_max eps max_steps (16..20)
_TRACE_MAIN = """
@group(0) @binding(0) var<storage, read> P: array<f32>;
@group(0) @binding(1) var<storage, read> C: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;

{sdf}
fn field(p: vec3<f32>) -> f32 {{
    let d = ir_sdf(p, 0u);
{guard}}}

@compute @workgroup_size({wg})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let idx = gid.x;
    let w = u32(C[16]);
    let h = u32(C[17]);
    if (idx >= w * h) {{ return; }}
    let i = idx / h;
    let j = idx % h;
    let cam = vec3<f32>(C[0], C[1], C[2]);
    let right = vec3<f32>(C[4], C[5], C[6]);
    let up = vec3<f32>(C[8], C[9], C[10]);
    let fwd = vec3<f32>(C[12], C[13], C[14]);
    let u = (f32(i) - 0.5 * C[16]) / C[17];
    let v = (f32(j) - 0.5 * C[17]) / C[17];
    let rd = normalize(u * right + v * up + 1.5 * fwd);
    let t_max = C[18];
    let eps = C[19];
    var t = 0.0;
    var hit = -1.0;
    for (var s = 0u; s < u32(C[20]); s = s + 1u) {{
        let d = field(cam + t * rd);
        if (d < eps) {{ hit = t; break; }}
        t = t + max(d, eps);
        if (t > t_max) {{ break; }}
    }}
    out[idx] = hit;
}}
"""

_GUARD = """\
    let lo = vec3<f32>(P[{g}u], P[{g1}u], P[{g2}u]);
    let hi = vec3<f32>(P[{g3}u], P[{g4}u], P[{g5}u]);
    let outside = length(max(max(lo - p, p - hi), vec3<f32>(0.0)));
    if (outside > P[{g6}u]) {{ return outside; }}
    return d * P[{g7}u];
"""


class WgslProgram:
    """A tree structure compiled to WGSL pipelines; see :func:`compile`."""

    def __init__(self, node: n.Node):
        if not wgsl_emit.supported(node):
            raise NotImplementedError("a Native part has no WGSL form")
        import wgpu
        self._wgpu = wgpu
        self.device = _get_device()
        self.key = n.structural_key(node)
        self.n_params = len(n.param_values(node))
        self.guarded = any(isinstance(nd, (n.Twist, n.Shear)) for nd in n.walk(node))
        self.sdf_source = wgsl_emit.emit_sdf(node)
        self.eval_source = _EVAL_MAIN.format(sdf=self.sdf_source, wg=_WORKGROUP)
        g = self.n_params
        guard = (_GUARD.format(g=g, g1=g + 1, g2=g + 2, g3=g + 3, g4=g + 4, g5=g + 5,
                               g6=g + 6, g7=g + 7)
                 if self.guarded else "    return d;\n")
        self.trace_source = _TRACE_MAIN.format(sdf=self.sdf_source, guard=guard, wg=_WORKGROUP)
        self._pipelines: dict[str, object] = {}
        self.params = None
        self.set_params(node)

    # --- parameters -------------------------------------------------------
    def set_params(self, node: n.Node) -> None:
        """Load ``node``'s PARAMs (and, for a warped tree, its step guard)."""
        if n.structural_key(node) != self.key:
            raise ValueError("node has a different structure; use compile()")
        values = list(n.param_values(node))
        if self.guarded:
            g = analysis.guard_values(node)
            lo, hi, margin, inv_l = g if g else ((0.0,) * 3, (0.0,) * 3, 1e30, 1.0)
            values += [*lo, *hi, margin, inv_l]
        data = np.asarray(values, dtype=np.float32)
        usage = self._wgpu.BufferUsage.STORAGE
        self.params = self.device.create_buffer_with_data(data=data, usage=usage)

    # --- kernels ----------------------------------------------------------
    def _pipeline(self, which: str):
        if which not in self._pipelines:
            src = self.eval_source if which == "eval" else self.trace_source
            module = self.device.create_shader_module(code=src)
            self._pipelines[which] = self.device.create_compute_pipeline(
                layout="auto", compute={"module": module, "entry_point": "main"})
        return self._pipelines[which]

    def _run(self, which: str, inp: np.ndarray, n_out: int) -> np.ndarray:
        dev, wgpu = self.device, self._wgpu
        pipe = self._pipeline(which)
        buf_in = dev.create_buffer_with_data(data=inp, usage=wgpu.BufferUsage.STORAGE)
        buf_out = dev.create_buffer(size=4 * n_out,
                                    usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC)
        group = dev.create_bind_group(layout=pipe.get_bind_group_layout(0), entries=[
            {"binding": 0, "resource": {"buffer": self.params}},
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

    def evaluate(self, points) -> np.ndarray:
        """Signed distance at each row of ``points`` (N, 3), unguarded."""
        pts = np.asarray(points, dtype=np.float32)
        padded = np.zeros((len(pts), 4), np.float32)
        padded[:, :3] = pts
        return self._run("eval", padded, len(pts))

    def trace(self, cam, target, res=(80, 50), t_max=16.0, eps=1e-3, max_steps=512) -> np.ndarray:
        """Sphere-trace primary rays (``Tests/test_sdf_ir_render._rays``'s
        camera: 1.5 focal length, y up). Returns hit distance per pixel, -1 on
        a miss, shape ``res`` indexed [i, j]. A warped tree is marched through
        the Taichi renderer's constant step guard."""
        cam = np.asarray(cam, np.float64)
        fwd = np.asarray(target, np.float64) - cam
        fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, [0, 1, 0])
        right /= np.linalg.norm(right)
        up = np.cross(right, fwd)
        cfg = np.zeros(32, np.float32)
        cfg[0:3], cfg[4:7], cfg[8:11], cfg[12:15] = cam, right, up, fwd
        cfg[16:21] = (res[0], res[1], t_max, eps, max_steps)
        return self._run("trace", cfg, res[0] * res[1]).reshape(res)


def compile(node: n.Node) -> WgslProgram:
    """The cached program for ``node``'s structure, loaded with its values."""
    prog = _cache.get(n.structural_key(node))
    if prog is None:
        prog = _cache[n.structural_key(node)] = WgslProgram(node)
    else:
        prog.set_params(node)
    return prog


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

    def _upload(self) -> None:
        L = self.layout
        self.b_params = self._storage(L.params)
        self.b_obj = self._storage(L.obj_table)
        self.b_nodes = self._storage(L.nodes)
        self.b_unb = self._storage(L.unbounded if len(L.unbounded) else np.zeros(1, np.uint32))

    def set_tree(self, i: int, tree: n.Node) -> None:
        """Edit object ``i`` (same structure): rewrites buffers, no recompile."""
        self.layout.set_tree(i, tree)
        self._upload()

    def _pipeline(self, kind: str, ray_aware: bool, lists: bool = False, shadows: bool = False):
        key = (kind, ray_aware, lists, shadows)
        if key not in self._pipelines:
            src = self._ws.emit_scene(self.layout, kind, ray_aware, lists=lists, shadows=shadows)
            module = self.device.create_shader_module(code=src)
            self._pipelines[key] = self.device.create_compute_pipeline(
                layout="auto", compute={"module": module, "entry_point": "main"})
        return self._pipelines[key]

    def _encode(self, kind, cfg, n_out, ray_aware=False, inp=None, repeat=1, extra=(),
                out_size=16, lists=False, out=None, tiles_buf=None, shadows=False):
        """Dispatch ``kind`` and return its output buffer (not read back).
        ``inp`` is a numpy array or a GPU buffer; ``extra`` is more
        (binding, numpy array) pairs; ``out_size`` the bytes per output item."""
        dev, wgpu = self.device, self._wgpu
        pipe = self._pipeline(kind, ray_aware, lists, shadows)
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
            if kind == "shade" and not shadows:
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
        return np.frombuffer(self.device.queue.read_buffer(out), dtype=np.float32).reshape(n_out, 4).copy()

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
              ray_aware=None, repeat=1, leaf_lists=None):
        """Sphere-trace primary rays (same camera as :meth:`WgslProgram.trace`).
        Returns ``(depth, ids, steps)``, each of shape ``res`` indexed [i, j]:
        hit distance (-1 on a miss), hit object (-1 on a miss) and march steps.

        ``t_max`` is the farthest distance marched: set it past the farthest
        object (the default of 16 clips a scene farther than that from the
        camera). ``repeat`` > 1 issues the dispatch that many times in one
        submission and reads back once: for timing the shader without the
        buffer set-up and readback. ``leaf_lists`` (default: the scene's) builds
        per-tile leaf lists first (and the ray-aware culling they imply): each
        ray then marches a short list of the leaves it crosses instead of walking
        the BVH."""
        cfg = self._camera_cfg(cam, target, res, t_max, eps, max_steps)
        ra = self.ray_aware if ray_aware is None else ray_aware
        lists = self.leaf_lists if leaf_lists is None else leaf_lists
        n = res[0] * res[1]
        tiles = self._build_tiles(cfg, res, repeat) if lists and self.layout.n_nodes else None
        out = self._encode("trace", cfg, n, ray_aware=ra, repeat=repeat,
                           lists=tiles is not None, tiles_buf=tiles)
        r = np.frombuffer(self.device.queue.read_buffer(out), dtype=np.float32).reshape(n, 4).copy()
        return (r[:, 0].reshape(res), r[:, 1].astype(np.int32).reshape(res),
                r[:, 2].astype(np.int32).reshape(res))

    def _build_tiles(self, cfg, res, repeat=1):
        """Run the tile kernel for this camera; returns the list buffer.
        ``cfg`` gets the tile grid size written into it."""
        ts = self._ws.TILE_SIZE
        nx, ny = -(-res[0] // ts), -(-res[1] // ts)
        cfg[25], cfg[26] = nx, ny
        size = 4 * nx * ny * (1 + self._ws.TILE_CAP)
        buf = self.device.create_buffer(
            size=size, usage=self._wgpu.BufferUsage.STORAGE | self._wgpu.BufferUsage.COPY_SRC)
        self._encode("tiles", cfg, nx * ny, out=buf, repeat=repeat)
        return buf

    def render(self, cam, target, materials, lights, env=None, res=(160, 100), t_max=64.0,
               eps=1e-3, max_steps=512, ray_aware=None, repeat=1, leaf_lists=None,
               shadows=False):
        """Trace and shade: an (w, h, 3) float image in [0, 1], indexed [i, j]
        like :meth:`trace`. Opaque surfaces only, lit as the Taichi
        renderer's motion-preview tier lights them: per-light Lambert (or
        Cook-Torrance for metals), unshadowed, plus the 0.15-weighted ambient
        term, then ACES and gamma 2.2. ``materials`` is one
        ``wgsl_scene.Material`` per object, ``lights`` a list of
        ``wgsl_scene.Light``, ``env`` a ``wgsl_scene.Environment``. ``repeat`` > 1
        issues both passes that many times before reading back, for timing.
        ``shadows`` casts a hard shadow ray from each hit to each light
        through the BVH (``wgsl_scene.SHADOW_STEPS`` steps)."""
        ws = self._ws
        if len(materials) != len(self.layout.trees):
            raise ValueError("one material per object")
        env = env or ws.Environment()
        cfg = self._camera_cfg(cam, target, res, t_max, eps, max_steps)
        ra = self.ray_aware if ray_aware is None else ray_aware
        n = res[0] * res[1]
        lists = self.leaf_lists if leaf_lists is None else leaf_lists
        tiles = self._build_tiles(cfg, res, repeat) if lists and self.layout.n_nodes else None
        hit = self._encode("trace", cfg, n, ray_aware=ra, repeat=repeat,
                           lists=tiles is not None, tiles_buf=tiles)
        mat = np.zeros((2 * len(materials), 4), np.float32)
        for k, m in enumerate(materials):
            mat[2 * k, :3], mat[2 * k, 3] = m.color, m.metallic
            mat[2 * k + 1, :3] = np.asarray(m.radiance) * m.emissivity * 10.0 if m.emissivity > 0.001 else 0.0
            mat[2 * k + 1, 3] = m.roughness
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
        cfg[27] = len(mat)
        out = self._encode("shade", cfg, n, inp=hit, extra=[(7, np.concatenate([mat, e]))],
                           repeat=repeat, shadows=shadows)
        img = np.frombuffer(self.device.queue.read_buffer(out), dtype=np.float32).reshape(n, 4)
        return img[:, :3].reshape(res[0], res[1], 3).copy()
