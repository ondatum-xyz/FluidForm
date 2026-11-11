"""The scene's baked SDF grid, held on the CPU (Docs/plans/baked_grid_wgsl.md).

``Scene.sdf_grid`` is a Taichi field that the Taichi render kernels read. The
grid edits (``grid_ops``) work on NumPy arrays, and the WGSL renderer needs the
grid in a wgpu buffer, so :class:`GridStore` keeps the NumPy array as the copy
everyone but the Taichi kernels reads:

* a bake (a Taichi kernel writing the field) calls :meth:`GridStore.baked`;
  the array is read back from the field only when someone asks for it;
* an edit calls :meth:`GridStore.set`, which writes through to the field;
* :attr:`GridStore.version` counts both, so a wgpu buffer
  (:meth:`GridStore.buffer`) is re-uploaded only when the grid changed.
"""
from __future__ import annotations

import numpy as np


class GridStore:
    def __init__(self, field):
        self.field = field
        self.shape = tuple(field.shape)
        self.version = 0
        self._array = None          # None: the field is newer (a bake)
        self._gpu = None            # (device, buffer, version uploaded)
        self._sample_pipe = None

    def baked(self) -> None:
        """The Taichi field was just written (a bake): drop the CPU copy."""
        self._array = None
        self.version += 1

    @property
    def array(self) -> np.ndarray:
        """The grid as a C-order float32 array. Treat it as read-only:
        change the grid with :meth:`set`."""
        if self._array is None:
            self._array = np.ascontiguousarray(self.field.to_numpy(), dtype=np.float32)
        return self._array

    def set(self, values) -> None:
        """Replace the grid (an edit); the Taichi field follows."""
        arr = np.ascontiguousarray(values, dtype=np.float32)
        if arr.shape != self.shape:
            raise ValueError(f"grid of shape {arr.shape}, expected {self.shape}")
        self.field.from_numpy(arr)
        self._array = arr
        self.version += 1

    def buffer(self, device=None):
        """The grid in a wgpu storage buffer on ``device`` (default: the
        ``wgsl_run`` device), uploaded again only after a change."""
        import wgpu
        if device is None:
            from .ir import wgsl_run
            device = wgsl_run._get_device()
        if self._gpu is None or self._gpu[0] is not device:
            buf = device.create_buffer(size=self.array.nbytes,
                                       usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST)
            self._gpu = (device, buf, None)
        dev, buf, uploaded = self._gpu
        if uploaded != self.version:
            dev.queue.write_buffer(buf, 0, self.array)
            self._gpu = (dev, buf, self.version)
        return buf

    def sample_wgsl(self, points, gmin, gmax, gsize=None) -> np.ndarray:
        """``Scene.sample_sdf_grid`` at each row of ``points``, evaluated by
        the WGSL renderer's sampler (``wgsl_scene.SCENE_GRID_FN``) on the GPU.
        ``gsize`` defaults to ``gmax - gmin`` in float32."""
        import wgpu
        from .ir import wgsl_run
        from .ir.wgsl_scene import SCENE_GRID_FN
        dev = wgsl_run._get_device()
        gmin = np.asarray(gmin, np.float32)
        gmax = np.asarray(gmax, np.float32)
        gsize = (gmax - gmin) if gsize is None else np.asarray(gsize, np.float32)
        u = np.zeros(16, np.float32)
        u[0:3], u[4:7], u[8:11] = gmin, gmax, gsize
        u[12:15] = np.array(self.shape, np.int32).view(np.float32)
        pts = np.zeros((len(points), 4), np.float32)
        pts[:, :3] = np.asarray(points, np.float32)
        if self._sample_pipe is None:
            code = _SAMPLE_MAIN.replace("{grid_fn}", SCENE_GRID_FN)
            self._sample_pipe = dev.create_compute_pipeline(
                layout="auto", compute={"module": dev.create_shader_module(code=code), "entry_point": "main"})
        pipe = self._sample_pipe
        S = wgpu.BufferUsage.STORAGE
        b_u = dev.create_buffer_with_data(data=u, usage=wgpu.BufferUsage.UNIFORM)
        b_p = dev.create_buffer_with_data(data=pts, usage=S)
        b_o = dev.create_buffer(size=4 * len(pts), usage=S | wgpu.BufferUsage.COPY_SRC)
        group = dev.create_bind_group(layout=pipe.get_bind_group_layout(0), entries=[
            {"binding": i, "resource": {"buffer": b}} for i, b in
            enumerate((b_u, self.buffer(dev), b_p, b_o))])
        enc = dev.create_command_encoder()
        cp = enc.begin_compute_pass()
        cp.set_pipeline(pipe)
        cp.set_bind_group(0, group)
        cp.dispatch_workgroups((len(pts) + 63) // 64)
        cp.end()
        dev.queue.submit([enc.finish()])
        return np.frombuffer(dev.queue.read_buffer(b_o), np.float32).copy()


def scene_grid(scene):
    """``scene``'s baked grid as the WGSL scene draws it: a
    ``wgsl_scene.SceneGrid`` (box, Taichi's ``grid_size``, and
    ``has_analytic_layer``), to pass with ``scene.grid_store`` to
    ``wgsl_run.WgslScene``. None while the scene's grid cache is off."""
    from .ir.wgsl_scene import SceneGrid
    if not scene.use_sdf_cache[None]:
        return None
    f = lambda v: tuple(float(x) for x in v.to_numpy())
    return SceneGrid(f(scene.grid_bounds_min[None]), f(scene.grid_bounds_max[None]),
                     f(scene.grid_size[None]), tuple(scene.grid_res),
                     bool(scene.has_analytic_layer[None]))


_SAMPLE_MAIN = """
struct Box { gmin: vec4<f32>, gmax: vec4<f32>, gsize: vec4<f32>, res: vec4<i32> };
@group(0) @binding(0) var<uniform> U: Box;
@group(0) @binding(1) var<storage, read> GRID: array<f32>;
@group(0) @binding(2) var<storage, read> PTS: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> OUT: array<f32>;
{grid_fn}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= arrayLength(&OUT)) { return; }
    OUT[i] = sample_scene_grid(PTS[i].xyz, U.gmin.xyz, U.gmax.xyz, U.gsize.xyz, U.res.xyz);
}
"""
