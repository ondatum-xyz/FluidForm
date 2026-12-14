"""The scene's baked SDF grid, held on the CPU (Docs/plans/baked_grid_wgsl.md).

The grid edits (``grid_ops``) work on NumPy arrays, and the WGSL renderer needs
the grid in a wgpu buffer, so :class:`GridStore` keeps the NumPy array:

* a bake or an edit calls :meth:`GridStore.set`;
* :attr:`GridStore.version` counts them, so a wgpu buffer
  (:meth:`GridStore.buffer`) is re-uploaded only when the grid changed.

The array (64 MB at 256³) is allocated, zero-filled, on first use.

A store may also hold a detail layer (:class:`GridDetail`, :func:`bake_detail`):
bricks of finer samples in the cells the surface passes through, so the renderer
draws the surface at a fraction of the grid's pitch without a finer grid
everywhere. It describes the objects as baked, so any :meth:`GridStore.set`
(a rebake or an edit) drops it.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

#: A cell keeps its brick where the cell's own interpolant is further than this many
#: fine pitches from a fine sample (a normal tapped across a brick's edge is then
#: within about this many radians of the brick's).
DETAIL_TOL = 0.05
#: ... and where a fine sample is within this many fine-voxel diagonals of the surface
#: (its value over the field's slope there, for fields that understate distance).
DETAIL_NEAR = 1.0
# With more candidate cells than the memory limit holds, this many are sampled first; the bake is given up
# when they say the layer would pass the limit by this margin (an estimate, so not at the limit itself).
DETAIL_PROBE = 4096
DETAIL_PROBE_MARGIN = 1.25
#: The least slope a field is credited with when its values are turned into distances.
DETAIL_SLOPE = 0.25
#: The most memory a detail layer's bricks may take by default (``bake_detail``'s ``max_bytes``).
DETAIL_MAX_BYTES = 2 << 30
#: The most bricks a layer can index: the index is float32, exact to 2^24.
DETAIL_MAX_BRICKS = 1 << 24


@dataclass(eq=False)
class GridDetail:
    """Finer samples of the scene's field in some of a grid's cells.

    ``factor`` f: a brick is the (f + 1)^3 vertex samples of one cell at 1/f of
    the grid's pitch, C order, corners included. ``index`` (the grid's cell
    counts, float32) holds each cell's row in ``bricks`` ((K, f + 1, f + 1,
    f + 1) float32), or -1 for a cell without one. The lookup is trilinear
    inside a brick (``wgsl_scene.SCENE_GRID_FN``, ``scene_sampling.grid_values``)."""
    factor: int
    index: np.ndarray
    bricks: np.ndarray

    @property
    def nbytes(self) -> int:
        return self.index.nbytes + self.bricks.nbytes


def bake_detail(grid, gmin, gmax, factor, evaluate, tol=DETAIL_TOL, near=DETAIL_NEAR, chunk=1 << 20,
                max_bytes=DETAIL_MAX_BYTES):
    """A :class:`GridDetail` for ``grid`` (vertex samples over ``gmin..gmax``) from ``evaluate``, the field
    the grid was baked from ((n, 3) points -> distances).

    Only cells whose corners come within a cell diagonal (and ``near`` fine ones) of zero can hold a kept
    sample (the field is taken as 1-Lipschitz), and of those only the ones whose centre, then whose eight
    octants' centres, come within their own half diagonal of it: the rest are never sampled finely. The cells
    are visited block by block, so one call's points are close together and ``evaluate`` can leave out what
    is far from them. A cell keeps its brick if a
    fine sample lies within ``near`` fine diagonals of the surface (the surface, and the cells a normal's taps
    reach from it) and the cell's own trilinear interpolant misses a fine sample by more than
    ``tol`` fine pitches. A sample's distance is its value over the brick's slope there (central differences,
    held to ``DETAIL_SLOPE``..1), so a field scaled down to stay a bound keeps no more bricks than a true
    distance. A field that overstates distance can have a surface cell passed over here; it is then drawn
    from the grid alone.

    Returns None, with a warning, once the bricks would pass ``max_bytes`` (or ``DETAIL_MAX_BRICKS``): the
    layer grows with the surface's area, and a lattice that fills the grid has surface in nearly every
    cell."""
    f = int(factor)
    if f < 2:
        raise ValueError(f"a detail factor of at least 2, got {factor}")
    grid = np.asarray(grid, np.float32)
    gmin, gmax = np.asarray(gmin, np.float64), np.asarray(gmax, np.float64)
    nc = np.array(grid.shape) - 1
    h = (gmax - gmin) / nc
    diag = float(np.linalg.norm(h))
    corner = [grid[i:nc[0] + i, j:nc[1] + j, k:nc[2] + k] for i in (0, 1) for j in (0, 1) for k in (0, 1)]
    lo_c, hi_c = corner[0].copy(), corner[0].copy()
    for c in corner[1:]:
        np.minimum(lo_c, c, out=lo_c)
        np.maximum(hi_c, c, out=hi_c)
    reach = diag * (1.0 + near / f)
    cells = np.argwhere((lo_c <= reach) & (hi_c >= -reach))
    del lo_c, hi_c
    block = cells // 8
    cells = cells[np.lexsort((block[:, 2], block[:, 1], block[:, 0]))]
    for n in (1, 2):                                # a cheap pass at n^3 points a cell
        v = (np.arange(n) + 0.5) / n
        V = np.stack([a.ravel() for a in np.meshgrid(v, v, v, indexing="ij")], 1)
        step = max(1, int(chunk) // len(V))
        ok = np.zeros(len(cells), bool)
        for a in range(0, len(cells), step):
            c = cells[a:a + step]
            sv = np.asarray(evaluate((gmin + (c[:, None, :] + V[None]) * h).reshape(-1, 3)), np.float32)
            ok[a:a + step] = np.abs(sv.reshape(len(c), -1)).min(1) <= diag * (0.5 / n + near / f)
        cells = cells[ok]
    u = np.arange(f + 1) / f
    U = np.stack([a.ravel() for a in np.meshgrid(u, u, u, indexing="ij")], 1)
    S = U                                           # the cell's own lookup is trilinear
    W = np.stack([np.prod(np.where([i, j, k], S, 1.0 - S), 1) for i in (0, 1) for j in (0, 1) for k in (0, 1)],
                 1).astype(np.float32)
    index = np.full(tuple(nc), -1.0, np.float32)
    kept, bricks, count = [], [], 0
    most = min(DETAIL_MAX_BRICKS, int(max_bytes) // (4 * len(U)))
    step = max(1, int(chunk) // len(U))

    def sampled(c):
        """(which of the cells ``c`` keep a brick, their fine samples)."""
        fv = np.asarray(evaluate((gmin + (c[:, None, :] + U[None]) * h).reshape(-1, 3)), np.float32)
        fv = fv.reshape(len(c), -1)
        cube = fv.reshape(len(c), f + 1, f + 1, f + 1)
        slope = np.sqrt(sum(np.gradient(cube, h[ax] / f, axis=ax + 1) ** 2 for ax in range(3))).reshape(len(c), -1)
        dist = np.abs(fv) / np.clip(slope, DETAIL_SLOPE, 1.0)
        cv = np.stack([q[c[:, 0], c[:, 1], c[:, 2]] for q in corner], 1)
        coarse = sum(cv[:, q:q + 1] * W[None, :, q] for q in range(8))
        return (dist.min(1) <= near * diag / f) & (np.abs(fv - coarse).max(1) > tol * h.min() / f), fv

    def too_big(found, estimated=False):
        warnings.warn(f"the grid's detail layer (factor {f}) needs {'about ' if estimated else 'over '}"
                      f"{found if estimated else most} bricks ({(found if estimated else most) * 4 * len(U) / 2 ** 20:.0f} MB"
                      f"{f', the limit is {most * 4 * len(U) / 2 ** 20:.0f} MB' if estimated else ''}) and is left out: "
                      f"the grid is drawn alone. Use a lower factor, or raise the limit "
                      f"(Scene.grid_detail_max_bytes).", stacklevel=3)

    # More candidates than the limit holds: try a sample of them first, so a layer that
    # can't fit (a lattice through every cell) is given up before it is baked, not after.
    if len(cells) > most:
        probe = cells[np.random.default_rng(0).choice(len(cells), min(len(cells), DETAIL_PROBE), replace=False)]
        share = float(np.concatenate([sampled(probe[a:a + step])[0] for a in range(0, len(probe), step)]).mean())
        if share * len(cells) > DETAIL_PROBE_MARGIN * most:
            too_big(int(share * len(cells)), estimated=True)
            return None
    for start in range(0, len(cells), step):
        c = cells[start:start + step]
        keep, fv = sampled(c)
        kept.append(c[keep])
        bricks.append(fv[keep])
        count += int(keep.sum())
        if count > most:
            too_big(count)
            return None
    kept = np.concatenate(kept) if kept else np.zeros((0, 3), np.int64)
    index[kept[:, 0], kept[:, 1], kept[:, 2]] = np.arange(len(kept), dtype=np.float32)
    data = np.concatenate(bricks) if bricks else np.zeros((0, len(U)), np.float32)
    return GridDetail(f, index, np.ascontiguousarray(data.reshape(len(kept), f + 1, f + 1, f + 1)))


class GridStore:
    def __init__(self, shape):
        self.shape = tuple(int(n) for n in shape)
        self.version = 0
        self._array = None          # allocated on first read or set
        self.detail = None          # a GridDetail of the array as baked, or None
        self._gpu = None            # (device, buffer, version uploaded)
        self._sample_pipe = None

    @property
    def array(self) -> np.ndarray:
        """The grid as a C-order float32 array (zeros before the first bake). Treat
        it as read-only: change the grid with :meth:`set`."""
        if self._array is None:
            self._array = np.zeros(self.shape, np.float32)
        return self._array

    def set(self, values) -> None:
        """Replace the grid (a bake or an edit). Drops the detail layer, which
        described the grid it replaces."""
        arr = np.ascontiguousarray(values, dtype=np.float32)
        if arr.shape != self.shape:
            raise ValueError(f"grid of shape {arr.shape}, expected {self.shape}")
        self._array = arr
        self.detail = None
        self.version += 1

    def set_detail(self, detail) -> None:
        """Attach a :class:`GridDetail` to the grid as it is (None removes it)."""
        if detail is not None and tuple(detail.index.shape) != tuple(n - 1 for n in self.shape):
            raise ValueError(f"detail index of shape {detail.index.shape} for a grid of shape {self.shape}")
        self.detail = detail
        self.version += 1

    @property
    def factor(self) -> int:
        """The detail layer's factor; 1 without one."""
        return 1 if self.detail is None else int(self.detail.factor)

    def packed(self) -> np.ndarray:
        """What the GRID buffer holds: the samples, then with a detail layer its index and its bricks."""
        if self.detail is None:
            return self.array
        return np.concatenate([self.array.ravel(), self.detail.index.ravel(), self.detail.bricks.ravel()])

    def buffer(self, device=None):
        """The grid in a wgpu storage buffer on ``device`` (default: the
        ``wgsl_run`` device), uploaded again only after a change."""
        import wgpu
        if device is None:
            from .ir import wgsl_run
            device = wgsl_run._get_device()
        size = self.array.nbytes + (0 if self.detail is None else self.detail.nbytes)
        if self._gpu is None or self._gpu[0] is not device or self._gpu[1].size != size:
            buf = device.create_buffer(size=size, usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST)
            self._gpu = (device, buf, None)
        dev, buf, uploaded = self._gpu
        if uploaded != self.version:
            dev.queue.write_buffer(buf, 0, self.packed())
            self._gpu = (dev, buf, self.version)
        return buf

    def sample_wgsl(self, points, gmin, gmax, gsize=None) -> np.ndarray:
        """The baked grid's lookup (``scene_sampling.grid_values``) at each row of ``points``, evaluated by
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
        u[12:16] = np.array([*self.shape, self.factor], np.int32).view(np.float32)
        points = np.asarray(points, np.float32).reshape(-1, 3)
        if len(points) > _SAMPLE_CHUNK:        # one dispatch takes 65,535 groups of 64 points
            return np.concatenate([self.sample_wgsl(points[a:a + _SAMPLE_CHUNK], gmin, gmax, gsize)
                                   for a in range(0, len(points), _SAMPLE_CHUNK)])
        if len(points) == 0:
            return np.zeros(0, np.float32)
        pts = np.zeros((len(points), 4), np.float32)
        pts[:, :3] = points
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
    ``wgsl_scene.SceneGrid`` (box, ``grid_size``, and the objects marched beside it),
    to pass with ``scene.grid_store`` to ``wgsl_run.WgslScene``. None while the
    scene's grid cache is off."""
    from .ir.wgsl_scene import SceneGrid
    if not scene.use_sdf_cache:
        return None
    f = lambda v: tuple(float(x) for x in v)
    beside = scene.analytic_objects()
    return SceneGrid(f(scene.grid_bounds_min), f(scene.grid_bounds_max),
                     f(scene.grid_size), tuple(scene.grid_res),
                     bool(beside), scene.grid_store.factor, beside or None)


# Points per sample_wgsl dispatch: under the 65,535 workgroups one dimension of a dispatch takes.
_SAMPLE_CHUNK = 4_000_000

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
    OUT[i] = sample_scene_grid(PTS[i].xyz, U.gmin.xyz, U.gmax.xyz, U.gsize.xyz, U.res.xyz, U.res.w);
}
"""
