"""A density field splatted from a point cloud (Gaussian RBF), on NumPy.

``PointCloudField`` holds ``res`` samples at the cell centres of its box. Each
point adds ``exp(-d^2 / (2 sigma^2))`` to the samples within 3 sigma of it whose
cell is next to (or is) the point's own cell (a 3x3x3 block; a point outside
the box counts as in the edge cell nearest it). The field-driven lattices and
the WGSL renderer read ``field`` (``ir.scene_field``); ``sample`` interpolates it.

Two backends splat, with the same answer to float32 rounding:

* **WGSL** (:meth:`PointCloudField.splat_gpu`): one GPU thread per point adds
  its weights to the cells with integer atomics (each weight as an exact
  fixed-point number, carried into a second word), so the sum does not depend
  on the order the threads run in. The tests a float32 GPU cannot decide the
  way float64 NumPy does -- a point within rounding of a cell boundary, a
  cell within rounding of the 3-sigma cutoff -- are handed back and done in
  NumPy, so every point lands in the cells NumPy puts it in.
* **NumPy** (:meth:`PointCloudField.splat_numpy`): every (point, cell) pair
  at once, summed with ``bincount``.

``BACKEND`` picks one: ``"auto"`` (the GPU when ``wgpu`` finds an adapter
and there are at least ``_GPU_MIN_POINTS`` points, NumPy otherwise or if the
GPU fails), ``"wgsl"`` or ``"numpy"``.
"""
import numpy as np

BACKEND = "auto"

_CHUNK = 200_000        # points per NumPy splat pass
_GPU_CHUNK = 1 << 21    # points per GPU dispatch (32768 workgroups of 64)
_FIX = float(1 << 30)   # GPU weights are integers in units of 2**-30
_GPU_MIN_POINTS = 20_000   # under "auto", fewer points splat on NumPy (faster than a dispatch)
_GPU_BINDING_LIMIT = None   # bytes per accumulator binding (None: the device's limit; tests lower it)


def _points_array(points, count=None) -> np.ndarray:
    """``points`` (an (N, 3) array, or anything with ``to_numpy()``) as a float
    array (float32 stays float32, anything else becomes float64), the first
    ``count`` rows."""
    arr = points.to_numpy() if hasattr(points, "to_numpy") and not isinstance(points, np.ndarray) else points
    arr = np.asarray(arr)
    if arr.dtype != np.float32:
        arr = arr.astype(np.float64)
    arr = arr.reshape(-1, 3)
    if count is not None:
        arr = arr[:max(0, int(count))]
    return arr


class PointCloudField:
    """A Gaussian density of a point cloud on a ``res`` grid over
    ``bounds_min..bounds_max``. ``field`` is a float32 NumPy array of shape
    ``res``, rewritten in place by :meth:`update_field`. ``max_points`` is
    accepted for compatibility and not needed."""

    def __init__(self, res=(64, 64, 64), bounds_min=(-50, -50, -50), bounds_max=(50, 50, 50), sigma=5.0,
                 max_points=1000000):
        self.res = tuple(int(r) for r in res)
        self.bounds_min = np.asarray(bounds_min, np.float64).reshape(3)
        self.bounds_max = np.asarray(bounds_max, np.float64).reshape(3)
        self.sigma = float(sigma)
        self.max_points = int(max_points)
        self.field = np.zeros(self.res, np.float32)
        self.grid_size = (self.bounds_max - self.bounds_min) / np.asarray(self.res, np.float64)
        self.version = 0   # bumped when update_field rewrites the samples (the WGSL renderer re-reads them)

    def voxel_to_world(self, index):
        """The world position of the centre of cell ``index`` ((3,) or (N, 3) integers)."""
        return self.bounds_min + (np.asarray(index, np.float64) + 0.5) * self.grid_size

    def update_field(self, points, count=None):
        """Rewrite ``field`` from the first ``count`` rows of ``points`` (an (N, 3)
        array or anything with ``to_numpy()``; all of them when ``count`` is None)."""
        self.field[...] = self.splat(_points_array(points, count))
        self.version += 1

    def splat(self, pts: np.ndarray) -> np.ndarray:
        """The density of the points ``pts`` (M, 3) on this grid, float32 ``res``:
        :meth:`splat_gpu` when ``BACKEND`` allows and there is a GPU, else
        :meth:`splat_numpy`."""
        if len(pts) and (BACKEND == "wgsl" or len(pts) >= _GPU_MIN_POINTS) and _use_gpu():
            try:
                return self.splat_gpu(pts)
            except Exception:
                if BACKEND == "wgsl":
                    raise
        return self.splat_numpy(pts)

    def splat_numpy(self, pts: np.ndarray) -> np.ndarray:
        """:meth:`splat` on NumPy (float64 sums)."""
        pts = np.asarray(pts, np.float64).reshape(-1, 3)
        res = np.asarray(self.res)
        n_cells = int(np.prod(res))
        out = np.zeros(n_cells, np.float64)
        if len(pts) == 0:
            return out.reshape(self.res).astype(np.float32)
        for at in range(0, len(pts), _CHUNK):     # bounds the temporaries (27 rows per point)
            out += self._splat_chunk(pts[at:at + _CHUNK], res, n_cells)
        return out.reshape(self.res).astype(np.float32)

    def _splat_chunk(self, pts, res, n_cells):
        inv2s2 = 1.0 / (2.0 * self.sigma * self.sigma)
        cut = 9.0 * self.sigma * self.sigma
        gs, lo = self.grid_size, self.bounds_min
        cell = np.clip(np.floor((pts - lo) / gs).astype(np.int64), 0, res - 1)
        # Per axis and offset -1, 0, 1: the neighbour cell index, whether it is in the
        # grid, the squared distance to its centre and that axis's Gaussian factor
        # (the weight is separable; only the 3-sigma cutoff needs the sum).
        idx, ok, d2, g = [], [], [], []
        for ax in range(3):
            j = cell[:, ax, None] + np.arange(-1, 2)                         # (M, 3)
            dd = (lo[ax] + (j + 0.5) * gs[ax] - pts[:, ax, None]) ** 2
            idx.append(j)
            ok.append((j >= 0) & (j < res[ax]))
            d2.append(dd)
            g.append(np.exp(-dd * inv2s2))
        sx, sy, sz = int(res[1] * res[2]), int(res[2]), 1   # C order: field[i, j, k]
        flat, weight = [], []
        for a in range(3):
            for b in range(3):
                dxy = d2[0][:, a] + d2[1][:, b]
                gxy = g[0][:, a] * g[1][:, b]
                okxy = ok[0][:, a] & ok[1][:, b]
                fxy = idx[0][:, a] * sx + idx[1][:, b] * sy
                for c in range(3):
                    m = okxy & ok[2][:, c] & (dxy + d2[2][:, c] < cut)
                    flat.append((fxy + idx[2][:, c] * sz)[m])
                    weight.append((gxy * g[2][:, c])[m])
        return np.bincount(np.concatenate(flat), np.concatenate(weight), minlength=n_cells)

    def splat_gpu(self, pts: np.ndarray) -> np.ndarray:
        """:meth:`splat` on the GPU (see the module notes). Raises if there is
        no GPU (``wgsl_run.available``)."""
        import wgpu
        from .ir import wgsl_run

        dev = wgsl_run._get_device()
        pts = np.asarray(pts).reshape(-1, 3)
        p32 = np.ascontiguousarray(pts, np.float32)
        npts = len(p32)
        # Float64 points ride as float32 pairs (hi + lo), so the distances keep
        # their bits; float32 points are exact as they are.
        p_lo = None if pts.dtype == np.float32 else np.ascontiguousarray(pts - p32, np.float32)
        rx, ry, rz = self.res
        if npts == 0:
            return np.zeros(self.res, np.float32)
        sigma = self.sigma
        inv2s2 = 1.0 / (2.0 * sigma * sigma)
        cut = 9.0 * sigma * sigma
        pipe = _gpu_pipeline(dev)
        usage = wgpu.BufferUsage.STORAGE
        # Cell-centre coordinates NumPy uses (lo + (j + 0.5) * gs, j = -1..res),
        # per axis, as float32 pairs (hi, lo).
        ctr = np.concatenate([self.bounds_min[ax] + (np.arange(-1, r + 1) + 0.5) * self.grid_size[ax]
                              for ax, r in enumerate(self.res)])
        tab = np.empty((len(ctr), 2), np.float32)
        tab[:, 0] = ctr
        tab[:, 1] = ctr - tab[:, 0]
        buf_tab = dev.create_buffer_with_data(data=tab, usage=usage)
        buf_nolo = dev.create_buffer(size=16, usage=usage)

        limit = min(int(dev.limits.get("max-storage-buffer-binding-size", 1 << 27)),
                    int(dev.limits.get("max-buffer-size", 1 << 28)))
        if _GPU_BINDING_LIMIT is not None:
            limit = min(limit, int(_GPU_BINDING_LIMIT))
        plane = ry * rz * 8                       # two u32 words per cell
        if plane > limit:
            raise MemoryError("a grid plane does not fit one storage binding")
        nx_max = max(1, min(rx, limit // plane))
        acc = np.empty((rx, ry * rz, 2), np.uint32)
        codes = []                                # handed-back codes, per slab
        cap = max(4096, npts // 16)

        if npts >= 1 << 27:
            raise ValueError("too many points for one GPU splat")   # codes are 32 * index + 5 bits
        bufs = []                                 # per dispatch: points, low parts, count, first index
        for a0 in range(0, npts, _GPU_CHUNK):
            m = min(_GPU_CHUNK, npts - a0)
            bufs.append((dev.create_buffer_with_data(data=p32[a0:a0 + m], usage=usage),
                         buf_nolo if p_lo is None else dev.create_buffer_with_data(data=p_lo[a0:a0 + m],
                                                                                   usage=usage), m, a0))

        def run(cap):
            """Every slab of the grid, one submit and one read-back each. Returns 0, or
            the number of hand-backs when there was no room for them all."""
            for x0 in range(0, rx, nx_max):
                nx = min(nx_max, rx - x0)
                acc_size, dfr_size = nx * plane, 4 * (cap + 1)
                buf_acc = dev.create_buffer(size=acc_size, usage=usage | wgpu.BufferUsage.COPY_SRC)
                buf_dfr = dev.create_buffer(size=dfr_size, usage=usage | wgpu.BufferUsage.COPY_SRC)
                enc = dev.create_command_encoder()
                for buf_pts, buf_lo, m, a0 in bufs:
                    cfg = np.zeros(20, np.float32)
                    cfg[0:3], cfg[3] = self.bounds_min, cut
                    cfg[4:7], cfg[7] = self.grid_size, inv2s2
                    cfg.view(np.uint32)[8:20] = (rx, ry, rz, m, x0, nx, cap, 1 if x0 == 0 else 0,
                                                 p_lo is not None, rx + 2, rx + ry + 4, a0)
                    buf_cfg = dev.create_buffer_with_data(data=cfg, usage=wgpu.BufferUsage.UNIFORM)
                    group = dev.create_bind_group(layout=pipe.get_bind_group_layout(0), entries=[
                        {"binding": i, "resource": {"buffer": b}}
                        for i, b in enumerate((buf_cfg, buf_pts, buf_acc, buf_dfr, buf_tab, buf_lo))])
                    cp = enc.begin_compute_pass()
                    cp.set_pipeline(pipe)
                    cp.set_bind_group(0, group)
                    cp.dispatch_workgroups((m + 63) // 64)
                    cp.end()
                staging = dev.create_buffer(size=acc_size + dfr_size,
                                            usage=wgpu.BufferUsage.MAP_READ | wgpu.BufferUsage.COPY_DST)
                enc.copy_buffer_to_buffer(buf_acc, 0, staging, 0, acc_size)
                enc.copy_buffer_to_buffer(buf_dfr, 0, staging, acc_size, dfr_size)
                dev.queue.submit([enc.finish()])
                staging.map_sync(wgpu.MapMode.READ)
                data = np.frombuffer(staging.read_mapped(), np.uint32).copy()
                staging.unmap()
                d = data[acc_size // 4:]
                if d[0] > cap:
                    return int(d[0])
                if d[0]:
                    codes.append(d[1:1 + d[0]])
                acc[x0:x0 + nx] = data[:acc_size // 4].reshape(nx, -1, 2)
            return 0

        need = run(cap)
        if need:                                  # rare: once more with room for every one
            codes.clear()
            run(need)
        n_back = sum(len(c) for c in codes)
        n_whole = sum(int(np.count_nonzero((c & 31) == 31)) for c in codes)
        self._gpu_stats = {"whole": n_whole, "pairs": n_back - n_whole, "retried": bool(need)}
        out = acc[..., 1].astype(np.float64) * (float(1 << 32) / _FIX) + acc[..., 0] * (1.0 / _FIX)
        out = out.reshape(-1)
        if codes:
            allc = np.concatenate(codes)
            idx = (allc >> 5).astype(np.int64)
            off = (allc & 31).astype(np.int64)
            p64 = np.asarray(pts, np.float64)
            res = np.asarray(self.res)
            n_cells = int(np.prod(res))
            whole = off == 31
            if whole.any():
                out += self._splat_chunk(p64[idx[whole]], res, n_cells)
            if (~whole).any():
                out += self._splat_pairs(p64[idx[~whole]], off[~whole], res, n_cells)
        return out.reshape(self.res).astype(np.float32)

    def _splat_pairs(self, pts, off, res, n_cells):
        """The NumPy splat's weight from each point of ``pts`` to its neighbour
        ``off`` (``9a + 3b + c`` for offsets ``a - 1, b - 1, c - 1``), the same
        float64 arithmetic in the same order as :meth:`_splat_chunk`."""
        inv2s2 = 1.0 / (2.0 * self.sigma * self.sigma)
        cut = 9.0 * self.sigma * self.sigma
        gs, lo = self.grid_size, self.bounds_min
        cell = np.clip(np.floor((pts - lo) / gs).astype(np.int64), 0, res - 1)
        o = np.stack([off // 9, (off // 3) % 3, off % 3], axis=1) - 1
        j = cell + o
        dd = (lo + (j + 0.5) * gs - pts) ** 2
        g = np.exp(-dd * inv2s2)
        ok = np.all((j >= 0) & (j < res), axis=1) & ((dd[:, 0] + dd[:, 1]) + dd[:, 2] < cut)
        flat = (j[:, 0] * int(res[1] * res[2]) + j[:, 1] * int(res[2]) + j[:, 2])[ok]
        return np.bincount(flat, ((g[:, 0] * g[:, 1]) * g[:, 2])[ok], minlength=n_cells)

    def sample(self, p):
        """The field at ``p`` (one point or an (N, 3) array): smoothstep-trilinear
        between cell centres, zero past the box (``ir.grids.sample_volume``)."""
        from .ir.grids import sample_volume
        pts = np.asarray(p.to_numpy() if hasattr(p, "to_numpy") else p, np.float64)
        v = sample_volume(self.field, self.bounds_min, self.bounds_max, pts.reshape(-1, 3))
        return float(v[0]) if pts.ndim == 1 else v


# ---------------------------------------------------------------------------
# WGSL
# ---------------------------------------------------------------------------

# One thread per point. Every float32 quantity carries a bound on its distance
# from the float64 value NumPy computes (``EPS`` = 4 half-ulps per operand,
# generous). The offsets to the cell centres are float32 pairs, ``(c_hi - p_hi)
# + (c_lo - p_lo)`` (the first difference is exact when the two are within a
# factor of two), so they keep about 2**-23 of their own size whatever the
# coordinates. A test the bound cannot decide is handed back (``dfr``): code
# ``32 i + 31`` for point ``i``'s whole splat (its cell is in doubt, or it is
# not finite), ``32 i + 9a + 3b + c`` for its weight to neighbour (a, b, c).
# Weights are at least exp(-4.5) > 2**-7, so ``w * 2**30`` is an exact integer.
_SPLAT_SRC = """
struct Cfg { lo: vec4<f32>, gs: vec4<f32>, res: vec4<u32>, info: vec4<u32>, tab: vec4<u32> };
@group(0) @binding(0) var<uniform> cfg: Cfg;
@group(0) @binding(1) var<storage, read> P: array<f32>;
@group(0) @binding(2) var<storage, read_write> acc: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> dfr: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read> ctr: array<vec2<f32>>;
@group(0) @binding(5) var<storage, read> PL: array<f32>;

const EPS: f32 = 2.384185791015625e-7;
const EPS2: f32 = 5.684341886080802e-14;

fn hand_back(code: u32) {
    let k = atomicAdd(&dfr[0], 1u);
    if (k < cfg.info.z) { atomicStore(&dfr[k + 1u], code); }
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= cfg.res.w) { return; }
    let first = cfg.info.w == 1u;
    let p = vec3<f32>(P[3u * i], P[3u * i + 1u], P[3u * i + 2u]);
    let lo = cfg.lo.xyz;
    let gs = cfg.gs.xyz;
    let resi = vec3<i32>(cfg.res.xyz);
    let resf = vec3<f32>(cfg.res.xyz);
    if (!all(abs(p) <= vec3<f32>(1e30))) {
        if (first) { hand_back(32u * (cfg.tab.w + i) + 31u); }
        return;
    }
    let q = (p - lo) / gs;
    // floor(q) clamped to the grid: only an interior boundary changes it.
    let eq = EPS * ((abs(p) + abs(lo)) / gs + abs(q) + 1.0);
    let r = round(q);
    let near = (abs(q - r) <= eq) & (r >= vec3<f32>(1.0)) & (r <= resf - 1.0);
    if (any(near) || any(abs(q) > vec3<f32>(1e7))) {
        if (first) { hand_back(32u * (cfg.tab.w + i) + 31u); }
        return;
    }
    let c = vec3<i32>(clamp(floor(q), vec3<f32>(0.0), resf - 1.0));
    var pl = vec3<f32>(0.0);
    if (cfg.tab.x == 1u) { pl = vec3<f32>(PL[3u * i], PL[3u * i + 1u], PL[3u * i + 2u]); }
    var dd: array<vec3<f32>, 3>;
    var ed: array<vec3<f32>, 3>;
    var ok: array<vec3<bool>, 3>;
    for (var o = 0; o < 3; o++) {
        // Table row of neighbour o - 1 per axis (row 0 of an axis is cell -1).
        let cx = ctr[u32(c.x + o)];
        let cy = ctr[cfg.tab.y + u32(c.y + o)];
        let cz = ctr[cfg.tab.z + u32(c.z + o)];
        let j = c + vec3<i32>(o - 1);
        let ch = vec3<f32>(cx.x, cy.x, cz.x);
        let d = (ch - p) + (vec3<f32>(cx.y, cy.y, cz.y) - pl);
        let e = EPS * abs(d) + EPS2 * (abs(ch) + abs(p));
        dd[o] = d * d;
        ed[o] = 2.0 * abs(d) * e + e * e + EPS * d * d;
        ok[o] = (j >= vec3<i32>(0)) & (j < resi);
    }
    let cut = cfg.lo.w;
    let x0 = i32(cfg.info.x);
    let x1 = x0 + i32(cfg.info.y);
    for (var a = 0; a < 3; a++) {
        let ii = c.x + a - 1;
        if (!ok[a].x || ii < x0 || ii >= x1) { continue; }
        for (var b = 0; b < 3; b++) {
            if (!ok[b].y) { continue; }
            for (var k = 0; k < 3; k++) {
                if (!ok[k].z) { continue; }
                let d2 = dd[a].x + dd[b].y + dd[k].z;
                let band = ed[a].x + ed[b].y + ed[k].z + EPS * (d2 + cut);
                if (abs(d2 - cut) <= band) {
                    hand_back(32u * (cfg.tab.w + i) + u32(9 * a + 3 * b + k));
                    continue;
                }
                if (d2 < cut) {
                    let w = u32(round(exp(-d2 * cfg.gs.w) * 1073741824.0));
                    let cell = 2u * u32(((ii - x0) * resi.y + c.y + b - 1) * resi.z + c.z + k - 1);
                    let old = atomicAdd(&acc[cell], w);
                    if (old + w < old) { atomicAdd(&acc[cell + 1u], 1u); }
                }
            }
        }
    }
}
"""

_pipelines: dict = {}


def _gpu_pipeline(dev):
    pipe = _pipelines.get(id(dev))
    if pipe is None:
        module = dev.create_shader_module(code=_SPLAT_SRC)
        pipe = _pipelines[id(dev)] = dev.create_compute_pipeline(
            layout="auto", compute={"module": module, "entry_point": "main"})
    return pipe


def _use_gpu() -> bool:
    """Whether a splat goes to the GPU under ``BACKEND``."""
    if BACKEND == "numpy":
        return False
    if BACKEND == "wgsl":
        return True
    try:
        from .ir import wgsl_run
        return wgsl_run.available()
    except Exception:
        return False
