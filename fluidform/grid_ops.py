"""Voxel-grid edit operations without Taichi (stage 2 of Docs/plans/taichi_removal.md).

The Scene's baked SDF grid (offset, shell, smoothen, fillet, the booleans and
the spatial filters) used to be edited by Taichi kernels. These work on the
grid as a NumPy array: simple operations on NumPy/SciPy, re-distancing (jump
flooding) on the GPU through wgpu with an exact-nearest-seed NumPy fallback.

Conventions are the Scene's: an (n, n, n) float32 array over the box
``gmin..gmax`` with node sampling (index i is at ``gmin + i / (n - 1) * size``),
and a neighbour fetched past the grid's edge reads as `OUTSIDE`.
"""
import logging
import math

import numpy as np

from . import scene_sampling

_log = logging.getLogger("fluidform")

OUTSIDE = np.float32(100.0)   # Scene._safe_grid_fetch's value past the grid


def offset(g, amount):
    """Shift the isosurface by ``amount``: positive grows, negative shrinks."""
    return (g - np.float32(amount)).astype(np.float32)


def shell(g, thickness):
    """Hollow to a wall of ``thickness``, centred on the surface."""
    return (np.abs(g) - np.float32(thickness * 0.5)).astype(np.float32)


def edge_inside_count(g):
    """Inside (negative) voxels on the grid's six faces (edges count twice)."""
    faces = (g[0], g[-1], g[:, 0], g[:, -1], g[:, :, 0], g[:, :, -1])
    return int(sum(int((f < 0.0).sum()) for f in faces))


# ── Spatial filters ──────────────────────────────────────────────────────────

def gaussian(g, sigma):
    """Separable Gaussian blur; ``sigma`` and the radius are in voxels."""
    import scipy.ndimage as ndi
    r = int(max(1, round(3.0 * sigma)))
    w = np.array([math.exp(-0.5 * (x / sigma) ** 2) for x in range(-r, r + 1)])
    w = (w / w.sum()).astype(np.float32)
    out = g.astype(np.float32)
    for axis in range(3):
        out = ndi.convolve1d(out, w, axis=axis, mode="constant", cval=float(OUTSIDE))
    return out.astype(np.float32)


def mean(g, radius):
    """Box average over a (2r + 1)^3 window."""
    import scipy.ndimage as ndi
    return ndi.uniform_filter(g.astype(np.float32), size=2 * int(radius) + 1,
                              mode="constant", cval=float(OUTSIDE)).astype(np.float32)


def median(g, radius):
    """Median over a (2r + 1)^3 window."""
    import scipy.ndimage as ndi
    return ndi.median_filter(g.astype(np.float32), size=2 * int(radius) + 1,
                             mode="constant", cval=float(OUTSIDE)).astype(np.float32)


# ── Booleans and resampling (by world position) ──────────────────────────────

_SLAB = 8   # voxel layers per lookup batch (keeps the temporaries small)


def _voxel_points(n, gmin, gmax, lo, hi):
    """World positions of the grid nodes along x layers lo..hi-1, shape (m, 3)."""
    gmin, gmax = np.asarray(gmin, np.float64), np.asarray(gmax, np.float64)
    ijk = np.stack(np.meshgrid(np.arange(lo, hi), np.arange(n[1]), np.arange(n[2]), indexing="ij"), -1)
    return gmin + ijk.reshape(-1, 3) / (np.array(n, np.float64) - 1.0) * (gmax - gmin)


def sample_into(src, src_min, src_max, n, dst_min, dst_max):
    """``src`` (a baked grid over src_min..src_max) sampled at the nodes of an
    ``n``-sized grid over dst_min..dst_max, with the renderer's grid lookup."""
    out = np.empty(n, np.float32)
    for lo in range(0, n[0], _SLAB):
        hi = min(lo + _SLAB, n[0])
        pts = _voxel_points(n, dst_min, dst_max, lo, hi)
        out[lo:hi] = scene_sampling.grid_values(src, src_min, src_max, pts).reshape(hi - lo, n[1], n[2])
    return out


UNION, SUBTRACT, INTERSECT = 0, 1, 2


def boolean(g, gmin, gmax, other, other_min, other_max, op):
    """Combine ``other``'s grid into ``g`` voxel by world position. Outside
    other's grid its lookup is the distance to its box (positive), so ``g`` is
    left alone there for every op but intersect, which clears it."""
    d = sample_into(other, other_min, other_max, g.shape, gmin, gmax)
    if op == UNION:
        return np.minimum(g, d)
    if op == SUBTRACT:
        return np.maximum(g, -d)
    return np.maximum(g, d)


def resample(g, old_min, old_max, new_min, new_max):
    """The grid moved to the box ``new_min..new_max``, resampling what it holds."""
    return sample_into(g, old_min, old_max, g.shape, new_min, new_max)


# ── Re-distancing ────────────────────────────────────────────────────────────
# The field becomes the distance to its zero level set. Seeds are the voxels
# next to a sign change, each with its estimated nearest surface point (a step
# back along the gradient, at most a voxel); every voxel then takes the
# distance to the nearest seed's surface point with its own sign.

def _seeds(g, h):
    """(seed mask, each seed's surface point as an offset back from its voxel
    centre, in the mask's C order): the jump flood's seed estimate. The
    offsets are worked out at the seeds only: they are a thin layer of the
    grid, and gradients for every voxel are 48 bytes a voxel (6 GB at 512^3)."""
    seed = np.zeros(g.shape, bool)
    for a in range(3):
        hi = tuple(slice(1, None) if i == a else slice(None) for i in range(3))
        lo = tuple(slice(None, -1) if i == a else slice(None) for i in range(3))
        diff = (g[hi] < 0.0) != (g[lo] < 0.0)
        seed[hi] |= diff
        seed[lo] |= diff
    I = np.nonzero(seed)
    top = [s - 1 for s in g.shape]
    grad = np.empty((len(I[0]), 3))
    for a in range(3):
        up, dn = list(I), list(I)
        up[a] = np.minimum(I[a] + 1, top[a])       # the edge value past the grid, as np.pad(mode="edge")
        dn[a] = np.maximum(I[a] - 1, 0)
        grad[:, a] = (g[tuple(up)] - g[tuple(dn)]) / (2.0 * h[a])
    g2 = (grad * grad).sum(-1)
    gs = g[I]
    step = np.where((g2 > 1e-12)[:, None], gs[:, None] * grad / np.maximum(g2, 1e-12)[:, None], 0.0)
    lim = float(np.linalg.norm(h))
    n = np.linalg.norm(step, axis=-1)
    scale = np.where(n > lim, lim / np.maximum(n, 1e-30), 1.0)
    return seed, (step * scale[:, None]).astype(np.float32)


def _redistance_numpy(g, gmin, gmax):
    """The nearest seed *voxel* (scipy's feature transform) stands in for the
    nearest seed point jump flooding finds: the distance is then to that
    voxel's surface point. They differ only where two seeds are within about a
    voxel of equally near. (A k-d tree over the surface points is exact but 30
    times slower at 256^3.) Peak memory is about 30 bytes a voxel, most of it
    scipy's index arrays."""
    import scipy.ndimage as ndi
    n = np.array(g.shape)
    gmin, gmax = np.asarray(gmin, np.float64), np.asarray(gmax, np.float64)
    h = (gmax - gmin) / (n - 1.0)
    seed, step = _seeds(g, h)
    if not seed.any():
        return g          # no surface in the grid: left as it is
    seed_flat = np.flatnonzero(seed)                  # sorted: row k of `step` is seed_flat[k]
    inds = ndi.distance_transform_edt(~seed, sampling=tuple(h), return_distances=False, return_indices=True)
    del seed
    out = np.empty(g.shape, np.float32)
    for lo in range(0, g.shape[0], _SLAB):
        hi = min(lo + _SLAB, g.shape[0])
        ix, iy, iz = (inds[a][lo:hi] for a in range(3))
        row = np.searchsorted(seed_flat, (ix.astype(np.int64) * g.shape[1] + iy) * g.shape[2] + iz)
        point = gmin + np.stack([ix, iy, iz], -1) / (n - 1.0) * (gmax - gmin) - step[row]
        p = _voxel_points(g.shape, gmin, gmax, lo, hi).reshape(hi - lo, g.shape[1], g.shape[2], 3)
        out[lo:hi] = np.linalg.norm(point - p, axis=-1)
    return np.where(g < 0.0, -out, out).astype(np.float32)


_JFA_WGSL = """
struct Params { res: vec4<u32>, bmin: vec4<f32>, h: vec4<f32>, k: i32, p0: u32, p1: u32, p2: u32 };
@group(0) @binding(0) var<uniform> U: Params;
@group(0) @binding(1) var<storage, read_write> G: array<f32>;
@group(0) @binding(2) var<storage, read_write> SEED_IN: array<i32>;
@group(0) @binding(3) var<storage, read_write> SEED_OUT: array<i32>;
@group(0) @binding(4) var<storage, read_write> PX: array<f32>;
@group(0) @binding(5) var<storage, read_write> PY: array<f32>;
@group(0) @binding(6) var<storage, read_write> PZ: array<f32>;

fn flat(I: vec3<i32>) -> u32 {
    return (u32(I.x) * U.res.y + u32(I.y)) * U.res.z + u32(I.z);
}
fn inside(I: vec3<i32>) -> bool {
    return all(I >= vec3<i32>(0)) && all(I < vec3<i32>(U.res.xyz));
}
fn voxel_pos(I: vec3<i32>) -> vec3<f32> {
    return U.bmin.xyz + vec3<f32>(I) * U.h.xyz;
}
fn clamped(I: vec3<i32>) -> f32 {
    return G[flat(clamp(I, vec3<i32>(0), vec3<i32>(U.res.xyz) - vec3<i32>(1)))];
}
fn seed_point(s: i32) -> vec3<f32> {
    return vec3<f32>(PX[u32(s)], PY[u32(s)], PZ[u32(s)]);
}

@compute @workgroup_size(4, 4, 4)
fn init(@builtin(global_invocation_id) gid: vec3<u32>) {
    let I = vec3<i32>(gid);
    if (!inside(I)) { return; }
    let idx = flat(I);
    let d = G[idx];
    var seed = false;
    var offs = array<vec3<i32>, 6>(vec3(1, 0, 0), vec3(-1, 0, 0), vec3(0, 1, 0), vec3(0, -1, 0), vec3(0, 0, 1), vec3(0, 0, -1));
    for (var n = 0; n < 6; n++) {
        let J = I + offs[n];
        if (inside(J) && ((G[flat(J)] < 0.0) != (d < 0.0))) { seed = true; }
    }
    SEED_OUT[idx] = -1;
    if (seed) {
        // Nearest surface point: step back along the gradient, no further than a voxel.
        let g = vec3<f32>((clamped(I + vec3(1, 0, 0)) - clamped(I - vec3(1, 0, 0))) / (2.0 * U.h.x),
                          (clamped(I + vec3(0, 1, 0)) - clamped(I - vec3(0, 1, 0))) / (2.0 * U.h.y),
                          (clamped(I + vec3(0, 0, 1)) - clamped(I - vec3(0, 0, 1))) / (2.0 * U.h.z));
        let g2 = dot(g, g);
        var step = vec3<f32>(0.0);
        if (g2 > 1e-12) { step = d * g / g2; }
        let lim = length(U.h.xyz);
        let nl = length(step);
        if (nl > lim) { step = step * (lim / nl); }
        let p = voxel_pos(I) - step;
        PX[idx] = p.x; PY[idx] = p.y; PZ[idx] = p.z;
        SEED_OUT[idx] = i32(idx);
    }
}

@compute @workgroup_size(4, 4, 4)
fn pass_k(@builtin(global_invocation_id) gid: vec3<u32>) {
    let I = vec3<i32>(gid);
    if (!inside(I)) { return; }
    let idx = flat(I);
    let p = voxel_pos(I);
    var best = SEED_IN[idx];
    var best_d = 3.0e38;
    if (best != -1) { let q = seed_point(best) - p; best_d = dot(q, q); }
    for (var dx = -1; dx <= 1; dx++) {
        for (var dy = -1; dy <= 1; dy++) {
            for (var dz = -1; dz <= 1; dz++) {
                if (dx == 0 && dy == 0 && dz == 0) { continue; }
                let J = I + U.k * vec3<i32>(dx, dy, dz);
                if (!inside(J)) { continue; }
                let s = SEED_IN[flat(J)];
                if (s != -1 && s != best) {
                    let q = seed_point(s) - p;
                    let dd = dot(q, q);
                    if (dd < best_d) { best_d = dd; best = s; }
                }
            }
        }
    }
    SEED_OUT[idx] = best;
}

@compute @workgroup_size(4, 4, 4)
fn resolve(@builtin(global_invocation_id) gid: vec3<u32>) {
    let I = vec3<i32>(gid);
    if (!inside(I)) { return; }
    let idx = flat(I);
    let s = SEED_IN[idx];
    if (s != -1) {
        let dist = length(seed_point(s) - voxel_pos(I));
        if (G[idx] < 0.0) { G[idx] = -dist; } else { G[idx] = dist; }
    }
}
"""

# Per entry point, the bindings it reads (layout="auto" keeps only those).
_JFA_BINDINGS = {"init": (0, 1, 3, 4, 5, 6), "pass_k": (0, 2, 3, 4, 5, 6), "resolve": (0, 1, 2, 4, 5, 6)}
# One storage binding (4 bytes a voxel) must fit what the device grants; 128 MiB where it doesn't say.
_JFA_MAX_VOXELS = (128 << 20) // 4


def _jfa_max_voxels(dev):
    """The largest grid the device's buffers take: six of 4 bytes a voxel."""
    lim = getattr(dev, "limits", None) or {}
    return min(int(lim.get("max-storage-buffer-binding-size", _JFA_MAX_VOXELS * 4)),
               int(lim.get("max-buffer-size", _JFA_MAX_VOXELS * 4))) // 4


def _redistance_wgsl(g, gmin, gmax):
    """Jump flooding on the GPU (JFA+2, double-buffered so each pass is
    deterministic). None if wgpu can't take it: no adapter (silently, the
    NumPy path is then the normal one), or a grid past the device's buffer
    limit or a failure on the device (with a warning saying which)."""
    try:
        from .ir import wgsl_run
        if not wgsl_run.available():
            return None
        import wgpu
        n = g.shape
        dev = wgsl_run._get_device()
        most = _jfa_max_voxels(dev)
        if g.size > most:
            _log.warning(f"[grid_ops] WARNING: a {n[0]}x{n[1]}x{n[2]} grid is past what the GPU re-distances "
                         f"here ({most:,} voxels); using the slower NumPy path (about "
                         f"{30 * g.size / 2**30:.1f} GB of memory).")
            return None
        gmin, gmax = np.asarray(gmin, np.float32), np.asarray(gmax, np.float32)
        h = (gmax - gmin) / (np.array(n, np.float32) - 1.0)
        S, C = wgpu.BufferUsage.STORAGE, wgpu.BufferUsage.COPY_SRC
        mk = lambda arr, usage: dev.create_buffer_with_data(data=np.ascontiguousarray(arr), usage=usage)
        gbuf = mk(g.astype(np.float32), S | C)
        seeds = [mk(np.zeros(g.size, np.int32), S) for _ in range(2)]
        pts = [mk(np.zeros(g.size, np.float32), S) for _ in range(3)]
        module = dev.create_shader_module(code=_JFA_WGSL)
        pipes = {e: dev.create_compute_pipeline(layout="auto", compute={"module": module, "entry_point": e})
                 for e in _JFA_BINDINGS}

        def params(k):
            raw = np.zeros(16, np.uint32)
            raw[0:3] = n
            raw[4:7] = gmin.view(np.uint32)
            raw[8:11] = h.view(np.uint32)
            raw[12] = np.int32(k).view(np.uint32)
            return mk(raw, wgpu.BufferUsage.UNIFORM)

        def run(entry, k, seed_in, seed_out):
            bufs = [params(k), gbuf, seeds[seed_in], seeds[seed_out], *pts]
            group = dev.create_bind_group(layout=pipes[entry].get_bind_group_layout(0), entries=[
                {"binding": i, "resource": {"buffer": bufs[i], "offset": 0, "size": bufs[i].size}}
                for i in _JFA_BINDINGS[entry]])
            enc = dev.create_command_encoder()
            cp = enc.begin_compute_pass()
            cp.set_pipeline(pipes[entry])
            cp.set_bind_group(0, group)
            cp.dispatch_workgroups(*[(m + 3) // 4 for m in n])
            cp.end()
            dev.queue.submit([enc.finish()])

        k = 1
        while k * 2 < max(n):
            k *= 2
        steps = []
        while k >= 1:
            steps.append(k)
            k //= 2
        run("init", 0, 0, 0)                      # the seeds land in buffer 0
        cur = 0
        for k in steps + [2, 1]:                  # JFA+2: extra small steps fix most errors
            run("pass_k", k, cur, 1 - cur)
            cur = 1 - cur
        run("resolve", 0, cur, cur)
        return np.frombuffer(dev.queue.read_buffer(gbuf), np.float32).reshape(n).copy()
    except Exception as e:
        _log.warning(f"[grid_ops] WARNING: GPU re-distancing failed ({type(e).__name__}: {e}); "
                     f"using the slower NumPy path.")
        return None


def redistance(g, gmin, gmax, backend="auto"):
    """The distance to ``g``'s zero level set, with each voxel's own sign. A
    grid with no sign change is returned as it is."""
    g = np.asarray(g, np.float32)
    if backend in ("auto", "wgsl"):
        out = _redistance_wgsl(g, gmin, gmax)
        if out is not None:
            return out
        if backend == "wgsl":
            raise RuntimeError("GPU re-distancing unavailable")
    return _redistance_numpy(g, gmin, gmax)
