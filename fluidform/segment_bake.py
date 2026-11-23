"""Exact distance-grid bakes for shapes built round line segments (``Spline``,
``Sweep``, ``LineSegments``).

Each bake fills a ``res``-cubed float32 grid with the minimum over the
segments of a per-segment distance at the cell centres
``grid_min + (I + 0.5) / res * grid_size``. Two backends, the same answer:

* **WGSL** (:func:`bake_gpu`): one GPU thread per cell walks the object's
  segment BVH nearest child first, pruning boxes farther than the best
  distance so far plus the shape's reach -- what the Taichi kernel did before
  0.4.0. Used when ``wgpu`` finds an adapter.
* **NumPy** (:func:`bake_numpy`): coarse to fine over blocks of cells and
  groups of segments together. Each block keeps only the groups that can
  still hold its nearest segment (a lower bound within the block's best upper
  bound); groups split while bigger than their block, blocks split in eight,
  and at single cells the surviving segments are evaluated exactly.

``BACKEND`` picks one: ``"auto"`` (the GPU when there is one), ``"wgsl"``
or ``"numpy"``.
"""
from __future__ import annotations

import numpy as np

BACKEND = "auto"

# Pairs (block, segment) the NumPy bake holds at once before it splits the work.
_PAIR_LIMIT = 1 << 20
# A group of segments splits while its box diagonal exceeds this many block half-diagonals.
_SPLIT = 4.0


# ---------------------------------------------------------------------------
# NumPy
# ---------------------------------------------------------------------------

def _segment_tree(a, b, lo_off, hi_off):
    """Groups of segments for :func:`bake_numpy`: the segments sorted along a
    Morton curve of their midpoints, then runs of 1, 2, 4, ... of them.

    Returns flat per-node arrays over every level (``node = first[level] + k``
    for run ``k`` of length ``2**level``): box ``lo``/``hi``, box diagonal,
    the largest ``hi_off``, a representative segment (the run's middle one)
    and the two children (-1 where none), the level, the root, ``order`` (the
    sorted segments) and each run's place in it: ``order[start:start + count]``.
    """
    n = len(a)
    mid = (a + b) * 0.5
    span = np.maximum(mid.max(axis=0) - mid.min(axis=0), 1e-30)
    q = np.minimum(((mid - mid.min(axis=0)) / span * 1023.0).astype(np.int64), 1023)
    code = np.zeros(n, np.int64)
    for bit in range(10):
        for ax in range(3):
            code |= ((q[:, ax] >> bit) & 1) << (3 * bit + ax)
    order = np.argsort(code, kind="stable")
    smin, smax = np.minimum(a, b)[order], np.maximum(a, b)[order]
    hi = hi_off[order]
    levels = []
    size = 1
    while True:
        starts = np.arange(0, n, size)
        levels.append((np.minimum.reduceat(smin, starts), np.maximum.reduceat(smax, starts),
                       np.maximum.reduceat(hi, starts), order[np.minimum(starts + size // 2, n - 1)]))
        if len(starts) == 1:
            break
        size *= 2
    counts = [len(lv[0]) for lv in levels]
    first = np.cumsum([0] + counts[:-1])
    box_lo = np.concatenate([lv[0] for lv in levels])
    box_hi = np.concatenate([lv[1] for lv in levels])
    hi_max = np.concatenate([lv[2] for lv in levels])
    rep = np.concatenate([lv[3] for lv in levels])
    level = np.repeat(np.arange(len(levels)), counts)
    child = np.full((len(rep), 2), -1, np.int64)
    for lv in range(1, len(levels)):
        k = np.arange(counts[lv])
        for j in (0, 1):
            c = 2 * k + j
            ok = c < counts[lv - 1]
            child[first[lv] + k[ok], j] = first[lv - 1] + c[ok]
    diag = np.linalg.norm(box_hi - box_lo, axis=1)
    run = 1 << level                                     # nominal run length
    start = (np.arange(len(rep)) - first[level]) * run   # first sorted position
    count = np.minimum(run, n - start)
    return box_lo, box_hi, diag, hi_max, rep, child, level, int(first[-1]), order, start, count


def _cols(x):
    """The columns of an (N, 3) array as three contiguous float64 arrays."""
    return tuple(np.ascontiguousarray(x[:, k], np.float64) for k in range(3))


def bake_numpy(grid_min, grid_size, res, seg_a, seg_b, dist, lo_off, hi_off):
    """A ``res``-cubed float32 grid of ``min_s dist(p, s)`` at the cell centres.

    ``dist(p, s)`` is the shape round segment ``s`` (points ``p`` (M, 3), one
    segment index per point), bracketed by the distance ``dl`` to the segment
    itself: ``dl - hi_off[s] <= dist <= dl - lo_off[s]``. A NaN distance
    counts as no distance (1e10 where every segment gives NaN).

    Exact: a dual descent over blocks of cells (halving down to 2x2x2) and
    groups of segments (:func:`_segment_tree`, halving down to single
    segments). A (block, group) pair is dropped when no point of the block can
    come nearer the group than the block's best upper bound. The lower bound
    is the plane bound: a convex set (the group's box, or a single segment)
    lies behind the plane through its nearest point to the block centre, so
    no point of the block is nearer it than that distance less the block's
    extent along the plane normal (less the group's largest ``hi_off``). The
    upper bound is the distance to the group's representative segment plus
    the block's half-diagonal, less its ``lo_off``; a block starts from its
    parent's best (its points are the parent's). Groups split while bigger
    than their block. In each 2x2x2 block the nearest segment to the centre is
    evaluated at the eight cells, the plane bound per cell drops the rest
    that cannot beat it, and the survivors are evaluated.

    The arithmetic runs on per-coordinate arrays (one gather per column)
    rather than (M, 3) rows, and a descent step only revisits the pairs that
    split.
    """
    a = np.asarray(seg_a, np.float64).reshape(-1, 3)
    b = np.asarray(seg_b, np.float64).reshape(-1, 3)
    nseg = len(a)
    if nseg == 0 or res <= 0:
        return np.full((max(res, 0),) * 3, 1e10, np.float32)
    lo_off = np.ascontiguousarray(np.broadcast_to(np.asarray(lo_off, np.float64), (nseg,)))
    hi_off = np.ascontiguousarray(np.broadcast_to(np.asarray(hi_off, np.float64), (nseg,)))
    gmin = np.asarray(grid_min, np.float64).reshape(3)
    cell = np.asarray(grid_size, np.float64).reshape(3) / res
    ba = b - a
    bb = np.einsum("ij,ij->i", ba, ba)
    inv_bb = np.where(bb > 0.0, 1.0 / np.where(bb > 0.0, bb, 1.0), 0.0)
    box_lo, box_hi, diag, hi_max, rep, child, level, root, order, run_start, run_count = \
        _segment_tree(a, b, lo_off, hi_off)
    # Per segment and per node, a column at a time.
    SA, SB = _cols(a), _cols(ba)
    NA, NB = _cols(a[rep]), _cols(ba[rep])
    NI, NRLO = inv_bb[rep], lo_off[rep]
    NLO, NHI = _cols(box_lo), _cols(box_hi)
    leaf_node = level == 0
    child0, child1 = child[:, 0].copy(), child[:, 1].copy()
    # Rounding slack: a leaf's box distance and its segment distance can tie.
    tol = 1e-9 * (1.0 + float(np.abs(gmin).max() + np.abs(cell).max() * res))

    def nearest_vec(cx, cy, cz, ax, ay, az, bx, by, bz, ib):
        """The point less its nearest point on the segment ``a + t ba``, by column."""
        px, py, pz = cx - ax, cy - ay, cz - az
        h = (px * bx + py * by + pz * bz) * ib
        np.clip(h, 0.0, 1.0, out=h)
        px -= bx * h
        py -= by * h
        pz -= bz * h
        return px, py, pz

    def bounds(C, E, hb, pb, pn):
        """Per pair (block ``pb``, group ``pn``): a lower bound on the distance
        from any point of the block to any segment of the group, and an upper
        bound on the block's minimum (through the group's representative)."""
        cx, cy, cz = C[0][pb], C[1][pb], C[2][pb]
        vx, vy, vz = nearest_vec(cx, cy, cz, NA[0][pn], NA[1][pn], NA[2][pn],
                                 NB[0][pn], NB[1][pn], NB[2][pn], NI[pn])
        dl = np.sqrt(vx * vx + vy * vy + vz * vz)
        upper = dl + hb[pb] - NRLO[pn]
        # A single segment is its own tightest convex set; a group uses its box.
        lf = leaf_node[pn]
        q = []
        for k, (c, v) in enumerate(((cx, vx), (cy, vy), (cz, vz))):
            qk = np.maximum(NLO[k][pn] - c, 0.0) + np.maximum(c - NHI[k][pn], 0.0)
            q.append(np.where(lf, np.abs(v), qk))
        bd = np.sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2])
        shift = (q[0] * E[0][pb] + q[1] * E[1][pb] + q[2] * E[2][pb]) / np.where(bd > 0.0, bd, 1.0)
        lower = np.maximum(bd - shift, 0.0) - hi_max[pn]
        # NaN (degenerate input): no upper bound, and never dropped.
        return np.where(np.isnan(lower), -np.inf, lower), np.where(np.isnan(upper), np.inf, upper)

    def leaves(pb, pn):
        """(block, leaf group) pairs: every single segment of each pair's group
        (a leaf group's index is its place in ``order``)."""
        k = run_count[pn]
        src = np.repeat(np.arange(len(pn)), k)
        return pb[src], np.repeat(run_start[pn], k) + np.arange(len(src)) - np.repeat(np.cumsum(k) - k, k)

    offs = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
    out = np.full((res, res, res), np.inf)

    def cells(bc, ext, C, pb, seg):
        """Fill the (up to 8) cells of the side-2 blocks ``bc`` (``ext`` 0/1 per
        axis: one or two cells along it) from candidate pairs (block ``pb``,
        segment ``seg``), grouped by block. Each block's likeliest segment
        (nearest its centre) is evaluated at its cells for an upper bound; the
        plane bound at the block centre then gives every other pair a lower
        bound per cell, and only the pairs under the upper bound are evaluated."""
        new = np.r_[True, pb[1:] != pb[:-1]]
        starts = np.flatnonzero(new)
        rank = np.cumsum(new) - 1
        blk = pb[starts]
        nb = len(starts)
        vx, vy, vz = nearest_vec(C[0][pb], C[1][pb], C[2][pb], SA[0][seg], SA[1][seg], SA[2][seg],
                                 SB[0][seg], SB[1][seg], SB[2][seg], inv_bb[seg])
        dl = np.sqrt(vx * vx + vy * vy + vz * vz)
        ok = np.all(offs[None] <= ext[blk][:, None, :], axis=2)            # (nb, 8)
        cc = 2 * bc[blk][:, None, :] + offs[None]                          # (nb, 8, 3)
        p_cell = gmin + (cc + 0.5) * cell

        # Upper bound: the likeliest segment's distance at each cell.
        key = dl - lo_off[seg]
        first = np.minimum.reduceat(key, starts)
        cand = np.flatnonzero(key <= first[rank])
        likely = seg[cand[np.unique(rank[cand], return_index=True)[1]]]    # (nb,)
        best = np.asarray(dist(p_cell.reshape(-1, 3), np.repeat(likely, 8)), np.float64)
        best = np.where(np.isnan(best), np.inf, best)                      # (nb * 8,)

        # A pair that cannot beat the block's worst cell at any of its cells
        # (no point of the block is nearer than dl less the half-diagonal) goes
        # before the per-cell bounds.
        worst = np.where(ok, best.reshape(nb, 8), -np.inf).max(axis=1)
        hd = 0.5 * np.sqrt(((ext[blk] * cell) ** 2).sum(axis=1))
        keep = ~(dl - hd[rank] - hi_off[seg] - tol > worst[rank])     # NaN stays
        if not keep.all():
            seg, rank, dl = seg[keep], rank[keep], dl[keep]
            vx, vy, vz = vx[keep], vy[keep], vz[keep]

        # Lower bounds: dl + n . delta_j at each cell j, n the unit vector from
        # the segment's nearest point to the block centre, delta_j the cell's
        # offset from the centre.
        inv = 1.0 / np.where(dl > 0.0, dl, 1.0)
        wx, wy, wz = vx * (inv * cell[0]), vy * (inv * cell[1]), vz * (inv * cell[2])
        e = ext[blk][rank]
        base = dl - 0.5 * (wx * e[:, 0] + wy * e[:, 1] + wz * e[:, 2])
        L = np.empty((len(seg), 8))
        L[:, 0] = base
        L[:, 1] = base + wz
        L[:, 2] = base + wy
        L[:, 3] = L[:, 2] + wz
        L[:, 4] = base + wx
        L[:, 5] = L[:, 4] + wz
        L[:, 6] = L[:, 4] + wy
        L[:, 7] = L[:, 6] + wz
        np.maximum(L, 0.0, out=L)
        L -= hi_off[seg][:, None]
        L -= tol
        flat8 = rank[:, None] * 8 + np.arange(8)
        m = (L <= best[flat8]) & ok[rank] & (seg != likely[rank])[:, None]
        r, j = np.nonzero(m)
        if len(r):
            d = np.asarray(dist(p_cell[rank[r], j], seg[r]), np.float64)
            np.minimum.at(best, rank[r] * 8 + j, np.where(np.isnan(d), np.inf, d))
        best = best.reshape(nb, 8)
        out[cc[ok][:, 0], cc[ok][:, 1], cc[ok][:, 2]] = best[ok]

    def refine(bc, bs, pb, pn, ubest):
        # bc: (nB, 3) block coords at side bs; pairs (pb, pn) grouped by block;
        # ubest: an upper bound on each block's minimum (its parent's).
        lo = bc * bs
        hi = np.minimum(lo + bs, res) - 1
        c = gmin + ((lo + hi) * 0.5 + 0.5) * cell
        e = (hi - lo) * 0.5 * cell
        hb = np.linalg.norm(e, axis=1)
        C, E = _cols(c), _cols(e)
        if bs == 1:                          # a 1-cell grid
            pb, pn = leaves(pb, pn)
            d = np.asarray(dist(c[pb], order[pn]), np.float64)
            out[0, 0, 0] = np.nanmin(np.r_[d, np.inf])
            return
        lower, upper = bounds(C, E, hb, pb, pn)
        best = ubest.copy()
        np.minimum.at(best, pb, upper)
        done = []
        while True:
            keep = lower <= best[pb] + tol
            pb, pn, lower = pb[keep], pn[keep], lower[keep]
            split = ~leaf_node[pn]
            split[split] = diag[pn[split]] > _SPLIT * hb[pb[split]]
            if not split.all():
                ns = ~split
                done.append((pb[ns], pn[ns], lower[ns]))
            if not split.any():
                break
            # Split groups: each becomes its one or two children.
            sb, sn = pb[split], pn[split]
            c1 = child1[sn]
            two = c1 >= 0
            pb = np.concatenate([sb, sb[two]])
            pn = np.concatenate([child0[sn], c1[two]])
            lower, upper = bounds(C, E, hb, pb, pn)
            np.minimum.at(best, pb, upper)
        pb = np.concatenate([d[0] for d in done])
        pn = np.concatenate([d[1] for d in done])
        lower = np.concatenate([d[2] for d in done])
        keep = lower <= best[pb] + tol
        pb, pn = pb[keep], pn[keep]
        srt = np.argsort(pb, kind="stable")            # back to grouped by block
        pb, pn = pb[srt], pn[srt]
        if bs == 2:
            # The blocks' cells, a batch of blocks at a time.
            ext = hi - lo
            per = np.bincount(pb, weights=run_count[pn], minlength=len(bc))
            cum = np.cumsum(per)
            pstart = np.searchsorted(pb, np.arange(len(bc)))
            b0 = 0
            while b0 < len(bc):
                done_n = cum[b0 - 1] if b0 else 0.0
                b1 = min(len(bc), max(int(np.searchsorted(cum, done_n + _PAIR_LIMIT, side="right")), b0 + 1))
                p0, p1 = pstart[b0], (pstart[b1] if b1 < len(bc) else len(pb))
                qb, qn = leaves(pb[p0:p1] - b0, pn[p0:p1])
                Cb = tuple(col[b0:b1] for col in C)
                cells(bc[b0:b1], ext[b0:b1], Cb, qb, order[qn])
                b0 = b1
            return
        # Children: up to 8 blocks of side bs/2, each inheriting its parent's pairs.
        cs = bs // 2
        ch = (2 * bc)[:, None, :] + offs[None]                       # (nB, 8, 3)
        valid = np.all(ch * cs < res, axis=2)
        n_ch = valid.sum(axis=1)
        kids = ch[valid]                                             # grouped by parent
        parent = np.repeat(np.arange(len(bc)), n_ch)
        kid_best = best[parent]
        cnt = np.bincount(pb, minlength=len(bc))
        cnt_start = np.cumsum(cnt) - cnt
        per_kid = cnt[parent]
        total = int(per_kid.sum())
        new_start = np.cumsum(per_kid) - per_kid
        new_pb = np.repeat(np.arange(len(kids)), per_kid)
        new_pn = pn[cnt_start[parent[new_pb]] + np.arange(total) - new_start[new_pb]]
        if total > _PAIR_LIMIT and len(kids) > 1:
            # Too many pairs at once: the children in batches (pairs stay grouped).
            cum = np.cumsum(per_kid)
            e0 = 0
            while e0 < len(kids):
                done_n = cum[e0 - 1] if e0 else 0
                e1 = min(len(kids), max(int(np.searchsorted(cum, done_n + _PAIR_LIMIT, side="right")), e0 + 1))
                p0, p1 = new_start[e0], (new_start[e1] if e1 < len(kids) else total)
                refine(kids[e0:e1], cs, new_pb[p0:p1] - e0, new_pn[p0:p1], kid_best[e0:e1])
                e0 = e1
            return
        refine(kids, cs, new_pb, new_pn, kid_best)

    top = 1 << max(0, int(np.ceil(np.log2(res))))
    refine(np.zeros((1, 3), np.int64), top, np.zeros(1, np.int64), np.array([root]), np.full(1, np.inf))

    bad = ~np.isfinite(out)
    if bad.any():
        # Every surviving segment gave NaN there: try them all (rare; degenerate input).
        idx = np.argwhere(bad)
        p = gmin + (idx + 0.5) * cell
        best = np.full(len(p), np.inf)
        for s in range(nseg):
            best = np.fmin(best, np.asarray(dist(p, np.full(len(p), s)), np.float64))
        out[bad] = best
    out[~np.isfinite(out)] = 1e10
    return out.astype(np.float32)


# ---------------------------------------------------------------------------
# WGSL
# ---------------------------------------------------------------------------

_BAKE_SRC = """
struct Cfg {{ gmin: vec4<f32>, cell: vec4<f32>, dims: vec4<u32> }};
@group(0) @binding(0) var<uniform> cfg: Cfg;
@group(0) @binding(1) var<storage, read> segs: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> boxes: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> links: array<vec4<i32>>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;
{extra_decl}
{extra_src}

fn box_d2(n: i32, p: vec3<f32>) -> f32 {{
    let q = max(boxes[2 * n].xyz - p, vec3<f32>(0.0)) + max(p - boxes[2 * n + 1].xyz, vec3<f32>(0.0));
    return dot(q, q);
}}

fn leaf(s: i32, p: vec3<f32>) -> f32 {{
{leaf}
}}

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let res = cfg.dims.x;
    let i = gid.z + cfg.dims.y;
    if (gid.x >= res || gid.y >= res || gid.z >= cfg.dims.z) {{ return; }}
    let p = cfg.gmin.xyz + (vec3<f32>(f32(i), f32(gid.y), f32(gid.x)) + 0.5) * cfg.cell.xyz;
    let reach = cfg.gmin.w;
    var best = 1e10;
    var stack: array<i32, 48>;
    var sp = 1;
    stack[0] = 0;
    loop {{
        if (sp == 0) {{ break; }}
        sp -= 1;
        let nd = stack[sp];
        let lim = best + reach;
        if (lim < 0.0 || box_d2(nd, p) > lim * lim) {{ continue; }}
        let ln = links[nd];
        if (ln.z >= 0) {{
            let d = leaf(ln.z, p);
            if (d < best) {{ best = d; }}
            continue;
        }}
        // Nearer child on top of the stack, so it tightens `best` first.
        var near = ln.x;
        var far = ln.y;
        if (near < 0) {{ near = far; far = -1; }}
        if (far >= 0 && box_d2(far, p) < box_d2(near, p)) {{ let t = near; near = far; far = t; }}
        if (far >= 0 && sp < 48) {{ stack[sp] = far; sp += 1; }}
        if (near >= 0 && sp < 48) {{ stack[sp] = near; sp += 1; }}
    }}
    out[(gid.z * res + gid.y) * res + gid.x] = best;
}}
"""

_CAPSULE_LEAF = """
    let a = segs[2 * s];
    let b = segs[2 * s + 1];
    let ba = b.xyz - a.xyz;
    let pa = p - a.xyz;
    let bb = dot(ba, ba);
    var h = 0.0;
    if (bb > 0.0) { h = clamp(dot(pa, ba) / bb, 0.0, 1.0); }
    return length(pa - ba * h) - mix(a.w, b.w, h);
"""

# The swept cross-section: Sweep.bake_sdf's NumPy ``dist`` line for line.
_SWEEP_LEAF = """
    let a = segs[6 * s];
    let b = segs[6 * s + 1];
    let ba = b.xyz - a.xyz;
    let pa = p - a.xyz;
    let bb = dot(ba, ba);
    if (bb <= 0.0) { return 1e10; }
    let ba_len = sqrt(bb);
    let dot_val = dot(pa, ba) / ba_len;
    var h = 0.0;
    if (bb > 1e-8) { h = clamp(dot_val / ba_len, 0.0, 1.0); }
    let z = max(-dot_val, dot_val - ba_len);
    let scale = max(1e-4, mix(a.w, b.w, h));
    let nv = normalize(mix(segs[6 * s + 2].xyz, segs[6 * s + 3].xyz, h));
    let bv = normalize(mix(segs[6 * s + 4].xyz, segs[6 * s + 5].xyz, h));
    let v = pa - ba * h;
    let d2d = ir_sdf(vec3<f32>(dot(v, nv), dot(v, bv), 0.0) / scale, 0u) * scale;
    return min(max(d2d, z), 0.0) + length(vec2<f32>(max(d2d, 0.0), max(z, 0.0)));
"""

_pipelines: dict = {}


def _pipeline(dev, key, src):
    pipe = _pipelines.get(key)
    if pipe is None:
        module = dev.create_shader_module(code=src)
        pipe = _pipelines[key] = dev.create_compute_pipeline(
            layout="auto", compute={"module": module, "entry_point": "main"})
    return pipe


def bake_gpu(grid_min, grid_size, res, segs, bvh_min, bvh_max, bvh_left, bvh_right, bvh_seg,
             reach, section=None):
    """The same grid as :func:`bake_numpy`, on the GPU, for tapered capsules
    (``segs`` (n, 2, 4): ``a, r_a`` and ``b, r_b`` per segment) or, with
    ``section`` (an IR node: the 2-D cross-section), a sweep (``segs`` (n, 6, 4):
    ``a, r_a``, ``b, r_b``, ``n_a``, ``n_b``, ``b_a``, ``b_b``).

    ``reach`` bounds how far inside the shape reaches from its segments (the
    distance is at least the distance to the nearest segment minus it); BVH
    boxes farther than the best distance so far plus ``reach`` are skipped.
    Raises if there is no GPU (see ``wgsl_run.available``).
    """
    import wgpu
    from .ir import wgsl_run

    dev = wgsl_run._get_device()
    segs = np.ascontiguousarray(segs, np.float32).reshape(-1, 4)
    n_nodes = len(bvh_seg)
    if res <= 0:
        return np.zeros((0, 0, 0), np.float32)
    if n_nodes == 0:
        return np.full((res, res, res), 1e10, np.float32)
    boxes = np.zeros((n_nodes, 2, 4), np.float32)
    boxes[:, 0, :3], boxes[:, 1, :3] = bvh_min, bvh_max
    links = np.zeros((n_nodes, 4), np.int32)
    links[:, 0], links[:, 1], links[:, 2] = bvh_left, bvh_right, bvh_seg

    usage = wgpu.BufferUsage.STORAGE
    entries = [dev.create_buffer_with_data(data=segs, usage=usage),
               dev.create_buffer_with_data(data=boxes, usage=usage),
               dev.create_buffer_with_data(data=links, usage=usage)]
    if section is None:
        key, src = "capsule", _BAKE_SRC.format(extra_decl="", extra_src="", leaf=_CAPSULE_LEAF)
    else:
        from .ir import nodes as n
        from .ir import wgsl_emit
        n_params = len(n.param_values(section))
        grids, grid_data = wgsl_emit.pack_grids([section], n_params)
        sdf = wgsl_emit.emit_sdf(section, grids)
        key = ("sweep", n.structural_key(section))
        src = _BAKE_SRC.format(extra_decl="@group(0) @binding(5) var<storage, read> P: array<f32>;",
                               extra_src=sdf, leaf=_SWEEP_LEAF)
        params = np.concatenate([np.asarray(list(n.param_values(section)), np.float32),
                                 np.asarray(grid_data, np.float32), np.zeros(1, np.float32)])
        entries.append(dev.create_buffer_with_data(data=params, usage=usage))
    pipe = _pipeline(dev, key, src)

    # Slabs of x-planes small enough for one storage binding.
    limit = min(int(dev.limits.get("max-storage-buffer-binding-size", 1 << 27)),
                int(dev.limits.get("max-buffer-size", 1 << 28)), 1 << 28)
    plane = res * res * 4
    nx_max = max(1, min(res, limit // plane, 65535 * 4))
    gmin = np.asarray(grid_min, np.float64).reshape(3)
    cell = np.asarray(grid_size, np.float64).reshape(3) / res
    out = np.empty(res * res * res, np.float32)
    groups = (res + 3) // 4
    for x0 in range(0, res, nx_max):
        nx = min(nx_max, res - x0)
        cfg = np.zeros(12, np.float32)
        cfg[:3], cfg[3], cfg[4:7] = gmin, float(reach), cell
        cfg.view(np.uint32)[8:11] = (res, x0, nx)
        buf_cfg = dev.create_buffer_with_data(data=cfg, usage=wgpu.BufferUsage.UNIFORM)
        buf_out = dev.create_buffer(size=nx * plane, usage=usage | wgpu.BufferUsage.COPY_SRC)
        bound = [buf_cfg, *entries[:3], buf_out, *entries[3:]]
        group = dev.create_bind_group(layout=pipe.get_bind_group_layout(0), entries=[
            {"binding": i, "resource": {"buffer": buf}} for i, buf in enumerate(bound)])
        enc = dev.create_command_encoder()
        cp = enc.begin_compute_pass()
        cp.set_pipeline(pipe)
        cp.set_bind_group(0, group)
        cp.dispatch_workgroups(groups, groups, (nx + 3) // 4)
        cp.end()
        dev.queue.submit([enc.finish()])
        out[x0 * res * res:(x0 + nx) * res * res] = np.frombuffer(dev.queue.read_buffer(buf_out), np.float32)
    out[~np.isfinite(out)] = 1e10
    return out.reshape(res, res, res)


def bake(grid_min, grid_size, res, seg_a, seg_b, dist, lo_off, hi_off, gpu=None):
    """:func:`bake_numpy`'s grid, from ``gpu()`` (a zero-argument call of
    :func:`bake_gpu`) when :func:`use_gpu` says so; NumPy when there is no
    GPU or, under ``"auto"``, the GPU bake fails."""
    if gpu is not None and use_gpu():
        try:
            return gpu()
        except Exception:
            if BACKEND == "wgsl":
                raise
    return bake_numpy(grid_min, grid_size, res, seg_a, seg_b, dist, lo_off, hi_off)


def use_gpu() -> bool:
    """Whether a bake goes to the GPU under ``BACKEND``."""
    if BACKEND == "numpy":
        return False
    if BACKEND == "wgsl":
        return True
    try:
        from .ir import wgsl_run
        return wgsl_run.available()
    except Exception:
        return False
