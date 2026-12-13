"""Mesh simplification to a tolerance by quadric edge collapse, in NumPy (issue #309).

Marching cubes spends triangles evenly: a flat wall gets as many per square
millimetre as a strut's tight curve. `simplify` collapses edges while the
moved vertex stays within ``tolerance``, in root-mean-square, of the planes
of the original triangles it now stands for (Garland & Heckbert's quadrics,
divided by the number of planes each holds). So flat and gently curved
regions thin out and tight curves keep their detail. The mean is not the
largest distance, so given the surface's distance function (``distance``:
for a scene, the sampled SDF) every collapse is also checked against the
surface itself.

Each round picks every collapse that passes, keeps a set of them whose
neighbourhoods don't touch, and applies them at once, all vectorised:

* cost: the quadric at the better of the two ends and the midpoint, at most
  ``tolerance**2``;
* topology: the link condition (the ends share exactly two neighbours), so
  the mesh stays manifold and keeps its genus;
* no flips: no surviving triangle round the edge turns more than
  ``max_turn_deg`` or collapses to a sliver;
* border: vertices on an edge with other than two triangles (an open
  border, such as a seam between meshing blocks, or a non-manifold edge)
  never move, so blocks simplified apart still meet exactly.

Rounds stop after one removes little. Every round sweeps the whole mesh, so
it costs about the same whatever it removes, and once a round removes under
1% of the mesh (``min_fraction``) the later ones remove less still. On the
parts and lattices measured, stopping there kept up to about 3% more
triangles than running on to 0.2% (the old stop), and saved the rounds that
cost most for least: a gyroid lattice at a fine tolerance, already close to
minimal, ran 11 rounds to remove 11% of its triangles where 4 remove 9%.
Stopping sooner only collapses fewer edges, so the tolerance holds either way.
"""

from __future__ import annotations

import contextlib
import contextvars

import numpy as np

#: Default ``min_fraction``: stop after a round that collapses under 1% of the
#: vertices. Before this default it was 0.002 (pass that for the old meshes).
MIN_FRACTION = 0.01

_min_fraction = contextvars.ContextVar("fluidform_simplify_min_fraction", default=MIN_FRACTION)


@contextlib.contextmanager
def stopping(min_fraction):
    """Within the block, `simplify` calls that don't pass ``min_fraction``
    use this one: for the export paths (``tolerance=``), which call
    `simplify` themselves. ``stopping(0.002)`` gives the meshes from before
    the 1% default; build records rebuild with the value they were made with."""
    token = _min_fraction.set(float(min_fraction))
    try:
        yield
    finally:
        _min_fraction.reset(token)


def current_min_fraction() -> float:
    """The ``min_fraction`` a `simplify` call without one uses here."""
    return _min_fraction.get()


def _gather(offsets, data, keys):
    """For each key k, data[offsets[k]:offsets[k+1]]: (owner, values), where
    owner is the position in ``keys`` each value came from."""
    starts = offsets[keys]
    lens = offsets[keys + 1] - starts
    total = int(lens.sum())
    owner = np.repeat(np.arange(len(keys)), lens)
    first = np.repeat(np.cumsum(lens) - lens, lens)
    return owner, data[np.repeat(starts, lens) + (np.arange(total) - first)]


def _csr(rows, cols, n):
    """CSR of (rows -> cols): offsets (n + 1) and cols sorted by row."""
    order = np.argsort(rows, kind="stable")
    offsets = np.zeros(n + 1, np.int64)
    np.cumsum(np.bincount(rows, minlength=n), out=offsets[1:])
    return offsets, cols[order]


def _face_planes(v, f):
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    ln = np.linalg.norm(n, axis=1)
    n = n / np.maximum(ln, 1e-300)[:, None]
    d = -np.einsum("ij,ij->i", n, v[f[:, 0]])
    return np.c_[n, d], ln


def _quadrics(v, f):
    planes, area2 = _face_planes(v, f)
    planes[area2 < 1e-300] = 0.0                    # degenerate triangles add nothing
    q = np.einsum("fi,fj->fij", planes, planes)
    out = np.zeros((len(v), 4, 4))
    for k in range(3):
        np.add.at(out, f[:, k], q)
    return out


def _cost(q, p):
    h = np.c_[p, np.ones(len(p))]
    return np.maximum(np.einsum("ni,nij,nj->n", h, q, h), 0.0)


def simplify(vertices, faces, tolerance, distance=None, max_rounds=60, max_turn_deg=60.0, min_fraction=None):
    """Collapse edges while every vertex stays within ``tolerance`` (root
    mean square) of the original triangles' planes it stands for.

    Args:
        vertices: (n, 3) array.
        faces: (m, 3) int array, consistently wound.
        tolerance: Root-mean-square distance a vertex may stand off the
            original triangles' planes it stands for, in the mesh's units.
        distance: Optional ``f(points) -> distances`` to the true surface
            (for a scene, the sampled SDF). With it a collapse also needs the
            new vertex, and the centroid and edge midpoints of every triangle
            it changes, within ``tolerance`` of the surface: a bound on the
            real deviation, not just on the planes.
        max_rounds: Rounds of simultaneous collapses at most.
        max_turn_deg: Largest turn of a surviving triangle's normal in one collapse.
        min_fraction: Stop after a round that collapses fewer than this
            fraction of the remaining vertices (each collapse removes one
            vertex and two triangles, so about the same fraction of the
            triangles). None: `MIN_FRACTION` (0.01), or the value of an
            enclosing `stopping` block. 0.002 was the default before; 0
            runs until no edge can collapse or ``max_rounds``.

    Returns:
        (vertices, faces, kept): the simplified mesh, and for each of its
        vertices the index of the input vertex it was (border vertices keep
        their position; an inner vertex may have moved).
    """
    v = np.array(vertices, np.float64)
    f = np.array(faces, np.int64)
    n = len(v)
    if len(f) == 0 or tolerance <= 0:
        return v, f, np.arange(n)
    if min_fraction is None:
        min_fraction = _min_fraction.get()
    q = _quadrics(v, f)
    planes = np.bincount(f.ravel(), minlength=n).astype(np.float64)   # planes each quadric holds
    alive = np.ones(n, bool)
    tol2 = float(tolerance) ** 2
    cos_turn = float(np.cos(np.radians(max_turn_deg)))

    big = np.iinfo(np.int64).max
    for _round in range(max_rounds):
        # Edges, with how many triangles use each.
        e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
        ukeys, counts = np.unique(e[:, 0] * n + e[:, 1], return_counts=True)
        eu, ev = ukeys // n, ukeys % n
        locked = np.zeros(n, bool)
        locked[eu[counts != 2]] = True
        locked[ev[counts != 2]] = True

        # Where each candidate collapses to (a locked end stays put), and its cost.
        cand = ~(locked[eu] & locked[ev])
        cu, cv = eu[cand], ev[cand]
        swap = locked[cv]                          # keep the locked end as u
        cu, cv = np.where(swap, cv, cu), np.where(swap, cu, cv)
        qs = (q[cu] + q[cv]) / np.maximum(planes[cu] + planes[cv], 1.0)[:, None, None]
        pu, pv = v[cu], v[cv]
        pm = 0.5 * (pu + pv)
        c_u, c_v, c_m = _cost(qs, pu), _cost(qs, pv), _cost(qs, pm)
        movable = ~locked[cu]
        c_v[~movable] = np.inf
        c_m[~movable] = np.inf
        pos = np.where((c_m <= c_u) & (c_m <= c_v), 0, np.where(c_v < c_u, 1, 2))
        cost = np.choose(pos, [c_m, c_v, c_u])
        p = np.where((pos == 0)[:, None], pm, np.where((pos == 1)[:, None], pv, pu))
        ok = cost <= tol2
        cu, cv, p, cost = cu[ok], cv[ok], p[ok], cost[ok]
        if len(cu) == 0:
            break

        # Neighbours (both directions of every edge), for rings and the link condition.
        n_off, n_val = _csr(np.concatenate([eu, ev]), np.concatenate([ev, eu]), n)

        # Independent set. Collapse A changes the triangles round its ends, whose
        # corners are its ring (the ends' neighbours); two collapses can go ahead
        # together when neither's ends lie in the other's ring. Luby's rule with
        # the cost as priority, a few passes so the set is nearly maximal.
        # Ties (flat regions all cost 0) break in a seeded random order: by index
        # they'd form a gradient with almost no local minima.
        tie = np.random.default_rng(_round).permutation(len(cu))
        prio = np.empty(len(cu), np.int64)
        prio[np.lexsort((tie, cost))] = np.arange(len(cu))
        o_u, r_u = _gather(n_off, n_val, cu)
        o_v, r_v = _gather(n_off, n_val, cv)
        r_owner = np.concatenate([o_u, o_v, np.arange(len(cu)), np.arange(len(cu))])
        ring = np.concatenate([r_u, r_v, cu, cv])
        f_off, f_val = _csr(f.ravel(), np.repeat(np.arange(len(f)), 3), n)

        def valid(cu, cv, p):
            """The link condition (u and v share exactly two neighbours) and
            no flips (every triangle round u or v that survives keeps its facing)."""
            owner, w = _gather(n_off, n_val, cu)
            a, b = np.minimum(cv[owner], w), np.maximum(cv[owner], w)
            k = a * n + b
            hit = (w != cv[owner]) & (ukeys[np.minimum(np.searchsorted(ukeys, k), len(ukeys) - 1)] == k)
            good = np.bincount(owner[hit], minlength=len(cu)) == 2
            o1, t1 = _gather(f_off, f_val, cu)
            o2, t2 = _gather(f_off, f_val, cv)
            owner = np.concatenate([o1, o2])
            corners = f[np.concatenate([t1, t2])]
            is_end = (corners == cu[owner][:, None]) | (corners == cv[owner][:, None])
            gone = is_end.sum(1) >= 2
            old = v[corners]
            new = np.where(is_end[:, :, None], p[owner][:, None, :], old)
            n_old = np.cross(old[:, 1] - old[:, 0], old[:, 2] - old[:, 0])
            n_new = np.cross(new[:, 1] - new[:, 0], new[:, 2] - new[:, 0])
            l_old = np.sqrt(np.einsum("ij,ij->i", n_old, n_old))
            l_new = np.sqrt(np.einsum("ij,ij->i", n_new, n_new))
            dot = np.einsum("ij,ij->i", n_old, n_new) / np.maximum(l_old * l_new, 1e-300)
            bad = ~gone & ((dot < cos_turn) | (l_new < 1e-6 * np.maximum(l_old, 1e-300)))
            good &= np.bincount(owner[bad], minlength=len(cu)) == 0
            if distance is not None:
                keep = ~gone
                t = new[keep]
                probes = np.concatenate([p, t.mean(1), 0.5 * (t[:, 0] + t[:, 1]),
                                         0.5 * (t[:, 1] + t[:, 2]), 0.5 * (t[:, 2] + t[:, 0])])
                who = np.concatenate([np.arange(len(cu))] + [owner[keep]] * 4)
                far = np.abs(np.asarray(distance(probes), np.float64)) > tolerance
                good &= np.bincount(who[far], minlength=len(cu)) == 0
            return good

        live = np.ones(len(cu), bool)
        chosen = np.zeros(len(cu), bool)
        used = np.zeros(n, bool)                   # in a chosen collapse's ring
        ends_taken = np.zeros(n, bool)             # an end of a chosen collapse
        in_ring = np.full(n, big)
        as_end = np.full(n, big)
        for _pass in range(8):
            # A candidate drops out when a chosen collapse's ends are in its ring,
            # or its own ends are in a chosen collapse's ring.
            if _pass:
                blocked = np.bincount(r_owner[ends_taken[ring]], minlength=len(cu)) > 0
                live &= ~blocked & ~used[cu] & ~used[cv]
                keep = live[r_owner]
                r_owner, ring = r_owner[keep], ring[keep]
            lv = np.flatnonzero(live)
            if len(lv) == 0:
                break
            in_ring.fill(big)                      # lowest live candidate whose ring holds the vertex
            np.minimum.at(in_ring, ring, prio[r_owner])
            as_end.fill(big)                       # lowest live candidate with the vertex as an end
            np.minimum.at(as_end, cu[lv], prio[lv])
            np.minimum.at(as_end, cv[lv], prio[lv])
            win = np.zeros(len(cu), bool)
            win[lv] = (in_ring[cu[lv]] >= prio[lv]) & (in_ring[cv[lv]] >= prio[lv])
            beaten = as_end[ring] < prio[r_owner]
            win &= np.bincount(r_owner[beaten], minlength=len(cu)) == 0
            w = np.flatnonzero(win)
            if len(w) == 0:
                break
            live[w] = False                        # tried: kept if valid, dropped if not
            w = w[valid(cu[w], cv[w], p[w])]
            chosen[w] = True
            mark = np.zeros(len(cu), bool)
            mark[w] = True
            used[ring[mark[r_owner]]] = True
            ends_taken[cu[w]] = True
            ends_taken[cv[w]] = True
        g = np.flatnonzero(chosen)
        if len(g) == 0:
            break

        u, w2 = cu[g], cv[g]
        v[u] = p[g]
        q[u] += q[w2]
        planes[u] += planes[w2]
        alive[w2] = False
        remap = np.arange(n)
        remap[w2] = u
        f = remap[f]
        f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])]
        if len(g) < min_fraction * alive.sum():
            break

    kept = np.flatnonzero(alive)
    index = np.full(n, -1, np.int64)
    index[kept] = np.arange(len(kept))
    return v[kept], index[f], kept
