"""Dual contouring: a mesh with sharp edges and corners from a sampled SDF.

Marching cubes puts vertices on the grid's edges, so it cuts every sharp edge
of a part off at the scale of a cell. Dual contouring (Ju et al. 2002) puts
one vertex *inside* each cell the surface crosses, at the point that lies
best on the tangent planes where the surface crosses the cell's edges: on a
flat or curved face that is the face, on a crease the crease, and at a corner
the corner.

* **Crossings.** Each grid edge whose ends differ in sign gets the point where
  the field is zero (false position on the field itself, not only the grid's
  samples) and the field's normal there.
* **Patches.** A cell the surface passes through more than once (thin walls,
  close struts) gets a vertex per patch, as in dual marching cubes (Nielson
  2004). A cell face with four crossings can be joined two ways: the field at
  its centre says whether the solid or the gap runs across it. Where both
  cells beside such a face have one patch, their two vertices would share an
  edge of four triangles; it is split into two, each through a vertex of its
  own on the face, so the mesh stays manifold.
* **Vertices.** The least-squares point of the patch's planes, with weak
  directions dropped so it stays by the crossings' mean, kept in the cell or,
  to reach a crease just outside it, in a cell with no other surface.
* **Triangles.** A quad round every crossing, split along the diagonal nearer
  the surface, so a crease follows triangle edges.

Vertices are keyed by (cell, patch), so blocks of a large grid meshed apart
weld by key.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

# Eigenvalues of a patch's normal matrix below this share of the largest are
# dropped: a crease flatter than about 25 degrees is meshed as a curved face.
RANK_TOL = 0.05
# Samples this close to zero (in cells) count as outside, so a face lying
# exactly on a sample plane takes one sign whatever the rounding.
ZERO = 1e-4
# How far (in cells) a vertex may leave its cell to reach a crease. The tip of
# a crease can poke into a cell with no crossings, so no vertex of its own.
OVERSHOOT = 1.0
_CORNER = np.array([[c & 1, (c >> 1) & 1, (c >> 2) & 1] for c in range(8)])


def _edge_id(axis, ob, oc):
    """Cell edge along ``axis`` at offsets (ob, oc) on the next two axes."""
    return axis * 4 + ob + 2 * oc


def _corner_edge(c0, c1):
    """The cell edge between two corners (0..7)."""
    axis = {1: 0, 2: 1, 4: 2}[c0 ^ c1]
    p = _CORNER[min(c0, c1)]
    return _edge_id(axis, int(p[(axis + 1) % 3]), int(p[(axis + 2) % 3]))


# Face 2a + s is the cell's low (s=0) or high (s=1) side on axis a: its corners in a ring.
_FACES = []
for _a in range(3):
    for _s in (0, 1):
        _b, _c = (_a + 1) % 3, (_a + 2) % 3
        _FACES.append([(_s << _a) | (i << _b) | (j << _c) for i, j in ((0, 0), (1, 0), (1, 1), (0, 1))])
_FACE_EDGES = np.array([[_corner_edge(r[k], r[(k + 1) % 4]) for k in range(4)] for r in _FACES])


@lru_cache(maxsize=None)
def _patches(config, flips):
    """Patch number of each of a cell's 12 edges (-1: not crossed), for the
    corner signs ``config`` (bit set: inside) and the faces joined the other
    way (``flips``, a bit per face)."""
    inside = [(config >> c) & 1 for c in range(8)]
    parent = {}

    def find(x):
        while parent[x] != x:
            x = parent[x]
        return x

    links = []
    for f, ring in enumerate(_FACES):
        e = [int(x) for x in _FACE_EDGES[f]]              # e[k] joins ring[k] and ring[k + 1]
        cut = [k for k in range(4) if inside[ring[k]] != inside[ring[(k + 1) % 4]]]
        for k in cut:
            parent.setdefault(e[k], e[k])
        if len(cut) == 2:
            links.append((e[cut[0]], e[cut[1]]))
        elif len(cut) == 4:
            around = 1 - ((flips >> f) & 1)                # cut off the inside corners, or the outside ones
            links += [(e[k - 1], e[k]) for k in range(4) if inside[ring[k]] == around]
    for a, b in links:
        parent[find(a)] = find(b)
    roots = sorted({find(x) for x in parent})
    out = np.full(12, -1, np.int8)
    for x in parent:
        out[x] = roots.index(find(x))
    return out


def _patch_table(config, flips):
    """`_patches` for arrays: (n, 12)."""
    u, inv = np.unique(config.astype(np.int64) * 64 + flips, return_inverse=True)
    return np.stack([_patches(int(k) // 64, int(k) % 64) for k in u])[inv.ravel()]


_AMBIGUOUS = np.array([[all(((c >> r[k]) ^ (c >> r[(k + 1) % 4])) & 1 for k in range(4)) for r in _FACES]
                       for c in range(256)])


def _joined_faces(config, cells, inside_at):
    """Face bits to join the other way: ambiguous faces with the solid at
    their centre. ``inside_at(cell positions)`` tells which are solid; the
    same positions come from both cells of a face, and from every block."""
    flips = np.zeros(len(config), np.int64)
    for f in range(6):
        i = np.flatnonzero(_AMBIGUOUS[config, f])
        if len(i):
            at = np.full(3, 0.5)
            at[f // 2] = f % 2
            flips[i[inside_at(cells[i] + at)]] |= 1 << f
    return flips


def _shared_edges(config, patch, cells, lookup):
    """(cells, 3): whether both cells beside an ambiguous high face have all
    its four crossings in one patch, so its two arcs run between the same two
    vertices."""
    bad = np.zeros((len(config), 3), bool)
    for a in range(3):
        i = np.flatnonzero(_AMBIGUOUS[config, 2 * a + 1] & (cells[:, a] + 1 < lookup.shape[a]))
        nxt = cells[i].copy()
        nxt[:, a] += 1
        j = lookup[tuple(nxt.T)]                           # active too: they share the crossed face
        hi, lo = patch[i][:, _FACE_EDGES[2 * a + 1]], patch[j][:, _FACE_EDGES[2 * a]]
        bad[i, a] = (hi == hi[:, :1]).all(1) & (lo == lo[:, :1]).all(1)
    return bad


# Position (0..3) in its high face's ring of each cell edge: [axis][edge].
_RING_POS = np.full((3, 12), -1)
for _a in range(3):
    _RING_POS[_a, _FACE_EDGES[2 * _a + 1]] = np.arange(4)


def _arc(config, flips, a, edge):
    """Which of the two arcs across a cell's high face on axis ``a`` meets
    the cell edge ``edge`` (as `_patches` links them)."""
    around = 1 - ((flips >> (2 * a + 1)) & 1)
    ring0 = np.array([_FACES[2 * k + 1][0] for k in range(3)])[a]
    par = (((config >> ring0) & 1) != around).astype(np.int64)
    return ((_RING_POS[a, edge] + 1 - par) % 4) // 2


# Side k of a crossing's quad (ring vertex k to k + 1) lies across a cell
# face: (axis after the crossing's, ring position of the lower cell).
_SIDES = ((1, 0), (2, 1), (1, 3), (2, 0))
_ROUND = ((1, 1), (0, 1), (0, 0), (1, 0))                          # cells round a crossed edge


def _crossings(field, p0, axis, g0, g1, step, rounds=6):
    """Where the field is zero along each edge from ``p0``, as a fraction of
    ``step``: false position (Illinois) from the samples ``g0``, ``g1``."""
    lo, hi = np.zeros(len(p0)), np.ones(len(p0))
    f0, f1 = g0.astype(np.float64), g1.astype(np.float64)
    t = np.clip(f0 / np.where(f0 == f1, 1.0, f0 - f1), 0.0, 1.0)
    unit = np.eye(3)[axis] * step
    todo = np.arange(len(p0))
    side = np.zeros(len(p0), np.int8)
    for _ in range(rounds):
        f = np.asarray(field(p0[todo] + unit[todo] * t[todo, None]), np.float64)
        far = np.abs(f) > 1e-4 * step
        todo, f = todo[far], f[far]
        if not len(todo):
            break
        low = (f < 0) == (g0[todo] < 0)                    # the zero is past t
        a, b = todo[low], todo[~low]
        lo[a], f0[a] = t[a], f[low]
        f1[a[side[a] == 1]] *= 0.5
        side[a] = 1
        hi[b], f1[b] = t[b], f[~low]
        f0[b[side[b] == -1]] *= 0.5
        side[b] = -1
        d = f0[todo] - f1[todo]
        t[todo] = np.clip(lo[todo] + (hi[todo] - lo[todo]) * f0[todo] / np.where(d == 0, 1.0, d),
                          lo[todo], hi[todo])
    return t


_TETRA = np.array([[1, -1, -1], [-1, -1, 1], [-1, 1, -1], [1, 1, 1]], np.float64)


def _normals(field, p, h):
    """Unit gradient by four samples on a tetrahedron."""
    n = np.zeros((len(p), 3))
    for d in _TETRA:
        n += d * np.asarray(field(p + d * h), np.float64)[:, None]
    ln = np.linalg.norm(n, axis=1)
    return n / np.where(ln > 0, ln, 1.0)[:, None]


def _solve(A, b):
    """Minimum-norm least squares of A x = b with weak directions dropped
    (batched symmetric 3x3): (x, rank)."""
    w, V = np.linalg.eigh(A)
    keep = w > RANK_TOL * np.maximum(w[:, -1:], 1e-12)
    inv = np.where(keep, 1.0 / np.where(keep, w, 1.0), 0.0)
    y = np.einsum("nji,nj->ni", V, b) * inv
    return np.einsum("nij,nj->ni", V, y), keep.sum(1)


def _place(A, b, mean):
    """The least-squares point of each patch, in cell units from the cell's
    low corner: (free, kept, rank). A free point outside its cell is solved
    again on the cell's side it left by, then on the edge, so ``kept`` is
    inside."""
    x, rank = _solve(A, b)
    x += mean
    loose = x.copy()
    out = np.flatnonzero(((x < 0) | (x > 1)).any(1))
    if len(out):
        A_, m = A[out], mean[out]
        r = b[out] + np.einsum("nij,nj->ni", A_, m)        # A x = r, x from the cell's corner
        y = x[out]
        fixed = np.zeros((len(out), 3), bool)
        val = m.copy()
        for _ in range(3):
            over = np.where(fixed, 0.0, np.maximum(-y, y - 1.0))
            k = over.argmax(1)
            go = np.flatnonzero(over[np.arange(len(y)), k] > 0)
            if not len(go):
                break
            val[go, k[go]] = np.where(y[go, k[go]] < 0, 0.0, 1.0)
            fixed[go, k[go]] = True
            free = (~fixed[go]).astype(np.float64)
            base = np.where(fixed[go], val[go], m[go])
            rhs = (r[go] - np.einsum("nij,nj->ni", A_[go], base)) * free
            d, _ = _solve(A_[go] * free[:, :, None] * free[:, None, :], rhs)
            y[go] = base + d * free
        x[out] = np.clip(y, 0.0, 1.0)
    return loose, x, rank


def contour(grid, origin, step, field, offset=(0, 0, 0), own=None, cells_total=None):
    """Mesh the zero level of ``grid`` (samples at ``origin + (offset + ijk) * step``).

    Args:
        grid: (nx, ny, nz) samples, negative inside.
        origin: World position of the whole grid's sample (0, 0, 0).
        step: Sample spacing.
        field: ``f(points) -> distances``, the field the grid samples.
        offset: Index of this grid's first sample in the whole grid (blocks).
        own: ``(lo, hi)`` whole-grid sample indices: only the crossings whose
            lower sample is in ``lo <= index < hi`` make triangles (default all).
        cells_total: Cells of the whole grid along each axis, for the keys.

    Returns:
        (vertices, faces, keys), or None with no surface. ``keys`` is one
        integer per vertex, the same for the same vertex in every block.
    """
    grid = np.asarray(grid)
    origin = np.asarray(origin, np.float64)
    step = float(step)
    offset = np.asarray(offset, np.int64)
    ncell = np.array(grid.shape) - 1
    total = ncell if cells_total is None else np.asarray(cells_total, np.int64)

    def world(at):
        # From the whole grid's origin, so every block gets the same number.
        return origin + (at + offset) * step

    inside = grid < -ZERO * step
    if not inside.any() or inside.all():
        return None

    # Cells the surface crosses, their corner signs and their patches.
    s = inside.astype(np.uint8)
    code = np.zeros(tuple(ncell), np.uint8)
    for c, (i, j, k) in enumerate(_CORNER):
        code |= s[i:i + ncell[0], j:j + ncell[1], k:k + ncell[2]] << c
    cells = np.argwhere((code != 0) & (code != 255))
    if not len(cells):
        return None
    lookup = np.full(tuple(ncell), -1, np.int32)
    lookup[tuple(cells.T)] = np.arange(len(cells))
    config = code[tuple(cells.T)].astype(np.int64)
    flips = _joined_faces(config, cells, lambda at: np.asarray(field(world(at))) < -ZERO * step)
    patch = _patch_table(config, flips)
    shared = _shared_edges(config, patch, cells, lookup)
    first = np.concatenate([[0], np.cumsum(patch.max(1).astype(np.int64) + 1)])
    nv = int(first[-1])
    owner = np.repeat(np.arange(len(cells)), np.diff(first))      # the cell of each vertex

    # Crossed grid edges, and the (up to four) cells round each.
    starts, axes = [], []
    for a in range(3):
        lo = [slice(None)] * 3
        hi = [slice(None)] * 3
        lo[a], hi[a] = slice(None, -1), slice(1, None)
        e = np.argwhere(inside[tuple(lo)] != inside[tuple(hi)])
        starts.append(e)
        axes.append(np.full(len(e), a))
    start, axis = np.concatenate(starts), np.concatenate(axes)
    rows = np.arange(len(start))
    ring = np.full((len(start), 4), -1, np.int64)                  # counter-clockwise about the edge
    for k, (db, dc) in enumerate(_ROUND):
        c = start.copy()
        c[rows, (axis + 1) % 3] -= db
        c[rows, (axis + 2) % 3] -= dc
        ok = ((c >= 0) & (c < ncell)).all(1)
        cell = lookup[tuple(c[ok].T)]
        ring[ok, k] = first[cell] + patch[cell, _edge_id(axis[ok], db, dc)]
    full = (ring >= 0).all(1)
    if own is not None:
        g = start + offset
        full &= ((g >= np.asarray(own[0])) & (g < np.asarray(own[1]))).all(1)
    if not full.any():
        return None

    # Only the vertices the triangles use, but every crossing those rest on.
    used = np.zeros(nv, bool)
    used[ring[full]] = True
    need = (used[np.maximum(ring, 0)] & (ring >= 0)).any(1)
    start, axis, ring, full = start[need], axis[need], ring[need], full[need]
    end = start.copy()
    end[np.arange(len(start)), axis] += 1
    g0, g1 = grid[tuple(start.T)], grid[tuple(end.T)]
    p0 = world(start)
    t = _crossings(field, p0, axis, g0, g1, step)
    cross = start + np.eye(3)[axis] * t[:, None]                   # in cells
    normal = _normals(field, world(cross), 0.004 * step)

    # Sum each patch's planes and place its vertex.
    e, k = np.nonzero(ring >= 0)
    vert = ring[e, k]
    low = cells[owner[vert]]
    pts, nrm = cross[e] - low, normal[e]
    count = np.maximum(np.bincount(vert, minlength=nv), 1)
    mean = np.stack([np.bincount(vert, pts[:, d], nv) for d in range(3)], 1) / count[:, None]
    dist = np.einsum("ij,ij->i", nrm, pts - mean[vert])
    A = np.empty((nv, 3, 3))
    b = np.empty((nv, 3))
    for i in range(3):
        b[:, i] = np.bincount(vert, nrm[:, i] * dist, nv)
        for j in range(i, 3):
            A[:, i, j] = A[:, j, i] = np.bincount(vert, nrm[:, i] * nrm[:, j], nv)
    index = np.full(nv, -1, np.int64)
    ids = np.flatnonzero(used)
    index[ids] = np.arange(len(ids))
    base = cells[owner[ids]]
    loose, x, rank = _place(A[ids], b[ids], mean[ids])
    # A crease just outside the cell: go to it when it is on the surface, and
    # the cell it is in has no vertex but one this one shares a quad with (or
    # the triangles would go through another wall).
    i = np.flatnonzero((rank > 1) & (loose != x).any(1) & (np.maximum(-loose, loose - 1.0).max(1) <= OVERSHOOT))
    if len(i):
        i = i[np.abs(field(world(base[i] + loose[i]))) < 0.01 * step]
    if len(i):
        at = np.floor(base[i] + loose[i]).astype(np.int64)
        within = ((at >= 0) & (at < ncell)).all(1)
        there = np.full(len(i), -1, np.int64)
        there[within] = lookup[tuple(at[within].T)]
        a, c = (ring[:, [u for u in range(4) for v in range(4) if u != v]].ravel(),
                ring[:, [v for u in range(4) for v in range(4) if u != v]].ravel())
        beside = np.unique((a * nv + c)[(a >= 0) & (c >= 0)])
        alone = np.diff(first)[there] == 1
        ok = (there < 0) | (alone & np.isin(ids[i] * nv + first[there], beside))
        x[i[ok]] = loose[i[ok]]
    verts = world(base + x)
    sharp = rank > 1
    if sharp.any():
        # Planes that don't meet on the surface (a crease outside the cell, a
        # feature thinner than it) can put the point off it: use the mean if nearer.
        m = world(base[sharp] + mean[ids][sharp])
        worse = np.abs(field(verts[sharp])) > np.abs(field(m)) + 1e-3 * step
        i = np.flatnonzero(sharp)[worse]
        verts[i] = m[worse]

    # Two triangles round each crossing, wound so the normal leaves the solid.
    quad = index[ring[full]]
    out = ~(g0[full] < -ZERO * step)
    quad[out] = quad[out][:, ::-1]
    q = verts[quad]
    d02 = np.linalg.norm(q[:, 0] - q[:, 2], axis=1)
    d13 = np.linalg.norm(q[:, 1] - q[:, 3], axis=1)
    use13 = d13 < d02
    crease = np.flatnonzero(sharp[quad].any(1))
    if len(crease):
        c = q[crease]
        off02 = np.abs(field((c[:, 0] + c[:, 2]) * 0.5))
        off13 = np.abs(field((c[:, 1] + c[:, 3]) * 0.5))
        apart = np.abs(off02 - off13) > 1e-3 * step
        use13[crease[apart]] = (off13 < off02)[apart]
    # Not a split that folds a triangle over, when the other doesn't.
    n = normal[full]

    def facing(i, j, k):
        c = np.cross(q[:, j] - q[:, i], q[:, k] - q[:, i])
        return np.einsum("ij,ij->i", c, n) / np.maximum(np.linalg.norm(c, axis=1), 1e-12 * step * step)

    f02 = np.minimum(facing(0, 1, 2), facing(0, 2, 3))
    f13 = np.minimum(facing(1, 2, 3), facing(1, 3, 0))
    use13 = np.where((f02 < -0.1) & (f13 > f02), True, np.where((f13 < -0.1) & (f02 > f13), False, use13))
    c = base + offset
    key = ((c[:, 0] * total[1] + c[:, 1]) * total[2] + c[:, 2]) * 16 + (ids - first[owner[ids]])

    # Two arcs between the same two vertices: a vertex on the face for each.
    split = np.full((len(ring), 4), -1, np.int64)
    arcs = []
    for k, (da, at) in enumerate(_SIDES):
        e = np.flatnonzero((ring[:, k] >= 0) & (ring[:, (k + 1) % 4] >= 0))
        cell, a = owner[ring[e, at]], (axis[e] + da) % 3
        go = shared[cell, a]
        e, cell, a = e[go], cell[go], a[go]
        arc = _arc(config[cell], flips[cell], a, _edge_id(axis[e], *_ROUND[at]))
        c = cells[cell] + offset
        arcs.append((e, np.full(len(e), k),
                     ((c[:, 0] * total[1] + c[:, 1]) * total[2] + c[:, 2]) * 16 + 4 + 2 * a + arc))
    e, k, arc_key = (np.concatenate(x) for x in zip(*arcs))
    if len(e):
        arc_key, inv = np.unique(arc_key, return_inverse=True)
        inv = inv.ravel()
        split[e, k] = len(verts) + inv
        n = np.bincount(inv)[:, None]
        p = world(np.stack([np.bincount(inv, cross[e, d]) for d in range(3)], 1) / n)
        d = np.asarray(field(p), np.float64)
        moved = p - _normals(field, p, 0.004 * step) * d[:, None]
        ok = np.abs(field(moved)) < np.abs(d)
        verts = np.concatenate([verts, np.where(ok[:, None], moved, p)])
        key = np.concatenate([key, arc_key])
    split = split[full]
    split[out] = split[out][:, [2, 1, 0, 3]]                       # the sides of a reversed quad

    # The triangles, and the vertex to add on each of their sides.
    tris, mids = [], []
    for corners, use in (((0, 1, 2), ~use13), ((0, 2, 3), ~use13), ((1, 2, 3), use13), ((1, 3, 0), use13)):
        tris.append(quad[use][:, corners])
        mids.append(np.stack([split[use][:, i] if (i + 1) % 4 == j else np.full(int(use.sum()), -1)
                              for i, j in zip(corners, corners[1:] + corners[:1])], 1))
    faces, mid = np.concatenate(tris), np.concatenate(mids)
    for k in range(3):
        i = np.flatnonzero(mid[:, k] >= 0)
        if len(i):
            a, b, c = k, (k + 1) % 3, (k + 2) % 3
            f, m = faces[i], mid[i]
            new, rest = f.copy(), np.full_like(m, -1)
            new[:, a], rest[:, b] = m[:, k], m[:, b]               # (m, b, c) takes side bc
            faces[i, b], mid[i, k], mid[i, b] = m[:, k], -1, -1    # (a, m, c) keeps side ca
            faces, mid = np.concatenate([faces, new]), np.concatenate([mid, rest])
    # Splits above may leave vertices no owned triangle uses.
    used, faces = np.unique(faces, return_inverse=True)
    return verts[used], faces.reshape(-1, 3), key[used]


def weld(pieces):
    """One (vertices, faces) from blocks' (vertices, faces, keys)."""
    offs = np.cumsum([0] + [len(p[0]) for p in pieces])
    v = np.concatenate([p[0] for p in pieces])
    f = np.concatenate([p[1] + o for p, o in zip(pieces, offs[:-1])])
    _, first, inv = np.unique(np.concatenate([p[2] for p in pieces]), return_index=True, return_inverse=True)
    return v[first], inv.ravel()[f]
