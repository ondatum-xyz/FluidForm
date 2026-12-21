"""Sample a Scene's SDF on a regular grid.

`sample_grid(scene, origin, step, shape)` returns the scene's signed distance
(the union of its non-reference objects) on a (nx, ny, nz) float32 grid,
through the IR on NumPy or WGSL; with ``rendered=True`` the field as the
renderer marches it, which includes the baked grid's edits.

`sample_grid_narrow` returns the same grid for marching cubes while sampling
only the bricks of it the surface can reach (narrow-band sampling).
"""
import numpy as np

from .ir.grids import trilerp
from .references import References

# Below this many samples NumPy beats starting a GPU pipeline.
_WGSL_MIN_SAMPLES = 200_000


def _trees(scene, only=None):
    """(trees, object indices) of the scene's SDF objects (``only``: these
    indices instead). Indices are positions in ``scene.objects``, the ids
    the renderer reports."""
    from .ir import scene_field
    trees, idx = [], []
    influence = scene_field.state(scene)
    for i, obj in enumerate(scene.objects):
        if only is not None:
            if i not in only:
                continue
        elif isinstance(obj, References) or not getattr(obj, "enabled", True):
            continue
        trees.append(scene_field.with_field(obj.to_ir(), scene, influence))   # a field-driven lattice as rendered
        idx.append(i)
    return trees, idx


def grid_values(grid, gmin, gmax, pts, detail=None):
    """The renderer's grid lookup on NumPy: the baked ``grid`` (an (n, n, n)
    array over the box ``gmin..gmax``) at each row of ``pts``, trilinear
    inside the box (a point on a top face in the last cell, so every sample
    read is in the grid), the distance to the box (+ 0.1) outside it (as
    the WGSL ``sample_scene_grid``). With ``detail`` (a ``grid_store.GridDetail``) a
    point in a cell that has a brick is plain trilinear in the brick."""
    gmin = np.asarray(gmin, np.float64)
    gmax = np.asarray(gmax, np.float64)
    res = np.array(grid.shape, np.int64)
    pts = np.asarray(pts, np.float64)
    inside = np.all((pts >= gmin) & (pts <= gmax), axis=1)
    out = np.empty(len(pts), np.float32)
    q = np.abs(pts[~inside] - (gmin + gmax) * 0.5) - (gmax - gmin) * 0.5
    out[~inside] = np.linalg.norm(np.maximum(q, 0.0), axis=1) + 0.1
    p = pts[inside]
    gp = (p - gmin) / (gmax - gmin) * (res - 1.0)
    base = np.clip(np.floor(gp), 0.0, res - 2.0)
    f = (gp - base).astype(np.float32)
    b = base.astype(np.int64)

    def fetch(di, dj, dk):
        i, j, k = b[:, 0] + di, b[:, 1] + dj, b[:, 2] + dk
        ok = (i >= 0) & (j >= 0) & (k >= 0) & (i < res[0]) & (j < res[1]) & (k < res[2])
        v = np.full(len(p), 100.0, np.float32)      # the out-of-range value
        v[ok] = grid[i[ok], j[ok], k[ok]]
        return v

    val = trilerp(fetch, f)
    if detail is not None and len(p):
        n = int(detail.factor)
        c = np.clip(b, 0, res - 2)
        row = detail.index[c[:, 0], c[:, 1], c[:, 2]].astype(np.int64)
        m = row >= 0
        u = ((gp[m] - c[m]) * n).astype(np.float32)
        ub = np.clip(np.floor(u), 0, n - 1)
        t = u - ub
        i, j, k = (ub[:, a].astype(np.int64) for a in range(3))
        B, r = detail.bricks, row[m]
        val[m] = trilerp(lambda di, dj, dk: B[r, i + di, j + dj, k + dk], t)
    out[inside] = val
    return out


def _grid_values(scene, pts):
    return grid_values(scene.grid_store.array, np.asarray(scene.grid_bounds_min, np.float32),
                       np.asarray(scene.grid_bounds_max, np.float32), pts, scene.grid_store.detail)


# Points per evaluation chunk when NumPy runs unthreaded: bounds its temporaries (a 256^3 bake is
# 16.7M points). Threaded, cpu_parallel.CHUNK applies.
_CHUNK = 1 << 20


def _evaluate_points(scene, trees, idx, pts, backend, with_ids, reach=None, rows=None):
    """(distance, ids) of the objects' union at ``pts`` (n, 3): float32 distances
    (1e10 with no objects) and, with ``with_ids``, the index in ``scene.objects`` of the
    object with the lowest value (-1 where none; None without ``with_ids``). ``reach``: an object with a finite
    box is evaluated only at the points within this of the box, and is absent (1e10)
    at the others: for points known to be nearer than ``reach`` to the union.

    On NumPy the points are evaluated in chunks on ``cpu_parallel``'s thread pool
    (bitwise the same result), unless a tree holds user code that hasn't opted in.

    With ``rows``, ``pts`` is a ``range`` of point numbers and ``rows(r)`` makes the
    points of a sub-range: each chunk builds its own, so the whole array never exists."""
    evaluate = None
    if backend == "wgsl" or (backend == "auto" and len(pts) >= _WGSL_MIN_SAMPLES):
        try:
            from .ir import wgsl_run
            if wgsl_run.available():
                # Per object, not WgslScene.evaluate: its BVH pruning by box distance
                # is exact only outside the solid (inside overlapping objects it
                # reports 0, not the negative depth), which meshing needs.
                evaluate = lambda t, q: wgsl_run.compile(t).evaluate(q)
        except Exception:
            if backend == "wgsl":
                raise
    if evaluate is None:
        from . import cpu_parallel
        from .ir import numpy_eval
        evaluate = lambda t, q: numpy_eval.evaluate(t, q)
        boxes = _boxes(trees, reach)       # once, not per chunk
        run = lambda q: _union_at(trees, idx, q if rows is None else rows(q), evaluate, with_ids, reach, boxes)
        if not with_ids:                    # one output, so no ids array is joined
            d = cpu_parallel.map_rows(lambda q: run(q)[0], pts, cpu_parallel.thread_safe(trees),
                                      serial_chunk=_CHUNK)
            return d, None
        return cpu_parallel.map_rows(run, pts, cpu_parallel.thread_safe(trees), serial_chunk=_CHUNK)
    return _union_at(trees, idx, pts if rows is None else rows(pts), evaluate, with_ids, reach, _boxes(trees, reach))


def _boxes(trees, reach):
    """Each tree's finite box (None: unbounded), or all None without ``reach``."""
    if reach is None:
        return [None] * len(trees)
    from .ir import analysis
    return [analysis.finite_bounds(t) for t in trees]


def _union_at(trees, idx, pts, evaluate, with_ids, reach, boxes):
    """``_evaluate_points`` with ``evaluate(tree, points)`` the per-object evaluator
    and ``boxes`` from ``_boxes`` (ids None without ``with_ids``)."""
    d = np.full(len(pts), 1e10, np.float32)
    ids = np.full(len(pts), -1, np.int32) if with_ids else None
    span = None
    for t, i, box in zip(trees, idx, boxes):
        if box is not None:
            lo, hi = np.asarray(box[0], np.float64) - reach, np.asarray(box[1], np.float64) + reach
            if span is None:
                span = pts.min(0), pts.max(0)
            if np.any(span[1] < lo) or np.any(span[0] > hi):
                continue                             # every point is out of the object's reach
            if np.all(span[0] >= lo) and np.all(span[1] <= hi):
                di = np.asarray(evaluate(t, pts), np.float32)
            else:
                m = np.all((pts >= lo) & (pts <= hi), axis=1)
                di = np.full(len(pts), 1e10, np.float32)
                if m.any():
                    di[m] = np.asarray(evaluate(t, pts[m]), np.float32)
        else:
            di = np.asarray(evaluate(t, pts), np.float32)
        better = di < d
        d = np.where(better, di, d)
        if with_ids:
            ids = np.where(better, i, ids)
    return d, ids


def sample_points(scene, points, backend="auto", with_ids=False, reach=None):
    """The objects' union at each row of ``points``; ``(distance, ids)`` with
    ``with_ids``. ``reach``: see ``_evaluate_points``."""
    pts = np.asarray(points, np.float64).reshape(-1, 3)
    d, ids = _evaluate_points(scene, *_trees(scene), pts, backend, with_ids, reach)
    return (d, ids) if with_ids else d


def sample_grid(scene, origin, step, shape, backend="auto", with_ids=False, rendered=False, only=None):
    """The scene's SDF on the grid ``origin + (i, j, k) * step``: the objects'
    union, or with ``rendered=True`` the field as the renderer marches it,
    which includes the baked grid's edits (offset, shell, smoothen,
    booleans): the grid when the cache is on, min()ed with the union of the
    objects the grid doesn't hold (``Scene.analytic_objects``), or the
    objects' union instead of the grid with the cache off. With ``with_ids`` also the index in ``scene.objects`` of
    the object with the lowest value at each sample (-1 where there is
    none); returns ``(distance, ids)``. ``only``: the indices in
    ``scene.objects`` to sample (their union; references included), instead
    of every enabled object."""
    use_grid = rendered and scene.has_grid_edits
    cache = bool(int(scene.use_sdf_cache))
    beside = None        # with the grid: only the objects it doesn't hold
    if use_grid and cache and only is None:
        beside = [i for i in scene.analytic_objects()
                  if getattr(scene.objects[i], "enabled", True) and not isinstance(scene.objects[i], References)]
    analytic = not (use_grid and cache) or bool(beside)
    if with_ids or beside is None:
        trees, idx = _trees(scene, only)
    else:
        trees, idx = _trees(scene, beside) if beside else ([], [])
    nx, ny, nz = (int(s) for s in shape)
    total = nx * ny * nz
    o = np.asarray(origin, np.float64)
    st = np.asarray(step, np.float64)

    def rows(r):
        """The grid points numbered ``r`` (a range; C order, as the result is reshaped)."""
        i, rem = np.divmod(np.arange(r.start, r.stop), ny * nz)
        j, k = np.divmod(rem, nz)
        return o + np.stack([i, j, k], axis=1) * st

    if (with_ids or analytic) and trees:
        if _grid_on_gpu(backend, total):
            # The points are made on the GPU and the union stays there: see wgsl_run.sample_grid_union.
            from .ir import wgsl_run
            d, ids = wgsl_run.sample_grid_union(trees, idx, o, st, (nx, ny, nz), with_ids)
            if not with_ids:
                ids = None
        else:
            # Chunked inside (in parallel on NumPy, in _CHUNK-point pieces otherwise), and each
            # chunk makes its own points: all of them at once are 48 bytes a sample, 6 GB at 512^3.
            d, ids = _evaluate_points(scene, trees, idx, range(total), backend, with_ids, rows=rows)
        if not analytic:
            d[:] = 1e10      # only the ids were wanted
        elif beside is not None and with_ids:
            # The ids came from every object; the distance beside the grid is only
            # that of the objects the grid doesn't hold.
            d = sample_grid(scene, origin, step, shape, backend, only=beside).reshape(-1)
    else:
        d, ids = np.full(total, 1e10, np.float32), None
    if with_ids and ids is None:
        ids = np.full(total, -1, np.int32)
    if use_grid and cache:
        for lo in range(0, total, _CHUNK):
            r = range(lo, min(lo + _CHUNK, total))
            d[lo:r.stop] = np.minimum(d[lo:r.stop], _grid_values(scene, rows(r)))
    d = d.reshape(nx, ny, nz)
    return (d, ids.reshape(nx, ny, nz)) if with_ids else d


#: Narrow-band sampling (:func:`sample_grid_narrow`) culls bricks of this many cells a side.
BRICK = 8
# Grids under this many samples are sampled whole: there is little to cull.
_NARROW_MIN_SAMPLES = 1 << 18


def _lipschitz(trees, lo, hi):
    """An upper bound on |grad| of the union of ``trees`` over the box ``lo..hi``
    (``ir.analysis.lipschitz``; the union's is its steepest member's), or inf
    when any tree has no proven bound."""
    from .ir import analysis
    try:
        return max(float(analysis.lipschitz(t, (np.asarray(lo, np.float64), np.asarray(hi, np.float64))))
                   for t in trees)
    except (TypeError, ValueError):
        return float("inf")


def sample_grid_narrow(scene, origin, step, shape, backend="auto", rendered=False, only=None, margin=0.0,
                       stats=None):
    """``sample_grid(scene, origin, step, shape, backend, rendered=rendered,
    only=only)`` as marching cubes reads it, sampled only near the surface.

    The grid is cut into bricks of ``BRICK`` cells a side and the field is read
    once at each brick's centre. With ``L`` the field's Lipschitz bound over
    the grid (``ir.analysis.lipschitz``) and ``r`` a brick's half-diagonal, a
    centre reading ``|d| > L r + m`` means the field keeps its sign, at least
    ``m`` from zero, over the whole brick: no surface crosses it. Its nodes are
    not sampled; they hold ``+-m``, with the centre's sign. Every node of every
    other brick is sampled exactly as ``sample_grid`` samples it (the same
    points, evaluated the same way), so every cell marching cubes can cut has
    the whole grid's values, bit for bit, and the mesh is the same mesh.

    ``m`` is one grid step plus ``margin``: the step keeps the culled nodes
    clear of float rounding, and ``margin`` (an export's simplification
    tolerance) keeps them farther from zero than anything compared with it, so
    a probe that lands in a culled cell is rejected as it would have been.

    The whole grid is sampled instead (and returned exactly as by
    ``sample_grid``) when ``sample_grid`` would sample it on the GPU (there it
    is cheap, and culling saved nothing in the benchmarks:
    ``Tests/bench/bench_narrow_band_export.py``), when the field has no
    proven Lipschitz bound (an ellipsoid, a bend, user code without
    ``LIPSCHITZ``), when the grid edits are being read (``rendered`` with
    edits pending: the baked grid isn't bounded that way), or when the grid
    is small. ``stats``, a dict, receives ``sampled`` and ``total`` (samples
    evaluated, nodes in the grid)."""
    shape = tuple(int(s) for s in shape)
    total = int(np.prod(shape))
    trees, idx = _trees(scene, only)
    o = np.asarray(origin, np.float64)
    st = np.asarray(step, np.float64) * np.ones(3)
    cells = np.array(shape) - 1
    lip = float("inf")
    if (trees and total >= _NARROW_MIN_SAMPLES and not (rendered and scene.has_grid_edits) and np.all(cells >= 1)
            and not _grid_on_gpu(backend, total)):
        lip = _lipschitz(trees, o, o + cells * st)
    if not np.isfinite(lip):
        if stats is not None:
            stats.update(sampled=total, total=total)
        return sample_grid(scene, origin, step, shape, backend, rendered=rendered, only=only)

    nb = -(-cells // BRICK)
    lo = [np.arange(n) * BRICK for n in nb]
    centres = [0.5 * (l + np.minimum(l + BRICK, c)) for l, c in zip(lo, cells)]
    c = np.stack([a.ravel() for a in np.meshgrid(*centres, indexing="ij")], axis=1)
    dc, _ = _evaluate_points(scene, trees, idx, o + c * st, "numpy", False)
    m = float(st.max()) + float(margin or 0.0)
    # (not >: a NaN centre keeps its brick)
    near = ~(np.abs(dc) > lip * 0.5 * BRICK * float(np.linalg.norm(st)) + m).reshape(*nb)

    # A node is in the brick it starts (the last brick for the far faces) and, on a
    # brick boundary, the brick before; it is sampled if any brick it is in is near.
    own = [np.minimum(np.arange(n) // BRICK, b - 1) for n, b in zip(shape, nb)]
    prev = [np.where((np.arange(n) % BRICK == 0) & (np.arange(n) > 0), np.arange(n) // BRICK - 1, w)
            for n, w in zip(shape, own)]
    sampled = np.zeros(shape, bool)
    for a in (own[0], prev[0]):
        for b in (own[1], prev[1]):
            for k in (own[2], prev[2]):
                sampled |= near[np.ix_(a, b, k)]
    # Culled nodes: +-m with their brick's sign (all a culled node's bricks are
    # culled, and neighbouring culled bricks share the sign of their shared nodes).
    fill = np.where(dc.reshape(*nb) < 0, np.float32(-m), np.float32(m))
    grid = fill[np.ix_(*own)].reshape(-1)
    nodes = np.flatnonzero(sampled.reshape(-1))
    del sampled
    if len(nodes):
        ny, nz = shape[1], shape[2]

        def rows(r):
            """Points of nodes[r], made as ``sample_grid`` makes them."""
            i, rem = np.divmod(nodes[r.start:r.stop], ny * nz)
            j, k = np.divmod(rem, nz)
            return o + np.stack([i, j, k], axis=1) * st

        grid[nodes], _ = _evaluate_points(scene, trees, idx, range(len(nodes)), "numpy", False, rows=rows)
    if stats is not None:
        stats.update(sampled=int(len(nodes)) + len(dc), total=total)
    return grid.reshape(shape)


def _grid_on_gpu(backend, total):
    """Whether :func:`sample_grid` samples the objects with ``wgsl_run.sample_grid_union``:
    the ``wgsl`` backend, or ``auto`` with an adapter and at least ``_WGSL_MIN_SAMPLES`` cells."""
    if backend == "numpy" or (backend == "auto" and total < _WGSL_MIN_SAMPLES):
        return False
    try:
        from .ir import wgsl_run
        return wgsl_run.available()
    except Exception:
        if backend == "wgsl":
            raise
        return False
