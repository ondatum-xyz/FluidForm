"""Sample a Scene's SDF on a regular grid without Taichi (stage 2 of
Docs/plans/taichi_removal.md).

`sample_grid(scene, origin, step, shape)` returns the scene's signed distance
(the union of its non-reference objects) on a (nx, ny, nz) float32 grid,
through the IR on NumPy or WGSL; with ``rendered=True`` the field as the
renderer marches it, which includes the baked grid's edits.
"""
import numpy as np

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

    mix = lambda a, c, t: a + (c - a) * t
    c00 = mix(fetch(0, 0, 0), fetch(1, 0, 0), f[:, 0])
    c10 = mix(fetch(0, 1, 0), fetch(1, 1, 0), f[:, 0])
    c01 = mix(fetch(0, 0, 1), fetch(1, 0, 1), f[:, 0])
    c11 = mix(fetch(0, 1, 1), fetch(1, 1, 1), f[:, 0])
    val = mix(mix(c00, c10, f[:, 1]), mix(c01, c11, f[:, 1]), f[:, 2])
    if detail is not None and len(p):
        n = int(detail.factor)
        c = np.clip(b, 0, res - 2)
        row = detail.index[c[:, 0], c[:, 1], c[:, 2]].astype(np.int64)
        m = row >= 0
        u = ((gp[m] - c[m]) * n).astype(np.float32)
        ub = np.clip(np.floor(u), 0, n - 1)
        t = u - ub
        i, j, k = (ub[:, a].astype(np.int64) for a in range(3))
        B = detail.bricks
        r = row[m]
        c00 = mix(B[r, i, j, k], B[r, i + 1, j, k], t[:, 0])
        c10 = mix(B[r, i, j + 1, k], B[r, i + 1, j + 1, k], t[:, 0])
        c01 = mix(B[r, i, j, k + 1], B[r, i + 1, j, k + 1], t[:, 0])
        c11 = mix(B[r, i, j + 1, k + 1], B[r, i + 1, j + 1, k + 1], t[:, 0])
        val[m] = mix(mix(c00, c10, t[:, 1]), mix(c01, c11, t[:, 1]), t[:, 2])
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
