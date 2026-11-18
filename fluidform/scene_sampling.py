"""Sample a Scene's SDF on a regular grid without Taichi (stage 2 of
Docs/plans/taichi_removal.md).

`sample_grid(scene, origin, step, shape)` returns the scene's signed distance
(the union of its non-reference objects, as `Scene.scene_sdf_with_id` computes
it) on a (nx, ny, nz) float32 grid, through the IR on NumPy or WGSL, or None
when the scene can't be described that way: an object with a Native part (a
user direct_sdf class, or routing switched off), or, for ``rendered=True``, a
scene that mixes grid edits with non-bakeable objects. Callers then use
their Taichi kernel.
"""
import numpy as np

from .references import References

# Below this many samples NumPy beats starting a GPU pipeline.
_WGSL_MIN_SAMPLES = 200_000


def _trees(scene):
    """(trees, object indices) of the scene's SDF objects, or None if any
    can't be used. Indices are positions in ``scene.objects``, the ids the
    renderer's object buffer uses."""
    from .ir import nodes as n, scene_field
    trees, idx = [], []
    influence = scene_field.state(scene)
    for i, obj in enumerate(scene.objects):
        if isinstance(obj, References) or not getattr(obj, "enabled", True):
            continue
        tree = scene_field.with_field(obj.to_ir(), scene, influence)   # a field-driven lattice as rendered
        if any(isinstance(nd, n.Native) for nd in n.walk(tree)):
            return None
        trees.append(tree)
        idx.append(i)
    return trees, idx


def grid_values(grid, gmin, gmax, pts):
    """``Scene.sample_sdf_grid`` on NumPy: the baked ``grid`` (an (n, n, n)
    array over the box ``gmin..gmax``) at each row of ``pts``, smoothstep-
    trilinear inside the box, the distance to the box (+ 0.1) outside it, and
    the kernel's value 100 for a neighbour fetched past the last index."""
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
    base = np.floor(gp)
    f = gp - base
    f = (f * f * (3.0 - 2.0 * f)).astype(np.float32)
    b = base.astype(np.int64)

    def fetch(di, dj, dk):
        i, j, k = b[:, 0] + di, b[:, 1] + dj, b[:, 2] + dk
        ok = (i >= 0) & (j >= 0) & (k >= 0) & (i < res[0]) & (j < res[1]) & (k < res[2])
        v = np.full(len(p), 100.0, np.float32)      # the kernel's out-of-range value
        v[ok] = grid[i[ok], j[ok], k[ok]]
        return v

    mix = lambda a, c, t: a + (c - a) * t
    c00 = mix(fetch(0, 0, 0), fetch(1, 0, 0), f[:, 0])
    c10 = mix(fetch(0, 1, 0), fetch(1, 1, 0), f[:, 0])
    c01 = mix(fetch(0, 0, 1), fetch(1, 0, 1), f[:, 0])
    c11 = mix(fetch(0, 1, 1), fetch(1, 1, 1), f[:, 0])
    out[inside] = mix(mix(c00, c10, f[:, 1]), mix(c01, c11, f[:, 1]), f[:, 2])
    return out


def _grid_values(scene, pts):
    return grid_values(scene.grid_store.array, scene.grid_bounds_min[None].to_numpy(),
                       scene.grid_bounds_max[None].to_numpy(), pts)


# Points per evaluation chunk: bounds the NumPy path's temporaries (a 256^3 bake is 16.7M points).
_CHUNK = 1 << 20


def _evaluate_points(scene, trees, idx, pts, backend, with_ids):
    """(distance, ids) of the objects' union at ``pts`` (n, 3): float32 distances
    (1e10 with no objects) and, with ``with_ids``, the index in ``scene.objects`` of the
    object with the lowest value (-1 where none)."""
    d = np.full(len(pts), 1e10, np.float32)
    ids = np.full(len(pts), -1, np.int32)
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
        from .ir import numpy_eval
        evaluate = lambda t, q: numpy_eval.evaluate(t, q)
    for t, i in zip(trees, idx):
        di = np.asarray(evaluate(t, pts), np.float32)
        better = di < d
        d = np.where(better, di, d)
        if with_ids:
            ids = np.where(better, i, ids)
    return d, ids


def sample_points(scene, points, backend="auto", with_ids=False):
    """The objects' union (``Scene.scene_sdf_with_id``) at each row of ``points``;
    ``(distance, ids)`` with ``with_ids``. None if the scene can't be sampled this way
    (an object with a Native part)."""
    got = _trees(scene)
    if got is None:
        return None
    pts = np.asarray(points, np.float64).reshape(-1, 3)
    d, ids = _evaluate_points(scene, *got, pts, backend, with_ids)
    return (d, ids) if with_ids else d


def sample_grid(scene, origin, step, shape, backend="auto", with_ids=False, rendered=False):
    """The scene's SDF on the grid ``origin + (i, j, k) * step``: the objects'
    union (``Scene.scene_sdf_with_id``), or with ``rendered=True`` the field
    as the renderer marches it (``Scene.rendered_sdf``), which includes the
    baked grid's edits (offset, shell, smoothen, booleans). With ``with_ids``
    also the index in ``scene.objects`` of the object with the lowest value
    at each sample (-1 where there is none); returns ``(distance, ids)``.
    None if the scene can't be sampled this way."""
    use_grid = rendered and scene.has_grid_edits
    if use_grid and (scene.has_analytic_objects or not int(scene.use_sdf_cache[None])):
        return None   # the renderer min()s the grid with an analytic layer there
    got = _trees(scene) if (not use_grid or with_ids) else ([], [])
    if got is None:
        return None
    trees, idx = got
    nx, ny, nz = (int(s) for s in shape)
    o = np.asarray(origin, np.float64)
    st = np.asarray(step, np.float64)
    ijk = np.stack(np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij"), -1)
    pts = o + ijk.reshape(-1, 3) * st
    if use_grid:
        d = _grid_values(scene, pts)
        ids = np.full(len(pts), -1, np.int32)
        if with_ids:
            ids = _evaluate_points(scene, trees, idx, pts, backend, True)[1]
    else:
        d = np.empty(len(pts), np.float32)
        ids = np.empty(len(pts), np.int32)
        for lo in range(0, len(pts), _CHUNK):
            d[lo:lo + _CHUNK], ids[lo:lo + _CHUNK] = _evaluate_points(
                scene, trees, idx, pts[lo:lo + _CHUNK], backend, with_ids)
    d = d.reshape(nx, ny, nz)
    return (d, ids.reshape(nx, ny, nz)) if with_ids else d
