"""Sample a Scene's SDF on a regular grid without Taichi (stage 2 of
Docs/plans/taichi_removal.md).

`sample_grid(scene, origin, step, shape)` returns the scene's signed distance
(the union of its non-reference objects, as `Scene.scene_sdf_with_id` computes
it) on a (nx, ny, nz) float32 grid, through the IR on NumPy or WGSL, or None
when the scene can't be described that way: grid edits pending, or an object
with a Native part (a user direct_sdf class, or routing switched off). Callers then use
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
    from .ir import nodes as n
    if scene.has_grid_edits:
        return None
    trees, idx = [], []
    for i, obj in enumerate(scene.objects):
        if isinstance(obj, References) or not getattr(obj, "enabled", True):
            continue
        tree = obj.to_ir()
        if any(isinstance(nd, n.Native) for nd in n.walk(tree)):
            return None
        trees.append(tree)
        idx.append(i)
    return trees, idx


def sample_grid(scene, origin, step, shape, backend="auto", with_ids=False):
    """The scene's SDF on the grid ``origin + (i, j, k) * step``. With
    ``with_ids`` also the index in ``scene.objects`` of the object with the
    lowest value at each sample (-1 where there is none); returns
    ``(distance, ids)``. None if the scene can't be sampled this way."""
    got = _trees(scene)
    if got is None:
        return None
    trees, idx = got
    nx, ny, nz = (int(s) for s in shape)
    o = np.asarray(origin, np.float64)
    st = np.asarray(step, np.float64)
    ijk = np.stack(np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij"), -1)
    pts = o + ijk.reshape(-1, 3) * st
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
                evaluate = lambda t: wgsl_run.compile(t).evaluate(pts)
        except Exception:
            if backend == "wgsl":
                raise
    if evaluate is None:
        from .ir import numpy_eval
        evaluate = lambda t: numpy_eval.evaluate(t, pts)
    for t, i in zip(trees, idx):
        di = np.asarray(evaluate(t), np.float32)
        better = di < d
        d = np.where(better, di, d)
        if with_ids:
            ids = np.where(better, i, ids)
    d = d.reshape(nx, ny, nz)
    return (d, ids.reshape(nx, ny, nz)) if with_ids else d
