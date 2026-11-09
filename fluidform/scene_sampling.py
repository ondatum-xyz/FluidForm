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
    """The IR trees of the scene's SDF objects, or None if any can't be used."""
    from .ir import nodes as n
    if scene.has_grid_edits:
        return None
    trees = []
    for obj in scene.objects:
        if isinstance(obj, References) or not getattr(obj, "enabled", True):
            continue
        tree = obj.to_ir()
        if any(isinstance(nd, n.Native) for nd in n.walk(tree)):
            return None
        trees.append(tree)
    return trees


def sample_grid(scene, origin, step, shape, backend="auto"):
    trees = _trees(scene)
    if trees is None:
        return None
    nx, ny, nz = (int(s) for s in shape)
    o = np.asarray(origin, np.float64)
    s = np.asarray(step, np.float64)
    ijk = np.stack(np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij"), -1)
    pts = (o + ijk.reshape(-1, 3) * s)
    if not trees:
        return np.full(shape, 1e10, np.float32)
    use_wgsl = backend == "wgsl" or (backend == "auto" and len(pts) >= _WGSL_MIN_SAMPLES)
    if use_wgsl:
        try:
            from .ir import wgsl_run
            if wgsl_run.available():
                # Per object, not WgslScene.evaluate: its BVH pruning by box distance
                # is exact only outside the solid (inside overlapping objects it
                # reports 0, not the negative depth), which meshing needs.
                d = np.full(len(pts), 1e10, np.float32)
                for t in trees:
                    d = np.minimum(d, wgsl_run.compile(t).evaluate(pts))
                return d.reshape(nx, ny, nz).astype(np.float32)
        except Exception:
            if backend == "wgsl":
                raise
    from .ir import numpy_eval
    d = np.full(len(pts), 1e10)
    for t in trees:
        d = np.minimum(d, numpy_eval.evaluate(t, pts))
    return d.reshape(nx, ny, nz).astype(np.float32)
