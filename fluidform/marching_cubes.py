import collections
import contextlib
import itertools
import logging
import math
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import trimesh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from skimage import measure

from . import scene_sampling
from ._deprecation import renamed_argument
from .fluid_system import FluidSystem

log = logging.getLogger("fluidform")


def _array(v) -> np.ndarray:
    """A vector (a ``Vec``, tuple, array or anything with ``to_numpy()``) as float64."""
    return np.asarray(v.to_numpy() if hasattr(v, "to_numpy") else v, np.float64)


def _sampling_grid(scene, resolution, voxel=None):
    """Where to sample: (origin, step, shape). Cubic voxels, `resolution`
    samples along the longest axis (or voxels of side ``voxel``), over the
    scene's geometry.

    The bounds are the scene box's (the objects' own boxes, so tight on the
    part, issue #92), clipped to the build volume when there is one (it
    bounds unbounded objects such as infills), with 5% padding: marching
    cubes needs an outside sample past the last surface voxel to place the
    surface there. Sampling the whole build volume, as the build-volume
    path used to, spent most samples on empty space; a part a third of the
    volume's width got a third of the resolution.

    With grid edits pending the bounds are the baked grid's instead: an
    edit can move the surface past the objects' boxes (offset, shell), and
    the grid is the only place it exists. The grid may extend past the
    build volume (below the plate, #174), so it isn't clipped to it.
    """
    lo = hi = None
    scene._update_bounds()  # no-op if the scene box is current
    # The scene box holds disabled objects too (printed_only() just switches them
    # off), so when some are off, bound the enabled ones instead: exporting
    # one part of a wide scene shouldn't spend the resolution on the rest.
    # Fluids and unbounded objects (lattices) fall back to the scene box.
    # Grid edits (shell, offset, booleans) have their own bounds.
    live = [o for o in scene.objects if getattr(o, "enabled", True)]
    if scene.has_grid_edits:
        lo, hi = scene.grid_bounds()
    elif 0 < len(live) < len(scene.objects) and not any(isinstance(o, FluidSystem) for o in live):
        boxes = [scene._object_leaf_aabb(o) for o in live]
        if not any(unb for _, _, unb in boxes):
            lo = np.min([np.asarray(b[0], dtype=np.float64) for b in boxes], axis=0)
            hi = np.max([np.asarray(b[1], dtype=np.float64) for b in boxes], axis=0)
    if lo is None and scene.scene_aabb is not None:
        lo, hi = (np.asarray(v, np.float64) for v in scene.scene_aabb)
    # Not with grid edits: the grid is already bounded (build volume plus
    # the room an edit needed, issue #174), and a part on the plate that
    # was shelled or offset has wall below the plate.
    if scene.build_volume and not scene.has_grid_edits:
        c = _array(scene.build_volume.center_val)
        b = _array(scene.build_volume.bounds_val)
        lo = c - b if lo is None else np.maximum(lo, c - b)
        hi = c + b if hi is None else np.minimum(hi, c + b)
    if lo is None or np.any(hi <= lo):
        lo, hi = np.full(3, -50.0), np.full(3, 50.0)
    pad = (hi - lo) * 0.05
    lo, hi = lo - pad, hi + pad
    step = float(voxel) if voxel else float(np.max(hi - lo)) / (resolution - 1)
    shape = tuple(int(n) for n in np.maximum(np.ceil((hi - lo) / step).astype(int) + 1, 2))
    return lo.astype(np.float32), np.full(3, step, np.float32), shape


def _to_mesh(grid, origin, step):
    """Marching cubes at level 0, back in world space; None if no surface."""
    if not grid.flags.writeable:      # a SampledDomain's kept samples; skimage wants a writable buffer
        grid = grid.copy()
    try:
        verts, faces, normals, _ = measure.marching_cubes(grid, level=0.0)
    except ValueError:
        return None
    # process=False: Lewiner marching cubes already shares each vertex between the
    # cells that meet at it (exactly-zero samples included), so trimesh's merge
    # (sorting every vertex, about 60% of meshing time) never merged anything.
    return trimesh.Trimesh(vertices=verts * step + origin, faces=faces, vertex_normals=normals,
                           process=False)


_STL_RECORD = np.dtype([("normals", "<f4", (3,)), ("vertices", "<f4", (3, 3)), ("attributes", "<u2")])
_STL_CHUNK = 1 << 19                             # triangles per chunk of the STL writer


def _stl_records(v, f):
    """Binary STL records for faces ``f`` of vertices ``v``, with each face's
    normal computed exactly as trimesh computes ``face_normals`` (the cross
    product of two edges in float64, unitised; zero for a degenerate face)."""
    tri = v[f]
    e = tri[:, 1:] - tri[:, :2]
    c = np.cross(e[:, 0], e[:, 1])
    norm = np.sqrt(np.dot(c * c, [1.0, 1.0, 1.0]))
    valid = norm > trimesh.util.TOL_ZERO
    norm[valid] **= -1
    n = c * norm.reshape((-1, 1))
    n[~valid] = 0.0
    out = np.zeros(len(f), _STL_RECORD)
    out["normals"] = n
    out["vertices"] = tri
    return out


def _write_stl(mesh, path):
    """Write ``mesh`` as binary STL: the same bytes as trimesh's
    ``mesh.export(path)``, in about half the time. It works in chunks of
    faces, straight to the file, on a few threads (NumPy releases the GIL),
    and skips trimesh's cache, which hashes the whole mesh before it hands
    out the face normals."""
    v = np.asarray(mesh.vertices, np.float64).view(np.ndarray)
    f = np.asarray(mesh.faces, np.int64).view(np.ndarray)
    chunks = [f[lo:lo + _STL_CHUNK] for lo in range(0, len(f), _STL_CHUNK)]
    with open(path, "wb") as fp:
        fp.write(bytes(80) + len(f).to_bytes(4, "little"))     # empty header, face count
        if len(chunks) <= 1:
            for c in chunks:
                fp.write(_stl_records(v, c).view(np.uint8))
            return
        workers = min(4, os.cpu_count() or 1)
        with ThreadPoolExecutor(workers) as pool:
            pending = collections.deque()
            for c in chunks:
                pending.append(pool.submit(_stl_records, v, c))
                if len(pending) > 2 * workers:         # a few chunks in flight, in order
                    fp.write(pending.popleft().result().view(np.uint8))
            while pending:
                fp.write(pending.popleft().result().view(np.uint8))


def _export_mesh(mesh, path):
    """``mesh.export(path)``, with STL written by `_write_stl` (same bytes, faster)."""
    if str(path).lower().endswith(".stl"):
        _write_stl(mesh, path)
    else:
        mesh.export(path)                        # another format, by its extension, as trimesh picks


# Grids up to this many cells along every axis are meshed in one piece (as
# before #309); larger ones in blocks of BLOCK cells.
SINGLE_MAX = 256
BLOCK = 128


#: A wall or gap under this many samples across is partly lost by the mesh
#: (a sheet needs about 1.5 to keep its width).
THIN_SAMPLES = 1.5
#: Warn when more than this fraction of the grid's surface crossings bound one.
THIN_WARN = 0.10


def _thin_crossings(grid):
    """(thin, crossings): how many of the grid's sign changes between
    neighbouring samples bound a wall or a gap under `THIN_SAMPLES` samples
    across, and how many there are. Along each axis a run of one or two
    samples of one sign between samples of the other is measured from where
    the field crosses zero on either side (linear between samples)."""
    g = np.asarray(grid)
    inside = g < 0
    thin = crossings = 0
    for axis in range(3):
        a = np.moveaxis(g, axis, 0)
        d = np.moveaxis(inside, axis, 0)
        d = d[1:] != d[:-1]                        # d[i]: a crossing between samples i and i + 1
        crossings += int(np.count_nonzero(d))
        for run in (1, 2):                         # samples i + 1 .. i + run lie between two crossings
            if len(d) <= run:
                continue
            ends = d[:-run] & d[run:]
            if run == 2:
                ends &= ~d[1:-1]
            i = np.nonzero(ends)
            if not len(i[0]):
                continue
            lo, first = np.abs(a[:-run - 1][i]), np.abs(a[1:len(a) - run][i])
            last, hi = np.abs(a[run:-1][i]), np.abs(a[run + 1:][i])
            across = (run - 1) + first / np.maximum(first + lo, 1e-30) + last / np.maximum(last + hi, 1e-30)
            thin += 2 * int(np.count_nonzero(across < THIN_SAMPLES))
    return thin, crossings


def _warn_thin(counts, st):
    thin, crossings = counts
    if crossings and thin > THIN_WARN * crossings:
        log.warning(f"[MarchingCubes] WARNING: about {round(100 * thin / crossings)}% of the surface is on walls or gaps "
                    f"under {THIN_SAMPLES} samples across at this spacing ({st:.3g} mm), and the mesh loses part of "
                    f"them. Sample finer: voxel={0.5 * st:.3g} or less.")


def _trilinear(grid, origin, step):
    """``f(points)``: the grid's value at world points, trilinear (clamped to the grid)."""
    from .ir.grids import trilerp
    g = np.asarray(grid, np.float32)
    o = np.asarray(origin, np.float64)
    st = float(np.asarray(step, np.float64).ravel()[0])
    hi = np.array(g.shape) - 2

    def f(pts):
        x = (np.asarray(pts, np.float64) - o) / st
        i = np.clip(np.floor(x).astype(np.int64), 0, hi)
        a, b, c = i[:, 0], i[:, 1], i[:, 2]
        return trilerp(lambda di, dj, dk: g[a + di, b + dj, c + dk].astype(np.float64), np.clip(x - i, 0.0, 1.0))
    return f


def _simplified(mesh, tolerance, grid, origin, step):
    """``mesh`` simplified to ``tolerance`` against the grid's surface."""
    from .mesh_simplify import simplify
    v, f, _ = simplify(mesh.vertices, mesh.faces, tolerance, distance=_trilinear(grid, origin, step))
    return trimesh.Trimesh(vertices=v, faces=f, process=False)


METHODS = ("marching_cubes", "dual_contouring")


def _check_method(method):
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    return method


def _dual_contour(sample, count, origin, st, shape, tolerance, fields):
    """`_mesh_fields` by dual contouring (`dual_contouring`): ``fields[k]``
    is field k at any points, or None for the sampled grid's trilinear value.
    Large grids go in blocks that overlap by two cells and weld by vertex key."""
    from . import dual_contouring as dc
    cells = np.array(shape) - 1
    pieces = [[] for _ in range(count)]
    thin = np.zeros((count, 2), np.int64)          # (thin, crossings) per field; blocks count their overlap twice

    def add(k, grid, lo, own):
        thin[k] += _thin_crossings(grid)
        o = origin + lo * st
        field = fields[k] or _trilinear(grid, o, st)
        piece = dc.contour(grid, origin, st, field, lo, own, cells)
        if piece is None:
            return
        v, f, key = piece
        if tolerance:
            from .mesh_simplify import simplify
            # The blocks' borders are open here, so their vertices never move.
            v, f, kept = simplify(v, f, tolerance, distance=field)
            key = key[kept]
        pieces[k].append((v, f, key))

    if np.all(cells <= SINGLE_MAX):
        for k, grid in enumerate(sample(origin, np.full(3, st, np.float32), shape)):
            add(k, grid, np.zeros(3, np.int64), None)
    else:
        nb = -(-cells // BLOCK)
        coarse = sample(origin, np.full(3, st * BLOCK, np.float32), tuple(int(n) + 1 for n in nb))
        reach = BLOCK * st * math.sqrt(3.0)
        for b in itertools.product(*(range(int(n)) for n in nb)):
            near = [float(np.abs(c[tuple(slice(i, i + 2) for i in b)]).min()) <= reach for c in coarse]
            if not any(near):
                continue                           # no surface can reach this block (SDFs are lower bounds)
            own = np.array(b) * BLOCK
            end = np.minimum(own + BLOCK, cells + 1)
            lo = np.maximum(own - 2, 0)
            n = np.minimum(own + BLOCK + 2, cells + 1) - lo
            grids = sample(origin + lo * st, np.full(3, st, np.float32), tuple(int(i) for i in n))
            for k, grid in enumerate(grids):
                if near[k]:
                    add(k, grid, lo, (own, end))
    for counts in thin:
        _warn_thin(counts, st)
    out = []
    for parts in pieces:
        if not parts:
            out.append(None)
            continue
        v, f = parts[0][:2] if len(parts) == 1 else dc.weld(parts)
        out.append(trimesh.Trimesh(vertices=v, faces=f, process=False))
    return out


def _scene_fields(scene, groups=(None,)):
    """The field of each group of object indices (None: every object) at any
    points; None where grid edits are pending, as those exist only sampled.
    On the GPU whatever the batch size, where there is one: in NumPy a shape
    of many parts takes minutes, and all blocks should get the same numbers."""
    if scene.has_grid_edits:
        return [None] * len(groups)
    try:
        from .ir import wgsl_run
        backend = "wgsl" if wgsl_run.available() else "numpy"
    except Exception:
        backend = "numpy"

    def make(only):
        trees, idx = scene_sampling._trees(scene, only)

        def field(p):
            nonlocal backend
            try:
                return scene_sampling._evaluate_points(scene, trees, idx, p, backend, False)[0]
            except Exception:
                if backend == "numpy":
                    raise
                backend = "numpy"                  # a shape the GPU can't run
                return field(p)
        return field
    return [make(g if g is None else set(g)) for g in groups]


def _mesh_fields(sample, count, origin, step, shape, tolerance=None, method="marching_cubes", fields=None):
    """Mesh ``count`` fields over one grid: ``sample(origin, step, shape)``
    returns a list of ``count`` grids. One piece when the grid is small
    (exactly as before #309); otherwise in blocks of BLOCK cells, skipping
    blocks a coarse pass shows no surface can reach, and welding the blocks
    at their seams, so memory follows the block, not the part. With
    ``tolerance`` each piece is simplified against its own sampled grid
    (`mesh_simplify`), its seam vertices fixed so the blocks still meet.
    ``method`` "dual_contouring" keeps sharp edges, reading ``fields`` (a
    function of points per field, or None for the sampled one) between samples.
    Returns a list of ``count`` trimesh meshes (None where there's no surface)."""
    origin = np.asarray(origin, np.float64)
    st = float(np.asarray(step, np.float64).ravel()[0])
    shape = tuple(int(n) for n in shape)
    if _check_method(method) == "dual_contouring":
        return _dual_contour(sample, count, origin, st, shape, tolerance, fields or [None] * count)
    cells = np.array(shape) - 1
    if np.all(cells <= SINGLE_MAX):
        grids = sample(origin, np.full(3, st, np.float32), shape)
        out = []
        for grid in grids:
            _warn_thin(_thin_crossings(grid), st)
            mesh = _to_mesh(grid, origin.astype(np.float32), np.full(3, st, np.float32))
            if mesh is not None and tolerance:
                mesh = _simplified(mesh, tolerance, grid, origin, st)
            out.append(mesh)
        return out

    nb = -(-cells // BLOCK)
    coarse = sample(origin, np.full(3, st * BLOCK, np.float32), tuple(int(n) + 1 for n in nb))
    reach = BLOCK * st * math.sqrt(3.0)
    pieces = [[] for _ in range(count)]            # (vertices, faces, keys) per field
    thin = np.zeros((count, 2), np.int64)          # (thin, crossings) per field
    total = int(np.prod(nb))
    meshed = 0
    for bi, bj, bk in itertools.product(*(range(int(n)) for n in nb)):
        lo = np.array([bi, bj, bk]) * BLOCK
        hi = np.minimum(lo + BLOCK, cells)
        near = [float(np.abs(c[bi:bi + 2, bj:bj + 2, bk:bk + 2]).min()) <= reach for c in coarse]
        if not any(near):
            continue                               # no surface can reach this block (SDFs are lower bounds)
        meshed += 1
        b_origin = origin + lo * st
        grids = sample(b_origin, np.full(3, st, np.float32), tuple(int(n) for n in hi - lo + 1))
        for k, grid in enumerate(grids):
            if not near[k]:
                continue
            thin[k] += _thin_crossings(grid)
            # A value at or near zero puts vertices on or next to a sample, where
            # marching cubes makes several almost at one point (and the weld
            # below could join the wrong ones); push it a thousandth of a cell
            # off zero, keeping its sign, so distinct vertices stay apart.
            eps = np.float32(1e-3 * st)
            grid = np.where(np.abs(grid) < eps, np.where(grid < 0, -eps, eps), grid)
            try:
                verts, faces, _, _ = measure.marching_cubes(grid, level=0.0)
            except ValueError:
                continue
            local = verts.astype(np.float64)
            # Seam vertices lie on a face of the block, where their coordinate
            # is exactly 0 or the block's size; both blocks that share the face
            # compute them from the same samples (to the last few bits).
            seam = ((local == 0) | (local == (hi - lo))).any(axis=1)
            g = local + lo
            world = origin + g * st
            if tolerance:
                from .mesh_simplify import simplify
                world, faces, kept = simplify(world, faces, tolerance, distance=_trilinear(grid, b_origin, st))
                g, seam = g[kept], seam[kept]          # seam vertices never move
            pieces[k].append((world, np.asarray(faces, np.int64), g, seam, len(pieces[k])))
        if meshed % 20 == 0:
            log.info(f"[MarchingCubes] {meshed} blocks meshed (of up to {total})")
    log.info(f"[MarchingCubes] Meshed {meshed} of {total} blocks of {BLOCK} cells")
    for counts in thin:
        _warn_thin(counts, st)

    out = []
    for parts in pieces:
        if not parts:
            out.append(None)
            continue
        offsets = np.cumsum([0] + [len(p[0]) for p in parts])
        world = np.concatenate([p[0] for p in parts])
        g = np.concatenate([p[2] for p in parts])
        seam = np.concatenate([p[3] for p in parts])
        block = np.concatenate([np.full(len(p[0]), p[4]) for p in parts])
        # Weld: seam vertices of different blocks within 1e-4 of a cell of each
        # other are one vertex; the rest stay as they are.
        ids = np.empty(len(world), np.int64)
        s_idx = np.flatnonzero(seam)
        pairs = cKDTree(g[s_idx]).query_pairs(1e-4, output_type="ndarray")
        pairs = pairs[block[s_idx[pairs[:, 0]]] != block[s_idx[pairs[:, 1]]]]
        graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(s_idx),) * 2)
        n_seam, label = connected_components(graph, directed=False)
        ids[s_idx] = label
        first = np.zeros(n_seam, np.int64)
        first[label[::-1]] = s_idx[::-1]               # one vertex per welded group
        inner = np.flatnonzero(~seam)
        ids[inner] = n_seam + np.arange(len(inner))
        verts = np.concatenate([world[first], world[inner]])
        faces = ids[np.concatenate([p[1] + o for p, o in zip(parts, offsets[:-1])])]
        mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
        out.append(mesh)
    return out


def _mesh_settings(tolerance, voxel, method="marching_cubes") -> dict:
    """The meshing settings a build record keeps, when they're set (records
    from before #309 stay as they were). With a tolerance, also where
    simplification stops (`mesh_simplify.stopping`), so the record rebuilds
    the same mesh if the default changes."""
    out = {}
    if tolerance:
        from .mesh_simplify import current_min_fraction
        out["tolerance"] = float(tolerance)
        out["simplify_min_fraction"] = current_min_fraction()
    if voxel:
        out["voxel"] = float(voxel)
    if method != "marching_cubes":
        out["method"] = method
    return out


def _material_groups(objects) -> dict:
    """Object indices grouped by colour (rounded to 2 dp), in first-seen order."""
    from collections import defaultdict
    groups = defaultdict(list)
    for idx, obj in objects:
        groups[tuple(np.round(_array(obj.material.color), 2))].append(idx)
    return dict(groups)


def _lattice(scene, resolution, voxel, printed_only, domain):
    """``(origin, step, shape, sample_grid)`` for an export: the domain's grid
    and kept samples when one is given, otherwise a fresh grid sampled directly.
    ``sample_grid(origin, step, shape, **kw)`` is ``scene_sampling.sample_grid``
    on ``scene``."""
    if domain is None:
        origin, step, shape = _sampling_grid(scene, resolution, voxel)
        return origin, step, shape, lambda o, st, shp, **kw: scene_sampling.sample_grid(scene, o, st, shp, **kw)
    if domain.scene is not scene:
        raise ValueError("this SampledDomain was sampled from another scene")
    if bool(printed_only) != domain.printed_only:
        raise ValueError(f"printed_only={bool(printed_only)} here, but the SampledDomain was made with "
                         f"printed_only={domain.printed_only}: they must agree")
    return (*domain.lattice, domain.sample)


def _group_sampler(scene, groups, sample_grid):
    """``sample(origin, step, shape)`` for multi-material meshing: each
    group's SDF, the union (minimum) of its objects'. With grid edits pending,
    each group gets the part of the edited grid nearer its objects than any
    other group's (the edits aren't per object, so they're shared out by
    distance: half the gap to the nearest other group's SDF is negative on
    its side of the bisector). ``sample_grid``: from ``_lattice``."""
    def sample(origin, step, shape):
        fields = [sample_grid(origin, step, shape, only=set(ix)) for ix in groups.values()]
        if not scene.has_grid_edits:
            return fields
        edited = sample_grid(origin, step, shape, rendered=True)
        out = []
        for k, own in enumerate(fields):
            others = [g for n, g in enumerate(fields) if n != k]
            out.append(np.maximum(edited, (own - np.minimum.reduce(others)) * 0.5) if others else edited)
        return out
    return sample


class MarchingCubes:
    """Meshes a scene's surface by marching cubes. Its methods are called on the class.

    Example:
        ```python
        MarchingCubes.export_sdf_to_stl(scene, "part.stl", resolution=256)
        ```
    """
    @staticmethod
    def mesh_scene(scene, resolution=128, printed_only=False, tolerance=None, voxel=None, domain=None,
                   method="marching_cubes"):
        """The Scene's isosurface as a ``trimesh.Trimesh`` (outward normals),
        without writing a file; None if there is no surface in its bounds.
        Same sampling as export_sdf_to_stl, which writes this mesh.

        ``voxel`` (mm) sets the sample spacing instead of ``resolution``.
        Grids over 256 cells along an axis are meshed in blocks (memory
        follows the block, and blocks no surface reaches are skipped).
        ``tolerance`` (mm) simplifies the mesh: edges collapse while the
        surface stays within it of the sampled SDF (`mesh_simplify`).
        ``domain`` (a ``SampledDomain`` of this scene) gives the grid and
        keeps the samples, so several exports sample once; ``resolution``
        and ``voxel`` are then the domain's.
        ``method``: "marching_cubes", or "dual_contouring" (experimental) to
        keep sharp edges and corners (`dual_contouring`)."""
        _check_method(method)
        with scene.printed_only() if printed_only else contextlib.nullcontext():
            origin, step, shape, sample_grid = _lattice(scene, resolution, voxel, printed_only, domain)
            sample = lambda o, st, shp: [sample_grid(o, st, shp, rendered=True)]  # noqa: E731
            return _mesh_fields(sample, 1, origin, step, shape, tolerance, method,
                                _scene_fields(scene) if method == "dual_contouring" else None)[0]

    @staticmethod
    @renamed_argument("filename", "path")
    def export_sdf_to_stl(scene, path, resolution=128, printed_only=False, record=False,
                          tolerance=None, voxel=None, domain=None,
                          method="marching_cubes"):
        """Extract an isosurface from the Scene's SDF and save to STL.

        Parameters
        ----------
        scene      : Scene — FluidForm scene with a compiled SDF.
        path   : str   — output path, e.g. ``"output.stl"``.
        resolution : int   — samples along the geometry's longest axis
                             (default 128); the voxels are cubic. Higher
                             values give finer surface detail at O(resolution³)
                             memory and time. Recommended: 64 (draft),
                             128 (standard), 256 (high), 512 (very high).
        printed_only : bool — leave out objects with ``printed = False``
                             (see ``Scene.printed_only``), e.g. fluids.
        record     : bool or str — also write a build record (``fluidform.build_record``):
                             True for ``<path>.build.json``, or a path.
        tolerance  : float — simplify the mesh to this many mm off the
                             sampled surface (default None: every marching-cubes
                             triangle). Flat and gently curved regions thin out,
                             tight curves keep their triangles.
        voxel      : float — sample spacing in mm, instead of ``resolution``
                             (e.g. ``voxel=0.05`` for print resolution). Large
                             grids are meshed in blocks.
        domain     : SampledDomain — a grid of this scene and the samples
                             already taken on it (``fluidform.SampledDomain``).
                             Exports given the same domain sample the scene
                             once between them. ``resolution`` and ``voxel``
                             are then the domain's.
        method     : str   — "marching_cubes" (default), or "dual_contouring"
                             (experimental) to keep sharp edges and corners.

        Returns
        -------
        trimesh.Trimesh or None
            The mesh written, or None if the scene has no surface in its bounds.

        Notes
        -----
        Grid edits (``Scene.shell``, ``offset``, ``bool_*``, filters) are
        exported: while any are pending the mesh comes from the baked grid,
        as rendered, rather than the objects (issue #99).
        """
        if domain is not None:
            resolution, voxel = domain.resolution, domain.voxel
        log.info(f"[MarchingCubes] Exporting '{path}' at resolution={resolution} …")
        mesh = MarchingCubes.mesh_scene(scene, resolution, printed_only, tolerance, voxel, domain, method)
        if mesh is None:
            log.warning("[MarchingCubes] Nothing exported: no isosurface found at level 0.0.")
            return None
        _export_mesh(mesh, path)
        log.info(f"[MarchingCubes] Exported {len(mesh.faces):,} triangles → {path}")
        if record:
            from .build_record import record_export
            import os
            record_export(scene, [path], dict({"kind": "stl", "file": os.path.basename(path),
                                                   "resolution": int(resolution), "printed_only": bool(printed_only)},
                                                  **_mesh_settings(tolerance, voxel, method)),
                          record)
        return mesh

    @staticmethod
    @renamed_argument("base_filename", "path")
    def export_multi_material_stl(scene, path, resolution=128, printed_only=False, record=False,
                                  tolerance=None, voxel=None, domain=None,
                                  method="marching_cubes"):
        """Export one STL mesh per material in the scene.

        Each object's SDF is sampled individually and meshed separately,
        giving a per-material file suitable for multi-material 3D printing
        slicers (e.g. PrusaSlicer MMU, Bambu AMS). Objects sharing a
        colour (rounded to 2 dp) share a file.

        Parameters
        ----------
        scene         : Scene — FluidForm scene with a compiled SDF.
        path : str   — base path without extension,
                                e.g. ``"output/part"``.  Files are written as
                                ``part_mat0.stl``, ``part_mat1.stl``, …
        resolution    : int   — samples along the longest axis (default 128);
                                cubic voxels.
        printed_only  : bool  — leave out objects with ``printed = False``.
        record        : bool or str — also write one build record for every
                                file (``fluidform.build_record``): True for
                                ``<path>.build.json``, or a path.
        tolerance, voxel, domain, method : as for ``export_sdf_to_stl``.

        Notes
        -----
        With grid edits pending, each group gets the part of the edited grid
        nearer its objects than any other group's (the edits aren't per
        object, so they're shared out by distance).

        Returns
        -------
        list[str] — paths of written STL files.
        """
        objects = [(i, o) for i, o in enumerate(scene.objects)
                   if not printed_only or getattr(o, "printed", True)]
        if not objects:
            log.warning("[MarchingCubes] No objects to export.")
            return []

        groups = _material_groups(objects)
        if domain is not None:
            resolution, voxel = domain.resolution, domain.voxel
        with scene.printed_only() if printed_only else contextlib.nullcontext():
            origin, step, shape, sample_grid = _lattice(scene, resolution, voxel, printed_only, domain)
            log.info(f"[MarchingCubes] Multi-material export: {len(groups)} material group(s), "
                  f"resolution={resolution}")
            meshes = _mesh_fields(_group_sampler(scene, groups, sample_grid), len(groups), origin, step, shape,
                                  tolerance, method,
                                  _scene_fields(scene, groups.values()) if method == "dual_contouring" else None)
            written = []
            for mat_idx, (color_key, mesh) in enumerate(zip(groups, meshes)):
                if mesh is None:
                    log.info(f"  [mat {mat_idx}] no isosurface — skipping.")
                    continue
                out = f"{path}_mat{mat_idx}.stl"
                _export_mesh(mesh, out)
                log.info(f"  [mat {mat_idx}] colour={color_key} — {len(mesh.faces):,} triangles → {out}")
                written.append(out)

        log.info(f"[MarchingCubes] Done — {len(written)} file(s) written.")
        if record:
            from .build_record import record_export
            record_export(scene, written, dict({"kind": "stl-multi", "base": os.path.basename(str(path)),
                                                "resolution": int(resolution), "printed_only": bool(printed_only)},
                                               **_mesh_settings(tolerance, voxel, method)),
                          record)
        return written

    @staticmethod
    @renamed_argument("filename", "path")
    def export_3mf(scene, path, resolution=128, printed_only=False, record=False,
                   tolerance=None, voxel=None, z_up=True, domain=None, method="marching_cubes"):
        """Export the scene as a 3MF file: one mesh object per material
        (objects sharing a colour, rounded to 2 dp, share one), each with its
        colour, in millimetres.

        3MF keeps the unit and the colours, and stores indexed, compressed
        meshes, so a large part is a fraction of its STL's size. Slicers
        (PrusaSlicer, Bambu Studio, Cura) open it as one part per object.

        Parameters
        ----------
        scene, path, resolution, printed_only, tolerance, voxel, domain, method :
            as for ``export_sdf_to_stl`` (``path`` e.g. ``"part.3mf"``).
        record : bool or str — also write a build record: True for
                 ``<path>.build.json``, or a path.
        z_up   : bool — turn the parts to stand Z-up, as 3MF's build plate
                 expects (FluidForm is Y-up; default True).

        Returns
        -------
        str or None — the path written, or None if there was no surface.
        """
        from .threemf import write_3mf
        objects = [(i, o) for i, o in enumerate(scene.objects)
                   if getattr(o, "enabled", True) and (not printed_only or getattr(o, "printed", True))]
        if not objects:
            log.warning("[MarchingCubes] No objects to export.")
            return None
        groups = _material_groups(objects)
        if domain is not None:
            resolution, voxel = domain.resolution, domain.voxel
        with scene.printed_only() if printed_only else contextlib.nullcontext():
            origin, step, shape, sample_grid = _lattice(scene, resolution, voxel, printed_only, domain)
            meshes = _mesh_fields(_group_sampler(scene, groups, sample_grid), len(groups), origin, step, shape,
                                  tolerance, method,
                                  _scene_fields(scene, groups.values()) if method == "dual_contouring" else None)
        parts = []
        for k, ((color, idx), mesh) in enumerate(zip(groups.items(), meshes)):
            if mesh is None:
                continue
            names = [getattr(scene.objects[i], "name", None) for i in idx]
            names = [n for n in names if n]
            label = names[0] if len(names) == 1 else (", ".join(names[:3]) + (" …" if len(names) > 3 else "")
                                                      if names else f"Material {k}")
            parts.append((label, mesh, color))
        if not parts:
            log.warning("[MarchingCubes] Nothing exported: no isosurface found at level 0.0.")
            return None
        write_3mf(path, parts, z_up=z_up, name=getattr(scene, "name", None) or "FluidForm")
        log.info(f"[MarchingCubes] Exported {len(parts)} object(s), "
                 f"{sum(len(m.faces) for _, m, _ in parts):,} triangles → {path}")
        if record:
            from .build_record import record_export
            import os
            record_export(scene, [path], dict({"kind": "3mf", "file": os.path.basename(path),
                                                   "resolution": int(resolution), "printed_only": bool(printed_only),
                                                   "z_up": bool(z_up)}, **_mesh_settings(tolerance, voxel, method)),
                          record)
        return str(path)
