"""Sampled data the grid-backed primitives carry into the IR.

``Polyhedron``, ``Spline``, ``Sweep``, ``LineSegments`` and ``RevolutionSolid``
bake their shape into a 3-D grid of distances (and a convex polyhedron also
keeps its bounding planes). A :class:`Grid` holds that data for a
:class:`~fluidform.ir.nodes.GridSDF` node.

A Grid compares and hashes by identity: it sits in the node's STATIC fields,
so one grid is one structure (the generated code reads that grid), while the
grid's placement (corner, scale, extent) stays an ordinary PARAM.
"""
from __future__ import annotations

import numpy as np


class Grid:
    """Distance samples ``(nx, ny, nz)`` in C order, from a Taichi field
    (read when needed, so a re-bake in place is seen) or a NumPy array, plus
    optional bounding ``planes`` ``(n, 4)`` rows ``(nx, ny, nz, d)`` for
    ``n . p - d``."""

    def __init__(self, field=None, array=None, planes=None, plane_fields=None):
        if (field is None) == (array is None):
            raise ValueError("give a field or an array")
        self.field = field
        self._array = None if array is None else np.ascontiguousarray(array, dtype=np.float32)
        self.shape = tuple(int(s) for s in (field.shape if field is not None else self._array.shape))
        if len(self.shape) != 3:
            raise ValueError("a grid is 3-D")
        self.planes = None if planes is None else np.ascontiguousarray(planes, dtype=np.float32).reshape(-1, 4)
        self._ti_field = field
        self._plane_fields = plane_fields  # (normals vec3 field, dists field) of the source object
        self._bounds_cache: dict = {}

    def array(self) -> np.ndarray:
        return self.field.to_numpy() if self.field is not None else self._array

    @property
    def n_planes(self) -> int:
        return 0 if self.planes is None else len(self.planes)

    def taichi_field(self):
        """The samples as a Taichi field (the source field itself if there is one)."""
        if self._ti_field is None:
            import taichi as ti
            self._ti_field = ti.field(ti.f32, shape=self.shape)
            self._ti_field.from_numpy(self._array)
        return self._ti_field

    def plane_fields(self):
        """(normals, dists) as Taichi fields: the source object's own, or new
        ones (created in Python scope, so call this before a kernel traces)."""
        if self._plane_fields is None:
            import taichi as ti
            nf = ti.Vector.field(3, ti.f32, shape=max(self.n_planes, 1))
            df = ti.field(ti.f32, shape=max(self.n_planes, 1))
            if self.n_planes:
                nf.from_numpy(self.planes[:, :3])
                df.from_numpy(self.planes[:, 3])
            self._plane_fields = (nf, df)
        return self._plane_fields

    def __repr__(self):
        return f"Grid{self.shape}" + (f"+{self.n_planes} planes" if self.n_planes else "")


class Volume:
    """A scalar field on a regular grid for :class:`~fluidform.ir.nodes.FieldThickness`
    and :class:`~fluidform.ir.nodes.FieldBlend`: ``field.PointCloudField``'s
    density, ``(nx, ny, nz)`` samples at the cell centres of its box, read when
    needed (``update_field`` changes them in place). Compares and hashes by
    identity, like :class:`Grid`."""

    def __init__(self, field=None, array=None):
        if (field is None) == (array is None):
            raise ValueError("give a field or an array")
        self.field = field
        self._array = None if array is None else np.ascontiguousarray(array, dtype=np.float32)
        self.shape = tuple(int(s) for s in (field.shape if field is not None else self._array.shape))
        if len(self.shape) != 3:
            raise ValueError("a volume is 3-D")

    def array(self) -> np.ndarray:
        return self.field.to_numpy() if self.field is not None else self._array

    def taichi_field(self):
        if self.field is None:
            import taichi as ti
            self.field = ti.field(ti.f32, shape=self.shape)
            self.field.from_numpy(self._array)
        return self.field

    def __repr__(self):
        return f"Volume{self.shape}"


def sample_volume(arr, lo, hi, p):
    """``PointCloudField.sample`` on NumPy: the volume ``arr`` over ``lo..hi`` at each
    row of ``p``, smoothstep-trilinear between cell centres, zero past its edge."""
    arr = np.asarray(arr, np.float64)
    res = np.array(arr.shape)
    lo, hi = np.asarray(lo, np.float64), np.asarray(hi, np.float64)
    pg = (p - lo) / (hi - lo) * res - 0.5
    base = np.floor(pg).astype(np.int64)
    f = pg - base
    f = f * f * (3.0 - 2.0 * f)

    def fetch(di, dj, dk):
        i, j, k = base[:, 0] + di, base[:, 1] + dj, base[:, 2] + dk
        ok = (i >= 0) & (j >= 0) & (k >= 0) & (i < res[0]) & (j < res[1]) & (k < res[2])
        v = np.zeros(len(p))
        v[ok] = arr[i[ok], j[ok], k[ok]]
        return v

    mix = lambda a, b, t: a + (b - a) * t
    c00 = mix(fetch(0, 0, 0), fetch(1, 0, 0), f[:, 0])
    c10 = mix(fetch(0, 1, 0), fetch(1, 1, 0), f[:, 0])
    c01 = mix(fetch(0, 0, 1), fetch(1, 0, 1), f[:, 0])
    c11 = mix(fetch(0, 1, 1), fetch(1, 1, 1), f[:, 0])
    return mix(mix(c00, c10, f[:, 1]), mix(c01, c11, f[:, 1]), f[:, 2])


class Cloud:
    """A changing point list for a :class:`~fluidform.ir.nodes.PointSet`: the
    Taichi ``points`` field (``max_points`` rows) and the ``count`` field
    holding how many are live. Compares and hashes by identity, so one cloud
    is one structure; its contents are read when needed, never baked, so an
    edit (``add_points``, ``clear``, ``load_from_numpy``) needs no recompile.
    WGSL keeps a fixed-capacity copy in the parameter buffer, refreshed by
    ``WgslScene.refresh()`` / ``WgslProgram.refresh()``."""

    def __init__(self, points, count, capacity):
        self.points = points
        self.count_field = count
        self.capacity = int(capacity)
        self._extent_cache = None

    def array(self) -> np.ndarray:
        """The live points, shape (count, 3)."""
        return self.points.to_numpy()[:int(self.count_field[None])].astype(np.float64)

    def packed(self) -> np.ndarray:
        """``[count, x0, y0, z0, ...]`` padded to the capacity, float32: the WGSL layout."""
        pts = self.array()
        out = np.zeros(1 + 3 * self.capacity, np.float32)
        out[0] = len(pts)
        out[1:1 + 3 * len(pts)] = pts.ravel()
        return out

    def hash_size(self, cells: int) -> int:
        return 5 + cells ** 3 + 1 + 3 * self.capacity

    def packed_hash(self, cells: int, cutoff: float) -> np.ndarray:
        """The points binned into a ``cells`` x ``cells`` x ``cells`` grid, in a
        fixed-size float32 layout: ``[count, lo(3), cell size, cell starts
        (cells^3 + 1), x0, y0, z0, ...]`` with the points sorted by cell. The
        cell size is at least ``cutoff`` and at least what makes the grid
        span the points' box, so every point has a cell."""
        if self.capacity >= 1 << 24:
            raise ValueError("a hashed cloud holds fewer than 2^24 points")
        pts = self.array()
        out = np.zeros(self.hash_size(cells), np.float32)
        out[0] = len(pts)
        out[4] = max(float(cutoff), 1e-6)
        if len(pts) == 0:
            return out
        lo = pts.min(axis=0)
        size = max(float(cutoff), float((pts.max(axis=0) - lo).max()) / max(cells - 1, 1), 1e-6)
        idx = np.clip(np.floor((pts - lo) / size).astype(np.int64), 0, cells - 1)
        cell = idx[:, 0] + cells * (idx[:, 1] + cells * idx[:, 2])
        order = np.argsort(cell, kind="stable")
        starts = np.concatenate([[0], np.cumsum(np.bincount(cell, minlength=cells ** 3))])
        out[1:4] = lo
        out[4] = size
        out[5:5 + cells ** 3 + 1] = starts
        at = 5 + cells ** 3 + 1
        out[at:at + 3 * len(pts)] = pts[order].ravel()
        return out

    def extent(self):
        """(lo, hi) of the live points, None when empty. Reading a field only
        works in Python scope; inside a kernel trace the last value read is
        returned (None if there is none)."""
        try:
            pts = self.array()
        except (AssertionError, RuntimeError, TypeError):
            return self._extent_cache
        self._extent_cache = None if len(pts) == 0 else (pts.min(axis=0), pts.max(axis=0))
        return self._extent_cache

    def __repr__(self):
        return f"Cloud(capacity {self.capacity})"


class Particles:
    """The particles of a :class:`~fluidform.fluid_system.FluidSystem`, for a
    :class:`~fluidform.ir.nodes.FluidSet`: its ``pos`` and ``num_particles``
    fields and the cell grid it bins them into (``grid_res`` cells of
    ``spacing``, corner at ``origin``). Compares and hashes by identity;
    contents are read when needed, so a physics step needs no recompile.

    A particle's cell is the library's: ``(pos - origin) / spacing`` floored
    and clamped into the grid (``SpatialHash.get_cell_idx``). Within a cell
    the order is the particle index (``SpatialHash.build`` sorts each cell)."""

    def __init__(self, system):
        self.system = system
        self.capacity = int(system.max_particles)
        self.res = tuple(int(x) for x in system.grid.grid_res)
        self.spacing = float(system.grid.grid_spacing)
        self.origin = tuple(float(x) for x in system.grid.origin)

    @property
    def n_cells(self) -> int:
        return self.res[0] * self.res[1] * self.res[2]

    def array(self) -> np.ndarray:
        """The live particles, shape (count, 3)."""
        return self.system.positions[:self.system.count].astype(np.float64)

    def cells(self, pts: np.ndarray) -> np.ndarray:
        """The grid cell index of each point."""
        c = np.clip(np.floor((pts - self.origin) / self.spacing).astype(np.int64), 0, np.asarray(self.res) - 1)
        return c[:, 0] + self.res[0] * (c[:, 1] + self.res[1] * c[:, 2])

    def hash_size(self) -> int:
        return 8 + self.n_cells + 1 + 3 * self.capacity

    def packed(self) -> np.ndarray:
        """``[count, res(3), spacing, origin(3), cell starts (cells + 1), x0, y0, z0, ...]``
        with the particles sorted by cell (ties by index), float32: the WGSL layout."""
        if max(self.capacity, self.n_cells) >= 1 << 24:
            raise ValueError("a fluid of 2^24 particles or cells does not fit float32 indices")
        pts = self.array()
        out = np.zeros(self.hash_size(), np.float32)
        out[0] = len(pts)
        out[1:4] = self.res
        out[4] = self.spacing
        out[5:8] = self.origin
        cell = self.cells(pts) if len(pts) else np.zeros(0, np.int64)
        order = np.argsort(cell, kind="stable")
        out[8:8 + self.n_cells + 1] = np.concatenate([[0], np.cumsum(np.bincount(cell, minlength=self.n_cells))])
        at = 8 + self.n_cells + 1
        out[at:at + 3 * len(pts)] = pts[order].ravel()
        return out

    def extent(self):
        """(lo, hi) of the live particles, None when there are none."""
        try:
            pts = self.array()
        except (AssertionError, RuntimeError, TypeError):
            return None
        return None if len(pts) == 0 else (pts.min(axis=0), pts.max(axis=0))

    def __repr__(self):
        return f"Particles(capacity {self.capacity}, grid {self.res})"


MAX_ENUMERATED_PLANES = 96


def polyhedron_box(planes: np.ndarray, level: float):
    """AABB (lo, hi) of ``{max_i (n_i . p - d_i) <= level}`` for a bounded
    convex polyhedron: the box of its vertices, found by intersecting plane
    triples. None when there are too many planes to enumerate (the caller
    then treats the solid as unbounded)."""
    planes = np.asarray(planes, dtype=np.float64)
    m = len(planes)
    if m < 4:
        return None
    if m > MAX_ENUMERATED_PLANES:
        return _polyhedron_box_lp(planes, level)
    from itertools import combinations
    idx = np.array(list(combinations(range(m), 3)))
    A = planes[idx, :3]
    b = planes[idx, 3] + level
    det = np.linalg.det(A)
    ok = np.abs(det) > 1e-9
    v = np.linalg.solve(A[ok], b[ok][..., None])[..., 0]
    v = v[np.isfinite(v).all(axis=1) & (np.abs(v).max(axis=1) < 1e6)]
    n_v, lim = planes[:, :3], planes[:, 3] + level
    feasible = np.empty(len(v), dtype=bool)
    for lo in range(0, len(v), 20_000):  # (a matmul here warns spuriously on macOS)
        chunk = v[lo:lo + 20_000]
        feasible[lo:lo + 20_000] = ((chunk[:, None, :] * n_v[None]).sum(axis=2)
                                    <= lim + 1e-6 * (1.0 + np.abs(chunk).max())).all(axis=1)
    v = v[feasible]
    if not len(v):
        return None
    return v.min(axis=0), v.max(axis=0)


def _polyhedron_box_lp(planes, level):
    """The same box by six linear programs (needs scipy; None without it)."""
    try:
        from scipy.optimize import linprog
    except ImportError:
        return None
    A, b = planes[:, :3], planes[:, 3] + level
    lo, hi = np.empty(3), np.empty(3)
    for ax in range(3):
        c = np.zeros(3)
        c[ax] = 1.0
        for sign, out in ((1.0, lo), (-1.0, hi)):
            r = linprog(sign * c, A_ub=A, b_ub=b, bounds=[(None, None)] * 3, method="highs")
            if r.status != 0:
                return None
            out[ax] = sign * r.fun if sign < 0 else r.fun
    return lo, hi
