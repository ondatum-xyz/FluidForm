"""A density field splatted from a point cloud (Gaussian RBF), on NumPy.

``PointCloudField`` holds ``res`` samples at the cell centres of its box. Each
point adds ``exp(-d^2 / (2 sigma^2))`` to the samples within 3 sigma of it whose
cell is next to (or is) the point's own cell (a 3x3x3 block; a point outside
the box counts as in the edge cell nearest it). The field-driven lattices and
the WGSL renderer read ``field`` (``ir.scene_field``); ``sample`` interpolates it.
"""
import numpy as np

_CHUNK = 200_000   # points per splat pass


def _points_array(points, count=None) -> np.ndarray:
    """``points`` (an (N, 3) array, or anything with ``to_numpy()``) as float64, the
    first ``count`` rows."""
    arr = points.to_numpy() if hasattr(points, "to_numpy") and not isinstance(points, np.ndarray) else points
    arr = np.asarray(arr, np.float64).reshape(-1, 3)
    if count is not None:
        arr = arr[:max(0, int(count))]
    return arr


class PointCloudField:
    """A Gaussian density of a point cloud on a ``res`` grid over
    ``bounds_min..bounds_max``. ``field`` is a float32 NumPy array of shape
    ``res``, rewritten in place by :meth:`update_field`. ``max_points`` is
    accepted for compatibility and not needed."""

    def __init__(self, res=(64, 64, 64), bounds_min=(-50, -50, -50), bounds_max=(50, 50, 50), sigma=5.0,
                 max_points=1000000):
        self.res = tuple(int(r) for r in res)
        self.bounds_min = np.asarray(bounds_min, np.float64).reshape(3)
        self.bounds_max = np.asarray(bounds_max, np.float64).reshape(3)
        self.sigma = float(sigma)
        self.max_points = int(max_points)
        self.field = np.zeros(self.res, np.float32)
        self.grid_size = (self.bounds_max - self.bounds_min) / np.asarray(self.res, np.float64)
        self.version = 0   # bumped when update_field rewrites the samples (the WGSL renderer re-reads them)

    def voxel_to_world(self, index):
        """The world position of the centre of cell ``index`` ((3,) or (N, 3) integers)."""
        return self.bounds_min + (np.asarray(index, np.float64) + 0.5) * self.grid_size

    def update_field(self, points, count=None):
        """Rewrite ``field`` from the first ``count`` rows of ``points`` (an (N, 3)
        array or anything with ``to_numpy()``; all of them when ``count`` is None)."""
        self.field[...] = self.splat(_points_array(points, count))
        self.version += 1

    def splat(self, pts: np.ndarray) -> np.ndarray:
        """The density of the points ``pts`` (M, 3) on this grid, float32 ``res``."""
        res = np.asarray(self.res)
        n_cells = int(np.prod(res))
        out = np.zeros(n_cells, np.float64)
        if len(pts) == 0:
            return out.reshape(self.res).astype(np.float32)
        for at in range(0, len(pts), _CHUNK):     # bounds the temporaries (27 rows per point)
            out += self._splat_chunk(pts[at:at + _CHUNK], res, n_cells)
        return out.reshape(self.res).astype(np.float32)

    def _splat_chunk(self, pts, res, n_cells):
        inv2s2 = 1.0 / (2.0 * self.sigma * self.sigma)
        cut = 9.0 * self.sigma * self.sigma
        gs, lo = self.grid_size, self.bounds_min
        cell = np.clip(np.floor((pts - lo) / gs).astype(np.int64), 0, res - 1)
        # Per axis and offset -1, 0, 1: the neighbour cell index, whether it is in the
        # grid, the squared distance to its centre and that axis's Gaussian factor
        # (the weight is separable; only the 3-sigma cutoff needs the sum).
        idx, ok, d2, g = [], [], [], []
        for ax in range(3):
            j = cell[:, ax, None] + np.arange(-1, 2)                         # (M, 3)
            dd = (lo[ax] + (j + 0.5) * gs[ax] - pts[:, ax, None]) ** 2
            idx.append(j)
            ok.append((j >= 0) & (j < res[ax]))
            d2.append(dd)
            g.append(np.exp(-dd * inv2s2))
        sx, sy, sz = int(res[1] * res[2]), int(res[2]), 1   # C order: field[i, j, k]
        flat, weight = [], []
        for a in range(3):
            for b in range(3):
                dxy = d2[0][:, a] + d2[1][:, b]
                gxy = g[0][:, a] * g[1][:, b]
                okxy = ok[0][:, a] & ok[1][:, b]
                fxy = idx[0][:, a] * sx + idx[1][:, b] * sy
                for c in range(3):
                    m = okxy & ok[2][:, c] & (dxy + d2[2][:, c] < cut)
                    flat.append((fxy + idx[2][:, c] * sz)[m])
                    weight.append((gxy * g[2][:, c])[m])
        return np.bincount(np.concatenate(flat), np.concatenate(weight), minlength=n_cells)

    def sample(self, p):
        """The field at ``p`` (one point or an (N, 3) array): smoothstep-trilinear
        between cell centres, zero past the box (``ir.grids.sample_volume``)."""
        from .ir.grids import sample_volume
        pts = np.asarray(p.to_numpy() if hasattr(p, "to_numpy") else p, np.float64)
        v = sample_volume(self.field, self.bounds_min, self.bounds_max, pts.reshape(-1, 3))
        return float(v[0]) if pts.ndim == 1 else v
