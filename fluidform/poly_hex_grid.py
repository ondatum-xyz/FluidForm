"""A hybrid hex/polyhedral volume mesh of an SDF on a regular grid, on NumPy.

Each cell is classified from the SDF at its centre: 1 = core (hex), 3 + l =
inflation layer ``l``, 2 = boundary (poly, to be refined), 0 = empty. The grid's
vertices near the surface can be snapped onto it first. The SDF is any object
with ``evaluate(points)`` (a ``GeometryObject``: its IR, on the GPU through wgpu
for big grids) or ``sample(points)``.
"""
import numpy as np

# Evaluate on the GPU (wgpu) from this many points, as scene_sampling does.
_WGSL_MIN_SAMPLES = 200_000

# The 12 edges of a cell as pairs of corner numbers (bit 0 = +x, bit 1 = +y, bit 2 = +z).
_EDGES = np.array([[0, 1], [0, 2], [1, 3], [2, 3], [4, 5], [4, 6],
                   [5, 7], [6, 7], [0, 4], [1, 5], [2, 6], [3, 7]])
_CORNERS = np.array([[(c >> 0) & 1, (c >> 1) & 1, (c >> 2) & 1] for c in range(8)])


def _distance(sdf, pts: np.ndarray) -> np.ndarray:
    """The SDF at each row of ``pts`` (float64)."""
    evaluate = getattr(sdf, "evaluate", None)
    if callable(evaluate):
        if len(pts) >= _WGSL_MIN_SAMPLES:
            try:
                from .ir import wgsl_run
                if wgsl_run.available():
                    return np.asarray(evaluate(pts, backend="wgsl"), np.float64)
            except Exception:  # noqa: BLE001  (no adapter, or a tree WGSL can't take)
                pass
        return np.asarray(evaluate(pts), np.float64)
    return np.asarray(sdf.sample(pts), np.float64).reshape(-1)


class PolyHexGrid:
    """``res`` cells over ``bounds_min..bounds_max``. ``volume_mesh`` (int32,
    ``res``) holds each cell's class, ``vertices`` (float32, ``res + 1`` along each
    axis, then 3) the cell corners, ``palette`` (float32 (32, 3)) a colour per class."""

    def __init__(self, res, bounds_min, bounds_max, inflation_layers=3, layer_width=1.0):
        self.res = tuple(int(r) for r in res)
        self.bounds_min = np.asarray(bounds_min, np.float64).reshape(3)
        self.bounds_max = np.asarray(bounds_max, np.float64).reshape(3)
        self.inflation_layers = int(inflation_layers)
        self.layer_width = float(layer_width)
        self.cell_size = (self.bounds_max - self.bounds_min) / np.asarray(self.res, np.float64)

        # The distance from a cell's centre to its corner: a cell is wholly
        # inside (outside) where the SDF at its centre is below (above) minus (plus) this.
        self.bounding_radius = float(np.linalg.norm(self.cell_size)) * 0.5

        # 0 = Empty, 1 = Solid (Hex), 2 = Boundary (Poly), 3 + l = inflation layer l
        self.volume_mesh = np.zeros(self.res, np.int32)

        # Vertices stored explicitly for snapping/smoothing
        self.vert_res = (self.res[0] + 1, self.res[1] + 1, self.res[2] + 1)
        self.vertices = np.zeros(self.vert_res + (3,), np.float32)
        self.palette = np.zeros((32, 3), np.float32)

    def _lattice(self, shape, offset):
        """World positions ``bounds_min + (I + offset) * cell_size`` over index grid ``shape``."""
        axes = [self.bounds_min[a] + (np.arange(shape[a]) + offset) * self.cell_size[a] for a in range(3)]
        return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)

    def voxel_to_world(self, index):
        """The centre of cell ``index`` ((3,) or (N, 3) integers)."""
        return self.bounds_min + (np.asarray(index, np.float64) + 0.5) * self.cell_size

    def init_vertices(self):
        """Put every vertex back on its cell corner."""
        self.vertices[...] = self._lattice(self.vert_res, 0.0)

    def set_theme_colors(self, theme):
        core = theme.get('mesh_core', [0.0, 0.8, 0.4])
        bound = theme.get('mesh_boundary', [0.9, 0.3, 0.1])
        infs = theme.get('mesh_inflation', [[0.2, 0.5, 1.0]])

        self.palette[1] = core
        self.palette[2] = bound
        for i in range(self.inflation_layers):
            self.palette[3 + i] = infs[i % len(infs)]

    def snap_vertices(self, sdf):
        """Project the vertices within a cell diagonal of the surface onto it (one
        Newton step along the central-difference gradient); the rest stay put."""
        p = self.vertices.reshape(-1, 3).astype(np.float64)
        d = _distance(sdf, p)
        near = np.nonzero(np.abs(d) < np.linalg.norm(self.cell_size))[0]
        if len(near) == 0:
            return
        q, e = p[near], 1e-3
        probes = np.concatenate([q + s * np.eye(3)[a] * e for a in range(3) for s in (1.0, -1.0)])
        dd = _distance(sdf, probes).reshape(6, len(near))
        g = np.stack([dd[0] - dd[1], dd[2] - dd[3], dd[4] - dd[5]], axis=1)
        length = np.linalg.norm(g, axis=1, keepdims=True)
        g = np.divide(g, length, out=np.zeros_like(g), where=length > 0)
        flat = self.vertices.reshape(-1, 3)
        flat[near] = (q - g * d[near, None]).astype(np.float32)

    def generate_poly_hex_volume(self, sdf_field):
        """Classify every cell from the SDF at its centre into ``volume_mesh``:
        0 = Empty, 1 = Core (Hex), 2 = Boundary (Poly), 3 + l = Inflation Layer l."""
        dist = _distance(sdf_field, self._lattice(self.res, 0.5).reshape(-1, 3)).reshape(self.res)
        r = self.bounding_radius
        layer_depth = self.inflation_layers * self.layer_width
        layer = np.clip(((-dist - r) / self.layer_width).astype(np.int64), 0, max(self.inflation_layers - 1, 0))
        out = np.zeros(self.res, np.int32)
        out[np.abs(dist) <= r] = 2
        inflation = (dist < -r) & (dist >= -(r + layer_depth))
        out[inflation] = 3 + layer[inflation]
        out[dist < -(r + layer_depth)] = 1
        self.volume_mesh[...] = out

    def get_corner_pos(self, index, offset):
        return self.bounds_min + (np.asarray(index, np.float64) + offset) * self.cell_size

    def count_voxels(self, counters=None):
        """(hex, poly, layer) cell counts. ``counters`` (anything indexable with
        room for 3), when given, has the counts added to its entries 0, 1, 2."""
        m = self.volume_mesh
        counts = (int(np.count_nonzero(m == 1)), int(np.count_nonzero(m == 2)), int(np.count_nonzero(m >= 3)))
        if counters is not None:
            for i, c in enumerate(counts):
                counters[i] = counters[i] + c
        return counts

    def extract_visualization_lines(self, line_vertices=None, line_colors=None, counter=None):
        """The 12 edges of every non-empty cell as line segments: (vertices, colors),
        each (2 * 12 * cells, 3) float32, consecutive rows a segment, coloured by the
        cell's class. When ``line_vertices``/``line_colors`` (NumPy arrays) and
        ``counter`` are given, the segments are also written into them from row
        ``2 * counter[0]`` on, and ``counter[0]`` grows by the number of segments."""
        cells = np.argwhere(self.volume_mesh > 0)                           # (M, 3)
        color = self.palette[self.volume_mesh[tuple(cells.T)]]              # (M, 3)
        ends = cells[:, None, None, :] + _CORNERS[_EDGES][None]             # (M, 12, 2, 3)
        verts = self.vertices[ends[..., 0], ends[..., 1], ends[..., 2]].reshape(-1, 3)
        cols = np.repeat(color, 24, axis=0)
        if counter is not None and line_vertices is not None:
            at = 2 * int(counter[0])
            line_vertices[at:at + len(verts)] = verts
            if line_colors is not None:
                line_colors[at:at + len(cols)] = cols
            counter[0] = int(counter[0]) + 12 * len(cells)
        return verts, cols
