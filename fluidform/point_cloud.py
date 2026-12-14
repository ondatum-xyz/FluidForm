"""Spheres at a list of points, joined by an exponential smooth minimum.

The distance is the IR's (``ir.nodes.PointSet``: NumPy and WGSL); the points are
NumPy arrays, read when the IR needs them, so editing them needs no recompile.
"""
import numpy as np
from .geometry_object import GeometryObject


class Count:
    """How many points are live: an int that also reads and writes as
    ``count[None]`` (the form the Taichi 0-d field it replaces had)."""

    __slots__ = ("value",)

    def __init__(self, value=0):
        self.value = int(value)

    def __getitem__(self, key):
        return self.value

    def __setitem__(self, key, value):
        self.value = int(value)

    def __int__(self):
        return self.value

    __index__ = __int__

    def __eq__(self, other):
        return self.value == (other.value if isinstance(other, Count) else other)

    __hash__ = None

    def __repr__(self):
        return f"Count({self.value})"


def _rows(values) -> np.ndarray:
    """(n, 3) float32 from an array, a list or anything with ``to_numpy()``."""
    if hasattr(values, "to_numpy") and not isinstance(values, np.ndarray):
        values = values.to_numpy()
    return np.asarray(values, np.float32).reshape(-1, 3)


class PointCloud(GeometryObject):
    """A set of points drawn as spheres of one radius.

    Args:
        max_points: Capacity. ``add_points`` and ``load_from_numpy`` keep as
            many points as fit and drop the rest.
        center: Offset added to points as they are added.
        theme_color: Colour of points added without one (same as ``color=``).
        radius: Radius of each point's sphere.
        **kwargs: Material and label keywords; see `GeometryObject`.
    """
    # The scene box reads this class's bounds_min/bounds_max (see
    # GeometryObject.direct_sdf); the distance is the IR's PointSet.
    direct_sdf = True
    _never_baked = True

    def __init__(self, max_points, center=(0, 0, 0), theme_color=(1, 1, 1), radius=0.1, **kwargs):
        kwargs.setdefault("color", theme_color)      # color= is the same thing as theme_color=
        super().__init__(**kwargs)
        self.bakeable = False  # mutable point set
        self.max_points = max_points
        self.center = center
        self.radius = radius
        # AABB hint for the scene box (Scene._object_world_aabb): without
        # these, an object with no grid_min/bounds_min falls back to
        # the scene's build volume or a large sentinel box -- still correct,
        # just a looser scene box. load_from_numpy (below) tightens this to the
        # actual point extents when points are loaded that way.
        #
        # LOCAL, not world (issue #90): Scene._object_world_aabb's grid-backed branch reads
        # bounds_min/max as world-space only for objects with no `center`
        # attribute at all (Spline/Sweep/LineSegments/MeshObject, whose SDF
        # never applies a center offset). Any object that HAS `center` gets
        # it re-added there, on the assumption its SDF applies center/
        # orientation at eval time the same way Polyhedron/RevolutionSolid
        # do. PointCloud has `center` but its SDF does NOT apply it --
        # add_points()/load_from_numpy() bake center into self.points at
        # insertion time, so the SDF queries world-space points directly.
        # Storing world-space bounds here made the scene box add center a
        # second time, offsetting every leaf AABB by `center` and (for
        # center far from the origin) placing every point outside its own
        # bounding box. Store local (centered on the origin) so the scene box's
        # single re-offset lands correctly.
        self.bounds_min = (-radius, -radius, -radius)
        self.bounds_max = (radius, radius, radius)

        # Positions and colours, max_points rows each (float32); the first
        # current_count[None] are live.
        self.points = np.zeros((max_points, 3), np.float32)
        self.colors = np.zeros((max_points, 3), np.float32)
        self.current_count = Count()
        self.version = 0          # bumped by every change to the points (the WGSL window re-reads them)

    def add_points(self, new_points, new_colors):
        """Append points ((n, 3), offset by ``center``) and their colours, as many as fit."""
        pts, cols = _rows(new_points), _rows(new_colors)
        n0 = int(self.current_count)
        k = max(0, min(len(pts), self.max_points - n0))
        self.points[n0:n0 + k] = pts[:k] + np.asarray(self.center, np.float32)
        self.colors[n0:n0 + k] = cols[:k]
        self.current_count.value = n0 + k
        self.version += 1

    def clear(self):
        """Remove every point."""
        self.current_count.value = 0
        self.version += 1

    def load_from_numpy(self, np_points, np_colors=None):
        """Replace the points with ``np_points`` ((n, 3), world frame, as many as
        fit) and optionally their colours."""
        pts = _rows(np_points)[:self.max_points]
        num_new = len(pts)
        self.points[:num_new] = pts
        if np_colors is not None:
            self.colors[:num_new] = _rows(np_colors)[:num_new]
        self.current_count.value = num_new
        self.version += 1
        if num_new > 0:
            # Tighten the AABB hint to the actual point extents (padded
            # by radius) now that we have them on the CPU side anyway.
            # `pts` is world-space (see __init__'s comment on why bounds must
            # be stored LOCAL to `center`, issue #90) -- subtract center back
            # out so the single re-offset by center lands correctly.
            c = np.array([float(self.center[0]), float(self.center[1]), float(self.center[2])])
            lo = pts.min(axis=0) - self.radius - c
            hi = pts.max(axis=0) + self.radius - c
            self.bounds_min = (float(lo[0]), float(lo[1]), float(lo[2]))
            self.bounds_max = (float(hi[0]), float(hi[1]), float(hi[2]))

    def get_active_particles(self):
        """(points, colors, count): the storage arrays and how many rows are live;
        (None, None, 0) when there are none."""
        count = int(self.current_count)
        if count == 0:
            return None, None, 0
        return self.points, self.colors, count
