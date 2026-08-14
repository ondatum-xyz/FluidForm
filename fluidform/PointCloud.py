import taichi as ti
import numpy as np
from .GeometryObject import GeometryObject, Material

@ti.data_oriented
class PointCloud(GeometryObject):
    # SceneRenderer's `_is_grid_backed` duck-typed escape hatch (issue #85):
    # PointCloud has its own class-level `@ti.func SDF` (a runtime loop over
    # `points`/`current_count`, not one of the six built-in grid classes and
    # not registered in `_TYPE_ID_MAP`), so without this it silently got
    # `type_id = -1` in `sync_objects_to_gpu` — dispatched nowhere, and thus
    # never visible on the GPU regardless of scene or camera state.
    direct_sdf = True

    def __init__(self, max_points, center=(0, 0, 0), theme_color=(1, 1, 1), radius=0.1, **kwargs):
        super().__init__(color=theme_color, **kwargs)
        self.bakeable = False  # mutable point set
        self.max_points = max_points
        self.center = ti.Vector(center)
        self.radius = radius
        # AABB hint for _build_bvh (see _is_grid_backed's docstring): without
        # these, a direct_sdf object with no grid_min/bounds_min falls back to
        # the scene's build volume or a large sentinel box -- still correct,
        # just a looser BVH cull. load_from_numpy (below) tightens this to the
        # actual point extents when points are loaded that way.
        self.bounds_min = (float(center[0]) - radius, float(center[1]) - radius, float(center[2]) - radius)
        self.bounds_max = (float(center[0]) + radius, float(center[1]) + radius, float(center[2]) + radius)

        # O(1) Memory Allocation on GPU
        # Positions and Colors stored separately for GPU cache efficiency (SoA)
        self.points = ti.Vector.field(3, dtype=ti.f32, shape=max_points)
        self.colors = ti.Vector.field(3, dtype=ti.f32, shape=max_points)
        
        # Atomic counter for dynamic point insertion
        self.current_count = ti.field(dtype=ti.i32, shape=())
        self.current_count[None] = 0

    @ti.kernel
    def add_points(self, new_points: ti.template(), new_colors: ti.template()):
        """
        O(n) Parallel Insertion. 
        Uses atomic increments to allow multiple points to be added simultaneously.
        """
        for i in range(new_points.shape[0]):
            idx = ti.atomic_add(self.current_count[None], 1)
            if idx < self.max_points:
                self.points[idx] = new_points[i] + self.center
                self.colors[idx] = new_colors[i]

    @ti.kernel
    def clear(self):
        """O(1) logical clear."""
        self.current_count[None] = 0

    def load_from_numpy(self, np_points, np_colors=None):
        """
        Fast host-to-device transfer.
        """
        num_new = min(len(np_points), self.max_points)
        pts = np_points[:num_new].astype(np.float32)
        self.points.from_numpy(pts)
        if np_colors is not None:
            self.colors.from_numpy(np_colors[:num_new].astype(np.float32))
        self.current_count[None] = num_new
        if num_new > 0:
            # Tighten the BVH AABB hint to the actual point extents (padded
            # by radius) now that we have them on the CPU side anyway.
            lo = pts.min(axis=0) - self.radius
            hi = pts.max(axis=0) + self.radius
            self.bounds_min = (float(lo[0]), float(lo[1]), float(lo[2]))
            self.bounds_max = (float(hi[0]), float(hi[1]), float(hi[2]))

    def get_active_particles(self):
        """Returns only the points currently in use for the renderer."""
        count = self.current_count[None]
        if count == 0:
            return None, None, 0
        # Returns a view of the fields up to the current count
        return self.points, self.colors, count

    @ti.func
    def SDF(self, p):
        min_dist = 1e10
        for i in range(self.current_count[None]):
            dist = (p - self.points[i]).norm() - self.radius
            min_dist = ti.min(min_dist, dist)
        return min_dist

