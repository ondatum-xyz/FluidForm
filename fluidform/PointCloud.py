import taichi as ti
import numpy as np
from .GeometryObject import GeometryObject, Material

@ti.data_oriented
class PointCloud(GeometryObject):
    def __init__(self, max_points, center=(0, 0, 0), theme_color=(1, 1, 1), radius=0.1, **kwargs):
        super().__init__(color=theme_color, **kwargs)
        self.bakeable = False  # mutable point set
        self.max_points = max_points
        self.center = ti.Vector(center)
        self.radius = radius
        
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
        self.points.from_numpy(np_points[:num_new].astype(np.float32))
        if np_colors is not None:
            self.colors.from_numpy(np_colors[:num_new].astype(np.float32))
        self.current_count[None] = num_new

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

