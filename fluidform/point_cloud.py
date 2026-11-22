import taichi as ti
import numpy as np
from .geometry_object import GeometryObject
from ._runtime import ensure_taichi as ensure_init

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
        ensure_init()
        super().__init__(color=theme_color, **kwargs)
        self.bakeable = False  # mutable point set
        self.max_points = max_points
        self.center = ti.Vector(center)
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

        # O(1) Memory Allocation on GPU
        # Positions and Colors stored separately for GPU cache efficiency (SoA)
        self.points = ti.Vector.field(3, dtype=ti.f32, shape=max_points)
        self.colors = ti.Vector.field(3, dtype=ti.f32, shape=max_points)
        
        # Atomic counter for dynamic point insertion
        self.current_count = ti.field(dtype=ti.i32, shape=())
        self.current_count[None] = 0
        self.version = 0          # bumped by every change to the points (the WGSL window re-reads them)

    def add_points(self, new_points, new_colors):
        """Append points (fields of vec3, offset by ``center``) and their colours."""
        self._add_points(new_points, new_colors)
        self.version += 1

    def clear(self):
        """Remove every point."""
        self._clear()
        self.version += 1

    @ti.kernel
    def _add_points(self, new_points: ti.template(), new_colors: ti.template()):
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
    def _clear(self):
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
        """Returns only the points currently in use for the renderer."""
        count = self.current_count[None]
        if count == 0:
            return None, None, 0
        # Returns a view of the fields up to the current count
        return self.points, self.colors, count

    @ti.func
    def SDF(self, p):
        # A plain running ti.min (or GeometryObject.smooth_union applied
        # iteratively, one point at a time) is not just non-smooth at the
        # Voronoi ridges between points -- it's *order-dependent*: pairwise
        # smin(smin(smin(d1,d2),d3),d4)... isn't the same surface as a true
        # N-way smooth minimum, and get_normal_forward_diff estimates
        # normals from a fixed-epsilon finite difference of whatever this
        # returns. Empirically (issue #85 follow-up), that produced flat,
        # unshaded-looking spheres for points that even *looked* isolated
        # on screen -- with this distribution's center-biased point density,
        # most points are still near several others in actual 3D depth, so
        # the running-min accumulator kept hitting fresh non-smooth
        # transitions as the loop progressed through them.
        #
        # exponential smooth-min (LogSumExp) is a true, order-independent
        # N-ary smooth minimum -- every point's distance contributes to one
        # symmetric sum, not a left-to-right chain -- so it doesn't have
        # that failure mode regardless of point count or density. k is
        # scaled off radius so the blend stays proportional whatever radius
        # a caller picks.
        k = self.radius * 0.5
        sum_exp = 0.0
        for i in range(self.current_count[None]):
            dist = (p - self.points[i]).norm() - self.radius
            sum_exp += ti.exp(-dist / k)
        return -k * ti.log(sum_exp)

