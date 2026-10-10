"""Frozen pre-#178 Spline construction (Python-scope ti.Vector maths).

Verbatim copy of ``fluidform.Primitives.Spline`` before issue #178 ported its
construction to NumPy. Kept only as the reference that
Tests/test_issue178_spline_numpy.py compares the new implementation against.
Do not "fix" or modernise it -- its value is that it doesn't change.
"""
import math

import taichi as ti

from fluidform.Primitives import Primitives


@ti.data_oriented
class LegacySpline(Primitives):
    def __init__(self, points, radius=0.1, radii=None, closed=None, subdivisions=40, grid_res=64, adaptive=False, tolerance=0.01, **kwargs):
        super().__init__(**kwargs)
        
        # Convert input points to Vector list
        # --- Path Generation (Catmull-Rom) ---
        ctrl_points = [ti.Vector(p) for p in points]
        
        if closed is None:
            if len(ctrl_points) > 2 and (ctrl_points[0] - ctrl_points[-1]).norm() < 1e-4:
                closed = True
                ctrl_points.pop()
                if radii is not None and isinstance(radii, list) and len(radii) == len(ctrl_points) + 1:
                    radii = radii[:-1]
            else:
                closed = False

        ctrl_radii = radii if radii is not None else [radius] * len(ctrl_points)
        
        # Determine max radius for conservative bounds/pruning
        # Ensure we don't shrink the radius if a larger one was passed (e.g. by Sweep)
        self.radius = max(radius, max(ctrl_radii) if ctrl_radii else 0.0)
        
        n = len(ctrl_points)
        spine_points = []
        spine_radii = []
        
        num_spans = n if closed else n - 1
        
        for i in range(num_spans):
            # Indices for Catmull-Rom
            p0 = ctrl_points[(i - 1) % n] if closed or i > 0 else ctrl_points[0]
            p1 = ctrl_points[i]
            p2 = ctrl_points[(i + 1) % n]
            p3 = ctrl_points[(i + 2) % n] if closed or i < n - 2 else ctrl_points[n - 1]
            
            r0 = ctrl_radii[(i - 1) % n] if closed or i > 0 else ctrl_radii[0]
            r1 = ctrl_radii[i]
            r2 = ctrl_radii[(i + 1) % n]
            r3 = ctrl_radii[(i + 2) % n] if closed or i < n - 2 else ctrl_radii[n - 1]
            
            # Handle open spline endpoints (duplicate control points)
            if not closed:
                if i == 0: p0 = p1
                if i == n - 2: p3 = p2
                if i == 0: r0 = r1
                if i == n - 2: r3 = r2

            # Add start point of the span
            spine_points.append(self.catmull_rom(p0, p1, p2, p3, 0.0))
            spine_radii.append(self.catmull_rom(r0, r1, r2, r3, 0.0))

            if adaptive:
                self.recursive_subdivide(p0, p1, p2, p3, r0, r1, r2, r3, 0.0, 1.0, spine_points, spine_radii, tolerance, 0)
            else:
                for j in range(subdivisions):
                    t = (j + 1) / subdivisions
                    if j < subdivisions - 1:
                        spine_points.append(self.catmull_rom(p0, p1, p2, p3, t))
                        spine_radii.append(self.catmull_rom(r0, r1, r2, r3, t))
        
        if closed:
            spine_points.append(spine_points[0])
            spine_radii.append(spine_radii[0])
        else:
            spine_points.append(ctrl_points[-1])
            spine_radii.append(ctrl_radii[-1])
            
        # Generate segments from points
        segments_a = []
        segments_b = []
        segments_r_a = []
        segments_r_b = []
        for i in range(len(spine_points) - 1):
            segments_a.append(spine_points[i])
            segments_b.append(spine_points[i+1])
            segments_r_a.append(spine_radii[i])
            segments_r_b.append(spine_radii[i+1])
            
        self.num_segments = len(segments_a)

        # --- Parallel Transport Frames ---
        # Calculate frames for all points (useful for Sweep and twisting)
        tangents = []
        num_spine = len(spine_points)
        for i in range(num_spine):
            p_next = spine_points[(i + 1) % num_spine]
            p_prev = spine_points[(i - 1) % num_spine]
            
            tan = ti.Vector([0.0, 0.0, 0.0])
            if not closed:
                if i == 0: tan = (spine_points[1] - spine_points[0]).normalized()
                elif i == num_spine - 1: tan = (spine_points[-1] - spine_points[-2]).normalized()
                else: tan = (p_next - p_prev).normalized()
            else:
                tan = (p_next - p_prev).normalized()
            tangents.append(tan)

        frames_n = []
        frames_b = []
        
        # Initial Frame
        t0 = tangents[0]
        up = ti.Vector([0.0, 1.0, 0.0])
        if abs(t0.dot(up)) > 0.9: up = ti.Vector([0.0, 0.0, 1.0])
        n0 = t0.cross(up).normalized()
        b0 = t0.cross(n0).normalized()
        
        frames_n.append(n0)
        frames_b.append(b0)
        
        for i in range(1, num_spine):
            t_prev = tangents[i-1]
            t_curr = tangents[i]
            n_prev = frames_n[-1]
            
            axis = t_prev.cross(t_curr)
            if axis.norm() < 1e-6:
                n_curr = n_prev
            else:
                axis = axis.normalized()
                angle = math.acos(max(-1.0, min(1.0, t_prev.dot(t_curr))))
                c = math.cos(angle)
                s = math.sin(angle)
                k = axis
                n_curr = n_prev * c + k.cross(n_prev) * s + k * k.dot(n_prev) * (1 - c)
                n_curr = n_curr.normalized()
            
            b_curr = t_curr.cross(n_curr).normalized()
            frames_n.append(n_curr)
            frames_b.append(b_curr)

        # --- Store Segments ---
        self.num_segments = num_spine - 1
        self.seg_a = ti.Vector.field(3, dtype=ti.f32, shape=self.num_segments)
        self.seg_b = ti.Vector.field(3, dtype=ti.f32, shape=self.num_segments)
        self.seg_n_a = ti.Vector.field(3, dtype=ti.f32, shape=self.num_segments)
        self.seg_n_b = ti.Vector.field(3, dtype=ti.f32, shape=self.num_segments)
        self.seg_b_a = ti.Vector.field(3, dtype=ti.f32, shape=self.num_segments)
        self.seg_b_b = ti.Vector.field(3, dtype=ti.f32, shape=self.num_segments)
        self.seg_r_a = ti.field(dtype=ti.f32, shape=self.num_segments)
        self.seg_r_b = ti.field(dtype=ti.f32, shape=self.num_segments)

        # Allocated HERE, not next to bake_sdf() below, and this placement is
        # load-bearing (issue #94). Taichi accumulates ti.field() calls into
        # one pending FieldsBuilder and materializes it as a single SNode
        # tree at the next kernel launch *or Python-scope field access*. On
        # Metal each SNode tree costs one buffer binding in every kernel that
        # samples the scene, and the hard cap is ~30 -- past it, compilation
        # fails inside generated Metal source with "'buffer' attribute
        # parameter is out of bounds", naming nothing in this codebase.
        #
        # _build_bvh() below writes its fields from Python scope, which
        # materializes everything pending. Allocating sdf_field after that
        # (where it reads more naturally, beside its bake) put it in a
        # second tree, costing 2 trees per Spline and capping a scene at
        # ~14 Splines. Allocating it before that first write folds it into
        # the same tree as the segment/BVH fields: 1 tree, ~29 Splines.
        # Only grid_res is needed here; grid_min/size are computed below and
        # consumed by bake_sdf(), which runs after both.
        self.sdf_field = ti.field(dtype=ti.f32, shape=(grid_res, grid_res, grid_res))

        # --- BVH Construction ---
        self._build_bvh(spine_points)

        # --- Voxel Grid Setup ---
        # 1. Compute Bounding Box of the spline
        min_b = ti.Vector([1e10, 1e10, 1e10])
        max_b = ti.Vector([-1e10, -1e10, -1e10])
        
        # Check all control points (approximation of bounds)
        for i in range(self.num_segments):
            p = spine_points[i]
            self.seg_a[i] = spine_points[i]
            self.seg_b[i] = spine_points[i+1]
            self.seg_n_a[i] = frames_n[i]
            self.seg_n_b[i] = frames_n[i+1]
            self.seg_b_a[i] = frames_b[i]
            self.seg_b_b[i] = frames_b[i+1]
            self.seg_r_a[i] = segments_r_a[i]
            self.seg_r_b[i] = segments_r_b[i]
            
            for k in range(3):
                if p[k] < min_b[k]: min_b[k] = p[k]
                if p[k] > max_b[k]: max_b[k] = p[k]
        
        # Check last point for bbox
        p_last = spine_points[-1]
        for k in range(3):
            if p_last[k] < min_b[k]: min_b[k] = p_last[k]
            if p_last[k] > max_b[k]: max_b[k] = p_last[k]

        # Add padding for the radius + some margin for the SDF field
        padding = self.radius * 2.0 + 2.0
        self.grid_min = min_b - padding
        self.grid_max = max_b + padding
        self.grid_size = self.grid_max - self.grid_min
        self.inv_grid_size = ti.Vector([1.0 / self.grid_size[0], 1.0 / self.grid_size[1], 1.0 / self.grid_size[2]])
        self.grid_res = grid_res
        
        # 2. (sdf_field was allocated above, before _build_bvh's Python-scope
        #     writes materialize the pending FieldsBuilder -- see issue #94.)

        # 3. Bake the SDF
        self.bake_sdf()

    def _build_bvh(self, spine_points):
        # Python-side BVH construction
        # 1. Compute AABBs for all segments
        seg_aabbs = []
        for i in range(self.num_segments):
            p0 = spine_points[i]
            p1 = spine_points[i+1]
            mn = ti.Vector([min(p0[k], p1[k]) for k in range(3)])
            mx = ti.Vector([max(p0[k], p1[k]) for k in range(3)])
            seg_aabbs.append((mn, mx, i))

        # 2. Recursive Build
        self.bvh_nodes = [] # List of (min, max, left, right, seg_idx)
        
        def build_recursive(items):
            if not items: return -1
            
            # Compute bounds of this node
            node_min = ti.Vector([1e10, 1e10, 1e10])
            node_max = ti.Vector([-1e10, -1e10, -1e10])
            for (mn, mx, _) in items:
                for k in range(3):
                    if mn[k] < node_min[k]: node_min[k] = mn[k]
                    if mx[k] > node_max[k]: node_max[k] = mx[k]
            
            # Leaf node
            if len(items) == 1:
                self.bvh_nodes.append({
                    'min': node_min, 'max': node_max, 
                    'left': -1, 'right': -1, 'seg': items[0][2]
                })
                return len(self.bvh_nodes) - 1
            
            # Split (Longest Axis)
            extent = node_max - node_min
            axis = 0
            if extent.y > extent.x and extent.y > extent.z: axis = 1
            if extent.z > extent.x and extent.z > extent.y: axis = 2
            
            items.sort(key=lambda x: (x[0][axis] + x[1][axis]) * 0.5)
            mid = len(items) // 2
            
            # Reserve index
            curr_idx = len(self.bvh_nodes)
            self.bvh_nodes.append(None) # Placeholder
            
            left_idx = build_recursive(items[:mid])
            right_idx = build_recursive(items[mid:])
            
            self.bvh_nodes[curr_idx] = {
                'min': node_min, 'max': node_max,
                'left': left_idx, 'right': right_idx, 'seg': -1
            }
            return curr_idx

        build_recursive(seg_aabbs)
        
        # 3. Flatten to Taichi Fields
        num_nodes = len(self.bvh_nodes)
        self.bvh_min = ti.Vector.field(3, dtype=ti.f32, shape=num_nodes)
        self.bvh_max = ti.Vector.field(3, dtype=ti.f32, shape=num_nodes)
        self.bvh_left = ti.field(dtype=ti.i32, shape=num_nodes)
        self.bvh_right = ti.field(dtype=ti.i32, shape=num_nodes)
        self.bvh_seg = ti.field(dtype=ti.i32, shape=num_nodes)
        
        for i, node in enumerate(self.bvh_nodes):
            self.bvh_min[i] = node['min']
            self.bvh_max[i] = node['max']
            self.bvh_left[i] = node['left']
            self.bvh_right[i] = node['right']
            self.bvh_seg[i] = node['seg']

    @ti.kernel
    def bake_sdf(self):
        # Iterate over every voxel in the grid
        for I in ti.grouped(self.sdf_field):
            # Convert grid index to world position
            uvw = (I + 0.5) / self.grid_res
            p = self.grid_min + uvw * self.grid_size
            
            min_dist = 1e10
            
            # BVH Traversal (Stack-based)
            # Stack size 32 is sufficient for ~4 billion segments
            stack = ti.Vector([0] * 32)
            stack_ptr = 0
            
            # Push root
            stack[stack_ptr] = 0
            stack_ptr += 1
            
            while stack_ptr > 0:
                stack_ptr -= 1
                node_idx = stack[stack_ptr]
                
                # AABB Distance Check
                # Calculate distance from p to the node's AABB
                # If dist > min_dist + radius, we can prune. 
                # But here we track centerline distance, so prune if dist > min_dist
                
                mn = self.bvh_min[node_idx]
                mx = self.bvh_max[node_idx]
                
                # Max(0, dist) per axis
                d_box = 0.0
                for k in ti.static(range(3)):
                    d_box += ti.max(0.0, mn[k] - p[k])**2 + ti.max(0.0, p[k] - mx[k])**2
                
                # Optimization: Compare squared distances to avoid sqrt
                if d_box < (min_dist + self.radius)**2:
                    seg_idx = self.bvh_seg[node_idx]
                    
                    if seg_idx != -1:
                        # Leaf: Check Segment
                        pa = p - self.seg_a[seg_idx]
                        ba = self.seg_b[seg_idx] - self.seg_a[seg_idx]
                        h = ti.math.clamp(pa.dot(ba) / ba.dot(ba), 0.0, 1.0)
                        r = self.seg_r_a[seg_idx] * (1.0 - h) + self.seg_r_b[seg_idx] * h
                        dist = (pa - ba * h).norm() - r
                        if dist < min_dist:
                            min_dist = dist
                    else:
                        # Internal: Push Children
                        # Push right then left (so left is processed first)
                        # Could sort by distance for better pruning, but simple traversal is fast enough
                        l = self.bvh_left[node_idx]
                        r = self.bvh_right[node_idx]
                        if r != -1:
                            stack[stack_ptr] = r
                            stack_ptr += 1
                        if l != -1:
                            stack[stack_ptr] = l
                            stack_ptr += 1
            
            self.sdf_field[I] = min_dist

    def catmull_rom(self, p0, p1, p2, p3, t):
        return 0.5 * (
            (2.0 * p1) +
            (-p0 + p2) * t +
            (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t**2 +
            (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t**3
        )

    def catmull_rom_tangent(self, p0, p1, p2, p3, t):
        return 0.5 * (
            (-p0 + p2) +
            2.0 * (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t +
            3.0 * (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t**2
        )

    def recursive_subdivide(self, p0, p1, p2, p3, r0, r1, r2, r3, t1, t2, points, radii, tol, level):
        if level > 10: return
        
        t_mid = (t1 + t2) * 0.5
        v_mid = self.catmull_rom(p0, p1, p2, p3, t_mid)
        r_mid = self.catmull_rom(r0, r1, r2, r3, t_mid)
        
        # Position Error Check
        v1 = self.catmull_rom(p0, p1, p2, p3, t1)
        v2 = self.catmull_rom(p0, p1, p2, p3, t2)
        v_linear = (v1 + v2) * 0.5
        dist_err = (v_mid - v_linear).norm()

        # Tangent/Angle Error Check
        tan1 = self.catmull_rom_tangent(p0, p1, p2, p3, t1)
        tan2 = self.catmull_rom_tangent(p0, p1, p2, p3, t2)
        tan_mid = self.catmull_rom_tangent(p0, p1, p2, p3, t_mid)
        
        def get_angle_err(v1, v2):
            n1, n2 = v1.norm(), v2.norm()
            if n1 > 1e-6 and n2 > 1e-6:
                return 1.0 - max(-1.0, min(1.0, v1.dot(v2) / (n1 * n2)))
            return 0.0

        angle_err = max(get_angle_err(tan1, tan_mid), get_angle_err(tan_mid, tan2))

        # Dynamic angle tolerance: tighter for larger radius to keep surface smooth
        # Clamp between ~5 deg (0.004) and ~30 deg (0.15)
        angle_tol = max(0.004, min(0.15, 4.0 * tol / max(self.radius, 1e-4)))

        if dist_err > tol or angle_err > angle_tol:
            self.recursive_subdivide(p0, p1, p2, p3, r0, r1, r2, r3, t1, t_mid, points, radii, tol, level + 1)
            points.append(v_mid)
            radii.append(r_mid)
            self.recursive_subdivide(p0, p1, p2, p3, r0, r1, r2, r3, t_mid, t2, points, radii, tol, level + 1)

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        # 1. Map world position p to grid coordinates (0 to grid_res)
        # Optimization: Use precomputed inverse grid size for multiplication
        p_local = (p - self.grid_min) * self.inv_grid_size * self.grid_res
        
        d = 0.0
        
        # 2. Check if inside the grid (with margin for interpolation)
        # We need indices [0, res-2] for trilinear interpolation
        if p_local.x >= 0.5 and p_local.x < self.grid_res - 1.5 and \
           p_local.y >= 0.5 and p_local.y < self.grid_res - 1.5 and \
           p_local.z >= 0.5 and p_local.z < self.grid_res - 1.5:
            
            # Trilinear Interpolation
            base = ti.floor(p_local - 0.5)
            frac = p_local - 0.5 - base
            base_i = ti.cast(base, ti.i32)
            
            # Fetch 8 neighbors
            c000 = self.sdf_field[base_i]
            c100 = self.sdf_field[base_i + ti.Vector([1, 0, 0])]
            c010 = self.sdf_field[base_i + ti.Vector([0, 1, 0])]
            c110 = self.sdf_field[base_i + ti.Vector([1, 1, 0])]
            c001 = self.sdf_field[base_i + ti.Vector([0, 0, 1])]
            c101 = self.sdf_field[base_i + ti.Vector([1, 0, 1])]
            c011 = self.sdf_field[base_i + ti.Vector([0, 1, 1])]
            c111 = self.sdf_field[base_i + ti.Vector([1, 1, 1])]
            
            # Mix X
            c00 = ti.math.mix(c000, c100, frac.x)
            c10 = ti.math.mix(c010, c110, frac.x)
            c01 = ti.math.mix(c001, c101, frac.x)
            c11 = ti.math.mix(c011, c111, frac.x)
            
            # Mix Y
            c0 = ti.math.mix(c00, c10, frac.y)
            c1 = ti.math.mix(c01, c11, frac.y)
            
            # Mix Z
            d = ti.math.mix(c0, c1, frac.z)
            
        else:
            # Fallback: Distance to the grid's bounding box
            # This ensures the raymarcher steps safely towards the grid
            center = (self.grid_min + self.grid_max) * 0.5
            extent = (self.grid_max - self.grid_min) * 0.5
            q = ti.abs(p - center) - extent
            dist_box = ti.Vector([ti.max(q.x, 0.0), ti.max(q.y, 0.0), ti.max(q.z, 0.0)]).norm()
            
            # Return distance to box + a safe margin (since SDF inside is signed)
            d = dist_box + 1.0
            
        return d

