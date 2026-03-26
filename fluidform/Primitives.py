import taichi as ti
import math
import numpy as np
from .GeometryObject import GeometryObject

@ti.data_oriented
class Primitives(GeometryObject):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

@ti.data_oriented
class Box(Primitives):
    def __init__(self, center, bounds, orientation=ti.Vector([0.0, 0.0, 0.0, 1.0]), **kwargs):
        super().__init__(**kwargs)
        self.center = center
        self.bounds = bounds
        self.orientation = orientation

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        p_rel = p - self.center
        p_local = self.rotate_vector(p_rel, self.quat_inv(self.orientation))
        d = ti.abs(p_local) - self.bounds
        return ti.Vector([ti.max(d.x, 0), ti.max(d.y, 0), ti.max(d.z, 0)]).norm() + \
               ti.min(ti.max(d.x, ti.max(d.y, d.z)), 0.0)

@ti.data_oriented
class Sphere(Primitives):
    def __init__(self, center, radius, **kwargs):
        super().__init__(**kwargs)
        self.center = center
        self.radius = radius

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        return (p - self.center).norm() - self.radius

@ti.data_oriented
class Torus(Primitives):
    def __init__(self, center, tx, ty, orientation=ti.Vector([0.0, 0.0, 0.0, 1.0]), **kwargs):
        super().__init__(**kwargs)
        self.center = center
        self.tx = tx
        self.ty = ty
        self.orientation = orientation

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        p_rel = p - self.center
        p_local = self.rotate_vector(p_rel, self.quat_inv(self.orientation))
        q = ti.math.vec2(ti.math.vec2(p_local.x, p_local.z).norm() - self.tx, p_local.y)
        return q.norm() - self.ty
    
@ti.data_oriented
class Cylinder(Primitives):
    def __init__(self, radius, height, center=ti.Vector([0.0, 0.0, 0.0]), orientation=ti.Vector([0.0, 0.0, 0.0, 1.0]), **kwargs):
        super().__init__(**kwargs)
        self.radius = radius
        self.height = height
        self.center = center
        self.orientation = orientation

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        p_rel = p - self.center
        p_local = self.rotate_vector(p_rel, self.quat_inv(self.orientation))
        d = ti.abs(ti.Vector([ti.Vector([p_local.x, p_local.z]).norm(), p_local.y])) - ti.Vector([self.radius, self.height * 0.5])
        return ti.min(ti.max(d.x, d.y), 0.0) + ti.Vector([ti.max(d.x, 0.0), ti.max(d.y, 0.0)]).norm()

@ti.data_oriented
class Pipe(Primitives):
    def __init__(self, height, radius, thickness, center=ti.Vector([0.0, 0.0, 0.0]), orientation=ti.Vector([0.0, 0.0, 0.0, 1.0]), **kwargs):
        super().__init__(**kwargs)
        self.height = height
        self.radius = radius
        self.thickness = thickness
        self.center = center
        self.orientation = orientation

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        p_rel = p - self.center
        p_local = self.rotate_vector(p_rel, self.quat_inv(self.orientation))
        
        r = ti.Vector([p_local.x, p_local.z]).norm()
        r_mid = self.radius - self.thickness * 0.5
        d_r = ti.abs(r - r_mid) - self.thickness * 0.5
        d_y = ti.abs(p_local.y) - self.height * 0.5
        
        d = ti.Vector([d_r, d_y])
        return ti.min(ti.max(d.x, d.y), 0.0) + ti.Vector([ti.max(d.x, 0.0), ti.max(d.y, 0.0)]).norm()

@ti.data_oriented
class Capsule(Primitives):
    def __init__(self, height, radius, center=ti.Vector([0.0, 0.0, 0.0]), orientation=ti.Vector([0.0, 0.0, 0.0, 1.0]), **kwargs):
        super().__init__(**kwargs)
        self.height = height
        self.radius = radius
        self.center = center
        self.orientation = orientation

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        p_rel = p - self.center
        p_local = self.rotate_vector(p_rel, self.quat_inv(self.orientation))
        
        a = ti.Vector([0.0, -self.height * 0.5, 0.0])
        b = ti.Vector([0.0, self.height * 0.5, 0.0])
        
        pa = p_local - a
        ba = b - a
        h = ti.math.clamp(pa.dot(ba) / (ba.dot(ba) + 1e-8), 0.0, 1.0)
        return (pa - ba * h).norm() - self.radius

@ti.data_oriented
class Cone(Primitives):
    def __init__(self, radius_1, radius_2, height, center=ti.Vector([0.0, 0.0, 0.0]), orientation=ti.Vector([0.0, 0.0, 0.0, 1.0]), **kwargs):
        super().__init__(**kwargs)
        self.r1 = radius_1
        self.r2 = radius_2
        self.h = height
        self.center = center
        self.orientation = orientation

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        p_rel = p - self.center
        p_local = self.rotate_vector(p_rel, self.quat_inv(self.orientation))
        q = ti.Vector([ti.Vector([p_local.x, p_local.z]).norm(), p_local.y])
        
        h = self.h * 0.5
        r1 = self.r1
        r2 = self.r2
        
        vec2_q = ti.Vector([q.x, q.y])
        k1 = ti.Vector([r2, h])
        k2 = ti.Vector([r2 - r1, 2.0 * h])
        
        ca = ti.Vector([vec2_q.x - ti.min(vec2_q.x, r1 if vec2_q.y < 0.0 else r2), ti.abs(vec2_q.y) - h])
        cb = vec2_q - k1 + k2 * ti.math.clamp( (k1 - vec2_q).dot(k2) / k2.dot(k2), 0.0, 1.0 )
        
        s = -1.0 if (cb.x < 0.0 and ca.y < 0.0) else 1.0
        return s * ti.sqrt(ti.min(ca.norm_sqr(), cb.norm_sqr()))

@ti.data_oriented
class Helix(Primitives):
    def __init__(self, radius, height, pitch, thickness, center=ti.Vector([0.0, 0.0, 0.0]), orientation=ti.Vector([0.0, 0.0, 0.0, 1.0]), **kwargs):
        super().__init__(**kwargs)
        self.radius = radius
        self.height = height
        self.pitch = pitch
        self.thickness = thickness
        self.center = center
        self.orientation = orientation

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        p_rel = p - self.center
        p_local = self.rotate_vector(p_rel, self.quat_inv(self.orientation))
        
        # Clip to height
        d_clip = ti.abs(p_local.y) - self.height * 0.5
        
        # Helix distance approximation
        angle = ti.atan2(p_local.z, p_local.x)
        len_xz = ti.Vector([p_local.x, p_local.z]).norm()
        
        # Find the closest turn
        val = p_local.y / self.pitch - angle / (2.0 * math.pi)
        k = ti.floor(val + 0.5)
        
        y_dist = p_local.y - (angle + k * 2.0 * math.pi) * self.pitch / (2.0 * math.pi)
        d_helix = ti.Vector([len_xz - self.radius, y_dist]).norm() - self.thickness
        
        return ti.max(d_helix, d_clip)

@ti.data_oriented
class Pyramid(Primitives):
    def __init__(self, height, base_size, center=ti.Vector([0.0, 0.0, 0.0]), orientation=ti.Vector([0.0, 0.0, 0.0, 1.0]), **kwargs):
        super().__init__(**kwargs)
        self.h = height
        self.base = base_size
        self.center = center
        self.orientation = orientation

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        p_rel = p - self.center
        p_local = self.rotate_vector(p_rel, self.quat_inv(self.orientation))
        
        # Scale to unit pyramid then scale back? Or implement direct math.
        # Standard Pyramid SDF (base size 1, height h)
        # We need to adapt for base_size.
        
        # Shift so base is at y = -h/2
        py = p_local.y + self.h * 0.5
        
        # Symmetry
        px = ti.abs(p_local.x)
        pz = ti.abs(p_local.z)
        if pz > px:
            tmp = px; px = pz; pz = tmp
            
        px -= self.base
        pz -= self.base
        
        # Plane normal for the side
        # Normal points up and in. 
        # Slope is h / base.
        # n = normalize(h, base, 0) -> (h, base)
        
        # This is complex to derive from scratch in one go.
        # Let's use a simpler approximation: Intersection of planes.
        
        # 1. Base plane
        d_base = -py
        
        # 2. Top plane (point) - implicitly handled by side planes
        
        # 3. Side planes
        # Normal vector n = (h, base, 0) normalized
        n = ti.Vector([self.h, self.base, 0.0]).normalized()
        
        # Dot product with (px, py - h, 0) ? No.
        # The plane passes through (base, 0, 0) and (0, h, 0).
        # Vector on plane: (-base, h, 0).
        # Normal is (h, base, 0).
        # Distance = dot(p - (base,0,0), n)
        
        d_side = (px * n.x + py * n.y - self.base * n.x)
        
        # Correct corner distance?
        # For exact SDF, we need to handle edges.
        # But for raymarching, max(d_base, d_side) is a good bound (Convex).
        
        # Also clip height at top?
        d_top = py - self.h
        
        return ti.max(d_base, ti.max(d_side, d_top))

@ti.data_oriented
class Polyhedron(Primitives):
    def __init__(self, points, center=ti.Vector([0.0, 0.0, 0.0]), orientation=ti.Vector([0.0, 0.0, 0.0, 1.0]), grid_res=32, **kwargs):
        super().__init__(**kwargs)
        self.center = center
        self.orientation = orientation
        self.grid_res = grid_res
        self.bounds = ti.Vector([0.0, 0.0, 0.0])

        # --- Quickhull Implementation for 3D Convex Hull ---
        
        # 1. Helper functions
        def get_plane_normal(p1, p2, p3):
            return (p2 - p1).cross(p3 - p1).normalized()

        def dist_to_plane(p, normal, offset):
            return p.dot(normal) - offset

        # 2. Find initial simplex (tetrahedron)
        if len(points) < 4:
            # Not enough points for a 3D shape, handle gracefully
            self.num_planes = 0
            self.plane_normals = ti.Vector.field(3, dtype=ti.f32, shape=0)
            self.plane_dists = ti.field(dtype=ti.f32, shape=0)
            self.grid_min = ti.Vector([0.0, 0.0, 0.0])
            self.grid_max = ti.Vector([0.0, 0.0, 0.0])
            self.grid_size = ti.Vector([0.0, 0.0, 0.0])
            self.inv_grid_size = ti.Vector([0.0, 0.0, 0.0])
            self.sdf_field = ti.field(dtype=ti.f32, shape=(1, 1, 1))
            return

        pts = [ti.Vector(p) for p in points]
        
        # Find extreme points for a robust initial tetrahedron
        min_p, max_p = [ti.Vector(p) for p in points[:2]]
        min_idx, max_idx = 0, 1
        for i in range(len(pts)):
            if pts[i].x < min_p.x: min_p, min_idx = pts[i], i
            if pts[i].x > max_p.x: max_p, max_idx = pts[i], i

        # Find third point farthest from the line between min/max
        max_dist_sq = -1
        third_idx = -1
        line_vec = max_p - min_p
        if line_vec.norm_sqr() > 1e-9:
            for i in range(len(pts)):
                if i == min_idx or i == max_idx: continue
                dist_sq = (pts[i] - min_p).cross(line_vec).norm_sqr()
                if dist_sq > max_dist_sq:
                    max_dist_sq = dist_sq
                    third_idx = i
        else: # Handle collinear points
            third_idx = (min_idx + 1) % len(pts)
            if third_idx == max_idx: third_idx = (min_idx + 2) % len(pts)

        
        # Find fourth point farthest from the plane of the first three
        p1, p2, p3 = pts[min_idx], pts[max_idx], pts[third_idx]
        plane_norm = get_plane_normal(p1, p2, p3)
        plane_dist = p1.dot(plane_norm)
        
        max_dist_abs = -1
        fourth_idx = -1
        for i in range(len(pts)):
            if i in [min_idx, max_idx, third_idx]: continue
            dist = abs(dist_to_plane(pts[i], plane_norm, plane_dist))
            if dist > max_dist_abs:
                max_dist_abs = dist
                fourth_idx = i
        
        if fourth_idx == -1: # All points are coplanar
            self.num_planes = 0
            self.plane_normals = ti.Vector.field(3, dtype=ti.f32, shape=0)
            self.plane_dists = ti.field(dtype=ti.f32, shape=0)
            self.grid_min = ti.Vector([0.0, 0.0, 0.0])
            self.grid_max = ti.Vector([0.0, 0.0, 0.0])
            self.grid_size = ti.Vector([0.0, 0.0, 0.0])
            self.inv_grid_size = ti.Vector([0.0, 0.0, 0.0])
            self.sdf_field = ti.field(dtype=ti.f32, shape=(1, 1, 1))
            return

        initial_simplex_indices = {min_idx, max_idx, third_idx, fourth_idx}
        
        # --- Hull construction ---
        faces = []
        
        # Initial tetrahedron faces
        p = [pts[i] for i in initial_simplex_indices]
        if dist_to_plane(p[3], get_plane_normal(p[0], p[1], p[2]), p[0].dot(get_plane_normal(p[0],p[1],p[2]))) > 0:
            faces.append((min_idx, max_idx, third_idx))
            faces.append((min_idx, fourth_idx, max_idx))
            faces.append((max_idx, fourth_idx, third_idx))
            faces.append((third_idx, fourth_idx, min_idx))
        else:
            faces.append((min_idx, third_idx, max_idx))
            faces.append((min_idx, max_idx, fourth_idx))
            faces.append((max_idx, third_idx, fourth_idx))
            faces.append((third_idx, min_idx, fourth_idx))


        # Points not yet on the hull
        remaining_pts = [i for i, p in enumerate(pts) if i not in initial_simplex_indices]

        face_to_outside_pts = {i: [] for i in range(len(faces))}
        
        for face_idx, face in enumerate(faces):
            p1, p2, p3 = pts[face[0]], pts[face[1]], pts[face[2]]
            normal = get_plane_normal(p1, p2, p3)
            offset = p1.dot(normal)
            
            for pt_idx in remaining_pts:
                if dist_to_plane(pts[pt_idx], normal, offset) > 0.001:
                    face_to_outside_pts[face_idx].append(pt_idx)

        q = list(range(len(faces)))
        processed_faces_indices = set()
        
        while q:
            face_idx = q.pop(0)
            if face_idx in processed_faces_indices: continue
            
            outside_pts = face_to_outside_pts[face_idx]
            
            if not outside_pts:
                processed_faces_indices.add(face_idx)
                continue

            p1_idx, p2_idx, p3_idx = faces[face_idx]
            p1, p2, p3 = pts[p1_idx], pts[p2_idx], pts[p3_idx]
            normal = get_plane_normal(p1, p2, p3)
            offset = p1.dot(normal)

            farthest_pt_idx = -1
            max_dist = 0
            for pt_idx in outside_pts:
                d = dist_to_plane(pts[pt_idx], normal, offset)
                if d > max_dist:
                    max_dist = d
                    farthest_pt_idx = pt_idx
            
            processed_faces_indices.add(face_idx)

            new_faces_to_check = [
                (p1_idx, p2_idx, farthest_pt_idx),
                (p2_idx, p3_idx, farthest_pt_idx),
                (p3_idx, p1_idx, farthest_pt_idx)
            ]
            
            for new_face_tuple in new_faces_to_check:
                p_a, p_b, p_c = pts[new_face_tuple[0]], pts[new_face_tuple[1]], pts[new_face_tuple[2]]
                new_normal = get_plane_normal(p_a, p_b, p_c)
                avg_initial_pt = sum([pts[i] for i in initial_simplex_indices], ti.Vector([0.0,0.0,0.0])) / 4.0
                if dist_to_plane(avg_initial_pt, new_normal, p_a.dot(new_normal)) > 0:
                    new_face_tuple = (new_face_tuple[0], new_face_tuple[2], new_face_tuple[1])

                is_dup = False
                neighbor_idx = -1
                for i, existing_face in enumerate(faces):
                    if set(existing_face) == set(new_face_tuple):
                        neighbor_idx = i
                        if i in processed_faces_indices:
                            is_dup = True
                        break
                
                if not is_dup:
                    new_face_idx = len(faces)
                    faces.append(new_face_tuple)
                    face_to_outside_pts[new_face_idx] = []
                    new_offset = pts[new_face_tuple[0]].dot(get_plane_normal(pts[new_face_tuple[0]], pts[new_face_tuple[1]], pts[new_face_tuple[2]]))
                    
                    for pt_idx in outside_pts:
                         if dist_to_plane(pts[pt_idx], get_plane_normal(pts[new_face_tuple[0]], pts[new_face_tuple[1]], pts[new_face_tuple[2]]), new_offset) > 0.001:
                            face_to_outside_pts[new_face_idx].append(pt_idx)
                    q.append(new_face_idx)
        
        final_faces = [face for i, face in enumerate(faces) if i in processed_faces_indices and not face_to_outside_pts.get(i)]

        planes_n = []
        planes_d = []
        for face in final_faces:
            p1, p2, p3 = pts[face[0]], pts[face[1]], pts[face[2]]
            normal = get_plane_normal(p1, p2, p3)
            dist = normal.dot(p1)
            planes_n.append(normal)
            planes_d.append(dist)

        self.num_planes = len(planes_n)
        self.plane_normals = ti.Vector.field(3, dtype=ti.f32, shape=self.num_planes)
        self.plane_dists = ti.field(dtype=ti.f32, shape=self.num_planes)

        for i in range(self.num_planes):
            self.plane_normals[i] = planes_n[i]
            self.plane_dists[i] = planes_d[i]

        # --- Voxel Grid Setup for SDF Baking ---
        min_b = ti.Vector([1e10, 1e10, 1e10])
        max_b = ti.Vector([-1e10, -1e10, -1e10])
        for p in pts:
            for k in range(3):
                min_b[k] = min(min_b[k], p[k])
                max_b[k] = max(max_b[k], p[k])
        
        # Calculate bounds for SceneRenderer
        self.bounds = ti.Vector([
            max(abs(min_b.x), abs(max_b.x)),
            max(abs(min_b.y), abs(max_b.y)),
            max(abs(min_b.z), abs(max_b.z))
        ])
        
        padding = 1.0
        self.grid_min = min_b - padding
        self.grid_max = max_b + padding
        self.grid_size = self.grid_max - self.grid_min
        self.inv_grid_size = ti.Vector([1.0 / self.grid_size[0] if self.grid_size[0] > 1e-6 else 0.0, 
                                        1.0 / self.grid_size[1] if self.grid_size[1] > 1e-6 else 0.0,
                                        1.0 / self.grid_size[2] if self.grid_size[2] > 1e-6 else 0.0])
        
        self.sdf_field = ti.field(dtype=ti.f32, shape=(self.grid_res, self.grid_res, self.grid_res))
        self.bake_sdf()

    @ti.kernel
    def bake_sdf(self):
        for I in ti.grouped(self.sdf_field):
            uvw = (I + 0.5) / self.grid_res
            p = self.grid_min + uvw * self.grid_size
            
            d = -1e10
            # The SDF of a convex polyhedron is the max distance to any of its planes
            for i in range(self.num_planes):
                dist = p.dot(self.plane_normals[i]) - self.plane_dists[i]
                d = ti.max(d, dist)
            self.sdf_field[I] = d

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        p_rel = p - self.center
        p_local = self.rotate_vector(p_rel, self.quat_inv(self.orientation))

        # Map world position to grid coordinates
        p_grid = (p_local - self.grid_min) * self.inv_grid_size * self.grid_res
        
        d = 0.0
        # Check if inside the grid for interpolation
        if p_grid.x >= 0.5 and p_grid.x < self.grid_res - 1.5 and \
           p_grid.y >= 0.5 and p_grid.y < self.grid_res - 1.5 and \
           p_grid.z >= 0.5 and p_grid.z < self.grid_res - 1.5:
            
            # Trilinear Interpolation
            base = ti.floor(p_grid - 0.5)
            frac = p_grid - 0.5 - base
            base_i = ti.cast(base, ti.i32)
            
            c000 = self.sdf_field[base_i]
            c100 = self.sdf_field[base_i + ti.Vector([1, 0, 0])]
            c010 = self.sdf_field[base_i + ti.Vector([0, 1, 0])]
            c110 = self.sdf_field[base_i + ti.Vector([1, 1, 0])]
            c001 = self.sdf_field[base_i + ti.Vector([0, 0, 1])]
            c101 = self.sdf_field[base_i + ti.Vector([1, 0, 1])]
            c011 = self.sdf_field[base_i + ti.Vector([0, 1, 1])]
            c111 = self.sdf_field[base_i + ti.Vector([1, 1, 1])]
            
            c00 = ti.math.mix(c000, c100, frac.x)
            c10 = ti.math.mix(c010, c110, frac.x)
            c01 = ti.math.mix(c001, c101, frac.x)
            c11 = ti.math.mix(c011, c111, frac.x)
            
            c0 = ti.math.mix(c00, c10, frac.y)
            c1 = ti.math.mix(c01, c11, frac.y)
            
            d = ti.math.mix(c0, c1, frac.z)
        else:
            # Fallback to exact SDF calculation if outside the grid
            d = -1e10
            for i in range(self.num_planes):
                dist = p_local.dot(self.plane_normals[i]) - self.plane_dists[i]
                d = ti.max(d, dist)
        return d



@ti.data_oriented
class Spline(Primitives):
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
        padding = radius * 2.0 + 2.0
        self.grid_min = min_b - padding
        self.grid_max = max_b + padding
        self.grid_size = self.grid_max - self.grid_min
        self.inv_grid_size = ti.Vector([1.0 / self.grid_size[0], 1.0 / self.grid_size[1], 1.0 / self.grid_size[2]])
        self.grid_res = grid_res
        
        # 2. Allocate 3D Field
        self.sdf_field = ti.field(dtype=ti.f32, shape=(grid_res, grid_res, grid_res))
        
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

@ti.data_oriented
class Sweep(Spline):
    def __init__(self, path_points, primitive, radii=None, closed=None, subdivisions=40, grid_res=64, adaptive=True, tolerance=0.05, **kwargs):
        self.primitive = primitive
        
        # --- Adaptive Radius Calculation ---
        # Determine the maximum extent of the primitive from its local origin.
        # This is crucial for the Spline's adaptive subdivision to work correctly.
        # If the radius is underestimated, sharp corners won't be subdivided enough, causing artifacts.
        max_r = 1.0
        
        # 1. Try explicit radius/thickness (e.g., Sphere, Cylinder, Tube)
        if hasattr(primitive, 'radius'):
            max_r = primitive.radius
            if hasattr(primitive, 'thickness'):
                max_r += primitive.thickness
        
        # 2. Try Bounds (e.g., Box)
        elif hasattr(primitive, 'bounds'):
            max_r = primitive.bounds.norm()
            
        # 3. Try Torus specific (Major + Minor radius)
        elif hasattr(primitive, 'tx') and hasattr(primitive, 'ty'):
            max_r = primitive.tx + primitive.ty
            
        # 4. Try Cone specific
        elif hasattr(primitive, 'r1') and hasattr(primitive, 'r2'):
            max_r = max(primitive.r1, primitive.r2)
            
        # 5. Try Pyramid/Base
        elif hasattr(primitive, 'base'):
            # Assuming base is distance from center to side, diagonal is larger.
            max_r = primitive.base * 1.5 

        # 6. Account for Center Offset
        # If the primitive is offset from (0,0,0), the sweep radius increases.
        if hasattr(primitive, 'center'):
            max_r += primitive.center.norm()
            
        # Fallback safety
        if max_r < 1e-4: max_r = 1.0

        # Apply scaling from radii if provided
        max_scale = 1.0
        if radii is not None:
            max_scale = max(radii)

        # Initialize Spline with the calculated radius
        super().__init__(points=path_points, radius=max_r * max_scale, radii=radii, closed=closed, subdivisions=subdivisions, grid_res=grid_res, adaptive=adaptive, tolerance=tolerance, **kwargs)

    @ti.kernel
    def bake_sdf(self):
        for I in ti.grouped(self.sdf_field):
            # Map grid index to world position
            uvw = (I + 0.5) / self.grid_res
            p = self.grid_min + uvw * self.grid_size
            
            min_dist = 1e10
            
            # BVH Traversal (Stack-based)
            stack = ti.Vector([0] * 32)
            stack_ptr = 0
            
            # Push root
            stack[stack_ptr] = 0
            stack_ptr += 1
            
            while stack_ptr > 0:
                stack_ptr -= 1
                node_idx = stack[stack_ptr]
                
                mn = self.bvh_min[node_idx]
                mx = self.bvh_max[node_idx]
                
                # Max(0, dist) per axis
                d_box = 0.0
                for k in ti.static(range(3)):
                    d_box += ti.max(0.0, mn[k] - p[k])**2 + ti.max(0.0, p[k] - mx[k])**2
                
                # Pruning condition: d_box is sq dist to centerline. 
                # Surface is approx radius away.
                if d_box < (min_dist + self.radius)**2:
                    seg_idx = self.bvh_seg[node_idx]
                    
                    if seg_idx != -1:
                        # Leaf: Check Segment
                        i = seg_idx
                        a = self.seg_a[i]
                        b = self.seg_b[i]
                        ba = b - a
                        pa = p - a
                        
                        ba_len_sq = ba.dot(ba)
                        ba_len = ti.sqrt(ba_len_sq)
                        ba_dir = ba / ba_len
                        
                        dot_val = pa.dot(ba_dir)
                        z_signed = ti.max(-dot_val, dot_val - ba_len)
                        
                        h = 0.0
                        if ba_len_sq > 1e-8:
                            h = ti.math.clamp(dot_val / ba_len, 0.0, 1.0)
                        
                        scale = ti.max(1e-4, self.seg_r_a[i] * (1.0 - h) + self.seg_r_b[i] * h)
                        
                        n_vec = (self.seg_n_a[i] * (1.0 - h) + self.seg_n_b[i] * h).normalized()
                        b_vec = (self.seg_b_a[i] * (1.0 - h) + self.seg_b_b[i] * h).normalized()
                        
                        vec = pa - ba * h
                        u = vec.dot(n_vec)
                        v = vec.dot(b_vec)
                        
                        d_2d = self.primitive.SDF(ti.Vector([u, v, 0.0]) / scale) * scale
                        
                        w = ti.Vector([d_2d, z_signed])
                        inside_dist = ti.min(ti.max(w.x, w.y), 0.0)
                        outside_dist = ti.Vector([ti.max(w.x, 0.0), ti.max(w.y, 0.0)]).norm()
                        d_seg = inside_dist + outside_dist
                        
                        if d_seg < min_dist:
                            min_dist = d_seg
                    else:
                        # Internal: Push Children
                        l = self.bvh_left[node_idx]
                        r = self.bvh_right[node_idx]
                        if r != -1:
                            stack[stack_ptr] = r
                            stack_ptr += 1
                        if l != -1:
                            stack[stack_ptr] = l
                            stack_ptr += 1
            
            self.sdf_field[I] = min_dist

@ti.data_oriented
class LineSegments(Primitives):
    def __init__(self, vertices, indices, thickness=0.02, grid_res=128, **kwargs):
        # Default to unlit/flat shading for minimal overhead
        if 'diffusivity' not in kwargs: kwargs['diffusivity'] = 0.0
        if 'emissivity' not in kwargs: kwargs['emissivity'] = 1.0
        if 'roughness' not in kwargs: kwargs['roughness'] = 1.0
        if 'metallic' not in kwargs: kwargs['metallic'] = 0.0
        color = kwargs.get('color', (1.0, 1.0, 1.0))
        if 'radiance' not in kwargs: kwargs['radiance'] = color
        
        super().__init__(**kwargs)
        self.thickness = thickness
        
        self.num_segments = len(indices)
        self.seg_a = ti.Vector.field(3, dtype=ti.f32, shape=self.num_segments)
        self.seg_b = ti.Vector.field(3, dtype=ti.f32, shape=self.num_segments)
        
        # Convert to numpy for processing
        verts_np = np.array(vertices, dtype=np.float32)
        inds_np = np.array(indices, dtype=np.int32)
        
        seg_a_np = verts_np[inds_np[:, 0]]
        seg_b_np = verts_np[inds_np[:, 1]]
        
        self.seg_a.from_numpy(seg_a_np)
        self.seg_b.from_numpy(seg_b_np)
        
        # Build BVH
        self._build_bvh(seg_a_np, seg_b_np)
        
        # Setup Grid
        self._setup_grid(seg_a_np, seg_b_np, grid_res)
        
        # Bake
        self.bake_sdf()

    def _build_bvh(self, seg_a, seg_b):
        mn = np.minimum(seg_a, seg_b)
        mx = np.maximum(seg_a, seg_b)
        
        items = []
        for i in range(self.num_segments):
            items.append((ti.Vector([float(mn[i][0]), float(mn[i][1]), float(mn[i][2])]), 
                          ti.Vector([float(mx[i][0]), float(mx[i][1]), float(mx[i][2])]), 
                          i))

        self.bvh_nodes = []
        
        def build_recursive(items):
            if not items: return -1
            
            node_min = ti.Vector([1e10, 1e10, 1e10])
            node_max = ti.Vector([-1e10, -1e10, -1e10])
            
            for (mn_i, mx_i, _) in items:
                for k in range(3):
                    if mn_i[k] < node_min[k]: node_min[k] = mn_i[k]
                    if mx_i[k] > node_max[k]: node_max[k] = mx_i[k]
            
            if len(items) == 1:
                self.bvh_nodes.append({
                    'min': node_min, 'max': node_max, 
                    'left': -1, 'right': -1, 'seg': items[0][2]
                })
                return len(self.bvh_nodes) - 1
            
            extent = node_max - node_min
            axis = 0
            if extent.y > extent.x and extent.y > extent.z: axis = 1
            if extent.z > extent.x and extent.z > extent.y: axis = 2
            
            items.sort(key=lambda x: (x[0][axis] + x[1][axis]) * 0.5)
            mid = len(items) // 2
            
            curr_idx = len(self.bvh_nodes)
            self.bvh_nodes.append(None)
            
            left_idx = build_recursive(items[:mid])
            right_idx = build_recursive(items[mid:])
            
            self.bvh_nodes[curr_idx] = {
                'min': node_min, 'max': node_max,
                'left': left_idx, 'right': right_idx, 'seg': -1
            }
            return curr_idx

        build_recursive(items)
        
        num_nodes = len(self.bvh_nodes)
        self.bvh_min = ti.Vector.field(3, dtype=ti.f32, shape=num_nodes)
        self.bvh_max = ti.Vector.field(3, dtype=ti.f32, shape=num_nodes)
        self.bvh_left = ti.field(dtype=ti.i32, shape=num_nodes)
        self.bvh_right = ti.field(dtype=ti.i32, shape=num_nodes)
        self.bvh_seg = ti.field(dtype=ti.i32, shape=num_nodes)
        
        np_min = np.zeros((num_nodes, 3), dtype=np.float32)
        np_max = np.zeros((num_nodes, 3), dtype=np.float32)
        np_left = np.zeros(num_nodes, dtype=np.int32)
        np_right = np.zeros(num_nodes, dtype=np.int32)
        np_seg = np.zeros(num_nodes, dtype=np.int32)

        for i, node in enumerate(self.bvh_nodes):
            np_min[i] = node['min']
            np_max[i] = node['max']
            np_left[i] = node['left']
            np_right[i] = node['right']
            np_seg[i] = node['seg']

        self.bvh_min.from_numpy(np_min)
        self.bvh_max.from_numpy(np_max)
        self.bvh_left.from_numpy(np_left)
        self.bvh_right.from_numpy(np_right)
        self.bvh_seg.from_numpy(np_seg)

    def _setup_grid(self, seg_a, seg_b, res):
        min_b = np.min(np.minimum(seg_a, seg_b), axis=0)
        max_b = np.max(np.maximum(seg_a, seg_b), axis=0)
        
        padding = self.thickness * 2.0 + 2.0
        self.grid_min = ti.Vector([min_b[0], min_b[1], min_b[2]]) - padding
        self.grid_max = ti.Vector([max_b[0], max_b[1], max_b[2]]) + padding
        self.grid_size = self.grid_max - self.grid_min
        self.inv_grid_size = ti.Vector([1.0 / self.grid_size[0], 1.0 / self.grid_size[1], 1.0 / self.grid_size[2]])
        self.grid_res = res
        
        self.sdf_field = ti.field(dtype=ti.f32, shape=(res, res, res))

    @ti.kernel
    def bake_sdf(self):
        for I in ti.grouped(self.sdf_field):
            uvw = (I + 0.5) / self.grid_res
            p = self.grid_min + uvw * self.grid_size
            min_dist = 1e10
            stack = ti.Vector([0] * 32)
            stack_ptr = 1
            stack[0] = 0
            while stack_ptr > 0:
                stack_ptr -= 1
                node_idx = stack[stack_ptr]
                mn, mx = self.bvh_min[node_idx], self.bvh_max[node_idx]
                d_box = 0.0
                for k in ti.static(range(3)):
                    d_box += ti.max(0.0, mn[k] - p[k])**2 + ti.max(0.0, p[k] - mx[k])**2
                if d_box < (min_dist + self.thickness)**2:
                    seg_idx = self.bvh_seg[node_idx]
                    if seg_idx != -1:
                        a, b = self.seg_a[seg_idx], self.seg_b[seg_idx]
                        pa, ba = p - a, b - a
                        h = ti.math.clamp(pa.dot(ba) / ba.dot(ba), 0.0, 1.0)
                        dist = (pa - ba * h).norm() - self.thickness
                        if dist < min_dist: min_dist = dist
                    else:
                        l, r = self.bvh_left[node_idx], self.bvh_right[node_idx]
                        if r != -1: stack[stack_ptr], stack_ptr = r, stack_ptr + 1
                        if l != -1: stack[stack_ptr], stack_ptr = l, stack_ptr + 1
            self.sdf_field[I] = min_dist

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        p_local = (p - self.grid_min) * self.inv_grid_size * self.grid_res
        d = 0.0
        if p_local.x >= 0.5 and p_local.x < self.grid_res - 1.5 and \
           p_local.y >= 0.5 and p_local.y < self.grid_res - 1.5 and \
           p_local.z >= 0.5 and p_local.z < self.grid_res - 1.5:
            base = ti.floor(p_local - 0.5)
            frac = p_local - 0.5 - base
            base_i = ti.cast(base, ti.i32)
            c000 = self.sdf_field[base_i]
            c100 = self.sdf_field[base_i + ti.Vector([1, 0, 0])]
            c010 = self.sdf_field[base_i + ti.Vector([0, 1, 0])]
            c110 = self.sdf_field[base_i + ti.Vector([1, 1, 0])]
            c001 = self.sdf_field[base_i + ti.Vector([0, 0, 1])]
            c101 = self.sdf_field[base_i + ti.Vector([1, 0, 1])]
            c011 = self.sdf_field[base_i + ti.Vector([0, 1, 1])]
            c111 = self.sdf_field[base_i + ti.Vector([1, 1, 1])]
            c00 = ti.math.mix(c000, c100, frac.x)
            c10 = ti.math.mix(c010, c110, frac.x)
            c01 = ti.math.mix(c001, c101, frac.x)
            c11 = ti.math.mix(c011, c111, frac.x)
            c0 = ti.math.mix(c00, c10, frac.y)
            c1 = ti.math.mix(c01, c11, frac.y)
            d = ti.math.mix(c0, c1, frac.z)
        else:
            center = (self.grid_min + self.grid_max) * 0.5
            extent = (self.grid_max - self.grid_min) * 0.5
            q = ti.abs(p - center) - extent
            dist_box = ti.Vector([ti.max(q.x, 0.0), ti.max(q.y, 0.0), ti.max(q.z, 0.0)]).norm()
            d = dist_box + 1.0
        return d


# ---------------------------------------------------------------------------
# RevolutionSolid — sweep a 2D (r, z) profile around the Y axis
# ---------------------------------------------------------------------------

@ti.data_oriented
class RevolutionSolid(Primitives):
    """
    Solid of revolution: sweeps a closed 2D polygon [(r, z)] around the Y axis.

    The profile is defined in the r-z half-plane (r ≥ 0).
    Internally baked to a 3D SDF grid for fast GPU evaluation.

    Coordinate mapping
    ------------------
    The axial axis of the profile maps to the world Y axis by default
    (or overridden by `orientation`).  The profile z-coordinate becomes Y,
    and r maps to the XZ plane radius.

    Parameters
    ----------
    profile : list of (r, z) tuples
        Closed polygon in the r-z half-plane.  The first and last points
        are automatically connected.  Units: metres (scene units).
    center : ti.Vector([x, y, z])
        World-space origin for the solid (maps to z=0 in the profile).
    grid_res : int
        Resolution of the baked SDF grid on the longest axis. Default 64.
    orientation : ti.Vector([qx, qy, qz, qw])
        Quaternion orientation of the revolution axis (default identity = Y axis).

    Examples
    --------
    >>> profile = [(r, z) for r, z in nozzle.full_profile()]
    >>> wall = RevolutionSolid(profile=profile,
    ...                        center=ti.Vector([0, 0, 0]),
    ...                        grid_res=96)
    >>> wall.material = mat.Inconel_625
    """

    def __init__(self,
                 profile: list,
                 center=None,
                 grid_res: int = 64,
                 orientation=None,
                 **kwargs):
        super().__init__(**kwargs)

        if center is None:
            center = ti.Vector([0.0, 0.0, 0.0])
        if orientation is None:
            orientation = ti.Vector([0.0, 0.0, 0.0, 1.0])

        self.center = center
        self.orientation = orientation
        self.grid_res = grid_res

        # Bake SDF grid on the CPU, then upload to Taichi field
        self._bake(profile, grid_res)

    # --- Python-side baking --------------------------------------------------

    def _bake(self, profile: list, grid_res: int):
        """Pre-compute 3D SDF grid by revolving the 2D profile."""
        rs = np.array([p[0] for p in profile], dtype=np.float32)
        zs = np.array([p[1] for p in profile], dtype=np.float32)

        # Bounding box in 3D (symmetric in X/Z, bounded in Y by z-range)
        r_max = float(rs.max()) * 1.05
        z_min = float(zs.min()) - abs(float(zs.max()) - float(zs.min())) * 0.05
        z_max = float(zs.max()) + abs(float(zs.max()) - float(zs.min())) * 0.05

        self.grid_min = ti.Vector([-r_max, z_min, -r_max])
        self.grid_max = ti.Vector([ r_max, z_max,  r_max])

        dx = (2.0 * r_max) / grid_res
        dy = (z_max - z_min) / grid_res
        dz = (2.0 * r_max) / grid_res
        self.grid_size = ti.Vector([dx, dy, dz])
        self.inv_grid_size = ti.Vector([1.0 / dx, 1.0 / dy, 1.0 / dz])

        # Compute SDF values at each grid vertex
        nx = grid_res + 1
        ny = grid_res + 1
        nz = grid_res + 1
        sdf_np = np.zeros((nx, ny, nz), dtype=np.float32)

        for ix in range(nx):
            wx = -r_max + ix * dx
            for iz in range(nz):
                wz = -r_max + iz * dz
                # Radial distance from Y axis
                r_cyl = math.sqrt(wx * wx + wz * wz)
                for iy in range(ny):
                    wy = z_min + iy * dy
                    sdf_np[ix, iy, iz] = _poly2d_sdf(r_cyl, wy, rs, zs)

        # Upload to Taichi field
        self.sdf_field = ti.field(dtype=ti.f32, shape=(nx, ny, nz))
        self.sdf_field.from_numpy(sdf_np)
        self.valid = True

    # --- GPU evaluation ------------------------------------------------------

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        p_rel = p - self.center
        p_local = self.rotate_vector(p_rel, self.quat_inv(self.orientation))

        d = ti.f32(0.0)
        gmin = self.grid_min
        gmax = self.grid_max

        within = (p_local.x >= gmin.x and p_local.x <= gmax.x and
                  p_local.y >= gmin.y and p_local.y <= gmax.y and
                  p_local.z >= gmin.z and p_local.z <= gmax.z)

        if within:
            frac = (p_local - gmin) * self.inv_grid_size
            base_i = ti.cast(ti.floor(frac), ti.i32)
            frac   = frac - ti.cast(base_i, ti.f32)

            nx = self.sdf_field.shape[0] - 1
            ny = self.sdf_field.shape[1] - 1
            nz = self.sdf_field.shape[2] - 1
            base_i = ti.math.clamp(base_i, 0, ti.Vector([nx - 1, ny - 1, nz - 1]))

            c000 = self.sdf_field[base_i + ti.Vector([0, 0, 0])]
            c100 = self.sdf_field[base_i + ti.Vector([1, 0, 0])]
            c010 = self.sdf_field[base_i + ti.Vector([0, 1, 0])]
            c110 = self.sdf_field[base_i + ti.Vector([1, 1, 0])]
            c001 = self.sdf_field[base_i + ti.Vector([0, 0, 1])]
            c101 = self.sdf_field[base_i + ti.Vector([1, 0, 1])]
            c011 = self.sdf_field[base_i + ti.Vector([0, 1, 1])]
            c111 = self.sdf_field[base_i + ti.Vector([1, 1, 1])]
            c00 = ti.math.mix(c000, c100, frac.x)
            c10 = ti.math.mix(c010, c110, frac.x)
            c01 = ti.math.mix(c001, c101, frac.x)
            c11 = ti.math.mix(c011, c111, frac.x)
            c0  = ti.math.mix(c00,  c10,  frac.y)
            c1  = ti.math.mix(c01,  c11,  frac.y)
            d   = ti.math.mix(c0,   c1,   frac.z)
        else:
            # Fallback AABB exterior distance
            gcentre = (gmin + gmax) * 0.5
            gextent = (gmax - gmin) * 0.5
            q = ti.abs(p_local - gcentre) - gextent
            d = ti.Vector([ti.max(q.x, 0.0),
                           ti.max(q.y, 0.0),
                           ti.max(q.z, 0.0)]).norm() + 1.0
        return d


def _poly2d_sdf(r: float, z: float, rs: np.ndarray, zs: np.ndarray) -> float:
    """
    Signed distance from point (r, z) to a closed 2D polygon in the r-z plane.

    Sign convention: negative inside the polygon, positive outside.
    Uses winding number for the sign and closest-segment for distance.
    """
    n = len(rs)
    min_dist_sq = float("inf")
    inside = False

    for i in range(n):
        j = (i + 1) % n
        r0, z0 = rs[i], zs[i]
        r1, z1 = rs[j], zs[j]

        # Closest point on segment
        dr, dz = r1 - r0, z1 - z0
        seg_len_sq = dr * dr + dz * dz
        if seg_len_sq < 1e-20:
            dist_sq = (r - r0) ** 2 + (z - z0) ** 2
        else:
            t = max(0.0, min(1.0, ((r - r0) * dr + (z - z0) * dz) / seg_len_sq))
            pr = r0 + t * dr
            pz = z0 + t * dz
            dist_sq = (r - pr) ** 2 + (z - pz) ** 2

        if dist_sq < min_dist_sq:
            min_dist_sq = dist_sq

        # Ray casting for winding number (horizontal ray to the right)
        if z0 <= z < z1 or z1 <= z < z0:
            t_cross = (z - z0) / (z1 - z0 + 1e-30)
            r_cross = r0 + t_cross * (r1 - r0)
            if r < r_cross:
                inside = not inside

    dist = math.sqrt(min_dist_sq)
    return -dist if inside else dist