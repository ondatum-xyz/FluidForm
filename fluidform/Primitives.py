import taichi as ti
import math
import numpy as np
from .GeometryObject import GeometryObject
from dataclasses import dataclass
from typing import Optional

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
        p_local = self.to_local(p, self.center, self.orientation)
        d = ti.abs(p_local) - self.bounds
        return ti.Vector([ti.max(d.x, 0), ti.max(d.y, 0), ti.max(d.z, 0)]).norm() + \
               ti.min(ti.max(d.x, ti.max(d.y, d.z)), 0.0)

    def aabb_hint(self):
        b = self.bounds
        return ((-float(b[0]), -float(b[1]), -float(b[2])),
                (float(b[0]), float(b[1]), float(b[2])))

@ti.data_oriented
class Sphere(Primitives):
    def __init__(self, center, radius, **kwargs):
        super().__init__(**kwargs)
        self.center = center
        self.radius = radius

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        return (p - self.center).norm() - self.radius

    def aabb_hint(self):
        r = float(self.radius)
        return ((-r, -r, -r), (r, r, r))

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
        p_local = self.to_local(p, self.center, self.orientation)
        q = ti.math.vec2(ti.math.vec2(p_local.x, p_local.z).norm() - self.tx, p_local.y)
        return q.norm() - self.ty

    def aabb_hint(self):
        rr = float(self.tx) + float(self.ty)
        ty = float(self.ty)
        return ((-rr, -ty, -rr), (rr, ty, rr))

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
        p_local = self.to_local(p, self.center, self.orientation)
        d = ti.abs(ti.Vector([ti.Vector([p_local.x, p_local.z]).norm(), p_local.y])) - ti.Vector([self.radius, self.height * 0.5])
        return ti.min(ti.max(d.x, d.y), 0.0) + ti.Vector([ti.max(d.x, 0.0), ti.max(d.y, 0.0)]).norm()

    def aabb_hint(self):
        r = float(self.radius)
        hh = float(self.height) * 0.5
        return ((-r, -hh, -r), (r, hh, r))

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
        p_local = self.to_local(p, self.center, self.orientation)

        r = ti.Vector([p_local.x, p_local.z]).norm()
        r_mid = self.radius
        d_r = ti.abs(r - r_mid) - self.thickness * 0.5
        d_y = ti.abs(p_local.y) - self.height * 0.5

        d = ti.Vector([d_r, d_y])
        return ti.min(ti.max(d.x, d.y), 0.0) + ti.Vector([ti.max(d.x, 0.0), ti.max(d.y, 0.0)]).norm()

    def aabb_hint(self):
        r = float(self.radius) + float(self.thickness) * 0.5
        hh = float(self.height) * 0.5
        return ((-r, -hh, -r), (r, hh, r))

def Capsule(height, radius, center=ti.Vector([0.0, 0.0, 0.0]),
            orientation=ti.Vector([0.0, 0.0, 0.0, 1.0]), **kwargs):
    """Capsule (cylinder capped with hemispheres), along the local Y axis.

    A capsule is mathematically a RoundCone with equal end radii
    (r1 == r2 == radius) — same formula, numerically verified identical
    across the caps, the cylindrical midsection, and the endpoints. Kept as
    a thin factory under this name (rather than a duplicate SDF/type_id) so
    the ergonomic constructor stays available without the redundant
    implementation; the object it returns is a RoundCone instance.

    Parameters
    ----------
    height      : float — distance between the two hemisphere centres
    radius      : float — capsule radius
    center      : ti.Vector([x, y, z])
    orientation : quaternion (xyzw)
    """
    return RoundCone(center=center, r1=radius, r2=radius, height=height,
                      orientation=orientation, **kwargs)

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
        p_local = self.to_local(p, self.center, self.orientation)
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

    def aabb_hint(self):
        rr = max(float(self.r1), float(self.r2))
        hh = float(self.h) * 0.5
        return ((-rr, -hh, -rr), (rr, hh, rr))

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
        p_local = self.to_local(p, self.center, self.orientation)
        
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

    def aabb_hint(self):
        r = float(self.radius) + float(self.thickness)
        hh = float(self.height) * 0.5
        return ((-r, -hh, -r), (r, hh, r))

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
        p_local = self.to_local(p, self.center, self.orientation)
        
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

        d_approx = ti.max(d_base, ti.max(d_side, d_top))

        # Issue #72: d_side is the signed distance to an *infinite* plane —
        # unbounded as px/pz/py grow, so far outside the pyramid this whole
        # max() combination can report an arbitrarily large-magnitude
        # negative ("deeply inside") value instead of a small positive one.
        # Intersecting with the pyramid's own enclosing box SDF caps that:
        # since the box contains the pyramid, distance(p, box) <=
        # distance(p, pyramid) for every p outside the box, so this can
        # only correct d_approx *toward* a safe (non-overestimating) value,
        # never introduce a new error near the true surface where d_approx
        # already dominates the max().
        b = ti.Vector([self.base, self.h * 0.5, self.base])
        q = ti.abs(p_local) - b
        d_box = (ti.Vector([ti.max(q.x, 0.0), ti.max(q.y, 0.0), ti.max(q.z, 0.0)]).norm()
                 + ti.min(ti.max(q.x, ti.max(q.y, q.z)), 0.0))

        return ti.max(d_approx, d_box)

    def aabb_hint(self):
        # Widest cross-section (base, y = -h/2 in local space) is a square
        # of half-width `base` on each side; y ranges [-h/2, h/2].
        base = float(self.base)
        hh = float(self.h) * 0.5
        return ((-base, -hh, -base), (base, hh, base))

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
        # Allocated here rather than beside bake_sdf() below -- same
        # placement constraint as Spline (issue #94): the Python-scope
        # writes just below materialize every pending field as one SNode
        # tree, and on Metal each tree costs a buffer binding against a hard
        # ~30 cap. Allocating sdf_field after those writes made it a second
        # tree, halving how many Polyhedra a scene can hold (~14 -> ~29 with
        # this ordering). self.grid_res is set at the top of __init__.
        self.sdf_field = ti.field(dtype=ti.f32, shape=(self.grid_res, self.grid_res, self.grid_res))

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
        
        # (sdf_field allocated above, before the plane-field writes -- #94.)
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
        p_local = self.to_local(p, self.center, self.orientation)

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



def _cross3(a, b):
    """3-vector cross product; np.cross's per-call overhead dominated
    Spline's frame loop."""
    a0, a1, a2 = a
    b0, b1, b2 = b
    return np.array([a1 * b2 - a2 * b1, a2 * b0 - a0 * b2, a0 * b1 - a1 * b0])


@ti.data_oriented
class Spline(Primitives):
    def __init__(self, points, radius=0.1, radii=None, closed=None, subdivisions=40, grid_res=64, adaptive=False, tolerance=0.01, **kwargs):
        super().__init__(**kwargs)
        
        # Construction maths is NumPy float64 (issue #178). It used to be
        # Python-scope ti.Vector arithmetic -- every op a Taichi call -- and an
        # 80-point spline at subdivisions=40 took ~22 s. Python-scope
        # ti.Vector elements are float64 too, so the results match the old
        # code (Tests/test_issue178_spline_numpy.py pins that).
        ctrl_points = [np.asarray(p, dtype=np.float64).reshape(3) for p in points]

        if closed is None:
            if len(ctrl_points) > 2 and np.linalg.norm(ctrl_points[0] - ctrl_points[-1]) < 1e-4:
                closed = True
                ctrl_points.pop()
                if radii is not None and isinstance(radii, list) and len(radii) == len(ctrl_points) + 1:
                    radii = radii[:-1]
            else:
                closed = False

        ctrl_radii = radii if radii is not None else [radius] * len(ctrl_points)

        # Determine max radius for conservative bounds/pruning
        # Ensure we don't shrink the radius if a larger one was passed (e.g. by Sweep)
        self.radius = max(radius, max(ctrl_radii) if len(ctrl_radii) else 0.0)

        n = len(ctrl_points)
        P = np.array(ctrl_points, dtype=np.float64).reshape(n, 3)
        R = np.array([float(r) for r in ctrl_radii[:n]], dtype=np.float64)
        num_spans = n if closed else n - 1

        # Catmull-Rom control indices per span; open ends duplicate the end
        # control point.
        i1 = np.arange(max(num_spans, 0))
        i0, i2, i3 = (i1 - 1) % max(n, 1), (i1 + 1) % max(n, 1), (i1 + 2) % max(n, 1)
        if not closed and num_spans > 0:
            i0[0] = i1[0]
            i3[n - 2] = i2[n - 2]

        if adaptive:
            pts_chunks, rad_chunks = [], []
            for s in range(num_spans):
                p0, p1, p2, p3 = P[i0[s]], P[i1[s]], P[i2[s]], P[i3[s]]
                r0, r1, r2, r3 = R[i0[s]], R[i1[s]], R[i2[s]], R[i3[s]]
                sp = [self.catmull_rom(p0, p1, p2, p3, 0.0)]
                sr = [self.catmull_rom(r0, r1, r2, r3, 0.0)]
                self.recursive_subdivide(p0, p1, p2, p3, r0, r1, r2, r3, 0.0, 1.0, sp, sr, tolerance, 0)
                pts_chunks.append(np.array(sp).reshape(-1, 3))
                rad_chunks.append(np.array(sr, dtype=np.float64).reshape(-1))
            spine = np.concatenate(pts_chunks) if pts_chunks else np.zeros((0, 3))
            spine_r = np.concatenate(rad_chunks) if rad_chunks else np.zeros(0)
        else:
            # Every span x every sample in one batch. t values (and their
            # powers) are Python floats, as the old per-point loop used.
            ts = [0.0] + [(j + 1) / subdivisions for j in range(subdivisions - 1)]
            spine = self._catmull_rom_batch(P[i0], P[i1], P[i2], P[i3], ts).reshape(-1, 3)
            spine_r = self._catmull_rom_batch(R[i0], R[i1], R[i2], R[i3], ts).reshape(-1)

        if closed:
            spine = np.vstack([spine, spine[:1]])
            spine_r = np.append(spine_r, spine_r[0])
        else:
            spine = np.vstack([spine, P[-1:]])
            spine_r = np.append(spine_r, float(ctrl_radii[-1]))

        num_spine = len(spine)
        self.num_segments = num_spine - 1

        # --- Parallel Transport Frames ---
        # Calculate frames for all points (useful for Sweep and twisting)
        with np.errstate(divide='ignore', invalid='ignore'):
            tangents = self._normalized(np.roll(spine, -1, axis=0) - np.roll(spine, 1, axis=0))
            if not closed:
                tangents[0] = self._normalized(spine[1] - spine[0])
                tangents[-1] = self._normalized(spine[-1] - spine[-2])
            frames_n, frames_b = self._transport_frames(tangents)

        # --- Store Segments ---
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
        # _build_bvh() below writes its fields (from_numpy, a kernel launch),
        # which materializes everything pending. Allocating sdf_field after
        # that (where it reads more naturally, beside its bake) put it in a
        # second tree, costing 2 trees per Spline and capping a scene at
        # ~14 Splines. Allocating it before that first write folds it into
        # the same tree as the segment/BVH fields: 1 tree, ~29 Splines.
        # Only grid_res is needed here; grid_min/size are computed below and
        # consumed by bake_sdf(), which runs after both.
        self.sdf_field = ti.field(dtype=ti.f32, shape=(grid_res, grid_res, grid_res))

        # --- BVH Construction ---
        # (allocates the bvh_* fields, then performs the first field write)
        self._build_bvh(spine)

        # Bulk uploads, all after the first write above (#94).
        f32 = np.float32
        self.seg_a.from_numpy(spine[:-1].astype(f32))
        self.seg_b.from_numpy(spine[1:].astype(f32))
        self.seg_n_a.from_numpy(frames_n[:-1].astype(f32))
        self.seg_n_b.from_numpy(frames_n[1:].astype(f32))
        self.seg_b_a.from_numpy(frames_b[:-1].astype(f32))
        self.seg_b_b.from_numpy(frames_b[1:].astype(f32))
        self.seg_r_a.from_numpy(spine_r[:-1].astype(f32))
        self.seg_r_b.from_numpy(spine_r[1:].astype(f32))

        # --- Voxel Grid Setup ---
        # 1. Bounding Box of the spine points
        min_b = ti.Vector([float(v) for v in spine.min(axis=0)])
        max_b = ti.Vector([float(v) for v in spine.max(axis=0)])

        # Add padding for the radius + some margin for the SDF field
        padding = self.radius * 2.0 + 2.0
        self.grid_min = min_b - padding
        self.grid_max = max_b + padding
        self.grid_size = self.grid_max - self.grid_min
        self.inv_grid_size = ti.Vector([1.0 / self.grid_size[0], 1.0 / self.grid_size[1], 1.0 / self.grid_size[2]])
        self.grid_res = grid_res

        # 2. Bake the SDF
        self.bake_sdf()

    @staticmethod
    def _normalized(v):
        """v / |v| along the last axis, the way ti.Vector.normalized() did
        it (1/|v| times v, NaN for zero-length -- no epsilon)."""
        v = np.asarray(v, dtype=np.float64)
        return (1.0 / np.sqrt(np.sum(v * v, axis=-1, keepdims=True))) * v

    @staticmethod
    def _catmull_rom_batch(p0, p1, p2, p3, ts):
        """catmull_rom() for every span (leading axis) x every t in ``ts``.
        Returns shape (spans, len(ts)) + p.shape[1:]."""
        extra = (1,) * (np.ndim(p0) - 1)
        t1 = np.array(ts, dtype=np.float64).reshape((1, -1) + extra)
        t2 = np.array([t ** 2 for t in ts], dtype=np.float64).reshape(t1.shape)
        t3 = np.array([t ** 3 for t in ts], dtype=np.float64).reshape(t1.shape)
        p0, p1, p2, p3 = (np.asarray(p, dtype=np.float64)[:, None] for p in (p0, p1, p2, p3))
        return 0.5 * (
            (2.0 * p1) +
            (-p0 + p2) * t1 +
            (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2 +
            (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
        )

    def _transport_frames(self, tangents):
        """Parallel-transport normal/binormal along ``tangents`` (N, 3).
        Sequential by nature; scalar-for-scalar the old ti.Vector loop."""
        num_spine = len(tangents)
        frames_n = np.empty((num_spine, 3))
        frames_b = np.empty((num_spine, 3))

        # Initial Frame
        t0 = tangents[0]
        up = np.array([0.0, 1.0, 0.0])
        if abs(t0.dot(up)) > 0.9: up = np.array([0.0, 0.0, 1.0])
        n0 = self._normalized(_cross3(t0, up))
        frames_n[0] = n0
        frames_b[0] = self._normalized(_cross3(t0, n0))

        n_prev = n0
        for i in range(1, num_spine):
            t_prev = tangents[i - 1]
            t_curr = tangents[i]

            axis = _cross3(t_prev, t_curr)
            if math.sqrt(axis.dot(axis)) < 1e-6:
                n_curr = n_prev
            else:
                k = self._normalized(axis)
                angle = math.acos(max(-1.0, min(1.0, t_prev.dot(t_curr))))
                c = math.cos(angle)
                s = math.sin(angle)
                n_curr = n_prev * c + _cross3(k, n_prev) * s + k * k.dot(n_prev) * (1 - c)
                n_curr = self._normalized(n_curr)

            frames_n[i] = n_curr
            frames_b[i] = self._normalized(_cross3(t_curr, n_curr))
            n_prev = n_curr
        return frames_n, frames_b

    def _build_bvh(self, spine_points):
        # Python-side BVH construction over the segment AABBs (NumPy, #178)
        P = np.asarray(spine_points, dtype=np.float64)
        seg_min = np.minimum(P[:-1], P[1:])
        seg_max = np.maximum(P[:-1], P[1:])
        centers = (seg_min + seg_max) * 0.5

        # Recursive build. Node layout is preorder (parent, left subtree,
        # right subtree); each node splits at the median along its longest
        # axis after a stable sort by segment AABB centre.
        nodes = []   # [min, max, left, right, seg]

        def build_recursive(items):
            if len(items) == 0: return -1

            node_min = seg_min[items].min(axis=0)
            node_max = seg_max[items].max(axis=0)

            # Leaf node
            if len(items) == 1:
                nodes.append([node_min, node_max, -1, -1, int(items[0])])
                return len(nodes) - 1

            # Split (Longest Axis)
            ex, ey, ez = node_max - node_min
            axis = 0
            if ey > ex and ey > ez: axis = 1
            if ez > ex and ez > ey: axis = 2

            items = items[np.argsort(centers[items, axis], kind='stable')]
            mid = len(items) // 2

            curr_idx = len(nodes)
            nodes.append(None)  # Placeholder
            left_idx = build_recursive(items[:mid])
            right_idx = build_recursive(items[mid:])
            nodes[curr_idx] = [node_min, node_max, left_idx, right_idx, -1]
            return curr_idx

        build_recursive(np.arange(self.num_segments))

        # Same list-of-dicts shape as before #178, for anything inspecting it.
        self.bvh_nodes = [
            {'min': mn, 'max': mx, 'left': l, 'right': r, 'seg': s}
            for (mn, mx, l, r, s) in nodes
        ]

        # Flatten to Taichi Fields
        num_nodes = len(nodes)
        self.bvh_min = ti.Vector.field(3, dtype=ti.f32, shape=num_nodes)
        self.bvh_max = ti.Vector.field(3, dtype=ti.f32, shape=num_nodes)
        self.bvh_left = ti.field(dtype=ti.i32, shape=num_nodes)
        self.bvh_right = ti.field(dtype=ti.i32, shape=num_nodes)
        self.bvh_seg = ti.field(dtype=ti.i32, shape=num_nodes)

        self.bvh_min.from_numpy(np.array([nd[0] for nd in nodes], dtype=np.float32).reshape(num_nodes, 3))
        self.bvh_max.from_numpy(np.array([nd[1] for nd in nodes], dtype=np.float32).reshape(num_nodes, 3))
        self.bvh_left.from_numpy(np.array([nd[2] for nd in nodes], dtype=np.int32))
        self.bvh_right.from_numpy(np.array([nd[3] for nd in nodes], dtype=np.int32))
        self.bvh_seg.from_numpy(np.array([nd[4] for nd in nodes], dtype=np.int32))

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
        d = v_mid - v_linear
        dist_err = math.sqrt(d.dot(d))

        # Tangent/Angle Error Check
        tan1 = self.catmull_rom_tangent(p0, p1, p2, p3, t1)
        tan2 = self.catmull_rom_tangent(p0, p1, p2, p3, t2)
        tan_mid = self.catmull_rom_tangent(p0, p1, p2, p3, t_mid)
        
        def get_angle_err(v1, v2):
            n1, n2 = math.sqrt(v1.dot(v1)), math.sqrt(v2.dot(v2))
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

        # Ordering here is load-bearing (issue #94). Taichi materializes all
        # pending ti.field()s as ONE SNode tree at the next kernel launch or
        # Python-scope field access -- and from_numpy() is a kernel launch.
        # On Metal every SNode tree costs a buffer binding in each kernel
        # that samples the scene, against a hard ~30 cap; past it,
        # compilation dies inside generated Metal source with "'buffer'
        # attribute parameter is out of bounds", naming nothing in this
        # codebase.
        #
        # This used to read alloc -> upload -> _build_bvh(alloc+upload) ->
        # _setup_grid(alloc) -> bake, i.e. THREE interleaved
        # allocate/materialize rounds and so 3 trees per instance -- the
        # worst of the grid-backed primitives, capping a scene at ~9
        # LineSegments. Doing every allocation first and only then uploading
        # folds them into one tree (~29 instances). _setup_grid is pure
        # numpy + one allocation and touches no field, so it is safe to run
        # before the uploads; _build_bvh allocates and uploads internally,
        # so it must come last of the three.
        self._setup_grid(seg_a_np, seg_b_np, grid_res)

        # Build BVH (allocates its own fields, then uploads -- this upload is
        # what materializes seg_a/seg_b/sdf_field/bvh_* together).
        self._build_bvh(seg_a_np, seg_b_np)

        self.seg_a.from_numpy(seg_a_np)
        self.seg_b.from_numpy(seg_b_np)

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
        p_local = self.to_local(p, self.center, self.orientation)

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

# ═══════════════════════════════════════════════════════════════════════════════
#  Thread  —  comprehensive threaded interface primitive
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class _ThreadSpec:
    """Internal record for a single thread standard entry."""
    nominal_dia_mm: float    # Major diameter at gauge point (mm)
    pitch_mm: float          # Axial advance per full turn (mm)
    thread_angle_deg: float  # Full included angle: 60° (ISO/UN/NPT) or 55° (BSP/Whitworth)
    taper_rate: float        # Radial taper per unit axial length (dimensionless).
                             # 0 for straight, ~0.03125 for NPT/BSPT (1:32 on radius).
    description: str = ""


def _iso60_depth(pitch: float) -> float:
    """Thread depth for a 60° ISO/UN thread: 5/8 · (√3/2 · p)."""
    return (5.0 / 8.0) * (math.sqrt(3.0) / 2.0) * pitch


def _whitworth55_depth(pitch: float) -> float:
    """Thread depth for a 55° Whitworth/BSP thread: H = 0.9605p; depth = 2H/3."""
    return (2.0 / 3.0) * 0.9605 * pitch


def _tpi(tpi: float) -> float:
    """Convert threads-per-inch to pitch in mm."""
    return 25.4 / tpi


# ── Thread database ────────────────────────────────────────────────────────────
#
# Key format:
#   Metric coarse   "M<dia>"          e.g. "M6", "M10"
#   Metric fine     "M<dia>x<pitch>"  e.g. "M8x1", "M12x1.5"
#   Unified coarse  "#<N>-<TPI>"      e.g. "#6-32", "#10-24"
#   Unified coarse  "<frac>-<TPI>"    e.g. "1/4-20", "3/8-16"
#   Unified fine    "<size> UNF"      e.g. "1/4-28 UNF", "3/8-24 UNF"
#   NPT             "<NPS> NPT"       e.g. "1/4 NPT", "1/2 NPT"
#   BSP parallel    "G<NPS> BSP"      e.g. "G1/4 BSP", "G1/2 BSP"
#   BSP tapered     "R<NPS> BSPT"     e.g. "R1/4 BSPT", "R1/2 BSPT"
#   AN aerospace    "AN<dash>"        e.g. "AN4", "AN8" (UNF series)
#
# All diameters in millimetres; all pitches in mm/turn.
# ──────────────────────────────────────────────────────────────────────────────

THREAD_DB: dict = {

    # ── Metric coarse (ISO 261 / ISO 965) ──────────────────────────────────────
    "M1":      _ThreadSpec(1.0,    0.25,  60, 0.0, "M1 coarse"),
    "M1.2":    _ThreadSpec(1.2,    0.25,  60, 0.0, "M1.2 coarse"),
    "M1.4":    _ThreadSpec(1.4,    0.3,   60, 0.0, "M1.4 coarse"),
    "M1.6":    _ThreadSpec(1.6,    0.35,  60, 0.0, "M1.6 coarse"),
    "M2":      _ThreadSpec(2.0,    0.4,   60, 0.0, "M2 coarse"),
    "M2.5":    _ThreadSpec(2.5,    0.45,  60, 0.0, "M2.5 coarse"),
    "M3":      _ThreadSpec(3.0,    0.5,   60, 0.0, "M3 coarse"),
    "M3.5":    _ThreadSpec(3.5,    0.6,   60, 0.0, "M3.5 coarse"),
    "M4":      _ThreadSpec(4.0,    0.7,   60, 0.0, "M4 coarse"),
    "M5":      _ThreadSpec(5.0,    0.8,   60, 0.0, "M5 coarse"),
    "M6":      _ThreadSpec(6.0,    1.0,   60, 0.0, "M6 coarse"),
    "M8":      _ThreadSpec(8.0,    1.25,  60, 0.0, "M8 coarse"),
    "M10":     _ThreadSpec(10.0,   1.5,   60, 0.0, "M10 coarse"),
    "M12":     _ThreadSpec(12.0,   1.75,  60, 0.0, "M12 coarse"),
    "M14":     _ThreadSpec(14.0,   2.0,   60, 0.0, "M14 coarse"),
    "M16":     _ThreadSpec(16.0,   2.0,   60, 0.0, "M16 coarse"),
    "M18":     _ThreadSpec(18.0,   2.5,   60, 0.0, "M18 coarse"),
    "M20":     _ThreadSpec(20.0,   2.5,   60, 0.0, "M20 coarse"),
    "M22":     _ThreadSpec(22.0,   2.5,   60, 0.0, "M22 coarse"),
    "M24":     _ThreadSpec(24.0,   3.0,   60, 0.0, "M24 coarse"),
    "M27":     _ThreadSpec(27.0,   3.0,   60, 0.0, "M27 coarse"),
    "M30":     _ThreadSpec(30.0,   3.5,   60, 0.0, "M30 coarse"),
    "M33":     _ThreadSpec(33.0,   3.5,   60, 0.0, "M33 coarse"),
    "M36":     _ThreadSpec(36.0,   4.0,   60, 0.0, "M36 coarse"),
    "M42":     _ThreadSpec(42.0,   4.5,   60, 0.0, "M42 coarse"),
    "M48":     _ThreadSpec(48.0,   5.0,   60, 0.0, "M48 coarse"),

    # ── Metric fine (ISO 261) ───────────────────────────────────────────────────
    "M3x0.35":   _ThreadSpec(3.0,   0.35,  60, 0.0, "M3 fine"),
    "M4x0.5":    _ThreadSpec(4.0,   0.5,   60, 0.0, "M4 fine"),
    "M5x0.5":    _ThreadSpec(5.0,   0.5,   60, 0.0, "M5 fine"),
    "M6x0.75":   _ThreadSpec(6.0,   0.75,  60, 0.0, "M6 fine"),
    "M8x1":      _ThreadSpec(8.0,   1.0,   60, 0.0, "M8 fine"),
    "M10x1":     _ThreadSpec(10.0,  1.0,   60, 0.0, "M10 extra-fine"),
    "M10x1.25":  _ThreadSpec(10.0,  1.25,  60, 0.0, "M10 fine"),
    "M12x1.25":  _ThreadSpec(12.0,  1.25,  60, 0.0, "M12 fine"),
    "M12x1.5":   _ThreadSpec(12.0,  1.5,   60, 0.0, "M12 fine 1.5p"),
    "M14x1.5":   _ThreadSpec(14.0,  1.5,   60, 0.0, "M14 fine"),
    "M16x1.5":   _ThreadSpec(16.0,  1.5,   60, 0.0, "M16 fine"),
    "M18x1.5":   _ThreadSpec(18.0,  1.5,   60, 0.0, "M18 fine"),
    "M20x1.5":   _ThreadSpec(20.0,  1.5,   60, 0.0, "M20 fine"),
    "M22x1.5":   _ThreadSpec(22.0,  1.5,   60, 0.0, "M22 fine"),
    "M24x2":     _ThreadSpec(24.0,  2.0,   60, 0.0, "M24 fine"),
    "M30x2":     _ThreadSpec(30.0,  2.0,   60, 0.0, "M30 fine"),
    "M36x3":     _ThreadSpec(36.0,  3.0,   60, 0.0, "M36 fine"),

    # ── UNC — Unified National Coarse (ASME B1.1) ──────────────────────────────
    "#0-80":    _ThreadSpec(1.524,  _tpi(80),  60, 0.0, "#0-80 UNC (also UNF)"),
    "#1-64":    _ThreadSpec(1.854,  _tpi(64),  60, 0.0, "#1-64 UNC"),
    "#2-56":    _ThreadSpec(2.184,  _tpi(56),  60, 0.0, "#2-56 UNC"),
    "#3-48":    _ThreadSpec(2.515,  _tpi(48),  60, 0.0, "#3-48 UNC"),
    "#4-40":    _ThreadSpec(2.845,  _tpi(40),  60, 0.0, "#4-40 UNC"),
    "#5-40":    _ThreadSpec(3.175,  _tpi(40),  60, 0.0, "#5-40 UNC"),
    "#6-32":    _ThreadSpec(3.505,  _tpi(32),  60, 0.0, "#6-32 UNC"),
    "#8-32":    _ThreadSpec(4.166,  _tpi(32),  60, 0.0, "#8-32 UNC"),
    "#10-24":   _ThreadSpec(4.826,  _tpi(24),  60, 0.0, "#10-24 UNC"),
    "#12-24":   _ThreadSpec(5.486,  _tpi(24),  60, 0.0, "#12-24 UNC"),
    "1/4-20":   _ThreadSpec(6.35,   _tpi(20),  60, 0.0, "1/4-20 UNC"),
    "5/16-18":  _ThreadSpec(7.938,  _tpi(18),  60, 0.0, "5/16-18 UNC"),
    "3/8-16":   _ThreadSpec(9.525,  _tpi(16),  60, 0.0, "3/8-16 UNC"),
    "7/16-14":  _ThreadSpec(11.112, _tpi(14),  60, 0.0, "7/16-14 UNC"),
    "1/2-13":   _ThreadSpec(12.7,   _tpi(13),  60, 0.0, "1/2-13 UNC"),
    "9/16-12":  _ThreadSpec(14.288, _tpi(12),  60, 0.0, "9/16-12 UNC"),
    "5/8-11":   _ThreadSpec(15.875, _tpi(11),  60, 0.0, "5/8-11 UNC"),
    "3/4-10":   _ThreadSpec(19.05,  _tpi(10),  60, 0.0, "3/4-10 UNC"),
    "7/8-9":    _ThreadSpec(22.225, _tpi(9),   60, 0.0, "7/8-9 UNC"),
    "1-8":      _ThreadSpec(25.4,   _tpi(8),   60, 0.0, "1-8 UNC"),
    "1 1/4-7":  _ThreadSpec(31.75,  _tpi(7),   60, 0.0, "1 1/4-7 UNC"),
    "1 1/2-6":  _ThreadSpec(38.1,   _tpi(6),   60, 0.0, "1 1/2-6 UNC"),

    # ── UNF — Unified National Fine (ASME B1.1) ────────────────────────────────
    "#1-72 UNF":    _ThreadSpec(1.854,  _tpi(72),  60, 0.0, "#1-72 UNF"),
    "#2-64 UNF":    _ThreadSpec(2.184,  _tpi(64),  60, 0.0, "#2-64 UNF"),
    "#3-56 UNF":    _ThreadSpec(2.515,  _tpi(56),  60, 0.0, "#3-56 UNF"),
    "#4-48 UNF":    _ThreadSpec(2.845,  _tpi(48),  60, 0.0, "#4-48 UNF"),
    "#5-44 UNF":    _ThreadSpec(3.175,  _tpi(44),  60, 0.0, "#5-44 UNF"),
    "#6-40 UNF":    _ThreadSpec(3.505,  _tpi(40),  60, 0.0, "#6-40 UNF"),
    "#8-36 UNF":    _ThreadSpec(4.166,  _tpi(36),  60, 0.0, "#8-36 UNF"),
    "#10-32 UNF":   _ThreadSpec(4.826,  _tpi(32),  60, 0.0, "#10-32 UNF"),
    "#12-28 UNF":   _ThreadSpec(5.486,  _tpi(28),  60, 0.0, "#12-28 UNF"),
    "1/4-28 UNF":   _ThreadSpec(6.35,   _tpi(28),  60, 0.0, "1/4-28 UNF"),
    "5/16-24 UNF":  _ThreadSpec(7.938,  _tpi(24),  60, 0.0, "5/16-24 UNF"),
    "3/8-24 UNF":   _ThreadSpec(9.525,  _tpi(24),  60, 0.0, "3/8-24 UNF"),
    "7/16-20 UNF":  _ThreadSpec(11.112, _tpi(20),  60, 0.0, "7/16-20 UNF"),
    "1/2-20 UNF":   _ThreadSpec(12.7,   _tpi(20),  60, 0.0, "1/2-20 UNF"),
    "9/16-18 UNF":  _ThreadSpec(14.288, _tpi(18),  60, 0.0, "9/16-18 UNF"),
    "5/8-18 UNF":   _ThreadSpec(15.875, _tpi(18),  60, 0.0, "5/8-18 UNF"),
    "3/4-16 UNF":   _ThreadSpec(19.05,  _tpi(16),  60, 0.0, "3/4-16 UNF"),
    "7/8-14 UNF":   _ThreadSpec(22.225, _tpi(14),  60, 0.0, "7/8-14 UNF"),
    "1-12 UNF":     _ThreadSpec(25.4,   _tpi(12),  60, 0.0, "1-12 UNF"),
    "1-14 UNF":     _ThreadSpec(25.4,   _tpi(14),  60, 0.0, "1-14 UNF"),

    # ── NPT — National Pipe Taper (ASME B1.20.1) ──────────────────────────────
    # Major diameter = OD at the gauge point.
    # Taper: 3/4 in/ft on diameter = 1/32 in/in on radius = 0.03125 (dimensionless).
    "1/16 NPT":  _ThreadSpec(6.502,   _tpi(27),   60, 0.03125, "1/16 NPT"),
    "1/8 NPT":   _ThreadSpec(10.287,  _tpi(27),   60, 0.03125, "1/8 NPT"),
    "1/4 NPT":   _ThreadSpec(13.716,  _tpi(18),   60, 0.03125, "1/4 NPT"),
    "3/8 NPT":   _ThreadSpec(17.145,  _tpi(18),   60, 0.03125, "3/8 NPT"),
    "1/2 NPT":   _ThreadSpec(21.336,  _tpi(14),   60, 0.03125, "1/2 NPT"),
    "3/4 NPT":   _ThreadSpec(26.670,  _tpi(14),   60, 0.03125, "3/4 NPT"),
    "1 NPT":     _ThreadSpec(33.401,  _tpi(11.5), 60, 0.03125, "1 NPT"),
    "1 1/4 NPT": _ThreadSpec(42.164,  _tpi(11.5), 60, 0.03125, "1 1/4 NPT"),
    "1 1/2 NPT": _ThreadSpec(48.260,  _tpi(11.5), 60, 0.03125, "1 1/2 NPT"),
    "2 NPT":     _ThreadSpec(60.325,  _tpi(11.5), 60, 0.03125, "2 NPT"),
    "2 1/2 NPT": _ThreadSpec(73.025,  _tpi(8),    60, 0.03125, "2 1/2 NPT"),
    "3 NPT":     _ThreadSpec(88.900,  _tpi(8),    60, 0.03125, "3 NPT"),

    # ── BSPP — British Standard Pipe Parallel  G-series (ISO 228 / BS 2779) ────
    # 55° Whitworth thread form; straight (parallel).
    "G1/8 BSP":    _ThreadSpec(9.728,   _tpi(28), 55, 0.0,     "G1/8 BSPP"),
    "G1/4 BSP":    _ThreadSpec(13.157,  _tpi(19), 55, 0.0,     "G1/4 BSPP"),
    "G3/8 BSP":    _ThreadSpec(16.662,  _tpi(19), 55, 0.0,     "G3/8 BSPP"),
    "G1/2 BSP":    _ThreadSpec(20.955,  _tpi(14), 55, 0.0,     "G1/2 BSPP"),
    "G5/8 BSP":    _ThreadSpec(22.911,  _tpi(14), 55, 0.0,     "G5/8 BSPP"),
    "G3/4 BSP":    _ThreadSpec(26.441,  _tpi(14), 55, 0.0,     "G3/4 BSPP"),
    "G1 BSP":      _ThreadSpec(33.249,  _tpi(11), 55, 0.0,     "G1 BSPP"),
    "G1 1/4 BSP":  _ThreadSpec(41.910,  _tpi(11), 55, 0.0,     "G1 1/4 BSPP"),
    "G1 1/2 BSP":  _ThreadSpec(47.803,  _tpi(11), 55, 0.0,     "G1 1/2 BSPP"),
    "G2 BSP":      _ThreadSpec(59.614,  _tpi(11), 55, 0.0,     "G2 BSPP"),

    # ── BSPT — British Standard Pipe Taper  R-series (ISO 7 / BS 21) ──────────
    # 55° Whitworth thread form; taper 1:16 on diameter = 1/32 on radius = 0.03125.
    "R1/8 BSPT":   _ThreadSpec(9.728,   _tpi(28), 55, 0.03125, "R1/8 BSPT"),
    "R1/4 BSPT":   _ThreadSpec(13.157,  _tpi(19), 55, 0.03125, "R1/4 BSPT"),
    "R3/8 BSPT":   _ThreadSpec(16.662,  _tpi(19), 55, 0.03125, "R3/8 BSPT"),
    "R1/2 BSPT":   _ThreadSpec(20.955,  _tpi(14), 55, 0.03125, "R1/2 BSPT"),
    "R3/4 BSPT":   _ThreadSpec(26.441,  _tpi(14), 55, 0.03125, "R3/4 BSPT"),
    "R1 BSPT":     _ThreadSpec(33.249,  _tpi(11), 55, 0.03125, "R1 BSPT"),
    "R1 1/4 BSPT": _ThreadSpec(41.910,  _tpi(11), 55, 0.03125, "R1 1/4 BSPT"),
    "R1 1/2 BSPT": _ThreadSpec(47.803,  _tpi(11), 55, 0.03125, "R1 1/2 BSPT"),
    "R2 BSPT":     _ThreadSpec(59.614,  _tpi(11), 55, 0.03125, "R2 BSPT"),

    # ── AN / MS Aerospace (MIL-DTL-5685 / AS4536) ─────────────────────────────
    # AN fittings use standard UNF threads; dash number encodes tube OD.
    # Thread call-out: AN3 = #10-32 UNF, AN4 = 1/4-28 UNF, etc.
    "AN3":  _ThreadSpec(4.826,  _tpi(32), 60, 0.0, "AN3 (#10-32 UNF)"),
    "AN4":  _ThreadSpec(6.35,   _tpi(28), 60, 0.0, "AN4 (1/4-28 UNF)"),
    "AN5":  _ThreadSpec(7.938,  _tpi(24), 60, 0.0, "AN5 (5/16-24 UNF)"),
    "AN6":  _ThreadSpec(9.525,  _tpi(24), 60, 0.0, "AN6 (3/8-24 UNF)"),
    "AN8":  _ThreadSpec(12.7,   _tpi(20), 60, 0.0, "AN8 (1/2-20 UNF)"),
    "AN10": _ThreadSpec(15.875, _tpi(18), 60, 0.0, "AN10 (5/8-18 UNF)"),
    "AN12": _ThreadSpec(19.05,  _tpi(16), 60, 0.0, "AN12 (3/4-16 UNF)"),
    "AN16": _ThreadSpec(25.4,   _tpi(12), 60, 0.0, "AN16 (1-12 UNF)"),
    "AN20": _ThreadSpec(31.75,  _tpi(12), 60, 0.0, "AN20 (1 1/4-12 UNF)"),
    "AN24": _ThreadSpec(38.1,   _tpi(12), 60, 0.0, "AN24 (1 1/2-12 UNF)"),
    "AN32": _ThreadSpec(50.8,   _tpi(12), 60, 0.0, "AN32 (2-12 UNF)"),
}


def lookup_thread(designation: str) -> _ThreadSpec:
    """
    Return the ``_ThreadSpec`` for *designation*.

    Raises ``KeyError`` with a helpful message listing close matches.
    """
    if designation in THREAD_DB:
        return THREAD_DB[designation]
    # Suggest similar keys
    low = designation.lower()
    close = [k for k in THREAD_DB if low in k.lower() or k.lower() in low]
    hint  = f"  Did you mean: {close[:5]}" if close else ""
    raise KeyError(
        f"Thread designation {designation!r} not found in THREAD_DB.{hint}\n"
        f"Call list_threads() for a full list."
    )


def list_threads(pattern: str = "") -> list:
    """
    Return a sorted list of all thread designations, optionally filtered.

    Example::

        list_threads("NPT")    # all NPT entries
        list_threads("M")      # all metric entries
        list_threads("AN")     # all AN aerospace entries
    """
    keys = sorted(THREAD_DB.keys())
    if pattern:
        keys = [k for k in keys if pattern.upper() in k.upper()]
    return keys


# ── Thread SDF primitive ───────────────────────────────────────────────────────

@ti.data_oriented
class Thread(Primitives):
    """
    Analytically-defined threaded interface geometry.

    Generates an SDF-based helical thread profile suitable for visualisation,
    CSG boolean operations (cutting internal threads into bosses), and BVH-
    accelerated ray-marching.

    Supports every standard in ``THREAD_DB``: ISO metric coarse/fine, UNC,
    UNF, NPT, BSPP (G-series), BSPT (R-series), and AN/MS aerospace.

    The thread axis is the **local Y axis** (world Y by default).  Use
    ``orientation`` to re-orient.

    Parameters
    ----------
    designation : str
        Thread standard key, e.g. ``"M8"``, ``"1/4-28 UNF"``, ``"AN6"``,
        ``"1/4 NPT"``, ``"G1/4 BSP"``.  Call ``list_threads()`` for all keys.
    length : float, optional
        Axial engagement length in scene units (mm).  Defaults to 5 full turns.
    external : bool
        ``True`` (default) for an external thread (boss / male fitting).
        ``False`` for an internal thread pocket (tapped hole / female fitting).
        For internal threads the SDF is negated so the solid region is the
        bore+thread pocket; subtract from a boss using CSG to cut the thread.
    center : ti.Vector([x, y, z]), optional
    orientation : ti.Vector([qx, qy, qz, qw]), optional

    Examples
    --------
    External M10 thread boss on an injector port::

        thread = Thread("M10", length=12.0)
        thread.material = mat.stainless_316

    Tapped M10 hole (cut into a flange)::

        flange = Cylinder(radius=20, height=25, center=ti.Vector([0, 0, 0]))
        tap    = Thread("M10", length=18.0, external=False)
        flange.subtraction(tap)

    AN-6 (3/8-24 UNF) fuel-line boss::

        boss = Thread("AN6", length=20.0, center=ti.Vector([0, 80, 0]))
        boss.material = mat.Al6061_T6

    1/4 NPT pressure transducer port (tapered, external)::

        npt_port = Thread("1/4 NPT", length=15.0)
    """

    def __init__(self,
                 designation: str,
                 length: Optional[float] = None,
                 external: bool = True,
                 center=None,
                 orientation=None,
                 **kwargs):
        super().__init__(**kwargs)

        spec = lookup_thread(designation)

        # ── Core geometry parameters (Python floats, baked into SDF at JIT) ──
        self.major_r      = spec.nominal_dia_mm / 2.0
        self.pitch        = spec.pitch_mm                          # mm/turn
        self.taper_r      = spec.taper_rate                        # dimensionless
        self.external     = external
        self.designation  = designation
        self.description  = spec.description

        # Thread depth (major_r → minor_r)
        if spec.thread_angle_deg == 55:
            depth = _whitworth55_depth(spec.pitch_mm)
        else:
            depth = _iso60_depth(spec.pitch_mm)
        self.thread_depth = depth
        self.minor_r      = self.major_r - depth

        # Default length = 5 full turns
        if length is None:
            length = spec.pitch_mm * 5.0
        self.half_len = length / 2.0
        self.length   = length

        # Centre and orientation
        self.center      = center      if center      is not None else ti.Vector([0.0, 0.0, 0.0])
        self.orientation = orientation if orientation is not None else ti.Vector([0.0, 0.0, 0.0, 1.0])

        # BVH half-extents (cylinder that bounds the thread, used by _build_bvh)
        self.bounds = ti.Vector([self.major_r, self.half_len, self.major_r])

    def aabb_hint(self):
        b = self.bounds
        return ((-float(b[0]), -float(b[1]), -float(b[2])),
                (float(b[0]), float(b[1]), float(b[2])))

    # ── SDF ───────────────────────────────────────────────────────────────────

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        """
        Signed distance to the threaded surface.

        The SDF models a triangular thread form (simplified ISO 60° / Whitworth
        55° profile) wound around a cylinder.  The result is an accurate
        implicit representation suitable for real-time ray-marching and CSG.

        Physics of the helix phase unwrap
        ----------------------------------
        For a point at cylindrical coordinates (r, θ, h):

            φ  = θ - (2π / pitch) · h       ← unwrap helix into flat phase
            φ′ = fmod(φ, 2π) ∈ [−π, π]      ← fold back to one period
            t  = |φ′| / π ∈ [0, 1]           ← 0 = crest, 1 = root
            r_surface = major_r − thread_depth · t + taper · h

        For external threads:  d = r − r_surface  (negative inside)
        For internal threads:  d = r_surface − r  (negative inside bore)
        Both intersected with axial half-plane to give finite length.
        """
        # Transform to local frame (thread axis = local +Y)
        p_local = self.to_local(p, self.center, self.orientation)

        r = ti.math.sqrt(p_local.x * p_local.x + p_local.z * p_local.z)
        h = p_local.y

        # Unwrap helix phase and fold into [−π, π]
        phi  = ti.math.atan2(p_local.z, p_local.x)
        phi -= (2.0 * math.pi / self.pitch) * h
        phi  = phi - 2.0 * math.pi * ti.math.floor(phi / (2.0 * math.pi) + 0.5)

        # Thread profile: 0 = crest (r = major_r), 1 = root (r = minor_r)
        t = ti.abs(phi) / math.pi

        # Surface radius (with axial taper for NPT / BSPT)
        r_surf = self.major_r + self.taper_r * h - self.thread_depth * t

        # Axial clamp
        d_axial = ti.abs(h) - self.half_len

        # Radial distance: positive outside the thread surface for external,
        # positive inside the bore for internal.  Sign is baked in at JIT time.
        _sign = ti.static(1.0 if self.external else -1.0)
        d_radial = _sign * (r - r_surf)

        return ti.max(d_radial, d_axial)

    # ── Helpers ───────────────────────────────────────────────────────────────

    def print_spec(self):
        """Print a concise engineering summary of this thread."""
        bar = "─" * 50
        print(f"\n{bar}")
        print(f"  Thread: {self.designation}  ({self.description})")
        print(bar)
        print(f"  Major diameter : {self.major_r*2:.3f} mm")
        print(f"  Minor diameter : {self.minor_r*2:.3f} mm")
        print(f"  Pitch          : {self.pitch:.4f} mm  "
              f"({25.4/self.pitch:.2f} TPI)")
        print(f"  Thread depth   : {self.thread_depth:.4f} mm")
        taper_str = (f"{self.taper_r:.5f} rad/unit  (tapered)"
                     if self.taper_r > 0 else "straight")
        print(f"  Taper          : {taper_str}")
        print(f"  Engagement len : {self.length:.2f} mm  "
              f"({self.length/self.pitch:.1f} turns)")
        print(f"  Type           : {'External (boss)' if self.external else 'Internal (tapped hole)'}")
        print(bar + "\n")


# ===========================================================================
# IQ-inspired SDF primitives  (iquilezles.org/articles/distfunctions)
# ===========================================================================

@ti.data_oriented
class RoundedBox(Primitives):
    """Box with uniformly rounded edges and corners.

    Parameters
    ----------
    center : ti.Vector([x, y, z])
    bounds : ti.Vector([hx, hy, hz])  — half-extents (before rounding)
    radius : float                     — edge/corner rounding radius
    orientation : quaternion (xyzw)
    """
    def __init__(self, center, bounds, radius=1.0,
                 orientation=ti.Vector([0.0, 0.0, 0.0, 1.0]), **kwargs):
        super().__init__(**kwargs)
        self.center      = center
        self.bounds      = bounds
        self.radius      = float(radius)
        self.orientation = orientation

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        p_local = self.to_local(p, self.center, self.orientation)
        q = ti.abs(p_local) - self.bounds + self.radius
        return (ti.Vector([ti.max(q.x, 0.0),
                           ti.max(q.y, 0.0),
                           ti.max(q.z, 0.0)]).norm()
                + ti.min(ti.max(q.x, ti.max(q.y, q.z)), 0.0)
                - self.radius)

    def aabb_hint(self):
        b = self.bounds
        return ((-float(b[0]), -float(b[1]), -float(b[2])),
                (float(b[0]), float(b[1]), float(b[2])))


@ti.data_oriented
class Ellipsoid(Primitives):
    """Ellipsoid (approximate exact SDF — IQ sdEllipsoid).

    Parameters
    ----------
    center : ti.Vector([x, y, z])
    radii  : ti.Vector([rx, ry, rz])  — per-axis radii, along the local axes
             before `orientation` is applied
    orientation : quaternion (xyzw)
    """
    def __init__(self, center, radii,
                 orientation=ti.Vector([0.0, 0.0, 0.0, 1.0]), **kwargs):
        super().__init__(**kwargs)
        self.center      = center
        self.radii       = radii
        self.orientation = orientation

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        q  = self.to_local(p, self.center, self.orientation)
        r  = self.radii
        k0 = (q / r).norm()
        k1 = (q / (r * r)).norm()
        return k0 * (k0 - 1.0) / k1

    def aabb_hint(self):
        r = self.radii
        return ((-float(r[0]), -float(r[1]), -float(r[2])),
                (float(r[0]), float(r[1]), float(r[2])))


@ti.data_oriented
class HexPrism(Primitives):
    """Regular hexagonal prism standing upright along Y (IQ sdHexPrism).

    Parameters
    ----------
    center : ti.Vector([x, y, z])
    radius : float  — circumradius (centre to vertex)
    height : float  — total height along Y
    orientation : quaternion (xyzw)
    """
    def __init__(self, center, radius, height,
                 orientation=ti.Vector([0.0, 0.0, 0.0, 1.0]), **kwargs):
        super().__init__(**kwargs)
        self.center      = center
        self.radius      = float(radius)
        self.height      = float(height)
        self.orientation = orientation

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        p_local = self.to_local(p, self.center, self.orientation)
        # Hex in XZ plane, prism along Y
        kx = -0.8660254  # -sqrt(3)/2
        ky =  0.5
        kz =  0.57735027  # 1/sqrt(3)
        qx = ti.abs(p_local.x)
        qz = ti.abs(p_local.z)
        dot_val   = ti.min(kx * qx + ky * qz, 0.0)
        qx        = qx - 2.0 * dot_val * kx
        qz        = qz - 2.0 * dot_val * ky
        r         = self.radius
        dx        = ti.Vector([qx - ti.math.clamp(qx, -kz * r, kz * r),
                               qz - r]).norm() * (1.0 if qz - r > 0.0 else -1.0)
        dy        = ti.abs(p_local.y) - self.height * 0.5
        return ti.min(ti.max(dx, dy), 0.0) + ti.Vector([ti.max(dx, 0.0),
                                                         ti.max(dy, 0.0)]).norm()

    def aabb_hint(self):
        # Circumradius bounds the hexagon within a square of the same
        # half-width on each axis.
        r = float(self.radius)
        hh = float(self.height) * 0.5
        return ((-r, -hh, -r), (r, hh, r))


@ti.data_oriented
class Octahedron(Primitives):
    """Regular octahedron (exact SDF — IQ sdOctahedron).

    Parameters
    ----------
    center : ti.Vector([x, y, z])
    size   : float  — half-extent along each axis (vertex distance from centre)
    orientation : quaternion (xyzw)
    """
    def __init__(self, center, size,
                 orientation=ti.Vector([0.0, 0.0, 0.0, 1.0]), **kwargs):
        super().__init__(**kwargs)
        self.center      = center
        self.size        = float(size)
        self.orientation = orientation

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        p_local = self.to_local(p, self.center, self.orientation)
        q  = ti.abs(p_local)
        s  = self.size
        m  = q.x + q.y + q.z - s
        # Closest region selection
        qr = ti.Vector([0.0, 0.0, 0.0])
        if 3.0 * q.x < m:
            qr = ti.Vector([q.x, q.y, q.z])
        elif 3.0 * q.y < m:
            qr = ti.Vector([q.y, q.z, q.x])
        elif 3.0 * q.z < m:
            qr = ti.Vector([q.z, q.x, q.y])
        else:
            return m * 0.57735027  # inside: uniform distance
        k = ti.math.clamp(0.5 * (qr.z - qr.y + s), 0.0, s)
        return ti.Vector([qr.x, qr.y - s + k, qr.z - k]).norm()

    def aabb_hint(self):
        s = float(self.size)
        return ((-s, -s, -s), (s, s, s))


@ti.data_oriented
class RoundedCylinder(Primitives):
    """Cylinder with rounded top/bottom edges.

    Parameters
    ----------
    center      : ti.Vector([x, y, z])
    radius      : float  — cylinder radius (outer, including the rounding)
    rounding    : float  — edge rounding radius (<= radius and <= height/2)
    height      : float  — total height (including the rounding)
    orientation : quaternion (xyzw)

    Issue #171: this used IQ's sdRoundedCylinder verbatim, whose outer
    radius is ``2*ra`` and whose height grows by ``2*rb`` -- a part came out
    twice as wide and ``2*rounding`` taller than documented. The rounding is
    now inset so ``radius`` and ``height`` are the outer dimensions.
    """
    def __init__(self, center, radius, rounding, height,
                 orientation=ti.Vector([0.0, 0.0, 0.0, 1.0]), **kwargs):
        super().__init__(**kwargs)
        self.center      = center
        self.radius      = float(radius)
        self.rounding    = float(rounding)
        self.height      = float(height)
        self.orientation = orientation

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        p_local = self.to_local(p, self.center, self.orientation)
        ra = self.radius
        rb = self.rounding
        h  = self.height * 0.5
        d  = ti.Vector([ti.Vector([p_local.x, p_local.z]).norm() - ra + rb,
                        ti.abs(p_local.y) - h + rb])
        return (ti.min(ti.max(d.x, d.y), 0.0)
                + ti.Vector([ti.max(d.x, 0.0), ti.max(d.y, 0.0)]).norm()
                - rb)

    def aabb_hint(self):
        rr = float(self.radius)
        hh = float(self.height) * 0.5
        return ((-rr, -hh, -rr), (rr, hh, rr))


@ti.data_oriented
class Link(Primitives):
    """Chain link — a torus bent into a U shape (IQ sdLink).

    Parameters
    ----------
    center      : ti.Vector([x, y, z])
    length      : float  — half-length of the straight section
    ring_radius : float  — radius of the torus ring centreline
    tube_radius : float  — radius of the tube cross-section
    orientation : quaternion (xyzw)
    """
    def __init__(self, center, length, ring_radius, tube_radius,
                 orientation=ti.Vector([0.0, 0.0, 0.0, 1.0]), **kwargs):
        super().__init__(**kwargs)
        self.center      = center
        self.length      = float(length)
        self.ring_r      = float(ring_radius)
        self.tube_r      = float(tube_radius)
        self.orientation = orientation

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        p_local = self.to_local(p, self.center, self.orientation)
        le = self.length
        q  = ti.Vector([p_local.x,
                        ti.max(ti.abs(p_local.y) - le, 0.0),
                        p_local.z])
        return (ti.Vector([ti.Vector([q.x, q.y]).norm() - self.ring_r,
                           q.z]).norm()
                - self.tube_r)

    def aabb_hint(self):
        xy = float(self.ring_r) + float(self.tube_r)
        yy = float(self.length) + float(self.ring_r) + float(self.tube_r)
        z = float(self.tube_r)
        return ((-xy, -yy, -z), (xy, yy, z))


@ti.data_oriented
class TriangularPrism(Primitives):
    """Equilateral triangular prism along Z axis (IQ sdTriPrism).

    Parameters
    ----------
    center      : ti.Vector([x, y, z])
    base_radius : float  — circumradius of the equilateral triangle cross-section
    height      : float  — total length along Z
    orientation : quaternion (xyzw)
    """
    def __init__(self, center, base_radius, height,
                 orientation=ti.Vector([0.0, 0.0, 0.0, 1.0]), **kwargs):
        super().__init__(**kwargs)
        self.center      = center
        self.base_radius = float(base_radius)
        self.height      = float(height)
        self.orientation = orientation

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        p_local = self.to_local(p, self.center, self.orientation)
        hx = self.base_radius       # circumradius  → IQ h.x
        hy = self.height * 0.5     # half-length along Z → IQ h.y
        q  = ti.abs(p_local)
        return ti.max(q.z - hy,
                      ti.max(q.x * 0.866025 + p_local.y * 0.5, -p_local.y) - hx * 0.5)

    def aabb_hint(self):
        # Interior constraints (q.x*0.866025 + y*0.5 <= hx*0.5, y >= -hx*0.5)
        # give y in [-hx/2, hx] and |x| up to hx*sqrt(3)/2 ~= 0.866*hx; use
        # the full hx as the x bound for a simple, safely conservative box.
        hx = float(self.base_radius)
        hy = float(self.height) * 0.5
        return ((-hx, -0.5 * hx, -hy), (hx, hx, hy))


@ti.data_oriented
class CutSphere(Primitives):
    """Sphere with a flat planar cap (IQ sdCutSphere).

    The cut plane is horizontal at y = cut_height (in local space).
    cut_height = 0 gives a hemisphere; cut_height > 0 gives a small cap;
    cut_height < 0 gives more than a hemisphere.
    Requires abs(cut_height) < radius.

    Parameters
    ----------
    center     : ti.Vector([x, y, z])
    radius     : float  — sphere radius
    cut_height : float  — y-coordinate of the cut plane (|cut_height| < radius)
    orientation : quaternion (xyzw)
    """
    def __init__(self, center, radius, cut_height,
                 orientation=ti.Vector([0.0, 0.0, 0.0, 1.0]), **kwargs):
        super().__init__(**kwargs)
        self.center      = center
        self.radius      = float(radius)
        self.cut_height  = float(cut_height)
        self.orientation = orientation

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        p_local = self.to_local(p, self.center, self.orientation)
        r  = self.radius
        h  = self.cut_height
        w  = ti.sqrt(r * r - h * h)   # radius of the cut circle
        qx = ti.Vector([p_local.x, p_local.z]).norm()
        qy = p_local.y
        s  = (h - r) * qx * qx + w * w * (h + r - 2.0 * qy)
        result = 0.0
        if s < 0.0:
            result = ti.sqrt(qx * qx + qy * qy) - r
        elif qx < w:
            result = h - qy
        else:
            result = ti.sqrt((qx - w) * (qx - w) + (qy - h) * (qy - h))
        return result

    def aabb_hint(self):
        r = float(self.radius)
        return ((-r, -r, -r), (r, r, r))


@ti.data_oriented
class CutHollowSphere(Primitives):
    """Hollow spherical shell with a top opening (IQ sdCutHollowSphere).

    Parameters
    ----------
    center     : ti.Vector([x, y, z])
    radius     : float  — sphere radius
    cut_height : float  — height of the cut plane (cut_height > -radius)
    thickness  : float  — shell wall thickness
    orientation : quaternion (xyzw)
    """
    def __init__(self, center, radius, cut_height, thickness,
                 orientation=ti.Vector([0.0, 0.0, 0.0, 1.0]), **kwargs):
        super().__init__(**kwargs)
        self.center      = center
        self.radius      = float(radius)
        self.cut_height  = float(cut_height)
        self.thickness   = float(thickness)
        self.orientation = orientation

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        p_local = self.to_local(p, self.center, self.orientation)
        r  = self.radius
        h  = self.cut_height
        t  = self.thickness
        w  = ti.sqrt(r * r - h * h)   # radius of the cut circle
        qx = ti.Vector([p_local.x, p_local.z]).norm()
        qy = p_local.y
        result = 0.0
        if h * qx < w * qy:
            dx = qx - w
            dy = qy - h
            result = ti.sqrt(dx * dx + dy * dy) - t
        else:
            result = ti.abs(ti.sqrt(qx * qx + qy * qy) - r) - t
        return result

    def aabb_hint(self):
        # The `else` branch's outer-wall zero-crossing is at radius r+t
        # (sqrt(qx^2+qy^2) == r+t), not just r — the shell thickness bulges
        # outward past the nominal sphere radius.
        rr = float(self.radius) + float(self.thickness)
        return ((-rr, -rr, -rr), (rr, rr, rr))


@ti.data_oriented
class SolidAngle(Primitives):
    """Cone-capped sphere sector — a pac-man wedge from a sphere (IQ sdSolidAngle).

    Parameters
    ----------
    center     : ti.Vector([x, y, z])
    radius     : float  — sphere radius
    half_angle : float  — half opening angle in radians (e.g. math.pi/4 for 45°)
    orientation : quaternion (xyzw)
    """
    def __init__(self, center, radius, half_angle,
                 orientation=ti.Vector([0.0, 0.0, 0.0, 1.0]), **kwargs):
        super().__init__(**kwargs)
        self.center      = center
        self.radius      = float(radius)
        self.half_angle  = float(half_angle)
        self.orientation = orientation

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        p_local = self.to_local(p, self.center, self.orientation)
        ra  = self.radius
        ang = self.half_angle
        cx  = ti.sin(ang)   # c = (sin, cos)
        cy  = ti.cos(ang)
        qx  = ti.Vector([p_local.x, p_local.z]).norm()
        qy  = p_local.y
        l   = ti.sqrt(qx * qx + qy * qy) - ra
        # clamp dot(q, c) to [0, ra]
        dot_qc = ti.math.clamp(qx * cx + qy * cy, 0.0, ra)
        mx  = qx - cx * dot_qc
        my  = qy - cy * dot_qc
        m   = ti.sqrt(mx * mx + my * my)
        sgn = 1.0 if (cy * qx - cx * qy) > 0.0 else -1.0
        return ti.max(l, m * sgn)

    def aabb_hint(self):
        r = float(self.radius)
        return ((-r, -r, -r), (r, r, r))


# ── IQ Set 3 ──────────────────────────────────────────────────────────────────

@ti.data_oriented
class RoundCone(Primitives):
    """Tapered round cone — a capsule with different end radii (IQ sdRoundCone).

    The axis runs along +Y.  The base disc (radius ``r1``) sits at y = -height/2
    and the apex disc (radius ``r2``) sits at y = +height/2.  When ``r2 == 0``
    it is a pointed cone; when ``r1 == r2`` it becomes a capsule.

    Parameters
    ----------
    center      : ti.Vector([x, y, z])
    r1          : float — base radius (bottom, y = -height/2)
    r2          : float — apex radius (top,  y = +height/2)
    height      : float — total height
    orientation : quaternion (xyzw)
    """
    def __init__(self, center, r1, r2, height,
                 orientation=ti.Vector([0.0, 0.0, 0.0, 1.0]), **kwargs):
        super().__init__(**kwargs)
        self.center      = center
        self.r1          = float(r1)
        self.r2          = float(r2)
        self.height      = float(height)
        self.orientation = orientation

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        p_local = self.to_local(p, self.center, self.orientation)
        r1, r2, h = self.r1, self.r2, self.height
        # Shift so base at y=0, apex at y=h
        py = p_local.y + h * 0.5
        b  = (r1 - r2) / h
        a  = ti.sqrt(ti.max(1.0 - b * b, 0.0))
        qx = ti.Vector([p_local.x, p_local.z]).norm()
        qy = py
        k  = qx * (-b) + qy * a
        dist = 0.0
        if k < 0.0:
            dist = ti.sqrt(qx * qx + qy * qy) - r1
        elif k > a * h:
            dist = ti.sqrt(qx * qx + (qy - h) * (qy - h)) - r2
        else:
            dist = qx * a + qy * b - r1
        return dist

    def aabb_hint(self):
        rr = max(float(self.r1), float(self.r2))
        hh = float(self.height) * 0.5
        return ((-rr, -hh - float(self.r1), -rr), (rr, hh + float(self.r2), rr))


@ti.data_oriented
class DeathStar(Primitives):
    """Sphere with a spherical hollow carved from one side (IQ sdDeathStar).

    The main sphere has radius ``ra`` centred at the origin.  A second sphere of
    radius ``rb`` is positioned at (``d``, 0, 0) and subtracted from it, leaving
    a circular crater.  The classic Star-Wars silhouette effect.

    Parameters
    ----------
    center      : ti.Vector([x, y, z])
    ra          : float — outer sphere radius
    rb          : float — cutting sphere radius  (must be < ra + d)
    d           : float — distance from centre to cutting sphere centre
    orientation : quaternion (xyzw)
    """
    def __init__(self, center, ra, rb, d,
                 orientation=ti.Vector([0.0, 0.0, 0.0, 1.0]), **kwargs):
        super().__init__(**kwargs)
        self.center      = center
        self.ra          = float(ra)
        self.rb          = float(rb)
        self.d           = float(d)
        self.orientation = orientation

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        p_local = self.to_local(p, self.center, self.orientation)
        ra, rb, d = self.ra, self.rb, self.d
        a  = (ra * ra - rb * rb + d * d) / (2.0 * d)
        b  = ti.sqrt(ti.max(ra * ra - a * a, 0.0))
        px = p_local.x
        py = ti.Vector([p_local.y, p_local.z]).norm()
        dist = 0.0
        if px * b - py * a > d * ti.max(b - py, 0.0):
            dist = ti.sqrt((px - a) * (px - a) + (py - b) * (py - b))
        else:
            d1 = ti.sqrt(px * px + py * py) - ra
            d2 = ti.sqrt((px - d) * (px - d) + py * py) - rb
            dist = ti.max(d1, -d2)
        return dist

    def aabb_hint(self):
        # Subtracting the second sphere only removes material, so the
        # result is always a subset of the outer sphere of radius `ra`.
        ra = float(self.ra)
        return ((-ra, -ra, -ra), (ra, ra, ra))


@ti.data_oriented
class Vesica(Primitives):
    """Vesica piscis — lens shape formed by the intersection of two offset spheres
    (IQ sdVesica), rotationally symmetric about the Y axis.

    Parameters
    ----------
    center      : ti.Vector([x, y, z])
    r           : float — radius of each constituent sphere
    d           : float — half-distance between sphere centres (d < r required)
    orientation : quaternion (xyzw)
    """
    def __init__(self, center, r, d,
                 orientation=ti.Vector([0.0, 0.0, 0.0, 1.0]), **kwargs):
        super().__init__(**kwargs)
        self.center      = center
        self.r           = float(r)
        self.d           = float(d)
        self.orientation = orientation

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        p_local = self.to_local(p, self.center, self.orientation)
        r, d = self.r, self.d
        b  = ti.sqrt(ti.max(r * r - d * d, 0.0))
        qx = ti.Vector([p_local.x, p_local.z]).norm()
        qy = p_local.y
        dist = 0.0
        if (qy - b) * d > qx * b:
            dist = ti.sqrt(qx * qx + (qy - b) * (qy - b))
        else:
            dist = ti.sqrt((qx + d) * (qx + d) + qy * qy) - r
        return dist

    def aabb_hint(self):
        # Intersection of two spheres of radius r centred at y=+-d: subset
        # of either sphere, so x/z in [-r, r] and y in [-(r-d), r-d].
        r = float(self.r)
        d = float(self.d)
        yy = max(r - d, 0.0)
        return ((-r, -yy, -r), (r, yy, r))
