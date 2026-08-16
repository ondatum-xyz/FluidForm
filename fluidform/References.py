import taichi as ti

from .GeometryObject import GeometryObject, Material

@ti.data_oriented
class References(GeometryObject):
    """
    Base class for reference geometries used in CAD-like workflows.
    These objects are typically used for visual guides and spatial reference.
    """
    # SceneRenderer's `_is_grid_backed` duck-typed escape hatch (issue #85,
    # same fix as PointCloud.py:13): every References subclass defines its
    # `SDF` at class level (not per-instance), so `_is_grid_backed` couldn't
    # detect it and `sync_objects_to_gpu` left type_id at its pre-filled -1 --
    # dispatched nowhere, so RefPlane/RefLine/Gizmo never rendered (issue #89)
    # regardless of scene or camera state. This opts them into the same
    # type_id=33 direct-SDF dispatch grid-backed objects use.
    direct_sdf = True

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.bakeable = False  # visual guides, not baked geometry

@ti.data_oriented
class RefPlane(References):
    """
    A reference plane defined by a center point and a normal vector.
    Rendered as a thin infinite sheet.
    """
    def __init__(self, center=ti.Vector([0.0, 0.0, 0.0]), normal=ti.Vector([0.0, 1.0, 0.0]), thickness=0.01, clip_center=None, clip_size=None, **kwargs):
        super().__init__(**kwargs)
        self.center = center
        self.normal = normal.normalized()
        self.thickness = thickness
        self.clip_center = clip_center
        self.clip_size = clip_size
        self.has_clip = clip_size is not None
        self.has_clip_center = clip_center is not None

        # BVH bound (SceneRenderer._build_bvh, grid-backed branch): RefPlane
        # HAS a `center` attribute, so bounds_min/bounds_max here are read as
        # LOCAL (re-offset by center + circumscribed-sphere expansion), not
        # world space. Only set them when clipped -- an unclipped plane is a
        # genuinely infinite slab, and the sentinel/build-volume fallback
        # (used when no bounds attrs are present at all) is the correct,
        # honest answer for that case, not something to fake a box for.
        if self.has_clip:
            c = self.center
            if self.has_clip_center:
                c = self.clip_center
            cc = [float(c[0]), float(c[1]), float(c[2])]
            ctr = [float(self.center[0]), float(self.center[1]), float(self.center[2])]
            half = [float(self.clip_size[0]) * 0.5, float(self.clip_size[1]) * 0.5, float(self.clip_size[2]) * 0.5]
            local_center = [cc[i] - ctr[i] for i in range(3)]
            self.bounds_min = (local_center[0] - half[0], local_center[1] - half[1], local_center[2] - half[2])
            self.bounds_max = (local_center[0] + half[0], local_center[1] + half[1], local_center[2] + half[2])

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        d_plane = ti.abs((p - self.center).dot(self.normal)) - self.thickness
        
        if ti.static(self.has_clip):
            c = self.center
            if ti.static(self.has_clip_center):
                c = self.clip_center
            d_box = self.sd_box(p - c, self.clip_size * 0.5)
            d_plane = ti.max(d_plane, d_box)
            
        return d_plane

    @ti.func
    def cut(self, p: ti.math.vec3, d_obj: ti.f32, invert: int = 0) -> ti.f32:
        h = (p - self.center).dot(self.normal)
        if invert: h = -h
        return ti.max(d_obj, h)

    @ti.func
    def sd_box(self, p, b):
        d = ti.abs(p) - b
        return ti.Vector([ti.max(d.x, 0), ti.max(d.y, 0), ti.max(d.z, 0)]).norm() + \
               ti.min(ti.max(d.x, ti.max(d.y, d.z)), 0.0)

@ti.data_oriented
class RefLine(References):
    """
    A reference line segment defined by start and end points.
    """
    def __init__(self, start=ti.Vector([0.0, 0.0, 0.0]), end=ti.Vector([0.0, 1.0, 0.0]), thickness=0.02, **kwargs):
        super().__init__(**kwargs)
        self.start = start
        self.end = end
        self.thickness = thickness

        # BVH bound: RefLine has NO `center` attribute, so
        # SceneRenderer._build_bvh's grid-backed branch reads bounds_min/max
        # directly as WORLD space (not re-offset) -- this is the exact
        # capsule AABB, not a local-frame box.
        sx, sy, sz = float(start[0]), float(start[1]), float(start[2])
        ex, ey, ez = float(end[0]), float(end[1]), float(end[2])
        t = float(thickness)
        self.bounds_min = (min(sx, ex) - t, min(sy, ey) - t, min(sz, ez) - t)
        self.bounds_max = (max(sx, ex) + t, max(sy, ey) + t, max(sz, ez) + t)

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        pa = p - self.start
        ba = self.end - self.start
        h = ti.math.clamp(pa.dot(ba) / (ba.dot(ba) + 1e-6), 0.0, 1.0)
        return (pa - ba * h).norm() - self.thickness

@ti.data_oriented
class Gizmo(References):
    """
    A coordinate frame gizmo with X, Y, Z axes.
    """
    def __init__(self, center=ti.Vector([0.0, 0.0, 0.0]), size=1.0, thickness=0.02, **kwargs):
        super().__init__(**kwargs)
        self.center = center
        self.size = size
        self.thickness = thickness
        
        # Axis Materials: Red (X), Green (Y), Blue (Z)
        self.mat_x = Material(color=ti.Vector([0.8, 0.1, 0.1]), alpha=1.0, metallic=0.0, roughness=0.5, ior=1.5, diffusivity=1.0, emissivity=0.0, radiance=ti.Vector([0.0, 0.0, 0.0]))
        self.mat_y = Material(color=ti.Vector([0.1, 0.8, 0.1]), alpha=1.0, metallic=0.0, roughness=0.5, ior=1.5, diffusivity=1.0, emissivity=0.0, radiance=ti.Vector([0.0, 0.0, 0.0]))
        self.mat_z = Material(color=ti.Vector([0.1, 0.1, 0.9]), alpha=1.0, metallic=0.0, roughness=0.5, ior=1.5, diffusivity=1.0, emissivity=0.0, radiance=ti.Vector([0.0, 0.0, 0.0]))
        self.mat_origin = Material(color=ti.Vector([0.9, 0.9, 0.9]), alpha=1.0, metallic=0.0, roughness=0.5, ior=1.5, diffusivity=1.0, emissivity=0.0, radiance=ti.Vector([0.0, 0.0, 0.0]))

        # BVH bound: Gizmo HAS a `center` attribute, so
        # SceneRenderer._build_bvh's grid-backed branch reads bounds_min/max
        # as LOCAL (re-offset by center + circumscribed-sphere expansion).
        # -2.5*thickness..size+10*thickness per axis conservatively covers
        # the origin sphere (radius 2*thickness) and each arrow tip. The
        # 10*thickness/2.5*thickness constants MUST match arrow_h/arrow_r
        # derived inside SDF_with_material below -- keep them in sync.
        t = float(thickness)
        s = float(size)
        lo = -2.5 * t
        hi = s + 10.0 * t
        self.bounds_min = (lo, lo, lo)
        self.bounds_max = (hi, hi, hi)

    @ti.func
    def sd_arrow(self, p, axis, base, h, r):
        # Transform to local frame: Cone base at (0,0,0), pointing +Y
        q_pos = ti.Vector([0.0, 0.0, 0.0])
        if axis == 0: # X
            q_pos = ti.Vector([p.y, p.x - base, p.z])
        elif axis == 1: # Y
            q_pos = ti.Vector([p.x, p.y - base, p.z])
        else: # Z
            q_pos = ti.Vector([p.x, p.z - base, p.y])
            
        # 2D Profile: x=radial, y=axial
        q = ti.Vector([ti.Vector([q_pos.x, q_pos.z]).norm(), q_pos.y])
        
        # Distance to segment (r,0)-(0,h)
        k = ti.Vector([-r, h])
        w = ti.Vector([q.x - r, q.y])
        
        t = ti.math.clamp(w.dot(k) / k.norm_sqr(), 0.0, 1.0)
        closest = ti.Vector([r, 0.0]) + k * t
        d = (ti.Vector([q.x, q.y]) - closest).norm()
        
        # Cap at base (y < 0)
        if q.y < 0.0:
            if q.x < r:
                d = -q.y
            else:
                d = ti.Vector([q.x - r, q.y]).norm()
        return d

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        d, _ = self.SDF_with_material(p)
        return d

    @ti.func
    def get_material(self, p: ti.math.vec3) -> Material:
        _, mat = self.SDF_with_material(p)
        return mat

    @ti.func
    def SDF_with_material(self, p: ti.math.vec3):
        p_rel = p - self.center
        
        # Origin Sphere
        d_origin = p_rel.norm() - self.thickness * 2.0
        
        # Arrow Params -- kept in sync with bounds_min/bounds_max in __init__.
        arrow_h = self.thickness * 10.0
        arrow_r = self.thickness * 2.5
        
        # X Axis
        px = p_rel - ti.Vector([ti.math.clamp(p_rel.x, 0.0, self.size), 0.0, 0.0])
        dx_line = px.norm() - self.thickness
        dx_arrow = self.sd_arrow(p_rel, 0, self.size, arrow_h, arrow_r)
        dx = ti.min(dx_line, dx_arrow)
        
        # Y Axis
        py = p_rel - ti.Vector([0.0, ti.math.clamp(p_rel.y, 0.0, self.size), 0.0])
        dy_line = py.norm() - self.thickness
        dy_arrow = self.sd_arrow(p_rel, 1, self.size, arrow_h, arrow_r)
        dy = ti.min(dy_line, dy_arrow)
        
        # Z Axis
        pz = p_rel - ti.Vector([0.0, 0.0, ti.math.clamp(p_rel.z, 0.0, self.size)])
        dz_line = pz.norm() - self.thickness
        dz_arrow = self.sd_arrow(p_rel, 2, self.size, arrow_h, arrow_r)
        dz = ti.min(dz_line, dz_arrow)
        
        res_d = dx
        res_m = self.mat_x
        
        if dy < res_d:
            res_d = dy
            res_m = self.mat_y
            
        if dz < res_d:
            res_d = dz
            res_m = self.mat_z
            
        if d_origin < res_d:
            res_d = d_origin
            res_m = self.mat_origin
            
        return res_d, res_m