import taichi as ti
import math

ti.init(arch=ti.gpu)

Material = ti.types.struct(
    color=ti.types.vector(3, ti.f32),
    alpha=ti.f32,
    metallic=ti.f32,
    roughness=ti.f32,
    ior=ti.f32
)

@ti.data_oriented
class GeometryObject:

    def __init__(self, color=(0.7, 0.7, 0.7), alpha=1.0, metallic=0.0, roughness=0.5, ior=1.45):
        
        self.position = ti.math.vec3
        self.orientation = ti.math.vec4
        
        self.material = Material(
            color=ti.Vector(color),
            alpha=alpha,
            metallic=metallic,
            roughness=roughness,
            ior=ior
        )

        self.SDF = ti.f32

    

    @ti.func
    def quat_inv(self, q):
        return ti.Vector([-q[0], -q[1], -q[2], q[3]])

    @ti.func
    def rotate_vector(self, v, q):
        q_xyz = ti.Vector([q[0], q[1], q[2]])
        uv = q_xyz.cross(v)
        uuv = q_xyz.cross(uv)
        return v + 2.0 * (q[3] * uv + uuv)
    
    # --- Update spatial properties ---
    @ti.func
    def translate(self, p: ti.math.vec3, translation: ti.math.vec3) -> ti.math.vec3:
        return p - translation
    
    @ti.func
    def rotate(self, p: ti.math.vec3, orientation: ti.math.vec4) -> ti.math.vec3:
        return self.rotate_vector(p, self.quat_inv(orientation))
    
    @ti.func
    def scale(self, p: ti.math.vec3, scale: ti.math.vec3) -> ti.math.vec3:
        return p * scale
    
    @ti.func
    def position(self, p: ti.math.vec3, position: ti.math.vec3, orientation: ti.math.vec4) -> ti.math.vec3:
        p_translated = self.translate(p, position)
        p_rotated = self.rotate(p_translated, orientation)
        return p_rotated
    
    # --- Boolean Operations ---
    @ti.func
    def union(self, d1: ti.f32, d2: ti.f32, k = 0) -> ti.f32:
        """
        Union (Smooth Min) of two SDFs.
        d1: Signed distance to shape 1
        d2: Signed distance to shape 2
        k: Smoothing factor (radius of the blend)
        """
        res = 0.0
        if k > 0.0:
            # Calculate interpolation factor h.
            # This maps the difference (d2 - d1) into the [0, 1] range based on k.
            h = ti.math.clamp(0.5 + 0.5 * (d2 - d1) / k, 0.0, 1.0)
            # Linear interpolation (mix) between d2 and d1.
            # The term k * h * (1.0 - h) creates the quadratic smoothing arc.
            res = ti.math.mix(d2, d1, h) - k * h * (1.0 - h)
        else:
            # Fallback to hard union (min) if k is too small
            res = ti.min(d1, d2)
        return res

    @ti.func
    def subtraction(self, d1: ti.f32, d2: ti.f32, k = 0) -> ti.f32:
        """
        Subtraction of d2 from d1.
        """
        res = 0.0
        if k > 0.0:
            # Smooth subtraction is effectively Smooth Intersection(d1, -d2).
            h = ti.math.clamp(0.5 - 0.5 * (d1 + d2) / k, 0.0, 1.0)
            res = ti.math.mix(d1, -d2, h) + k * h * (1.0 - h)
        else:
            # Fallback to hard subtraction
            res = ti.max(d1, -d2)
        return res

    @ti.func
    def intersection(self, d1: ti.f32, d2: ti.f32, k = 0) -> ti.f32:
        """
        Intersection (Smooth Max) of two SDFs.
        """
        res = 0.0
        if k > 0.0:
            h = ti.math.clamp(0.5 - 0.5 * (d2 - d1) / k, 0.0, 1.0)
            res = ti.math.mix(d2, d1, h) + k * h * (1.0 - h)
        else:
            # Fallback to hard intersection
            res = ti.max(d1, d2)
        return res
    
    @ti.func
    def partition(self, d1: ti.f32, d2: ti.f32, mask: ti.f32, k = 0) -> ti.f32:
        """
        Combines d1 and d2 based on a mask SDF.
        Where mask < 0, d1 is used.
        Where mask > 0, d2 is used.
        """
        return self.union(self.intersection(d1, mask, k), self.intersection(d2, -mask, k), k)

    # --- Additional Operation ---

    @ti.func
    def offset(self, d: ti.f32, k: ti.f32) -> ti.f32:
        """
        Applies an offset to the SDF.
        This operation rounds the corners of the shape by subtracting k.
        """
        return d - k

    @ti.func
    def is_outside_box(self, p, center, bounds):
        d = ti.abs(p - center) - bounds
        return d.x > 0 or d.y > 0 or d.z > 0

    @ti.func
    def mix_materials(self, m1: Material, m2: Material, h: ti.f32) -> Material:
        return Material(
            color=ti.math.mix(m1.color, m2.color, h),
            alpha=ti.math.mix(m1.alpha, m2.alpha, h),
            metallic=ti.math.mix(m1.metallic, m2.metallic, h),
            roughness=ti.math.mix(m1.roughness, m2.roughness, h),
            ior=ti.math.mix(m1.ior, m2.ior, h)
        )
    
@ti.data_oriented
class Primitives(GeometryObject):
    def __init__(self):
        pass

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
class Infills(GeometryObject):
    def __init__(self):
        pass

@ti.data_oriented
class Gyroid(Infills):
    def __init__(self, period, thickness, center=ti.Vector([0.0, 0.0, 0.0]), orientation=ti.Vector([0.0, 0.0, 0.0, 1.0]), **kwargs):
        super().__init__(**kwargs)
        self.period = period
        self.thickness = thickness
        self.center = center
        self.orientation = orientation

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        p_rel = p - self.center
        p_local = self.rotate_vector(p_rel, self.quat_inv(self.orientation))
        
        freq = 2.0 * ti.math.pi / self.period
        sp = p_local * freq
        val = ti.sin(sp.x) * ti.cos(sp.y) + ti.sin(sp.y) * ti.cos(sp.z) + ti.sin(sp.z) * ti.cos(sp.x)
        return 0.5 * (ti.abs(val) - self.thickness) / freq

@ti.data_oriented
class SchwarzP(Infills):
    def __init__(self, period, thickness, center=ti.Vector([0.0, 0.0, 0.0]), orientation=ti.Vector([0.0, 0.0, 0.0, 1.0]), **kwargs):
        super().__init__(**kwargs)
        self.period = period
        self.thickness = thickness
        self.center = center
        self.orientation = orientation

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        p_rel = p - self.center
        p_local = self.rotate_vector(p_rel, self.quat_inv(self.orientation))
        
        freq = 2.0 * ti.math.pi / self.period
        sp = p_local * freq
        val = ti.cos(sp.x) + ti.cos(sp.y) + ti.cos(sp.z)
        return 0.5 * (ti.abs(val) - self.thickness) / freq

@ti.data_oriented
class SchwarzD(Infills):
    def __init__(self, period, thickness, center=ti.Vector([0.0, 0.0, 0.0]), orientation=ti.Vector([0.0, 0.0, 0.0, 1.0]), **kwargs):
        super().__init__(**kwargs)
        self.period = period
        self.thickness = thickness
        self.center = center
        self.orientation = orientation

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        p_rel = p - self.center
        p_local = self.rotate_vector(p_rel, self.quat_inv(self.orientation))
        
        freq = 2.0 * ti.math.pi / self.period
        sp = p_local * freq
        val = ti.sin(sp.x) * ti.sin(sp.y) * ti.sin(sp.z) + \
              ti.sin(sp.x) * ti.cos(sp.y) * ti.cos(sp.z) + \
              ti.cos(sp.x) * ti.sin(sp.y) * ti.cos(sp.z) + \
              ti.cos(sp.x) * ti.cos(sp.y) * ti.sin(sp.z)
        return 0.5 * (ti.abs(val) - self.thickness) / freq