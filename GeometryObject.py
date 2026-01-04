import taichi as ti
import math



Material = ti.types.struct(
    color=ti.types.vector(3, ti.f32),
    alpha=ti.f32,
    metallic=ti.f32,
    roughness=ti.f32,
    ior=ti.f32,
    diffusivity=ti.f32,
    emissivity=ti.f32,
    radiance=ti.types.vector(3, ti.f32)
)

@ti.data_oriented
class GeometryObject:

    def __init__(self, color=(0.7, 0.7, 0.7), alpha=1.0, metallic=0.0, roughness=0.5, ior=1.45, diffusivity=1.0, emissivity=0.0, radiance=(0.0, 0.0, 0.0)):
        
        self.position = ti.math.vec3
        self.orientation = ti.math.vec4
        
        self.material = Material(
            color=ti.Vector(color),
            # Material properties
            # Alpha: 0.0 (transparent) to 1.0 (opaque)
            # Metallic: 0.0 (non-reflective) to 1.0 (reflective)
            # Roughness: 0.0 (smooth) to 1.0 (rough)
            # IOR: Index of Refraction
            # Diffusivity: 0.0 (non-diffuse) to 1.0 (diffuse)
            # Emissivity: 0.0 (non-emissive) to 1.0 (emissive)
            # Radiance: Emission color
            alpha=alpha,
            metallic=metallic,
            roughness=roughness,
            ior=ior,
            diffusivity=diffusivity,
            emissivity=emissivity,
            radiance=ti.Vector(radiance)
        )

        self.SDF: ti.func
        
        self.csg_type = 0 # 0: None, 1: Union, 2: Subtraction, 3: Intersection
        self.csg_other = None
        self.csg_k = 0.0

    @ti.func
    def get_material(self, p: ti.math.vec3) -> Material:
        """Returns the material at point p. Can be overridden for spatially varying materials."""
        return self.material
    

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
    def smooth_union(self, d1: ti.f32, d2: ti.f32, k = 0) -> ti.f32:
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
    def smooth_subtraction(self, d1: ti.f32, d2: ti.f32, k = 0) -> ti.f32:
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
    def smooth_intersection(self, d1: ti.f32, d2: ti.f32, k = 0) -> ti.f32:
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
        return self.smooth_union(self.smooth_intersection(d1, mask, k), self.smooth_intersection(d2, -mask, k), k)

    def union(self, other, k=0.0):
        self.csg_type = 1
        self.csg_other = other
        self.csg_k = k
        base_sdf = self.SDF
        other_sdf = other.SDF
        @ti.func
        def new_sdf(p: ti.math.vec3) -> ti.f32:
            return self.smooth_union(base_sdf(p), other_sdf(p), k)
        self.SDF = new_sdf
        return self

    def subtraction(self, other, k=0.0):
        self.csg_type = 2
        self.csg_other = other
        self.csg_k = k
        base_sdf = self.SDF
        other_sdf = other.SDF
        @ti.func
        def new_sdf(p: ti.math.vec3) -> ti.f32:
            return self.smooth_subtraction(base_sdf(p), other_sdf(p), k)
        self.SDF = new_sdf
        return self

    def intersection(self, other, k=0.0):
        self.csg_type = 3
        self.csg_other = other
        self.csg_k = k
        base_sdf = self.SDF
        other_sdf = other.SDF
        @ti.func
        def new_sdf(p: ti.math.vec3) -> ti.f32:
            return self.smooth_intersection(base_sdf(p), other_sdf(p), k)
        self.SDF = new_sdf
        return self

    # --- Noise & Displacement ---
    @ti.func
    def hash13(self, p):
        p3 = ti.math.fract(p * 0.1031)
        p3 += p3.dot(p3.yzx + 33.33)
        return ti.math.fract((p3.x + p3.y) * p3.z)

    @ti.func
    def noise(self, p):
        i = ti.floor(p)
        f = ti.math.fract(p)
        f = f * f * (3.0 - 2.0 * f)
        
        return ti.math.mix(
            ti.math.mix(
                ti.math.mix(self.hash13(i + ti.Vector([0, 0, 0])), self.hash13(i + ti.Vector([1, 0, 0])), f.x),
                ti.math.mix(self.hash13(i + ti.Vector([0, 1, 0])), self.hash13(i + ti.Vector([1, 1, 0])), f.x),
                f.y
            ),
            ti.math.mix(
                ti.math.mix(self.hash13(i + ti.Vector([0, 0, 1])), self.hash13(i + ti.Vector([1, 0, 1])), f.x),
                ti.math.mix(self.hash13(i + ti.Vector([0, 1, 1])), self.hash13(i + ti.Vector([1, 1, 1])), f.x),
                f.y
            ),
            f.z
        )

    @ti.func
    def fbm(self, p, octaves):
        val = 0.0
        amp = 1.0
        freq = 1.0
        for i in range(octaves):
            val += amp * self.noise(p * freq)
            freq *= 2.0
            amp *= 0.5
        return val

    # --- Surface Modulators ---

    @ti.func
    def roughen(self, p: ti.math.vec3, d: ti.f32, scale: ti.f32 = 1.0, magnitude: ti.f32 = 0.1, octaves: int = 4) -> ti.f32:
        return d + self.fbm(p * scale, octaves) * magnitude
    
    @ti.func
    def get_bump_offset(self, p: ti.math.vec3, strength: ti.f32, scale: ti.f32) -> ti.math.vec3:
        """
        Calculates a normal perturbation based on a noise gradient.
        Add this to your existing normal in the render_kernel.
        """
        eps = 0.01
        # Gradient of the noise function
        nx = self.noise((p + ti.Vector([eps, 0, 0])) * scale) - self.noise((p - ti.Vector([eps, 0, 0])) * scale)
        ny = self.noise((p + ti.Vector([0, eps, 0])) * scale) - self.noise((p - ti.Vector([0, eps, 0])) * scale)
        nz = self.noise((p + ti.Vector([0, 0, eps])) * scale) - self.noise((p - ti.Vector([0, 0, eps])) * scale)
        return ti.Vector([nx, ny, nz]) * (strength / (2.0 * eps))

    @ti.func
    def pattern_checkered(self, p: ti.math.vec3, scale: ti.f32) -> ti.f32:
        """Returns 0 or 1 in a 3D grid pattern."""
        s = ti.floor(p * scale)
        return ti.math.mod(s.x + s.y + s.z, 2.0)

    @ti.func
    def pattern_voronoi(self, p: ti.math.vec3):
        """Standard Voronoi distance for 'hammered metal' or 'cellular' looks."""
        i = ti.floor(p)
        f = ti.math.fract(p)
        min_dist = 1.0
        for x in range(-1, 2):
            for y in range(-1, 2):
                for z in range(-1, 2):
                    neighbor = ti.Vector([float(x), float(y), float(z)])
                    point = self.hash13(i + neighbor)
                    diff = neighbor + point - f
                    dist = diff.norm()
                    min_dist = ti.min(min_dist, dist)
        return min_dist

    # --- Transformations ---
    @ti.func
    def shear(self, p: ti.math.vec3, k_xy: ti.f32, k_xz: ti.f32, k_yx: ti.f32, k_yz: ti.f32, k_zx: ti.f32, k_zy: ti.f32) -> ti.math.vec3:
        """
        Shear transformation.
        """
        return ti.Vector([
            p.x + p.y * k_xy + p.z * k_xz,
            p.y + p.x * k_yx + p.z * k_yz,
            p.z + p.x * k_zx + p.y * k_zy
        ])

    @ti.func
    def twist(self, p: ti.math.vec3, k: ti.f32, axis: int = 1) -> ti.math.vec3:
        """
        Twist space along an axis.
        axis: 0=X, 1=Y, 2=Z
        """
        q = p
        if axis == 0:
            c, s = ti.cos(k * p.x), ti.sin(k * p.x)
            q = ti.Vector([p.x, c * p.y - s * p.z, s * p.y + c * p.z])
        elif axis == 1:
            c, s = ti.cos(k * p.y), ti.sin(k * p.y)
            q = ti.Vector([c * p.x - s * p.z, p.y, s * p.x + c * p.z])
        else:
            c, s = ti.cos(k * p.z), ti.sin(k * p.z)
            q = ti.Vector([c * p.x - s * p.y, s * p.x + c * p.y, p.z])
        return q

    @ti.func
    def bend(self, p: ti.math.vec3, k: ti.f32) -> ti.math.vec3:
        """
        Bend space along Y axis.
        """
        res = p
        if ti.abs(k) > 1e-6:
            theta = k * p.y
            if ti.abs(theta) < math.pi:
                c, s = ti.cos(theta), ti.sin(theta)
                m = ti.math.mat2([[c, -s], [s, c]])
                v = m @ ti.Vector([p.x, 1.0/k])
                res = ti.Vector([v[0], v[1] - 1.0/k, p.z])
            else:
                res = ti.Vector([1e5, 1e5, 1e5])
        return res

    @ti.func
    def warp_affine(self, p: ti.math.vec3, matrix: ti.math.mat4) -> ti.math.vec3:
        """
        Apply an affine transformation matrix.
        Note: For SDFs, pass the inverse transformation matrix.
        """
        v = ti.Vector([p.x, p.y, p.z, 1.0])
        res = matrix @ v
        return ti.Vector([res.x, res.y, res.z])

    # --- Patterns ---
    @ti.func
    def pattern_linear(self, p: ti.math.vec3, direction: ti.math.vec3, spacing: ti.f32, count: ti.i32) -> ti.math.vec3:
        """
        Repeat along a direction vector.
        """
        dir_n = direction.normalized()
        dist = p.dot(dir_n)
        idx = ti.round(dist / spacing)
        idx = ti.math.clamp(idx, -(count - 1) // 2, (count - 1) // 2)
        return p - dir_n * (idx * spacing)

    @ti.func
    def pattern_grid(self, p: ti.math.vec3, spacing: ti.math.vec3, count: ti.math.vec3) -> ti.math.vec3:
        """
        Rectangular grid pattern.
        """
        idx = ti.round(p / spacing)
        lim = (count - 1) / 2
        idx = ti.Vector([
            ti.math.clamp(idx.x, -lim.x, lim.x),
            ti.math.clamp(idx.y, -lim.y, lim.y),
            ti.math.clamp(idx.z, -lim.z, lim.z)
        ])
        return p - spacing * idx

    @ti.func
    def pattern_circular(self, p: ti.math.vec3, count: ti.f32) -> ti.math.vec3:
        """
        Circular repetition around Y axis.
        """
        r = ti.Vector([p.x, p.z]).norm()
        angle = ti.atan2(p.z, p.x)
        sector = 2.0 * math.pi / count
        idx = ti.floor(angle / sector + 0.5)
        angle = angle - idx * sector
        s, c = ti.sin(angle), ti.cos(angle)
        return ti.Vector([r * c, p.y, r * s])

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
            ior=ti.math.mix(m1.ior, m2.ior, h),
            diffusivity=ti.math.mix(m1.diffusivity, m2.diffusivity, h),
            emissivity=ti.math.mix(m1.emissivity, m2.emissivity, h),
            radiance=ti.math.mix(m1.radiance, m2.radiance, h)
        )
    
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