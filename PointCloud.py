import taichi as ti
from .GeometryObject import GeometryObject, Material
import numpy as np


@ti.data_oriented
class PointCloud(GeometryObject):
    def __init__(self, grid_res=128, bounds_min=ti.Vector([-50.0, -50.0, -50.0]), bounds_max=ti.Vector([50.0, 50.0, 50.0]), mode='sphere', **kwargs):
        super().__init__(**kwargs)
        
        self.mode = mode # 'sphere' or 'cloud'
        self.grid_res = grid_res
        self.bounds_min = bounds_min
        self.bounds_max = bounds_max
        self.center = (self.bounds_min + self.bounds_max) * 0.5
        self.grid_size = self.bounds_max - self.bounds_min
        self.inv_grid_size = 1.0 / self.grid_size if self.grid_size.x > 0 else ti.Vector([0.0, 0.0, 0.0])
        self.grid_min = self.bounds_min - self.center
        self.grid_max = self.bounds_max - self.center
        
        # Dense Grid Setup
        self.grid_val = ti.field(dtype=ti.f32)
        self.grid_val_temp = ti.field(dtype=ti.f32)
        self.grid_color = ti.Vector.field(3, dtype=ti.f32)
        
        self.pixel = ti.root.dense(ti.ijk, (self.grid_res, self.grid_res, self.grid_res))
        self.pixel.place(self.grid_val)
        self.pixel.place(self.grid_val_temp)
        self.pixel.place(self.grid_color)
        
        # JFA Fields for Global SDF Generation
        self.jfa_seed_pos = ti.Vector.field(4, dtype=ti.f32) # x, y, z, radius
        self.jfa_seed_color = ti.Vector.field(3, dtype=ti.f32)
        self.jfa_nearest = ti.Vector.field(3, dtype=ti.i32)
        self.jfa_nearest_temp = ti.Vector.field(3, dtype=ti.i32)
        self.pixel.place(self.jfa_seed_pos, self.jfa_seed_color, self.jfa_nearest, self.jfa_nearest_temp)
        
        self.num_active_particles = ti.field(dtype=ti.i32, shape=())
        
        self.safe_step = 2.0
        self.init_grid()

    @ti.kernel
    def init_grid(self):
        default_val = self.safe_step if self.mode == 'sphere' else 0.0
        for I in ti.grouped(self.grid_val):
            self.grid_val[I] = default_val
            self.grid_color[I] = self.material.color
            self.jfa_seed_pos[I] = ti.Vector([0.0, 0.0, 0.0, -1.0]) # w=-1 indicates invalid
            self.jfa_nearest[I] = ti.Vector([-1, -1, -1])

    @ti.func
    def world_to_grid(self, p):
        return (p - self.bounds_min) * self.inv_grid_size * self.grid_res

    @ti.kernel
    def ingest_points(self, points: ti.types.ndarray(), colors: ti.types.ndarray(), radius: ti.f32):
        for i in range(points.shape[0]):
            p_world = ti.Vector([points[i, 0], points[i, 1], points[i, 2]])
            c_world = ti.Vector([colors[i, 0], colors[i, 1], colors[i, 2]])
            
            p_grid = self.world_to_grid(p_world)
            
            # JFA Seeding: Mark the voxel containing the point center
            if self.mode == 'sphere':
                idx_c = ti.cast(ti.floor(p_grid), ti.i32)
                if (idx_c >= 0).all() and (idx_c < self.grid_res).all():
                    self.jfa_seed_pos[idx_c] = ti.Vector([p_world.x, p_world.y, p_world.z, radius])
                    self.jfa_seed_color[idx_c] = c_world
                    self.jfa_nearest[idx_c] = idx_c
            
            # Rasterization (Only for Cloud mode or if JFA is not used)
            if self.mode == 'cloud' or self.mode == 'sphere':
                r_grid = radius * self.inv_grid_size.x * self.grid_res
                
                min_idx = ti.floor(p_grid - r_grid - 1.0).cast(ti.i32)
                max_idx = ti.ceil(p_grid + r_grid + 1.0).cast(ti.i32)
                
                for x in range(min_idx.x, max_idx.x + 1):
                    for y in range(min_idx.y, max_idx.y + 1):
                        for z in range(min_idx.z, max_idx.z + 1):
                            idx = ti.Vector([x, y, z])
                            
                            if (idx >= 0).all() and (idx < self.grid_res).all():
                                v_pos = (idx + 0.5) / self.grid_res * self.grid_size + self.bounds_min
                                dist = (v_pos - p_world).norm()
                                
                                if self.mode == 'cloud':
                                    if dist < radius:
                                        density = 1.0 - (dist / radius)
                                        self.grid_val[idx] += density
                                        self.grid_color[idx] = (self.grid_color[idx] * self.grid_val[idx] + c_world * density) / (self.grid_val[idx] + density)
                                elif self.mode == 'sphere':
                                    d_surf = dist - radius
                                    old_val = ti.atomic_min(self.grid_val[idx], d_surf)
                                    if d_surf < old_val:
                                        self.grid_color[idx] = c_world


    @ti.func
    def sample_grid(self, p):
        p_grid = self.world_to_grid(p)
        
        val = self.safe_step if self.mode == 'sphere' else 0.0
        col = self.material.color
        
        if (p_grid >= 0.5).all() and (p_grid < self.grid_res - 1.5).all():
            base = ti.floor(p_grid - 0.5).cast(ti.i32)
            frac = p_grid - 0.5 - base
            
            # Trilinear Interpolation
            val = ti.math.mix(
                ti.math.mix(
                    ti.math.mix(self.grid_val[base], self.grid_val[base + ti.Vector([1, 0, 0])], frac.x),
                    ti.math.mix(self.grid_val[base + ti.Vector([0, 1, 0])], self.grid_val[base + ti.Vector([1, 1, 0])], frac.x),
                    frac.y
                ),
                ti.math.mix(
                    ti.math.mix(self.grid_val[base + ti.Vector([0, 0, 1])], self.grid_val[base + ti.Vector([1, 0, 1])], frac.x),
                    ti.math.mix(self.grid_val[base + ti.Vector([0, 1, 1])], self.grid_val[base + ti.Vector([1, 1, 1])], frac.x),
                    frac.y
                ),
                frac.z
            )
            
            col = self.grid_color[base] # Nearest neighbor for color
                
        return val, col

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        center = (self.bounds_min + self.bounds_max) * 0.5
        extent = (self.bounds_max - self.bounds_min) * 0.5
        q = ti.abs(p - center) - extent
        d_box = ti.Vector([ti.max(q.x, 0.0), ti.max(q.y, 0.0), ti.max(q.z, 0.0)]).norm()
        
        res = 0.0
        if d_box > 0.001:
            res = d_box
        else:
            val, _ = self.sample_grid(p)
            if ti.static(self.mode == 'sphere'):
                res = val
            else:
                res = 0.1 - val # Invert density to SDF
        return res

    @ti.func
    def get_material(self, p: ti.math.vec3) -> Material:
        val, col = self.sample_grid(p)
        mat = self.material
        mat.color = col
        
        if ti.static(self.mode == 'cloud'):
            noise = self.fbm(p * 0.2, 2) 
            mat.alpha *= ti.math.clamp(val * (0.5 + 0.5 * noise), 0.0, 1.0)
            
        return mat

    @ti.kernel
    def _count_active_particles(self):
        self.num_active_particles[None] = 0
        for I in ti.grouped(self.grid_val):
            is_active = False
            if self.mode == 'sphere':
                if ti.abs(self.grid_val[I]) < 0.1: # Threshold for surface
                    is_active = True
            else: # cloud
                if self.grid_val[I] > 0.1: # Threshold for density
                    is_active = True
            
            if is_active:
                self.num_active_particles[None] += 1

    @ti.kernel
    def _extract_active_particles_kernel(self, vertices: ti.template(), colors: ti.template()):
        particle_idx = 0
        for I in ti.grouped(self.grid_val):
            is_active = False
            if self.mode == 'sphere':
                if ti.abs(self.grid_val[I]) < 0.1:
                    is_active = True
            else: # cloud
                if self.grid_val[I] > 0.1:
                    is_active = True

            if is_active:
                v_pos = (I + 0.5) / self.grid_res * self.grid_size + self.bounds_min
                idx = ti.atomic_add(particle_idx, 1)
                vertices[idx] = v_pos
                colors[idx] = self.grid_color[I]

    def get_active_particles(self):
        self._count_active_particles()
        num_particles = self.num_active_particles[None]
        
        if num_particles == 0:
            return None, None

        vertices = ti.Vector.field(3, dtype=ti.f32, shape=num_particles)
        colors = ti.Vector.field(3, dtype=ti.f32, shape=num_particles)
        
        self._extract_active_particles_kernel(vertices, colors)
        
        return vertices, colors

    @ti.kernel
    def _jfa_step(self, step: ti.i32, src: ti.template(), dst: ti.template()):
        for I in ti.grouped(src):
            best_idx = src[I]
            best_dist = 1e10
            
            p_world = (I + 0.5) / self.grid_res * self.grid_size + self.bounds_min
            
            # Check current best
            if best_idx.x != -1:
                seed_info = self.jfa_seed_pos[best_idx]
                best_dist = (p_world - seed_info.xyz).norm() - seed_info.w

            # Check neighbors
            for x in ti.static([-1, 0, 1]):
                for y in ti.static([-1, 0, 1]):
                    for z in ti.static([-1, 0, 1]):
                        if x != 0 or y != 0 or z != 0:
                            offset = ti.Vector([x, y, z]) * step
                            neighbor = I + offset
                            
                            if (neighbor >= 0).all() and (neighbor < self.grid_res).all():
                                other_idx = src[neighbor]
                                if other_idx.x != -1:
                                    seed_info = self.jfa_seed_pos[other_idx] 
                                    dist = (p_world - seed_info.xyz).norm() - seed_info.w
                                    if dist < best_dist:
                                        best_dist = dist
                                        best_idx = other_idx
            dst[I] = best_idx

    @ti.kernel
    def _jfa_finalize(self, src: ti.template()):
        for I in ti.grouped(self.grid_val):
            idx = src[I]
            if idx.x != -1:
                seed_info = self.jfa_seed_pos[idx]
                p_world = (I + 0.5) / self.grid_res * self.grid_size + self.bounds_min
                self.grid_val[I] = (p_world - seed_info.xyz).norm() - seed_info.w
                self.grid_color[I] = self.jfa_seed_color[idx]
            else:
                # Ensure unseeded voxels have a default large distance
                self.grid_val[I] = self.safe_step

    def propagate_sdf(self):
        step = self.grid_res // 2
        curr, next_ = self.jfa_nearest, self.jfa_nearest_temp
        while step > 0:
            self._jfa_step(step, curr, next_)
            curr, next_ = next_, curr
            step //= 2
        self._jfa_finalize(curr)

    @ti.kernel
    def _smooth_sdf_step(self):
        for I in ti.grouped(self.grid_val):
            total_val = 0.0
            count = 0.0
            for x in ti.static(range(-1, 2)):
                for y in ti.static(range(-1, 2)):
                    for z in ti.static(range(-1, 2)):
                        offset = ti.Vector([x, y, z])
                        neighbor = I + offset
                        if (neighbor >= 0).all() and (neighbor < self.grid_res).all():
                            total_val += self.grid_val[neighbor]
                            count += 1.0
            self.grid_val_temp[I] = total_val / count

    @ti.kernel
    def _copy_temp_to_grid(self):
        for I in ti.grouped(self.grid_val):
            self.grid_val[I] = self.grid_val_temp[I]

    def smooth_sdf(self, iterations=1):
        for _ in range(iterations):
            self._smooth_sdf_step()
            self._copy_temp_to_grid()
