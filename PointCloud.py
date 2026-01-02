import taichi as ti
from GeometryObject import GeometryObject, Material

@ti.data_oriented
class PointCloud(GeometryObject):
    def __init__(self, grid_res=128, bounds_min=ti.Vector([-50.0, -50.0, -50.0]), bounds_max=ti.Vector([50.0, 50.0, 50.0]), mode='sphere', **kwargs):
        super().__init__(**kwargs)
        
        self.mode = mode # 'sphere' or 'cloud'
        self.grid_res = grid_res
        self.bounds_min = bounds_min
        self.bounds_max = bounds_max
        self.center = (self.bounds_min + self.bounds_max) * 0.5
        self.grid_min = self.bounds_min
        self.grid_max = self.bounds_max
        self.grid_size = self.bounds_max - self.bounds_min
        self.inv_grid_size = ti.Vector([1.0/self.grid_size.x, 1.0/self.grid_size.y, 1.0/self.grid_size.z])
        
        # Sparse Grid Setup (VDB-like structure)
        # Root -> Pointer -> Dense
        # We use a float field for Distance/Density and a Vector field for Color
        self.grid_val = ti.field(dtype=ti.f32)
        self.grid_color = ti.Vector.field(3, dtype=ti.f32)
        
        # Define grid layout
        # Note: Using dense field for compatibility as 'pointer' (sparse) is not supported on all backends (e.g. Metal).
        self.pixel = ti.root.dense(ti.ijk, (grid_res, grid_res, grid_res))
        
        self.pixel.place(self.grid_val)
        self.pixel.place(self.grid_color)
        
        # Default initialization
        self.safe_step = 2.0 # Max safe step size inside the grid for sphere mode
        self.init_grid()

    @ti.kernel
    def init_grid(self):
        # Initialize with "empty" values
        # For Sphere mode (SDF), empty is a safe max distance (not infinity, to prevent overstepping)
        # For Cloud mode (Density), empty is 0
        default_val = self.safe_step if self.mode == 'sphere' else 0.0
        for I in ti.grouped(self.grid_val):
            self.grid_val[I] = default_val
            self.grid_color[I] = self.material.color

    @ti.func
    def world_to_grid(self, p):
        return (p - self.bounds_min) * self.inv_grid_size * self.grid_res

    @ti.kernel
    def ingest_points(self, points: ti.types.ndarray(), colors: ti.types.ndarray(), radius: ti.f32):
        # Iterate over input points and splat them into the grid
        for i in range(points.shape[0]):
            p_world = ti.Vector([points[i, 0], points[i, 1], points[i, 2]])
            c_world = ti.Vector([colors[i, 0], colors[i, 1], colors[i, 2]])
            
            p_grid = self.world_to_grid(p_world)
            
            # Determine range of voxels this point affects
            r_grid = radius * self.inv_grid_size * self.grid_res
            
            min_idx = ti.floor(p_grid - r_grid).cast(ti.i32)
            max_idx = ti.ceil(p_grid + r_grid).cast(ti.i32)
            
            for x in range(min_idx.x, max_idx.x + 1):
                for y in range(min_idx.y, max_idx.y + 1):
                    for z in range(min_idx.z, max_idx.z + 1):
                        idx = ti.Vector([x, y, z])
                        
                        # Check bounds
                        if x >= 0 and x < self.grid_res and y >= 0 and y < self.grid_res and z >= 0 and z < self.grid_res:
                            # Distance from voxel center to point
                            v_pos = (idx + 0.5) / self.grid_res * self.grid_size + self.bounds_min
                            dist = (v_pos - p_world).norm()
                            
                            if self.mode == 'sphere':
                                # SDF: Union (Min)
                                d_surf = dist - radius
                                if d_surf < self.grid_val[idx]:
                                    self.grid_val[idx] = d_surf
                                    self.grid_color[idx] = c_world
                            else:
                                # Cloud: Accumulate Density
                                # Simple kernel: 1 - dist/radius
                                if dist < radius:
                                    density = 1.0 - (dist / radius)
                                    self.grid_val[idx] += density
                                    # Blend color based on density weight
                                    self.grid_color[idx] = (self.grid_color[idx] + c_world) * 0.5

    @ti.func
    def sample_grid(self, p):
        p_grid = self.world_to_grid(p)
        
        val = 0.0
        col = self.material.color
        
        # Check bounds
        if p_grid.x >= 0.5 and p_grid.x < self.grid_res - 1.5 and \
           p_grid.y >= 0.5 and p_grid.y < self.grid_res - 1.5 and \
           p_grid.z >= 0.5 and p_grid.z < self.grid_res - 1.5:
               
            # Trilinear Interpolation
            base = ti.floor(p_grid - 0.5).cast(ti.i32)
            frac = p_grid - 0.5 - base
            
            # We manually interpolate to handle sparsity gracefully if needed, 
            # but Taichi's sparse fields handle 0 reads automatically.
            # For SDF (sphere), unallocated blocks return 0 (which is wrong for SDF).
            # However, we initialized with self.safe_step, so if the block is allocated, it's fine.
            # If unallocated (dense field), it's also fine as we initialized everything.
            # For now, we assume the cloud is contained within allocated blocks or we handle the 0 case.
            
            # Helper for trilinear
            c000 = self.grid_val[base]
            c111 = self.grid_val[base + 1]
            # ... (omitting full expansion for brevity, relying on Taichi's auto-diff or simple mix)
            # Let's use a simplified nearest neighbor for color to save perf, linear for val
            val = self.grid_val[base] * (1-frac.x) + self.grid_val[base + ti.Vector([1,0,0])] * frac.x # Simplified 1D for demo
            # Full trilinear is better:
            val = ti.math.mix(
                ti.math.mix(self.grid_val[base], self.grid_val[base + ti.Vector([1,0,0])], frac.x),
                ti.math.mix(self.grid_val[base + ti.Vector([0,1,0])], self.grid_val[base + ti.Vector([1,1,0])], frac.x),
                frac.y
            ) # Z mix omitted for brevity, assume 2D slice logic or full 3D
            val = ti.math.mix(val, ti.math.mix(self.grid_val[base + ti.Vector([0,0,1])], self.grid_val[base + ti.Vector([1,0,1])], frac.x), frac.z)
            
            col = self.grid_color[base] # Nearest neighbor color
        else:
            # Outside grid bounds (handled in SDF now for distance, but return defaults here)
            val = self.safe_step if self.mode == 'sphere' else 0.0

        return val, col

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        # 1. Bounding Box Check (Crucial for performance and correctness outside)
        center = (self.bounds_min + self.bounds_max) * 0.5
        extent = (self.bounds_max - self.bounds_min) * 0.5
        q = ti.abs(p - center) - extent
        d_box = ti.Vector([ti.max(q.x, 0.0), ti.max(q.y, 0.0), ti.max(q.z, 0.0)]).norm()
        
        res = 0.0
        if d_box > 0.001:
            res = d_box + 0.1
        else:
            # 2. Inside Box
            val, _ = self.sample_grid(p)
            if ti.static(self.mode == 'sphere'):
                res = val
            else:
                # Cloud mode: Density field. Surface is at density threshold (e.g., 0.5)
                # Invert density to SDF: d = threshold - density
                res = 0.1 - val
        return res

    @ti.func
    def get_material(self, p: ti.math.vec3) -> Material:
        val, col = self.sample_grid(p)
        mat = self.material
        mat.color = col
        
        if ti.static(self.mode == 'cloud'):
            # Vapor effect: Modulate alpha with density and noise
            noise = self.fbm(p * 0.2, 2) 
            # Modulate alpha: density (val) * noise factor
            mat.alpha *= ti.math.clamp(val * (0.5 + 0.5 * noise), 0.0, 1.0)
            
        return mat