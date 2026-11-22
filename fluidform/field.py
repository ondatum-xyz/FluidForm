import taichi as ti
from ._runtime import ensure_taichi as ensure_init

@ti.data_oriented
class SpatialHashGrid:
    def __init__(self, grid_res, max_points):
        ensure_init()
        self.grid_res = ti.Vector(grid_res)
        self.num_cells = grid_res[0] * grid_res[1] * grid_res[2]
        self.max_points = max_points

        # 1. Point metadata
        self.point_cell_id = ti.field(dtype=ti.i32, shape=max_points)
        self.point_buffer_idx = ti.field(dtype=ti.i32, shape=max_points)
        
        # 2. Grid metadata for O(log n) lookup
        self.cell_count = ti.field(dtype=ti.i32, shape=self.num_cells)
        self.cell_offset = ti.field(dtype=ti.i32, shape=self.num_cells)
        
        # 3. Sorted indices for contiguous memory access
        self.sorted_point_ids = ti.field(dtype=ti.i32, shape=max_points)

    @ti.func
    def get_cell_id(self, pos, bounds_min, cell_size):
        grid_idx = ti.cast((pos - bounds_min) / cell_size, ti.i32)
        # Clamp to grid bounds
        grid_idx = ti.max(0, ti.min(grid_idx, self.grid_res - 1))
        return grid_idx.x + grid_idx.y * self.grid_res.x + grid_idx.z * self.grid_res.x * self.grid_res.y

    @ti.kernel
    def build(self, points: ti.template(), count: ti.i32, bounds_min: ti.math.vec3, cell_size: ti.math.vec3):
        # Clear counts
        for i in range(self.num_cells):
            self.cell_count[i] = 0

        # Step 1: Count points per cell
        for i in range(count):
            cell_id = self.get_cell_id(points[i], bounds_min, cell_size)
            self.point_cell_id[i] = cell_id
            self.point_buffer_idx[i] = ti.atomic_add(self.cell_count[cell_id], 1)

        # Step 2: Compute Prefix Sum (Serial on one thread)
        ti.loop_config(serialize=True)
        curr_offset = 0
        for i in range(self.num_cells):
            self.cell_offset[i] = curr_offset
            curr_offset += self.cell_count[i]

        # Step 3: Reorder point IDs for contiguous memory access
        for i in range(count):
            cell_id = self.point_cell_id[i]
            slot = self.cell_offset[cell_id] + self.point_buffer_idx[i]
            self.sorted_point_ids[slot] = i

@ti.data_oriented
class PointCloudField:
    def __init__(self, res=(64, 64, 64), bounds_min=(-50, -50, -50), bounds_max=(50, 50, 50), sigma=5.0, max_points=1000000):
        ensure_init()
        self.res = ti.Vector(res)
        self.bounds_min = ti.Vector(bounds_min)
        self.bounds_max = ti.Vector(bounds_max)
        self.sigma = sigma
        self.field = ti.field(dtype=ti.f32, shape=res)
        
        self.grid_size = (self.bounds_max - self.bounds_min) / self.res
        self.hash_grid = SpatialHashGrid(res, max_points)
        self.version = 0   # bumped when update_field rewrites the samples (the WGSL renderer re-reads them)

    @ti.func
    def voxel_to_world(self, I):
        return self.bounds_min + (ti.cast(I, ti.f32) + 0.5) * self.grid_size

    def update_field(self, points: ti.template(), count: ti.i32):
        self.hash_grid.build(points, count, self.bounds_min, self.grid_size)
        self._update_field_kernel(points, count)
        self.version += 1

    @ti.kernel
    def _update_field_kernel(self, points: ti.template(), count: ti.i32):
        for I in ti.grouped(self.field):
            p_voxel = self.voxel_to_world(I)
            # Since grid resolution matches field resolution, I is the grid coordinate
            grid_pos = I 
            
            val = 0.0
            # Search 3x3x3 neighborhood
            for offset in ti.grouped(ti.ndrange((-1, 2), (-1, 2), (-1, 2))):
                neighbor_idx = grid_pos + offset
                
                if (neighbor_idx >= 0).all() and (neighbor_idx < self.res).all():
                    cell_id = neighbor_idx.x + neighbor_idx.y * self.res.x + neighbor_idx.z * self.res.x * self.res.y
                    
                    # Iterate through points in this specific cell only
                    start = self.hash_grid.cell_offset[cell_id]
                    end = start + self.hash_grid.cell_count[cell_id]
                    
                    for k in range(start, end):
                        pt_idx = self.hash_grid.sorted_point_ids[k]
                        p = points[pt_idx]
                        dist_sq = (p_voxel - p).norm_sqr()
                        
                        # Optimization: Cutoff at 3 sigma
                        if dist_sq < 9.0 * self.sigma * self.sigma:
                            val += ti.exp(-dist_sq / (2.0 * self.sigma * self.sigma))
            
            self.field[I] = val

    @ti.func
    def _safe_fetch(self, idx):
        val = 0.0
        if idx.x >= 0 and idx.x < self.res.x and \
           idx.y >= 0 and idx.y < self.res.y and \
           idx.z >= 0 and idx.z < self.res.z:
            val = self.field[idx]
        return val

    @ti.func
    def sample(self, p):
        # Trilinear interpolation
        uvw = (p - self.bounds_min) / (self.bounds_max - self.bounds_min)
        # Map to [0, res]
        pos_grid = uvw * ti.cast(self.res, ti.f32) - 0.5
        
        base = ti.floor(pos_grid)
        frac = pos_grid - base
        frac = frac * frac * (3.0 - 2.0 * frac) # Smoothstep for C1 continuity
        base_i = ti.cast(base, ti.i32)
        
        c00 = ti.math.mix(self._safe_fetch(base_i), self._safe_fetch(base_i + ti.Vector([1, 0, 0])), frac.x)
        c10 = ti.math.mix(self._safe_fetch(base_i + ti.Vector([0, 1, 0])), self._safe_fetch(base_i + ti.Vector([1, 1, 0])), frac.x)
        c01 = ti.math.mix(self._safe_fetch(base_i + ti.Vector([0, 0, 1])), self._safe_fetch(base_i + ti.Vector([1, 0, 1])), frac.x)
        c11 = ti.math.mix(self._safe_fetch(base_i + ti.Vector([0, 1, 1])), self._safe_fetch(base_i + ti.Vector([1, 1, 1])), frac.x)
        
        return ti.math.mix(ti.math.mix(c00, c10, frac.y), ti.math.mix(c01, c11, frac.y), frac.z)