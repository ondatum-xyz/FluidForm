import taichi as ti
from .GeometryObject import GeometryObject, Material

@ti.data_oriented
class SpatialHash:
    """O(1) Neighbor Search Acceleration."""
    def __init__(self, max_points, grid_res, grid_spacing):
        self.grid_res = ti.Vector(grid_res)
        self.grid_spacing = grid_spacing
        self.num_cells = self.grid_res.x * self.grid_res.y * self.grid_res.z
        
        self.cell_counts = ti.field(dtype=ti.i32, shape=self.num_cells)
        self.cell_offsets = ti.field(dtype=ti.i32, shape=self.num_cells)
        self.particle_ids = ti.field(dtype=ti.i32, shape=max_points)
        self.particle_cell_ids = ti.field(dtype=ti.i32, shape=max_points)

    @ti.func
    def get_cell_idx(self, pos):
        # Clamp coordinates to grid bounds
        coord = ti.cast(pos / self.grid_spacing, ti.i32)
        coord = ti.math.clamp(coord, 0, self.grid_res - 1)
        return coord.x + coord.y * self.grid_res.x + coord.z * self.grid_res.x * self.grid_res.y

    @ti.func
    def get_flattened_idx(self, coord):
        return coord.x + coord.y * self.grid_res.x + coord.z * self.grid_res.x * self.grid_res.y

    @ti.kernel
    def build(self, points: ti.template(), count: ti.i32):
        self.cell_counts.fill(0)
        # 1. Count
        for i in range(count):
            idx = self.get_cell_idx(points[i])
            self.particle_cell_ids[i] = idx
            ti.atomic_add(self.cell_counts[idx], 1)
        
        # 2. Prefix Sum (Serial is fast enough for grid < 1M)
        offset = 0
        ti.loop_config(serialize=True)
        for i in range(self.num_cells):
            self.cell_offsets[i] = offset
            offset += self.cell_counts[i]
            
        # 3. Sort
        for i in range(count):
            cell_idx = self.particle_cell_ids[i]
            dest = ti.atomic_add(self.cell_offsets[cell_idx], 1)
            self.particle_ids[dest] = i
            
        # 4. Restore Offsets for Read
        for i in range(self.num_cells):
            self.cell_offsets[i] -= self.cell_counts[i]

@ti.data_oriented
class FluidSystem(GeometryObject):
    def __init__(self, max_particles=100000, domain_size=(64,64,64), radius=0.15):
        super().__init__() 
        # Water-like material
        self.material = Material(
            color=ti.Vector([0.1, 0.6, 0.9]),
            alpha=0.4,
            metallic=0.1,
            roughness=0.1,
            ior=1.33
        )
        self.radius = radius
        self.max_particles = max_particles
        self.pos = ti.Vector.field(3, dtype=ti.f32, shape=max_particles)
        self.vel = ti.Vector.field(3, dtype=ti.f32, shape=max_particles)
        self.colors = ti.Vector.field(3, dtype=ti.f32, shape=max_particles)
        self.num_particles = ti.field(dtype=ti.i32, shape=())
        self.num_particles[None] = 0
        
        # Init Spatial Hash (spacing = 1.0)
        self.grid = SpatialHash(max_particles, domain_size, 1.0) 

    @ti.kernel
    def spawn_cube(self, count: int, center: ti.math.vec3, size: ti.f32):
        base = self.num_particles[None]
        for i in range(count):
            if base + i < self.max_particles:
                offset = ti.Vector([ti.random(), ti.random(), ti.random()]) - 0.5
                self.pos[base + i] = center + offset * size
                self.vel[base + i] = ti.Vector([0.0, -5.0, 0.0]) # Initial velocity
                self.colors[base + i] = ti.Vector([0.2, 0.6, 1.0])
        self.num_particles[None] += count

    @ti.func
    def get_normal(self, sdf_obj: ti.template(), p):
        d = sdf_obj.SDF(p)
        e = 1e-3
        dx = sdf_obj.SDF(p + ti.Vector([e, 0, 0])) - d
        dy = sdf_obj.SDF(p + ti.Vector([0, e, 0])) - d
        dz = sdf_obj.SDF(p + ti.Vector([0, 0, e])) - d
        return ti.Vector([dx, dy, dz]).normalized()

    @ti.kernel
    def step_physics(self, dt: float, obstacle: ti.template(), has_obstacle: ti.template()):
        # 1. Integration & Boundary
        for i in range(self.num_particles[None]):
            self.vel[i].y -= 9.8 * dt # Gravity
            self.pos[i] += self.vel[i] * dt
            
            # Floor Bounce
            if self.pos[i].y < 0.0:
                self.pos[i].y = 0.0
                self.vel[i].y *= -0.4 # Dampened bounce
                self.vel[i].x *= 0.9  # Friction
                self.vel[i].z *= 0.9

            # Box Containment (-20 to 20)
            if self.pos[i].x < -20: self.pos[i].x = -20; self.vel[i].x *= -0.5
            if self.pos[i].x > 20: self.pos[i].x = 20; self.vel[i].x *= -0.5
            if self.pos[i].z < -20: self.pos[i].z = -20; self.vel[i].z *= -0.5
            if self.pos[i].z > 20: self.pos[i].z = 20; self.vel[i].z *= -0.5

            # SDF Obstacle Collision
            if ti.static(has_obstacle):
                d = obstacle.SDF(self.pos[i])
                if d < self.radius:
                    n = self.get_normal(obstacle, self.pos[i])
                    # Push out
                    self.pos[i] += n * (self.radius - d)
                    
                    # Reflect velocity
                    v_dot_n = self.vel[i].dot(n)
                    if v_dot_n < 0:
                        vn = v_dot_n * n
                        vt = self.vel[i] - vn
                        # Restitution 0.3, Friction 0.1
                        self.vel[i] = vt * 0.9 - vn * 0.3

    def update(self, dt, obstacle=None):
        self.step_physics(dt, obstacle, obstacle is not None)
        self.grid.build(self.pos, self.num_particles[None])
    
    @ti.func
    def SDF(self, p):
        min_dist = 2.0 # Background distance
        
        # Grid lookup for Metaballs (Smooth Union)
        inv_spacing = 1.0 / self.grid.grid_spacing
        grid_pos = p * inv_spacing
        base_coord = ti.floor(grid_pos, ti.i32)
        
        # Search 3x3x3 neighborhood
        for i in ti.static(range(-1, 2)):
            for j in ti.static(range(-1, 2)):
                for k in ti.static(range(-1, 2)):
                    coord = base_coord + ti.Vector([i, j, k])
                    if (coord >= 0).all() and (coord < self.grid.grid_res).all():
                        idx = self.grid.get_flattened_idx(coord)
                        start = self.grid.cell_offsets[idx]
                        count = self.grid.cell_counts[idx]
                        
                        for l in range(count):
                            p_idx = self.grid.particle_ids[start + l]
                            dist = (p - self.pos[p_idx]).norm() - self.radius
                            min_dist = self.smooth_union(min_dist, dist, 0.35) # k=0.35 for smoothing
                            
        return min_dist