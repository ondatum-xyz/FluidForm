import taichi as ti
from .geometry_object import GeometryObject, Material
from .spatial_hash import SpatialHash
from ._runtime import ensure_init

# Half-width of the box step_physics keeps particles in (x and z).
BOX_HALF = 20.0

# FluidSystem.SDF: the smooth-union blend width and the field's far value.
SMOOTH_K = 0.35
BACKGROUND = 2.0


@ti.data_oriented
class FluidSystem(GeometryObject):
    """Particles rendered as metaballs.

    ``domain_size`` is the cell grid's resolution (cells of 1 unit) and
    ``origin`` the world position of its corner. By default the grid starts
    at ``(-20, 0, -20)``, so it holds the physics box (x and z in [-20, 20],
    y >= 0) when it is at least 40 cells wide in x and z, as the default is;
    a smaller custom domain starts at the origin, as it always did.
    A particle outside the grid is clamped into its edge cell, which hides it
    from queries elsewhere: keep the particles inside.
    """

    def __init__(self, max_particles=100000, domain_size=(64,64,64), radius=0.15, origin=None):
        ensure_init()
        super().__init__()
        self.bakeable = False  # particle state changes every frame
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
        if origin is None:
            origin = ((-BOX_HALF, 0.0, -BOX_HALF)
                      if domain_size[0] >= 2 * BOX_HALF and domain_size[2] >= 2 * BOX_HALF
                      else (0.0, 0.0, 0.0))
        self.grid = SpatialHash(max_particles, domain_size, 1.0, origin)

        # Optional obstacle geometry object (any GeometryObject with .SDF(p)).
        # When set, particles collide with the obstacle's SDF surface each step.
        # Set before adding to a Scene: fluid.obstacle = my_box
        self.obstacle = None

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

    def reset(self):
        """Remove all particles from the simulation."""
        self.num_particles[None] = 0

    def update(self, dt, obstacle=None):
        # If no explicit obstacle is passed, fall back to self.obstacle
        obs = obstacle if obstacle is not None else self.obstacle
        self.step_physics(dt, obs, obs is not None)
        self.grid.build(self.pos, self.num_particles[None])
    
    @ti.func
    def SDF(self, p):
        k = ti.static(SMOOTH_K)

        # Grid lookup for Metaballs (Smooth Union)
        inv_spacing = 1.0 / self.grid.grid_spacing
        grid_pos = (p - ti.Vector(ti.static(self.grid.origin))) * inv_spacing
        base_coord = ti.floor(grid_pos, ti.i32)

        # Far from every particle the field is a lower bound on the distance to
        # one, not a constant: a particle outside the 3x3x3 cells searched is
        # at least `margin` away (the distance to the block's boundary), so the
        # value never exceeds how close the nearest unseen one can be.
        margin = 1e30
        for ax in ti.static(range(3)):
            margin = ti.min(margin, ti.min(grid_pos[ax] - (base_coord[ax] - 1.0),
                                           (base_coord[ax] + 2.0) - grid_pos[ax]))
        min_dist = ti.min(ti.static(BACKGROUND), margin * self.grid.grid_spacing - self.radius)

        # Search 3x3x3 neighborhood; the fold runs in cell order, then particle
        # index (SpatialHash.build sorts each cell), so it is repeatable.
        for i in ti.static(range(-1, 2)):
            for j in ti.static(range(-1, 2)):
                for m in ti.static(range(-1, 2)):
                    coord = base_coord + ti.Vector([i, j, m])
                    if (coord >= 0).all() and (coord < self.grid.grid_res).all():
                        idx = self.grid.get_cell_idx(coord)
                        start = self.grid.cell_offsets[idx]
                        count = self.grid.cell_counts[idx]

                        for l in range(count):
                            p_idx = self.grid.particle_ids[start + l]
                            dist = (p - self.pos[p_idx]).norm() - self.radius
                            min_dist = self.smooth_union(min_dist, dist, k)

        return min_dist