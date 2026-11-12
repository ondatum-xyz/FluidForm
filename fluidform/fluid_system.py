import numpy as np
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

    The simulation runs on NumPy: ``positions``, ``velocities`` and
    ``particle_colors`` (``max_particles`` rows) and ``count`` are its state.
    ``pos``, ``vel``, ``colors``, ``num_particles`` and ``grid`` are a Taichi
    copy for Taichi's renderer and kernels, rewritten after each change while
    ``taichi_mirror`` is on (the WGSL window turns it off). To place particles
    use ``set_particles``; writing the Taichi fields directly is not seen by
    the simulation or the IR. ``seed`` makes ``spawn_cube`` repeatable.
    """

    def __init__(self, max_particles=100000, domain_size=(64,64,64), radius=0.15, origin=None, seed=None):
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
        self.positions = np.zeros((max_particles, 3), np.float32)
        self.velocities = np.zeros((max_particles, 3), np.float32)
        self.particle_colors = np.zeros((max_particles, 3), np.float32)
        self.count = 0
        self.taichi_mirror = True
        self.version = 0          # bumped by every change to the particles
        self._rng = np.random.default_rng(seed)
        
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

    def spawn_cube(self, count, center, size):
        """Add ``count`` particles in a cube of side ``size`` around ``center``, falling at
        5 units/s (as many as fit: ``count`` stops at ``max_particles``)."""
        n0 = self.count
        k = max(0, min(int(count), self.max_particles - n0))
        c = np.asarray([float(center[0]), float(center[1]), float(center[2])], np.float32)
        self.positions[n0:n0 + k] = c + (self._rng.random((k, 3), np.float32) - 0.5) * np.float32(size)
        self.velocities[n0:n0 + k] = (0.0, -5.0, 0.0)
        self.particle_colors[n0:n0 + k] = (0.2, 0.6, 1.0)
        self.count = n0 + k
        self._mirror(colors=True)

    def set_particles(self, positions, velocities=None, colors=None):
        """Replace the particles: ``positions`` (n, 3); velocities zero and colours
        the spawn colour unless given."""
        p = np.asarray(positions, np.float32).reshape(-1, 3)
        n = len(p)
        if n > self.max_particles:
            raise ValueError(f"{n} particles, room for {self.max_particles}")
        self.positions[:n] = p
        self.velocities[:n] = 0.0 if velocities is None else np.asarray(velocities, np.float32).reshape(-1, 3)
        self.particle_colors[:n] = (0.2, 0.6, 1.0) if colors is None else np.asarray(colors, np.float32).reshape(-1, 3)
        self.count = n
        self._mirror(colors=True)

    def _mirror(self, colors=False, vel=False):
        """After a change: bump ``version``, copy the state to the Taichi fields and rebuild
        their cell lists (``taichi_mirror``)."""
        self.version += 1
        if not self.taichi_mirror:
            return
        self.pos.from_numpy(self.positions)
        if colors:
            self.colors.from_numpy(self.particle_colors)
        if vel:
            self.vel.from_numpy(self.velocities)
        self.num_particles[None] = self.count
        self.grid.build(self.pos, self.count)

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
        self.count = 0
        self._mirror()

    def update(self, dt, obstacle=None):
        """One step of ``dt`` seconds: gravity, the floor, the box and the obstacle
        (``obstacle``, else ``self.obstacle``), on NumPy; the obstacle's distance
        comes from its IR (``GeometryObject.evaluate``). An obstacle with a Taichi-only
        (``direct_sdf``) part steps in Taichi's kernel instead."""
        obs = obstacle if obstacle is not None else self.obstacle
        n = self.count
        if n == 0:
            return
        if obs is not None and not _ir_evaluable(obs):
            self._step_taichi(dt, obs)
            return
        dt = np.float32(dt)
        p, v = self.positions[:n], self.velocities[:n]
        v[:, 1] -= np.float32(9.8) * dt
        p += v * dt
        low = p[:, 1] < 0.0                      # the floor: a damped bounce with friction
        p[low, 1] = 0.0
        v[low, 1] *= np.float32(-0.4)
        v[low, 0] *= np.float32(0.9)
        v[low, 2] *= np.float32(0.9)
        for ax in (0, 2):                        # the box, x and z in [-20, 20]
            out = np.abs(p[:, ax]) > BOX_HALF
            p[out, ax] = np.clip(p[out, ax], -BOX_HALF, BOX_HALF)
            v[out, ax] *= np.float32(-0.5)
        if obs is not None:
            self._collide(obs, p, v)
        self._mirror()

    def _collide(self, obs, p, v):
        """``step_physics``'s obstacle response: push out along the forward-difference
        normal to ``radius`` from the surface, then restitution 0.3, tangential 0.9."""
        backend = "wgsl" if len(p) > 20000 and _wgpu() else "numpy"
        d = obs.evaluate(p.astype(np.float64), backend=backend).astype(np.float32)
        hit = np.nonzero(d < self.radius)[0]
        if len(hit) == 0:
            return
        q = p[hit].astype(np.float64)
        e = 1e-3
        probe = np.concatenate([q + (e, 0, 0), q + (0, e, 0), q + (0, 0, e)])
        dd = obs.evaluate(probe, backend=backend).reshape(3, len(hit)).T - d[hit, None]
        nrm = (dd / np.maximum(np.linalg.norm(dd, axis=1, keepdims=True), 1e-12)).astype(np.float32)
        p[hit] += nrm * (np.float32(self.radius) - d[hit])[:, None]
        vh = v[hit]
        vdn = np.sum(vh * nrm, axis=1)
        into = vdn < 0
        vn = vdn[into, None] * nrm[into]
        vh[into] = (vh[into] - vn) * np.float32(0.9) - vn * np.float32(0.3)
        v[hit] = vh

    def _step_taichi(self, dt, obs):
        """The step in Taichi's kernel, for an obstacle only Taichi can evaluate."""
        mirror, self.taichi_mirror = self.taichi_mirror, True
        self._mirror(vel=True)
        self.taichi_mirror = mirror
        self.step_physics(dt, obs, True)
        self.positions[:] = self.pos.to_numpy()
        self.velocities[:] = self.vel.to_numpy()
        self._mirror()
    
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

def _ir_evaluable(obj) -> bool:
    """True if ``obj``'s SDF has no Taichi-only part (``GeometryObject.evaluate`` takes it),
    or ``obj`` is not a GeometryObject but has an ``evaluate(points, backend)`` of its own
    (a composite rig in plain Python)."""
    from .ir import nodes as n
    if not hasattr(obj, "to_ir"):
        return callable(getattr(obj, "evaluate", None))
    try:
        return not any(isinstance(x, n.Native) for x in n.walk(obj.to_ir()))
    except Exception:  # noqa: BLE001
        return False


def _wgpu() -> bool:
    try:
        from .ir import wgsl_run
        return wgsl_run.available()
    except Exception:  # noqa: BLE001
        return False
