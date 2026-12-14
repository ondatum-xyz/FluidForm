import numpy as np
from .geometry_object import GeometryObject, Material
from .point_cloud import Count

# Half-width of the box update() keeps particles in (x and z).
BOX_HALF = 20.0

# The metaball field (ir.nodes.FluidSet): the smooth-union blend width and the far value.
SMOOTH_K = 0.35
BACKGROUND = 2.0


class CellGrid:
    """The cells the metaball field bins particles into: ``grid_res`` cells of
    ``grid_spacing``, cell (0, 0, 0) starting at ``origin``. A particle's cell is
    ``floor((pos - origin) / spacing)`` clamped into the grid (``ir.grids.Particles``)."""

    def __init__(self, grid_res, grid_spacing, origin=(0.0, 0.0, 0.0)):
        self.grid_res = tuple(int(x) for x in grid_res)
        self.grid_spacing = float(grid_spacing)
        self.origin = tuple(float(x) for x in origin)
        self.num_cells = self.grid_res[0] * self.grid_res[1] * self.grid_res[2]

    def __repr__(self):
        return f"CellGrid({self.grid_res}, spacing {self.grid_spacing}, origin {self.origin})"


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
    ``particle_colors`` (``max_particles`` rows) and ``count`` are its state;
    ``grid`` is the cell grid (:class:`CellGrid`). The distance is the IR's
    (``ir.nodes.FluidSet``), read from that state when needed. To place particles
    use ``set_particles``. ``seed`` makes ``spawn_cube`` repeatable.
    """

    _never_baked = True

    def __init__(self, max_particles=100000, domain_size=(64,64,64), radius=0.15, origin=None, seed=None):
        super().__init__()
        self.bakeable = False  # particle state changes every frame
        # Water-like material
        self.material = Material(
            color=(0.1, 0.6, 0.9),
            alpha=0.4,
            metallic=0.1,
            roughness=0.1,
            ior=1.33
        )
        self.radius = radius
        self.max_particles = max_particles
        self.positions = np.zeros((max_particles, 3), np.float32)
        self.velocities = np.zeros((max_particles, 3), np.float32)
        self.particle_colors = np.zeros((max_particles, 3), np.float32)
        self.count = 0
        self.version = 0          # bumped by every change to the particles (the WGSL window re-reads them)
        self._rng = np.random.default_rng(seed)
        
        # The cell grid (spacing 1.0)
        if origin is None:
            origin = ((-BOX_HALF, 0.0, -BOX_HALF)
                      if domain_size[0] >= 2 * BOX_HALF and domain_size[2] >= 2 * BOX_HALF
                      else (0.0, 0.0, 0.0))
        self.grid = CellGrid(domain_size, 1.0, origin)

        # Optional obstacle geometry object (any GeometryObject).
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
        self.version += 1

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
        self.version += 1

    @property
    def num_particles(self) -> Count:
        """``count`` as ``num_particles[None]`` (the form of the Taichi field it replaces)."""
        return Count(self.count)

    def reset(self):
        """Remove all particles from the simulation."""
        self.count = 0
        self.version += 1

    def update(self, dt, obstacle=None):
        """One step of ``dt`` seconds: gravity, the floor, the box and the obstacle
        (``obstacle``, else ``self.obstacle``), on NumPy; the obstacle's distance
        comes from its IR (``GeometryObject.evaluate``), or the ``evaluate(points,
        backend)`` of an obstacle that isn't a GeometryObject (a composite rig)."""
        obs = obstacle if obstacle is not None else self.obstacle
        n = self.count
        if n == 0:
            return
        if obs is not None and not callable(getattr(obs, "evaluate", None)):
            from .ir import from_objects
            raise from_objects.direct_sdf_error(obs, "has no evaluate(points) (an obstacle needs an IR form)")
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
        self.version += 1

    def _collide(self, obs, p, v):
        """The obstacle response: push out along the forward-difference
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


def _wgpu() -> bool:
    try:
        from .ir import wgsl_run
        return wgsl_run.available()
    except Exception:  # noqa: BLE001
        return False
