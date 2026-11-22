import taichi as ti
from ._runtime import ensure_taichi as ensure_init

@ti.data_oriented
class SpatialHash:
    """
    A standalone spatial acceleration structure.
    Optimized for frequent rebuilding (dynamic particles).
    """
    def __init__(self, max_points, grid_res, grid_spacing, origin=(0.0, 0.0, 0.0)):
        ensure_init()
        self.max_points = max_points
        self.grid_res = ti.Vector(grid_res)
        self.grid_spacing = grid_spacing
        # World position of the grid's corner: cell (0, 0, 0) starts here.
        self.origin = tuple(float(x) for x in origin)
        self.num_cells = self.grid_res.x * self.grid_res.y * self.grid_res.z

        # Buffers for Counting Sort (Radix-style bucket sort)
        self.cell_counts = ti.field(dtype=ti.i32, shape=self.num_cells)
        self.cell_offsets = ti.field(dtype=ti.i32, shape=self.num_cells)
        
        # The Lookup Table: map[sorted_index] -> original_particle_index
        self.particle_ids = ti.field(dtype=ti.i32, shape=max_points)
        # Particle -> Cell mapping
        self.particle_cell_ids = ti.field(dtype=ti.i32, shape=max_points)

    @ti.func
    def get_cell_coords(self, pos):
        # Floor, not truncation: below the origin (a negative offset) a
        # point is out of range, not in cell 0.
        return ti.floor((pos - ti.Vector(ti.static(self.origin))) / self.grid_spacing, ti.i32)

    @ti.func
    def get_cell_idx(self, coords):
        # Clamp to domain to prevent OOB
        c = ti.math.clamp(coords, 0, self.grid_res - 1)
        return c.x + c.y * self.grid_res.x + c.z * self.grid_res.x * self.grid_res.y

    @ti.kernel
    def build(self, points: ti.template(), count: ti.i32):
        """Rebuilds the grid. Call this once per physics step."""
        # 1. Reset Counter
        self.cell_counts.fill(0)

        # 2. Count Particles per Cell (Scatter)
        for i in range(count):
            coord = self.get_cell_coords(points[i])
            cell_idx = self.get_cell_idx(coord)
            self.particle_cell_ids[i] = cell_idx
            ti.atomic_add(self.cell_counts[cell_idx], 1)

        # 3. Prefix Sum (Scan) to determine cell start indices
        # Serial scan is often faster than parallel scan for small-medium grids (<1M cells)
        # due to lack of synchronization overhead.
        offset = 0
        ti.loop_config(serialize=True)
        for i in range(self.num_cells):
            self.cell_offsets[i] = offset
            offset += self.cell_counts[i]

        # 4. Sort Particles (Scatter to sorted array)
        for i in range(count):
            cell_idx = self.particle_cell_ids[i]
            # Get the write index for this particle
            dest_idx = ti.atomic_add(self.cell_offsets[cell_idx], 1)
            # IMPORTANT: cell_offsets is mutated here, effectively becoming 'current_write_head'
            # We must restore it if we want to read from it later, 
            # OR we just shift read logic to use (end - count).
            # Here we store the permutation:
            self.particle_ids[dest_idx] = i

        # 5. Restore Offsets for Read Phase
        # Because step 4 incremented offsets, cell_offsets[i] now points to the END of cell i.
        # The START of cell i is simply cell_offsets[i] - cell_counts[i].
        # We can run a quick fix pass or handle this in the query.
        for i in range(self.num_cells):
            self.cell_offsets[i] -= self.cell_counts[i]

        # 6. Order each cell's particles by index. The scatter above lands them
        # in whatever order its atomics ran, and anything that folds over a
        # cell in order (FluidSystem.SDF's smooth union is not associative)
        # would otherwise change value from run to run.
        for c in range(self.num_cells):
            start = self.cell_offsets[c]
            for a in range(1, self.cell_counts[c]):
                v = self.particle_ids[start + a]
                slot = a
                b = a - 1
                while b >= 0:
                    if self.particle_ids[start + b] > v:
                        self.particle_ids[start + b + 1] = self.particle_ids[start + b]
                        slot = b
                        b -= 1
                    else:
                        b = -1
                self.particle_ids[start + slot] = v
