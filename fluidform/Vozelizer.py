import taichi as ti

@ti.data_oriented
class Voxelizer:
    def __init__(self, bounds_min=(-50, -50, -50), bounds_max=(50, 50, 50), cell_size=1.0):
        self.bounds_min = ti.Vector(bounds_min)
        self.bounds_max = ti.Vector(bounds_max)
        self.cell_size = cell_size
        
        self.grid_res = ti.cast((self.bounds_max - self.bounds_min) / self.cell_size, ti.i32)
        # 0: Empty, 1: Hex (Solid), 2: Poly (Boundary)
        self.volume_mesh = ti.field(dtype=ti.i32, shape=self.grid_res)

    @ti.func
    def voxel_to_world(self, I):
        return self.bounds_min + (ti.cast(I, ti.f32) + 0.5) * self.cell_size

    @ti.kernel
    def generate_poly_hex_volume(self, sdf_field: ti.template()):
        """
        Classifies voxels for simulation.
        """
        for I in ti.grouped(self.volume_mesh):
            pos = self.voxel_to_world(I)
            
            # Sample the field
            # Assumes sdf_field has a .sample(pos) or .SDF(pos) method
            dist = sdf_field.sample(pos)
            
            if dist < -self.cell_size:
                self.volume_mesh[I] = 1 # Fluid/Solid Cell (Hex)
            elif dist < self.cell_size:
                self.volume_mesh[I] = 2 # Boundary cell (Poly)
            else:
                self.volume_mesh[I] = 0 # Empty

    def voxelize(self, field_obj):
        self.generate_poly_hex_volume(field_obj)
