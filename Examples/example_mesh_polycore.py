import taichi as ti
import numpy as np
import os
import sys

# Add the parent directory to the Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fluidform.SceneRenderer import Scene, BuildVolume
from fluidform.PointCloud import PointCloud
from fluidform.Primitives import Sphere

ti.init(arch=ti.gpu)

@ti.data_oriented
class PolyHexGrid:
    def __init__(self, res, bounds_min, bounds_max):
        self.res = res
        self.bounds_min = ti.Vector(bounds_min)
        self.bounds_max = ti.Vector(bounds_max)
        
        # Calculate cell size (vector)
        self.cell_size = (self.bounds_max - self.bounds_min) / ti.Vector(self.res)
        
        # Use the distance from the voxel center to its corner (bounding radius)
        # for a robust classification. A cell is guaranteed to be inside/outside
        # if the SDF distance is greater than this radius.
        self.bounding_radius = self.cell_size.norm() * 0.5
        
        # 0 = Empty, 1 = Solid (Hex), 2 = Boundary (Poly)
        self.volume_mesh = ti.field(dtype=ti.i32, shape=self.res)

    @ti.func
    def voxel_to_world(self, I):
        # Return center of the voxel
        return self.bounds_min + I * self.cell_size + self.cell_size * 0.5

    @ti.kernel
    def generate_poly_hex_volume(self, sdf_field: ti.template()):
        """
        Logic for classifying voxels for simulation.
        0 = Empty, 1 = Solid (Hex), 2 = Boundary (Poly)
        """
        for I in ti.grouped(self.volume_mesh):
            pos = self.voxel_to_world(I)
            dist = sdf_field.sample(pos)
            
            # Hex-Core: Cell is guaranteed to be completely inside the SDF if the
            # distance from its center is less than the negative bounding radius.
            if dist < -self.bounding_radius:
                self.volume_mesh[I] = 1 # Fluid/Solid Cell (Hex)
            
            # Boundary Trimming: Cell intersects the surface if the absolute
            # distance from its center is within the bounding radius.
            elif abs(dist) <= self.bounding_radius:
                self.volume_mesh[I] = 2 # Boundary cell to be refined (Poly)
            
            # Otherwise, the cell is guaranteed to be outside.
            else:
                self.volume_mesh[I] = 0

    @ti.func
    def get_corner_pos(self, I, offset):
        return self.bounds_min + (ti.cast(I, ti.f32) + offset) * self.cell_size

    @ti.kernel
    def count_voxels(self, counters: ti.template()):
        """Counts the number of hex and poly voxels."""
        for I in ti.grouped(self.volume_mesh):
            cell_type = self.volume_mesh[I]
            if cell_type == 1:
                ti.atomic_add(counters[0], 1)
            elif cell_type == 2:
                ti.atomic_add(counters[1], 1)

    @ti.kernel
    def extract_visualization_lines(self,
                                    line_vertices: ti.template(),
                                    line_colors: ti.template(),
                                    counter: ti.template()):
        """
        Extracts voxel edges to arrays for line visualization.
        """
        for I in ti.grouped(self.volume_mesh):
            cell_type = self.volume_mesh[I]
            if cell_type == 1 or cell_type == 2: # Hex or Poly
                color = ti.Vector([0.0, 0.8, 0.4]) # Teal/Green for Hex
                if cell_type == 2:
                    color = ti.Vector([0.9, 0.3, 0.1]) # Orange/Red for Boundary

                edges = ti.Matrix([[0, 1], [0, 2], [1, 3], [2, 3], [4, 5], [4, 6], 
                                   [5, 7], [6, 7], [0, 4], [1, 5], [2, 6], [3, 7]], ti.i32)

                base_idx = ti.atomic_add(counter[0], 12)
                for i in ti.static(range(12)):
                    vert_idx = (base_idx + i) * 2
                    
                    idx1 = edges[i, 0]
                    idx2 = edges[i, 1]
                    
                    offset1 = ti.Vector([(idx1 >> 0) & 1, (idx1 >> 1) & 1, (idx1 >> 2) & 1])
                    offset2 = ti.Vector([(idx2 >> 0) & 1, (idx2 >> 1) & 1, (idx2 >> 2) & 1])
                    
                    line_vertices[vert_idx] = self.get_corner_pos(I, offset1)
                    line_vertices[vert_idx + 1] = self.get_corner_pos(I, offset2)
                    
                    line_colors[vert_idx] = color
                    line_colors[vert_idx + 1] = color

def main():
    print("--- PolyHexCore Volume Meshing Example ---")
    
    # 1. Setup Grid
    # 64^3 grid covering a 40x40x40 area
    grid = PolyHexGrid(res=(64, 64, 64), bounds_min=(-20, -20, -20), bounds_max=(20, 20, 20))
    
    # 2. Define Implicit Object (SDF)
    # A sphere of radius 15
    sdf = Sphere(center=ti.Vector([0, 0, 0]), radius=15.0)
    
    # 3. Generate Volume Mesh
    print("Classifying Voxels...")
    grid.generate_poly_hex_volume(sdf)
    
    # 4. Count and Extract Visualization Data
    voxel_counters = ti.field(dtype=ti.i32, shape=2)
    voxel_counters.fill(0)
    grid.count_voxels(voxel_counters)
    
    n_hex = voxel_counters[0]
    n_poly = voxel_counters[1]
    print(f"Generated {n_hex} Hex Cells (Core) and {n_poly} Poly Cells (Boundary).")
    
    n_total_voxels = n_hex + n_poly
    if n_total_voxels > 0:
        max_lines = n_total_voxels * 12
        line_vertices = ti.Vector.field(3, dtype=ti.f32, shape=max_lines * 2)
        line_colors = ti.Vector.field(3, dtype=ti.f32, shape=max_lines * 2)
        line_counter = ti.field(dtype=ti.i32, shape=1)
        line_counter.fill(0)

        grid.extract_visualization_lines(line_vertices, line_colors, line_counter)
        n_lines = line_counter[0]
    else:
        n_lines = 0
    
    # 5. Visualization
    bv = BuildVolume(center=[0, 0, 0], size=[40, 40, 40])
    scene = Scene(name="PolyHex Volume Visualization", res=(1280, 720), objects=[], build_volume=bv, show_controls=True, theme="Dark")
    scene.camera.cam.position(0, 50, 70)
    scene.camera.cam.lookat(0, 0, 0)

    if n_lines > 0:
        scene.set_lines(line_vertices, line_colors, n_lines, width=1.5)
    
    while scene.window.running:
        scene.camera.update(scene.window, scene.handle_input)
        scene.render(0.0)
        
        if n_lines > 0:
            scene.gui_scene.lines(line_vertices, width=1.5, per_vertex_color=line_colors, vertex_count=n_lines * 2)
            
        scene.show()

if __name__ == "__main__":
    main()