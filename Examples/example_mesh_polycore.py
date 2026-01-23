import taichi as ti
import os
import sys

# Add the parent directory to the Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fluidform.SceneRenderer import Scene, BuildVolume
from fluidform.Primitives import Sphere
from fluidform.Primitives import LineSegments
from fluidform.Assets.Themes import themes

@ti.data_oriented
class PolyHexGrid:
    def __init__(self, res, bounds_min, bounds_max, inflation_layers=3, layer_width=1.0):
        self.res = res
        self.bounds_min = ti.Vector(bounds_min)
        self.bounds_max = ti.Vector(bounds_max)
        self.inflation_layers = inflation_layers
        self.layer_width = layer_width
        
        # Calculate cell size (vector)
        self.cell_size = (self.bounds_max - self.bounds_min) / ti.Vector(self.res)
        
        # Use the distance from the voxel center to its corner (bounding radius)
        # for a robust classification. A cell is guaranteed to be inside/outside
        # if the SDF distance is greater than this radius.
        self.bounding_radius = self.cell_size.norm() * 0.5
        
        # 0 = Empty, 1 = Solid (Hex), 2 = Boundary (Poly)
        self.volume_mesh = ti.field(dtype=ti.i32, shape=self.res)
        
        # Store vertices explicitly to allow for snapping/smoothing
        self.vert_res = (self.res[0] + 1, self.res[1] + 1, self.res[2] + 1)
        self.vertices = ti.Vector.field(3, dtype=ti.f32, shape=self.vert_res)
        self.palette = ti.Vector.field(3, dtype=ti.f32, shape=32)

    @ti.func
    def voxel_to_world(self, I):
        # Return center of the voxel
        return self.bounds_min + I * self.cell_size + self.cell_size * 0.5

    @ti.kernel
    def init_vertices(self):
        for I in ti.grouped(self.vertices):
            self.vertices[I] = self.bounds_min + I * self.cell_size

    def set_theme_colors(self, theme):
        core = theme.get('mesh_core', [0.0, 0.8, 0.4])
        bound = theme.get('mesh_boundary', [0.9, 0.3, 0.1])
        infs = theme.get('mesh_inflation', [[0.2, 0.5, 1.0]])
        
        self.palette[1] = ti.Vector(core)
        self.palette[2] = ti.Vector(bound)
        for i in range(self.inflation_layers):
            c = infs[i % len(infs)]
            self.palette[3 + i] = ti.Vector(c)

    @ti.kernel
    def snap_vertices(self, sdf: ti.template()):
        """
        Projects vertices onto the zero-level set of the SDF to smooth the boundary.
        """
        for I in ti.grouped(self.vertices):
            p = self.vertices[I]
            d = sdf.sample(p)
            
            # Only snap vertices close to the surface to preserve grid regularity elsewhere
            if abs(d) < self.cell_size.norm():
                # Compute gradient via finite differences
                e = 1e-3
                g = ti.Vector([
                    sdf.sample(p + ti.Vector([e, 0, 0])) - sdf.sample(p - ti.Vector([e, 0, 0])),
                    sdf.sample(p + ti.Vector([0, e, 0])) - sdf.sample(p - ti.Vector([0, e, 0])),
                    sdf.sample(p + ti.Vector([0, 0, e])) - sdf.sample(p - ti.Vector([0, 0, e]))
                ]).normalized()
                
                # Project vertex to surface
                self.vertices[I] = p - g * d

    @ti.kernel
    def generate_poly_hex_volume(self, sdf_field: ti.template()):
        """
        Logic for classifying voxels for simulation.
        0 = Empty, 1 = Core (Hex), 2 = Boundary (Poly), 3 = Inflation Layer
        """
        for I in ti.grouped(self.volume_mesh):
            pos = self.voxel_to_world(I)
            dist = sdf_field.sample(pos)
            
            # Calculate depth for inflation layers
            layer_depth = self.inflation_layers * self.layer_width
            
            # Hex-Core: Cell is guaranteed to be completely inside the SDF
            if dist < -(self.bounding_radius + layer_depth):
                self.volume_mesh[I] = 1  # Core (Hex)
            elif dist < -self.bounding_radius:
                # Inflation Layer: Calculate specific layer index
                depth = (-dist) - self.bounding_radius
                l_idx = ti.cast(depth / self.layer_width, ti.i32)
                if l_idx >= self.inflation_layers: l_idx = self.inflation_layers - 1
                if l_idx < 0: l_idx = 0
                self.volume_mesh[I] = 3 + l_idx
            elif abs(dist) <= self.bounding_radius:
                self.volume_mesh[I] = 2  # Boundary cell to be refined (Poly)
            else:
                self.volume_mesh[I] = 0  # Empty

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
            elif cell_type >= 3:
                ti.atomic_add(counters[2], 1)

    @ti.kernel
    def extract_visualization_lines(self, line_vertices: ti.template(), line_colors: ti.template(), counter: ti.template()):
        """
        Extracts voxel edges to arrays for line visualization.
        """
        for I in ti.grouped(self.volume_mesh):
            cell_type = self.volume_mesh[I]
            if cell_type > 0:
                color = self.palette[cell_type]

                edges = ti.Matrix([[0, 1], [0, 2], [1, 3], [2, 3], [4, 5], [4, 6], 
                                   [5, 7], [6, 7], [0, 4], [1, 5], [2, 6], [3, 7]], ti.i32)

                base_idx = ti.atomic_add(counter[0], 12)
                for i in ti.static(range(12)):
                    vert_idx = (base_idx + i) * 2
                    
                    idx1 = edges[i, 0]
                    idx2 = edges[i, 1]
                    
                    offset1 = ti.Vector([(idx1 >> 0) & 1, (idx1 >> 1) & 1, (idx1 >> 2) & 1])
                    offset2 = ti.Vector([(idx2 >> 0) & 1, (idx2 >> 1) & 1, (idx2 >> 2) & 1])
                    
                    line_vertices[vert_idx] = self.vertices[I + ti.cast(offset1, ti.i32)]
                    line_vertices[vert_idx + 1] = self.vertices[I + ti.cast(offset2, ti.i32)]
                    
                    line_colors[vert_idx] = color
                    line_colors[vert_idx + 1] = color

def main():
    print("--- PolyHexCore Volume Meshing Example ---")
    
    # 1. Setup Grid
    grid = PolyHexGrid(res=(64, 64, 64), bounds_min=(-20, -20, -20), bounds_max=(20, 20, 20))
    grid.set_theme_colors(themes["Classic"])
    
    # 2. Define Implicit Object (SDF)
    sdf = Sphere(center=ti.Vector([0, 0, 0]), radius=15.0)
    
    # 3. Optimize Grid (Snap Vertices)
    print("Optimizing Grid Vertices...")
    grid.init_vertices()
    grid.snap_vertices(sdf)

    # 4. Generate Volume Mesh
    print("Classifying Voxels...")
    grid.generate_poly_hex_volume(sdf)
    
    # 5. Count and Extract Visualization Data
    voxel_counters = ti.field(dtype=ti.i32, shape=3)
    voxel_counters.fill(0)
    grid.count_voxels(voxel_counters)
    
    n_hex = voxel_counters[0]
    n_poly = voxel_counters[1]
    n_layer = voxel_counters[2]
    print(f"Generated {n_hex} Hex Cells (Core), {n_layer} Layer Cells, and {n_poly} Poly Cells (Boundary).")
    
    n_total_voxels = n_hex + n_poly + n_layer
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
    
    # 6. Visualization
    bv = BuildVolume(center=[0, 0, 0], size=[40, 40, 40])
    
    scene = Scene(name="PolyHex Volume Visualization",
                  res=(1280, 720),
                  objects=[],
                  build_volume=bv,
                  show_controls=True,
                  theme="Classic")
    scene.camera.cam.position(0, 50, 70)
    scene.camera.cam.lookat(0, 0, 0)
    
    # Create LineSegments object for high-quality rendering
    if n_lines > 0:
        import numpy as np
        verts = line_vertices.to_numpy()[:n_lines*2]
        indices = np.arange(n_lines * 2).reshape(-1, 2)
        
        # Use a flat orange color for the wireframe
        mesh_lines = LineSegments(verts, indices, thickness=0.1, color=(0.9, 0.4, 0.1))
        scene.objects.append(mesh_lines)
        scene.sync_objects_to_gpu()
    
    show_lines = [True]
    def handle_input(event):
        scene.handle_input(event)
        if event.key == 'm':
            # Toggle logic would need to remove/add object from scene.objects
            pass

    while scene.window.running:
        scene.camera.update(scene.window, handle_input)
        scene.render(0.0)
        scene.show()

if __name__ == "__main__":
    main()
