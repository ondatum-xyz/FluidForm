import sys
import os
import taichi as ti

# Add the parent directory to the Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from GeometryObject import GeometryObject, Material
from SceneRenderer import Scene, BuildVolume
from Library import MaterialsLibrary

ti.init(arch=ti.gpu)

# Initialize Geometry and Materials
geo = GeometryObject()
mat_lib = MaterialsLibrary()

# --- Grid Configuration ---
rows = 5  # Y-axis (Color)
cols = 5  # X-axis (Alpha)
spacing = 5.0
cube_size = ti.Vector([2.0, 2.0, 2.0])

# Calculate offsets to center the grid
grid_width = (cols - 1) * spacing
grid_height = (rows - 1) * spacing
start_x = -grid_width / 2.0
start_y = 10.0 # Start slightly above ground

# --- Data Fields ---
num_cubes = rows * cols
cube_pos = ti.Vector.field(3, dtype=ti.f32, shape=num_cubes)
cube_bounds = ti.Vector.field(3, dtype=ti.f32, shape=num_cubes)
cube_color = ti.Vector.field(3, dtype=ti.f32, shape=num_cubes)
cube_alpha = ti.field(dtype=ti.f32, shape=num_cubes)

# Generate Data
for y_idx in range(rows):
    for x_idx in range(cols):
        i = y_idx * cols + x_idx
        
        # Position
        cube_pos[i] = ti.Vector([
            start_x + x_idx * spacing,
            start_y + y_idx * spacing,
            0.0
        ])
        cube_bounds[i] = cube_size
        
        # --- Material Generation ---
        # Alpha varies on X-axis (0.1 to 1.0)
        cube_alpha[i] = 0.1 + 0.9 * (x_idx / max(1, cols - 1))
        
        # Color varies on Y-axis
        t_color = y_idx / max(1, rows - 1)
        c1 = ti.Vector([0.1, 0.2, 0.9]) # Blue
        c2 = ti.Vector([0.9, 0.1, 0.2]) # Red
        cube_color[i] = c1 * (1.0 - t_color) + c2 * t_color

@ti.func
def sd_box(p, center, b):
    d = ti.abs(p - center) - b
    return ti.Vector([ti.max(d.x, 0), ti.max(d.y, 0), ti.max(d.z, 0)]).norm() + \
           ti.min(ti.max(d.x, ti.max(d.y, d.z)), 0.0)

# Define Build Volume
bv = BuildVolume(center=[0.0, start_y + grid_height/2.0, 0.0], 
                 size=[grid_width + 10.0, grid_height + 10.0, 20.0], 
                 shape='box')

@ti.func
def scene_fn(p):
    d_min = 10000.0
    
    # Default material
    mat_min = Material(
        color=ti.Vector([0.0, 0.0, 0.0]),
        alpha=1.0,
        metallic=0.0,
        roughness=0.1,
        ior=1.5
    )
    
    # Iterate through all cubes
    for i in range(num_cubes):
        d = sd_box(p, cube_pos[i], cube_bounds[i])
        if d < d_min:
            d_min = d
            mat_min.color = cube_color[i]
            mat_min.alpha = cube_alpha[i]
            
    return d_min, mat_min

def main():
    renderer = Scene(   
        name="Glass Cubes Gradient", 
        res=(1280, 720), 
        build_volume=bv, 
        show_controls=True
    )
    
    # Position Camera
    renderer.camera.cam.position(0, start_y + grid_height/2.0, 60)
    renderer.camera.cam.lookat(0, start_y + grid_height/2.0, 0)
    
    while renderer.window.running:
        renderer.camera.update(renderer.window, renderer.handle_input)
        renderer.render(0.0, scene_fn)
        renderer.show()

if __name__ == "__main__":
    main()