import sys
import os
import taichi as ti

# Add the parent directory to the Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from GeometryObject import GeometryObject, Material
from SceneRenderer import Scene, BuildVolume
from Library import MaterialsLibrary

# Initialize Geometry and Materials
geo = GeometryObject()
mat_lib = MaterialsLibrary()

# --- Grid Configuration ---
rows = 5  # Z-axis (Metallic)
cols = 5  # X-axis (Roughness)
spacing = 5.0
cube_size = ti.Vector([2.0, 2.0, 2.0])

# Calculate offsets to center the grid
grid_width = (cols - 1) * spacing
grid_depth = (rows - 1) * spacing
start_x = -grid_width / 2.0
start_z = -grid_depth / 2.0
start_y = 2.0 # Sits on the floor

# --- Data Fields ---
num_cubes = rows * cols
cube_pos = ti.Vector.field(3, dtype=ti.f32, shape=num_cubes)
cube_bounds = ti.Vector.field(3, dtype=ti.f32, shape=num_cubes)
cube_roughness = ti.field(dtype=ti.f32, shape=num_cubes)
cube_metallic = ti.field(dtype=ti.f32, shape=num_cubes)

# Generate Data
for y_idx in range(rows):
    for x_idx in range(cols):
        i = y_idx * cols + x_idx
        
        # Position
        cube_pos[i] = ti.Vector([
            start_x + x_idx * spacing,
            start_y,
            start_z + y_idx * spacing
        ])
        cube_bounds[i] = cube_size
        
        # --- Material Generation ---
        # Roughness varies on X-axis (0.05 to 0.95)
        cube_roughness[i] = 0.05 + 0.9 * (x_idx / max(1, cols - 1))
        
        # Metallic varies on Z-axis (0.0 to 1.0)
        cube_metallic[i] = y_idx / max(1, rows - 1)

@ti.func
def sd_box(p, center, b):
    d = ti.abs(p - center) - b
    return ti.Vector([ti.max(d.x, 0), ti.max(d.y, 0), ti.max(d.z, 0)]).norm() + \
           ti.min(ti.max(d.x, ti.max(d.y, d.z)), 0.0)

# Define Build Volume
bv = BuildVolume(center=[0.0, 10.0, 0.0], 
                 size=[grid_width + 10.0, 20.0, grid_depth + 10.0], 
                 shape='box')

@ti.func
def scene_fn(p):
    d_min = 10000.0
    
    # Default material (Silver base)
    # Silver color approximation: [0.97, 0.96, 0.91]
    mat_min = Material(
        color=ti.Vector([0.97, 0.96, 0.91]), 
        alpha=1.0,
        metallic=1.0,
        roughness=0.5,
        ior=1.45
    )
    
    # Iterate through all cubes
    for i in range(num_cubes):
        d = sd_box(p, cube_pos[i], cube_bounds[i])
        if d < d_min:
            d_min = d
            mat_min.roughness = cube_roughness[i]
            mat_min.metallic = cube_metallic[i]
            
    # Add a reflective sphere above the grid
    d_sphere = (p - ti.Vector([0.0, 15.0, 0.0])).norm() - 4.0
    if d_sphere < d_min:
        d_min = d_sphere
        mat_min = Material(
            color=ti.Vector([0.8, 0.1, 0.1]), # Shiny Red
            alpha=1.0,
            metallic=1.0,
            roughness=0.05,
            ior=1.45
        )
            
    return d_min, mat_min

def main():
    renderer = Scene(   
        name="Metal Material Grid", 
        res=(1280, 720), 
        build_volume=bv, 
        show_controls=True
    )
    
    # Position Camera
    renderer.camera.cam.position(0, 45, 45)
    renderer.camera.cam.lookat(0, 0, 0)
    
    # Adjust lighting to highlight reflections
    renderer.set_sun_lighting(direction=(0.5, 0.8, 0.5), intensity=4.0)
    
    while renderer.window.running:
        renderer.camera.update(renderer.window, renderer.handle_input)
        renderer.render(0.0, scene_fn)
        renderer.show()

if __name__ == "__main__":
    main()