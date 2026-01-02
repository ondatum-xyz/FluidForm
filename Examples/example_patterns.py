import sys
import os
import taichi as ti

# Add the parent directory to the Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from GeometryObject import GeometryObject
from Primitives import Box, Cylinder
from SceneRenderer import Scene, BuildVolume
from Library import MaterialsLibrary

# Initialize Geometry and Materials
geo = GeometryObject()
mat_lib = MaterialsLibrary()

# --- Primitives ---
# 1. Object for Grid Pattern: A simple box
# We define it at the origin. The grid pattern will replicate this local origin.
box = Box(center=ti.Vector([0.0, 0.0, 0.0]), bounds=ti.Vector([0.8, 0.8, 0.8]))
box.material = mat_lib.cyan_glass

# 2. Object for Circular Pattern: A cylinder
# We define it offset along X. The circular pattern rotates space around Y.
# An object at (R, 0, 0) will be repeated in a ring of radius R.
pillar = Cylinder(radius=0.6, height=8.0, center=ti.Vector([10.0, 0.0, 0.0]))
pillar.material = mat_lib.gold

# Define Build Volume
bv = BuildVolume(center=[0.0, 10.0, 0.0], size=[60.0, 40.0, 40.0], shape='box')

@ti.func
def scene_fn(p):
    # --- 1. Grid Pattern (Left Side) ---
    # Shift the world to the left to place the grid
    p_grid_center = p - ti.Vector([-15.0, 5.0, 0.0])
    
    # Apply Grid Pattern
    # Spacing: 3.0 units in X, Y, Z
    # Count: 5 copies in X, Y, Z (Total 125 cubes)
    q_grid = geo.pattern_grid(p_grid_center, spacing=ti.Vector([3.0, 3.0, 3.0]), count=ti.Vector([5.0, 5.0, 5.0]))
    
    d_grid = box.SDF(q_grid)
    mat_grid = box.material
    
    # --- 2. Circular Pattern (Right Side) ---
    # Shift the world to the right
    p_circ_center = p - ti.Vector([15.0, 0.0, 0.0])
    
    # Apply Circular Pattern
    # Count: 8 repetitions around the Y axis
    q_circ = geo.pattern_circular(p_circ_center, count=8.0)
    
    d_circ = pillar.SDF(q_circ)
    mat_circ = pillar.material
    
    # --- Combine ---
    d = d_grid
    m = mat_grid
    
    if d_circ < d:
        d = d_circ
        m = mat_circ
        
    return d, m

def main():
    renderer = Scene(
        name="Pattern Transformation Demo", 
        res=(1280, 720), 
        build_volume=bv, 
        show_controls=True
    )
    
    renderer.camera.cam.position(0, 30, 60)
    renderer.camera.cam.lookat(0, 5, 0)
    
    # Lighting
    renderer.set_sun_lighting(direction=(0.2, 0.8, 0.5), intensity=3.0)
    
    while renderer.window.running:
        renderer.camera.update(renderer.window, renderer.handle_input)
        renderer.render(0.0, scene_fn)
        renderer.show()

if __name__ == "__main__":
    main()