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

# Configuration
num_cubes = 8
spacing = 5.0
cube_half_size = ti.Vector([1.5, 1.5, 1.5]) 

# Data Fields
cube_pos = ti.Vector.field(3, dtype=ti.f32, shape=num_cubes)
cube_roughness_mag = ti.field(dtype=ti.f32, shape=num_cubes)

# Setup Data
total_width = (num_cubes - 1) * spacing
start_x = -total_width / 2.0

for i in range(num_cubes):
    cube_pos[i] = ti.Vector([start_x + i * spacing, 2.0, 0.0])
    # Geometric roughness magnitude from 0.0 to 0.4
    cube_roughness_mag[i] = (i / (num_cubes - 1)) * 0.4

@ti.func
def sd_box(p, center, b):
    d = ti.abs(p - center) - b
    return ti.Vector([ti.max(d.x, 0), ti.max(d.y, 0), ti.max(d.z, 0)]).norm() + \
           ti.min(ti.max(d.x, ti.max(d.y, d.z)), 0.0)

# Build Volume
bv = BuildVolume(center=[0.0, 10.0, 0.0], size=[total_width + 10.0, 20.0, 20.0], shape='box')

@ti.func
def scene_fn(p):
    d_min = 10000.0
    
    # Base Material: Shiny Silver to see the geometry
    mat_min = Material(
        color=ti.Vector([0.95, 0.95, 0.95]), 
        alpha=1.0,
        metallic=1.0,
        roughness=0.2, # Smooth material
        ior=1.45
    )
    
    for i in range(num_cubes):
        d = sd_box(p, cube_pos[i], cube_half_size)
        
        # Apply geometric roughness
        mag = cube_roughness_mag[i]
        if mag > 0.001:
            # Scale 0.5 gives decent frequency for these cube sizes
            d = geo.roughen(p, d, scale=0.5, magnitude=mag, octaves=4)
            
        if d < d_min:
            d_min = d
            
    return d_min, mat_min

def main():
    renderer = Scene(
        name="Geometric Roughness Study", 
        res=(1280, 720), 
        build_volume=bv, 
        show_controls=True,
        theme="Classic"
    )
    
    renderer.camera.cam.position(0, 15, 40)
    renderer.camera.cam.lookat(0, 2, 0)
    
    # Strong lighting
    renderer.set_sun_lighting(direction=(0.5, 0.6, 0.8), intensity=4.0)
    
    while renderer.window.running:
        renderer.camera.update(renderer.window, renderer.handle_input)
        renderer.render(0.0, scene_fn)
        renderer.show()

if __name__ == "__main__":
    main()