import sys
import os
import taichi as ti

# Add the parent directory to the Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from Primitives import Box
from SceneRenderer import Scene, BuildVolume
from Library import MaterialsLibrary

# Initialize Materials
mat_lib = MaterialsLibrary()

# Configuration
num_cubes = 8
spacing = 5.0
cube_bounds = ti.Vector([1.5, 1.5, 1.5])

# Center the row
total_width = (num_cubes - 1) * spacing
start_x = -total_width / 2.0

# Create Objects
cubes = []
for i in range(num_cubes):
    pos = ti.Vector([start_x + i * spacing, 2.0, 0.0])
    
    box = Box(center=pos, bounds=cube_bounds)
    
    # Base Material: Platinum from library
    box.material = mat_lib.platinum
    
    # Roughness from 0.0 (mirror) to 1.0 (matte)
    box.material.roughness = i / (num_cubes - 1)
    
    cubes.append(box)

# Build Volume
bv = BuildVolume(center=[0.0, 10.0, 0.0], size=[total_width + 10.0, 20.0, 20.0], shape='box')

def main():
    renderer = Scene(
        name="Metal Roughness Study", 
        res=(1280, 720), 
        build_volume=bv, 
        show_controls=True,
        theme="Dark",
        objects=cubes
    )
    
    renderer.camera.cam.position(0, 15, 40)
    renderer.camera.cam.lookat(0, 2, 0)
    
    # Strong lighting for reflections
    renderer.set_sun_lighting(direction=(0.5, 0.6, 0.8), intensity=4.0)
    
    while renderer.window.running:
        renderer.camera.update(renderer.window, renderer.handle_input)
        renderer.render(0.0)
        renderer.show()

if __name__ == "__main__":
    main()
