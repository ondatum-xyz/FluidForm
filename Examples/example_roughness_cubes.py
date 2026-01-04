import sys
import os
import taichi as ti

# Add the parent directory to the Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from GeometryObject import GeometryObject
from Primitives import Box
from SceneRenderer import Scene, BuildVolume
from Library import MaterialsLibrary

# Initialize Materials
mat_lib = MaterialsLibrary()
geo = GeometryObject()

@ti.data_oriented
class RoughenedBox(Box):
    def __init__(self, scale, magnitude, octaves, **kwargs):
        super().__init__(**kwargs)
        self.scale = scale
        self.magnitude = magnitude
        self.octaves = octaves

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        d = super(RoughenedBox, self).SDF(p)
        if self.magnitude > 0.001:
             d = geo.roughen(p, d, self.scale, self.magnitude, self.octaves)
        return d

# Configuration
num_cubes = 8
spacing = 5.0
cube_bounds = ti.Vector([1.5, 1.5, 1.5]) 

# Setup Data
total_width = (num_cubes - 1) * spacing
start_x = -total_width / 2.0

# Create Objects
cubes = []
for i in range(num_cubes):
    pos = ti.Vector([start_x + i * spacing, 2.0, 0.0])
    
    mag = (i / (num_cubes - 1)) * 0.4

    box = RoughenedBox(
        center=pos,
        bounds=cube_bounds,
        scale=0.5,
        magnitude=mag,
        octaves=4
    )
    
    box.material = mat_lib.platinum
    box.material.roughness = 0.2
    
    cubes.append(box)

# Build Volume
bv = BuildVolume(center=[0.0, 10.0, 0.0], size=[total_width + 10.0, 20.0, 20.0], shape='box')

def main():
    renderer = Scene(
        name="Geometric Roughness Study", 
        res=(1280, 720), 
        build_volume=bv, 
        show_controls=True,
        theme="Classic",
        objects=cubes
    )
    
    renderer.camera.cam.position(0, 15, 40)
    renderer.camera.cam.lookat(0, 2, 0)
    
    # Strong lighting
    renderer.set_sun_lighting(direction=(0.5, 0.6, 0.8), intensity=4.0)
    
    while renderer.window.running:
        renderer.camera.update(renderer.window, renderer.handle_input)
        renderer.render(0.0)
        renderer.show()

if __name__ == "__main__":
    main()
