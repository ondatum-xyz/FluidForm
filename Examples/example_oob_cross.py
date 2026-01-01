import sys
import os
import taichi as ti

# Add the parent directory to the Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from GeometryObject import GeometryObject
from Primitives import Cylinder
from SceneRenderer import Scene, BuildVolume
from Library import MaterialsLibrary

ti.init(arch=ti.gpu)

# Global fields
time_field = ti.field(dtype=ti.f32, shape=())

# Initialize Geometry and Materials
geo = GeometryObject()
mat_lib = MaterialsLibrary()

# Define Build Volume (Center at 0, 20, 0, Size 40x40x40)
bv = BuildVolume(center=[0.0, 20.0, 0.0], size=[40.0, 40.0, 40.0], shape='box')

@ti.func
def scene_fn(p):
    t = time_field[None]
    
    # Move the object up and down, crossing the top boundary (y=40)
    # Center oscillates between y=20 (center of BV) and y=45 (outside)
    center_y = 20.0 + 25.0 * ti.sin(t)
    center = ti.Vector([0.0, center_y, 0.0])
    
    # Create a Cross shape (3 Cylinders)
    radius = 2.0
    height = 20.0
    
    # Vertical Cylinder (Y-axis)
    c1 = Cylinder(radius=radius, height=height, center=center, orientation=ti.Vector([0.0, 0.0, 0.0, 1.0]))
    
    # Horizontal Cylinder (X-axis) - Rotate 90 deg around Z
    # Quaternion for 90 deg around Z: (0, 0, sin(45), cos(45)) -> (0, 0, 0.707, 0.707)
    c2 = Cylinder(radius=radius, height=height, center=center, orientation=ti.Vector([0.0, 0.0, 0.7071, 0.7071]))
    
    # Horizontal Cylinder (Z-axis) - Rotate 90 deg around X
    # Quaternion for 90 deg around X: (sin(45), 0, 0, cos(45)) -> (0.707, 0, 0, 0.707)
    c3 = Cylinder(radius=radius, height=height, center=center, orientation=ti.Vector([0.7071, 0.0, 0.0, 0.7071]))
    
    d = geo.union(c1.SDF(p), geo.union(c2.SDF(p), c3.SDF(p)))
    
    return d, mat_lib.cyan_glass

def main():
    renderer = Scene(
        name="OOB Cross Example", 
        res=(1280, 720), 
        build_volume=bv, 
        show_controls=True,
        theme="Dark"
    )
    
    renderer.camera.cam.position(0, 40, 80)
    renderer.camera.cam.lookat(0, 20, 0)
    
    t = 0.0
    while renderer.window.running:
        renderer.camera.update(renderer.window, renderer.handle_input)
        
        t += 0.02
        time_field[None] = t
        
        renderer.render(t, scene_fn)
        renderer.show()

if __name__ == "__main__":
    main()