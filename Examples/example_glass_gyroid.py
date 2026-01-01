import taichi as ti

import sys
import os

# Add the parent directory to the Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from GeometryObject import Gyroid, GeometryObject
from Primitives import Box
from SceneRenderer import Scene, BuildVolume
from Library import MaterialsLibrary

# Instantiate objects
geo = GeometryObject()
mat = MaterialsLibrary()

gyroid_surf = Gyroid(period=5.0, thickness=0.5)
box_1 = Box(center=ti.Vector([-5.0, 10.0, 0.0]), bounds=ti.Vector([10.0, 10.0, 10.0]))
box_2 = Box(center=ti.Vector([5.0, 10.0, 0.0]), bounds=ti.Vector([10.0, 10.0, 10.0]))

# Assign materials
box_1.material = mat.red_glass
box_2.material = mat.cyan_glass

# Define Build Volume (e.g., 100x100x100 (x,y,z) printing area)
rectangular_chamber = BuildVolume(center=[0.0, 50.0, 0.0], size=[100.0, 100.0, 100.0], shape='box')

# Coordinate system

@ti.func
def custom_scene(p):
    k = 0.005 # Smoothness blending factor
    
    # Gyroid Surface
    g = gyroid_surf.SDF(p)

    # Offset the gyroid surface
    g = geo.offset(g, -0.005)

    # Intersection of a Box and a Gyroid
    b1 = box_1.SDF(p)
    b1 = geo.intersection(b1, g, k)
    mat1 = box_1.material

    # Subtraction of gyroid from box
    b2 = box_2.SDF(p)
    b2 = geo.subtraction(b2, g, k)
    mat2 = box_2.material
    
    # Create a plane platform
    res_d = b1
    res_mat = mat1
    if b2 < b1:
        res_d = b2
        res_mat = mat2
    return res_d, res_mat

# Boilerplate for the execution loop
# --- Setup ---

# Initialize our components
renderer = Scene(name="Implicit Engine", res=(1280, 720), camera=None, build_volume=rectangular_chamber, theme="Light", show_controls=True)

while renderer.window.running:
    # 1. Handle Inputs using the track_user_inputs wrapper
    renderer.camera.update(renderer.window, renderer.handle_input)
    
    # 2. Render the Scene
    # We pass the extracted position and target from the GGUI camera
    renderer.render(0.0, custom_scene)
    renderer.show()